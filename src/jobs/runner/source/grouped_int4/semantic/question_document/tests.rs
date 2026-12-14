//! Genuine compiler preparation and keyed input/recipe binding. These
//! definitions execute no native forward and make no crash or quality claim.
use super::*;
use crate::{
    batch::source::grouped_int4::question::semantic::tests as resident,
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField},
    native_engine::decode::DecodeCancellationKind,
};

const ATTEMPTS: u64 = 2;
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
pub(crate) fn limits(planner: &Int4SemanticQuestionDocumentBatchPlanner) -> JobLimits {
    let config = planner.config();
    JobLimits { max_items: 2, max_id_bytes: 128,
        max_input_bytes_per_item: config.mapping.chunks.max_input_bytes + config.max_question_bytes + 1024,
        max_snapshot_bytes: 1 << 20, max_result_bytes: planner.max_result_bytes() as usize,
        max_spool_bytes: 256 << 20, max_materialized_bytes: 256 << 20, max_journal_bytes: 1 << 20,
        max_attempts: ATTEMPTS, max_work: JobWork::from_int4(planner.limits().max_model_work,
            config.max_mask_visits) }
}
pub(crate) fn fixture(hierarchy: bool, compact: bool) -> Int4SemanticQuestionDocumentJobPlanner {
    let compiler = resident::planner(hierarchy, compact, ATTEMPTS);
    let job = limits(&compiler);
    Int4SemanticQuestionDocumentJobPlanner::new(compiler, job).unwrap()
}
fn freeze<R: Serialize>(planner: &Int4SemanticQuestionDocumentJobPlanner, recipe: &R,
    source: &str, question: &str, reverse: bool) -> FrozenManifest {
    let first = serde_json::to_vec(&serde_json::json!({
        "id": "alpha", "text": source, "task_args": { "question": question }
    })).unwrap();
    let second = serde_json::to_vec(&serde_json::json!({
        "id": "beta", "text": "Bob met Alice.", "task_args": { "question": resident::SECOND }
    })).unwrap();
    let mut inputs = [JobInput { id: "alpha", original: &first, normalized: &first },
        JobInput { id: "beta", original: &second, normalized: &second }];
    if reverse { inputs.reverse(); }
    FrozenManifest::freeze(&JobSecret::from_bytes([7; 32]), JobContract {
        job_id: JobId([9; 16]), execution: planner.execution_identity(), recipe,
        limits: planner.job_limits() }, inputs, &mut Continue).unwrap()
}
fn validate(planner: &Int4SemanticQuestionDocumentBatchPlanner, config: Int4QuestionDocumentBatchConfig,
    work: Int4SemanticSourceDocumentBatchLimits, job: JobLimits) -> Result<(), BatchFault> {
    check_declaration(config, planner.options(), planner.document_encoding(), planner.encoding_work_limits(), work, job)
}
fn axis(work: &mut Int4Work, index: usize) -> &mut u64 {
    match index { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn both_complete_answer_modes_bind_real_compilers_without_private_question_defaults() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Int4SemanticQuestionDocumentJobPlanner>();
    for hierarchy in [false, true] { for compact in [false, true] {
        let planner = fixture(hierarchy, compact);
        planner.check_job_limits(planner.job_limits()).unwrap();
        let recipe = serde_json::to_value(planner.job_recipe()).unwrap();
        assert_eq!(recipe["execution"], INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_EXECUTION);
        assert_eq!(recipe["resident_execution"], INT4_SEMANTIC_QUESTION_DOCUMENT_CORPUS_EXECUTION);
        assert_eq!(recipe["semantic_document_execution"], INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION);
        assert_eq!(recipe["semantic_scope"], SEMANTIC_SOURCE_DOCUMENT_SCOPE);
        assert_eq!(recipe["source_identity"], serde_json::to_value(planner.execution_identity()).unwrap());
        assert_eq!(recipe["judge_identity"], serde_json::to_value(planner.judge_identity()).unwrap());
        assert_eq!(recipe["generation"]["hierarchy"].is_null(), !hierarchy);
        assert!(!recipe["generation"]["synthesis"].is_null());
        assert!(recipe["generation"]["source"]["defaults"].is_null());
        assert_eq!(recipe["document_encoding_work_limits"].is_null(), !compact);
        assert_eq!(recipe["invocation_encoding_work_limits"].is_null(), !compact);
        assert_eq!(recipe["encoding_scope"], ENCODING_SCOPE);
        assert_eq!(recipe["auxiliary_policy"], AUXILIARY_POLICY);
        assert!(recipe.get("compute_threads").is_none());
        let text = serde_json::to_string(&recipe).unwrap();
        assert!(!text.contains(resident::FIRST));
        assert!(!text.contains(resident::SECOND));
        assert!(!text.contains(resident::SOURCE));
    } }
}

#[test]
fn private_source_question_and_population_order_are_independently_authenticated() {
    let planner = fixture(true, true);
    let recipe = planner.job_recipe();
    let baseline = freeze(&planner, recipe, resident::SOURCE, resident::FIRST, false);
    let same = freeze(&planner, recipe, resident::SOURCE, resident::FIRST, false);
    assert_eq!(baseline.binding.compare(&same.binding), Ok(()));
    for changed in [
        freeze(&planner, recipe, resident::SOURCE, resident::SECOND, false),
        freeze(&planner, recipe, "Changed original source", resident::FIRST, false),
        freeze(&planner, recipe, resident::SOURCE, resident::FIRST, true),
    ] {
        assert_eq!(baseline.binding.compare(&changed.binding), Err(JobError::Mismatch(MismatchField::Population)));
    }
}

#[test]
fn all_generation_review_and_encoding_policies_authenticate_before_resume() {
    let planner = fixture(true, true);
    let original = serde_json::to_value(planner.job_recipe()).unwrap();
    let baseline = freeze(&planner, planner.job_recipe(), resident::SOURCE, resident::FIRST, false);
    for pointer in [
        "/generation/max_question_bytes", "/generation/hierarchy/max_passes",
        "/generation/source/planning/compiler/max_transitions", "/generation/mapping/max_trie_node_visits",
        "/generation/max_map_verification/max_scan_steps", "/generation/max_verification/max_fields",
        "/options/judge_policy/minimum_candidate_weight_ppm", "/judge_planning/per_head/max_projected_logits",
        "/review/chunks/max_chunk_bytes", "/document_encoding_work_limits/max_pair_checks",
        "/invocation_encoding_work_limits/max_pair_bytes",
    ] {
        let mut changed = original.clone();
        let value = changed.pointer_mut(pointer).expect("recipe policy omitted");
        *value = serde_json::Value::from(value.as_u64().unwrap() + 1);
        assert_eq!(baseline.binding.compare(&freeze(&planner, &changed, resident::SOURCE, resident::FIRST, false).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)), "{pointer}");
    }
}

#[test]
fn only_current_owned_preparation_can_debit_complete_native_review_work() {
    let planner = fixture(true, true);
    let before = serde_json::to_vec(planner.job_recipe()).unwrap();
    let prepared = resident::prepare(planner.batch_planner(), resident::FIRST);
    let expected = JobWork::from_int4(planner.batch_planner().options().max_model_work,
        prepared.reserved_mask_visits());
    assert_eq!(planner.recipe.durable_work(&prepared).unwrap(), expected);
    assert!(expected.model.forward_positions > prepared.source_reserved_work().forward_positions);
    let foreign = fixture(true, true);
    assert_eq!(foreign.recipe.durable_work(&prepared).err().unwrap().fault.code, BatchCode::Admission);
    let weak = Arc::downgrade(&prepared);
    drop(prepared);
    assert!(weak.upgrade().is_some());
    let previous = weak.upgrade().unwrap();
    let next = resident::prepare(planner.batch_planner(), resident::SECOND);
    assert_eq!(planner.recipe.durable_work(&previous).err().unwrap().fault.code, BatchCode::Admission);
    planner.recipe.durable_work(&next).unwrap();
    assert_ne!(previous.execution_identities(), next.execution_identities());
    assert_eq!(before, serde_json::to_vec(planner.job_recipe()).unwrap());
    drop(previous);
    assert!(weak.upgrade().is_none());
}

#[test]
fn all_six_journal_axes_and_source_native_authority_match_exactly() {
    let planner = fixture(false, false);
    let compiler = planner.batch_planner();
    for selected in 0..6 { for increase in [false, true] {
        let mut job = planner.job_limits();
        if selected == 5 {
            if increase { job.max_work.mask_node_visits += 1; } else { job.max_work.mask_node_visits -= 1; }
        } else {
            let mut model = job.max_work.int4_model_work();
            if increase { *axis(&mut model, selected) += 1; } else { *axis(&mut model, selected) -= 1; }
            job.max_work = JobWork::from_int4(model, job.max_work.mask_node_visits);
        }
        assert!(check_job_limits(compiler, job).is_err());
    } }
    for selected in 0..5 {
        let mut config = *compiler.config();
        *axis(&mut config.max_model_work, selected) -= 1;
        assert!(validate(compiler, config, compiler.limits(), planner.job_limits()).is_err());
    }
    let mut job = planner.job_limits(); job.max_result_bytes -= 1;
    assert!(check_job_limits(compiler, job).is_err());
    let mut job = planner.job_limits(); job.max_id_bytes = 257;
    assert!(check_job_limits(compiler, job).is_err());
}

#[test]
fn both_verification_pools_cover_every_durable_attempt_and_encoding_keeps_its_declared_scope() {
    for hierarchy in [false, true] {
        let planner = fixture(hierarchy, true);
        let compiler = planner.batch_planner();
        for selected in 0..6 {
            let mut config = *compiler.config();
            match selected { 0 => config.max_map_verification.max_fields -= 1,
                1 => config.max_map_verification.max_matches -= 1,
                2 => config.max_map_verification.max_scan_steps -= 1,
                3 => config.max_verification.max_fields -= 1,
                4 => config.max_verification.max_matches -= 1,
                _ => config.max_verification.max_scan_steps -= 1 }
            assert!(validate(compiler, config, compiler.limits(), planner.job_limits()).is_err());
        }
        let mut more_attempts = planner.job_limits(); more_attempts.max_attempts += 1;
        assert!(check_job_limits(compiler, more_attempts).is_err());
        let mut work = compiler.limits(); work.max_encoding_work = None;
        assert!(validate(compiler, *compiler.config(), work, planner.job_limits()).is_err());
        let mut work = compiler.limits();
        let mut short = compiler.encoding_work_limits().unwrap(); short.max_pair_checks -= 1;
        work.max_encoding_work = Some(short);
        assert!(validate(compiler, *compiler.config(), work, planner.job_limits()).is_err());
    }
}

#[test]
fn one_private_input_cap_covers_source_and_question_together_before_storage_or_preparation() {
    let planner = fixture(false, false);
    let compiler = planner.batch_planner();
    let config = compiler.config();
    let mut job = planner.job_limits();
    job.max_input_bytes_per_item = config.mapping.chunks.max_input_bytes + config.max_question_bytes - 1;
    assert!(job.max_input_bytes_per_item >= config.mapping.chunks.max_input_bytes);
    assert!(job.max_input_bytes_per_item >= config.max_question_bytes);
    assert!(check_job_limits(compiler, job).is_err());
    let mut invalid = *config; invalid.max_question_bytes = usize::MAX;
    assert!(validate(compiler, invalid, compiler.limits(), planner.job_limits()).is_err());
    let input = BatchDocument { id: "first".to_owned(), text: resident::SOURCE.to_owned(),
        task_args: Some(QuestionDocumentArgs { question: resident::FIRST.to_owned() }) };
    planner.recipe.checked_document(input).unwrap();
    let input = BatchDocument { id: "first".to_owned(), text: resident::SOURCE.to_owned(), task_args: None };
    assert_eq!(planner.recipe.checked_document(input).err().unwrap().fault.code, BatchCode::Planning);
    let input = BatchDocument { id: "first".to_owned(),
        text: "s".repeat(planner.job_limits().max_input_bytes_per_item),
        task_args: Some(QuestionDocumentArgs { question: "q".to_owned() }) };
    assert_eq!(planner.recipe.checked_document(input).err().unwrap().fault.code, BatchCode::DocumentLimit);
}
