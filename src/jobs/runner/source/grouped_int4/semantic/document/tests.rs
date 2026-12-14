//! Genuine pinned compiler/owner fixtures and authenticated recipe checks.
//! No native forward, model-quality evidence or filesystem crash claim.
use super::*;
use crate::{
    batch::source::grouped_int4::document::semantic::corpus::tests as resident,
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField},
    native_engine::decode::DecodeCancellationKind,
};

const ATTEMPTS: u64 = 2;
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
pub(crate) fn limits(planner: &Int4SemanticSourceDocumentBatchPlanner) -> JobLimits {
    JobLimits { max_items: 2, max_id_bytes: 128,
        max_input_bytes_per_item: planner.factory().document_limits().chunks.max_input_bytes + 1024,
        max_snapshot_bytes: 1 << 20, max_result_bytes: planner.max_result_bytes() as usize,
        max_spool_bytes: 256 << 20, max_materialized_bytes: 256 << 20, max_journal_bytes: 1 << 20,
        max_attempts: ATTEMPTS, max_work: JobWork::from_int4(planner.limits().max_model_work,
            planner.factory().run_limits().max_mask_visits) }
}
pub(crate) fn fixture(mode: usize, compact: bool) -> Int4SemanticSourceDocumentJobPlanner {
    let compiler = resident::planner(mode, compact, ATTEMPTS);
    let job = limits(&compiler);
    Int4SemanticSourceDocumentJobPlanner::new(compiler, job).unwrap()
}
fn freeze<R: Serialize>(planner: &Int4SemanticSourceDocumentJobPlanner, recipe: &R, reverse: bool)
    -> FrozenManifest {
    let first = br#"{"id":"alpha","text":"Alice met Bob. PRIVATE_ORIGINAL"}"#;
    let second = br#"{"id":"beta","text":"Bob met Alice.","task_args":{}}"#;
    let mut inputs = [JobInput { id: "alpha", original: first, normalized: first },
        JobInput { id: "beta", original: second, normalized: second }];
    if reverse { inputs.reverse(); }
    FrozenManifest::freeze(&JobSecret::from_bytes([7; 32]), JobContract {
        job_id: JobId([9; 16]), execution: planner.execution_identity(), recipe,
        limits: planner.job_limits() }, inputs, &mut Continue).unwrap()
}
fn validate(planner: &Int4SemanticSourceDocumentBatchPlanner, source: Int4SourceDocumentBatchLimits,
    work: Int4SemanticSourceDocumentBatchLimits, job: JobLimits) -> Result<(), BatchFault> {
    check_declaration(planner.factory().task(), planner.factory().document_limits(), source,
        planner.options(), planner.document_encoding(), planner.encoding_work_limits(), work, job)
}
fn axis(work: &mut Int4Work, index: usize) -> &mut u64 {
    match index { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn all_final_result_modes_bind_actual_compilers_and_every_encoding_scope() {
    for mode in 0..5 { for compact in [false, true] {
        let planner = fixture(mode, compact);
        planner.check_job_limits(planner.job_limits()).unwrap();
        let recipe = serde_json::to_value(planner.job_recipe()).unwrap();
        assert_eq!(recipe["execution"], INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION);
        assert_eq!(recipe["resident_execution"], INT4_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION);
        assert_eq!(recipe["semantic_document_execution"], INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION);
        assert_eq!(recipe["semantic_scope"], SEMANTIC_SOURCE_DOCUMENT_SCOPE);
        assert_eq!(recipe["source_identity"], serde_json::to_value(planner.execution_identity()).unwrap());
        assert_eq!(recipe["judge_identity"], serde_json::to_value(planner.judge_identity()).unwrap());
        assert_eq!(recipe["settings"]["generation_execution"], planner.batch_planner().factory().task().execution());
        assert_eq!(recipe["settings"]["document_encoding_work_limits"].is_null(), !compact);
        assert_eq!(recipe["settings"]["invocation_encoding_work_limits"].is_null(), !compact);
        assert_eq!(recipe["encoding_scope"], ENCODING_SCOPE);
        assert_eq!(recipe["auxiliary_policy"], AUXILIARY_POLICY);
        assert!(recipe.get("compute_threads").is_none());
        let private = serde_json::to_string(&recipe).unwrap();
        assert_eq!(private.contains("PRIVATE_QUESTION"), mode >= 3);
        assert!(!serde_json::to_string(planner.execution_identity()).unwrap().contains("PRIVATE_QUESTION"));
        assert!(!private.contains("PRIVATE_ORIGINAL"));
    } }
}

#[test]
fn exact_question_review_policy_tokenizer_limits_and_population_order_authenticate_on_resume() {
    let planner = fixture(4, true);
    let original = serde_json::to_value(planner.job_recipe()).unwrap();
    let baseline = freeze(&planner, planner.job_recipe(), false);
    assert_eq!(baseline.binding.compare(&freeze(&planner, &original, false).binding), Ok(()));
    for pointer in [
        "/settings/task/request/question/question", "/settings/options/judge_policy/minimum_candidate_weight_ppm",
        "/settings/judge_planning/per_head/max_projected_logits", "/settings/review/chunks/max_chunk_bytes",
        "/settings/mapping/max_trie_node_visits", "/settings/planning/compiler/max_transitions",
        "/settings/document_encoding_work_limits/max_pair_checks",
        "/settings/invocation_encoding_work_limits/max_pair_bytes", "/settings/task/limits/max_passes",
    ] {
        let mut changed = original.clone();
        let value = changed.pointer_mut(pointer).expect("recipe setting omitted");
        if value.is_string() { *value = serde_json::Value::String("Changed private question".to_owned()); }
        else { *value = serde_json::Value::from(value.as_u64().unwrap() + 1); }
        assert_eq!(baseline.binding.compare(&freeze(&planner, &changed, false).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)), "{pointer}");
    }
    assert_eq!(baseline.binding.compare(&freeze(&planner, planner.job_recipe(), true).binding),
        Err(JobError::Mismatch(MismatchField::Population)));
}

#[test]
fn prepared_owner_is_exact_full_combined_work_is_debited_and_private_input_never_changes_recipe() {
    let planner = fixture(4, true);
    let before = serde_json::to_vec(planner.job_recipe()).unwrap();
    let prepared = resident::prepare(planner.batch_planner(), "Alice met Bob. PRIVATE_ORIGINAL");
    let expected = JobWork::from_int4(planner.batch_planner().options().max_model_work,
        prepared.reserved_mask_visits());
    assert_eq!(planner.recipe.durable_work(&prepared).unwrap(), expected);
    assert!(expected.model.forward_positions > prepared.source_reserved_work().forward_positions);
    assert_eq!(before, serde_json::to_vec(planner.job_recipe()).unwrap());
    let foreign = fixture(4, true);
    assert_eq!(foreign.recipe.durable_work(&prepared).err().unwrap().fault.code, BatchCode::Admission);
    let weak = Arc::downgrade(&prepared);
    drop(prepared);
    assert!(weak.upgrade().is_some());
    let previous = weak.upgrade().unwrap();
    let next = resident::prepare(planner.batch_planner(), "Bob met Carol.");
    assert_eq!(planner.recipe.durable_work(&previous).err().unwrap().fault.code, BatchCode::Admission);
    planner.recipe.durable_work(&next).unwrap();
    assert_eq!(before, serde_json::to_vec(planner.job_recipe()).unwrap());
}

#[test]
fn every_journal_axis_and_source_native_ceiling_match_exactly() {
    let planner = fixture(1, false);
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
        let mut source = compiler.factory().run_limits();
        *axis(&mut source.max_model_work, selected) -= 1;
        assert!(validate(compiler, source, compiler.limits(), planner.job_limits()).is_err());
    }
    let mut job = planner.job_limits(); job.max_input_bytes_per_item = compiler.factory().document_limits().chunks.max_input_bytes - 1;
    assert!(check_job_limits(compiler, job).is_err());
    let mut job = planner.job_limits(); job.max_result_bytes -= 1;
    assert!(check_job_limits(compiler, job).is_err());
    let mut job = planner.job_limits(); job.max_id_bytes = 257;
    assert!(check_job_limits(compiler, job).is_err());
}

#[test]
fn auxiliary_work_covers_every_attempt_and_compact_preparation_cannot_renew_it() {
    for mode in 0..5 {
        let planner = fixture(mode, true);
        let compiler = planner.batch_planner();
        for selected in 0..3 {
            let mut source = compiler.factory().run_limits();
            match selected { 0 => source.max_verification.max_fields -= 1,
                1 => source.max_verification.max_matches -= 1, _ => source.max_verification.max_scan_steps -= 1 }
            assert!(validate(compiler, source, compiler.limits(), planner.job_limits()).is_err());
        }
        if mode == 0 {
            let mut source = compiler.factory().run_limits(); source.max_summary_scan_steps -= 1;
            assert!(validate(compiler, source, compiler.limits(), planner.job_limits()).is_err());
        }
        let mut more_attempts = planner.job_limits(); more_attempts.max_attempts += 1;
        assert!(check_job_limits(compiler, more_attempts).is_err());
        let mut work = compiler.limits(); work.max_encoding_work = None;
        assert!(validate(compiler, compiler.factory().run_limits(), work, planner.job_limits()).is_err());
        let mut work = compiler.limits();
        let mut short = compiler.encoding_work_limits().unwrap(); short.max_pair_checks -= 1;
        work.max_encoding_work = Some(short);
        assert!(validate(compiler, compiler.factory().run_limits(), work, planner.job_limits()).is_err());
    }
}
