//! Real pinned factory/seal checks and labeled storage fixtures. These tests
//! define durable contracts without claiming native inference, factual quality
//! or filesystem crash certification.
use super::*;
use std::{cell::{Cell, RefCell}, fs, os::unix::fs::DirBuilderExt, path::PathBuf, rc::Rc,
    sync::atomic::{AtomicU64, Ordering}};
use crate::{
    batch::source::quantized::{summary::Int8SummaryDocumentBatchPlanner,
        question::Int8QuestionDocumentBatchPlanner,
        semantic::document::tests as resident},
    canonjson,
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField,
        InputRetentionLimits, TailPolicy, runner::{JobRunner, JobRunError}},
    native_engine::{artifact_bridge::ArtifactIdentity, decode::DecodeCancellationKind},
    tasks::{judge::JudgePlanner, source_planning::SourceTaskPlanner},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls},
};

const MODES: [(bool, usize); 5] = [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1)];
const ATTEMPTS: u64 = 3;
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
#[derive(Clone)]
struct Declaration {
    config: Int8SemanticSourceDocumentConfig,
    options: Int8SourceSemanticOptions,
    judge: JudgeLimits,
    review: Int8FaithfulnessMapLimits,
    encoding: UntrustedEncoding,
    document_encoding: Option<SafeBpeWorkLimits>,
    work: Int8SemanticSourceDocumentBatchLimits,
    identity: ExecutionIdentity,
}
fn scale_work(work: Int8Work, n: u64) -> Int8Work {
    let mut total = Int8Work::default();
    for _ in 0..n { total = total.checked_add(work).unwrap(); }
    total
}
fn scale_verification(per: GroundingBudget, n: u64) -> GroundingBudget {
    let count = usize::try_from(n).unwrap();
    GroundingBudget { max_fields: per.max_fields.checked_mul(count).unwrap(),
        max_matches: per.max_matches.checked_mul(count).unwrap(),
        max_scan_steps: per.max_scan_steps.checked_mul(n).unwrap() }
}
fn declaration(question: bool, mode: usize, compact: bool) -> Declaration {
    let original = resident::fixture(question, mode, compact);
    let mut config = original.config();
    let total = scale_work(original.options().max_model_work, ATTEMPTS);
    match &mut config {
        Int8SemanticSourceDocumentConfig::Summary(c) => {
            c.max_model_work = total;
            c.max_mask_visits = c.mapping.max_mask_visits.checked_mul(ATTEMPTS).unwrap();
            c.max_verification = scale_verification(c.source_verification_reservation().unwrap(), ATTEMPTS);
            c.max_synthesis_verification = scale_verification(c.synthesis_verification_reservation(), ATTEMPTS);
            c.max_summary_scan_steps = c.summary_scan_reservation().checked_mul(ATTEMPTS).unwrap();
        }
        Int8SemanticSourceDocumentConfig::Question(c) => {
            c.max_model_work = total;
            c.max_mask_visits = c.mapping.max_mask_visits.checked_mul(ATTEMPTS).unwrap();
            c.max_verification = scale_verification(c.verification, ATTEMPTS);
        }
    }
    let document_encoding = original.encoding_work_limits();
    let max_encoding_work = document_encoding.map(|per| SafeBpeWorkLimits {
        max_input_bytes: per.max_input_bytes.checked_mul(ATTEMPTS).unwrap(),
        max_output_tokens: per.max_output_tokens.checked_mul(ATTEMPTS).unwrap(),
        max_pair_checks: per.max_pair_checks.checked_mul(ATTEMPTS).unwrap(),
        max_pair_bytes: per.max_pair_bytes.checked_mul(ATTEMPTS).unwrap(),
    });
    Declaration { config, options: original.options().clone(), judge: original.judge_planning_limits(),
        review: original.review_limits(), encoding: original.document_encoding().clone(), document_encoding,
        work: Int8SemanticSourceDocumentBatchLimits { max_model_work: total, max_encoding_work },
        identity: original.base_execution_identity().clone() }
}
fn build(d: Declaration) -> Int8SemanticSourceDocumentJobPlanner {
    let registry = pinned_controls::pinned().unwrap();
    let controls = registry.template_controls();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let source = Arc::new(SourceTaskPlanner::pinned(controls, eos).unwrap());
    let mut identity = d.identity;
    identity.tokenizer_digest = source.tokenizer_digest(); identity.template_digest = *source.template_digest();
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: identity.source_revision.clone(),
        recipe_id: identity.quant_recipe.clone(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: identity.logical_model_digest.to_hex() };
    let judge = Arc::new(JudgePlanner::pinned(controls, eos).unwrap()
        .with_document_encoding(d.encoding.clone()).unwrap());
    let judge_identity = |source: &ExecutionIdentity| {
        let mut identity = source.clone(); identity.task_spec = "judge-v1".to_owned();
        identity.tokenizer_digest = judge.tokenizer_digest(); identity.template_digest = *judge.template_digest(); identity
    };
    let compiler = match d.config {
        Int8SemanticSourceDocumentConfig::Summary(config) => {
            let factory = Int8SummaryDocumentBatchPlanner::for_model(&model, source, identity, config).unwrap();
            let factory = if let Some(total) = d.document_encoding {
                factory.with_map_document_encoding(d.encoding.clone(), total).unwrap()
            } else { factory };
            let identity = judge_identity(factory.execution_identity());
            Int8SemanticSourceDocumentBatchPlanner::summary(Arc::new(factory), judge, identity,
                d.judge, d.options, d.review, d.work).unwrap()
        }
        Int8SemanticSourceDocumentConfig::Question(config) => {
            let factory = Int8QuestionDocumentBatchPlanner::for_model(&model, source, identity, config).unwrap();
            let factory = if let Some(total) = d.document_encoding {
                factory.with_map_document_encoding(d.encoding.clone(), total).unwrap()
            } else { factory };
            let identity = judge_identity(factory.execution_identity());
            Int8SemanticSourceDocumentBatchPlanner::question(Arc::new(factory), judge, identity,
                d.judge, d.options, d.review, d.work).unwrap()
        }
    };
    let limits = limits(&compiler);
    Int8SemanticSourceDocumentJobPlanner::new(Arc::new(compiler), limits).unwrap()
}
/// Shared host fixture funds every permitted attempt using real public
/// constructors, actual compilers and the existing opaque document seals.
pub(crate) fn fixture(question: bool, mode: usize, compact: bool) -> Int8SemanticSourceDocumentJobPlanner {
    build(declaration(question, mode, compact))
}
pub(crate) fn limits(compiler: &Int8SemanticSourceDocumentBatchPlanner) -> JobLimits {
    let c = compiler.config();
    JobLimits { max_items: 2, max_id_bytes: 128,
        max_input_bytes_per_item: c.source_bytes().checked_add(c.question_bytes()).unwrap() + 1024,
        max_snapshot_bytes: 1 << 20, max_result_bytes: compiler.max_result_bytes() as usize,
        max_spool_bytes: 256 << 20, max_materialized_bytes: 256 << 20, max_journal_bytes: 1 << 20,
        max_attempts: ATTEMPTS, max_work: JobWork { model: compiler.limits().max_model_work,
            mask_node_visits: c.max_mask_visits() } }
}
fn matches(p: &Int8SemanticSourceDocumentJobPlanner, d: &Declaration) -> Result<bool, BatchFault> {
    p.matches_declaration(d.config, &d.options, d.judge, d.review, &d.encoding, d.document_encoding, d.work)
}
fn native_axis(work: &mut Int8Work, n: usize) -> &mut u64 {
    match n { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}
fn encoding_axis(work: &mut SafeBpeWorkLimits, n: usize) -> &mut u64 {
    match n { 0 => &mut work.max_input_bytes, 1 => &mut work.max_output_tokens,
        2 => &mut work.max_pair_checks, _ => &mut work.max_pair_bytes }
}
fn validate(d: &Declaration, job: JobLimits) -> Result<(), BatchFault> {
    check_job_limits(d.config, &d.options, &d.encoding, d.document_encoding, d.work, job)
}
fn key() -> JobSecret { JobSecret::from_bytes([7; 32]) }
fn inputs(question: bool) -> [JobInput<'static>; 2] {
    let (a, b): (&[u8], &[u8]) = if question {
        (br#"{"id":"alpha","text":"Alice met Bob.","task_args":{"question":"Who met Bob? PRIVATE_QUESTION"}}"#,
         br#"{"id":"beta","text":"Bob met Alice.","task_args":{"question":"Who met Alice?"}}"#)
    } else {
        (br#"{"id":"alpha","text":"Alice met Bob."}"#,
         br#"{"id":"beta","text":"Bob met Alice.","task_args":{}}"#)
    };
    [JobInput { id: "alpha", original: a, normalized: a },
        JobInput { id: "beta", original: b, normalized: b }]
}
fn freeze(p: &Int8SemanticSourceDocumentJobPlanner, population: [JobInput<'static>; 2]) -> FrozenManifest {
    FrozenManifest::freeze(&key(), JobContract { job_id: JobId([9; 16]), execution: p.execution_identity(),
        recipe: p.job_recipe(), limits: p.job_limits() }, population, &mut Continue).unwrap()
}

#[test]
fn all_complete_modes_bind_generation_review_and_actual_compilers() {
    for (question, mode) in MODES { for compact in [false, true] {
        let p = fixture(question, mode, compact); p.check_job_limits(p.job_limits()).unwrap();
        assert!(matches(&p, &declaration(question, mode, compact)).unwrap());
        let recipe = serde_json::to_value(p.job_recipe()).unwrap();
        assert_eq!(recipe["execution"], INT8_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION);
        assert_eq!(recipe["resident_execution"], INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION);
        assert_eq!(recipe["source_identity"], serde_json::to_value(p.execution_identity()).unwrap());
        assert_eq!(recipe["judge_identity"], serde_json::to_value(p.judge_identity()).unwrap());
        assert_eq!(recipe["job"], serde_json::to_value(p.job_limits()).unwrap());
        assert_eq!(recipe["settings"]["generation"]["task"], if question { "question" } else { "summary" });
        let execution = match (question, mode) {
            (true, 0) => INT8_QUESTION_SYNTHESIS_EXECUTION, (true, _) => INT8_QUESTION_HIERARCHY_EXECUTION,
            (false, 0) => INT8_CORPUS_SUMMARY_EXECUTION, (false, 1) => INT8_SUMMARY_SYNTHESIS_EXECUTION,
            (false, _) => INT8_SUMMARY_HIERARCHY_EXECUTION,
        };
        assert_eq!(recipe["settings"]["generation"]["execution"], execution);
        assert_eq!(recipe["semantic_calibration"], SOURCE_SEMANTIC_CALIBRATION);
        assert_eq!(recipe["reservation_policy"], RESERVATION_POLICY);
        assert_eq!(recipe["auxiliary_policy"], AUXILIARY_POLICY);
        assert_eq!(recipe["encoding_scope"], ENCODING_SCOPE);
        assert_eq!(recipe["settings"]["document_encoding_work_limits"].is_null(), !compact);
        assert_eq!(recipe["settings"]["invocation_encoding_work_limits"].is_null(), !compact);
        assert!(recipe.get("prefill").is_none() && recipe.get("compute_threads").is_none());
    } }
}

#[test]
fn actual_owner_survives_consumption_without_serializing_private_current_input() {
    let p = fixture(true, 1, true);
    let before = canonjson::canonical_bytes(p.job_recipe()).unwrap();
    let compiler = p.retain_compiler();
    let recipe = p.retain_recipe();
    assert!(Arc::ptr_eq(&compiler, &recipe.compiler));
    let prepared = resident::prepared(&compiler);
    assert_eq!(canonjson::canonical_bytes(p.job_recipe()).unwrap(), before);
    let wire = String::from_utf8(before).unwrap();
    assert!(!wire.contains("PRIVATE_QUESTION") && !wire.contains("private-id"));
    let weak = Arc::downgrade(&prepared); drop(prepared); drop(p);
    assert!(weak.upgrade().is_some());
    assert!(compiler.retained_input_capacity_bytes().unwrap() > 0);
    drop(compiler);
    assert!(weak.upgrade().is_some());
    drop(recipe);
    assert!(weak.upgrade().is_none());
}

#[test]
fn complete_combined_grant_and_original_masks_are_sealed_before_durable_debit() {
    for (question, mode) in MODES {
        let p = fixture(question, mode, false);
        let prepared = resident::prepared(p.batch_planner());
        assert_eq!(p.recipe.durable_work(&prepared).unwrap(), JobWork {
            model: p.batch_planner().options().max_model_work, mask_node_visits: prepared.reserved_mask_visits() });
        assert_ne!(prepared.source_reserved_work(), prepared.model_work());
        let other = fixture(question, mode, false);
        assert_eq!(other.recipe.durable_work(&prepared).err().unwrap().fault.code, BatchCode::Admission);
        let replacement = resident::prepared(p.batch_planner());
        assert_eq!(p.recipe.durable_work(&prepared).err().unwrap().fault.code, BatchCode::Admission);
        p.recipe.durable_work(&replacement).unwrap();
    }
}

#[test]
fn equal_memory_semantic_policy_and_every_nested_generation_setting_are_authenticated() {
    for (question, mode) in MODES {
        let d = declaration(question, mode, false); let p = build(d.clone());
        for axis in 0..9 {
            let mut changed = d.clone();
            match axis {
                0 => changed.options.judge_policy.minimum_candidate_weight_ppm += 1,
                1 => changed.options.judge_policy.minimum_margin_milli += 1,
                2 => changed.review.chunks.max_tokenizer_calls += 1,
                3 => changed.judge.max_total_candidate_tokens += 1,
                4 => match &mut changed.config {
                    Int8SemanticSourceDocumentConfig::Summary(c) => c.options.max_bullet_scalars -= 1,
                    Int8SemanticSourceDocumentConfig::Question(c) => c.options.max_answer_scalars -= 1,
                },
                5 => match &mut changed.config {
                    Int8SemanticSourceDocumentConfig::Summary(c) => c.mapping.reduction.reduce_fan_in += 1,
                    Int8SemanticSourceDocumentConfig::Question(c) => c.mapping.reduction.reduce_fan_in += 1,
                },
                6 => match &mut changed.config {
                    Int8SemanticSourceDocumentConfig::Summary(c) => c.planning.compiler.max_transitions += 1,
                    Int8SemanticSourceDocumentConfig::Question(c) => c.planning.compiler.max_transitions += 1,
                },
                7 => match &mut changed.config {
                    Int8SemanticSourceDocumentConfig::Summary(c) => c.synthesis_options.max_bullet_scalars -= 1,
                    Int8SemanticSourceDocumentConfig::Question(c) => c.synthesis.as_mut().unwrap().max_evidence_bytes -= 1,
                },
                _ => changed.review.max_retained_result_bytes += 1,
            }
            assert!(!matches(&p, &changed).unwrap(), "question={question} mode={mode} axis={axis}");
        }
        let mut changed = d; changed.options.judge_policy.minimum_candidate_weight_ppm += 1;
        let changed = build(changed);
        assert_eq!(freeze(&p, inputs(question)).binding.compare(&freeze(&changed, inputs(question)).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)));
    }
}

#[test]
fn compact_call_document_and_invocation_work_remain_distinct_authenticated_scopes() {
    for question in [false, true] {
        let d = declaration(question, 1, true); let p = build(d.clone());
        for n in 0..12 {
            let mut changed = d.clone();
            if n < 4 {
                let UntrustedEncoding::SafeBpeV1(call) = &mut changed.encoding else { unreachable!() };
                match n { 0 => call.max_input_bytes -= 1, 1 => call.max_output_tokens -= 1,
                    2 => call.max_pair_checks -= 1, _ => call.max_pair_bytes -= 1 }
            } else if n < 8 { *encoding_axis(changed.document_encoding.as_mut().unwrap(), n - 4) -= 1; }
            else { *encoding_axis(changed.work.max_encoding_work.as_mut().unwrap(), n - 8) -= 1; }
            assert!(!matches(&p, &changed).unwrap(), "question={question} axis={n}");
        }
        let mut absent = d.clone(); absent.work.max_encoding_work = None;
        assert!(validate(&absent, p.job_limits()).is_err());
        let mut bytes = declaration(question, 1, false);
        bytes.work.max_encoding_work = d.work.max_encoding_work;
        assert!(validate(&bytes, p.job_limits()).is_err());
    }
}

#[test]
fn source_and_combined_native_lifetimes_and_generation_masks_match_the_journal_exactly() {
    for question in [false, true] {
        let d = declaration(question, 1, false); let p = build(d.clone());
        for n in 0..6 {
            let mut job = p.job_limits();
            if n < 5 { *native_axis(&mut job.max_work.model, n) -= 1; }
            else { job.max_work.mask_node_visits -= 1; }
            assert!(validate(&d, job).is_err(), "journal axis={n}");
        }
        for n in 0..5 {
            let mut changed = d.clone();
            match &mut changed.config {
                Int8SemanticSourceDocumentConfig::Summary(c) => *native_axis(&mut c.max_model_work, n) -= 1,
                Int8SemanticSourceDocumentConfig::Question(c) => *native_axis(&mut c.max_model_work, n) -= 1,
            }
            assert!(validate(&changed, p.job_limits()).is_err(), "source-only axis={n}");
        }
        let mut job = p.job_limits(); job.max_input_bytes_per_item = d.config.source_bytes() + d.config.question_bytes() - 1;
        assert!(validate(&d, job).is_err());
        let mut job = p.job_limits(); job.max_result_bytes -= 1;
        assert!(validate(&d, job).is_err());
        let mut job = p.job_limits(); job.max_id_bytes = 257;
        assert!(validate(&d, job).is_err());
    }
}

#[test]
fn every_auxiliary_verification_axis_and_reducer_scan_is_funded_for_all_attempts() {
    for (question, mode) in MODES {
        let d = declaration(question, mode, false); let p = build(d.clone());
        for n in 0..3 {
            let mut changed = d.clone();
            let cap = match &mut changed.config {
                Int8SemanticSourceDocumentConfig::Summary(c) => &mut c.max_verification,
                Int8SemanticSourceDocumentConfig::Question(c) => &mut c.max_verification,
            };
            match n { 0 => cap.max_fields -= 1, 1 => cap.max_matches -= 1, _ => cap.max_scan_steps -= 1 }
            assert!(validate(&changed, p.job_limits()).is_err(), "question={question} mode={mode} axis={n}");
        }
        if !question && mode > 0 {
            for n in 0..3 {
                let mut changed = d.clone();
                let Int8SemanticSourceDocumentConfig::Summary(c) = &mut changed.config else { unreachable!() };
                match n { 0 => c.max_synthesis_verification.max_fields -= 1,
                    1 => c.max_synthesis_verification.max_matches -= 1,
                    _ => c.max_synthesis_verification.max_scan_steps -= 1 }
                assert!(validate(&changed, p.job_limits()).is_err(), "synthesis axis={n}");
            }
        }
        if !question && mode == 0 {
            let mut changed = d.clone();
            let Int8SemanticSourceDocumentConfig::Summary(c) = &mut changed.config else { unreachable!() };
            c.max_summary_scan_steps -= 1;
            assert!(validate(&changed, p.job_limits()).is_err());
        }
        let mut overflow = p.job_limits(); overflow.max_attempts = i64::MAX as u64;
        assert!(validate(&d, overflow).is_err());
        let mut changed_attempts = p.job_limits(); changed_attempts.max_attempts += 1;
        assert!(p.check_job_limits(changed_attempts).is_err());
    }
}

#[test]
fn complete_original_source_and_private_question_are_both_authenticated() {
    let p = fixture(true, 0, false);
    let original = freeze(&p, inputs(true));
    for changed in [
        br#"{"id":"alpha","text":"Changed complete source.","task_args":{"question":"Who met Bob? PRIVATE_QUESTION"}}"#.as_slice(),
        br#"{"id":"alpha","text":"Alice met Bob.","task_args":{"question":"Changed private question?"}}"#.as_slice(),
    ] {
        let mut population = inputs(true);
        population[0] = JobInput { id: "alpha", original: changed, normalized: changed };
        assert!(original.binding.compare(&freeze(&p, population).binding).is_err());
    }
}

static NEXT_ROOT: AtomicU64 = AtomicU64::new(0);
struct Root(PathBuf);
impl Root {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("fnlp-int8-semantic-document-job-{}-{}",
            std::process::id(), NEXT_ROOT.fetch_add(1, Ordering::Relaxed)));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap(); Self(path)
    }
}
impl Drop for Root { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }
#[derive(Default)]
struct Events {
    prepared: RefCell<Vec<String>>, executed: RefCell<Vec<String>>,
    held: Cell<bool>, result_dropped: Cell<bool>, released: Cell<usize>,
}
struct Guard(Rc<Events>);
impl Drop for Guard {
    fn drop(&mut self) {
        assert!(self.0.result_dropped.get()); assert!(self.0.held.replace(false));
        self.0.released.set(self.0.released.get() + 1);
    }
}
#[derive(Serialize)]
struct Data { fixture: &'static str, ordinal: u64, input_id: String }
struct Output { data: Data, events: Rc<Events> }
impl Serialize for Output {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        assert!(self.events.held.get()); self.data.serialize(serializer)
    }
}
impl Drop for Output {
    fn drop(&mut self) { assert!(self.events.held.get()); self.events.result_dropped.set(true); }
}
struct Processor {
    planner: Int8SemanticSourceDocumentJobPlanner,
    events: Rc<Events>,
    fail: Option<BatchFault>,
}
impl Processor {
    fn new(planner: Int8SemanticSourceDocumentJobPlanner, events: Rc<Events>) -> Self {
        Self { planner, events, fail: None }
    }
}
fn spent(planner: &Int8SemanticSourceDocumentJobPlanner) -> JobWork {
    let masks = match planner.batch_planner().config() {
        Int8SemanticSourceDocumentConfig::Summary(c) => c.mapping.max_mask_visits,
        Int8SemanticSourceDocumentConfig::Question(c) => c.mapping.max_mask_visits,
    };
    JobWork { model: planner.batch_planner().options().max_model_work, mask_node_visits: masks }
}
impl BatchProcessor for Processor {
    type Args = SemanticSourceDocumentArgs;
    type Prepared = String;
    type Output = GuardedOutput<Output, Guard>;
    fn prepare(&mut self, input: BatchDocument<Self::Args>) -> Result<String, BatchItemFailure> {
        let question = input.task_args.and_then(|args| args.question);
        let valid = match (self.planner.batch_planner().config(), question) {
            (Int8SemanticSourceDocumentConfig::Summary(_), None) => true,
            (Int8SemanticSourceDocumentConfig::Question(_), Some(question)) => !question.is_empty(),
            _ => false,
        };
        if !valid { return Err(BatchItemFailure::reject(BatchCode::InvalidEnvelope)); }
        self.events.prepared.borrow_mut().push(input.id.clone()); Ok(input.id)
    }
    fn planned_work(&self, _: &String) -> BatchWork {
        let work = spent(&self.planner).model;
        BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: String, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, input_id: String,
        context: BatchRequestContext, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
        assert_eq!(context.epoch, 1); assert_eq!(context.input_line, context.request_seq);
        self.events.executed.borrow_mut().push(input_id.clone());
        if let Some(fault) = self.fail { return Err(BatchItemFailure::fatal(fault)); }
        assert!(!self.events.held.replace(true)); self.events.result_dropped.set(false);
        Ok(GuardedOutput::new(Output { data: Data { fixture: "semantic-document-storage-only",
            ordinal: context.request_seq, input_id }, events: Rc::clone(&self.events) }, Guard(Rc::clone(&self.events))))
    }
}
impl DurableBatchProcessor for Processor {
    type Recipe = Int8SemanticSourceDocumentJobRecipe;
    fn execution_identity(&self) -> &ExecutionIdentity { self.planner.execution_identity() }
    fn job_recipe(&self) -> &Self::Recipe { self.planner.job_recipe() }
    fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.planner.check_job_limits(limits) }
    fn durable_work(&self, _: &String) -> Result<JobWork, BatchItemFailure> { Ok(spent(&self.planner)) }
    fn max_result_bytes(&self, _: &String) -> u64 { self.planner.max_result_bytes() }
}
fn retention() -> InputRetentionLimits { InputRetentionLimits { max_spool_bytes: 1 << 20 } }

#[test]
fn original_and_retained_resume_skip_committed_documents_and_keep_guarded_fixture_bytes() {
    for question in [false, true] {
        let population = inputs(question);
        let baseline = Root::new(); let p = fixture(question, 1, false); let cap = p.job_limits();
        let mut baseline_run = JobRunner::create(&baseline.0, key(), JobId([9; 16]), cap, &population,
            Processor::new(p, Rc::new(Events::default())), &mut Continue).unwrap();
        baseline_run.run(&mut Continue).unwrap(); baseline_run.materialize_ordered(&mut Continue).unwrap();
        drop(baseline_run);
        let expected = fs::read(baseline.0.join("materialized.ndjson")).unwrap();
        for retained in [false, true] {
            let root = Root::new(); let events = Rc::new(Events::default());
            let processor = Processor::new(fixture(question, 1, false), Rc::clone(&events));
            let charge = spent(&processor.planner);
            let mut first = if retained {
                JobRunner::create_with_retained_inputs(&root.0, key(), JobId([9; 16]), cap, retention(),
                    &population, processor, &mut Continue)
            } else { JobRunner::create(&root.0, key(), JobId([9; 16]), cap, &population,
                processor, &mut Continue) }.unwrap();
            assert_eq!(first.step(&mut Continue).unwrap().unwrap().committed, 1);
            assert_eq!(events.released.get(), 1); drop(first);
            let processor = Processor::new(fixture(question, 1, false), Rc::clone(&events));
            let mut resumed = if retained {
                JobRunner::resume_with_retained_inputs(&root.0, key(), JobId([9; 16]), cap, retention(),
                    processor, TailPolicy::Refuse, &mut Continue)
            } else { JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &population,
                processor, TailPolicy::Refuse, &mut Continue) }.unwrap();
            let progress = resumed.run(&mut Continue).unwrap();
            assert_eq!((progress.committed, progress.attempts), (2, 2));
            assert_eq!(progress.reserved_work, charge.checked_add(charge).unwrap());
            resumed.materialize_ordered(&mut Continue).unwrap();
            assert!(resumed.step(&mut Continue).unwrap().is_none()); drop(resumed);
            assert_eq!(*events.prepared.borrow(), vec!["alpha", "beta"]);
            assert_eq!(*events.executed.borrow(), vec!["alpha", "beta"]);
            assert_eq!(events.released.get(), 2); assert!(!events.held.get());
            assert_eq!(fs::read(root.0.join("materialized.ndjson")).unwrap(), expected);
        }
    }
}

#[test]
fn failed_or_cancelled_review_attempt_cannot_commit_generation_and_keeps_the_full_debit() {
    let mut causes = vec![None];
    use DecodeCancellationKind::*;
    causes.extend([User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit].into_iter().map(Some));
    for question in [false, true] { for cause in &causes {
        let root = Root::new(); let population = inputs(question); let events = Rc::new(Events::default());
        let mut processor = Processor::new(fixture(question, 1, false), Rc::clone(&events));
        let cap = processor.planner.job_limits(); let charge = spent(&processor.planner);
        let fault = cause.map_or_else(|| BatchCode::Execution.into(), BatchFault::cancelled);
        processor.fail = Some(fault);
        let mut run = JobRunner::create(&root.0, key(), JobId([9; 16]), cap, &population,
            processor, &mut Continue).unwrap();
        assert_eq!(run.step(&mut Continue).err().unwrap(), JobRunError::Processor(fault));
        assert_eq!((run.progress().committed, run.progress().attempts), (0, 1));
        assert_eq!(run.progress().reserved_work, charge); drop(run);
        assert_eq!(events.released.get(), 0); assert!(!events.held.get());
        let processor = Processor::new(fixture(question, 1, false), Rc::clone(&events));
        let mut resumed = JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &population,
            processor, TailPolicy::Refuse, &mut Continue).unwrap();
        let progress = resumed.run(&mut Continue).unwrap();
        assert_eq!((progress.committed, progress.attempts), (2, 3));
        assert_eq!(progress.reserved_work, cap.max_work);
        assert_eq!(*events.executed.borrow(), vec!["alpha", "alpha", "beta"]);
    } }
}

#[test]
fn each_independent_lifetime_axis_stays_spent_after_authenticated_restart() {
    for question in [false, true] { for n in 0..6 {
        let mut d = declaration(question, 1, false);
        if n < 5 {
            let per = *native_axis(&mut d.options.max_model_work, n);
            *native_axis(&mut d.work.max_model_work, n) = per;
            match &mut d.config {
                Int8SemanticSourceDocumentConfig::Summary(c) => *native_axis(&mut c.max_model_work, n) = per,
                Int8SemanticSourceDocumentConfig::Question(c) => *native_axis(&mut c.max_model_work, n) = per,
            }
        } else {
            match &mut d.config {
                Int8SemanticSourceDocumentConfig::Summary(c) => c.max_mask_visits = c.mapping.max_mask_visits,
                Int8SemanticSourceDocumentConfig::Question(c) => c.max_mask_visits = c.mapping.max_mask_visits,
            }
        }
        let root = Root::new(); let population = inputs(question); let events = Rc::new(Events::default());
        let p = build(d.clone()); let cap = p.job_limits(); let charge = spent(&p);
        let mut processor = Processor::new(p, Rc::clone(&events)); processor.fail = Some(BatchCode::Execution.into());
        let mut run = JobRunner::create(&root.0, key(), JobId([9; 16]), cap, &population,
            processor, &mut Continue).unwrap();
        assert!(run.step(&mut Continue).is_err()); assert_eq!(run.progress().reserved_work, charge); drop(run);
        let mut resumed = JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &population,
            Processor::new(build(d), Rc::clone(&events)), TailPolicy::Refuse, &mut Continue).unwrap();
        assert_eq!(resumed.step(&mut Continue).err().unwrap(), JobRunError::Storage(JobError::WorkLimit));
        assert_eq!(resumed.progress().reserved_work, charge);
        assert_eq!(*events.executed.borrow(), vec!["alpha"], "question={question} axis={n}");
    } }
}

#[test]
fn changed_review_recipe_refuses_original_and_retained_resume_before_tail_repair() {
    use std::io::Write;
    for question in [false, true] { for retained in [false, true] {
        let root = Root::new(); let population = inputs(question); let events = Rc::new(Events::default());
        let p = fixture(question, 1, false); let cap = p.job_limits();
        let processor = Processor::new(p, Rc::clone(&events));
        let first = if retained {
            JobRunner::create_with_retained_inputs(&root.0, key(), JobId([9; 16]), cap, retention(),
                &population, processor, &mut Continue)
        } else { JobRunner::create(&root.0, key(), JobId([9; 16]), cap, &population,
            processor, &mut Continue) }.unwrap();
        drop(first);
        let mut spool = fs::OpenOptions::new().append(true).open(root.0.join("results.spool")).unwrap();
        spool.write_all(b"uncommitted complete-document tail").unwrap(); spool.sync_all().unwrap(); drop(spool);
        let before = fs::read(root.0.join("results.spool")).unwrap();
        let mut changed = declaration(question, 1, false);
        changed.options.judge_policy.minimum_margin_milli += 1;
        let processor = Processor::new(build(changed), Rc::clone(&events));
        let resumed = if retained {
            JobRunner::resume_with_retained_inputs(&root.0, key(), JobId([9; 16]), cap, retention(),
                processor, TailPolicy::DiscardUncommitted, &mut Continue)
        } else { JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &population,
            processor, TailPolicy::DiscardUncommitted, &mut Continue) };
        assert_eq!(resumed.err().unwrap(), JobRunError::Storage(JobError::Mismatch(MismatchField::Recipe)));
        assert_eq!(fs::read(root.0.join("results.spool")).unwrap(), before);
        assert!(events.prepared.borrow().is_empty() && events.executed.borrow().is_empty());
    } }
}
