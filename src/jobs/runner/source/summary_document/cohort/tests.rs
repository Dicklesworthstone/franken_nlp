//! Planning, recipe and real journal-debit regressions. No fabricated native
//! summary is committed, and these fixtures confer no model qualification.
use super::*;
use super::super::tests::{compiler, document, record, SOURCE};
use crate::{
    canonjson,
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField,
        OwnedJob, TailPolicy, summary_document::tests::{config, limits}},
    native_engine::{decode::DecodeCancellationKind, layer::NANBEIGE_HIDDEN_SIZE,
        lmhead::NANBEIGE_VOCAB_SIZE},
    tokenizer::untrusted::SafeBpeLimits,
};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct StopAfter { remaining: usize, cause: DecodeCancellationKind }
impl DecodeStepControl for StopAfter {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        if self.remaining == 0 { Some(self.cause) } else { self.remaining -= 1; None }
    }
}
fn selected(rows: usize) -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: rows } }
fn factory(mode: usize, rows: usize) -> Int8SummaryDocumentCohortJobPlanner {
    let config = config(mode);
    Int8SummaryDocumentCohortJobPlanner::new(compiler(config), limits(config), selected(rows)).unwrap()
}
fn frozen(planner: &Int8SummaryDocumentCohortJobPlanner, input: &[u8]) -> FrozenManifest {
    FrozenManifest::freeze(&JobSecret::from_bytes([7; 32]), JobContract { job_id: JobId([9; 16]),
        execution: planner.execution_identity(), recipe: planner.job_recipe(), limits: planner.job_limits() },
        [JobInput { id: "document", original: input, normalized: input }], &mut Continue).unwrap()
}

#[test]
fn all_modes_debit_selected_discovery_and_every_dense_continuation() {
    for mode in 0..3 {
        let planner = factory(mode, 4096);
        let prepared = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
        let dense = compiler(config(mode)).prepare_with_control(SOURCE.to_owned(),
            SummaryDocumentArgs::default(), &mut Continue).unwrap();
        let work = planner.durable_work(&prepared).unwrap();
        assert!(prepared.chunk_count() > 1);
        assert_eq!(prepared.chunk_count(), dense.chunk_count());
        assert_eq!(prepared.execution_identities().len(), prepared.chunk_count());
        assert_eq!(work.model, prepared.planned_work());
        assert_eq!(work.mask_node_visits, dense.reserved_mask_visits());
        let logits = (prepared.chunk_count() * 4096
            + planner.config().continuation_passes() * NANBEIGE_VOCAB_SIZE) as u64
            * u64::from(planner.task_budget().max_output_tokens);
        assert_eq!(work.model.projected_logits, logits);
        let avoided = dense.planned_work().projected_logits - logits;
        assert!(avoided > 0);
        assert_eq!(work.model.forward_positions, dense.planned_work().forward_positions);
        assert_eq!(work.model.attention_pairs, dense.planned_work().attention_pairs);
        assert_eq!(dense.planned_work().projections.dot_products - work.model.projections.dot_products, avoided);
        assert_eq!(dense.planned_work().projections.multiply_accumulates - work.model.projections.multiply_accumulates,
            avoided * NANBEIGE_HIDDEN_SIZE as u64);
        assert_eq!(planner.max_result_bytes(), config(mode).max_result_bytes()
            + crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES);
        assert_eq!(planner.max_output_tokens(), compiler(config(mode)).max_output_tokens());
    }
}

#[test]
fn dense_foreign_and_pre_encoding_preparations_never_authorize_cohort_attempts() {
    let config = config(2); let base = compiler(config);
    let dense = base.prepare_with_control(SOURCE.to_owned(), SummaryDocumentArgs::default(), &mut Continue).unwrap();
    let planner = Int8SummaryDocumentCohortJobPlanner::new(base, limits(config), selected(NANBEIGE_VOCAB_SIZE)).unwrap();
    assert_eq!(planner.durable_work(&dense).unwrap_err().fault.code, BatchCode::Admission);
    let current = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
    planner.durable_work(&current).unwrap();
    assert_eq!(factory(2, NANBEIGE_VOCAB_SIZE).durable_work(&current).unwrap_err().fault.code, BatchCode::Admission);
    let (policy, complete) = encoding();
    let changed = planner.with_map_document_encoding(policy, complete).unwrap();
    assert_eq!(changed.durable_work(&current).unwrap_err().fault.code, BatchCode::Admission);
}

#[test]
fn discovery_policy_and_same_memory_caps_bind_resume_without_changing_dense_recipes() {
    let input = record(SOURCE);
    for mode in 0..3 {
        let config = config(mode);
        let dense = Int8SummaryDocumentJobPlanner::new(compiler(config), limits(config)).unwrap();
        assert!(serde_json::to_value(dense.job_recipe()).unwrap().get("discovery_cohorts").is_none());
        let dense_manifest = FrozenManifest::freeze(&JobSecret::from_bytes([7; 32]), JobContract {
            job_id: JobId([9; 16]), execution: dense.execution_identity(), recipe: dense.job_recipe(),
            limits: dense.job_limits() }, [JobInput { id: "document", original: &input, normalized: &input }],
            &mut Continue).unwrap();
        let planner = factory(mode, 4096); let other = factory(mode, 4097);
        let binding = frozen(&planner, &input).binding;
        assert_eq!(dense_manifest.binding.compare(&binding), Err(JobError::Mismatch(MismatchField::Recipe)));
        assert_eq!(planner.native_requirements().unwrap(), other.native_requirements().unwrap());
        assert_eq!(binding.compare(&frozen(&other, &input).binding), Err(JobError::Mismatch(MismatchField::Recipe)));
        let recipe = serde_json::to_value(planner.job_recipe()).unwrap();
        assert_eq!(recipe["discovery_cohorts"]["execution"], INT8_SOURCE_MAP_COHORT_EXECUTION);
        assert_eq!(recipe["discovery_cohorts"]["max_chunks"], planner.cohort_chunks());
        assert_eq!(recipe["discovery_cohorts"]["max_rows_per_step"], 4096);
        assert_eq!(recipe["max_stored_result_bytes"], planner.max_result_bytes());
        assert!(recipe.get("prefill").is_none());
    }
}

#[test]
fn declared_width_is_authenticated_even_when_native_peak_is_unchanged() {
    let mut config = config(2); config.mapping.chunks.max_chunks = 2;
    let original = Int8SummaryDocumentCohortJobPlanner::new(compiler(config), limits(config), selected(4096)).unwrap();
    config.mapping.reduction.map_batch_chunks += 1;
    let changed = Int8SummaryDocumentCohortJobPlanner::new(compiler(config), limits(config), selected(4096)).unwrap();
    assert_eq!(original.native_requirements().unwrap(), changed.native_requirements().unwrap());
    let input = record(SOURCE);
    assert_eq!(frozen(&original, &input).binding.compare(&frozen(&changed, &input).binding),
        Err(JobError::Mismatch(MismatchField::Recipe)));
}

#[test]
fn original_tail_and_summary_mode_remain_private_authenticated_authority() {
    let input = record(SOURCE); let planner = factory(0, 4096); let original = frozen(&planner, &input);
    let changed = record("Alice and Bob met in 上海. The final é tail names Dave.");
    assert_eq!(original.binding.compare(&frozen(&planner, &changed).binding),
        Err(JobError::Mismatch(MismatchField::Population)));
    for mode in [1, 2] {
        assert_eq!(original.binding.compare(&frozen(&factory(mode, 4096), &input).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)));
    }
    let metadata = String::from_utf8(canonjson::canonical_bytes(&(&original.binding,
        &original.items, planner.job_recipe())).unwrap()).unwrap();
    assert!(!metadata.contains(SOURCE)); assert!(!metadata.contains("names Carol"));
}

fn encoding() -> (UntrustedEncoding, SafeBpeWorkLimits) {
    (UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 8192,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 }),
        SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
            max_pair_checks: 1 << 28, max_pair_bytes: 1 << 32 })
}

#[test]
fn encoding_operations_and_all_complete_allowances_are_bound_to_the_durable_factory() {
    let (policy, complete) = encoding(); let input = record(SOURCE);
    let planner = factory(2, 4096).with_map_document_encoding(policy.clone(), complete).unwrap();
    assert_eq!(frozen(&factory(2, 4096), &input).binding.compare(&frozen(&planner, &input).binding),
        Err(JobError::Mismatch(MismatchField::Execution)));
    for axis in 0..4 {
        let mut changed = complete;
        match axis { 0 => changed.max_input_bytes -= 1, 1 => changed.max_output_tokens -= 1,
            2 => changed.max_pair_checks -= 1, _ => changed.max_pair_bytes -= 1 }
        let other = factory(2, 4096).with_map_document_encoding(policy.clone(), changed).unwrap();
        assert_eq!(frozen(&planner, &input).binding.compare(&frozen(&other, &input).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)));
    }
    let prepared = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
    let spent = prepared.map_document_encoding_work().unwrap().unwrap();
    assert!(spent.input_bytes() > 0);
    planner.durable_work(&prepared).unwrap();
    assert_eq!(prepared.map_document_encoding_work().unwrap(), Some(spent));
}

#[test]
fn document_caps_and_all_typed_cancellation_causes_precede_attempt_authority() {
    let planner = factory(2, 4096);
    assert_eq!(planner.checked_document(document(&"x".repeat(planner.job_limits().max_input_bytes_per_item + 1)))
        .err().unwrap().fault.code, BatchCode::DocumentLimit);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for remaining in [0, 5, 25] {
            let error = planner.prepare_with_control(document(SOURCE), &mut StopAfter { remaining, cause })
                .err().unwrap();
            assert_eq!(error.fault, BatchFault::cancelled(cause)); assert!(error.stop);
        }
    }
}

#[test]
fn failed_cohort_attempts_keep_all_six_journal_debits_and_cannot_renew_on_resume() {
    use std::{fs, os::unix::fs::DirBuilderExt, sync::atomic::{AtomicU64, Ordering}};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!("fnlp-summary-cohort-debits-{}-{}",
        std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
    let config = config(2); let mut job_limits = limits(config); job_limits.max_attempts = 2;
    let planner = Int8SummaryDocumentCohortJobPlanner::new(compiler(config), job_limits, selected(4096)).unwrap();
    let prepared = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
    let work = planner.durable_work(&prepared).unwrap(); let input = record(SOURCE);
    let replay = JobInput { id: "document", original: &input, normalized: &input };
    let mut job = OwnedJob::create(&root, JobSecret::from_bytes([7; 32]), frozen(&planner, &input), &mut Continue).unwrap();
    let mut used = JobWork::default();
    for attempt in 1..=2 {
        let running = job.begin(&replay, work, &mut Continue).unwrap();
        assert_eq!(running.number(), attempt);
        drop(running); assert!(job.is_poisoned()); drop(job);
        job = OwnedJob::resume(&root, JobSecret::from_bytes([7; 32]), frozen(&planner, &input),
            TailPolicy::Refuse, &mut Continue).unwrap();
        used = used.checked_add(work).unwrap();
        let progress = job.progress();
        assert_eq!(progress.reserved_work, used); assert_eq!(progress.attempts, attempt);
        assert_eq!(progress.committed, 0); assert_eq!(progress.spool_bytes, 0);
    }
    assert_eq!(job.begin(&replay, work, &mut Continue).err(), Some(JobError::WorkLimit));
    assert_eq!(job.progress().reserved_work, used);
}
