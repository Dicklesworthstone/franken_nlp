//! Pinned task-planning and admission regressions. These tests do not simulate
//! native execution or confer model/throughput qualification.
use super::*;
use super::super::tests as fixture;
use crate::{
    native_engine::{decode::DecodeCancellationKind, lmhead::NANBEIGE_VOCAB_SIZE,
        layer::NANBEIGE_HIDDEN_SIZE},
    tokenizer::{pinned_controls, untrusted::SafeBpeLimits},
};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct StopAfter { left: usize, kind: DecodeCancellationKind }
impl DecodeStepControl for StopAfter {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        if self.left == 0 { Some(self.kind) } else { self.left -= 1; None }
    }
}
fn selected(rows: usize) -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: rows } }
fn planner(mode: usize) -> Int8SummaryDocumentCohortBatchPlanner {
    Int8SummaryDocumentCohortBatchPlanner::new(fixture::factory(mode), selected(4096)).unwrap()
}
fn prepared(f: &Int8SummaryDocumentCohortBatchPlanner, source: &str) -> PreparedInt8SummaryDocument {
    f.prepare_with_control(source.to_owned(), SummaryDocumentArgs::default(), &mut Continue).unwrap()
}
fn rebuild(f: &Int8SummaryDocumentCohortBatchPlanner, item: &PreparedInt8SummaryDocument)
    -> Result<(), BatchItemFailure> {
    f.base.owns(item)?;
    let plan = f.plan(&item.source, &item.operation, &mut Continue, true)?;
    f.base.compare(&plan, item, &mut Continue)
}

#[test]
fn selected_discovery_keeps_all_dense_continuation_work_and_every_original_chunk() {
    for mode in 0..3 {
        let f = planner(mode); let item = prepared(&f, "Alice Bob Carol Dave");
        let dense = fixture::factory(mode).prepare_with_control("Alice Bob Carol Dave".to_owned(),
            SummaryDocumentArgs::default(), &mut Continue).unwrap();
        rebuild(&f, &item).unwrap();
        assert!(item.chunk_count() > 1);
        assert_eq!(item.chunk_count(), dense.chunk_count());
        assert_eq!(item.expected.source_span(), dense.expected.source_span());
        assert_eq!(item.execution_identities().len(), item.chunk_count());
        let config = f.config();
        let logits = (item.chunk_count() * f.selected.max_rows_per_step
            + config.continuation_passes() * NANBEIGE_VOCAB_SIZE) as u64
            * u64::from(config.budget.max_output_tokens);
        assert_eq!(item.planned_work().projected_logits, logits);
        let skipped = dense.planned_work().projected_logits - logits;
        assert!(skipped > 0);
        assert_eq!(dense.planned_work().forward_positions, item.planned_work().forward_positions);
        assert_eq!(dense.planned_work().attention_pairs, item.planned_work().attention_pairs);
        assert_eq!(dense.planned_work().projections.dot_products - item.planned_work().projections.dot_products, skipped);
        assert_eq!(dense.planned_work().projections.multiply_accumulates
            - item.planned_work().projections.multiply_accumulates, skipped * NANBEIGE_HIDDEN_SIZE as u64);
        assert_eq!(item.reserved_mask_visits(), dense.reserved_mask_visits());
        assert_eq!(f.max_result_bytes(), f.base.max_result_bytes() + COHORT_ENVELOPE_BYTES);
        assert_eq!(f.max_output_tokens(), f.base.max_output_tokens());
    }
}

#[test]
fn selected_admission_succeeds_at_its_exact_whole_document_work_ceiling() {
    for mode in 0..3 {
        let mut f = planner(mode);
        let item = prepared(&f, "Alice Bob Carol Dave");
        f.base.config.mapping.max_model_work = item.planned_work();
        f.base.config.max_model_work = item.planned_work();
        let exact = prepared(&f, "Alice Bob Carol Dave");
        assert_eq!(exact.planned_work(), item.planned_work());
        let dense = f.base.plan(&exact.source, &exact.operation, &mut Continue, false);
        assert_eq!(dense.err().unwrap().fault.code, BatchCode::WorkLimit);
        for axis in 0..5 {
            let mut smaller = f.base.config;
            *fixture::native_axis(&mut smaller.mapping.max_model_work, axis) -= 1;
            let mut limited = planner(mode); limited.base.config = smaller;
            assert!(limited.prepare_with_control("Alice Bob Carol Dave".to_owned(),
                SummaryDocumentArgs::default(), &mut Continue).is_err(), "mode {mode}, axis {axis}");
        }
    }
}

#[test]
fn selected_factory_cannot_reuse_dense_or_foreign_preparation_authority() {
    let base = fixture::factory(0);
    let old = base.prepare_with_control("Alice Bob Carol Dave".to_owned(),
        SummaryDocumentArgs::default(), &mut Continue).unwrap();
    let f = Int8SummaryDocumentCohortBatchPlanner::new(base, selected(NANBEIGE_VOCAB_SIZE)).unwrap();
    assert_eq!(f.base.owns(&old).err().unwrap().fault.code, BatchCode::Admission);
    let item = prepared(&f, "Alice Bob Carol Dave");
    assert_eq!(planner(0).base.owns(&item).err().unwrap().fault.code, BatchCode::Admission);
    assert!(f.base.plan(&item.source, &item.operation, &mut Continue, true)
        .and_then(|plan| f.base.compare(&plan, &item, &mut Continue)).is_err());
}

#[test]
fn source_selection_width_and_all_task_policies_bind_the_original_preparation() {
    for mode in 0..3 {
        for change in 0..5 {
            let mut f = planner(mode); let item = prepared(&f, "Alice Bob Carol Dave");
            match change {
                0 => { f.selected.max_rows_per_step += 1; },
                1 => { f.base.config.mapping.reduction.map_batch_chunks += 1; },
                2 => { f.base.config.options.max_bullets += 1; },
                3 => { f.base.config.planning.source.verification.max_scan_steps += 1; },
                _ => { f.base.config.mapping.mask_visits_per_chunk += 1; },
            }
            assert!(rebuild(&f, &item).is_err(), "mode {mode}, change {change}");
        }
        let f = planner(mode); let item = prepared(&f, "Alice Bob Carol Dave");
        let changed = f.plan("Carol Bob Alice Dave", &item.operation, &mut Continue, true).unwrap();
        assert_eq!(f.base.compare(&changed, &item, &mut Continue).err().unwrap().fault.code, BatchCode::Admission);
        let mut changed = prepared(&f, "Alice Bob Carol Dave");
        changed.identities.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign last chunk");
        assert!(rebuild(&f, &changed).is_err());
    }
}

#[test]
fn actual_ragged_native_windows_fit_the_declared_phase_peak_for_every_summary_mode() {
    for mode in 0..3 {
        for width in [1, 2, 4, MAX_BATCH_ROWS] {
            let mut base = fixture::factory(mode);
            base.config.mapping.reduction.map_batch_chunks = width;
            let f = Int8SummaryDocumentCohortBatchPlanner::new(base, selected(4096)).unwrap();
            let item = prepared(&f, "Alice 😀 Bob naïve Carol Dave");
            let plan = f.plan(&item.source, &item.operation, &mut Continue, true).unwrap();
            let maximum = f.native_requirements().unwrap();
            let budget = budget_for(maximum, f.config().planning.max_context_tokens);
            plan.cohort_requirements(budget.context_limit).unwrap().check(budget).unwrap();
            let row = Int8MemoryRequirement::for_context(budget.context_limit).unwrap();
            assert_eq!(maximum.native.kv_bytes, row.kv_bytes * width as u64);
            if mode > 0 {
                assert!(maximum.native.kv_bytes >= row.kv_bytes);
                assert!(maximum.native.rope_bytes >= row.rope_bytes);
                assert!(maximum.native.scratch_payload_bound >= row.scratch_payload_bound);
            }
        }
    }
}

#[test]
fn source_model_identity_and_every_cohort_allocation_axis_are_checked_before_weights() {
    let f = planner(2); let item = prepared(&f, "Alice Bob Carol Dave");
    let plan = f.plan(&item.source, &item.operation, &mut Continue, true).unwrap();
    let actual = plan.cohort_requirements(f.config().planning.max_context_tokens).unwrap();
    let budget = budget_for(actual, f.config().planning.max_context_tokens);
    let controls = pinned_controls::pinned().unwrap();
    let vocabulary = ExtractionVocabulary::pinned(controls.template_controls()).unwrap();
    let model = fixture::model(f.execution_identity());
    plan.preflight_cohorts(item.execution_identities(), &item.operation, &model, &vocabulary,
        budget, &mut Continue).unwrap();
    for axis in 0..5 {
        let mut too_small = budget;
        match axis {
            0 => too_small.native_memory.max_kv_bytes -= 1,
            1 => too_small.native_memory.max_rope_bytes -= 1,
            2 => too_small.native_memory.max_scratch_payload_bytes -= 1,
            3 => too_small.max_workspace_bytes -= 1,
            _ => too_small.max_result_bytes -= 1,
        }
        assert!(plan.preflight_cohorts(item.execution_identities(), &item.operation, &model, &vocabulary,
            too_small, &mut Continue).is_err(), "axis {axis}");
    }
    let mut foreign = model;
    foreign.logical_model_sha256 = Sha256Digest::of_bytes(b"foreign-model").to_hex();
    assert!(plan.preflight_cohorts(item.execution_identities(), &item.operation, &foreign, &vocabulary,
        budget, &mut Continue).is_err());
    let mut identities = item.execution_identities().to_vec();
    identities[0].task_spec = "foreign-task".to_owned();
    assert!(plan.preflight_cohorts(&identities, &item.operation, &foreign, &vocabulary,
        budget, &mut Continue).is_err());
}

#[test]
fn lifetime_work_debits_survive_epochs_and_refuse_every_exhausted_axis() {
    for mode in 0..3 {
        let f = planner(mode); let item = prepared(&f, "Alice Bob Carol Dave");
        for axis in 0..5 {
            let mut config = *f.config();
            config.max_model_work = item.planned_work().checked_add(item.planned_work()).unwrap();
            *fixture::native_axis(&mut config.max_model_work, axis) -= 1;
            let mut ledger = Ledger::default();
            ledger.begin(&config, item.expected, fixture::context(1, 1)).unwrap();
            ledger.failed = false;
            let previous = ledger.work;
            assert_eq!(ledger.begin(&config, item.expected, fixture::context(2, 2))
                .err().unwrap().fault.code, BatchCode::WorkLimit);
            assert_eq!(ledger.work, previous);
            assert!(ledger.failed);
        }
        let mut config = *f.config();
        config.max_mask_visits = item.reserved_mask_visits() * 2 - 1;
        let mut ledger = Ledger::default();
        ledger.begin(&config, item.expected, fixture::context(1, 1)).unwrap();
        ledger.failed = false;
        assert_eq!(ledger.begin(&config, item.expected, fixture::context(2, 2))
            .err().unwrap().fault.code, BatchCode::WorkLimit);
        assert_eq!(ledger.masks, item.reserved_mask_visits());
    }
}

#[test]
fn private_compact_planning_and_reconstruction_spend_the_same_nonrenewable_ledger() {
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
        max_input_bytes: 8192, max_output_tokens: 8192,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 });
    let complete = SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 28, max_pair_bytes: 1 << 32 };
    let f = planner(2).with_map_document_encoding(policy.clone(), complete).unwrap();
    let item = prepared(&f, "Alice Bob Carol Dave");
    let before = item.map_document_encoding_work().unwrap().unwrap();
    rebuild(&f, &item).unwrap();
    let after = item.map_document_encoding_work().unwrap().unwrap();
    assert!(after.input_bytes() > before.input_bytes());
    let foreign = planner(2).with_map_document_encoding(policy.clone(), complete).unwrap();
    assert!(foreign.base.owns(&item).is_err());
    let limited = planner(2).with_map_document_encoding(policy,
        SafeBpeWorkLimits { max_input_bytes: before.input_bytes() as u64, ..complete }).unwrap();
    let once = prepared(&limited, "Alice Bob Carol Dave");
    assert_eq!(once.map_document_encoding_work().unwrap(), Some(before));
    assert_eq!(rebuild(&limited, &once).err().unwrap().fault.code, BatchCode::WorkLimit);
    assert_eq!(once.map_document_encoding_work().unwrap(), Some(before));
}

#[test]
fn every_typed_cancellation_survives_early_and_mid_preparation() {
    use DecodeCancellationKind::*;
    for kind in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for left in [0, 5, 25] {
            let f = planner(2);
            let error = f.prepare_with_control("Alice Bob Carol Dave".to_owned(), SummaryDocumentArgs::default(),
                &mut StopAfter { left, kind }).err().unwrap();
            assert_eq!(error.fault.cancellation, Some(kind));
            assert!(error.stop);
        }
    }
}

#[test]
fn invalid_width_row_ceiling_and_scalar_kv_authority_cannot_construct_a_cohort_factory() {
    for width in [0, MAX_BATCH_ROWS + 1] {
        let mut base = fixture::factory(0); base.config.mapping.reduction.map_batch_chunks = width;
        assert!(Int8SummaryDocumentCohortBatchPlanner::new(base, selected(4096)).is_err());
    }
    for rows in [0, NANBEIGE_VOCAB_SIZE + 1] {
        assert!(Int8SummaryDocumentCohortBatchPlanner::new(fixture::factory(0), selected(rows)).is_err());
    }
    let mut base = fixture::factory(2); base.config.budget.max_kv_bytes -= 1;
    assert!(Int8SummaryDocumentCohortBatchPlanner::new(base, selected(4096)).is_err());
}
