//! Pure simultaneous ownership and immutable-attempt budgets; no native inference.
use super::*;
use crate::{grammar::mask::MaskWorkLimits,
    native_engine::{constrained_int8, strict_int8::{Int8MemoryRequirement, Int8Work}},
    tasks::{summarize::SummaryOptions, ir::TaskBudget, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::{SourcePlanningLimits, quantized::long::{Int8SourceMapLimits,
            summary::{Int8SummaryLimits, synthesis::{SummarySynthesisLimits, hierarchy::SummaryHierarchyLimits}}}}}};

pub(crate) fn fund_lifetimes(config: &mut Int8SummaryDocumentBatchConfig, attempts: usize) {
    let scale = |v: GroundingBudget| GroundingBudget {
        max_fields: v.max_fields.checked_mul(attempts).unwrap(),
        max_matches: v.max_matches.checked_mul(attempts).unwrap(),
        max_scan_steps: v.max_scan_steps.checked_mul(attempts as u64).unwrap(),
    };
    config.max_verification = scale(config.source_verification_reservation().unwrap());
    config.max_synthesis_verification = scale(config.synthesis_verification_reservation());
    config.max_summary_scan_steps = config.summary_scan_reservation().checked_mul(attempts as u64).unwrap();
}
pub(crate) fn config(mode: usize) -> Int8SummaryDocumentBatchConfig {
    let one = constrained_int8::planned_work(8128, 64).unwrap();
    let document = (0..72).try_fold(Int8Work::default(), |sum, _| sum.checked_add(one)).unwrap();
    let total = (0..4).try_fold(Int8Work::default(), |sum, _| sum.checked_add(document)).unwrap();
    let zero = GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 };
    let mut config = Int8SummaryDocumentBatchConfig {
        options: SummaryOptions::default(), synthesis_options: SummaryOptions::default(),
        budget: TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 65_536,
            max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(8192).unwrap().kv_bytes },
        planning: SourcePlanningLimits::default(), mapping: Int8SourceMapLimits {
            chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 12, max_chunk_tokens: 12,
                context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 1024 },
            reduction: ExecutionLimits { map_batch_chunks: 3, reduce_fan_in: 2, ..ExecutionLimits::default() },
            max_model_work: document, mask_limits: MaskWorkLimits::default(),
            mask_visits_per_chunk: 1000, max_mask_visits: 72_000 },
        aggregation: Int8SummaryLimits { aggregation: crate::corpus::summarize::CorpusSummaryLimits {
            max_value_bytes: 1 << 20, ..Default::default() }, ..Int8SummaryLimits::default() },
        synthesis: (mode != 0).then_some(SummarySynthesisLimits { max_evidence_segments: 32,
            max_evidence_bytes: 4096, verification: GroundingBudget::default() }),
        hierarchy: (mode == 2).then_some(SummaryHierarchyLimits { max_levels: 4, max_passes: 4,
            max_tokenizer_calls: 8192, max_tokenizer_bytes: 64 << 20 }),
        max_model_work: total, max_mask_visits: 288_000,
        max_verification: zero, max_synthesis_verification: zero, max_summary_scan_steps: 0,
    };
    fund_lifetimes(&mut config, 4);
    config.validate().unwrap();
    config
}
pub(crate) fn limits(config: Int8SummaryDocumentBatchConfig) -> JobLimits {
    JobLimits { max_items: 2, max_id_bytes: 128, max_input_bytes_per_item: 8192,
        max_snapshot_bytes: 65_536, max_result_bytes: 8 << 20, max_spool_bytes: 32 << 20,
        max_materialized_bytes: 32 << 20, max_journal_bytes: 1 << 20, max_attempts: 4,
        max_work: JobWork { model: config.max_model_work, mask_node_visits: config.max_mask_visits } }
}
fn memory() -> Int8SummaryDocumentJobMemoryLimits {
    Int8SummaryDocumentJobMemoryLimits {
        document: Int8SummaryDocumentMemoryLimits { context_tokens: 8192, allocator_reserve_bytes: 65_536,
            preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 131_072, reduction_reserve_bytes: 1 << 20 },
        transport: PopulationReadLimits { max_stream_bytes: 1 << 20, max_lines: 100 },
        journal_reserve_bytes: 1 << 20, serialization_reserve_bytes: 1 << 20 }
}

#[test]
fn retained_replay_keeps_complete_summary_and_transcripts_for_every_mode() {
    for mode in 0..3 {
        let config = config(mode); let job = limits(config);
        let complete = memory().requirements(config, job, JobInputMemory::CompletePopulation).unwrap();
        let retained = memory().requirements(config, job, JobInputMemory::RetainedRecord).unwrap();
        assert_eq!(complete.population_buffer_bytes - retained.population_buffer_bytes, 2 * job.max_snapshot_bytes);
        assert_eq!(complete.document.input_bytes - retained.document.input_bytes, 2 * job.max_snapshot_bytes);
        assert_eq!(complete.document.native, retained.document.native);
        assert_eq!(complete.document.document_workspace_bytes, retained.document.document_workspace_bytes);
        assert_eq!(complete.document.output_reservation_bytes, retained.document.output_reservation_bytes);
        let tokens = if mode == 0 { 0 } else {
            (config.mapping.chunks.max_chunks + config.continuation_passes()) as u64 * u64::from(config.budget.max_output_tokens)
        };
        assert_eq!(retained.document.max_output_tokens, tokens);
        assert_eq!(retained.document.max_output_bytes, config.max_result_bytes());
        assert!(retained.document.input_bytes > retained.population_buffer_bytes);
    }
}

#[test]
fn every_verification_pool_and_exact_reducer_cover_failed_and_resumed_attempts() {
    for mode in 0..3 {
        let config = config(mode); let job = limits(config); check_limits(config, job).unwrap();
        for field in 0..3 {
            let mut short = config;
            match field { 0 => short.max_verification.max_fields -= 1,
                1 => short.max_verification.max_matches -= 1, _ => short.max_verification.max_scan_steps -= 1 }
            assert!(check_limits(short, job).is_err());
            if mode != 0 {
                let mut short = config;
                match field { 0 => short.max_synthesis_verification.max_fields -= 1,
                    1 => short.max_synthesis_verification.max_matches -= 1,
                    _ => short.max_synthesis_verification.max_scan_steps -= 1 }
                assert!(check_limits(short, job).is_err());
            }
        }
        if mode == 0 {
            let mut short = config; short.max_summary_scan_steps -= 1;
            assert!(check_limits(short, job).is_err());
        }
        let mut more_attempts = job; more_attempts.max_attempts += 1;
        assert!(check_limits(config, more_attempts).is_err());
    }
    let maximum = GroundingBudget { max_fields: usize::MAX, max_matches: usize::MAX, max_scan_steps: u64::MAX };
    for field in 0..3 {
        let mut per = GroundingBudget { max_fields: 1, max_matches: 1, max_scan_steps: 1 };
        match field { 0 => per.max_fields = usize::MAX, 1 => per.max_matches = usize::MAX, _ => per.max_scan_steps = u64::MAX }
        assert!(verification_lifetime(per, maximum, 2).is_err());
    }
}

#[test]
fn common_owners_are_counted_once_and_every_native_axis_is_immutable() {
    let config = config(2); let job = limits(config); let baseline = memory();
    let quote = baseline.requirements(config, job, JobInputMemory::CompletePopulation).unwrap();
    for field in 0..4 {
        let mut changed = baseline;
        match field { 0 => changed.document.preparation_reserve_bytes += 4096,
            1 => changed.document.io_reserve_bytes += 4096,
            2 => changed.journal_reserve_bytes += 4096, _ => changed.serialization_reserve_bytes += 4096 }
        let more = changed.requirements(config, job, JobInputMemory::CompletePopulation).unwrap();
        assert_eq!(more.document.input_bytes - quote.document.input_bytes, 4096);
        assert_eq!(more.population_buffer_bytes - quote.population_buffer_bytes, 4096);
    }
    for field in 0..6 {
        let mut changed = job;
        match field { 0 => changed.max_work.model.forward_positions -= 1, 1 => changed.max_work.model.projected_logits -= 1,
            2 => changed.max_work.model.attention_pairs -= 1, 3 => changed.max_work.model.projections.dot_products -= 1,
            4 => changed.max_work.model.projections.multiply_accumulates -= 1, _ => changed.max_work.mask_node_visits -= 1 }
        assert!(check_limits(config, changed).is_err());
    }
    for field in 0..4 {
        let mut changed = baseline;
        match field { 0 => changed.journal_reserve_bytes = 0, 1 => changed.serialization_reserve_bytes = 0,
            2 => changed.document.preparation_reserve_bytes = u64::MAX, _ => changed.document.reduction_reserve_bytes = u64::MAX }
        assert!(changed.requirements(config, job, JobInputMemory::CompletePopulation).is_err());
    }
}

#[test]
fn cohort_job_quotes_keep_population_and_the_complete_sequential_phase_peak() {
    for mode in 0..3 {
        for width in [1, 3, 8] {
            let mut config = config(mode); config.mapping.reduction.map_batch_chunks = width;
            let job = limits(config); let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
            let complete = memory().cohort_requirements(config, job, JobInputMemory::CompletePopulation, selected).unwrap();
            let retained = memory().cohort_requirements(config, job, JobInputMemory::RetainedRecord, selected).unwrap();
            let dense = memory().requirements(config, job, JobInputMemory::CompletePopulation).unwrap();
            let native = crate::batch::source::quantized::summary::cohort::native_requirements(config, selected).unwrap();
            assert_eq!(complete.cohort, native);
            assert_eq!(complete.document.native, native.native);
            native.check(complete.cohort_budget(config.planning.max_context_tokens)).unwrap();
            assert_eq!(complete.document.native.kv_bytes, dense.document.native.kv_bytes * width as u64);
            assert_eq!(complete.population_buffer_bytes - retained.population_buffer_bytes, 2 * job.max_snapshot_bytes);
            assert_eq!(complete.document.input_bytes - retained.document.input_bytes, 2 * job.max_snapshot_bytes);
            assert_eq!(complete.document.input_bytes, dense.document.input_bytes);
            assert_eq!(complete.document.max_output_bytes, dense.document.max_output_bytes + COHORT_ENVELOPE_BYTES);
            assert_eq!(complete.document.output_reservation_bytes,
                dense.document.output_reservation_bytes + 4 * COHORT_ENVELOPE_BYTES);
            assert_eq!(complete.document.max_output_tokens, dense.document.max_output_tokens);
            assert_eq!(complete.document.native, retained.document.native);
            assert_eq!(complete.document.document_workspace_bytes, retained.document.document_workspace_bytes);
            assert!(complete.document.document_workspace_bytes >= dense.document.document_workspace_bytes + native.workspace_bytes);
        }
    }
}

#[test]
fn every_cohort_job_common_owner_is_charged_once() {
    let config = config(2); let job = limits(config); let baseline = memory();
    let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
    let quote = baseline.cohort_requirements(config, job, JobInputMemory::CompletePopulation, selected).unwrap();
    for field in 0..4 {
        let mut changed = baseline;
        match field { 0 => changed.document.preparation_reserve_bytes += 4096,
            1 => changed.document.io_reserve_bytes += 4096,
            2 => changed.journal_reserve_bytes += 4096, _ => changed.serialization_reserve_bytes += 4096 }
        let more = changed.cohort_requirements(config, job, JobInputMemory::CompletePopulation, selected).unwrap();
        assert_eq!(more.document.input_bytes - quote.document.input_bytes, 4096);
        assert_eq!(more.population_buffer_bytes - quote.population_buffer_bytes, 4096);
        assert_eq!(more.cohort, quote.cohort);
        assert_eq!(more.document.document_workspace_bytes, quote.document.document_workspace_bytes);
    }
}

#[test]
fn cohort_result_envelope_and_attempt_lifetime_are_checked_before_io() {
    let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
    for mode in 0..3 {
        let config = config(mode); let mut job = limits(config);
        job.max_result_bytes = usize::try_from(config.max_result_bytes() + COHORT_ENVELOPE_BYTES).unwrap();
        let exact = memory().cohort_requirements(config, job, JobInputMemory::CompletePopulation, selected).unwrap();
        assert_eq!(exact.document.max_output_bytes, job.max_result_bytes as u64);
        job.max_result_bytes -= 1;
        assert!(memory().cohort_requirements(config, job, JobInputMemory::CompletePopulation, selected).is_err());
        let mut job = limits(config); job.max_attempts += 1;
        assert!(memory().cohort_requirements(config, job, JobInputMemory::RetainedRecord, selected).is_err());
        let mut short = config; short.max_verification.max_scan_steps -= 1;
        assert!(memory().cohort_requirements(short, limits(short), JobInputMemory::RetainedRecord, selected).is_err());
    }
}

#[test]
fn cohort_job_quote_refuses_invalid_native_caps_and_overflowing_shared_owners() {
    let config = config(2); let job = limits(config);
    for rows in [0, crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE + 1] {
        assert!(memory().cohort_requirements(config, job, JobInputMemory::CompletePopulation,
            Int8JsonSparseLimits { max_rows_per_step: rows }).is_err());
    }
    let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
    for width in [0, crate::native_engine::portable_int8::batch::MAX_BATCH_ROWS + 1] {
        let mut changed = config; changed.mapping.reduction.map_batch_chunks = width;
        assert!(memory().cohort_requirements(changed, job, JobInputMemory::CompletePopulation, selected).is_err());
    }
    for field in 0..4 {
        let mut changed = memory();
        match field { 0 => changed.journal_reserve_bytes = 0, 1 => changed.serialization_reserve_bytes = 0,
            2 => changed.journal_reserve_bytes = u64::MAX, _ => changed.serialization_reserve_bytes = u64::MAX }
        assert!(changed.cohort_requirements(config, job, JobInputMemory::CompletePopulation, selected).is_err());
    }
}
