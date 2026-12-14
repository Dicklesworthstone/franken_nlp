//! Pure simultaneous-ownership regressions, not measured process RSS.
use super::*;
use crate::{
    corpus::summarize::CorpusSummaryLimits,
    native_engine::{lmhead::NANBEIGE_VOCAB_SIZE, strict_int8::Int8Work},
    tasks::{ir::TaskBudget, mapreduce::{ChunkLimits, ExecutionLimits}, summarize::SummaryOptions,
        source_planning::{SourcePlanningLimits, quantized::long::{Int8SourceMapLimits,
            summary::{Int8SummaryLimits, synthesis::{SummarySynthesisLimits, hierarchy::SummaryHierarchyLimits}}}}},
    validation::grounded_fields::GroundingBudget,
};

fn fixture() -> (Int8SummaryDocumentMemoryLimits, Int8SummaryDocumentBatchConfig, BatchLimits) {
    let memory = Int8SummaryDocumentMemoryLimits { context_tokens: 128, allocator_reserve_bytes: 65_536,
        preparation_reserve_bytes: 32 * 1024 * 1024, io_reserve_bytes: 65_536, reduction_reserve_bytes: 65_536 };
    let work = Int8Work::for_sequence(0, 1024, 128 * NANBEIGE_VOCAB_SIZE).unwrap();
    let source = GroundingBudget { max_fields: 32, max_matches: 128, max_scan_steps: 100_000 };
    let mut planning = SourcePlanningLimits { max_input_bytes: 4096, max_context_tokens: 128, ..SourcePlanningLimits::default() };
    planning.source.verification = source;
    let config = Int8SummaryDocumentBatchConfig { options: SummaryOptions::default(), synthesis_options: SummaryOptions::default(),
        budget: TaskBudget { max_input_tokens: 64, max_output_tokens: 16, max_output_bytes: 4096,
            max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(128).unwrap().kv_bytes },
        planning,
        mapping: Int8SourceMapLimits { chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 512,
                max_chunk_tokens: 64, context_tokens: 128, reserved_tokens: 16, max_chunks: 8, max_tokenizer_calls: 1024 },
            reduction: ExecutionLimits { map_batch_chunks: 3, reduce_fan_in: 8, max_reduction_levels: 8,
                max_task_calls: 1024, max_value_bytes: 65_536, max_live_value_bytes: 131_072,
                max_total_value_bytes: 1_048_576, max_result_bytes: 131_072 },
            max_model_work: work, mask_limits: Default::default(), mask_visits_per_chunk: 1000, max_mask_visits: 8000 },
        aggregation: Int8SummaryLimits { aggregation: CorpusSummaryLimits {
                max_unique_bullets: 128, max_citations: 256, max_evidence_spans: 512, max_value_bytes: 65_536, max_scan_steps: 1_000_000 },
            max_bullets: 16, max_result_bytes: 65_536 },
        synthesis: None, hierarchy: None, max_model_work: work.checked_add(work).unwrap(), max_mask_visits: 16000,
        max_verification: GroundingBudget { max_fields: 32768, max_matches: 131072, max_scan_steps: 102_400_000 },
        max_synthesis_verification: GroundingBudget { max_fields: 64, max_matches: 256, max_scan_steps: 200_000 },
        max_summary_scan_steps: 2_000_000 };
    (memory, config, BatchLimits::default())
}
fn synthesized(mut c: Int8SummaryDocumentBatchConfig, hierarchy: bool) -> Int8SummaryDocumentBatchConfig {
    c.synthesis = Some(SummarySynthesisLimits { max_evidence_segments: 16, max_evidence_bytes: 1024,
        verification: GroundingBudget { max_fields: 32, max_matches: 128, max_scan_steps: 100_000 } });
    c.hierarchy = hierarchy.then_some(SummaryHierarchyLimits { max_levels: 4, max_passes: 3, ..Default::default() });
    c
}

#[test]
fn original_source_all_chunk_owners_and_full_frontier_coexist() {
    let (memory, mut config, transport) = fixture();
    let base = memory.requirements(config, transport).unwrap();
    config.mapping.chunks.max_chunks += 1;
    let more = memory.requirements(config, transport).unwrap();
    assert_eq!(more.native, base.native);
    assert_eq!(more.input_bytes - base.input_bytes, SUMMARY_DOCUMENT_CHUNK_METADATA_BYTES);
    assert_eq!(more.document_workspace_bytes - base.document_workspace_bytes,
        config.budget.max_output_bytes * 4 + u64::from(config.budget.max_output_tokens) * 8);
    config.mapping.chunks.max_input_bytes += 1;
    let source = memory.requirements(config, transport).unwrap();
    assert_eq!(source.input_bytes - more.input_bytes, 64);
    assert_eq!(base.max_output_tokens, 0);
    assert_eq!(base.max_output_bytes, config.aggregation.max_result_bytes as u64);
    assert!(base.max_output_bytes < config.mapping.reduction.max_result_bytes as u64);
    assert_eq!(base.output_reservation_bytes, base.max_output_bytes * 4 + 4096);
}

#[test]
fn source_validation_exact_reducer_and_shared_evidence_have_separate_payloads() {
    let (memory, mut config, transport) = fixture();
    let base = memory.requirements(config, transport).unwrap();
    config.planning.source.verification.max_fields += 1; config.planning.source.verification.max_matches += 1;
    let source = memory.requirements(config, transport).unwrap();
    assert_eq!(source.document_workspace_bytes - base.document_workspace_bytes,
        (std::mem::size_of::<SourceFieldEvidence>() + 2 * std::mem::size_of::<VerifiedSourceSpan>()) as u64);
    config.aggregation.aggregation.max_unique_bullets += 1;
    config.aggregation.aggregation.max_citations += 1; config.aggregation.aggregation.max_evidence_spans += 1;
    let aggregate = memory.requirements(config, transport).unwrap();
    assert_eq!(aggregate.document_workspace_bytes - source.document_workspace_bytes,
        (std::mem::size_of::<CorpusBullet>() + std::mem::size_of::<SourceCitation>()
            + 2 * std::mem::size_of::<VerifiedSourceSpan>()) as u64);
    let mut config = synthesized(config, true);
    let before = memory.requirements(config, transport).unwrap();
    config.synthesis.as_mut().unwrap().verification.max_fields += 1;
    config.synthesis.as_mut().unwrap().verification.max_matches += 1;
    let after = memory.requirements(config, transport).unwrap();
    assert_eq!(after.document_workspace_bytes - before.document_workspace_bytes, 256);
    assert_eq!(after.output_reservation_bytes, before.output_reservation_bytes);
}

#[test]
fn every_hierarchy_pass_retains_native_tokens_beside_discovery_and_frontiers() {
    let (memory, config, transport) = fixture();
    let flat_config = synthesized(config, false); let deep_config = synthesized(config, true);
    let flat = memory.requirements(flat_config, transport).unwrap();
    let deep = memory.requirements(deep_config, transport).unwrap();
    let extra_passes = 2;
    let per_pass = config.budget.max_output_bytes * 4 + u64::from(config.budget.max_output_tokens) * 8;
    assert_eq!(deep.input_bytes - flat.input_bytes, extra_passes * SUMMARY_DOCUMENT_CHUNK_METADATA_BYTES);
    assert_eq!(deep.document_workspace_bytes - flat.document_workspace_bytes, extra_passes * per_pass + 3 * 256 + 4 * 128);
    assert_eq!(flat.max_output_tokens, 9 * u64::from(config.budget.max_output_tokens));
    assert_eq!(deep.max_output_tokens, 11 * u64::from(config.budget.max_output_tokens));
    assert_eq!(deep.output_reservation_bytes - flat.output_reservation_bytes,
        extra_passes * u64::from(config.budget.max_output_tokens) * 8);
    assert_eq!(deep.max_output_bytes, config.mapping.reduction.max_result_bytes as u64);
    assert_eq!(deep.native, flat.native);
}

#[test]
fn modeled_ownership_depends_on_caps_and_is_stable_across_bounded_option_read() {
    let (memory, config, transport) = fixture();
    for mut config in [config, synthesized(config, false), synthesized(config, true)] {
        let before = memory.requirements(config, transport).unwrap();
        config.options.max_bullets += 1; config.synthesis_options.max_citations_per_bullet += 1;
        assert_eq!(memory.requirements(config, transport).unwrap(), before);
    }
}

#[test]
fn missing_owners_output_mismatch_and_checked_arithmetic_fail_before_input() {
    let (memory, config, transport) = fixture();
    for axis in 0..5 {
        let mut m = memory;
        match axis { 0 => m.allocator_reserve_bytes = 0, 1 => m.preparation_reserve_bytes = 0,
            2 => m.io_reserve_bytes = 0, 3 => m.reduction_reserve_bytes = 0, _ => m.context_tokens += 1 }
        assert!(m.requirements(config, transport).is_err());
    }
    let mut overflow = memory; overflow.preparation_reserve_bytes = u64::MAX;
    assert!(overflow.requirements(config, transport).is_err());
    let mut wrong = config; wrong.budget.max_kv_bytes += 1;
    assert!(memory.requirements(wrong, transport).is_err());
    let mut insufficient = transport; insufficient.max_output_line_bytes = config.aggregation.max_result_bytes - 1;
    assert!(memory.requirements(config, insufficient).is_err());
    let mut exhausted = synthesized(config, true);
    exhausted.max_verification.max_fields = exhausted.source_verification_reservation().unwrap().max_fields - 1;
    assert!(memory.requirements(exhausted, transport).is_err());
    exhausted = synthesized(config, true); exhausted.max_synthesis_verification.max_matches -= 129;
    assert!(memory.requirements(exhausted, transport).is_err());
}


#[test]
fn cohort_quote_retains_complete_document_owners_and_one_sequential_native_peak() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    use crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES;
    let (memory, base, transport) = fixture();
    for config in [base, synthesized(base, false), synthesized(base, true)] {
        let dense = memory.requirements(config, transport).unwrap();
        let quote = memory.cohort_requirements(config, transport,
            Int8JsonSparseLimits { max_rows_per_step: 4096 }).unwrap();
        let row = Int8MemoryRequirement::for_context(memory.context_tokens).unwrap();
        assert_eq!(quote.document.native, quote.cohort.native);
        assert_eq!(quote.document.native.kv_bytes, 3 * row.kv_bytes);
        assert_eq!(quote.document.input_bytes, dense.input_bytes);
        assert_eq!(quote.document.max_output_tokens, dense.max_output_tokens);
        assert_eq!(quote.document.max_output_bytes, dense.max_output_bytes + COHORT_ENVELOPE_BYTES);
        assert_eq!(quote.document.output_reservation_bytes,
            dense.output_reservation_bytes + 4 * COHORT_ENVELOPE_BYTES);
        assert_eq!(quote.document.workspace_bytes, quote.cohort.native.rope_bytes
            + quote.cohort.native.scratch_payload_bound + memory.allocator_reserve_bytes);
        let reducer = if config.synthesis.is_none() {
            config.aggregation.cohort_reduction_workspace_bytes().unwrap()
        } else { 0 };
        assert_eq!(quote.document.document_workspace_bytes,
            dense.document_workspace_bytes + quote.cohort.workspace_bytes + reducer);
        quote.cohort.check(quote.cohort_budget(memory.context_tokens)).unwrap();
    }
}

#[test]
fn cohort_quote_does_not_charge_unused_rows_beyond_the_complete_chunk_cap() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let (memory, mut config, transport) = fixture();
    config.mapping.reduction.map_batch_chunks = 64;
    let quote = memory.cohort_requirements(config, transport,
        Int8JsonSparseLimits { max_rows_per_step: 32 }).unwrap();
    assert_eq!(quote.document.native.kv_bytes,
        config.mapping.chunks.max_chunks as u64 * config.budget.max_kv_bytes);
    config.mapping.reduction.map_batch_chunks = config.mapping.chunks.max_chunks;
    let same = memory.cohort_requirements(config, transport,
        Int8JsonSparseLimits { max_rows_per_step: 32 }).unwrap();
    assert_eq!(quote, same);
}

#[test]
fn cohort_output_envelope_requires_its_own_complete_transport_capacity() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    use crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES;
    let (memory, config, mut transport) = fixture();
    let selected = Int8JsonSparseLimits { max_rows_per_step: 128 };
    transport.max_output_line_bytes = config.max_result_bytes() as usize;
    assert!(memory.requirements(config, transport).is_ok());
    assert!(memory.cohort_requirements(config, transport, selected).is_err());
    transport.max_output_line_bytes += COHORT_ENVELOPE_BYTES as usize;
    let quote = memory.cohort_requirements(config, transport, selected).unwrap();
    assert_eq!(quote.document.max_output_bytes, transport.max_output_line_bytes as u64);
    transport.max_output_line_bytes -= 1;
    assert!(memory.cohort_requirements(config, transport, selected).is_err());
}

#[test]
fn cohort_top_k_never_shrinks_complete_occurrence_or_native_reservations() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let (memory, mut config, transport) = fixture();
    let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
    let broad = memory.cohort_requirements(config, transport, selected).unwrap();
    config.aggregation.max_bullets = 1;
    let narrow = memory.cohort_requirements(config, transport, selected).unwrap();
    assert_eq!(broad, narrow);
    config.aggregation.aggregation.max_evidence_spans += 1;
    let more = memory.cohort_requirements(config, transport, selected).unwrap();
    assert!(more.document.document_workspace_bytes > narrow.document.document_workspace_bytes);
    assert_eq!(more.document.max_output_bytes, narrow.document.max_output_bytes);
}

#[test]
fn cohort_native_pool_does_not_replace_the_original_scalar_task_kv_authority() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let (memory, config, transport) = fixture();
    let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
    for mut config in [config, synthesized(config, false), synthesized(config, true)] {
        let quote = memory.cohort_requirements(config, transport, selected).unwrap();
        assert!(quote.document.native.kv_bytes > config.budget.max_kv_bytes);
        config.budget.max_kv_bytes = quote.document.native.kv_bytes;
        assert!(memory.cohort_requirements(config, transport, selected).is_err());
    }
}

#[test]
fn invalid_cohort_width_selected_rows_and_memory_arithmetic_fail_before_input() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let (memory, config, transport) = fixture();
    for rows in [0, NANBEIGE_VOCAB_SIZE + 1] {
        assert!(memory.cohort_requirements(config, transport,
            Int8JsonSparseLimits { max_rows_per_step: rows }).is_err());
    }
    for width in [0, 65] {
        let mut config = config; config.mapping.reduction.map_batch_chunks = width;
        assert!(memory.cohort_requirements(config, transport,
            Int8JsonSparseLimits { max_rows_per_step: 4096 }).is_err());
    }
    let mut overflowing = memory; overflowing.reduction_reserve_bytes = u64::MAX;
    assert!(overflowing.cohort_requirements(config, transport,
        Int8JsonSparseLimits { max_rows_per_step: 4096 }).is_err());
}
