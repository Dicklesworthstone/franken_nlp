//! Admission geometry and ownership declarations; these pure regressions do
//! not stand in for a real model or numerical parity evidence.
use super::*;
use crate::{batch::BatchWork, tokenizer::untrusted::SafeBpeLimits,
    validation::grounded_fields::GroundingBudget};
use crate::hosted::semantic::document::tests::population_fixture;

fn fixture() -> (TaskBudget, Int8SemanticOptions, Int8SemanticObjectDocumentHostLimits,
    Int8SemanticObjectDocumentBatchLimits, CorpusLimits) {
    let (request, options, host) = population_fixture();
    let v = host.extraction.mapping.verification;
    let work = Int8SemanticObjectDocumentBatchLimits {
        max_model_work: options.max_model_work.checked_add(options.max_model_work).unwrap(),
        max_mask_node_visits: host.extraction.mapping.mapping.max_mask_visits * 2,
        max_verification: GroundingBudget { max_fields: v.max_fields * 2,
            max_matches: v.max_matches * 2, max_scan_steps: v.max_scan_steps * 2 },
    };
    let limits = CorpusLimits { native: host.native, preparation_reserve_bytes: host.preparation_reserve_bytes,
        io_reserve_bytes: 65_536, transport: BatchLimits { max_line_bytes: 4096,
            max_document_bytes: host.extraction.mapping.mapping.chunks.max_input_bytes,
            max_output_line_bytes: options.limits.max_output_bytes as usize + 4096,
            max_output_bytes: 8 << 20, max_work: BatchWork {
                forward_positions: work.max_model_work.forward_positions,
                projected_logits: work.max_model_work.projected_logits }, ..BatchLimits::default() } };
    (request.budget, options, host, work, limits)
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}
fn quote(task: TaskBudget, options: &Int8SemanticOptions, host: Int8SemanticObjectDocumentHostLimits,
    work: Int8SemanticObjectDocumentBatchLimits, limits: CorpusLimits)
    -> Result<Int8SemanticObjectDocumentCorpusRequirements, HostedError> {
    int8_semantic_object_document_corpus_requirements(task, options, &UntrustedEncoding::ByteFallback,
        None, host, work, limits, None, None)
}

#[test]
fn complete_document_owners_and_transport_are_additive_for_every_schedule() {
    let (task, options, host, work, limits) = fixture();
    for schedule in [None, Some(prefill(1)), Some(prefill(4))] {
        for threads in [None, Some(2), Some(4)] {
            let document = int8_semantic_object_document_requirements(task, &options,
                &UntrustedEncoding::ByteFallback, host, schedule, threads).unwrap();
            let corpus = int8_semantic_object_document_corpus_requirements(task, &options,
                &UntrustedEncoding::ByteFallback, None, host, work, limits, schedule, threads).unwrap();
            assert_eq!(corpus.native, document.native);
            assert_eq!(corpus.native_workspace_bytes, document.workspace_bytes);
            assert_eq!(corpus.output_bytes, document.output_reservation_bytes);
            assert_eq!(corpus.team_workspace_bytes, document.team_workspace_bytes);
            assert_eq!(corpus.preparation_bytes, preparation_with_defaults(document.preparation_bytes, &options, host, 0).unwrap());
            assert!(corpus.preparation_bytes > document.preparation_bytes);
            assert_eq!(corpus.input_bytes - corpus.preparation_bytes,
                limits.reservation_bytes().unwrap() - limits.preparation_reserve_bytes);
            assert_eq!(corpus.total_bytes().unwrap(), document.total_bytes().unwrap()
                + corpus.input_bytes - document.preparation_bytes);
        }
    }
}

#[test]
fn compact_population_quotes_one_shared_ledger_beside_every_retained_program() {
    let (task, options, host, work, limits) = fixture();
    let call = SafeBpeLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 29 };
    let encoding = UntrustedEncoding::SafeBpeV1(call);
    let total = SafeBpeWorkLimits { max_input_bytes: 2 * call.max_input_bytes as u64,
        max_output_tokens: 2 * call.max_output_tokens as u64,
        max_pair_checks: 2 * call.max_pair_checks, max_pair_bytes: 2 * call.max_pair_bytes };
    let byte = quote(task, &options, host, work, limits).unwrap();
    let compact = int8_semantic_object_document_corpus_requirements(task, &options,
        &encoding, Some(total), host, work, limits, None, None).unwrap();
    assert_eq!(compact.preparation_bytes - byte.preparation_bytes, call.requirements().unwrap().workspace_bytes + 1024);
    assert_eq!(compact.native, byte.native); assert_eq!(compact.output_bytes, byte.output_bytes);
    assert!(int8_semantic_object_document_corpus_requirements(task, &options,
        &encoding, None, host, work, limits, None, None).is_err());
    assert!(int8_semantic_object_document_corpus_requirements(task, &options,
        &UntrustedEncoding::ByteFallback, Some(total), host, work, limits, None, None).is_err());
}

#[test]
fn mismatched_transport_and_invocation_authority_refuse_before_io() {
    for axis in 0..11 {
        let (task, options, host, mut work, mut limits) = fixture();
        match axis {
            0 => limits.native.context_tokens += 1,
            1 => limits.native.allocator_reserve_bytes += 1,
            2 => limits.native.run.max_checkpoints += 1,
            3 => limits.preparation_reserve_bytes += 1,
            4 => limits.transport.max_document_bytes += 1,
            5 => limits.transport.max_work.forward_positions -= 1,
            6 => limits.transport.max_work.projected_logits -= 1,
            7 => limits.transport.max_output_line_bytes = options.limits.max_output_bytes as usize - 1,
            8 => work.max_mask_node_visits = host.extraction.mapping.mapping.max_mask_visits - 1,
            9 => work.max_verification.max_fields = host.extraction.mapping.verification.max_fields - 1,
            _ => work.max_verification.max_scan_steps = host.extraction.mapping.verification.max_scan_steps - 1,
        }
        assert!(quote(task, &options, host, work, limits).is_err(), "axis {axis}");
    }
}

#[test]
fn equal_memory_map_and_review_bounds_still_have_distinct_admission_authority() {
    let (_, _, host, _, _) = fixture();
    for axis in 0..7 {
        let mut changed = host.extraction;
        match axis {
            0 => changed.mapping.mapping.mask_visits_per_chunk -= 1,
            1 => changed.mapping.mapping.max_model_work.attention_pairs -= 1,
            2 => changed.mapping.verification.max_scan_steps -= 1,
            3 => changed.mapping.mapping.chunks.max_tokenizer_calls -= 1,
            4 => changed.mapping.mapping.reduction.reduce_fan_in += 1,
            5 => changed.reconciliation.max_origins -= 1,
            _ => changed.mapping.mapping.mask_limits.checkpoint_interval_nodes += 1,
        }
        assert!(!same_extraction_limits(host.extraction, changed), "axis {axis}");
    }
    for axis in 0..4 {
        let mut changed = host.review;
        match axis {
            0 => changed.aggregation.minimum_classified_coverage_ppm =
                if changed.aggregation.minimum_classified_coverage_ppm == 0 { 1 } else { 0 },
            1 => changed.chunks.max_tokenizer_calls -= 1,
            2 => changed.max_model_work.projections.multiply_accumulates -= 1,
            _ => changed.max_retained_result_bytes -= 1,
        }
        assert!(!same_review_limits(host.review, changed), "axis {axis}");
    }
}
