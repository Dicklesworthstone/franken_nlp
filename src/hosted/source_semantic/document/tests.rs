//! Pure admission and original-owner regressions. These definitions do not
//! establish model quality or authorize synthetic successful native receipts.
use super::*;
use crate::{
    native_engine::decode::DecodeCancellationKind,
    tasks::{judge::{FaithfulnessAggregationPolicy, FaithfulnessPolicy}, mapreduce::ChunkLimits},
    tokenizer::untrusted::SafeBpeLimits,
};

fn fixture(mode: usize) -> (Int8SummaryDocumentBatchConfig, Int8SourceSemanticOptions,
    Int8SemanticSummaryDocumentHostLimits) {
    let config = crate::jobs::summary_document::tests::config(mode);
    let options = Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 64, max_evidence_windows: 2, max_evidence_spans: 2 },
        judge_budget: TaskBudget { max_input_tokens: 8128, max_output_tokens: 64,
            max_output_bytes: 16_384, max_grammar_states: 4096, max_kv_bytes: config.budget.max_kv_bytes },
        limits: SourceSemanticLimits { max_statements: 32, max_source_bytes: 4096,
            max_claim_bytes: 128, max_total_claim_bytes: 4096, max_total_prompt_tokens: 1_000_000,
            max_total_projected_logits: 100_000_000, max_output_bytes: 8 << 20 },
        max_model_work: config.max_model_work };
    let host = Int8SemanticSummaryDocumentHostLimits {
        native: NativeLimits { context_tokens: 8192, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        judge_planning: JudgeLimits { max_total_prompt_tokens: 65_536, max_total_candidate_tokens: 4096,
            max_total_projected_logits: 10_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() },
        review: Int8FaithfulnessMapLimits {
            chunks: ChunkLimits { max_input_bytes: 4224, max_chunk_bytes: 64, max_chunk_tokens: 64,
                context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 1024 },
            max_model_work: config.max_model_work, max_retained_result_bytes: 1 << 20,
            max_result_bytes: 1 << 20, aggregation: FaithfulnessAggregationPolicy::default() },
        preparation_reserve_bytes: MIN_PREPARATION_BYTES, reduction_reserve_bytes: 1 << 20 };
    (config, options, host)
}
fn quote(config: Int8SummaryDocumentBatchConfig, options: &Int8SourceSemanticOptions,
    host: Int8SemanticSummaryDocumentHostLimits) -> Result<Int8SemanticSummaryDocumentRequirements, HostedError> {
    int8_semantic_summary_document_requirements(config, options, &UntrustedEncoding::ByteFallback,
        None, host, None, None)
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn every_mode_keeps_its_real_generation_frontier_and_every_final_bullet_review() {
    for mode in 0..3 {
        let (config, mut options, host) = fixture(mode);
        options.limits.max_statements = 16;
        let sixteen = quote(config, &options, host).unwrap();
        options.limits.max_statements = 32;
        let thirty_two = quote(config, &options, host).unwrap();
        let review = review_host(host).requirements(options.judge_budget).unwrap();
        let (generation, original) = generation_requirements(config, host).unwrap();
        assert_eq!(thirty_two.preparation_bytes - sixteen.preparation_bytes,
            16 * (review.input_bytes - host.preparation_reserve_bytes + review.output_reservation_bytes + 4096));
        assert!(sixteen.preparation_bytes > original + generation.document_workspace_bytes
            + generation.output_reservation_bytes + generation_program_bytes(config).unwrap());
        assert_eq!(sixteen.native, generation.native);
        assert_eq!(sixteen.native, thirty_two.native);
        assert_eq!(sixteen.workspace_bytes, thirty_two.workspace_bytes);
        assert_eq!(sixteen.output_reservation_bytes, thirty_two.output_reservation_bytes);
        let mut larger_reserve = host; larger_reserve.preparation_reserve_bytes += 4096;
        assert_eq!(quote(config, &options, larger_reserve).unwrap().preparation_bytes
            - thirty_two.preparation_bytes, 4096);
    }
}

#[test]
fn small_published_results_cannot_hide_retained_chunk_programs_or_source_indices() {
    let (mut config, options, host) = fixture(0);
    config.aggregation.max_result_bytes = 2;
    let baseline = quote(config, &options, host).unwrap();
    for axis in 0..5 {
        let mut larger = config;
        match axis {
            0 => larger.planning.compiler.max_schema_bytes *= 2,
            1 => larger.planning.compiler.max_states *= 2,
            2 => larger.planning.compiler.max_transitions *= 2,
            3 => larger.planning.compiler.max_mask_bytes *= 2,
            _ => larger.planning.source.index.max_index_bytes *= 2,
        }
        let expanded = quote(larger, &options, host).unwrap();
        assert!(expanded.preparation_bytes > baseline.preparation_bytes, "axis {axis}");
        assert_eq!(expanded.native, baseline.native);
        assert_eq!(expanded.output_reservation_bytes, baseline.output_reservation_bytes);
    }
}

#[test]
fn all_four_schedules_share_one_encoder_and_keep_the_same_retained_frontiers() {
    let call = SafeBpeLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 };
    let total = SafeBpeWorkLimits { max_input_bytes: 1 << 30, max_output_tokens: 1 << 30,
        max_pair_checks: 1 << 36, max_pair_bytes: 1 << 40 };
    for mode in 0..3 {
        let (config, options, host) = fixture(mode);
        let byte = quote(config, &options, host).unwrap();
        let encoding = UntrustedEncoding::SafeBpeV1(call);
        let serial = int8_semantic_summary_document_requirements(config, &options, &encoding,
            Some(total), host, None, None).unwrap();
        assert_eq!(serial.preparation_bytes - byte.preparation_bytes, call.requirements().unwrap().workspace_bytes + 1024);
        for prompt in [None, Some(prefill(4))] {
            for threads in [None, Some(3)] {
                let scheduled = int8_semantic_summary_document_requirements(config, &options, &encoding,
                    Some(total), host, prompt, threads).unwrap();
                assert_eq!(scheduled.native, serial.native);
                assert_eq!(scheduled.preparation_bytes, serial.preparation_bytes);
                assert_eq!(scheduled.output_reservation_bytes, serial.output_reservation_bytes);
                let prompt_bytes = prompt.map_or(0, |p| p.validate().unwrap());
                let workers = threads.map_or(0, |width| dispatch::int8_prefill_team_workspace_bytes(
                    width, prompt.map_or(1, |p| p.max_batch_rows)).unwrap());
                assert_eq!(scheduled.workspace_bytes - serial.workspace_bytes, prompt_bytes);
                assert_eq!(scheduled.team_workspace_bytes, workers);
                assert_eq!(scheduled.total_bytes().unwrap() - serial.total_bytes().unwrap(), prompt_bytes + workers);
            }
        }
        assert!(int8_semantic_summary_document_requirements(config, &options, &encoding,
            None, host, None, None).is_err());
        assert!(int8_semantic_summary_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
            Some(total), host, None, None).is_err());
    }
}

#[test]
fn missing_complete_source_or_stage_authority_refuses_before_private_io() {
    for axis in 0..19 {
        let (mut config, mut options, mut host) = fixture(0);
        match axis {
            0 => host.review.chunks.max_input_bytes -= 1,
            1 => host.review.chunks.context_tokens -= 1,
            2 => options.judge_budget.max_kv_bytes -= 1,
            3 => options.limits.max_source_bytes -= 1,
            4 => options.limits.max_statements = config.aggregation.max_bullets - 1,
            5 => options.limits.max_output_bytes = 2,
            6 => options.experimental_opt_in = false,
            7 => options.max_model_work.forward_positions = config.mapping.max_model_work.forward_positions - 1,
            8 => host.preparation_reserve_bytes -= 1,
            9 => host.reduction_reserve_bytes = 0,
            10 => host.native.allocator_reserve_bytes = 0,
            11 => host.native.run.cleanup_reserve_bytes = 0,
            12 => host.judge_planning.per_head.max_candidates = 2,
            13 => host.judge_planning.max_total_candidate_tokens = 0,
            14 => host.review.max_retained_result_bytes = 0,
            15 => config.planning.compiler.max_schema_bytes = 0,
            16 => host.preparation_reserve_bytes = u64::MAX,
            17 => config.max_verification.max_scan_steps = 0,
            _ => config.mapping.mask_limits.checkpoint_interval_nodes = 0,
        }
        assert!(quote(config, &options, host).is_err(), "axis {axis}");
    }
    let (config, mut options, host) = fixture(0);
    // Population and individual review maxima cannot renew the actual combined
    // document allowance. They also need not artificially narrow admission.
    options.max_model_work = config.mapping.max_model_work;
    assert!(quote(config, &options, host).is_ok());
    let required = quote(config, &options, host).unwrap();
    assert!(Int8SemanticSummaryDocumentRequirements { preparation_bytes: u64::MAX, ..required }.total_bytes().is_err());
}

#[test]
fn invalid_prompt_or_worker_declarations_never_reach_native_allocation() {
    let (config, options, host) = fixture(0);
    for rows in [0, 65, usize::MAX] {
        let schedule = Int8PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: u64::MAX };
        assert!(int8_semantic_summary_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
            None, host, Some(schedule), None).is_err());
    }
    let mut short = prefill(4); short.max_extra_scratch_bytes -= 1;
    assert!(int8_semantic_summary_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
        None, host, Some(short), None).is_err());
    for width in [0, 1, 65, usize::MAX] {
        assert!(int8_semantic_summary_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
            None, host, None, Some(width)).is_err());
    }
}

#[test]
fn equal_memory_geometry_cannot_replace_the_actual_review_policy() {
    let (_, _, host) = fixture(0);
    for axis in 0..10 {
        let mut changed = host.judge_planning;
        match axis {
            0 => changed.max_total_prompt_tokens += 1,
            1 => changed.max_total_candidate_tokens += 1,
            2 => changed.max_total_projected_logits += 1,
            3 => changed.max_output_bytes += 1,
            4 => changed.per_head.max_candidates += 1,
            5 => changed.per_head.max_total_tokens += 1,
            6 => changed.per_head.max_nodes += 1,
            7 => changed.per_head.max_depth += 1,
            8 => changed.per_head.max_candidate_id_bytes += 1,
            _ => changed.per_head.max_projected_logits += 1,
        }
        assert!(!same_planning(host.judge_planning, changed), "axis {axis}");
    }
    let mut changed = host.review;
    changed.aggregation.minimum_classified_coverage_ppm ^= 1;
    assert!(!same_review(host.review, changed));
    changed = host.review;
    changed.max_model_work.projections.multiply_accumulates += 1;
    assert!(!same_review(host.review, changed));
}

#[test]
fn actual_original_source_capacity_and_its_eof_sentinel_are_charged() {
    use crate::batch::source::quantized::summary::semantic::tests::{fixture, fixture_with_source};
    let ordinary = fixture(0, false);
    let declared = ordinary.generation_config().mapping.chunks.max_input_bytes + 1;
    for spare in [0, 65_536] {
        let mut original = String::with_capacity(declared + spare);
        original.push_str("A city has 20 people.");
        let actual = original.capacity();
        let prepared = fixture_with_source(0, false, original);
        assert_eq!(prepared.source_capacity_bytes(), actual);
        assert_eq!(retained_excess(&prepared).unwrap(), actual.saturating_sub(declared) as u64);
    }
}

#[test]
fn every_cancellation_cause_and_original_owned_boundary_remain_typed() {
    use DecodeCancellationKind::*;
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = poll(&mut Stop(cause)).unwrap_err();
        assert!(error.source().is_some());
        assert_eq!(error.to_string(), format!("{error:?}"));
        let HostedError::SemanticSummaryDocument(inner) = error else { panic!("lost document cancellation") };
        assert_eq!(inner.cancellation(), Some(cause));
    }
    fn send<T: Send + 'static>() {}
    send::<Input>(); send::<Admission>(); send::<Int8SemanticSummaryDocumentRun>();
    let _serial = NlpEngine::execute_int8_semantic_summary_document;
    let _prefill = NlpEngine::execute_int8_semantic_summary_document_layer_major;
    let _team = NlpEngine::execute_int8_semantic_summary_document_with_threads;
    let _combined = NlpEngine::execute_int8_semantic_summary_document_layer_major_with_threads;
}
