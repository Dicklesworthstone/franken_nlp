//! Admission and original-owner regressions. Native parity and task quality
//! remain separate model-present gates; these fixtures mint no native success.
use super::*;
use crate::{
    native_engine::decode::DecodeCancellationKind,
    tasks::{judge::{FaithfulnessAggregationPolicy, FaithfulnessPolicy}, mapreduce::ChunkLimits,
        source_planning::quantized::long::question::synthesis::{QuestionSynthesisLimits,
            hierarchy::QuestionHierarchyLimits}},
    tokenizer::untrusted::SafeBpeLimits,
};

fn fixture(hierarchical: bool) -> (Int8QuestionDocumentBatchConfig, Int8SourceSemanticOptions,
    Int8SemanticQuestionDocumentHostLimits) {
    let mut config = crate::jobs::question_document::quantized::tests::config();
    config.synthesis = Some(QuestionSynthesisLimits { max_evidence_passages: 8, max_evidence_bytes: 4096 });
    if hierarchical {
        config.hierarchy = Some(QuestionHierarchyLimits { max_levels: 3, max_passes: 4,
            max_tokenizer_calls: 1024, max_tokenizer_bytes: 1 << 20 });
    }
    let options = Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 64, max_evidence_windows: 2, max_evidence_spans: 2 },
        judge_budget: TaskBudget { max_input_tokens: 8128, max_output_tokens: 64,
            max_output_bytes: 16_384, max_grammar_states: 4096, max_kv_bytes: config.budget.max_kv_bytes },
        limits: SourceSemanticLimits { max_statements: 1, max_source_bytes: 4096,
            max_claim_bytes: 2048, max_total_claim_bytes: 4096, max_total_prompt_tokens: 1_000_000,
            max_total_projected_logits: 100_000_000, max_output_bytes: 8 << 20 },
        max_model_work: config.max_model_work };
    let host = Int8SemanticQuestionDocumentHostLimits {
        native: NativeLimits { context_tokens: 8192, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        judge_planning: JudgeLimits { max_total_prompt_tokens: 65_536, max_total_candidate_tokens: 4096,
            max_total_projected_logits: 10_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() },
        review: Int8FaithfulnessMapLimits {
            chunks: ChunkLimits { max_input_bytes: 6144, max_chunk_bytes: 64, max_chunk_tokens: 64,
                context_tokens: 8192, reserved_tokens: 64, max_chunks: 128, max_tokenizer_calls: 1024 },
            max_model_work: config.max_model_work, max_retained_result_bytes: 1 << 20,
            max_result_bytes: 1 << 20, aggregation: FaithfulnessAggregationPolicy::default() },
        preparation_reserve_bytes: MIN_PREPARATION_BYTES, reduction_reserve_bytes: 1 << 20 };
    (config, options, host)
}
fn quote(config: Int8QuestionDocumentBatchConfig, options: &Int8SourceSemanticOptions,
    host: Int8SemanticQuestionDocumentHostLimits) -> Result<Int8SemanticQuestionDocumentRequirements, HostedError> {
    int8_semantic_question_document_requirements(config, options, &UntrustedEncoding::ByteFallback,
        None, host, None, None)
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn complete_generation_and_one_original_source_review_share_one_native_geometry() {
    for hierarchical in [false, true] {
        let (config, mut options, host) = fixture(hierarchical);
        let required = quote(config, &options, host).unwrap();
        let review = review_host(host).requirements(options.judge_budget).unwrap();
        let (generation, original) = generation_requirements(config, host).unwrap();
        assert_eq!(required.native, generation.native);
        assert_eq!(required.native, review.native);
        assert!(required.preparation_bytes > original + generation.document_workspace_bytes
            + generation.output_reservation_bytes + generation_program_bytes(config).unwrap()
            + review.input_bytes - host.preparation_reserve_bytes + review.output_reservation_bytes);
        assert_eq!(generation.max_output_tokens, if hierarchical { 4 * 64 } else { 0 });
        // A QA result has one final statement even when the caller allows more.
        options.limits.max_statements = 32;
        assert_eq!(quote(config, &options, host).unwrap(), required);
        let mut larger = host; larger.preparation_reserve_bytes += 4096;
        assert_eq!(quote(config, &options, larger).unwrap().preparation_bytes - required.preparation_bytes, 4096);
    }
}

#[test]
fn every_question_copy_and_live_generation_program_is_charged() {
    for hierarchical in [false, true] {
        let (mut config, options, host) = fixture(hierarchical);
        let original = quote(config, &options, host).unwrap();
        config.max_question_bytes += 1;
        let wider = quote(config, &options, host).unwrap();
        assert_eq!(wider.preparation_bytes - original.preparation_bytes,
            (config.mapping.chunks.max_chunks as u64 + 1 + config.continuation_passes() as u64) * 64 + 8);
        assert_eq!(wider.native, original.native);
        assert_eq!(wider.output_reservation_bytes, original.output_reservation_bytes);
        for axis in 0..5 {
            let mut bigger = config;
            match axis {
                0 => bigger.planning.compiler.max_schema_bytes *= 2,
                1 => bigger.planning.compiler.max_states *= 2,
                2 => bigger.planning.compiler.max_transitions *= 2,
                3 => bigger.planning.compiler.max_mask_bytes *= 2,
                _ => bigger.planning.source.index.max_index_bytes *= 2,
            }
            let expanded = quote(bigger, &options, host).unwrap();
            assert!(expanded.preparation_bytes > wider.preparation_bytes, "axis {axis}");
            assert_eq!(expanded.native, wider.native);
            assert_eq!(expanded.output_reservation_bytes, wider.output_reservation_bytes);
        }
    }
}

#[test]
fn four_schedules_add_only_their_admitted_prompt_and_worker_payloads() {
    let call = SafeBpeLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 };
    let total = SafeBpeWorkLimits { max_input_bytes: 1 << 30, max_output_tokens: 1 << 30,
        max_pair_checks: 1 << 36, max_pair_bytes: 1 << 40 };
    for hierarchical in [false, true] {
        let (config, options, host) = fixture(hierarchical);
        let byte = quote(config, &options, host).unwrap();
        let encoding = UntrustedEncoding::SafeBpeV1(call);
        let compact = int8_semantic_question_document_requirements(config, &options, &encoding,
            Some(total), host, None, None).unwrap();
        assert_eq!(compact.preparation_bytes - byte.preparation_bytes,
            call.requirements().unwrap().workspace_bytes + 1024);
        for prompt in [None, Some(prefill(4))] {
            for threads in [None, Some(3)] {
                let scheduled = int8_semantic_question_document_requirements(config, &options, &encoding,
                    Some(total), host, prompt, threads).unwrap();
                assert_eq!(scheduled.native, compact.native);
                assert_eq!(scheduled.preparation_bytes, compact.preparation_bytes);
                assert_eq!(scheduled.output_reservation_bytes, compact.output_reservation_bytes);
                let prompt_bytes = prompt.map_or(0, |p| p.validate().unwrap());
                let workers = threads.map_or(0, |width| dispatch::int8_prefill_team_workspace_bytes(
                    width, prompt.map_or(1, |p| p.max_batch_rows)).unwrap());
                assert_eq!(scheduled.workspace_bytes - compact.workspace_bytes, prompt_bytes);
                assert_eq!(scheduled.team_workspace_bytes, workers);
                assert_eq!(scheduled.total_bytes().unwrap() - compact.total_bytes().unwrap(), prompt_bytes + workers);
            }
        }
        assert!(int8_semantic_question_document_requirements(config, &options, &encoding,
            None, host, None, None).is_err());
        assert!(int8_semantic_question_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
            Some(total), host, None, None).is_err());
    }
}

#[test]
fn incomplete_question_source_or_review_authority_refuses_before_private_io() {
    for axis in 0..22 {
        let (mut config, mut options, mut host) = fixture(false);
        match axis {
            0 => config.synthesis = None,
            1 => host.review.chunks.max_input_bytes -= 1,
            2 => host.review.chunks.context_tokens -= 1,
            3 => options.judge_budget.max_kv_bytes -= 1,
            4 => options.limits.max_source_bytes -= 1,
            5 => options.limits.max_statements = 0,
            6 => options.limits.max_output_bytes = 2,
            7 => options.experimental_opt_in = false,
            8 => options.max_model_work.forward_positions = config.mapping.max_model_work.forward_positions - 1,
            9 => host.preparation_reserve_bytes -= 1,
            10 => host.reduction_reserve_bytes = 0,
            11 => host.native.allocator_reserve_bytes = 0,
            12 => host.native.run.cleanup_reserve_bytes = 0,
            13 => host.judge_planning.per_head.max_candidates = 2,
            14 => host.judge_planning.max_total_candidate_tokens = 0,
            15 => host.review.max_retained_result_bytes = 0,
            16 => config.planning.compiler.max_schema_bytes = 0,
            17 => host.preparation_reserve_bytes = u64::MAX,
            18 => config.max_verification.max_scan_steps = 0,
            19 => config.mapping.mask_limits.checkpoint_interval_nodes = 0,
            20 => options.limits.max_claim_bytes = config.max_question_bytes - 1,
            _ => options.limits.max_total_claim_bytes = config.max_question_bytes - 1,
        }
        assert!(quote(config, &options, host).is_err(), "axis {axis}");
    }
    let (config, mut options, host) = fixture(false);
    // Outer declarations can be tighter than a whole population ceiling, but
    // actual generation and every review debit must fit the same allowance.
    options.max_model_work = config.mapping.max_model_work;
    let required = quote(config, &options, host).unwrap();
    assert!(Int8SemanticQuestionDocumentRequirements { preparation_bytes: u64::MAX, ..required }.total_bytes().is_err());
}

#[test]
fn invalid_prompt_or_worker_declarations_refuse_before_native_allocation() {
    let (config, options, host) = fixture(false);
    for rows in [0, 65, usize::MAX] {
        let schedule = Int8PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: u64::MAX };
        assert!(int8_semantic_question_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
            None, host, Some(schedule), None).is_err());
    }
    let mut short = prefill(4); short.max_extra_scratch_bytes -= 1;
    assert!(int8_semantic_question_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
        None, host, Some(short), None).is_err());
    for width in [0, 1, 65, usize::MAX] {
        assert!(int8_semantic_question_document_requirements(config, &options, &UntrustedEncoding::ByteFallback,
            None, host, None, Some(width)).is_err());
    }
}

#[test]
fn equal_memory_geometry_cannot_replace_the_admitted_review_policy() {
    let (_, _, host) = fixture(false);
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
fn both_original_string_owners_charge_actual_spare_capacity_through_join() {
    use crate::batch::source::quantized::question::semantic::tests::{
        fixture as prepared_fixture, fixture_with_input, SOURCE, QUESTION,
    };
    let baseline = prepared_fixture(false, false);
    assert_eq!(retained_excess(&baseline).unwrap(), 0);
    let source_bound = baseline.generation_config().mapping.chunks.max_input_bytes + 1;
    let question_bound = baseline.generation_config().max_question_bytes + 1;
    for (source_extra, question_extra) in [(73, 0), (0, 97), (73, 97)] {
        let mut source = String::with_capacity(source_bound + source_extra);
        source.push_str(SOURCE);
        let mut question = String::with_capacity(question_bound + question_extra);
        question.push_str(QUESTION);
        let capacities = (source.capacity(), question.capacity());
        let prepared = fixture_with_input(false, false, source, question);
        assert_eq!((prepared.source_capacity_bytes(), prepared.question_capacity_bytes()), capacities);
        assert_eq!((prepared.source_bytes(), prepared.question_bytes()), (SOURCE.len(), QUESTION.len()));
        assert_eq!(retained_excess(&prepared).unwrap(),
            (capacities.0 - source_bound + capacities.1 - question_bound) as u64);
    }
}

#[test]
fn cancellation_and_the_original_owned_boundary_remain_typed() {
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
        let HostedError::SemanticQuestionDocument(inner) = error else { panic!("lost document cancellation") };
        assert_eq!(inner.cancellation(), Some(cause));
    }
    fn send<T: Send + 'static>() {}
    send::<Input>(); send::<Admission>(); send::<Int8SemanticQuestionDocumentRun>();
    let _serial = NlpEngine::execute_int8_semantic_question_document;
    let _prefill = NlpEngine::execute_int8_semantic_question_document_layer_major;
    let _team = NlpEngine::execute_int8_semantic_question_document_with_threads;
    let _combined = NlpEngine::execute_int8_semantic_question_document_layer_major_with_threads;
}
