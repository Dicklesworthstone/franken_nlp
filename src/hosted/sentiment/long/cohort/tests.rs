//! Hosted quotes and physical ownership for complete sentiment cohorts.
use super::*;
use crate::{
    native_engine::{decode::DecodeCancellationKind, lmhead::NANBEIGE_VOCAB_SIZE,
        strict_int8::scoring::cohort::task::fixtures},
    tasks::{mapreduce::ChunkLimits, sentiment::SentimentAggregationPolicy},
    tokenizer::untrusted::SafeBpeLimits,
};

fn fixture() -> (Int8SentimentMapHostConfig, SentimentRequest) {
    let digest = Sha256Digest::of_bytes(b"sentiment-map-cohort-host-fixture");
    let native = NativeLimits { context_tokens: 256, allocator_reserve_bytes: 65_536,
        run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 100_000,
            cleanup_reserve_bytes: 65_536 } };
    let budget = TaskBudget { max_input_tokens: 128, max_output_tokens: 16, max_output_bytes: 65_536,
        max_grammar_states: 4096,
        max_kv_bytes: Int8MemoryRequirement::for_context(native.context_tokens).unwrap().kv_bytes * 4 };
    let config = Int8SentimentMapHostConfig {
        identity: fixtures::identity("sentiment-v1", digest, digest), native,
        planning: SentimentLimits::default(),
        mapping: Int8SentimentMapLimits { chunks: ChunkLimits {
            max_input_bytes: 4096, max_chunk_bytes: 512, max_chunk_tokens: 128,
            context_tokens: native.context_tokens, reserved_tokens: 16, max_chunks: 64,
            max_tokenizer_calls: 1024 },
            max_model_work: Int8Work::for_sequence(0, 1024, 20 * NANBEIGE_VOCAB_SIZE).unwrap(),
            max_retained_result_bytes: 8 * 1024 * 1024, max_result_bytes: 1024 * 1024,
            aggregation: SentimentAggregationPolicy::default() },
        preparation_reserve_bytes: 128 * 1024 * 1024,
    };
    let request = SentimentRequest { document: "first section\r\n第二节🙂".to_owned(),
        axes: vec![SentimentAxis::Valence, SentimentAxis::Arousal], budget };
    (config, request)
}

#[test]
fn hosted_and_pre_input_cohort_quotes_match_for_every_axis_width_and_window() {
    let (config, request) = fixture();
    for axes in 1..=4 {
        for chunks in [1, 2, 16, 64] {
            let pure = Int8SentimentMapMemoryLimits {
                context_tokens: config.native.context_tokens,
                preparation_reserve_bytes: config.preparation_reserve_bytes,
                allocator_reserve_bytes: config.native.allocator_reserve_bytes, max_axes: axes,
            }.cohort_requirements(request.budget, config.planning, config.mapping, chunks).unwrap();
            let hosted = config.cohort_requirements_with_max_heads(request.budget, axes, chunks).unwrap();
            assert_eq!(hosted, pure);
        }
    }
    assert_eq!(config.cohort_requirements(request.budget, 2).unwrap(),
        config.cohort_requirements_with_max_heads(request.budget, 4, 2).unwrap());
}

#[test]
fn compact_encoder_and_worker_ownership_are_additional_to_complete_native_window() {
    let (config, request) = fixture();
    let policy = SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 4096,
        max_pair_checks: 100_000, max_pair_bytes: 1_000_000 };
    let byte = scheduled_requirements(&config, request.budget, request.axes.len(),
        &UntrustedEncoding::ByteFallback, 2, Some(4)).unwrap();
    let compact = scheduled_requirements(&config, request.budget, request.axes.len(),
        &UntrustedEncoding::SafeBpeV1(policy), 2, Some(4)).unwrap();
    assert_eq!(compact.memory.input_bytes - byte.memory.input_bytes,
        policy.requirements().unwrap().workspace_bytes);
    assert_eq!(compact.memory.native, byte.memory.native);
    assert_eq!(compact.task_workspace_bytes, byte.task_workspace_bytes);
    assert!(dispatch::int8_prefill_team_workspace_bytes(4, byte.max_heads).unwrap()
        > dispatch::int8_prefill_team_workspace_bytes(4, 1).unwrap());
    for width in [0, 1, 65, usize::MAX] {
        assert!(scheduled_requirements(&config, request.budget, request.axes.len(),
            &UntrustedEncoding::ByteFallback, 2, Some(width)).is_err());
    }
}

#[test]
fn task_axis_kv_authority_is_not_borrowed_from_other_chunks() {
    let (config, mut request) = fixture();
    let row = Int8MemoryRequirement::for_context(config.native.context_tokens).unwrap();
    request.budget.max_kv_bytes = row.kv_bytes * request.axes.len() as u64;
    assert!(config.cohort_requirements_with_max_heads(request.budget, request.axes.len(), 8).is_ok());
    request.budget.max_kv_bytes -= 1;
    assert!(matches!(config.cohort_requirements_with_max_heads(request.budget, request.axes.len(), 8),
        Err(HostedError::SentimentMap(Int8SentimentMapError::Admission))));
}

#[test]
fn transferred_source_and_axis_spare_capacity_remain_charged_beside_the_window() {
    let (config, mut request) = fixture();
    let required = config.cohort_requirements_with_max_heads(request.budget, request.axes.len(), 2).unwrap();
    let before = owned_input_bytes(&request, &config, required.memory).unwrap();
    request.document.reserve_exact(config.mapping.chunks.max_input_bytes * 2);
    request.axes.reserve_exact(64);
    let after = owned_input_bytes(&request, &config, required.memory).unwrap();
    assert!(after > before);
    assert!(after >= required.memory.input_bytes
        + request.document.capacity().saturating_sub(config.mapping.chunks.max_input_bytes) as u64
        + request.axes.capacity().saturating_sub(4) as u64 * std::mem::size_of::<SentimentAxis>() as u64);
}

#[test]
fn cancellation_and_owned_outputs_retain_the_existing_typed_boundary() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit] {
        let error = checkpoint(&mut Stop(cause)).unwrap_err();
        let HostedError::SentimentMap(error) = error else { panic!("lost task error"); };
        assert_eq!(error.cancellation(), Some(cause));
    }
    fn send<T: Send + 'static>() {}
    send::<MapInput>();
    send::<MapTeamAdmission>();
    send::<HostedOutput<Int8SentimentMapCohortRun>>();
    send::<HostedInt8TeamResult<Int8SentimentMapCohortRun>>();
    let _ = NlpEngine::map_int8_sentiment_cohorts;
    let _ = NlpEngine::map_int8_sentiment_cohorts_with_threads;
}
