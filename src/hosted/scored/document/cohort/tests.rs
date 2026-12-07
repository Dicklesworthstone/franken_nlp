//! Whole-window resource and ownership contracts; no model is loaded.
use super::*;
use crate::{
    native_engine::{decode::DecodeCancellationKind, lmhead::NANBEIGE_VOCAB_SIZE,
        strict_int8::Int8Work},
    tasks::{classify::{ClassificationAggregationPolicy, ClassificationPolicy},
        mapreduce::ChunkLimits},
    tokenizer::untrusted::SafeBpeLimits,
};

fn fixture() -> (ClassificationRequest, Int8ClassificationMapHostConfig) {
    let context = 1024;
    let task = TaskBudget { max_input_tokens: 768, max_output_tokens: 16,
        max_output_bytes: 65_536, max_grammar_states: 4096,
        max_kv_bytes: Int8MemoryRequirement::for_context(context).unwrap().kv_bytes * 4 };
    let request = ClassificationRequest { document: "first section\r\n第二节🙂".to_owned(),
        labels: ["alpha", "beta"].map(|id| ClassificationLabel {
            id: id.to_owned(), description: String::new() }).to_vec(),
        mode: ClassificationMode::Exclusive, policy: ClassificationPolicy::default(), budget: task };
    let config = Int8ClassificationMapHostConfig {
        native: NativeLimits { context_tokens: context, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(10), max_checkpoints: 1000,
                cleanup_reserve_bytes: 65_536 } },
        planning: ClassificationLimits { max_input_bytes: 4096, max_labels: 4,
            max_total_label_bytes: 1024, ..Default::default() },
        mapping: Int8ClassificationMapLimits { chunks: ChunkLimits { max_input_bytes: 4096,
            max_chunk_bytes: 512, max_chunk_tokens: 768, context_tokens: context,
            reserved_tokens: 16, max_chunks: 8, max_tokenizer_calls: 1024 },
            max_model_work: Int8Work::for_sequence(0, 2048, 20 * NANBEIGE_VOCAB_SIZE).unwrap(),
            max_retained_result_bytes: 1024 * 1024, max_result_bytes: 1024 * 1024,
            aggregation: ClassificationAggregationPolicy::default() },
        preparation_reserve_bytes: MIN_PREPARATION_BYTES,
    };
    (request, config)
}

#[test]
fn exclusive_and_independent_labels_have_different_simultaneous_head_authority() {
    let (mut request, config) = fixture();
    let row = Int8MemoryRequirement::for_context(config.native.context_tokens).unwrap();
    request.budget.max_kv_bytes = row.kv_bytes;
    let exclusive = request_requirements(&request, config, &UntrustedEncoding::ByteFallback, 2, None).unwrap();
    assert_eq!(exclusive.max_heads, 2);
    assert_eq!(exclusive.memory.native.kv_bytes, row.kv_bytes * 2);
    request.mode = ClassificationMode::MultiLabel;
    assert!(matches!(request_requirements(&request, config, &UntrustedEncoding::ByteFallback, 2, None),
        Err(HostedError::ClassificationMap(Int8ClassificationMapError::Admission))));
    request.budget.max_kv_bytes = row.kv_bytes * request.labels.len() as u64;
    let multilabel = request_requirements(&request, config, &UntrustedEncoding::ByteFallback, 2, None).unwrap();
    assert_eq!(multilabel.max_heads, 4);
    assert_eq!(multilabel.memory.native.kv_bytes, row.kv_bytes * 4);
}

#[test]
fn declaration_above_native_head_limit_cannot_hide_an_overwide_multilabel_request() {
    let (mut request, mut config) = fixture();
    config.planning.max_labels = 128;
    config.planning.max_total_label_bytes = 65_536;
    request.budget.max_kv_bytes =
        Int8MemoryRequirement::for_context(config.native.context_tokens).unwrap().kv_bytes * 64;
    let conservative = config.cohort_requirements(request.budget, 2).unwrap();
    assert_eq!(conservative.max_heads, 64);
    request.labels = (0..65).map(|index| ClassificationLabel {
        id: format!("label-{index}"), description: String::new() }).collect();
    request.mode = ClassificationMode::MultiLabel;
    assert!(request_requirements(&request, config, &UntrustedEncoding::ByteFallback, 1, None).is_err());
    assert_eq!(request.labels.len(), 65);
    request.mode = ClassificationMode::Exclusive;
    assert_eq!(request_requirements(&request, config, &UntrustedEncoding::ByteFallback, 2, None)
        .unwrap().max_heads, 2);
}

#[test]
fn chunk_window_quote_keeps_full_frontier_and_unclamped_intermediate_outputs() {
    let (request, mut config) = fixture();
    let serial = config.requirements(request.budget).unwrap();
    let cohort = config.cohort_requirements(request.budget, 2).unwrap();
    assert!(cohort.memory.input_bytes >= serial.input_bytes + cohort.task_workspace_bytes);
    assert!(cohort.task_workspace_bytes >= 8 * 2 * request.budget.max_output_bytes);
    assert_eq!(cohort.max_cohort_output_bytes, 2 * request.budget.max_output_bytes + COHORT_WRAPPER_BYTES);
    config.mapping.max_result_bytes = 1;
    let tight = config.cohort_requirements(request.budget, 2).unwrap();
    assert_eq!(tight.task_workspace_bytes, cohort.task_workspace_bytes);
    assert_eq!(tight.memory.input_bytes, cohort.memory.input_bytes);
    assert!(tight.memory.output_reservation_bytes < cohort.memory.output_reservation_bytes);
}

#[test]
fn invalid_windows_heads_and_output_arithmetic_refuse_before_model_access() {
    let (mut request, config) = fixture();
    for chunks in [0, config.mapping.chunks.max_chunks + 1, usize::MAX] {
        assert!(config.cohort_requirements(request.budget, chunks).is_err());
    }
    for heads in [0, config.planning.max_labels + 1, usize::MAX] {
        assert!(config.cohort_requirements_with_max_heads(request.budget, heads, 1).is_err());
    }
    request.budget.max_output_bytes = 32 * 1024 * 1024;
    assert!(config.cohort_requirements(request.budget, 2).is_err());
    request.budget.max_output_bytes = u64::MAX;
    assert!(config.cohort_requirements(request.budget, 2).is_err());
    let (request, mut config) = fixture();
    config.preparation_reserve_bytes = u64::MAX;
    assert!(config.cohort_requirements(request.budget, 2).is_err());
}

#[test]
fn compact_workspace_and_worker_rows_are_simultaneous_independent_charges() {
    let (request, config) = fixture();
    let policy = SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 4096,
        max_pair_checks: 100_000, max_pair_bytes: 1_000_000 };
    let byte = scheduled_requirements(config, request.budget, 2,
        &UntrustedEncoding::ByteFallback, 2, Some(4)).unwrap();
    let compact = scheduled_requirements(config, request.budget, 2,
        &UntrustedEncoding::SafeBpeV1(policy), 2, Some(4)).unwrap();
    assert_eq!(compact.memory.input_bytes - byte.memory.input_bytes,
        policy.requirements().unwrap().workspace_bytes);
    assert_eq!(compact.memory.native, byte.memory.native);
    assert_eq!(compact.task_workspace_bytes, byte.task_workspace_bytes);
    let workers = dispatch::int8_prefill_team_workspace_bytes(4, byte.max_heads).unwrap();
    let narrow = dispatch::int8_prefill_team_workspace_bytes(4, 1).unwrap();
    assert!(workers > narrow);
    for width in [0, 1, 65, usize::MAX] {
        assert!(scheduled_requirements(config, request.budget, 2,
            &UntrustedEncoding::ByteFallback, 2, Some(width)).is_err());
    }
}

#[test]
fn cancellation_stays_typed_before_any_cohort_publication() {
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
        let HostedError::ClassificationMap(error) = error else { panic!("lost task error"); };
        assert_eq!(error.cancellation(), Some(cause));
    }
}

#[test]
fn cohort_owners_and_guarded_results_cross_the_blocking_boundary() {
    fn send<T: Send + 'static>() {}
    send::<MapInput>();
    send::<MapTeamAdmission>();
    send::<HostedOutput<Int8ClassificationMapCohortRun>>();
    send::<HostedInt8TeamResult<Int8ClassificationMapCohortRun>>();
    let _ = NlpEngine::map_int8_classify_cohorts;
    let _ = NlpEngine::map_int8_classify_cohorts_with_encoding;
    let _ = NlpEngine::map_int8_classify_cohorts_with_threads;
}
