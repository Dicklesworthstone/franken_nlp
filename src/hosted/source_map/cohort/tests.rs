//! Model-free complete-document admission and physical ownership contracts.
use super::*;
use crate::{
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    grammar::mask::MaskWorkLimits,
    native_engine::{decode::DecodeCancellationKind, strict_int8::{Int8Work, STRICT_INT8_EXECUTION}},
    tasks::mapreduce::{ChunkLimits, ExecutionLimits},
};

fn config(task: SourceMapTask) -> SourceMapConfig {
    let d = Sha256Digest::of_bytes(b"host source cohort fixture");
    let task_spec = match &task { SourceMapTask::Ner(_) => "ner-v1",
        SourceMapTask::Keyphrases(_) => "keyphrases-v1", SourceMapTask::Summarize(_) => "summarize-v1" };
    SourceMapConfig {
        identity: ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(), logical_model_digest: d,
            artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(), packing_set_digest: d,
            tokenizer_digest: d, template_digest: d, task_spec: task_spec.to_owned(), taskir_digest: d, prompt_digest: d,
            grammar_compiler_version: "none".to_owned(), schema_digest: d,
            numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
            sampler_version: "fixture".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
            calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(),
            host_class: None, compiler_identity: None },
        task,
        budget: TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 65_536,
            max_grammar_states: 4096, max_kv_bytes: 1 << 31 },
        planning: SourcePlanningLimits::default(),
        mapping: Int8SourceMapLimits {
            chunks: ChunkLimits { max_chunks: 8, ..ChunkLimits::default() },
            reduction: ExecutionLimits { map_batch_chunks: 3, ..ExecutionLimits::default() },
            max_model_work: Int8Work::for_sequence(0, 8192, 512 * NANBEIGE_VOCAB_SIZE).unwrap(),
            mask_limits: MaskWorkLimits::default(), mask_visits_per_chunk: 10_000, max_mask_visits: 80_000,
        },
        native: NativeLimits { context_tokens: 8192, allocator_reserve_bytes: 1 << 20,
            run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 100_000, cleanup_reserve_bytes: 65_536 } },
        preparation_reserve_bytes: 16 << 20, reduction_reserve_bytes: 1 << 20,
    }
}
fn selected() -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: 256 } }
fn fixture() -> (SourceTaskPlanner, SourceMapConfig) {
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    let planner = SourceTaskPlanner::pinned(controls.template_controls(), 166_101).unwrap();
    let mut config = config(SourceMapTask::Ner(Default::default()));
    config.identity.tokenizer_digest = planner.tokenizer_digest();
    config.identity.template_digest = *planner.template_digest();
    (planner, config)
}

#[test]
fn source_windows_keep_each_tasks_original_kv_and_complete_frontier() {
    for task in [SourceMapTask::Ner(Default::default()), SourceMapTask::Keyphrases(Default::default()),
        SourceMapTask::Summarize(Default::default())] {
        let mut config = config(task);
        let row = requirements(config.native).unwrap();
        config.budget.max_kv_bytes = row.kv_bytes;
        let task_budget = config.budget;
        let frontier = reduction_bytes(&config, 7).unwrap();
        config.mapping.reduction.map_batch_chunks = 4;
        let window = config.cohort_requirements().unwrap();
        assert_eq!(window.native.kv_bytes, row.kv_bytes * 4);
        assert_eq!(window.native.rope_bytes, row.rope_bytes);
        assert!(window.native.scratch_payload_bound > row.scratch_payload_bound);
        assert!(window.workspace_bytes > config.budget.max_output_bytes * 4);
        assert!(window.max_result_bytes > config.budget.max_output_bytes * 4);
        assert_eq!(config.budget, task_budget);
        assert_eq!(reduction_bytes(&config, 7).unwrap(), frontier);
        validate_selected(&config, 16, row.kv_bytes, selected()).unwrap();
        assert!(validate_selected(&config, 16, row.kv_bytes + 1, selected()).is_err());
    }
}

#[test]
fn selected_work_authority_does_not_inherit_the_full_head_floor() {
    let mut config = config(SourceMapTask::Ner(Default::default()));
    config.mapping.max_model_work.projected_logits = 512;
    validate_selected(&config, 16, 4096, selected()).unwrap();
    assert!(matches!(validate(&config, 16, 4096),
        Err(HostedError::Limits("source map full-vocabulary work"))));
    for rows in [0, NANBEIGE_VOCAB_SIZE + 1, usize::MAX] {
        assert!(validate_selected(&config, 16, 4096,
            Int8JsonSparseLimits { max_rows_per_step: rows }).is_err());
    }
}

#[test]
fn selected_admission_preserves_source_task_profile_and_shape_refusals() {
    for axis in 0..12 {
        let mut config = config(SourceMapTask::Ner(Default::default()));
        let mut source_bytes = 16;
        match axis {
            0 => source_bytes = 0,
            1 => source_bytes = config.mapping.chunks.max_input_bytes + 1,
            2 => config.preparation_reserve_bytes = 0,
            3 => config.reduction_reserve_bytes = 0,
            4 => config.native.context_tokens -= 1,
            5 => config.budget.max_kv_bytes = 4095,
            6 => config.identity.task_spec = "answer-v1".to_owned(),
            7 => config.identity.numerics_profile = NumericsProfile::HfBf16Eager,
            8 => config.identity.kv_dtype = "int8".to_owned(),
            9 => config.native.run.max_elapsed = Duration::ZERO,
            10 => config.native.run.max_checkpoints = 1,
            _ => config.native.run.cleanup_reserve_bytes = 0,
        }
        assert!(validate_selected(&config, source_bytes, 4096, selected()).is_err(), "axis {axis}");
    }
}

#[test]
fn every_native_and_result_peak_component_is_independently_bounded() {
    let mut config = config(SourceMapTask::Ner(Default::default()));
    let ceiling = config.cohort_requirements().unwrap();
    check_peak(ceiling, ceiling).unwrap();
    for axis in 0..5 {
        let mut required = ceiling;
        match axis {
            0 => required.native.kv_bytes += 1,
            1 => required.native.rope_bytes += 1,
            2 => required.native.scratch_payload_bound += 1,
            3 => required.workspace_bytes += 1,
            _ => required.max_result_bytes += 1,
        }
        assert!(check_peak(required, ceiling).is_err(), "axis {axis}");
    }
    config.mapping.reduction.map_batch_chunks = 1;
    check_peak(config.cohort_requirements().unwrap(), ceiling).unwrap();
}

#[test]
fn invalid_windows_context_and_output_overflow_refuse_before_native_access() {
    let mut config = config(SourceMapTask::Keyphrases(Default::default()));
    for width in [0, 9, 65, usize::MAX] {
        config.mapping.reduction.map_batch_chunks = width;
        assert!(config.cohort_requirements().is_err(), "width {width}");
    }
    config.mapping.reduction.map_batch_chunks = 2;
    config.budget.max_output_bytes = u64::MAX;
    assert!(config.cohort_requirements().is_err());
    config.budget.max_output_bytes = 65_536;
    config.budget.max_output_tokens = 0;
    assert!(config.cohort_requirements().is_err());
    config.budget.max_output_tokens = config.native.context_tokens as u32 + 1;
    assert!(config.cohort_requirements().is_err());
    config.budget.max_output_tokens = 64;
    config.native.context_tokens = 0;
    assert!(config.cohort_requirements().is_err());
}

#[test]
fn worker_width_and_window_rows_are_independent_simultaneous_charges() {
    let (planner, mut config) = fixture();
    let ceiling = config.cohort_requirements().unwrap();
    for threads in [2, 7, 64] {
        assert_eq!(request_requirements(&config, 16, &planner, selected(), Some(threads)).unwrap(), ceiling);
        let workers = dispatch::int8_prefill_team_workspace_bytes(threads,
            config.mapping.reduction.map_batch_chunks).unwrap();
        assert!(workers > dispatch::int8_prefill_team_workspace_bytes(threads, 1).unwrap());
    }
    for threads in [0, 1, 65, usize::MAX] {
        assert!(request_requirements(&config, 16, &planner, selected(), Some(threads)).is_err());
    }
    config.native.allocator_reserve_bytes = u64::MAX;
    assert!(request_requirements(&config, 16, &planner, selected(), None).is_err());
}

#[test]
fn planner_assets_and_original_kv_limit_cannot_be_widened_by_a_window() {
    let (planner, mut config) = fixture();
    let row = requirements(config.native).unwrap();
    config.budget.max_kv_bytes = row.kv_bytes;
    let quote = request_requirements(&config, 16, &planner, selected(), None).unwrap();
    assert!(quote.native.kv_bytes > config.budget.max_kv_bytes);
    config.budget.max_kv_bytes -= 1;
    assert!(request_requirements(&config, 16, &planner, selected(), None).is_err());
    config.budget.max_kv_bytes += 1;
    config.identity.tokenizer_digest = Sha256Digest::of_bytes(b"foreign tokenizer");
    assert!(matches!(request_requirements(&config, 16, &planner, selected(), None), Err(HostedError::ModelIdentity)));
    config.identity.tokenizer_digest = planner.tokenizer_digest();
    config.identity.template_digest = Sha256Digest::of_bytes(b"foreign template");
    assert!(matches!(request_requirements(&config, 16, &planner, selected(), None), Err(HostedError::ModelIdentity)));
}

#[test]
fn complete_input_reserve_retains_original_source_and_cumulative_encoder_workspace() {
    use crate::tokenizer::untrusted::{SafeBpeLimits, SafeBpeWorkLimits, UntrustedEncoding};
    let (planner, config) = fixture();
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096,
        max_output_tokens: 4096, max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 });
    let ledger = SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 };
    let planner = planner.with_map_document_encoding(policy, ledger).unwrap();
    let capacity = 65_536;
    assert_eq!(input_bytes(&config, capacity, &planner).unwrap(),
        config.preparation_reserve_bytes + capacity as u64 + planner.map_document_encoding_workspace_bytes().unwrap());
}

#[test]
fn all_cancellation_causes_keep_the_source_map_boundary_without_private_text() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = poll(&mut Stop(cause)).unwrap_err();
        assert_eq!(format!("{error}"), "hosted native source map failed");
        let HostedError::SourceMap(inner) = error else { panic!("wrong source map boundary") };
        assert_eq!(inner.cancellation(), Some(cause));
    }
}

#[test]
fn complete_owners_and_both_results_can_cross_the_physical_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Admission>();
    send::<Int8SourceMapCohortRun>();
    send::<HostedOutput<Int8SourceMapCohortRun>>();
    send::<HostedInt8TeamResult<Int8SourceMapCohortRun>>();
    let _ = NlpEngine::map_int8_source_cohorts;
    let _ = NlpEngine::map_int8_source_cohorts_with_threads;
}
