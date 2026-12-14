//! Admission and ownership contracts for complete native cohort reducers.
//! These definitions need the controller's production DSR test checkpoint.
use super::*;
use crate::{
    corpus::summarize::CorpusSummaryLimits,
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{decode::DecodeCancellationKind, strict_int8::{Int8Work, STRICT_INT8_EXECUTION}},
    tasks::{corpus_keyphrases::CorpusKeyphraseLimits, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::quantized::long::{summary::Int8CorpusSummaryError,
            keyphrase_reduction::Int8CorpusKeyphraseError}},
    validation::grounded_fields::VerifiedSourceSpan,
};

fn config(task: SourceMapTask) -> SourceMapConfig {
    let d = Sha256Digest::of_bytes(b"INT8 aggregate cohort host fixture");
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
            reduction: ExecutionLimits { map_batch_chunks: 3, max_value_bytes: 1 << 20,
                max_result_bytes: 1 << 20, max_live_value_bytes: 4 << 20, ..ExecutionLimits::default() },
            max_model_work: Int8Work::for_sequence(0, 8192, 512 * NANBEIGE_VOCAB_SIZE).unwrap(),
            mask_limits: Default::default(), mask_visits_per_chunk: 10_000, max_mask_visits: 80_000,
        },
        native: NativeLimits { context_tokens: 8192, allocator_reserve_bytes: 1 << 20,
            run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 100_000, cleanup_reserve_bytes: 65_536 } },
        preparation_reserve_bytes: 16 << 20, reduction_reserve_bytes: 1 << 20,
    }
}
fn summary() -> Int8SummaryLimits {
    Int8SummaryLimits { aggregation: CorpusSummaryLimits { max_value_bytes: 1 << 20, ..Default::default() },
        max_bullets: 16, max_result_bytes: 1 << 20 }
}
fn keyphrases() -> Int8KeyphraseLimits {
    Int8KeyphraseLimits { aggregation: CorpusKeyphraseLimits { max_value_bytes: 1 << 20, ..Default::default() },
        max_phrases: 16, max_result_bytes: 1 << 20 }
}
fn selected() -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: 256 } }
fn fixture(task: SourceMapTask) -> (SourceTaskPlanner, SourceMapConfig) {
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    let planner = SourceTaskPlanner::pinned(controls.template_controls(), 166_101).unwrap();
    let mut config = config(task);
    config.identity.tokenizer_digest = planner.tokenizer_digest();
    config.identity.template_digest = *planner.template_digest();
    (planner, config)
}

#[test]
fn reducer_admission_rejects_wrong_task_and_overwide_original_limits() {
    let summary_config = config(SourceMapTask::Summarize(Default::default()));
    let keyphrase_config = config(SourceMapTask::Keyphrases(Default::default()));
    Aggregation::validate(summary(), &summary_config).unwrap();
    Aggregation::validate(keyphrases(), &keyphrase_config).unwrap();
    assert!(Aggregation::validate(summary(), &keyphrase_config).is_err());
    assert!(Aggregation::validate(keyphrases(), &summary_config).is_err());
    let ner = config(SourceMapTask::Ner(Default::default()));
    assert!(Aggregation::validate(summary(), &ner).is_err());
    assert!(Aggregation::validate(keyphrases(), &ner).is_err());
    let mut limits = summary(); limits.max_result_bytes += 1;
    assert!(Aggregation::validate(limits, &summary_config).is_err());
    let mut limits = keyphrases(); limits.aggregation.max_value_bytes += 1;
    assert!(Aggregation::validate(limits, &keyphrase_config).is_err());
}

#[test]
fn complete_frontier_and_scan_workspace_do_not_shrink_with_final_selection() {
    let summary_config = config(SourceMapTask::Summarize(Default::default()));
    let whole = aggregate_reduction_bytes(&summary_config, 7, summary()).unwrap();
    let mut one = summary(); one.max_bullets = 1; one.max_result_bytes = 4096;
    assert_eq!(aggregate_reduction_bytes(&summary_config, 7, one).unwrap(), whole);
    assert!(whole > reduction_bytes(&summary_config, 7).unwrap());
    assert!(aggregate_reduction_bytes(&summary_config, 1, one).unwrap() < whole);
    assert!(aggregate_reduction_bytes(&summary_config, 0, one).is_err());
    assert!(aggregate_reduction_bytes(&summary_config, 9, one).is_err());

    let keyphrase_config = config(SourceMapTask::Keyphrases(Default::default()));
    let whole = aggregate_reduction_bytes(&keyphrase_config, 7, keyphrases()).unwrap();
    let mut one = keyphrases(); one.max_phrases = 1; one.max_result_bytes = 4096;
    assert_eq!(aggregate_reduction_bytes(&keyphrase_config, 7, one).unwrap(), whole);
    assert!(whole > reduction_bytes(&keyphrase_config, 7).unwrap());
    assert!(aggregate_reduction_bytes(&keyphrase_config, 1, one).unwrap() < whole);
}

#[test]
fn custom_reducer_occurrence_limits_are_additional_simultaneous_storage() {
    let summary_config = config(SourceMapTask::Summarize(Default::default()));
    let base = aggregate_reduction_bytes(&summary_config, 3, summary()).unwrap();
    let mut limits = summary(); limits.aggregation.max_evidence_spans += 100;
    assert_eq!(aggregate_reduction_bytes(&summary_config, 3, limits).unwrap() - base,
        200 * std::mem::size_of::<VerifiedSourceSpan>() as u64);
    limits = summary(); limits.aggregation.max_citations += 10;
    assert!(aggregate_reduction_bytes(&summary_config, 3, limits).unwrap() > base);

    let keyphrase_config = config(SourceMapTask::Keyphrases(Default::default()));
    let base = aggregate_reduction_bytes(&keyphrase_config, 3, keyphrases()).unwrap();
    let mut limits = keyphrases(); limits.aggregation.max_evidence_spans += 100;
    assert_eq!(aggregate_reduction_bytes(&keyphrase_config, 3, limits).unwrap() - base,
        200 * std::mem::size_of::<VerifiedSourceSpan>() as u64);
    limits = keyphrases(); limits.aggregation.max_unique_phrases += 10;
    assert!(aggregate_reduction_bytes(&keyphrase_config, 3, limits).unwrap() > base);
}

#[test]
fn complete_reduction_arithmetic_refuses_overflow_and_invalid_caps() {
    let mut config = config(SourceMapTask::Summarize(Default::default()));
    config.budget.max_output_bytes = u64::MAX;
    assert!(aggregate_reduction_bytes(&config, 1, summary()).is_err());
    config.budget.max_output_bytes = 65_536;
    config.reduction_reserve_bytes = u64::MAX;
    assert!(aggregate_reduction_bytes(&config, 1, summary()).is_err());
    let mut invalid = summary(); invalid.aggregation.max_evidence_spans = usize::MAX;
    assert!(Aggregation::extra_workspace_bytes(invalid).is_err());
    let mut invalid = keyphrases(); invalid.aggregation.max_scan_work = 0;
    assert!(Aggregation::extra_workspace_bytes(invalid).is_err());
}

#[test]
fn selected_aggregate_work_keeps_original_row_authority_and_asset_binding() {
    let (planner, mut config) = fixture(SourceMapTask::Summarize(Default::default()));
    let row = requirements(config.native).unwrap();
    config.budget.max_kv_bytes = row.kv_bytes;
    config.mapping.max_model_work.projected_logits = 512;
    let original = config.budget;
    let quote = aggregate_requirements(&config, 16, &planner, summary(), selected(), None).unwrap();
    assert!(quote.native.kv_bytes > config.budget.max_kv_bytes);
    assert_eq!(config.budget, original);
    assert!(validate(&config, 16, row.kv_bytes).is_err());
    config.budget.max_kv_bytes -= 1;
    assert!(aggregate_requirements(&config, 16, &planner, summary(), selected(), None).is_err());
    config.budget.max_kv_bytes += 1;
    config.identity.tokenizer_digest = Sha256Digest::of_bytes(b"different tokenizer");
    assert!(matches!(aggregate_requirements(&config, 16, &planner, summary(), selected(), None),
        Err(HostedError::ModelIdentity)));
}

#[test]
fn persistent_worker_width_and_native_window_rows_are_independent() {
    let (planner, mut config) = fixture(SourceMapTask::Keyphrases(Default::default()));
    let ceiling = config.cohort_requirements().unwrap();
    for width in [2, 7, 64] {
        assert_eq!(aggregate_requirements(&config, 16, &planner, keyphrases(), selected(), Some(width)).unwrap(), ceiling);
        assert!(dispatch::int8_prefill_team_workspace_bytes(width, 3).unwrap()
            > dispatch::int8_prefill_team_workspace_bytes(width, 1).unwrap());
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(aggregate_requirements(&config, 16, &planner, keyphrases(), selected(), Some(width)).is_err());
    }
    config.native.allocator_reserve_bytes = u64::MAX;
    assert!(aggregate_requirements(&config, 16, &planner, keyphrases(), selected(), None).is_err());
}

#[test]
fn both_reducers_preserve_every_terminal_cancellation_cause() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let summary = summary_host::execution_error(Int8CorpusSummaryError::Source(Int8SourceError::Cancelled(cause)));
        let keyphrases = keyphrase_host::execution_error(Int8CorpusKeyphraseError::Source(Int8SourceError::Cancelled(cause)));
        for error in [summary, keyphrases] {
            let HostedError::Source(inner) = error else { panic!("typed source boundary") };
            assert_eq!(inner.cancellation(), Some(cause));
        }
    }
}

#[test]
fn complete_owners_and_reduced_outputs_cross_the_physical_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Admission>();
    send::<Int8CorpusSummaryCohortRun>();
    send::<Int8CorpusKeyphraseCohortRun>();
    send::<HostedOutput<Int8CorpusSummaryCohortRun>>();
    send::<HostedOutput<Int8CorpusKeyphraseCohortRun>>();
    send::<HostedInt8TeamResult<Int8CorpusSummaryCohortRun>>();
    send::<HostedInt8TeamResult<Int8CorpusKeyphraseCohortRun>>();
    let _ = NlpEngine::summarize_int8_source_cohorts;
    let _ = NlpEngine::summarize_int8_source_cohorts_with_threads;
    let _ = NlpEngine::keyphrases_int8_source_cohorts;
    let _ = NlpEngine::keyphrases_int8_source_cohorts_with_threads;
}
