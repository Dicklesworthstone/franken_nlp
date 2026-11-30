//! Pure durable admission; native execution and crash recovery remain
//! separately qualified by the production controller and model fixtures.
use super::*;
use crate::{
    batch::extract::ExtractionMaskBudget,
    grammar::mask::MaskWorkLimits,
    native_engine::portable_int8::ProjectionWork,
    tasks::{judge::FaithfulnessPolicy, summarize::SummaryOptions,
        source_planning::quantized::semantic::SourceSemanticLimits},
    tokenizer::untrusted::SafeBpeLimits,
};

fn fixture() -> (Int8SemanticSourceJobConfig, JobLimits, JobHostLimits) {
    let kv = Int8MemoryRequirement::for_context(256).unwrap().kv_bytes;
    let source = TaskBudget { max_input_tokens: 224, max_output_tokens: 32,
        max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: kv };
    let judge = TaskBudget { max_input_tokens: 240, max_output_tokens: 8,
        max_output_bytes: 16_384, max_grammar_states: 4096, max_kv_bytes: kv };
    let attempt = Int8Work { forward_positions: 100_000, projected_logits: 1_000_000_000,
        attention_pairs: 10_000_000_000, projections: ProjectionWork {
            dot_products: 100_000_000_000, multiply_accumulates: 100_000_000_000_000 } };
    let work = Int8SemanticSourceBatchLimits { max_model_work: attempt.checked_add(attempt).unwrap(),
        masks: ExtractionMaskBudget { per_mask: MaskWorkLimits {
            max_trie_node_visits: 1000, checkpoint_interval_nodes: 16 },
            max_visits_per_item: 32_000, max_visits_per_run: 128_000 } };
    let config = Int8SemanticSourceJobConfig {
        task: Int8SemanticSourceBatchTask::Summarize { options: SummaryOptions {
            max_bullets: 3, ..SummaryOptions::default() }, budget: source },
        planning: SourcePlanningLimits { max_input_bytes: 1024, max_context_tokens: 256,
            max_passages: 32, ..SourcePlanningLimits::default() },
        options: Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
            judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
                evidence_window_bytes: 4096, max_evidence_windows: 8, max_evidence_spans: 8 },
            judge_budget: judge, limits: SourceSemanticLimits { max_statements: 3,
                max_source_bytes: 32_768, max_claim_bytes: 128, max_total_claim_bytes: 1024,
                max_total_prompt_tokens: 2048, max_total_projected_logits: 1_000_000,
                max_output_bytes: 131_072 }, max_model_work: attempt },
        judge_planning: JudgeLimits { max_total_prompt_tokens: 2048, max_total_candidate_tokens: 256,
            max_total_projected_logits: 1_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() },
        encoding: UntrustedEncoding::ByteFallback, encoding_work_limits: None, work,
    };
    let job = JobLimits { max_items: 2, max_id_bytes: 128, max_input_bytes_per_item: 1024,
        max_snapshot_bytes: 65_536, max_result_bytes: 131_072, max_spool_bytes: 1 << 20,
        max_materialized_bytes: 1 << 20, max_journal_bytes: 1 << 20, max_attempts: 4,
        max_work: JobWork { model: work.max_model_work, mask_node_visits: work.masks.max_visits_per_run } };
    let host = JobHostLimits {
        native: NativeLimits { context_tokens: 256, allocator_reserve_bytes: 1 << 20,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        transport: PopulationReadLimits { max_stream_bytes: 1 << 20, max_lines: 100 },
        preparation_reserve_bytes: 512 << 20, io_reserve_bytes: 131_072,
        journal_reserve_bytes: 1 << 20, serialization_reserve_bytes: 1 << 20,
    };
    (config, job, host)
}
fn quote(config: &Int8SemanticSourceJobConfig, job: JobLimits, host: JobHostLimits,
    input: JobInputMemory, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SourceSemanticJobRequirements, HostedJobError> {
    int8_source_semantic_job_requirements(config.task.budget(), &config.options, config.judge_planning,
        input_ceiling(config, host, job)?, &config.encoding, config.encoding_work_limits,
        config.work, host, job, input, prefill, threads)
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn full_review_recipe_and_durable_staging_keep_independent_storage() {
    let (config, job, host) = fixture();
    let semantic = semantic_host(host, config.work).requirements(config.task.budget(),
        config.options.judge_budget, config.options.limits, config.judge_planning,
        input_ceiling(&config, host, job).unwrap()).unwrap();
    for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
        let required = quote(&config, job, host, input, None, None).unwrap();
        assert_eq!(required.native, semantic.native);
        assert_eq!(required.native_workspace_bytes, semantic.native_workspace_bytes);
        assert_eq!(required.preparation_bytes,
            semantic.preparation_bytes + 2 * SOURCE_SEMANTIC_JOB_RECIPE_BYTES as u64);
        assert_eq!(required.input_bytes, host.required_buffer_bytes_for_input(job, input).unwrap()
            - host.preparation_reserve_bytes + required.preparation_bytes);
        assert_eq!(required.output_bytes, semantic.output_bytes);
        assert_eq!(required.total_bytes().unwrap(), required.native.kv_bytes
            + required.native_workspace_bytes + required.input_bytes + required.output_bytes);
    }
    let original = quote(&config, job, host, JobInputMemory::CompletePopulation, None, None).unwrap();
    let retained = quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).unwrap();
    assert_eq!(original.input_bytes - retained.input_bytes, 2 * job.max_snapshot_bytes);
    assert_eq!(original.preparation_bytes, retained.preparation_bytes);
    let extra = 2 * SOURCE_SEMANTIC_JOB_RECIPE_BYTES as u64 + 1024;
    assert_eq!(preparation_with_recipe(u64::MAX - extra, 1024).unwrap(), u64::MAX);
    assert!(preparation_with_recipe(u64::MAX - extra + 1, 1024).is_err());
}

#[test]
fn complete_qa_geometry_is_priced_before_private_options_or_population() {
    let (mut config, mut job, host) = fixture();
    let summary = quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).unwrap();
    config.task = Int8SemanticSourceBatchTask::Answer {
        options: crate::tasks::answer::AnswerOptions::default(), budget: config.task.budget() };
    let input = input_ceiling(&config, host, job).unwrap();
    assert_eq!(input, SourceSemanticInputFacts { source_bytes: 1024, question_bytes: 128, passage_count: 32 });
    let answer = quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).unwrap();
    assert_eq!(answer.preparation_bytes - summary.preparation_bytes, 128 * 8 + 32 * 2048);
    assert_eq!(answer.native, summary.native);
    config.planning.max_input_bytes *= 2; job.max_input_bytes_per_item *= 2;
    let longer = quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).unwrap();
    assert_eq!(longer.preparation_bytes - answer.preparation_bytes,
        (config.options.limits.max_statements as u64 + 4) * 1024);
    for axis in 0..4 {
        let mut changed = config.clone();
        match axis {
            0 => changed.planning.max_input_bytes -= 1,
            1 => changed.planning.max_input_bytes += 1,
            2 => changed.planning.max_passages = 1025,
            _ => changed.planning.max_context_tokens = host.native.context_tokens + 1,
        }
        assert!(quote(&changed, job, host, JobInputMemory::RetainedRecord, None, None).is_err());
    }
}

#[test]
fn all_lifetime_axes_and_the_complete_result_envelope_match_exactly() {
    for axis in 0..6 {
        for increase in [false, true] {
            let (config, mut job, host) = fixture();
            let value = match axis {
                0 => &mut job.max_work.model.forward_positions,
                1 => &mut job.max_work.model.projected_logits,
                2 => &mut job.max_work.model.attention_pairs,
                3 => &mut job.max_work.model.projections.dot_products,
                4 => &mut job.max_work.model.projections.multiply_accumulates,
                _ => &mut job.max_work.mask_node_visits,
            };
            if increase { *value += 1; } else { *value -= 1; }
            assert!(quote(&config, job, host, JobInputMemory::CompletePopulation, None, None).is_err(),
                "axis {axis}, increase {increase}");
        }
    }
    for axis in 0..6 {
        let (mut config, mut job, mut host) = fixture();
        match axis {
            0 => job.max_result_bytes -= 1,
            1 => job.max_id_bytes = 257,
            2 => config.options.judge_budget.max_kv_bytes -= 1,
            3 => config.options.experimental_opt_in = false,
            4 => host.journal_reserve_bytes = 0,
            _ => host.serialization_reserve_bytes = u64::MAX,
        }
        assert!(quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).is_err(), "axis {axis}");
    }
}

#[test]
fn compact_work_prompt_storage_and_workers_are_separate_for_both_input_modes() {
    let (mut config, job, host) = fixture();
    let policy = SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 4096,
        max_pair_checks: 1_000_000, max_pair_bytes: 4_000_000 };
    let invocation = SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 32_768,
        max_pair_checks: 8_000_000, max_pair_bytes: 32_000_000 };
    for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
        for prompt in [None, Some(prefill(1)), Some(prefill(3))] {
            for threads in [None, Some(2), Some(4)] {
                config.encoding = UntrustedEncoding::ByteFallback; config.encoding_work_limits = None;
                let byte = quote(&config, job, host, input, prompt, threads).unwrap();
                config.encoding = UntrustedEncoding::SafeBpeV1(policy); config.encoding_work_limits = Some(invocation);
                let compact = quote(&config, job, host, input, prompt, threads).unwrap();
                assert_eq!(compact.preparation_bytes - byte.preparation_bytes,
                    policy.requirements().unwrap().workspace_bytes + 1024);
                assert_eq!(compact.native, byte.native);
                assert_eq!(compact.native_workspace_bytes, byte.native_workspace_bytes);
                assert_eq!(compact.output_bytes, byte.output_bytes);
                assert_eq!(compact.team_workspace_bytes, byte.team_workspace_bytes);
                assert_eq!(compact.team_workspace_bytes, threads.map(|width|
                    dispatch::int8_prefill_team_workspace_bytes(width, prompt.map_or(1, |p| p.max_batch_rows)).unwrap())
                    .unwrap_or(0));
            }
        }
    }
    config.encoding_work_limits = None;
    assert!(quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).is_err());
}

#[test]
fn more_attempts_do_not_replicate_the_complete_review_or_native_workspace() {
    let (mut config, mut job, host) = fixture();
    let before = quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).unwrap();
    config.work.max_model_work = config.work.max_model_work.checked_add(config.work.max_model_work).unwrap();
    config.work.masks.max_visits_per_run *= 2;
    job.max_work = JobWork { model: config.work.max_model_work, mask_node_visits: config.work.masks.max_visits_per_run };
    job.max_attempts *= 2;
    assert_eq!(quote(&config, job, host, JobInputMemory::RetainedRecord, None, None).unwrap(), before);
}

#[test]
fn actual_compiler_recipe_and_output_owners_cross_the_physical_invocation() {
    fn send<T: Send + 'static>() {}
    send::<SourceSemanticJob>();
    send::<Int8SemanticSourceJobPlanner>();
    send::<Arc<SourceSemanticAssets>>();
}
