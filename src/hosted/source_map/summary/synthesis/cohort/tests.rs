//! Model-free admission contracts; native execution remains a separate gate.
use super::*;
use crate::{
    native_engine::lmhead::NANBEIGE_VOCAB_SIZE,
    tasks::source_planning::quantized::long::cohort::Int8SourceMapCohortMemoryLimits,
    tokenizer::untrusted::{SafeBpeLimits, SafeBpeWorkLimits, UntrustedEncoding},
};

fn config() -> SourceMapConfig<SourceSummarySynthesis> { super::super::tests::config() }
fn planner() -> SourceTaskPlanner {
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    SourceTaskPlanner::pinned(controls.template_controls(), 166_101).unwrap()
}

#[test]
fn short_discovery_never_discounts_the_full_scalar_synthesis_context() {
    let mut c = config();
    let full = requirements(c.native).unwrap();
    c.budget.max_kv_bytes = full.kv_bytes;
    let original = c.budget;
    let short = Int8SourceMapCohortMemoryLimits { max_chunks: 1, context_tokens: 32,
        max_output_tokens_per_chunk: u64::from(c.budget.max_output_tokens),
        max_result_bytes_per_chunk: c.budget.max_output_bytes }.requirements().unwrap();
    assert!(short.native.kv_bytes < full.kv_bytes);
    let peak = short.with_synthesis_context(c.native.context_tokens, c.budget.max_kv_bytes).unwrap();
    assert_eq!(peak.native.kv_bytes, short.native.kv_bytes.max(full.kv_bytes));
    assert_eq!(peak.native.rope_bytes, short.native.rope_bytes.max(full.rope_bytes));
    assert_eq!(peak.native.scratch_payload_bound,
        short.native.scratch_payload_bound.max(full.scratch_payload_bound));
    assert_eq!(peak.workspace_bytes, short.workspace_bytes);
    assert_eq!(peak.max_result_bytes, short.max_result_bytes);
    assert_eq!(c.budget, original);
}

#[test]
fn discovery_window_capacity_is_not_the_original_row_kv_authority() {
    let mut c = config();
    let row = requirements(c.native).unwrap();
    c.budget.max_kv_bytes = row.kv_bytes;
    c.mapping.reduction.map_batch_chunks = 3;
    let original = c.budget;
    let quote = c.synthesis_cohort_requirements().unwrap();
    assert_eq!(quote.native.kv_bytes, row.kv_bytes * 3);
    assert!(quote.native.kv_bytes > c.budget.max_kv_bytes);
    assert_eq!(c.budget, original);
    Summary.validate(&c, 10, row.kv_bytes, &planner()).unwrap();
    c.budget.max_kv_bytes -= 1;
    assert!(c.synthesis_cohort_requirements().is_err());
    assert!(Summary.validate(&c, 10, row.kv_bytes, &planner()).is_err());
}

#[test]
fn returned_summary_retains_all_discovery_and_final_transcripts() {
    let mut c = config();
    let chunks = 7;
    assert_eq!(Summary.output_tokens(&c, chunks).unwrap(),
        (chunks as u64 + 1) * u64::from(c.budget.max_output_tokens));
    let complete = Summary.workspace_bytes(&c, chunks).unwrap();
    assert_eq!(complete, synthesis_bytes(&c, chunks).unwrap());
    c.task.synthesis_options.max_bullets = 1;
    assert_eq!(Summary.workspace_bytes(&c, chunks).unwrap(), complete);
    assert!(Summary.workspace_bytes(&c, 0).is_err());
    assert!(Summary.workspace_bytes(&c, c.mapping.chunks.max_chunks + 1).is_err());
    c.budget.max_output_tokens = u32::MAX;
    match (usize::MAX as u64).checked_add(1)
        .and_then(|count| count.checked_mul(u64::from(c.budget.max_output_tokens))) {
        Some(tokens) => assert_eq!(Summary.output_tokens(&c, usize::MAX).unwrap(), tokens),
        None => assert!(Summary.output_tokens(&c, usize::MAX).is_err()),
    }
    c.budget.max_output_bytes = u64::MAX;
    assert!(Summary.workspace_bytes(&c, chunks).is_err());
}

#[test]
fn selected_discovery_preserves_the_dense_continuation_work_floor() {
    let mut c = config();
    let planner = planner();
    c.mapping.max_model_work.projected_logits = NANBEIGE_VOCAB_SIZE as u64 - 1;
    assert!(matches!(Summary.validate(&c, 10, 1024, &planner),
        Err(HostedError::Limits("source map full-vocabulary work"))));
    c.mapping.max_model_work.projected_logits = NANBEIGE_VOCAB_SIZE as u64;
    Summary.validate(&c, 10, 1024, &planner).unwrap();
    c.identity.task_spec = "answer-v1".to_owned();
    assert!(matches!(Summary.validate(&c, 10, 1024, &planner), Err(HostedError::ModelIdentity)));
}

#[test]
fn shared_encoder_and_complete_original_source_remain_charged() {
    let c = config();
    let byte = planner();
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096,
        max_output_tokens: 4096, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    let work = SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 30 };
    let compact = planner().with_map_document_encoding(policy.clone(), work).unwrap();
    let source_capacity = 1 << 20;
    assert_eq!(Summary.input_bytes(&c, source_capacity, &compact).unwrap(),
        source_capacity as u64 + c.preparation_reserve_bytes
            + compact.map_document_encoding_workspace_bytes().unwrap());
    assert_eq!(Summary.input_bytes(&c, source_capacity, &compact).unwrap()
            - Summary.input_bytes(&c, source_capacity, &byte).unwrap(),
        compact.map_document_encoding_workspace_bytes().unwrap());
    let unbudgeted = planner().with_document_encoding(policy).unwrap();
    assert!(Summary.input_bytes(&c, source_capacity, &unbudgeted).is_err());
}

#[test]
fn public_summary_cohort_results_cross_the_physical_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Int8SummarySynthesisCohortRun>();
    send::<HostedOutput<Int8SummarySynthesisCohortRun>>();
    send::<HostedInt8TeamResult<Int8SummarySynthesisCohortRun>>();
    let _ = NlpEngine::synthesize_int8_summary_cohorts;
    let _ = NlpEngine::synthesize_int8_summary_cohorts_with_threads;
}
