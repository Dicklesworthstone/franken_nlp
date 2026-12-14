//! Pure host admission and simultaneous-owner checks; no native model is loaded.
use super::*;
use crate::{
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    jobs::summary_document::tests::config,
    native_engine::strict_int8::STRICT_INT8_EXECUTION,
};

pub(super) fn limits(config: Int8SummaryDocumentBatchConfig) -> CorpusLimits {
    CorpusLimits { native: NativeLimits { context_tokens: 8192, allocator_reserve_bytes: 4096,
            run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: 10_000, cleanup_reserve_bytes: 65_536 } },
        transport: BatchLimits { max_line_bytes: 8192, max_document_bytes: 4096,
            max_output_line_bytes: config.max_result_bytes() as usize + 4096,
            max_output_bytes: 128 << 20, ..BatchLimits::default() },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 65_536 }
}
pub(super) fn identity() -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"synthetic-host-summary-admission");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(), logical_model_digest: d,
        artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(), packing_set_digest: d,
        tokenizer_digest: d, template_digest: d, task_spec: SUMMARIZE_TASK_VERSION.to_owned(), taskir_digest: d,
        prompt_digest: d, grammar_compiler_version: "fixture".to_owned(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "fixture".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None }
}

fn capacity(config: Int8SummaryDocumentBatchConfig) -> SummaryCapacity {
    SummaryCapacity { kv_bytes: config.budget.max_kv_bytes,
        max_result_bytes: config.max_result_bytes(), max_output_tokens: config.retained_output_tokens().unwrap(), config }
}
pub(super) fn request(config: Int8SummaryDocumentBatchConfig, identities: &[ExecutionIdentity]) -> Int8SummaryDocumentAdmission<'_> {
    let capacity = capacity(config); let one = constrained_int8::planned_work(64, 64).unwrap();
    let continuation = constrained_int8::planned_work(8128, 64).unwrap();
    let work = (0..config.continuation_passes()).try_fold(one.checked_add(one).unwrap(),
        |sum, _| sum.checked_add(continuation)).unwrap();
    Int8SummaryDocumentAdmission { identities, model_work: work,
        mask_node_visits: (2 + config.continuation_passes()) as u64 * config.mapping.mask_visits_per_chunk,
        mask_limits: config.mapping.mask_limits, kv_reservation_bytes: capacity.kv_bytes,
        max_result_bytes: capacity.max_result_bytes, max_output_tokens: capacity.max_output_tokens,
        chunk_count: 2, native_chunks: 2 }
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn every_mode_shares_one_exact_memory_quote_and_schedules_add_only_storage() {
    for mode in 0..3 {
        let config = config(mode); let limits = limits(config);
        let raw = Int8SummaryDocumentMemoryLimits { context_tokens: 8192, allocator_reserve_bytes: 4096,
            preparation_reserve_bytes: limits.preparation_reserve_bytes,
            io_reserve_bytes: limits.io_reserve_bytes, reduction_reserve_bytes: 1 << 20 }
            .requirements(config, limits.transport).unwrap();
        let serial = int8_summary_document_corpus_requirements(config, limits, 1 << 20, None, None).unwrap();
        assert_eq!(serial.document, raw); assert_eq!(serial.team_workspace_bytes, 0);
        let scheduled = int8_summary_document_corpus_requirements(config, limits, 1 << 20, Some(prefill(2)), Some(2)).unwrap();
        assert_eq!(scheduled.document.native, serial.document.native);
        assert_eq!(scheduled.document.input_bytes, serial.document.input_bytes);
        assert_eq!(scheduled.document.document_workspace_bytes, serial.document.document_workspace_bytes);
        assert_eq!(scheduled.document.output_reservation_bytes, serial.document.output_reservation_bytes);
        assert!(scheduled.document.workspace_bytes > serial.document.workspace_bytes);
        assert!(scheduled.team_workspace_bytes > 0);
        assert_eq!(scheduled.total_bytes().unwrap() - serial.total_bytes().unwrap(),
            scheduled.document.workspace_bytes - serial.document.workspace_bytes + scheduled.team_workspace_bytes);
    }
}

#[test]
fn admission_requires_all_discovery_identities_continuation_work_and_retained_transcripts() {
    let base = identity(); let identities = [base.clone(), base.clone()];
    for mode in 0..3 {
        let config = config(mode); let capacity = capacity(config);
        check_summary_request(&base, capacity, &request(config, &identities)).unwrap();
        for field in 0..8 {
            let mut short = request(config, &identities);
            match field {
                0 => short.native_chunks -= 1,
                1 => short.chunk_count += 1,
                2 => short.model_work.projected_logits -= 1,
                3 => short.mask_node_visits -= 1,
                4 => short.kv_reservation_bytes -= 1,
                5 => short.max_result_bytes -= 1,
                6 => short.mask_limits.checkpoint_interval_nodes += 1,
                _ => short.model_work.attention_pairs = config.mapping.max_model_work.attention_pairs + 1,
            }
            assert!(check_summary_request(&base, capacity, &short).is_err(), "mode {mode}, field {field}");
        }
        let mut wrong_tokens = request(config, &identities);
        if mode == 0 { wrong_tokens.max_output_tokens = 1; }
        else {
            // Keeping only continuation arrays drops discovery's real retained tokens.
            wrong_tokens.max_output_tokens = config.continuation_passes() as u64 * u64::from(config.budget.max_output_tokens);
        }
        assert!(check_summary_request(&base, capacity, &wrong_tokens).is_err());
        if mode != 0 {
            let mut unfunded = request(config, &identities);
            unfunded.mask_node_visits = 2 * config.mapping.mask_visits_per_chunk;
            unfunded.model_work = constrained_int8::planned_work(64, 64).unwrap().checked_add(
                constrained_int8::planned_work(64, 64).unwrap()).unwrap();
            assert!(check_summary_request(&base, capacity, &unfunded).is_err());
        }
    }
}

#[test]
fn task_model_profile_and_output_guards_cannot_be_substituted() {
    let config = config(2); let base = identity();
    for field in 0..3 {
        let mut different = base.clone();
        match field { 0 => different.task_spec = "answer-v1".to_owned(),
            1 => different.template_digest = Sha256Digest::of_bytes(b"different template"),
            _ => different.tokenizer_digest = Sha256Digest::of_bytes(b"different tokenizer") }
        let identities = [base.clone(), different];
        assert!(check_summary_request(&base, capacity(config), &request(config, &identities)).is_err());
    }
    let identities = [base.clone(), base.clone()];
    let mut cap = capacity(config); cap.max_output_tokens -= 1;
    assert!(check_summary_request(&base, cap, &request(config, &identities)).is_err());
    let mut cap = capacity(config); cap.max_result_bytes -= 1;
    assert!(check_summary_request(&base, cap, &request(config, &identities)).is_err());
    let mut limits = limits(config); limits.native.context_tokens -= 1;
    assert!(int8_summary_document_corpus_requirements(config, limits, 1 << 20, None, None).is_err());
    assert!(int8_summary_document_corpus_requirements(config, self::limits(config), 1 << 20, None, Some(0)).is_err());
    assert!(int8_summary_document_corpus_requirements(config, self::limits(config), 1 << 20, None, Some(65)).is_err());
}
