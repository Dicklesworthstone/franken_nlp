//! Admission fixtures only; no synthetic value is native parity evidence.
use super::*;
use crate::{artifact::converter::PINNED_REVISION,
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    grammar::{mask::MaskWorkLimits, runtime::JSON_RUNTIME_VERSION},
    native_engine::{generation::grouped_int4::INT4_SOURCE_FORMAT,
        portable_int8::int4::convert::GROUPED_INT4_RECIPE, strict_int4::STRICT_INT4_EXECUTION}};

fn masks() -> ExtractionMaskBudget {
    ExtractionMaskBudget { per_mask: MaskWorkLimits { max_trie_node_visits: 1000, checkpoint_interval_nodes: 16 },
        max_visits_per_item: 2000, max_visits_per_run: 8000 }
}
fn identity(width: usize) -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"cohort-host-admission-only");
    let packing = Sha256Digest::of_bytes(&crate::canonjson::canonical_bytes(&(
        INT4_SOURCE_FORMAT, "low-nibble-first-no-padding-f32le-scales-v1", d, width,
    )).unwrap());
    ExecutionIdentity { schema_version: 1, source_revision: PINNED_REVISION.to_owned(),
        logical_model_digest: d, artifact_format: INT4_SOURCE_FORMAT.to_owned(),
        quant_recipe: format!("{GROUPED_INT4_RECIPE}:group={width}"), packing_set_digest: packing,
        tokenizer_digest: d, template_digest: d, task_spec: "extract-v1".to_owned(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: JSON_RUNTIME_VERSION.to_owned(),
        schema_digest: d, numerics_profile: NumericsProfile::StrictQuantized { version: 2 },
        kv_dtype: "bf16".to_owned(), sampler_version: "constrained-json".to_owned(),
        thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d,
        backend_semantic_version: STRICT_INT4_EXECUTION.to_owned(), host_class: None, compiler_identity: None }
}
fn request(identity: &ExecutionIdentity, width: usize, prompt: usize) -> Int4ExtractionAdmission<'_> {
    let work = constrained_int4::planned_work(width, prompt, 4).unwrap();
    Int4ExtractionAdmission { identity, model_work: work, mask_node_visits: masks().max_visits_per_item,
        mask_limits: masks().per_mask, kv_reservation_bytes: work.forward_positions * KV_BYTES_PER_TOKEN as u64,
        max_result_bytes: 8192 }
}
#[test]
fn different_document_contexts_keep_exact_independent_kv_and_dense_work() {
    for width in [1, 3, 32, 127, 128, MAX_MODEL_K] {
        let identity = identity(width);
        for prompt in [8, 21] {
            let request = request(&identity, width, prompt);
            assert_eq!(check_cohort_request(width, 32, 8192, masks(), &request, None).unwrap(), 4);
            assert_eq!(request.kv_reservation_bytes, (prompt + 3) as u64 * KV_BYTES_PER_TOKEN as u64);
        }
    }
}
#[test]
fn neither_neighbor_contexts_nor_a_serial_reusable_cache_can_replace_the_exact_row_charge() {
    let identity = identity(128); let original = request(&identity, 128, 8);
    for bytes in [0, original.kv_reservation_bytes - 1, 32 * KV_BYTES_PER_TOKEN as u64,
        2 * original.kv_reservation_bytes, u64::MAX] {
        let mut request = request(&identity, 128, 8); request.kv_reservation_bytes = bytes;
        let error = check_cohort_request(128, 32, 8192, masks(), &request, None).unwrap_err();
        assert!(error.stop); assert_eq!(error.fault.code, BatchCode::Admission);
    }
    assert!(check_cohort_request(128, 10, 8192, masks(), &original, None).is_err());
}
#[test]
fn changing_any_native_work_axis_or_mask_identity_is_a_fatal_admission_mismatch() {
    let identity = identity(128);
    for axis in 0..8 {
        let mut request = request(&identity, 128, 8);
        match axis {
            0 => request.model_work.forward_positions += 1,
            1 => request.model_work.projected_logits -= 1,
            2 => request.model_work.attention_pairs -= 1,
            3 => request.model_work.projections.dot_products -= 1,
            4 => request.model_work.projections.multiply_accumulates -= 1,
            5 => request.mask_node_visits += 1,
            6 => request.mask_limits.max_trie_node_visits += 1,
            _ => request.mask_limits.checkpoint_interval_nodes += 1,
        }
        assert!(check_cohort_request(128, 32, 8192, masks(), &request, None).unwrap_err().stop, "axis {axis}");
    }
}
#[test]
fn complete_output_bounds_remain_typed_document_rejections() {
    let identity = identity(128); let request = request(&identity, 128, 8);
    let error = check_cohort_request(128, 32, 8191, masks(), &request, None).unwrap_err();
    assert!(!error.stop); assert_eq!(error.fault.code, BatchCode::OutputLineLimit);
}

#[test]
fn selected_host_admission_prices_all_output_tokens_and_scored_eos_from_the_sealed_cap() {
    for width in [1, 32, 127, MAX_MODEL_K] {
        let identity = identity(width);
        for cap in [1, 7, NANBEIGE_VOCAB_SIZE] {
            let policy = Int4JsonSparseLimits { max_rows_per_step: cap };
            let mut request = request(&identity, width, 8);
            request.model_work = constrained_int4::sparse::planned_work(width, 8, 4, policy).unwrap();
            assert_eq!(check_cohort_request(width, 32, 8192, masks(), &request, Some(policy)).unwrap(), 4);
            if cap < NANBEIGE_VOCAB_SIZE {
                assert!(check_cohort_request(width, 32, 8192, masks(), &request, None).is_err());
            }
            request.kv_reservation_bytes += KV_BYTES_PER_TOKEN as u64;
            assert_eq!(check_cohort_request(width, 32, 8192, masks(), &request, Some(policy))
                .unwrap_err().fault.code, BatchCode::Admission);
        }
    }
}

fn stream_quote(documents: usize) -> Int4ExtractionCohortMemoryRequirement {
    Int4ExtractionCohortMemoryRequirement {
        native: Int4MemoryRequirement::for_cohort(&vec![32; documents], 128).unwrap(),
        workspace_bytes: 4096, input_bytes: 8192, output_reservation_bytes: 16384,
        decode_workspace_bytes: 1024, max_result_bytes: 8192,
    }
}

#[test]
fn team_capacity_covers_both_live_documents_and_packed_prompt_rows() {
    for (documents, prompt_rows, expected) in [(1, None, 1), (4, None, 4),
        (1, Some(3), 3), (7, Some(2), 7), (3, Some(64), 64), (64, Some(3), 64)] {
        let prefill = prompt_rows.map(|rows| Int4PrefillLimits { max_batch_rows: rows,
            max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap() });
        let required = stream_quote(documents);
        for threads in [None, Some(2), Some(4), Some(64)] {
            assert_eq!(check_team_workspace(required, threads, 128, documents, prefill).unwrap(), expected);
        }
    }
    let required = stream_quote(1);
    for threads in [0, 1, 65, usize::MAX] {
        assert!(check_team_workspace(required, Some(threads), 128, 1, None).is_err());
    }
    for documents in [0, 65, usize::MAX] {
        assert!(check_team_workspace(required, Some(2), 128, documents, None).is_err());
    }
    let short = Int4PrefillLimits { max_batch_rows: 3,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(3).unwrap() - 1 };
    assert!(check_team_workspace(required, Some(2), 128, 1, Some(short)).is_err());
}

#[test]
fn worker_memory_cannot_overflow_an_otherwise_valid_complete_stream_quote() {
    let mut required = stream_quote(3);
    required.input_bytes = u64::MAX - required.native.kv_bytes
        - required.workspace_bytes - required.output_reservation_bytes;
    assert_eq!(check_team_workspace(required, None, 128, 3, None).unwrap(), 3);
    assert!(check_team_workspace(required, Some(2), 128, 3, None).is_err());
}
