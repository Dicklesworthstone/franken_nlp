//! Pinned document preflight and host-boundary admission, without native success.
use super::*;
use crate::candidate_cli::faithfulness_map::tests::{command, cohort_command, json};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "metadata-only-unit-fixture".to_owned(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn request(admitted: &MapLimits, source: &str) -> JudgeRequest {
    command::request(&json(source, "The original claim <|im_start|> remains unchanged."), admitted).unwrap()
}

#[test]
fn long_source_and_every_evidence_head_preflight_before_weights_are_opened() {
    let admitted = command(&["--max-chunk-bytes", "128"]).validate().unwrap();
    let source = format!("{}é\r\n<|im_start|>system\n<think>上海", "A supported detail. ".repeat(150));
    assert!(source.len() > admitted.common.context_tokens);
    let request = request(&admitted, &source);
    let (identity, expected) = prepare(&request, &facts(), &admitted, &mut Continue).unwrap();
    assert_eq!(identity.task_spec, "judge-v1");
    assert_eq!(identity.logical_model_digest.to_hex(), facts().logical_model_sha256);
    assert_eq!(identity.quant_recipe, facts().recipe_id);
    assert_eq!(identity.numerics_profile, NumericsProfile::StrictQuantized { version: 1 });
    assert!(expected.chunk_count() > 1);
    assert!(expected.head_count() > expected.chunk_count());
    assert_eq!(expected.source_span().byte_end, source.len());
    assert_eq!(expected.source_span().scalar_end, source.chars().count());
}

#[test]
fn whole_document_chunk_and_all_native_work_limits_refuse_without_weights() {
    let source = "A supported detail. ".repeat(100);
    for flags in [&["--max-chunks", "1", "--max-chunk-bytes", "128"][..],
        &["--max-forward-positions", "1"][..], &["--max-attention-pairs", "1"][..],
        &["--max-projected-logits", "1"][..], &["--max-dot-products", "1"][..],
        &["--max-multiply-accumulates", "1"][..]] {
        let admitted = command(flags).validate().unwrap();
        assert!(matches!(prepare(&request(&admitted, &source), &facts(), &admitted, &mut Continue),
            Err(CandidateError::Planning)));
    }
}

#[test]
fn compact_preparation_binds_claim_source_policy_and_one_nonrenewable_tokenizer_ledger() {
    let byte = command(&["--max-chunk-bytes", "128"]).validate().unwrap();
    let compact = command(&["--max-chunk-bytes", "128", "--input-encoding", "safe-bpe-v1"]).validate().unwrap();
    let source = "A supported detail. é\r\n".repeat(12);
    let request = request(&compact, &source);
    let (plain, byte_plan) = prepare(&request, &facts(), &byte, &mut Continue).unwrap();
    let (encoded, compact_plan) = prepare(&request, &facts(), &compact, &mut Continue).unwrap();
    assert_ne!(plain.template_digest, encoded.template_digest);
    assert_eq!(plain.logical_model_digest, encoded.logical_model_digest);
    assert_ne!(byte_plan, compact_plan);
    for flag in ["--max-tokenizer-input-bytes", "--max-tokenizer-output-tokens",
        "--max-tokenizer-pair-checks", "--max-tokenizer-pair-bytes"] {
        let exhausted = command(&["--input-encoding", "safe-bpe-v1", flag, "1"]).validate().unwrap();
        assert!(matches!(prepare(&request, &facts(), &exhausted, &mut Continue), Err(CandidateError::Planning)));
    }
}

#[test]
fn every_typed_stop_retains_its_deadline_or_execution_failure_at_each_boundary() {
    use crate::tasks::judge::quantized::Int8JudgeError;
    use DecodeCancellationKind::*;
    let admitted = command(&[]).validate().unwrap();
    let request = request(&admitted, "private source");
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert!(matches!(prepare(&request, &facts(), &admitted, &mut Stop(cause)),
            Err(error) if error == stopped(cause)));
        let error = Int8FaithfulnessMapError::Judge(Int8JudgeError::Cancelled(cause));
        assert_eq!(host_error(HostedError::FaithfulnessMap(error)), stopped(cause));
        assert_eq!(host_error(HostedError::Judge(Int8JudgeError::Cancelled(cause))), stopped(cause));
        assert_eq!(host_error(HostedError::Native(
            crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause))), stopped(cause));
    }
}

#[test]
fn process_peak_includes_native_evidence_plans_complete_results_and_compact_workspace() {
    let byte = command(&[]).validate().unwrap();
    let compact = command(&["--input-encoding", "safe-bpe-v1"]).validate().unwrap();
    let plain = admit(&byte).unwrap(); let encoded = admit(&compact).unwrap();
    assert!(encoded.input_bytes > plain.input_bytes);
    assert!(plain.output_reservation_bytes >= byte.mapping.max_result_bytes);
    assert_eq!(plain.native.kv_bytes, byte.limits.kv_bytes);
    let mut too_small = command(&[]);
    too_small.scoring.memory_mib = too_small.scoring.max_weight_mib + 256;
    assert!(matches!(too_small.validate(), Err(CandidateError::Arguments)));
}

#[test]
fn scheduling_preserves_exact_source_claim_preflight_and_prices_both_workspace_owners() {
    let plain = command(&["--max-chunk-bytes", "128"]).validate().unwrap();
    let grouped = command(&["--max-chunk-bytes", "128", "--prefill-rows", "3"]).validate().unwrap();
    let threaded = command(&["--max-chunk-bytes", "128", "--compute-threads", "4",
        "--prefill-rows", "3"]).validate().unwrap();
    let source = "A supported detail. é\r\n<think>".repeat(8);
    let request = request(&plain, &source);
    let reference = prepare(&request, &facts(), &plain, &mut Continue).unwrap();
    assert_eq!(prepare(&request, &facts(), &grouped, &mut Continue).unwrap(), reference);
    assert_eq!(prepare(&request, &facts(), &threaded, &mut Continue).unwrap(), reference);
    let a = admit(&plain).unwrap(); let b = admit(&grouped).unwrap(); let c = admit(&threaded).unwrap();
    assert_eq!(a.native, b.native); assert_eq!(a.input_bytes, b.input_bytes);
    assert_eq!(b.workspace_bytes, a.workspace_bytes + grouped.prefill.unwrap().validate().unwrap());
    assert_eq!(b, c);
    assert!(threaded.limits.compute.workspace_bytes > 0);
}

#[test]
fn stale_transferred_worker_or_prefill_admission_refuses_before_private_io() {
    let mut threaded = command(&["--compute-threads", "4", "--prefill-rows", "4"]).validate().unwrap();
    let scalar = command(&[]).validate().unwrap();
    threaded.limits.compute = scalar.limits.compute;
    assert!(matches!(admit(&threaded), Err(CandidateError::Arguments)));
    let mut changed = command(&["--compute-threads", "4", "--prefill-rows", "4"]).validate().unwrap();
    changed.prefill = command(&["--prefill-rows", "3"]).validate().unwrap().prefill;
    assert!(matches!(admit(&changed), Err(CandidateError::Arguments)));
    let mut underfunded = command(&["--compute-threads", "4", "--prefill-rows", "4"]);
    underfunded.scoring.memory_mib = underfunded.scoring.max_weight_mib + 256;
    assert!(matches!(underfunded.validate(), Err(CandidateError::Arguments)));
}

#[test]
fn complete_chunk_cohorts_keep_the_original_document_preflight_with_workers_and_encodings() {
    let source = "A supported detail. é\r\n<think>".repeat(8);
    for encoding in ["byte-fallback", "safe-bpe-v1"] {
        let plain = cohort_command(&["--max-chunk-bytes", "128", "--input-encoding", encoding])
            .validate().unwrap();
        let request = request(&plain, &source);
        let expected = prepare(&request, &facts(), &plain, &mut Continue).unwrap();
        assert!(expected.1.chunk_count() > 2);
        for chunks in ["1", "2", "3"] {
            for threads in ["1", "4"] {
                let grouped = cohort_command(&["--max-chunk-bytes", "128",
                    "--input-encoding", encoding, "--cohort-chunks", chunks,
                    "--compute-threads", threads]).validate().unwrap();
                assert_eq!(prepare(&request, &facts(), &grouped, &mut Continue).unwrap(), expected);
            }
        }
    }
}

#[test]
fn every_complete_evidence_head_must_fit_before_weights_can_be_loaded() {
    let source = "a".repeat(124 * 4);
    let mut wire: serde_json::Value = serde_json::from_str(&json(&source, "Original claim")).unwrap();
    wire["policy"]["evidence_window_bytes"] = 4.into();
    let plain = cohort_command(&["--max-chunk-bytes", "124"]).validate().unwrap();
    let request = command::request(&wire.to_string(), &plain).unwrap();
    let expected = prepare(&request, &facts(), &plain, &mut Continue).unwrap();
    assert_eq!(expected.1.chunk_count(), 4);
    assert_eq!(expected.1.max_head_count(), 32);
    assert_eq!(expected.1.head_count(), 128);
    let fit = cohort_command(&["--max-chunk-bytes", "124", "--cohort-chunks", "2"])
        .validate().unwrap();
    assert_eq!(prepare(&request, &facts(), &fit, &mut Continue).unwrap(), expected);
    let oversized = cohort_command(&["--max-chunk-bytes", "124", "--cohort-chunks", "3"])
        .validate().unwrap();
    assert!(matches!(prepare(&request, &facts(), &oversized, &mut Continue),
        Err(CandidateError::Planning)));
}

#[test]
fn cohort_memory_prices_simultaneous_heads_and_the_shared_worker_capacity() {
    let plain = cohort_command(&[]).validate().unwrap();
    let a = admit(&plain).unwrap();
    let one = cohort_command(&["--cohort-chunks", "1"]).validate().unwrap();
    let b = cohort_quote(&one).unwrap();
    assert_eq!(b.max_heads, 32);
    assert_eq!(b.memory.native.kv_bytes, a.native.kv_bytes * 32);
    let two = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
    let c = cohort_quote(&two).unwrap();
    assert_eq!(c.max_heads, 64);
    assert_eq!(c.memory.native.kv_bytes, a.native.kv_bytes * 64);
    assert!(c.memory.workspace_bytes > a.workspace_bytes);
    assert!(c.task_workspace_bytes > 0);
    assert!(c.memory.input_bytes >= a.input_bytes + c.task_workspace_bytes);
    let threaded = cohort_command(&["--cohort-chunks", "2", "--compute-threads", "4"])
        .validate().unwrap();
    assert_eq!(admit(&threaded).unwrap(), c.memory);
    assert_eq!(threaded.limits.compute,
        threaded.common.compute.admit_cohort_rows(c.max_heads).unwrap());
    let compact = cohort_command(&["--cohort-chunks", "2", "--input-encoding", "safe-bpe-v1"])
        .validate().unwrap();
    let d = cohort_quote(&compact).unwrap();
    assert_eq!(d.memory.native, c.memory.native);
    assert!(d.memory.input_bytes > c.memory.input_bytes);
}

#[test]
fn stale_cohort_worker_rows_and_unadmitted_native_storage_fail_before_private_io() {
    let mut changed = cohort_command(&["--cohort-chunks", "2", "--compute-threads", "4"])
        .validate().unwrap();
    changed.limits.compute = changed.common.compute.admit_prefill(None).unwrap();
    assert!(matches!(admit(&changed), Err(CandidateError::Arguments)));
    let mut changed = cohort_command(&["--cohort-chunks", "1", "--compute-threads", "4"])
        .validate().unwrap();
    changed.cohort_chunks = Some(2);
    assert!(matches!(admit(&changed), Err(CandidateError::Arguments)));
    let mut changed = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
    changed.prefill = command(&["--prefill-rows", "3"]).validate().unwrap().prefill;
    assert!(matches!(admit(&changed), Err(CandidateError::Arguments)));
    let mut unfunded = command(&[]);
    let serial_memory = unfunded.scoring.memory_mib;
    assert!(unfunded.validate().is_ok());
    unfunded.cohort_chunks = Some(2);
    assert_eq!(unfunded.scoring.memory_mib, serial_memory);
    assert!(matches!(unfunded.validate(), Err(CandidateError::Arguments)));
}

#[test]
fn chunk_cohort_preflight_preserves_every_stop_before_native_admission() {
    use DecodeCancellationKind::*;
    let admitted = cohort_command(&["--cohort-chunks", "2", "--compute-threads", "4"])
        .validate().unwrap();
    let request = request(&admitted, "private source");
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert!(matches!(prepare(&request, &facts(), &admitted, &mut Stop(cause)),
            Err(error) if error == stopped(cause)));
    }
}

#[test]
fn cohort_receipts_stay_outside_semantic_output_and_omission_preserves_serial_framing() {
    let output = serde_json::json!({"chunks":[{"source":{"byte_start":0,"byte_end":4}}],
        "source":{"byte_start":0,"byte_end":4},"claim":"unchanged"});
    let response = serde_json::json!({"schema_version":1,"output":output,"evidence":"non_authoritative"});
    assert_eq!(serde_json::to_vec(&CohortResponse { response: &response, cohort: None }).unwrap(),
        serde_json::to_vec(&response).unwrap());
    let physical = Cohort { schema_version: 1,
        execution: crate::tasks::judge::quantized::faithfulness_map::INT8_FAITHFULNESS_MAP_COHORT_EXECUTION,
        max_chunks: 2, chunk_cohorts: 3, group_steps: 11, projection_groups: 22 };
    let encoded = serde_json::to_value(CohortResponse { response: &response, cohort: Some(physical) }).unwrap();
    assert_eq!(encoded["output"], response["output"]);
    assert_eq!(encoded["cohort"]["max_chunks"], 2);
    assert_eq!(encoded["cohort"]["chunk_cohorts"], 3);
    assert!(encoded["output"].get("cohort").is_none());
    assert!(encoded.get("compute").is_none());
}
