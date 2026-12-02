//! Fixed-policy admission without native model execution or forged task output.
use super::*;
use crate::candidate_cli::semantic::document::corpus::tests::{command as parsed, options};

fn declarations(command: &BatchCommand, args: &CandidateArgs, limits: Limits,
    options: &Int8SemanticOptions, envelope: BatchEnvelope)
    -> (Int8SemanticObjectDocumentHostLimits, CorpusLimits) {
    let native = NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: 64 * MIB,
        run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: args.max_checkpoints,
            cleanup_reserve_bytes: 65_536 } };
    let source = &command.document.source;
    (Int8SemanticObjectDocumentHostLimits {
        native, compiler: extract::compiler(&source.host), source: source.host.planning().source,
        extraction: envelope.extraction, judge_planning: semantic_cli::judge_limits(options), review: envelope.review,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.document.reduction_reserve_bytes().unwrap(),
    }, CorpusLimits { native, transport: envelope.transport,
        preparation_reserve_bytes: limits.preparation_bytes, io_reserve_bytes: envelope.io_bytes })
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "semantic-object-corpus-metadata-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
struct Continue;
impl crate::native_engine::decode::DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}

#[test]
fn original_schema_and_actual_factory_keep_the_complete_quote_in_all_schedules() {
    for compact in [false, true] {
        let mut identity = None;
        for (threads, rows) in [("1", None), ("2", None), ("1", Some("4")), ("2", Some("4"))] {
            let mut flags = vec!["--compute-threads", threads];
            if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
            if compact { flags.extend(["--input-encoding", "safe-bpe-v1",
                "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192"]); }
            let command = parsed(&flags); let (args, limits) = command.validate().unwrap();
            let options = options(&command, limits);
            let envelope = command.policy_limits(&args, limits, &options).unwrap();
            let (host, transport) = declarations(&command, &args, limits, &options, envelope);
            let prefill = command.document.source.prefill().unwrap();
            let schema = " {\"type\":\"object\",\"properties\":{\"amount\":{\"type\":\"integer\"}},\"required\":[\"amount\"],\"additionalProperties\":false}\n";
            let request = source_request(&command.document.source, &options, schema.into(),
                command.document.source.host.task_budget(limits), envelope.extraction, &mut Continue).unwrap();
            assert_eq!(request.schema.as_bytes(), schema.as_bytes());
            let planner = planner(&facts(), &command.document.source, limits, request, options.clone(), envelope).unwrap();
            assert_eq!(planner.request().schema.as_bytes(), schema.as_bytes());
            let expected = requirements(&command, limits, &options, envelope, host, transport, prefill).unwrap();
            let actual = check_factory(&command, limits, &options, envelope, host, transport, prefill, &planner).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(planner.base_execution_identity().logical_model_digest, planner.judge_identity().logical_model_digest);
            assert_eq!(planner.encoding_work_limits(), envelope.encoding_work_limits);
            assert_eq!(planner.encoding_workspace_bytes().unwrap() > 0, compact);
            if let Some(previous) = &identity { assert_eq!(planner.base_execution_identity(), previous); }
            identity = Some(planner.base_execution_identity().clone());
            let mut changed = options.clone(); changed.specification.claims[0].prefix.push_str("changed ");
            assert_eq!(check_factory(&command, limits, &changed, envelope, host, transport, prefill, &planner)
                .err().unwrap().code, "semantic_object_batch_factory_mismatch");
            for axis in 0..3 {
                let mut changed = envelope;
                match axis {
                    0 => changed.native.max_model_work.attention_pairs += 1,
                    1 => changed.native.max_mask_node_visits += 1,
                    _ => changed.native.max_verification.max_scan_steps += 1,
                }
                assert_eq!(check_factory(&command, limits, &options, changed, host, transport, prefill, &planner)
                    .err().unwrap().code, "semantic_object_batch_factory_mismatch");
            }
            if compact {
                let mut changed = envelope; changed.encoding_work_limits.as_mut().unwrap().max_pair_checks += 1;
                assert!(check_factory(&command, limits, &options, changed, host, transport, prefill, &planner).is_err());
            }
        }
    }
}

#[test]
fn process_memory_includes_caller_schema_transport_retained_frontier_and_team() {
    for flags in [vec![], vec!["--compute-threads", "4", "--prefill-rows", "8",
        "--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "65536",
        "--max-tokenizer-output-tokens", "8192"]] {
        let command = parsed(&flags); let (args, limits) = command.validate().unwrap();
        let options = options(&command, limits);
        let envelope = command.policy_limits(&args, limits, &options).unwrap();
        let (host, transport) = declarations(&command, &args, limits, &options, envelope);
        let prefill = command.document.source.prefill().unwrap();
        let quote = requirements(&command, limits, &options, envelope, host, transport, prefill).unwrap();
        let caller = RootObjectSchema::workspace_bytes(host.compiler).unwrap() + envelope.io_bytes;
        let required = minimum_memory(&args, limits, quote, prefill, caller).unwrap();
        assert_eq!(minimum_memory(&args, limits, quote, prefill, caller + 128).unwrap(), required + 128);
        assert!(required >= limits.preparation_bytes + caller + limits.weight_bytes + quote.total_bytes().unwrap());
        let mut wrong = quote; wrong.team_workspace_bytes += 1;
        assert!(minimum_memory(&args, limits, wrong, prefill, caller).is_err());
        let mut wrong = quote; wrong.input_bytes = wrong.preparation_bytes - 1;
        assert!(minimum_memory(&args, limits, wrong, prefill, caller).is_err());
        let mut short = limits; short.memory_bytes = required - 1;
        assert_eq!(admit_memory(&args, short, quote, prefill, caller), Err(CandidateError::Memory));
    }
}

#[test]
fn complete_document_and_physical_failures_preserve_all_cancellation_causes() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for depth in 0..=2 {
            let mut error = HostedError::SemanticObjectDocument(Int8SemanticObjectDocumentError::Cancelled(cause));
            for _ in 0..depth { error = HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(error)) }; }
            let failure = host_failure(error);
            assert_eq!(failure.cancellation, Some(cause));
            assert_eq!(failure.exit, cancelled(cause).exit);
        }
    }
    for cause in [FailFast, LinkedExit] {
        let failure = host_failure(HostedError::Stopped { stop: crate::hosted::RunStop {
            kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::SemanticObjectDocument(
                Int8SemanticObjectDocumentError::WorkBudget))) });
        assert_eq!(failure.cancellation, Some(cause));
        assert_eq!(failure.exit, ErrorCode::BudgetOrTimeout);
    }
}

#[test]
fn provenance_names_complete_source_review_and_the_shared_invocation_encoding_cap() {
    let encoding = UntrustedEncoding::ByteFallback;
    let provenance = Provenance { protocol: command::PROTOCOL, schema_version: 1,
        scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: "extract-semantic-map",
        execution: INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION, same_model_correlated: true,
        calibration: "experimental_uncalibrated_diagnostic_only", model_id: "fixture", source_revision: "revision",
        source_root_sha256: "source", logical_model_sha256: "model", quant_recipe: "recipe",
        compute_threads: None, prefill_rows: None, input_encoding: input_encoding::reported_policy(&encoding),
        invocation_encoding_work_limits: None };
    let value = serde_json::to_value(&provenance).unwrap();
    assert_eq!(value["task"], "extract-semantic-map");
    assert_eq!(value["same_model_correlated"], true);
    for key in ["compute_threads", "prefill_rows", "input_encoding", "invocation_encoding_work_limits"] {
        assert!(value.get(key).is_none(), "{key}");
    }
}
