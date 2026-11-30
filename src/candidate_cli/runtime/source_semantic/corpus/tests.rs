//! Model-free factory, complete memory and terminal-failure boundary fixtures.
use super::*;

fn batch_command(name: &str, extra: &[&str]) -> BatchCommand {
    let mut argv = vec![name, "--model", "must-not-open.fnlpq", "--memory-mib", "16384",
        "--semantic-options", "semantic.json", "--max-input-bytes", "512",
        "--max-new-tokens", "128", "--max-result-bytes", "16384"];
    argv.extend_from_slice(extra);
    let definition = command::definitions().into_iter().find(|command| command.get_name() == name).unwrap();
    let matches = definition.try_get_matches_from(argv).unwrap();
    BatchCommand::from_matches(name, &matches).unwrap()
}
fn options(limits: Limits) -> Int8SourceSemanticOptions { semantic_cli::tests::options(limits) }
fn host(args: &CandidateArgs, limits: Limits, envelope: BatchEnvelope) -> CorpusLimits {
    CorpusLimits { native: NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: 64 * MIB,
        run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: args.max_checkpoints,
            cleanup_reserve_bytes: 65_536 } }, transport: envelope.transport,
        preparation_reserve_bytes: limits.preparation_bytes, io_reserve_bytes: envelope.io_bytes }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "semantic-source-batch-metadata-only-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}

#[test]
fn actual_pinned_factory_binds_both_tasks_and_all_four_schedules_to_the_same_pre_io_quote() {
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        for compact in [false, true] {
            let mut original = None;
            for (threads, rows) in [("1", None), ("2", None), ("1", Some("4")), ("2", Some("4"))] {
                let mut extra = vec!["--compute-threads", threads];
                if let Some(rows) = rows { extra.extend(["--prefill-rows", rows]); }
                if compact { extra.extend(["--input-encoding", "safe-bpe-v1",
                    "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192"]); }
                let command = batch_command(name, &extra); let (args, limits) = command.validate().unwrap();
                let options = options(limits); let envelope = command.policy_limits(&args, limits, &options).unwrap();
                let host = host(&args, limits, envelope); let prefill = command.semantic.prefill().unwrap();
                let task = command.load_task(None, command.semantic.args.host.task_budget(limits),
                    command.semantic.args.host.planning(), &options).unwrap();
                let (planner, _) = planner(&facts(), &command.semantic, limits, task,
                    options.clone(), envelope.native, envelope.encoding_work_limits).unwrap();
                let expected = requirements(&command, limits, &options, envelope, host, prefill).unwrap();
                let actual = check_factory(&command, limits, &options, envelope, host, prefill, task, &planner).unwrap();
                assert_eq!(actual, expected, "{name} compact={compact} threads={threads} rows={rows:?}");
                assert_eq!(planner.base_execution_identity().logical_model_digest,
                    planner.judge_identity().logical_model_digest);
                assert_eq!(planner.base_execution_identity().task_spec, task.built_in().spec().identity());
                assert_eq!(planner.judge_identity().task_spec, "judge-v1");
                let identity = planner.base_execution_identity().clone();
                if let Some(previous) = &original { assert_eq!(&identity, previous); }
                original = Some(identity);
                assert_eq!(planner.encoding_work_limits(), envelope.encoding_work_limits);
                assert_eq!(planner.encoding_workspace_bytes().unwrap() > 0, compact);
                let mut changed = options.clone(); changed.judge_policy.minimum_margin_milli += 1;
                assert_eq!(check_factory(&command, limits, &changed, envelope, host, prefill, task, &planner)
                    .err().unwrap().code, "semantic_source_batch_factory_mismatch");
                let mut changed = envelope; changed.native.max_model_work.attention_pairs += 1;
                assert_eq!(check_factory(&command, limits, &options, changed, host, prefill, task, &planner)
                    .err().unwrap().code, "semantic_source_batch_factory_mismatch");
                if compact {
                    let mut changed = envelope; changed.encoding_work_limits.as_mut().unwrap().max_pair_checks += 1;
                    assert_eq!(check_factory(&command, limits, &options, changed, host, prefill, task, &planner)
                        .err().unwrap().code, "semantic_source_batch_factory_mismatch");
                }
            }
        }
    }
}

#[test]
fn whole_process_floor_retains_source_review_output_and_team_owners_additively() {
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        for extra in [vec![], vec!["--compute-threads", "4", "--prefill-rows", "8",
            "--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "65536",
            "--max-tokenizer-output-tokens", "8192"]] {
            let command = batch_command(name, &extra); let (args, mut limits) = command.validate().unwrap();
            let options = options(limits); let envelope = command.policy_limits(&args, limits, &options).unwrap();
            let host = host(&args, limits, envelope); let prefill = command.semantic.prefill().unwrap();
            let quote = requirements(&command, limits, &options, envelope, host, prefill).unwrap();
            let required = minimum_memory(&args, limits, quote, prefill).unwrap();
            assert!(required > limits.weight_bytes + limits.preparation_bytes + quote.preparation_bytes);
            assert!(quote.output_bytes >= options.limits.max_output_bytes);
            limits.memory_bytes = required;
            admit_memory(&args, limits, quote, prefill).unwrap();
            limits.memory_bytes -= 1;
            assert_eq!(admit_memory(&args, limits, quote, prefill), Err(CandidateError::Memory));
            let mut bad = quote; bad.native.kv_bytes -= 1;
            assert_eq!(minimum_memory(&args, limits, bad, prefill), Err(CandidateError::Arguments));
            let mut bad = quote; bad.team_workspace_bytes += 1;
            assert_eq!(minimum_memory(&args, limits, bad, prefill), Err(CandidateError::Arguments));
            let mut bad = quote; bad.preparation_bytes = u64::MAX; bad.input_bytes = u64::MAX;
            assert_eq!(minimum_memory(&args, limits, bad, prefill), Err(CandidateError::Arguments));
            let mut bad = limits; bad.compute.threads += 1;
            assert_eq!(minimum_memory(&args, bad, quote, prefill), Err(CandidateError::Arguments));
        }
    }
}

#[test]
fn late_parse_failure_cannot_hide_deadline_and_earlier_typed_stops_survive_cleanup() {
    for success in [false, true] {
        let mut checkpoints = 0;
        let result = check_stage(|| if success { Ok(()) } else { Err(Failure::usage("private_parse_failed")) }, || {
            checkpoints += 1;
            if checkpoints == 1 { Ok(()) } else { Err(cancelled(DecodeCancellationKind::Deadline)) }
        });
        assert_eq!(checkpoints, 2);
        assert_eq!(result.err().unwrap().cancellation, Some(DecodeCancellationKind::Deadline));
    }
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::Shutdown, DecodeCancellationKind::ResourceUnavailable] {
        let mut checkpoints = 0;
        let result: Result<(), _> = check_stage(|| Err(cancelled(cause)), || {
            checkpoints += 1;
            if checkpoints == 1 { Ok(()) } else { Err(cancelled(DecodeCancellationKind::Deadline)) }
        });
        assert_eq!(checkpoints, 2); assert_eq!(result.err().unwrap().cancellation, Some(cause));
    }
}

#[test]
fn every_native_artifact_and_supervisor_stop_keeps_its_policy_boundary_kind() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for route in 0..3 {
            let mut error = match route {
                0 => HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause)),
                1 => HostedError::SourceSemantic(Int8SourceSemanticError::Cancelled(cause)),
                _ => HostedError::Model(CurrentCandidateInt8Error::Artifact(ArtifactBridgeError::Cancelled(cause))),
            };
            for _ in 0..2 {
                error = HostedError::Scope { source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                    physical_error: Some(Box::new(error)) };
            }
            let failure = host_failure(error);
            assert_eq!(failure.cancellation, Some(cause));
            assert_eq!(failure.exit, cancelled(cause).exit);
        }
        assert_eq!(stage_failure(SessionStageError::Artifact(ArtifactBridgeError::Cancelled(cause)))
            .cancellation, Some(cause));
    }
    for cause in [FailFast, LinkedExit] {
        let error = HostedError::Stopped { stop: crate::hosted::RunStop { kind: cause,
            runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::SourceSemantic(Int8SourceSemanticError::WorkBudget))) };
        let failure = host_failure(error);
        assert_eq!(failure.exit, ErrorCode::BudgetOrTimeout);
        assert_eq!(failure.cancellation, Some(cause));
    }
}

#[test]
fn provenance_discloses_correlated_review_and_only_declares_selected_encoding_and_schedule() {
    let facts = facts();
    let mut provenance = Provenance { protocol: command::PROTOCOL, schema_version: 1,
        scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: "answer-semantic",
        execution: INT8_SOURCE_SEMANTIC_EXECUTION, same_model_correlated: true,
        calibration: SOURCE_SEMANTIC_CALIBRATION, evidence_scope: SOURCE_SEMANTIC_SCOPE,
        model_id: &facts.model_id, source_revision: &facts.revision, source_root_sha256: &facts.source_root_sha256,
        logical_model_sha256: &facts.logical_model_sha256, quant_recipe: &facts.recipe_id,
        compute_threads: None, prefill_rows: None, input_encoding: None, invocation_encoding_work_limits: None };
    let value = serde_json::to_value(&provenance).unwrap();
    assert_eq!(value["protocol"], command::PROTOCOL); assert_eq!(value["same_model_correlated"], true);
    assert_eq!(value["evidence_scope"], SOURCE_SEMANTIC_SCOPE);
    for key in ["compute_threads", "prefill_rows", "input_encoding", "invocation_encoding_work_limits",
        "encoding_work", "independently_verified", "accepted"] {
        assert!(value.get(key).is_none(), "{key}");
    }
    let command = batch_command("answer-semantic-batch", &["--input-encoding", "safe-bpe-v1"]);
    let encoding = command.semantic.encoding_policy().unwrap();
    provenance.input_encoding = Some(&encoding); provenance.invocation_encoding_work_limits = command.encoding_work_limits().unwrap();
    provenance.compute_threads = Some(2); provenance.prefill_rows = Some(4);
    let value = serde_json::to_value(provenance).unwrap();
    assert_eq!(value["invocation_encoding_work_limits"]["max_input_bytes"], 64 * MIB);
    assert_eq!(value["compute_threads"], 2); assert_eq!(value["prefill_rows"], 4);
    assert!(value.get("encoding_work").is_none());
}
