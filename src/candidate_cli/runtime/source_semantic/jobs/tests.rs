//! Actual pinned recipes, complete admission and durable policy boundaries without weights.
use super::*;
use crate::{jobs::JobWork, native_engine::artifact_bridge::ArtifactBridgeError};

fn job_command(name: &str, operation: &str, extra: &[&str]) -> JobCommand {
    let mut argv = vec![name, operation, "--model", "must-not-open.fnlpq", "--memory-mib", "16384",
        "--semantic-options", "semantic.json", "--max-input-bytes", "1024",
        "--max-new-tokens", "128", "--max-result-bytes", "16384",
        "--job-dir", "private/job", "--job-id", "0123456789abcdef0123456789abcdef",
        "--key-file", "private/key", "--limits", "limits.json", "--store-results"];
    argv.extend_from_slice(extra);
    let definition = command::definitions().into_iter().find(|entry| entry.get_name() == name).unwrap();
    let matches = definition.try_get_matches_from(argv).unwrap();
    JobCommand::from_matches(name, &matches).unwrap()
}
fn options(limits: Limits) -> Int8SourceSemanticOptions { semantic_cli::tests::options(limits) }
fn lifetime(command: &JobCommand, options: &Int8SourceSemanticOptions) -> JobLimits {
    JobLimits { max_items: 3, max_id_bytes: 128, max_input_bytes_per_item: 512,
        max_snapshot_bytes: 4 * MIB, max_result_bytes: options.limits.max_output_bytes as usize,
        max_spool_bytes: 16 * MIB, max_materialized_bytes: 16 * MIB,
        max_journal_bytes: 64 * MIB, max_attempts: 7,
        max_work: JobWork { model: options.max_model_work,
            mask_node_visits: command.semantic.args.host.max_mask_node_visits } }
}
fn host(args: &CandidateArgs, envelope: JobEnvelope) -> JobHostLimits {
    JobHostLimits {
        native: NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: 64 * MIB,
            run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: args.max_checkpoints,
                cleanup_reserve_bytes: 65_536 } },
        transport: envelope.transport, preparation_reserve_bytes: envelope.preparation_bytes,
        io_reserve_bytes: envelope.io_bytes, journal_reserve_bytes: envelope.journal_bytes,
        serialization_reserve_bytes: envelope.serialization_bytes,
    }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "semantic-source-job-metadata-only-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn factory(config: Int8SemanticSourceJobConfig) -> Int8SemanticSourceJobPlanner {
    let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END).unwrap().id;
    Int8SemanticSourceJobPlanner::pinned(controls, eos, candidate_identity(&facts()).unwrap(), config).unwrap()
}

#[test]
fn both_pinned_recipes_are_unchanged_by_resume_and_all_four_physical_schedules() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        for compact in [false, true] {
            let mut recipe = None;
            for operation in ["start", "resume"] {
                for (threads, rows) in [("1", None), ("2", None), ("1", Some("4")), ("2", Some("4"))] {
                    let mut extra = vec!["--compute-threads", threads];
                    if let Some(rows) = rows { extra.extend(["--prefill-rows", rows]); }
                    if compact { extra.extend(["--input-encoding", "safe-bpe-v1",
                        "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192"]); }
                    let command = job_command(name, operation, &extra); let (args, limits) = command.validate().unwrap();
                    let options = options(limits); let job = lifetime(&command, &options);
                    let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
                    let task = command.load_task(None, command.semantic.args.host.task_budget(limits),
                        envelope.planning, &options).unwrap();
                    let factory = prepare(&facts(), &command.semantic, limits, task, envelope.planning,
                        options.clone(), envelope.native, envelope.encoding_work_limits).unwrap();
                    let host = host(&args, envelope); let prefill = command.semantic.prefill().unwrap();
                    let input = command.storage.input_retention.input_memory().unwrap();
                    let expected = requirements(&command, limits, &options, envelope, host, job, input, prefill).unwrap();
                    let actual = check_factory(&command, limits, &options, task, envelope, host,
                        job, input, prefill, &factory).unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(factory.config().planning.max_input_bytes, job.max_input_bytes_per_item);
                    assert!(factory.config().planning.max_input_bytes < command.semantic.args.host.max_input_bytes);
                    assert_eq!(factory.config().work.max_model_work, job.max_work.model);
                    assert_eq!(factory.execution_identity().logical_model_digest, factory.judge_identity().logical_model_digest);
                    assert_eq!(factory.execution_identity().task_spec, task.built_in().spec().identity());
                    assert_eq!(factory.encoding_work_limits(), envelope.encoding_work_limits);
                    assert_eq!(factory.encoding_workspace_bytes().unwrap() > 0, compact);
                    let current = canonjson::canonical_bytes(factory.job_recipe()).unwrap();
                    if let Some(previous) = &recipe { assert_eq!(&current, previous); }
                    recipe = Some(current);
                    let mut changed = options.clone(); changed.judge_policy.minimum_margin_milli += 1;
                    assert_eq!(check_factory(&command, limits, &changed, task, envelope, host,
                        job, input, prefill, &factory).err().unwrap().code, "semantic_source_job_factory_mismatch");
                    if compact {
                        let mut changed = envelope;
                        changed.encoding_work_limits.as_mut().unwrap().max_pair_checks += 1;
                        assert_eq!(check_factory(&command, limits, &options, task, changed, host,
                            job, input, prefill, &factory).err().unwrap().code, "semantic_source_job_factory_mismatch");
                    }
                }
            }
        }
    }
}

#[test]
fn equal_memory_quotes_do_not_authorize_changed_source_compiler_or_judge_settings() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        let command = job_command(name, "start", &[]); let (args, limits) = command.validate().unwrap();
        let options = options(limits); let job = lifetime(&command, &options);
        let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
        let task = command.load_task(None, command.semantic.args.host.task_budget(limits), envelope.planning, &options).unwrap();
        let original = prepare(&facts(), &command.semantic, limits, task, envelope.planning,
            options.clone(), envelope.native, envelope.encoding_work_limits).unwrap();
        let host = host(&args, envelope); let input = JobInputMemory::CompletePopulation;
        let expected = requirements(&command, limits, &options, envelope, host, job, input, None).unwrap();
        let mut wrong_budget = task;
        match &mut wrong_budget {
            Int8SemanticSourceBatchTask::Summarize { budget, .. } | Int8SemanticSourceBatchTask::Answer { budget, .. } =>
                budget.max_output_tokens += 1,
        }
        assert_eq!(prepare(&facts(), &command.semantic, limits, wrong_budget, envelope.planning,
            options.clone(), envelope.native, envelope.encoding_work_limits).err().unwrap().code,
            "semantic_source_job_task_budget");
        for axis in 0..4 {
            let mut config = original.config().clone();
            match axis {
                0 => config.judge_planning.per_head.max_projected_logits -= 1,
                1 => config.planning.compiler.max_transitions -= 1,
                2 => config.options.judge_policy.minimum_margin_milli += 1,
                _ => match &mut config.task {
                    Int8SemanticSourceBatchTask::Summarize { options, .. } => options.max_bullet_scalars -= 1,
                    Int8SemanticSourceBatchTask::Answer { options, .. } => options.max_answer_scalars -= 1,
                },
            }
            let quote = int8_source_semantic_job_requirements(config.task.budget(), &config.options,
                config.judge_planning, command.input_ceiling(envelope, &config.options), &config.encoding,
                config.encoding_work_limits, config.work, host, job, input, None, None).unwrap();
            assert_eq!(quote, expected, "{name} axis {axis}");
            let altered = factory(config);
            assert_ne!(canonjson::canonical_bytes(altered.job_recipe()).unwrap(),
                canonjson::canonical_bytes(original.job_recipe()).unwrap());
            assert_eq!(check_factory(&command, limits, &options, task, envelope, host, job, input,
                None, &altered).err().unwrap().code, "semantic_source_job_factory_mismatch");
        }
    }
}

#[test]
fn complete_and_retained_populations_keep_recipe_reviews_output_and_both_preparation_owners() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        for extra in [vec![], vec!["--input-encoding", "safe-bpe-v1", "--compute-threads", "4",
            "--prefill-rows", "8", "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192"]] {
            let command = job_command(name, "start", &extra); let (args, mut limits) = command.validate().unwrap();
            let options = options(limits); let job = lifetime(&command, &options);
            let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
            let host = host(&args, envelope); let prefill = command.semantic.prefill().unwrap();
            let complete = requirements(&command, limits, &options, envelope, host, job,
                JobInputMemory::CompletePopulation, prefill).unwrap();
            let retained = requirements(&command, limits, &options, envelope, host, job,
                JobInputMemory::RetainedRecord, prefill).unwrap();
            assert_eq!(complete.preparation_bytes, retained.preparation_bytes);
            assert_eq!(complete.output_bytes, retained.output_bytes);
            assert!(complete.input_bytes > retained.input_bytes);
            assert!(complete.preparation_bytes > limits.preparation_bytes
                + 2 * crate::jobs::runner::source::semantic::SOURCE_SEMANTIC_JOB_RECIPE_BYTES as u64);
            for quote in [complete, retained] {
                let required = minimum_memory(&args, limits, quote, prefill).unwrap();
                assert!(required > limits.weight_bytes + limits.preparation_bytes + quote.preparation_bytes);
                limits.memory_bytes = required; admit_memory(&args, limits, quote, prefill).unwrap();
                limits.memory_bytes -= 1;
                assert_eq!(admit_memory(&args, limits, quote, prefill), Err(CandidateError::Memory));
                let mut wrong = quote; wrong.native.kv_bytes -= 1;
                assert_eq!(minimum_memory(&args, limits, wrong, prefill), Err(CandidateError::Arguments));
                let mut wrong = quote; wrong.team_workspace_bytes += 1;
                assert_eq!(minimum_memory(&args, limits, wrong, prefill), Err(CandidateError::Arguments));
                let mut wrong = quote; wrong.input_bytes = u64::MAX;
                assert_eq!(minimum_memory(&args, limits, wrong, prefill), Err(CandidateError::Arguments));
            }
            let mut changed = job; changed.max_work.model.attention_pairs += 1;
            assert!(requirements(&command, limits, &options, envelope, host, changed,
                JobInputMemory::CompletePopulation, prefill).is_err());
        }
    }
}

#[test]
fn every_storage_native_and_artifact_stop_stays_typed_through_job_and_report_boundaries() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert_eq!(job_failure(JobError::Cancelled(cause)).cancellation, Some(cause));
        assert_eq!(host_failure(HostedJobError::Job(JobRunError::Storage(JobError::Cancelled(cause))))
            .cancellation, Some(cause));
        assert_eq!(host_failure(HostedJobError::Job(JobRunError::Processor(crate::batch::BatchFault::cancelled(cause))))
            .cancellation, Some(cause));
        let nested = HostedError::Scope { source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
            physical_error: Some(Box::new(HostedError::SourceSemantic(Int8SourceSemanticError::Cancelled(cause)))) };
        assert_eq!(host_failure(HostedJobError::Host(nested)).cancellation, Some(cause));
        assert_eq!(stage_failure(super::super::super::source_tasks::SessionStageError::Artifact(
            ArtifactBridgeError::Cancelled(cause))).cancellation, Some(cause));
        let cancellation = CancellationToken::default(); cancellation.cancel(cause);
        let mut bytes = Vec::new();
        let failure = publish_report(&serde_json::json!({"status":"complete"}), &mut bytes,
            &|| Ok(Duration::from_secs(1)), &cancellation).err().unwrap();
        assert_eq!(failure.cancellation, Some(cause)); assert!(bytes.is_empty());
    }
    assert_eq!(host_failure(HostedJobError::Job(JobRunError::WorkContract)).code, "semantic_source_job_work_contract");
    assert_eq!(host_failure(HostedJobError::Job(JobRunError::Stopped)).cancellation, None);
}

#[test]
fn metadata_only_delivery_observes_deadline_through_flush_without_claiming_rollback() {
    let response = serde_json::json!({"output":{"status":"complete","task":"answer-semantic"}});
    let mut metadata = Metadata { response: &response, protocol: command::PROTOCOL,
        execution: INT8_SOURCE_SEMANTIC_EXECUTION, same_model_correlated: true,
        calibration: SOURCE_SEMANTIC_CALIBRATION, evidence_scope: SOURCE_SEMANTIC_SCOPE,
        compute_threads: None, prefill_rows: None, input_encoding: None, invocation_encoding_work_limits: None };
    let value = serde_json::to_value(&metadata).unwrap();
    assert_eq!(value["same_model_correlated"], true); assert_eq!(value["evidence_scope"], SOURCE_SEMANTIC_SCOPE);
    for key in ["input_encoding", "invocation_encoding_work_limits", "compute_threads", "prefill_rows",
        "encoding_work", "source", "question", "passages", "source_task", "semantic", "accepted", "independently_verified"] {
        assert!(value.get(key).is_none(), "{key}");
    }
    let command = job_command("answer-semantic-job", "resume", &["--input-encoding", "safe-bpe-v1"]);
    let encoding = command.semantic.encoding_policy().unwrap();
    metadata.input_encoding = Some(&encoding); metadata.invocation_encoding_work_limits = command.encoding_work_limits().unwrap();
    metadata.compute_threads = Some(2); metadata.prefill_rows = Some(4);
    let value = serde_json::to_value(&metadata).unwrap();
    assert_eq!(value["invocation_encoding_work_limits"]["max_input_bytes"], 64 * MIB);
    assert_eq!(value["compute_threads"], 2); assert_eq!(value["prefill_rows"], 4);
    let mut bytes = Vec::new();
    publish_report(&metadata, &mut bytes, &|| Ok(Duration::from_secs(1)), &CancellationToken::default()).unwrap();
    assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 1);
    struct LateFlush<'a> { expired: &'a std::cell::Cell<bool>, bytes: Vec<u8> }
    impl Write for LateFlush<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { self.bytes.extend_from_slice(bytes); Ok(bytes.len()) }
        fn flush(&mut self) -> io::Result<()> { self.expired.set(true); Ok(()) }
    }
    let expired = std::cell::Cell::new(false);
    let mut writer = LateFlush { expired: &expired, bytes: Vec::new() };
    let failure = publish_report(&metadata, &mut writer, &|| {
        if expired.get() { Err(CandidateError::Timeout) } else { Ok(Duration::from_secs(1)) }
    }, &CancellationToken::default()).err().unwrap();
    assert_eq!(failure.cancellation, Some(DecodeCancellationKind::Deadline));
    assert_eq!(writer.bytes, bytes);
}
