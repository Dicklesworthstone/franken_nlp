//! Real pinned document factories and durable admission without model execution.
use super::*;
use crate::candidate_cli::semantic::document::jobs::tests::{command as parsed, options, lifetime};

fn host(command: &JobCommand, args: &CandidateArgs, limits: Limits,
    options: &Int8SemanticOptions, envelope: JobEnvelope)
    -> Int8SemanticObjectDocumentJobHostLimits {
    let source = &command.document.source;
    Int8SemanticObjectDocumentJobHostLimits {
        document: Int8SemanticObjectDocumentHostLimits {
            native: NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: 64 * MIB,
                run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: args.max_checkpoints,
                    cleanup_reserve_bytes: 65_536 } },
            compiler: extract::compiler(&source.host), source: source.host.planning().source,
            extraction: command.document.mapping_limits(limits, options).unwrap(),
            judge_planning: semantic_cli::judge_limits(options),
            review: command.document.review_limits(args, limits, options).unwrap(),
            preparation_reserve_bytes: limits.preparation_bytes,
            reduction_reserve_bytes: command.document.reduction_reserve_bytes().unwrap(),
        },
        transport: envelope.transport, io_reserve_bytes: envelope.io_bytes,
        journal_reserve_bytes: envelope.journal_bytes, serialization_reserve_bytes: envelope.serialization_bytes,
    }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "semantic-object-job-metadata-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
struct Continue;
impl crate::native_engine::decode::DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}

#[test]
fn exact_original_schema_and_semantic_recipe_survive_resume_and_every_physical_schedule() {
    for compact in [false, true] {
        let mut previous = None;
        for operation in ["start", "resume"] {
            for (threads, rows) in [("1", None), ("2", None), ("1", Some("4")), ("2", Some("4"))] {
                let mut flags = vec!["--compute-threads", threads];
                if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
                if compact { flags.extend(["--input-encoding", "safe-bpe-v1",
                    "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192"]); }
                let command = parsed(operation, &flags); let (args, limits) = command.validate().unwrap();
                let options = options(&command, limits); let job = lifetime(&command, limits, &options);
                let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
                let host = host(&command, &args, limits, &options, envelope);
                let encoding = command.document.source.encoding_policy().unwrap();
                let schema = " {\"type\":\"object\",\"properties\":{\"amount\":{\"type\":\"integer\"}},\"required\":[\"amount\"],\"additionalProperties\":false}\n";
                let request = super::super::source_request(&command.document.source, &options,
                    schema.into(), command.document.source.host.task_budget(limits),
                    host.document.extraction, &mut Continue).unwrap();
                let factory = prepare(&facts(), request, &options, &encoding, envelope, host.document).unwrap();
                factory.check_job_limits(job).unwrap();
                assert_eq!(factory.config().extraction.schema.as_bytes(), schema.as_bytes());
                assert_eq!(factory.execution_identity().logical_model_digest, factory.judge_identity().logical_model_digest);
                assert_eq!(factory.document_encoding(), &encoding);
                assert_eq!(factory.encoding_work_limits(), envelope.encoding_work_limits);
                let actual = requirements(factory.config().extraction.budget, &factory.config().options,
                    factory.document_encoding(), envelope, host, job, JobInputMemory::CompletePopulation,
                    command.document.source.prefill().unwrap(), limits.compute.threads).unwrap();
                let expected = requirements(command.document.source.host.task_budget(limits), &options,
                    &encoding, envelope, host, job, JobInputMemory::CompletePopulation,
                    command.document.source.prefill().unwrap(), limits.compute.threads).unwrap();
                assert_eq!(actual, expected);
                let recipe = crate::canonjson::canonical_bytes(factory.job_recipe()).unwrap();
                if let Some(previous) = &previous { assert_eq!(&recipe, previous); }
                previous = Some(recipe);
            }
        }
    }
}

#[test]
fn full_input_retention_recipe_reviews_and_caller_schema_storage_are_additive() {
    for flags in [vec![], vec!["--compute-threads", "4", "--prefill-rows", "8",
        "--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "65536",
        "--max-tokenizer-output-tokens", "8192"]] {
        let command = parsed("start", &flags); let (args, limits) = command.validate().unwrap();
        let options = options(&command, limits); let job = lifetime(&command, limits, &options);
        let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
        let host = host(&command, &args, limits, &options, envelope);
        let encoding = command.document.source.encoding_policy().unwrap();
        let prompt = command.document.source.prefill().unwrap();
        let complete = requirements(command.document.source.host.task_budget(limits), &options,
            &encoding, envelope, host, job, JobInputMemory::CompletePopulation,
            prompt, limits.compute.threads).unwrap();
        let retained = requirements(command.document.source.host.task_budget(limits), &options,
            &encoding, envelope, host, job, JobInputMemory::RetainedRecord,
            prompt, limits.compute.threads).unwrap();
        assert_eq!(complete.input_bytes - retained.input_bytes, 2 * job.max_snapshot_bytes);
        assert_eq!(complete.preparation_bytes, retained.preparation_bytes);
        assert_eq!(complete.output_bytes, retained.output_bytes);
        let caller = RootObjectSchema::workspace_bytes(host.document.compiler).unwrap()
            + 2 * command.document.source.admit_options(&args, limits, &options).unwrap() as u64;
        for quote in [complete, retained] {
            let required = minimum_memory(&args, limits, quote, prompt, caller).unwrap();
            assert_eq!(minimum_memory(&args, limits, quote, prompt, caller + 128).unwrap(), required + 128);
            let mut exact = limits; exact.memory_bytes = required;
            admit_memory(&args, exact, quote, prompt, caller).unwrap();
            exact.memory_bytes -= 1;
            assert_eq!(admit_memory(&args, exact, quote, prompt, caller), Err(CandidateError::Memory));
            let mut mismatch = quote; mismatch.native.kv_bytes -= 1;
            assert!(minimum_memory(&args, limits, mismatch, prompt, caller).is_err());
            let mut mismatch = quote; mismatch.team_workspace_bytes += 1;
            assert!(minimum_memory(&args, limits, mismatch, prompt, caller).is_err());
        }
    }
}

#[test]
fn typed_cancellation_survives_document_review_storage_scope_and_terminal_publication() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert_eq!(job_failure(JobError::Cancelled(cause)).cancellation, Some(cause));
        assert_eq!(host_failure(HostedJobError::Job(JobRunError::Storage(JobError::Cancelled(cause))))
            .cancellation, Some(cause));
        for depth in 0..=2 {
            let mut error = HostedError::SemanticObjectDocument(Int8SemanticObjectDocumentError::Cancelled(cause));
            for _ in 0..depth { error = HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(error)) }; }
            assert_eq!(host_failure(HostedJobError::Host(error)).cancellation, Some(cause));
        }
        let cancellation = CancellationToken::default(); cancellation.cancel(cause);
        let mut bytes = Vec::new();
        let failed = publish_report(&serde_json::json!({"status":"complete"}), &mut bytes,
            &|| Ok(Duration::from_secs(1)), &cancellation).err().unwrap();
        assert_eq!(failed.cancellation, Some(cause)); assert!(bytes.is_empty());
    }
    assert_eq!(host_failure(HostedJobError::Job(JobRunError::WorkContract)).code,
        "semantic_object_job_work_contract");
    assert_eq!(host_failure(HostedJobError::Job(JobRunError::Stopped)).cancellation, None);
}

#[test]
fn completion_metadata_omits_content_and_preserves_compact_invocation_declarations() {
    let response = serde_json::json!({"output":{"status":"complete","task":"extract-semantic-map"}});
    let mut metadata = Metadata { response: &response, protocol: job_command::PROTOCOL,
        execution: INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION, semantic_scope: SEMANTIC_OBJECT_DOCUMENT_SCOPE,
        same_model_correlated: true, calibration: "experimental_uncalibrated_diagnostic_only",
        compute_threads: None, prefill_rows: None, input_encoding: None,
        invocation_encoding_work_limits: None };
    let value = serde_json::to_value(&metadata).unwrap();
    for key in ["schema", "semantic_options", "source", "extraction", "semantic",
        "compute_threads", "prefill_rows", "input_encoding", "invocation_encoding_work_limits"] {
        assert!(value.get(key).is_none(), "{key}");
    }
    assert_eq!(value["same_model_correlated"], true);
    assert_eq!(value["semantic_scope"], SEMANTIC_OBJECT_DOCUMENT_SCOPE);
    let command = parsed("resume", &["--input-encoding", "safe-bpe-v1"]);
    let encoding = command.document.source.encoding_policy().unwrap();
    metadata.input_encoding = Some(&encoding);
    metadata.invocation_encoding_work_limits = command.encoding_work_limits().unwrap();
    metadata.compute_threads = Some(2); metadata.prefill_rows = Some(4);
    let value = serde_json::to_value(&metadata).unwrap();
    assert_eq!(value["invocation_encoding_work_limits"]["max_input_bytes"], 64 * MIB);
    let mut output = Vec::new();
    publish_report(&metadata, &mut output, &|| Ok(Duration::from_secs(1)),
        &CancellationToken::default()).unwrap();
    assert_eq!(output.iter().filter(|&&byte| byte == b'\n').count(), 1);
    struct FlushFailure(Vec<u8>);
    impl Write for FlushFailure {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { self.0.extend_from_slice(bytes); Ok(bytes.len()) }
        fn flush(&mut self) -> io::Result<()> { Err(io::Error::other("private flush detail")) }
    }
    let mut failed = FlushFailure(Vec::new());
    assert!(publish_report(&metadata, &mut failed, &|| Ok(Duration::from_secs(1)),
        &CancellationToken::default()).is_err());
    assert_eq!(failed.0, output);
}

