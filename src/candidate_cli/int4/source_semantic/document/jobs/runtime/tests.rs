//! Pure pre-model admission, retained-input memory, typed cancellation and
//! metadata publication. No native or journal execution is manufactured.
use super::*;
use super::super::tests::{command, fixture, lifetime, NoRead, NoWrite};
use crate::{
    batch::{BatchFault, source::grouped_int4::document::semantic::Int4SemanticSourceDocumentError},
    hosted::{Int4HostError, RunStop},
    jobs::{JobId, JobProgress},
};

fn fixed(command: &JobCommand, args: &Int4Args, mapping: source_map::MapLimits,
    options: Int4SourceSemanticOptions, task: Int4SourceDocumentTask) -> PopulationPolicy {
    PopulationPolicy { limits: mapping, review: command.args.document.review_limits(args, mapping.common, &options).unwrap(),
        task: PopulationTask::Fixed(task), budget: command.args.document.document.source.budget(args, mapping.common),
        planning: command.args.document.document.planning(args),
        encoding: mapping.encoding.map_or(UntrustedEncoding::ByteFallback, source_map::encoding::EncodingLimits::policy),
        encoding_limits: mapping.encoding.map(|settings| settings.complete), options }
}
fn caller(common: Int4Limits) -> u64 {
    common.preparation_bytes + job_cli::LIMIT_BYTES as u64 * 4
        + job_cli::REPORT_BYTES as u64 * 2 + IO_BUFFER_BYTES as u64 * 2
}

#[test]
fn runtime_rechecks_private_io_admission_before_initializing_the_process() {
    let (mut command, args) = command(false, "start", false, &[]);
    let admitted = command.args.validate(&args).unwrap();
    command.args.storage.max_stream_mib = 0;
    let failure = execute(command.mode, args, command.args, admitted, NoRead, &mut NoWrite).unwrap_err();
    assert_eq!(failure.code, "semantic_source_document_job_storage_options");
    assert_eq!(failure.exit, ErrorCode::Usage);
}

#[test]
fn complete_and_retained_populations_share_the_same_native_review_and_team_frontier() {
    for mode in [0, 4] { for compact in [false, true] { for threads in [1, 4] {
        let (command, args, mapping, options, task) = fixture(mode, threads, compact);
        let job = lifetime(&args, mapping, &options);
        let limits = command.args.lifetime_limits(&args, mapping, &task, &options, job).unwrap();
        let fixed = fixed(&command, &args, mapping, options, task);
        let time = Duration::from_secs(19);
        let complete = requirements(&args, &command.args, &fixed, limits, job, time).unwrap();
        let host = host_limits(&args, limits, time);
        assert_eq!(host.native.run.max_elapsed, time);
        assert_eq!(host.native.run.max_checkpoints, args.max_checkpoints);
        assert_eq!(complete.native, mapping.common.native);
        assert_eq!(complete.team_workspace_bytes, mapping.common.compute.workspace_bytes);
        assert!(complete.input_bytes > complete.preparation_bytes);
        let common = mapping.common;
        let loading = common.source_preparation_bytes + common.load.scratch_payload_bytes;
        let execution = complete.total_bytes().unwrap();
        let admitted = admit_memory(&args, limits, complete, caller(common)).unwrap();
        assert_eq!(admitted.document.common.minimum_memory_bytes,
            caller(common) + common.load.weight_payload_bytes + ALLOCATOR_BYTES
                + loading.max(execution) + CLEANUP_BYTES);
        let mut saving_args = args.clone();
        saving_args.save_snapshot = Some(PathBuf::from("private-new.snapshot"));
        let saving = admit_memory(&saving_args, limits, complete, caller(common)).unwrap();
        assert_eq!(saving.document.common.minimum_memory_bytes,
            caller(common) + common.load.weight_payload_bytes + ALLOCATOR_BYTES
                + loading.max(common.snapshot_need.scratch_bytes).max(execution) + CLEANUP_BYTES);
        let mut exact = limits;
        exact.document.common.memory_bytes = admitted.document.common.minimum_memory_bytes;
        assert!(admit_memory(&args, exact, complete, caller(common)).is_ok());
        exact.document.common.memory_bytes -= 1;
        assert_eq!(admit_memory(&args, exact, complete, caller(common)).unwrap_err().exit,
            ErrorCode::AdmissionOrResourceLimit);
        for mismatch in 0..2 {
            let mut wrong = complete;
            if mismatch == 0 { wrong.native.kv_bytes += 1; } else { wrong.team_workspace_bytes += 1; }
            assert_eq!(admit_memory(&args, limits, wrong, caller(common)).unwrap_err().exit,
                ErrorCode::ArtifactIntegrityOrFormatOrVersion);
        }
        let (retained, _) = self::command(mode >= 3, "resume", false,
            &["--use-retained-input", "--max-retained-input-mib", "32"]);
        let replay = requirements(&args, &retained.args, &fixed, limits, job, time).unwrap();
        assert_eq!(complete.input_bytes - replay.input_bytes, 2 * job.max_snapshot_bytes);
        assert_eq!(complete.total_bytes().unwrap() - replay.total_bytes().unwrap(), 2 * job.max_snapshot_bytes);
        assert_eq!(complete.preparation_bytes, replay.preparation_bytes);
        assert_eq!(complete.native, replay.native);
        assert_eq!(complete.workspace_bytes, replay.workspace_bytes);
        assert_eq!(complete.output_reservation_bytes, replay.output_reservation_bytes);
        assert_eq!(complete.team_workspace_bytes, replay.team_workspace_bytes);
    } } }
}

#[test]
fn durable_and_native_wrappers_preserve_every_original_cancellation_cause() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for error in [
            HostedJobError::Job(JobRunError::Storage(JobError::Cancelled(cause))),
            HostedJobError::Job(JobRunError::Processor(BatchFault::cancelled(cause))),
            HostedJobError::Host(HostedError::Stopped { stop: RunStop { kind: cause,
                runtime_reason: None, runtime_checkpoint_error: None }, task_error: None }),
            HostedJobError::Host(HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::Cancelled(cause)))),
            HostedJobError::Host(HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(HostedError::Int4(Int4HostError::SemanticSourceDocument(
                    Int4SemanticSourceDocumentError::Cancelled(cause))))),
            }),
        ] {
            let failure = execution_failure(error);
            assert_eq!(failure.cancellation, Some(cause));
            assert_eq!(failure.exit, job_failure(JobError::Cancelled(cause)).exit);
        }
        let token = CancellationToken::default(); token.cancel(cause);
        let failure = publish_report(&true, &mut NoWrite,
            &|| Err(document_runtime::cancelled(Deadline)), &token).unwrap_err();
        assert_eq!(failure.cancellation, Some(cause));
    }
    for cause in [FailFast, LinkedExit] {
        let failure = host_error(HostedError::Stopped {
            stop: RunStop { kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::WorkBudget)))),
        });
        assert_eq!(failure.exit, ErrorCode::BudgetOrTimeout);
        assert_eq!(failure.cancellation, Some(cause));
    }
}

#[test]
fn completion_is_bounded_metadata_without_original_source_question_or_results() {
    let (_, args, mapping, options, _) = fixture(4, 1, true);
    let limits = lifetime(&args, mapping, &options);
    let id = JobId([0x12; 16]);
    let progress = JobProgress { job_id: id, items: 2, committed: 2, attempts: 3,
        reserved_work: limits.max_work, spool_bytes: 1024, materialized: true };
    let report = progress_report(progress, id, limits, true,
        RunMode::Resume { discard_uncommitted: true }, "answer-semantic-map").unwrap();
    let content = "ab".repeat(32); let source = "cd".repeat(32);
    let policy = mapping.encoding.unwrap();
    let encoding = policy.policy();
    let response = Response {
        protocol: "fnlp-candidate-int4-semantic-source-document-job-v1", schema_version: 1,
        scope: "real-source-current-candidate-int4", evidence: "non_authoritative", task: "answer-semantic-map",
        execution: INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION, semantic_scope: SEMANTIC_SOURCE_DOCUMENT_SCOPE,
        same_model_correlated: true, calibration: SOURCE_SEMANTIC_CALIBRATION,
        model_id: "Nanbeige4.2-3B", source_revision: "fixture-public-revision",
        source_root_sha256: &source, model_content_sha256: &content, candidate_format: INT4_SOURCE_FORMAT,
        quant_recipe: "fixture-grouped-int4", group_width: args.group_width,
        integer_kernel: mapping.common.kernel.kind().id(), snapshot: None,
        compute_schedule: None, input_encoding: Some(&encoding), document_encoding_limits: Some(policy.complete),
        population_encoding_limits: Some(policy.complete), output: &report,
    };
    let mut bytes = Vec::new();
    publish_report(&response, &mut bytes, &|| Ok(Duration::from_secs(1)), &CancellationToken::default()).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["execution"], INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION);
    assert_eq!(value["same_model_correlated"], true);
    assert_eq!(value["output"]["task"], "answer-semantic-map");
    assert_eq!(value["output"]["operation"], "resume");
    assert_eq!(value["output"]["committed"], 2);
    assert_eq!(value["output"]["attempts"], 3);
    assert_eq!(value["output"]["reserved_work"], serde_json::to_value(limits.max_work).unwrap());
    assert!(value.get("source").is_none() && value.get("question").is_none() && value.get("results").is_none());
    assert!(!String::from_utf8(bytes).unwrap().contains("PRIVATE_FIXED_QUESTION"));
}
