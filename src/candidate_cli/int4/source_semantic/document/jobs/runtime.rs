//! Admit the exact retained source/review job before private population IO.
use super::*;
use super::super::{population::{PopulationPolicy, PopulationPlanner}, runtime as document_runtime};
use std::time::{Duration, Instant};
use crate::{
    MemoryClass, NlpEngine,
    batch::source::grouped_int4::document::semantic::{INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION,
        SEMANTIC_SOURCE_DOCUMENT_SCOPE},
    candidate_cli::runtime::owned_jobs::{host_failure as owned_failure, job_failure, open_mode, progress_report},
    hosted::{CancellationToken, HostedError, Int4SemanticSourceDocumentJobRequirements, NativeLimits, RunLimits,
        int4_semantic_source_document_job_requirements,
        corpus::jobs::{HostedJobError, JobHostLimits, SourceJobRequest}},
    jobs::{JobError, JobSecret, runner::{JobRunError,
        source::grouped_int4::semantic::document::Int4SemanticSourceDocumentJobPlanner}},
    native_engine::{generation::grouped_int4::INT4_SOURCE_FORMAT,
        strict_int4::weights::snapshot::INT4_SNAPSHOT_VERSION},
    tasks::source_planning::grouped_int4::semantic::SOURCE_SEMANTIC_CALIBRATION,
    tokenizer::untrusted::SafeBpeWorkLimits,
};

pub(super) fn execute<R: Read + Send + 'static>(mode: RunMode, args: Int4Args,
    job: JobArgs, _admitted: source_map::MapLimits, input: R, output: &mut impl Write) -> Result<(), Failure> {
    let started = Instant::now();
    job.storage.input_retention.validate(mode, &args.input).map_err(storage_failure)?;
    let admitted = job.validate(&args)?;
    let initial = admitted.common;
    let deadline = Duration::from_secs(args.timeout_seconds);
    let remaining = || deadline.checked_sub(started.elapsed()).filter(|time| !time.is_zero())
        .ok_or_else(|| document_runtime::cancelled(DecodeCancellationKind::Deadline));
    let engine = NlpEngine::builder().resource_config(compute::resource_config(initial))
        .build().map_err(|_| CandidateError::Runtime)?;
    let lease = engine.resources().acquire_lease();
    let caller_bytes = sum(&[initial.preparation_bytes, job_cli::LIMIT_BYTES as u64 * 4,
        job_cli::REPORT_BYTES as u64 * 2, IO_BUFFER_BYTES as u64 * 2])?;
    let _preparation = lease.reserve(MemoryClass::JobBuffers, caller_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    let fixed = PopulationPolicy::read(&args, &job.document, PopulationQuestionArgs::default(), admitted, &remaining)?;
    let lifetime = job_cli::parse_limits(&document_runtime::read_local(&job.storage.limits_file,
        job_cli::LIMIT_BYTES, &remaining)?).map_err(storage_failure)?;
    let PopulationTask::Fixed(task) = &fixed.task else { return Err(CandidateError::Arguments.into()); };
    let limits = job.lifetime_limits(&args, fixed.limits, task, &fixed.options, lifetime)?;
    let quote = requirements(&args, &job, &fixed, limits, lifetime, remaining()?)?;
    let limits = admit_memory(&args, limits, quote, caller_bytes)?;
    let common = limits.document.common;
    // Bounded fixed policies and the actual shared question already exist.
    // No key, original/retained population, source or snapshot was acquired
    // before the complete execution peak passed admission.
    let key = JobSecret::read(&job.storage.key_file).map_err(|error| storage_failure(job_failure(error)))?;
    remaining()?;
    let cancellation = CancellationToken::default();
    let model = crate::candidate_cli::int4::runtime::load_model_with_failure(&engine, &args, common,
        remaining()?, cancellation.clone(), host_error)?;
    let (planner, vocabulary) = fixed.into_planner(&model, limits.source, limits.work, None)?;
    let PopulationPlanner::Fixed(planner) = planner else { return Err(CandidateError::Identity.into()); };
    let source = planner.factory();
    let actual = int4_semantic_source_document_job_requirements(source.group_width(), source.task(),
        source.task_budget(), source.planning_limits(), source.document_limits(), source.run_limits(),
        planner.options(), planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), host_limits(&args, limits, remaining()?), lifetime,
        job.storage.input_retention.input_memory().map_err(storage_failure)?, limits.document.reduction_reserve_bytes,
        (common.compute.threads > 1).then_some(common.compute.threads)).map_err(execution_failure)?;
    if actual != quote { return Err(CandidateError::Identity.into()); }
    let encoding = planner.document_encoding().clone();
    let document_encoding_limits = planner.encoding_work_limits();
    let population_encoding_limits = planner.limits().max_encoding_work;
    let factory = Int4SemanticSourceDocumentJobPlanner::new(planner, lifetime).map_err(document_runtime::source_error)?;
    let mut snapshot = common.snapshot_pin.map(|_| SnapshotRecord::new("loaded", common.snapshot_need));
    if let Some(path) = &args.save_snapshot {
        let pin = engine.save_int4_snapshot(&model, path.clone(), common.snapshot_budget(false)?,
            RunLimits { max_elapsed: remaining()?, max_checkpoints: args.snapshot_checkpoints,
                cleanup_reserve_bytes: CLEANUP_BYTES }, cancellation.clone()).map_err(host_error)?;
        if pin != model.model_identity().snapshot_pin() { return Err(CandidateError::Identity.into()); }
        snapshot = Some(SnapshotRecord::new("saved", common.snapshot_need));
    }
    remaining()?;
    let reader = job_cli::population_reader(mode, job.storage.input_retention,
        &args.input, input, IO_BUFFER_BYTES).map_err(storage_failure)?;
    let host = host_limits(&args, limits, remaining()?);
    let job_id = job.storage.job_id;
    let materialize = job.storage.materialize;
    let task = task_name(job.document.document.kind);
    let request = SourceJobRequest { root: job.storage.job_dir, key, job_id, limits: lifetime,
        mode: open_mode(mode, job.storage.input_retention).map_err(storage_failure)?, materialize };
    let progress = if common.compute.threads > 1 {
        engine.job_int4_semantic_source_documents_with_threads(&model, factory, vocabulary, request, host,
            limits.document.reduction_reserve_bytes, common.kernel, common.compute.threads,
            reader, cancellation.clone())
    } else {
        engine.job_int4_semantic_source_documents(&model, factory, vocabulary, request, host,
            limits.document.reduction_reserve_bytes, common.kernel, reader, cancellation.clone())
    }.map_err(execution_failure)?;
    if let Some(cause) = cancellation.cause() { return Err(document_runtime::cancelled(cause)); }
    remaining()?;
    let report = progress_report(progress, job_id, lifetime, materialize, mode, task).map_err(storage_failure)?;
    let identity = model.model_identity();
    let content: String = identity.content_sha256().iter().map(|byte| format!("{byte:02x}")).collect();
    let recipe = format!("{}:group={}", identity.matrix_recipe(), identity.group_width());
    let response = Response {
        protocol: "fnlp-candidate-int4-semantic-source-document-job-v1", schema_version: 1,
        scope: "real-source-current-candidate-int4", evidence: "non_authoritative", task,
        execution: INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION, semantic_scope: SEMANTIC_SOURCE_DOCUMENT_SCOPE,
        same_model_correlated: true, calibration: SOURCE_SEMANTIC_CALIBRATION,
        model_id: "Nanbeige4.2-3B", source_revision: identity.revision(),
        source_root_sha256: identity.source_root_sha256(), model_content_sha256: &content,
        candidate_format: INT4_SOURCE_FORMAT, quant_recipe: &recipe, group_width: identity.group_width(),
        integer_kernel: common.kernel.kind().id(), snapshot,
        compute_schedule: compute::Schedule::for_threads(common.compute.threads),
        input_encoding: input_encoding::reported_policy(&encoding), document_encoding_limits,
        population_encoding_limits, output: &report,
    };
    publish_report(&response, output, &remaining, &cancellation)
}

fn task_name(kind: Kind) -> &'static str {
    if kind == Kind::Answer { "answer-semantic-map" } else { "summarize-semantic-map" }
}
fn host_limits(args: &Int4Args, limits: JobExecutionLimits, remaining: Duration) -> JobHostLimits {
    JobHostLimits { native: NativeLimits { context_tokens: args.context_tokens,
        allocator_reserve_bytes: ALLOCATOR_BYTES, run: RunLimits { max_elapsed: remaining,
            max_checkpoints: args.max_checkpoints, cleanup_reserve_bytes: CLEANUP_BYTES } },
        transport: limits.transport, preparation_reserve_bytes: limits.document.common.preparation_bytes,
        io_reserve_bytes: limits.io_reserve_bytes, journal_reserve_bytes: limits.journal_reserve_bytes,
        serialization_reserve_bytes: limits.serialization_reserve_bytes }
}
fn requirements(args: &Int4Args, command: &JobArgs, fixed: &PopulationPolicy, limits: JobExecutionLimits,
    job: JobLimits, remaining: Duration) -> Result<Int4SemanticSourceDocumentJobRequirements, Failure> {
    let PopulationTask::Fixed(task) = &fixed.task else { return Err(CandidateError::Arguments.into()); };
    int4_semantic_source_document_job_requirements(args.group_width, task, fixed.budget,
        fixed.planning, fixed.limits.mapping, limits.source, &fixed.options, judge_limits(&fixed.options),
        fixed.review, &fixed.encoding, fixed.encoding_limits, limits.work, host_limits(args, limits, remaining), job,
        command.storage.input_retention.input_memory().map_err(storage_failure)?, fixed.limits.reduction_reserve_bytes,
        (limits.document.common.compute.threads > 1).then_some(limits.document.common.compute.threads))
        .map_err(execution_failure)
}
fn admit_memory(args: &Int4Args, mut limits: JobExecutionLimits,
    quote: Int4SemanticSourceDocumentJobRequirements, caller_bytes: u64) -> Result<JobExecutionLimits, Failure> {
    let mut common = limits.document.common;
    if quote.native != common.native || quote.team_workspace_bytes != common.compute.workspace_bytes {
        return Err(CandidateError::Identity.into());
    }
    let loading = if common.snapshot_pin.is_some() { common.snapshot_need.scratch_bytes }
        else { sum(&[common.source_preparation_bytes, common.load.scratch_payload_bytes])? };
    let saving = if args.save_snapshot.is_some() { common.snapshot_need.scratch_bytes } else { 0 };
    common.minimum_memory_bytes = sum(&[caller_bytes, common.load.weight_payload_bytes, ALLOCATOR_BYTES,
        loading.max(saving).max(quote.total_bytes().map_err(host_error)?), CLEANUP_BYTES])?;
    if common.minimum_memory_bytes > common.memory_bytes { return Err(CandidateError::Memory.into()); }
    limits.document.common = common;
    Ok(limits)
}
fn host_error(error: HostedError) -> Failure { execution_failure(HostedJobError::Host(error)) }
fn execution_failure(error: HostedJobError) -> Failure {
    match error {
        HostedJobError::Job(JobRunError::Storage(JobError::Cancelled(cause))) => document_runtime::cancelled(cause),
        HostedJobError::Job(JobRunError::Processor(fault)) => {
            if let Some(cause) = fault.cancellation { return document_runtime::cancelled(cause); }
            storage_failure(owned_failure(HostedJobError::Job(JobRunError::Processor(fault))))
        }
        HostedJobError::Host(error) => document_runtime::host_error(error),
        other => storage_failure(owned_failure(other)),
    }
}
fn publish_report<T: Serialize>(response: &T, output: &mut impl Write,
    remaining: &impl Fn() -> Result<Duration, Failure>, cancellation: &CancellationToken)
    -> Result<(), Failure> {
    publish_checked(response, job_cli::REPORT_BYTES, output, &|| {
        if cancellation.cause().is_some() { return Err(CandidateError::Execution); }
        remaining().map(|_| ()).map_err(|_| CandidateError::Timeout)
    }).map_err(|error| match (error, cancellation.cause()) {
        (_, Some(cause)) => document_runtime::cancelled(cause),
        (CandidateError::Timeout, None) => document_runtime::cancelled(DecodeCancellationKind::Deadline),
        (error, None) => error.into(),
    })
}
#[derive(Serialize)]
struct SnapshotRecord { operation: &'static str, format: &'static str, file_bytes: u64 }
impl SnapshotRecord {
    fn new(operation: &'static str, need: Int4SnapshotRequirements) -> Self {
        Self { operation, format: INT4_SNAPSHOT_VERSION, file_bytes: need.file_bytes }
    }
}
#[derive(Serialize)]
struct Response<'a, T: Serialize> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str, task: &'static str,
    execution: &'static str, semantic_scope: &'static str, same_model_correlated: bool, calibration: &'static str,
    model_id: &'static str, source_revision: &'a str, source_root_sha256: &'a str, model_content_sha256: &'a str,
    candidate_format: &'static str, quant_recipe: &'a str, group_width: usize, integer_kernel: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")] snapshot: Option<SnapshotRecord>,
    #[serde(skip_serializing_if = "Option::is_none")] compute_schedule: Option<compute::Schedule>,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] document_encoding_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")] population_encoding_limits: Option<SafeBpeWorkLimits>,
    output: &'a T,
}

#[cfg(test)] mod tests;
