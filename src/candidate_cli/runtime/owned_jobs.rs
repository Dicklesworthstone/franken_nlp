//! Explicit candidate job execution; stored data never becomes stdout content.
use super::*;
pub(in crate::candidate_cli) mod scored;
pub(in crate::candidate_cli) mod generation;
pub(in crate::candidate_cli) mod question_document;
pub(in crate::candidate_cli) mod summary_document;
mod document;
mod source_document;
use std::sync::Arc;
use super::source_tasks::{Session, source_identity};
use crate::jobs::runner::extract::document::Int8DocumentExtractionJobPlanner;
use crate::jobs::runner::source::document::Int8SourceDocumentJobPlanner;
use crate::{
    candidate_cli::{jobs::{self as command, Defaults, Failure, JobArgs, RunMode}, extract as schema_cli,
        batch::document::RootObjectSelection},
    batch::{BatchCode, extract::quantized::Int8ExtractionBatchLimits, source::quantized as source_batch},
    hosted::{HostedError, corpus::{SourceCorpusConfig, jobs::{HostedJobError, JobHostLimits,
        JobOpenMode, SourceJobRequest}}},
    jobs::{JobError, JobId, JobInputMemory, JobLimits, JobProgress, JobSecret, JobWork, TailPolicy,
        population::PopulationReadLimits, runner::{JobRunError, extract::Int8ExtractionJobPlanner}},
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
    tasks::{extract::ExtractionVocabulary, source_planning::SourceTaskPlanner},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

const IO_BYTES: usize = 64 * 1024;
// This is an owned factory, never a result/recipe deserialized from input.
enum PreparedJob {
    Source { planner: Arc<SourceTaskPlanner>, config: SourceCorpusConfig },
    Extract(Int8ExtractionJobPlanner),
    Document { planner: Int8DocumentExtractionJobPlanner, reduction_reserve_bytes: u64 },
    SourceDocument { planner: Int8SourceDocumentJobPlanner, reduction_reserve_bytes: u64 },
}
/// Report the authenticated factory's actual semantics after execution, never
/// infer object mode from a requested flag or inspect private stored results.
fn root_object_selection(prepared: &PreparedJob) -> Option<RootObjectSelection> {
    match prepared {
        PreparedJob::Document { planner, .. } => planner.root_object_reconciliation().map(RootObjectSelection::new),
        _ => None,
    }
}
fn prepare(args: &JobArgs, facts: &ArtifactIdentity, ceiling: TaskBudget, defaults: Defaults,
    native: Int8ExtractionBatchLimits, control: &mut impl DecodeStepControl)
    -> Result<(PreparedJob, Arc<ExtractionVocabulary>), Failure> {
    if args.document_config.is_some() { return Err(Failure::usage("document_job_configuration_missing")); }
    if args.source_document_config.is_some() { return Err(Failure::usage("source_document_job_configuration_missing")); }
    checkpoint(control)?;
    let (_, limits) = args.validate()?;
    let encoding = args.encoding_policy(limits)?;
    let encoding_work_limits = args.encoding_work_limits()?;
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END)
        .map(|e| e.id).ok_or(CandidateError::Identity)?;
    let prepared = match defaults {
        Defaults::Source(defaults) => {
            if args.task == "extract" { return Err(Failure::usage("job_task_defaults")); }
            let planner = SourceTaskPlanner::pinned(controls, eos).map_err(|_| CandidateError::Planning)?;
            let planner = match encoding_work_limits {
                Some(total) => planner.with_map_document_encoding(encoding.clone(), total)
                    .map_err(|_| CandidateError::Planning)?,
                None => planner,
            };
            let identity = source_identity(facts, &planner, args.task_kind()?)?;
            source_batch::check_configuration(&planner, &identity, ceiling, args.host.planning(), defaults.as_ref())
                .map_err(|_| CandidateError::Planning)?;
            PreparedJob::Source { planner: Arc::new(planner), config: SourceCorpusConfig {
                identity, task_ceiling: ceiling, planning: args.host.planning(), defaults, native_work: native } }
        }
        Defaults::Extract(defaults) => {
            if args.task != "extract" { return Err(Failure::usage("job_task_defaults")); }
            let mut identity = candidate_identity(facts)?; identity.task_spec = "extract-v1".to_owned();
            PreparedJob::Extract(Int8ExtractionJobPlanner::pinned(controls, eos, identity, ceiling,
                schema_cli::compiler(&args.host), args.host.planning().source, defaults, native)
                .and_then(|planner| planner.with_document_encoding(encoding.clone(), encoding_work_limits))
                .map_err(|_| CandidateError::Planning)?)
        }
    };
    check_encoding_quote(&prepared, &encoding, encoding_work_limits, args.encoding_workspace_bytes(limits)?)?;
    checkpoint(control)?;
    let vocabulary = Arc::new(ExtractionVocabulary::pinned(controls).map_err(|_| CandidateError::Planning)?);
    checkpoint(control)?;
    Ok((prepared, vocabulary))
}
fn check_encoding_quote(prepared: &PreparedJob, encoding: &UntrustedEncoding,
    total: Option<SafeBpeWorkLimits>, expected: u64) -> Result<(), Failure> {
    let (actual_policy, actual_total, workspace) = match prepared {
        PreparedJob::Source { planner, .. } => (planner.document_encoding(),
            planner.map_document_encoding_limits(), planner.map_document_encoding_workspace_bytes()
                .map_err(|_| CandidateError::Planning)?),
        PreparedJob::Extract(planner) => (planner.document_encoding(), planner.encoding_work_limits(),
            planner.encoding_workspace_bytes().map_err(|_| CandidateError::Planning)?),
        PreparedJob::SourceDocument { planner, .. } => (planner.document_encoding(), planner.encoding_work_limits(),
            planner.encoding_workspace_bytes().map_err(|_| CandidateError::Planning)?),
        PreparedJob::Document { planner, .. } => (planner.document_encoding(), planner.encoding_work_limits(),
            planner.encoding_workspace_bytes().map_err(|_| CandidateError::Planning)?),
    };
    if actual_policy != encoding || actual_total != total || workspace != expected {
        return Err(Failure::usage("job_encoding_quote_mismatch"));
    }
    Ok(())
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), Failure> {
    match control.prefill_checkpoint(0) { Some(c) => Err(cancelled(c)), None => Ok(()) }
}
fn read_config(session: &Session, path: &std::path::Path, cap: usize) -> Result<String, Failure> {
    session.remaining()?;
    // Existing bounded regular-file primitive, not a second stdin reader.
    let mut file = crate::local_io::open_document(path).map_err(|_| CandidateError::Input)?;
    let text = read_input(&mut file, cap)?;
    session.remaining()?; Ok(text)
}
fn host_limits(args: &JobArgs, common: &CandidateArgs, limits: Limits, session: &Session)
    -> Result<JobHostLimits, Failure> {
    Ok(JobHostLimits { native: session.native(common)?,
        transport: PopulationReadLimits { max_stream_bytes: args.max_stream_mib.checked_mul(MIB)
            .ok_or_else(|| Failure::usage("job_transport"))?, max_lines: args.max_input_lines },
        preparation_reserve_bytes: limits.preparation_bytes, io_reserve_bytes: (IO_BYTES * 2) as u64,
        journal_reserve_bytes: args.journal_memory_mib.checked_mul(MIB).ok_or_else(|| Failure::usage("job_memory"))?,
        serialization_reserve_bytes: args.serialization_memory_mib.checked_mul(MIB).ok_or_else(|| Failure::usage("job_memory"))? })
}
fn preflight_memory(host: JobHostLimits, job: JobLimits, limits: Limits, input: JobInputMemory,
    task_workspace_bytes: u64, native_bytes: u64) -> Result<(), Failure> {
    let buffers = host.required_buffer_bytes_for_input(job, input).map_err(host_failure)?;
    let minimum = buffers.checked_add(task_workspace_bytes).and_then(|bytes| bytes.checked_add(native_bytes))
        .ok_or_else(|| Failure::usage("job_memory_arithmetic"))?;
    if minimum > limits.memory_bytes {
        return Err(Failure { exit: ErrorCode::AdmissionOrResourceLimit, code: "job_population_memory" });
    }
    Ok(())
}
pub(in crate::candidate_cli) fn open_mode(mode: RunMode, retention: command::InputRetentionArgs)
    -> Result<JobOpenMode, Failure> {
    retention.validate(mode, std::path::Path::new("-"))?;
    let retained = retention.limits()?;
    Ok(match (mode, retained) {
        (RunMode::Start, Some(retention)) => JobOpenMode::CreateRetainingInputs(retention),
        (RunMode::Start, None) => JobOpenMode::Create,
        (RunMode::Resume { discard_uncommitted }, retained) => {
            let tail = if discard_uncommitted { TailPolicy::DiscardUncommitted } else { TailPolicy::Refuse };
            match retained { Some(retention) => JobOpenMode::ResumeRetained { tail, retention },
                None => JobOpenMode::Resume(tail) }
        }
    })
}

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static>(mode: RunMode, args: JobArgs,
    common: CandidateArgs, limits: Limits, input: R, output: &mut impl Write) -> Result<(), Failure> {
    args.input_retention.validate(mode, &args.input)?;
    let encoding = args.encoding_policy(limits)?;
    let encoding_work_limits = args.encoding_work_limits()?;
    let encoding_workspace_bytes = args.encoding_workspace_bytes(limits)?;
    // Declared first: preparation/input/factory/result storage drops BEFORE its
    // charge. No key/config/model IO occurs before this preparation admission.
    let prefill = args.prefill.limits()?;
    if common.compute != args.compute || limits.compute != args.compute.admit_prefill(prefill)? {
        return Err(Failure::usage("job_schedule_admission"));
    }
    let session = Session::new_with_prefill(&common, limits, prefill)?;
    let lifetime = command::parse_limits(&read_config(&session, &args.limits_file, command::LIMIT_BYTES)?)?;
    let native = command::native_limits(&args, lifetime)?;
    let raw_source_document = args.source_document_config.as_ref()
        .map(|path| read_config(&session, path, command::source_document::CONFIG_BYTES)).transpose()?;
    let entity_reduction = raw_source_document.as_deref().map(command::source_document::preflight_entity_workspace)
        .transpose()?.unwrap_or(false);
    let full_native_memory = entity_reduction || prefill.is_some() || limits.compute.threads > 1
        || args.document_config.is_some() && (!args.encoding.is_default() || args.reconciliation.requested());
    // One record owns the output guard. Lifetime work can span millions of
    // records and is not a concurrent memory requirement.
    let native_bytes = |result_bytes: u64, output_tokens: u64| -> Result<u64, Failure> {
        if !full_native_memory {
            return limits.weight_bytes.checked_add(limits.preparation_bytes)
                .ok_or_else(|| Failure::usage("job_memory_arithmetic"));
        }
        let requirement = Int8MemoryRequirement::for_context(common.context_tokens)
            .map_err(|_| Failure::usage("job_native_memory"))?;
        // Host buffers already include the transferred preparation owner.
        // request_peak_bytes includes the separate caller preparation charge.
        let peak = compute::request_peak_bytes(limits, requirement, result_bytes,
            output_tokens, 0, 0)?;
        peak.checked_add(prefill.map_or(0, |p| p.max_extra_scratch_bytes))
            .ok_or_else(|| Failure::usage("job_memory_arithmetic"))
    };
    let early_host = host_limits(&args, &common, limits, &session)?;
    let input_memory = args.input_retention.input_memory()?;
    preflight_memory(early_host, lifetime, limits, input_memory, encoding_workspace_bytes,
        native_bytes(args.host.max_result_bytes as u64, args.host.max_new_tokens as u64)?)?;
    let key = JobSecret::read(&args.key_file).map_err(job_failure)?;
    session.remaining()?;
    let defaults = args.defaults.as_ref().map(|path| read_config(&session, path, command::DEFAULT_BYTES)).transpose()?;
    let schema = args.schema.as_ref().map(|path| read_config(&session, path, schema_cli::SCHEMA_BYTES)).transpose()?;
    let raw_document = args.document_config.as_ref()
        .map(|path| read_config(&session, path, command::document::DOCUMENT_BYTES)).transpose()?;
    let ceiling = args.host.task_budget(limits);
    let defaults = command::load_defaults(&args, ceiling, defaults.as_deref(), schema)?;
    let facts = session.facts(&common)?;
    let (prepared, vocabulary) = match (raw_document.as_deref(), raw_source_document.as_deref()) {
        (Some(text), None) => document::prepare(&args, &facts, ceiling, defaults, text, lifetime, limits, &mut session.control())?,
        (None, Some(text)) => source_document::prepare(&args, &facts, defaults, text, lifetime, limits, &mut session.control())?,
        (None, None) => prepare(&args, &facts, ceiling, defaults, native, &mut session.control())?,
        (Some(_), Some(_)) => return Err(Failure::usage("source_document_job_options")),
    };
    check_encoding_quote(&prepared, &encoding, encoding_work_limits, encoding_workspace_bytes)?;
    let root_object_reconciliation = root_object_selection(&prepared);
    if full_native_memory {
        use crate::hosted::corpus::jobs::{extraction_document_job_workspace, source_document_job_workspace};
        let document = match &prepared {
            PreparedJob::Document { planner, reduction_reserve_bytes } => Some((
                extraction_document_job_workspace(planner, *reduction_reserve_bytes),
                planner.document_limits().mapping.chunks.max_chunks,
                planner.document_limits().mapping.reduction.max_result_bytes as u64)),
            PreparedJob::SourceDocument { planner, reduction_reserve_bytes } => Some((
                source_document_job_workspace(planner, *reduction_reserve_bytes),
                planner.document_limits().chunks.max_chunks,
                planner.reduction_policy().map_or(planner.document_limits().reduction.max_result_bytes as u64,
                    |policy| policy.max_result_bytes()))),
            _ => None,
        };
        if let Some((workspace, chunks, result_bytes)) = document {
            let tokens = (chunks as u64).checked_mul(args.host.max_new_tokens as u64)
                .ok_or_else(|| Failure::usage("job_memory_arithmetic"))?;
            // Both document workspace quotes already include compact encoding.
            preflight_memory(early_host, lifetime, limits, input_memory,
                workspace.map_err(|error| host_failure(error.into()))?,
                native_bytes(result_bytes, tokens)?)?;
        }
    }
    // Only owned IO crosses the worker boundary; retained replay supplies no
    // external population reader and is restored by the locked job owner.
    let reader = command::population_reader(mode, args.input_retention, &args.input, input, IO_BYTES)?;
    let cancellation = CancellationToken::default();
    let model = session.load(&common, limits, &facts, cancellation.clone())?;
    let host = host_limits(&args, &common, limits, &session)?;
    let job_id = args.job_id; let materialize = args.materialize;
    let request = SourceJobRequest { root: args.job_dir, key, job_id, limits: lifetime,
        mode: open_mode(mode, args.input_retention)?, materialize };
    // The host either ingests the supplied population or authenticates retained
    // inputs under one job lock. Exact typed-population/recipe binding precedes
    // repair and native forwards. Committed results are skipped by JobRunner.
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let progress = match prepared {
        PreparedJob::Source { planner, config } => session.engine.job_int8_source_scheduled(&model, planner,
            vocabulary, config, request, host, prefill, team, reader, cancellation.clone()),
        PreparedJob::Extract(planner) => session.engine.job_int8_extract_scheduled(&model, planner,
            vocabulary, request, host, prefill, team, reader, cancellation.clone()),
        PreparedJob::Document { planner, reduction_reserve_bytes } => session.engine.job_int8_extract_document_scheduled(
            &model, planner, vocabulary, request, host, reduction_reserve_bytes, prefill, team, reader, cancellation.clone()),
        PreparedJob::SourceDocument { planner, reduction_reserve_bytes } => session.engine.job_int8_source_document_scheduled(
            &model, planner, vocabulary, request, host, reduction_reserve_bytes, prefill, team, reader, cancellation.clone()),
    }.map_err(host_failure)?;
    if let Some(cause) = cancellation.cause() { return Err(job_failure(JobError::Cancelled(cause))); }
    session.remaining()?;
    let report = progress_report(progress, job_id, lifetime, materialize, mode, &args.task)?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &report };
    // Metadata only. All persisted private results stay in their explicit
    // protected spool/materialization. Failed delivery never implies rollback.
    let response = EncodingReport { response: &response,
        input_encoding: input_encoding::reported_policy(&encoding),
        invocation_encoding_work_limits: encoding_work_limits, root_object_reconciliation };
    let response = ScheduledResponse { response: &response,
        compute_threads: team.map(|(_, width)| width),
        prefill_rows: prefill.map(|limits| limits.max_batch_rows) };
    publish_report(&response, output, &|| session.remaining(), &cancellation)
}

// A durable commit can precede a cancelled acknowledgement. Preserve the
// original stop cause through serialization, writes and the final flush.
fn publish_report<T: Serialize>(response: &T, output: &mut impl Write,
    remaining: &impl Fn() -> Result<Duration, CandidateError>, cancellation: &CancellationToken)
    -> Result<(), Failure> {
    publish_checked(response, command::REPORT_BYTES, output, &|| {
        if cancellation.cause().is_some() { return Err(CandidateError::Execution); }
        remaining().map(|_| ())
    }).map_err(|error| match (error, cancellation.cause()) {
        (CandidateError::Execution, Some(cause)) => job_failure(JobError::Cancelled(cause)),
        (error, _) => Failure::from(error),
    })
}

/// Selected physical schedule, reported only after hosted worker drain.
/// Omitted default fields preserve the existing serial metadata bytes.
#[derive(Serialize)]
struct ScheduledResponse<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
}

#[derive(Serialize)]
struct EncodingReport<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    root_object_reconciliation: Option<RootObjectSelection>,
}

#[derive(Serialize)]
pub(in crate::candidate_cli) struct ProgressReport<'a> {
    operation: &'static str, task: &'a str, status: &'static str, job_id: String,
    items: u64, committed: u64, attempts: u64, reserved_work: JobWork,
    committed_spool_bytes: u64, materialized: bool,
}
pub(in crate::candidate_cli) fn progress_report(p: JobProgress, expected: JobId, limits: JobLimits, materialize: bool,
    mode: RunMode, task: &str) -> Result<ProgressReport<'_>, Failure> {
    if p.job_id != expected || p.items == 0 || p.items > limits.max_items || p.committed != p.items
        || p.attempts < p.committed || p.attempts > limits.max_attempts
        || !p.reserved_work.fits(limits.max_work) || p.spool_bytes > limits.max_spool_bytes
        || materialize && !p.materialized {
        return Err(Failure { exit: ErrorCode::Generic, code: "job_completion_contract" });
    }
    Ok(ProgressReport { operation: mode.name(), task, status: "complete", job_id: command::job_id_hex(p.job_id),
        items: p.items, committed: p.committed, attempts: p.attempts, reserved_work: p.reserved_work,
        committed_spool_bytes: p.spool_bytes, materialized: p.materialized })
}
fn cancelled(cause: DecodeCancellationKind) -> Failure {
    // Preserve the complete cancellation domain at the durable policy boundary.
    // A supervised failure without a retained underlying error is generic failure;
    // a race loser escaping as a terminal job outcome is an invariant failure.
    let (exit, code) = match cause {
        DecodeCancellationKind::Deadline | DecodeCancellationKind::Timeout
        | DecodeCancellationKind::PollQuota | DecodeCancellationKind::CostBudget =>
            (ErrorCode::BudgetOrTimeout, "job_execution_budget"),
        DecodeCancellationKind::User | DecodeCancellationKind::ParentCancelled
        | DecodeCancellationKind::Shutdown => (ErrorCode::Cancelled, "job_cancelled"),
        DecodeCancellationKind::ResourceUnavailable =>
            (ErrorCode::AdmissionOrResourceLimit, "job_resource_limit"),
        DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit =>
            (ErrorCode::Generic, "job_supervised_failure"),
        DecodeCancellationKind::RaceLost => (ErrorCode::Generic, "job_internal_race_lost"),
    };
    Failure { exit, code }
}
pub(in crate::candidate_cli) fn job_failure(error: JobError) -> Failure {
    let (exit, code) = match error {
        JobError::Cancelled(c) => return cancelled(c),
        JobError::Authentication | JobError::Corrupt => (ErrorCode::ArtifactIntegrityOrFormatOrVersion, "job_integrity"),
        JobError::Mismatch(_) => (ErrorCode::ArtifactIntegrityOrFormatOrVersion, "job_contract_mismatch"),
        JobError::UnsafeStorage => (ErrorCode::AdmissionOrResourceLimit, "unsafe_job_storage"),
        JobError::Busy => (ErrorCode::AdmissionOrResourceLimit, "job_busy"),
        JobError::AlreadyExists => (ErrorCode::AdmissionOrResourceLimit, "job_already_exists"),
        JobError::InvalidLimits => (ErrorCode::Usage, "job_limits"),
        JobError::InvalidInput | JobError::DuplicateId | JobError::InvalidIdentity => (ErrorCode::InputDecodeOrParse, "job_population"),
        JobError::WorkLimit => (ErrorCode::BudgetOrTimeout, "job_lifetime_work_or_attempts"),
        JobError::Limit | JobError::Allocation | JobError::Platform => (ErrorCode::AdmissionOrResourceLimit, "job_resource_limit"),
        JobError::UncommittedTail => (ErrorCode::StructuredTaskNoResult, "job_uncommitted_tail_or_stage"),
        JobError::InputsNotRetained => (ErrorCode::StructuredTaskNoResult, "inputs_not_retained"),
        JobError::PublicationUncertain => (ErrorCode::Generic, "job_publication_uncertain"),
        _ => (ErrorCode::Generic, "job_storage_or_state"),
    };
    Failure { exit, code }
}
pub(in crate::candidate_cli) fn host_failure(error: HostedJobError) -> Failure {
    match error {
        HostedJobError::Job(JobRunError::Storage(e)) => job_failure(e),
        HostedJobError::Job(JobRunError::InvalidEnvelope) => Failure { exit: ErrorCode::InputDecodeOrParse, code: "job_envelope" },
        HostedJobError::Job(JobRunError::Processor(fault)) => {
            if let Some(c) = fault.cancellation { return cancelled(c); }
            let exit = match fault.code {
                BatchCode::WorkLimit => ErrorCode::BudgetOrTimeout,
                BatchCode::Admission | BatchCode::Allocation => ErrorCode::AdmissionOrResourceLimit,
                _ => ErrorCode::StructuredTaskNoResult,
            };
            Failure { exit, code: "job_task_failed" }
        }
        HostedJobError::Host(HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. }) =>
            host_failure(HostedJobError::Host(*error)),
        HostedJobError::Host(HostedError::Stopped { stop, task_error: Some(error) })
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) =>
                host_failure(HostedJobError::Host(*error)),
        HostedJobError::Host(HostedError::Stopped { stop, .. }) => cancelled(stop.kind),
        HostedJobError::Host(HostedError::Native(
            crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause)))
        | HostedJobError::Host(HostedError::Int4(crate::hosted::Int4HostError::Native(
            crate::native_engine::strict_int4::StrictInt4Error::Cancelled(cause)))) => cancelled(cause),
        HostedJobError::Host(HostedError::Reservation(_) | HostedError::Limits(_) | HostedError::Reentrant
            | HostedError::MissingRuntimeContext | HostedError::SingleCoordinatorRequired) =>
            Failure { exit: ErrorCode::AdmissionOrResourceLimit, code: "job_host_admission" },
        _ => Failure { exit: ErrorCode::Generic, code: "job_runtime_or_completion" },
    }
}

#[cfg(test)] mod tests;
