//! Fixed complete-document semantics on the authenticated resident INT8 job path.
use super::*;
use crate::{
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs as job_cli,
        semantic::{self as semantic_cli, jobs::storage_failure,
            document::jobs::{self as job_command, JobCommand, JobEnvelope}}, stream::Failure},
    hosted::corpus::{semantic::Int8SemanticCorpusRequirements,
        jobs::{HostedJobError, SourceJobRequest, semantic::document::{
            Int8SemanticObjectDocumentJobHostLimits, Int8SemanticObjectDocumentJobRequirements,
            int8_semantic_object_job_requirements}}},
    jobs::{JobError, JobInputMemory, JobLimits, JobSecret, runner::{JobRunError,
        extract::semantic::document::{Int8SemanticObjectDocumentJobConfig,
            Int8SemanticObjectDocumentJobPlanner}}},
    tasks::extract::semantic::int8::document::{INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION,
        SEMANTIC_OBJECT_DOCUMENT_SCOPE},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static>(command: JobCommand,
    args: CandidateArgs, limits: Limits, mut input: R, output: &mut impl Write) -> Result<(), Failure> {
    let (_, admitted) = command.validate()?;
    let source = &command.document.source;
    let prefill = source.prefill().map_err(semantic_cli::population_failure)?;
    if admitted != limits || args.compute != source.compute
        || limits.compute != source.compute.admit_prefill(prefill).map_err(semantic_cli::population_failure)? {
        return Err(Failure::usage("semantic_object_job_schedule_admission"));
    }
    // This original caller reservation precedes options, schema, factories and
    // final metadata and therefore survives every later fallible stage.
    let session = Session::new_with_prefill(&args, limits, prefill).map_err(semantic_cli::population_failure)?;
    let options = semantic_cli::parse_options(&session.read(&source.semantic_options,
        &mut input, semantic_cli::OPTIONS_BYTES).map_err(semantic_cli::population_failure)?)
        .map_err(semantic_cli::population_failure)?;
    let job = job_cli::parse_limits(&session.read(&command.storage.limits_file,
        &mut input, job_cli::LIMIT_BYTES).map_err(semantic_cli::population_failure)?).map_err(storage_failure)?;
    let envelope = command.lifetime_limits(&args, limits, &options, job)?;
    let encoding = source.encoding_policy().map_err(semantic_cli::population_failure)?;
    let input_memory = command.storage.input_retention.input_memory().map_err(storage_failure)?;
    let host = host_limits(&session, &args, limits, &command, &options, envelope)
        .map_err(semantic_cli::population_failure)?;
    let quote = requirements(source.host.task_budget(limits), &options, &encoding, envelope,
        host, job, input_memory, prefill, limits.compute.threads)?;
    let envelope_bytes = source.admit_options(&args, limits, &options).map_err(semantic_cli::population_failure)?;
    let schemas = RootObjectSchema::workspace_bytes(host.document.compiler)
        .map_err(root_error).map_err(semantic_cli::population_failure)?;
    let caller_extra = (envelope_bytes as u64).checked_mul(2).and_then(|n| n.checked_add(schemas))
        .ok_or_else(|| Failure::usage("semantic_object_job_caller_arithmetic"))?;
    admit_memory(&args, limits, quote, prefill, caller_extra).map_err(semantic_cli::population_failure)?;
    let lease = session.engine.resources().acquire_lease();
    let _caller_storage = lease.reserve(MemoryClass::JobBuffers, caller_extra)
        .map_err(|_| semantic_cli::population_failure(CandidateError::Memory))?.commit()
        .map_err(|_| semantic_cli::population_failure(CandidateError::Memory))?;

    // Complete declared input/review/recipe/native/team/output admission has
    // passed before any secret, private schema, population or model is opened.
    let key = JobSecret::read(&command.storage.key_file).map_err(job_failure)?;
    session.remaining().map_err(semantic_cli::population_failure)?;
    let schema = session.read(&source.schema, &mut input, extract::SCHEMA_BYTES)
        .map_err(semantic_cli::population_failure)?;
    let request = super::source_request(source, &options, schema, source.host.task_budget(limits),
        host.document.extraction, &mut session.control()).map_err(semantic_cli::population_failure)?;
    let schema_digest = Sha256Digest::of_bytes(request.schema.as_bytes());
    let facts = session.facts(&args).map_err(semantic_cli::population_failure)?;
    let factory = prepare(&facts, request, &options, &encoding, envelope, host.document)?;
    factory.check_job_limits(job).map_err(super::super::corpus::batch_failure)?;
    let config = factory.config();
    if config.extraction.budget != source.host.task_budget(limits)
        || Sha256Digest::of_bytes(config.extraction.schema.as_bytes()) != schema_digest
        || factory.document_encoding() != &encoding || config.encoding != encoding
        || factory.encoding_work_limits() != envelope.encoding_work_limits
        || factory.max_result_bytes() != options.limits.max_output_bytes {
        return Err(Failure::usage("semantic_object_job_factory_mismatch"));
    }
    let actual = requirements(config.extraction.budget, &config.options, &config.encoding, envelope,
        host, job, input_memory, prefill, limits.compute.threads)?;
    if actual != quote { return Err(Failure::usage("semantic_object_job_quote_mismatch")); }
    admit_memory(&args, limits, actual, prefill, caller_extra).map_err(semantic_cli::population_failure)?;
    let vocabulary = super::super::super::extraction::vocabulary().map_err(semantic_cli::population_failure)?;
    session.remaining().map_err(semantic_cli::population_failure)?;
    let reader = job_cli::population_reader(command.mode, command.storage.input_retention,
        &source.input, input, IO_BUFFER_BYTES).map_err(storage_failure)?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone()).map_err(semantic_cli::population_failure)?;
    let host = host_limits(&session, &args, limits, &command, &options, envelope)
        .map_err(semantic_cli::population_failure)?;
    let mode = command.mode; let job_id = command.storage.job_id;
    let materialize = command.storage.materialize;
    let request = SourceJobRequest { root: command.storage.job_dir, key, job_id, limits: job,
        mode: super::super::super::owned_jobs::open_mode(mode, command.storage.input_retention)
            .map_err(storage_failure)?, materialize };
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let progress = session.engine.job_int8_semantic_object_documents_scheduled(&model, factory, vocabulary,
        request, host, prefill, team, reader, cancellation.clone()).map_err(host_failure)?;
    if let Some(cause) = cancellation.cause() { return Err(super::super::corpus::cancelled(cause)); }
    session.remaining().map_err(semantic_cli::population_failure)?;
    let progress = super::super::super::owned_jobs::progress_report(progress, job_id, job, materialize,
        mode, "extract-semantic-map").map_err(storage_failure)?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &progress };
    let response = Metadata { response: &response, protocol: job_command::PROTOCOL,
        execution: INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION, semantic_scope: SEMANTIC_OBJECT_DOCUMENT_SCOPE,
        same_model_correlated: true, calibration: "experimental_uncalibrated_diagnostic_only",
        compute_threads: team.map(|(_, width)| width), prefill_rows: prefill.map(|p| p.max_batch_rows),
        input_encoding: input_encoding::reported_policy(&encoding),
        invocation_encoding_work_limits: envelope.encoding_work_limits };
    publish_report(&response, output, &|| session.remaining(), &cancellation)
}

fn host_limits(session: &Session, args: &CandidateArgs, limits: Limits, command: &JobCommand,
    options: &Int8SemanticOptions, envelope: JobEnvelope)
    -> Result<Int8SemanticObjectDocumentJobHostLimits, CandidateError> {
    let source = &command.document.source;
    Ok(Int8SemanticObjectDocumentJobHostLimits {
        document: Int8SemanticObjectDocumentHostLimits {
            native: session.native(args)?, compiler: extract::compiler(&source.host),
            source: source.host.planning().source,
            extraction: command.document.mapping_limits(limits, options)?,
            judge_planning: semantic_cli::judge_limits(options),
            review: command.document.review_limits(args, limits, options)?,
            preparation_reserve_bytes: limits.preparation_bytes,
            reduction_reserve_bytes: command.document.reduction_reserve_bytes()?,
        },
        transport: envelope.transport, io_reserve_bytes: envelope.io_bytes,
        journal_reserve_bytes: envelope.journal_bytes, serialization_reserve_bytes: envelope.serialization_bytes,
    })
}
#[allow(clippy::too_many_arguments)]
fn requirements(task: TaskBudget, options: &Int8SemanticOptions, encoding: &UntrustedEncoding,
    envelope: JobEnvelope, host: Int8SemanticObjectDocumentJobHostLimits, job: JobLimits,
    input: JobInputMemory, prefill: Option<Int8PrefillLimits>, threads: usize)
    -> Result<Int8SemanticObjectDocumentJobRequirements, Failure> {
    int8_semantic_object_job_requirements(task, options, encoding, envelope.encoding_work_limits,
        envelope.work, host, job, input, prefill, (threads > 1).then_some(threads)).map_err(host_failure)
}
fn prepare(facts: &ArtifactIdentity, extraction: ExtractionBatchArgs, options: &Int8SemanticOptions,
    encoding: &UntrustedEncoding, envelope: JobEnvelope, host: Int8SemanticObjectDocumentHostLimits)
    -> Result<Int8SemanticObjectDocumentJobPlanner, Failure> {
    let registry = pinned_controls::pinned().map_err(|_| semantic_cli::population_failure(CandidateError::Identity))?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END)
        .map(|e| e.id).ok_or_else(|| semantic_cli::population_failure(CandidateError::Identity))?;
    let mut identity = candidate_identity(facts).map_err(semantic_cli::population_failure)?;
    identity.task_spec = "extract-v1".to_owned();
    let config = Int8SemanticObjectDocumentJobConfig { extraction, compiler_limits: host.compiler,
        source_limits: host.source, options: options.clone(), judge_planning: host.judge_planning,
        encoding: encoding.clone(), encoding_work_limits: envelope.encoding_work_limits,
        extraction_limits: host.extraction, review_limits: host.review, work: envelope.work };
    Int8SemanticObjectDocumentJobPlanner::pinned(controls, eos, identity, config)
        .map_err(super::super::corpus::batch_failure)
}
fn minimum_memory(args: &CandidateArgs, limits: Limits, quote: Int8SemanticObjectDocumentJobRequirements,
    prefill: Option<Int8PrefillLimits>, caller_extra: u64) -> Result<u64, CandidateError> {
    super::super::corpus::minimum_memory(args, limits, Int8SemanticCorpusRequirements {
        native: quote.native, native_workspace_bytes: quote.native_workspace_bytes,
        preparation_bytes: quote.preparation_bytes, input_bytes: quote.input_bytes,
        output_bytes: quote.output_bytes, team_workspace_bytes: quote.team_workspace_bytes,
    }, prefill)?.checked_add(caller_extra).ok_or(CandidateError::Memory)
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SemanticObjectDocumentJobRequirements,
    prefill: Option<Int8PrefillLimits>, caller_extra: u64) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill, caller_extra)? > limits.memory_bytes {
        return Err(CandidateError::Memory);
    }
    Ok(())
}
fn job_failure(error: JobError) -> Failure {
    match error {
        JobError::Cancelled(cause) => super::super::corpus::cancelled(cause),
        error => storage_failure(super::super::super::owned_jobs::job_failure(error)),
    }
}
fn host_failure(error: HostedJobError) -> Failure {
    match error {
        HostedJobError::Host(error) => semantic_cli::population_failure(super::host_error(error)),
        HostedJobError::Job(JobRunError::Storage(error)) => job_failure(error),
        HostedJobError::Job(JobRunError::Processor(error)) => super::super::corpus::batch_failure(error),
        HostedJobError::Job(JobRunError::InvalidEnvelope) => Failure {
            exit: ErrorCode::InputDecodeOrParse, code: "semantic_object_job_envelope", cancellation: None },
        HostedJobError::Job(JobRunError::WorkContract) => Failure::output("semantic_object_job_work_contract"),
        HostedJobError::Job(JobRunError::Stopped) => Failure::output("semantic_object_job_missing_cancellation"),
    }
}
fn publish_report<T: Serialize>(response: &T, output: &mut impl Write,
    remaining: &impl Fn() -> Result<Duration, CandidateError>, cancellation: &CancellationToken)
    -> Result<(), Failure> {
    publish_checked(response, job_cli::REPORT_BYTES, output, &|| {
        if let Some(cause) = cancellation.cause() { return Err(CandidateError::cancelled(cause)); }
        remaining().map(|_| ())
    }).map_err(semantic_cli::population_failure)
}
#[derive(Serialize)]
struct Metadata<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    protocol: &'static str, execution: &'static str, semantic_scope: &'static str,
    same_model_correlated: bool, calibration: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")] compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
}

#[cfg(test)] mod tests;

