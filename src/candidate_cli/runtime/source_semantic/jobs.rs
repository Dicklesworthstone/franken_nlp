//! One authenticated source/review population and one original invocation deadline.
use super::*;
use super::corpus::{checked_stage, stage_failure};
use crate::{
    batch::source::quantized::semantic::{Int8SemanticSourceBatchLimits, Int8SemanticSourceBatchTask},
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs as job_cli,
        source_semantic::{self as semantic_cli, corpus::population_failure,
            jobs::{self as command, JobCommand, JobEnvelope, storage_failure}}, stream::Failure},
    hosted::corpus::{source_semantic::Int8SourceSemanticCorpusRequirements,
        jobs::{HostedJobError, JobHostLimits, SourceJobRequest,
            source_semantic::{Int8SourceSemanticJobRequirements, int8_source_semantic_job_requirements}}},
    jobs::{JobError, JobInputMemory, JobLimits, JobSecret, runner::{JobRunError,
        source::semantic::{Int8SemanticSourceJobConfig, Int8SemanticSourceJobPlanner}}},
    tasks::{source_planning::SourcePlanningLimits, source_planning::quantized::semantic::{
        Int8SourceSemanticOptions, INT8_SOURCE_SEMANTIC_EXECUTION,
        SOURCE_SEMANTIC_SCOPE, SOURCE_SEMANTIC_CALIBRATION}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static>(command: JobCommand,
    args: CandidateArgs, limits: Limits, mut input: R, output: &mut impl Write) -> Result<(), Failure> {
    let (_, actual_limits) = command.validate()?;
    let prefill = command.semantic.prefill().map_err(population_failure)?;
    if actual_limits != limits || args.compute != command.semantic.args.compute
        || limits.compute != command.semantic.args.compute.admit_prefill(prefill).map_err(population_failure)? {
        return Err(Failure::usage("semantic_source_job_schedule_admission"));
    }
    // First declared, last dropped: private policy, factory, input and report
    // allocations remain covered by the independent caller preparation owner.
    let session = Session::new_with_prefill(&args, limits, prefill).map_err(population_failure)?;
    let text = session.read(&command.semantic.args.semantic_options, &mut input, semantic_cli::OPTIONS_BYTES)
        .map_err(population_failure)?;
    let options = checked_stage(&session, || semantic_cli::parse_options(&text).map_err(population_failure))?;
    drop(text);
    let text = session.read(&command.storage.limits_file, &mut input, job_cli::LIMIT_BYTES)
        .map_err(population_failure)?;
    let job = checked_stage(&session, || job_cli::parse_limits(&text).map_err(storage_failure))?;
    drop(text);
    let envelope = command.lifetime_limits(&args, limits, &options, job)?;
    let encoding = command.semantic.encoding_policy().map_err(population_failure)?;
    let input_memory = command.storage.input_retention.input_memory().map_err(storage_failure)?;
    let host = host_limits(&session, &args, envelope).map_err(population_failure)?;
    let quote = checked_stage(&session, || requirements(&command, limits, &options, envelope,
        host, job, input_memory, prefill))?;
    admit_memory(&args, limits, quote, prefill).map_err(population_failure)?;

    // The complete source/QA, reviews, two recipe buffers, population parser,
    // durable storage, native and team peak is admitted before these reads.
    let key = checked_stage(&session, || JobSecret::read(&command.storage.key_file).map_err(job_failure))?;
    let source_options = command.semantic.args.options.as_ref().map(|path|
        session.read(path, &mut input, source::OPTIONS_BYTES).map_err(population_failure)).transpose()?;
    let task = checked_stage(&session, || command.load_task(source_options.as_deref(),
        command.semantic.args.host.task_budget(limits), envelope.planning, &options).map_err(population_failure))?;
    drop(source_options);
    let facts = checked_stage(&session, || session.facts_with_error_detail(&args).map_err(stage_failure))?;
    let factory = checked_stage(&session, || prepare(&facts, &command.semantic, limits, task,
        envelope.planning, options.clone(), envelope.native, envelope.encoding_work_limits))?;
    let actual = checked_stage(&session, || check_factory(&command, limits, &options, task,
        envelope, host, job, input_memory, prefill, &factory))?;
    if actual != quote { return Err(Failure::usage("semantic_source_job_quote_mismatch")); }
    admit_memory(&args, limits, actual, prefill).map_err(population_failure)?;
    let vocabulary = checked_stage(&session, || super::super::extraction::vocabulary().map_err(population_failure))?;
    // Retained replay returns an empty owned reader. Authentication restores
    // pending originals under the exclusive lock and never falls back to stdin.
    let reader = checked_stage(&session, || job_cli::population_reader(command.mode,
        command.storage.input_retention, &command.semantic.args.input, input, IO_BUFFER_BYTES).map_err(storage_failure))?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(&args, limits,
        &facts, cancellation.clone()).map_err(stage_failure))?;
    let host = host_limits(&session, &args, envelope).map_err(population_failure)?;
    let mode = command.mode; let job_id = command.storage.job_id; let materialize = command.storage.materialize;
    let task_name = semantic_cli::corpus::task_name(command.semantic.kind);
    let request = SourceJobRequest { root: command.storage.job_dir, key, job_id, limits: job,
        mode: super::super::owned_jobs::open_mode(mode, command.storage.input_retention).map_err(storage_failure)?,
        materialize };
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let progress = checked_stage(&session, || session.engine.job_int8_semantic_source_scheduled(
        &model, factory, vocabulary, request, host, prefill, team, reader, cancellation.clone()).map_err(host_failure))?;
    if let Some(cause) = cancellation.cause() { return Err(corpus::cancelled(cause)); }
    session.remaining().map_err(population_failure)?;
    let progress = checked_stage(&session, || super::super::owned_jobs::progress_report(progress,
        job_id, job, materialize, mode, task_name).map_err(storage_failure))?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &progress };
    let response = Metadata { response: &response, protocol: command::PROTOCOL,
        execution: INT8_SOURCE_SEMANTIC_EXECUTION, same_model_correlated: true,
        calibration: SOURCE_SEMANTIC_CALIBRATION, evidence_scope: SOURCE_SEMANTIC_SCOPE,
        compute_threads: team.map(|(_, width)| width), prefill_rows: prefill.map(|p| p.max_batch_rows),
        input_encoding: input_encoding::reported_policy(&encoding),
        invocation_encoding_work_limits: envelope.encoding_work_limits };
    publish_report(&response, output, &|| session.remaining(), &cancellation)
}

fn host_limits(session: &Session, args: &CandidateArgs, envelope: JobEnvelope) -> Result<JobHostLimits, CandidateError> {
    Ok(JobHostLimits { native: session.native(args)?, transport: envelope.transport,
        preparation_reserve_bytes: envelope.preparation_bytes, io_reserve_bytes: envelope.io_bytes,
        journal_reserve_bytes: envelope.journal_bytes, serialization_reserve_bytes: envelope.serialization_bytes })
}
#[allow(clippy::too_many_arguments)]
fn requirements(command: &JobCommand, limits: Limits, options: &Int8SourceSemanticOptions,
    envelope: JobEnvelope, host: JobHostLimits, job: JobLimits, input: JobInputMemory,
    prefill: Option<Int8PrefillLimits>) -> Result<Int8SourceSemanticJobRequirements, Failure> {
    int8_source_semantic_job_requirements(command.semantic.args.host.task_budget(limits), options,
        semantic_cli::judge_limits(options), command.input_ceiling(envelope, options),
        &command.semantic.encoding_policy().map_err(population_failure)?, envelope.encoding_work_limits,
        envelope.native, host, job, input, prefill,
        (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_failure)
}

#[allow(clippy::too_many_arguments)]
fn prepare(facts: &ArtifactIdentity, command: &SourceSemanticCommand, limits: Limits,
    task: Int8SemanticSourceBatchTask, planning: SourcePlanningLimits, options: Int8SourceSemanticOptions,
    work: Int8SemanticSourceBatchLimits, encoding_work_limits: Option<SafeBpeWorkLimits>)
    -> Result<Int8SemanticSourceJobPlanner, Failure> {
    if task.budget() != command.args.host.task_budget(limits)
        || !matches!((task, command.kind),
            (Int8SemanticSourceBatchTask::Summarize { .. }, source::Kind::Summarize)
            | (Int8SemanticSourceBatchTask::Answer { .. }, source::Kind::Answer)) {
        return Err(Failure::usage("semantic_source_job_task_budget"));
    }
    let registry = pinned_controls::pinned().map_err(|_| population_failure(CandidateError::Identity))?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or_else(|| population_failure(CandidateError::Identity))?;
    let identity = candidate_identity(facts).map_err(population_failure)?;
    let config = Int8SemanticSourceJobConfig { task, planning, judge_planning: semantic_cli::judge_limits(&options),
        options, encoding: command.encoding_policy().map_err(population_failure)?, encoding_work_limits, work };
    Int8SemanticSourceJobPlanner::pinned(controls, eos, identity, config).map_err(corpus::batch_failure)
}

#[allow(clippy::too_many_arguments)]
fn check_factory(command: &JobCommand, limits: Limits, options: &Int8SourceSemanticOptions,
    task: Int8SemanticSourceBatchTask, envelope: JobEnvelope, host: JobHostLimits, job: JobLimits,
    input: JobInputMemory, prefill: Option<Int8PrefillLimits>, factory: &Int8SemanticSourceJobPlanner)
    -> Result<Int8SourceSemanticJobRequirements, Failure> {
    factory.check_job_limits(job).map_err(corpus::batch_failure)?;
    let config = factory.config();
    let selected = command.semantic.encoding_policy().map_err(population_failure)?;
    let expected_workspace = match &selected {
        UntrustedEncoding::ByteFallback => 0,
        UntrustedEncoding::SafeBpeV1(call) => call.requirements()
            .map_err(|_| Failure::usage("semantic_source_job_encoding_quote"))?.workspace_bytes
            .checked_add(1024).ok_or_else(|| Failure::usage("semantic_source_job_encoding_quote"))?,
    };
    let actual = config.work; let expected = envelope.native;
    let geometry = config.planning; let declared = envelope.planning;
    let compiler = geometry.compiler; let declared_compiler = declared.compiler;
    let planning = config.judge_planning; let declared_planning = semantic_cli::judge_limits(options);
    if config.task != task || config.task.budget() != command.semantic.args.host.task_budget(limits)
        || factory.execution_identity().task_spec != task.built_in().spec().identity()
        || factory.judge_identity().task_spec != "judge-v1"
        || geometry.max_input_bytes != declared.max_input_bytes || geometry.max_input_bytes != job.max_input_bytes_per_item
        || geometry.max_context_tokens != declared.max_context_tokens || geometry.max_passages != declared.max_passages
        || compiler.max_schema_bytes != declared_compiler.max_schema_bytes
        || compiler.max_string_bytes != declared_compiler.max_string_bytes
        || compiler.max_array_items != declared_compiler.max_array_items
        || compiler.max_output_bytes != declared_compiler.max_output_bytes
        || compiler.max_states != declared_compiler.max_states
        || compiler.max_transitions != declared_compiler.max_transitions
        || compiler.max_mask_bytes != declared_compiler.max_mask_bytes
        || planning.per_head.max_candidates != declared_planning.per_head.max_candidates
        || planning.per_head.max_total_tokens != declared_planning.per_head.max_total_tokens
        || planning.per_head.max_nodes != declared_planning.per_head.max_nodes
        || planning.per_head.max_depth != declared_planning.per_head.max_depth
        || planning.per_head.max_candidate_id_bytes != declared_planning.per_head.max_candidate_id_bytes
        || planning.per_head.max_projected_logits != declared_planning.per_head.max_projected_logits
        || planning.max_total_prompt_tokens != declared_planning.max_total_prompt_tokens
        || planning.max_total_candidate_tokens != declared_planning.max_total_candidate_tokens
        || planning.max_total_projected_logits != declared_planning.max_total_projected_logits
        || planning.max_output_bytes != declared_planning.max_output_bytes
        || canonjson::canonical_bytes(&geometry.source).map_err(|_| Failure::usage("semantic_source_job_source_binding"))?
            != canonjson::canonical_bytes(&declared.source).map_err(|_| Failure::usage("semantic_source_job_source_binding"))?
        || factory.document_encoding() != &selected || config.encoding != selected
        || factory.encoding_work_limits() != envelope.encoding_work_limits
        || config.encoding_work_limits != envelope.encoding_work_limits
        || factory.encoding_workspace_bytes().map_err(corpus::batch_failure)? != expected_workspace
        || factory.max_result_bytes() != options.limits.max_output_bytes
        || actual.max_model_work != expected.max_model_work
        || actual.masks.max_visits_per_item != expected.masks.max_visits_per_item
        || actual.masks.max_visits_per_run != expected.masks.max_visits_per_run
        || actual.masks.per_mask != expected.masks.per_mask
        || canonjson::canonical_bytes(&config.options).map_err(|_| Failure::usage("semantic_source_job_options_binding"))?
            != canonjson::canonical_bytes(options).map_err(|_| Failure::usage("semantic_source_job_options_binding"))? {
        return Err(Failure::usage("semantic_source_job_factory_mismatch"));
    }
    let answer = matches!(config.task, Int8SemanticSourceBatchTask::Answer { .. });
    let facts = SourceSemanticInputFacts {
        source_bytes: geometry.max_input_bytes.min(config.options.limits.max_source_bytes),
        question_bytes: if answer { geometry.max_input_bytes.min(config.options.limits.max_claim_bytes) } else { 0 },
        passage_count: if answer { geometry.max_passages } else { 0 },
    };
    int8_source_semantic_job_requirements(config.task.budget(), &config.options, config.judge_planning,
        facts, &config.encoding, config.encoding_work_limits, config.work, host, job, input, prefill,
        (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_failure)
}

fn minimum_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticJobRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<u64, CandidateError> {
    // Population/parser/journal/serializer and both bounded recipe buffers are
    // already in the hosted quote; retain the independent caller owner too.
    corpus::minimum_memory(args, limits, Int8SourceSemanticCorpusRequirements {
        native: quote.native, native_workspace_bytes: quote.native_workspace_bytes,
        preparation_bytes: quote.preparation_bytes, input_bytes: quote.input_bytes,
        output_bytes: quote.output_bytes, team_workspace_bytes: quote.team_workspace_bytes,
    }, prefill)
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticJobRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill)? > limits.memory_bytes { return Err(CandidateError::Memory); }
    Ok(())
}
pub(super) fn job_failure(error: JobError) -> Failure {
    match error {
        JobError::Cancelled(cause) => corpus::cancelled(cause),
        error => storage_failure(super::super::owned_jobs::job_failure(error)),
    }
}
pub(super) fn host_failure(error: HostedJobError) -> Failure {
    match error {
        HostedJobError::Host(error) => corpus::host_failure(error),
        HostedJobError::Job(JobRunError::Storage(error)) => job_failure(error),
        HostedJobError::Job(JobRunError::Processor(fault)) => corpus::batch_failure(fault),
        HostedJobError::Job(JobRunError::InvalidEnvelope) => Failure {
            exit: ErrorCode::InputDecodeOrParse, code: "semantic_source_job_envelope", cancellation: None },
        HostedJobError::Job(JobRunError::WorkContract) => Failure::output("semantic_source_job_work_contract"),
        HostedJobError::Job(JobRunError::Stopped) => Failure::output("semantic_source_job_missing_cancellation"),
    }
}
pub(super) fn publish_report<T: Serialize>(response: &T, output: &mut impl Write,
    remaining: &impl Fn() -> Result<Duration, CandidateError>, cancellation: &CancellationToken)
    -> Result<(), Failure> {
    publish_checked(response, job_cli::REPORT_BYTES, output, &|| {
        if cancellation.cause().is_some() { return Err(CandidateError::Execution); }
        remaining().map(|_| ())
    }).map_err(|error| match cancellation.cause() {
        Some(cause) => corpus::cancelled(cause),
        None => population_failure(error),
    })
}

#[derive(Serialize)]
struct Metadata<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    protocol: &'static str, execution: &'static str,
    same_model_correlated: bool, calibration: &'static str, evidence_scope: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")] compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
}
#[cfg(test)] mod tests;
