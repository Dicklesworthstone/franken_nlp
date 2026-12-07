//! One durable invocation of complete-document generation and full-source review.
use super::*;
use super::corpus::{batch_failure, cancelled, checked_stage, stage_failure};
use super::jobs::{host_failure, job_failure, publish_report};
use crate::{
    batch::source::quantized::{
        question::semantic::SEMANTIC_QUESTION_DOCUMENT_SCOPE,
        summary::semantic::SEMANTIC_SUMMARY_DOCUMENT_SCOPE,
        semantic::document::{Int8SemanticSourceDocumentConfig,
            SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING}},
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs as job_cli, stream::Failure,
        source_semantic::{self as semantic_cli, document_corpus::DocumentLimits,
            document_jobs::{self as command, JobCommand, JobEnvelope, population_failure, storage_failure}}},
    hosted::corpus::{jobs::{JobHostLimits, SourceJobRequest,
        source_semantic::document::{Int8SourceSemanticDocumentJobRequirements,
            int8_source_semantic_document_job_requirements}},
        source_semantic::Int8SourceSemanticCorpusRequirements},
    jobs::{JobInputMemory, JobLimits, JobSecret,
        runner::source::semantic::document::{Int8SemanticSourceDocumentJobPlanner,
            INT8_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION}},
    tasks::{extract::ExtractionVocabulary, source_planning::quantized::semantic::{
        Int8SourceSemanticOptions, SOURCE_SEMANTIC_CALIBRATION}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static>(command: JobCommand,
    admitted: DocumentLimits, mut input: R, output: &mut impl Write) -> Result<(), Failure> {
    let document = command.validate()?;
    if !same_admission(&document, &admitted) {
        return Err(Failure::usage("semantic_document_job_schedule_admission"));
    }
    let args = document.common();
    let limits = document.shared();
    let prefill = document.prefill();
    // Declared first and dropped last: bounded private policy, job bindings,
    // original records and publication staging retain their preparation owner.
    let session = Session::new_with_prefill(args, limits, prefill).map_err(population_failure)?;
    let text = session.read(command.semantic_options(), &mut input, semantic_cli::OPTIONS_BYTES)
        .map_err(population_failure)?;
    let options = checked_stage(&session, || semantic_cli::parse_options(&text).map_err(population_failure))?;
    drop(text);
    let text = session.read(&command.storage.limits_file, &mut input, job_cli::LIMIT_BYTES)
        .map_err(population_failure)?;
    let job = checked_stage(&session, || job_cli::parse_limits(&text).map_err(storage_failure))?;
    drop(text);
    let source_options = command.source_options().map(|path|
        session.read(path, &mut input, source::OPTIONS_BYTES).map_err(population_failure)).transpose()?;
    let envelope = checked_stage(&session, || command.lifetime_limits(
        &document, source_options.as_deref(), &options, job))?;
    drop(source_options);
    let input_memory = command.storage.input_retention.input_memory().map_err(storage_failure)?;
    let host = host_limits(&session, &document, envelope).map_err(population_failure)?;
    let quote = requirements(&document, &options, envelope, host, job, input_memory)?;
    admit_memory(args, limits, quote, prefill).map_err(population_failure)?;

    // Complete generation/review, original-copy capacity, private recipe,
    // population/journal/serializer, native and team memory precede these reads.
    let key = checked_stage(&session, || JobSecret::read(&command.storage.key_file).map_err(job_failure))?;
    let facts = checked_stage(&session, || session.facts_with_error_detail(args).map_err(stage_failure))?;
    let (factory, vocabulary) = checked_stage(&session, || planner(&facts, &document,
        options.clone(), envelope, job))?;
    let actual = checked_stage(&session, || check_factory(&document, &options, envelope,
        host, job, input_memory, &factory))?;
    if actual != quote { return Err(Failure::usage("semantic_document_job_quote_mismatch")); }
    admit_memory(args, limits, actual, prefill).map_err(population_failure)?;
    let reader = checked_stage(&session, || job_cli::population_reader(command.mode,
        command.storage.input_retention, command.input(), input, IO_BUFFER_BYTES).map_err(storage_failure))?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(args, limits,
        &facts, cancellation.clone()).map_err(stage_failure))?;
    let host = host_limits(&session, &document, envelope).map_err(population_failure)?;
    let mode = command.mode;
    let job_id = command.storage.job_id;
    let materialize = command.storage.materialize;
    let task_name = command.task_name();
    let request = SourceJobRequest { root: command.storage.job_dir, key, job_id, limits: job,
        mode: super::super::owned_jobs::open_mode(mode, command.storage.input_retention).map_err(storage_failure)?,
        materialize };
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let progress = checked_stage(&session, || session.engine.job_int8_semantic_source_documents_scheduled(
        &model, factory, vocabulary, request, host, document.reduction_reserve_bytes(),
        prefill, team, reader, cancellation.clone()).map_err(host_failure))?;
    if let Some(cause) = cancellation.cause() { return Err(cancelled(cause)); }
    session.remaining().map_err(population_failure)?;
    let progress = checked_stage(&session, || super::super::owned_jobs::progress_report(
        progress, job_id, job, materialize, mode, task_name).map_err(storage_failure))?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &progress };
    let report = metadata(&response, &document, envelope);
    publish_report(&report, output, &|| session.remaining(), &cancellation)
}

fn same_admission(actual: &DocumentLimits, admitted: &DocumentLimits) -> bool {
    std::mem::discriminant(actual) == std::mem::discriminant(admitted)
        && actual.shared() == admitted.shared() && actual.encoding() == admitted.encoding()
        && actual.encoding_work() == admitted.encoding_work()
        && super::document::same_prefill(actual.prefill(), admitted.prefill())
        && actual.generation_mode() == admitted.generation_mode()
        && actual.execution() == admitted.execution()
}
fn host_limits(session: &Session, document: &DocumentLimits, envelope: JobEnvelope)
    -> Result<JobHostLimits, CandidateError> {
    Ok(JobHostLimits { native: session.native(document.common())?, transport: envelope.transport,
        preparation_reserve_bytes: envelope.preparation_bytes, io_reserve_bytes: envelope.io_bytes,
        journal_reserve_bytes: envelope.journal_bytes, serialization_reserve_bytes: envelope.serialization_bytes })
}
fn requirements(document: &DocumentLimits, options: &Int8SourceSemanticOptions,
    envelope: JobEnvelope, host: JobHostLimits, job: JobLimits, input: JobInputMemory)
    -> Result<Int8SourceSemanticDocumentJobRequirements, Failure> {
    int8_source_semantic_document_job_requirements(envelope.config, options,
        semantic_cli::judge_limits(options), envelope.review, document.encoding(), document.encoding_work(),
        envelope.work, host, job, input, document.reduction_reserve_bytes(), document.prefill(),
        (document.shared().compute.threads > 1).then_some(document.shared().compute.threads))
        .map_err(host_failure)
}
fn planner(facts: &ArtifactIdentity, document: &DocumentLimits, options: Int8SourceSemanticOptions,
    envelope: JobEnvelope, job: JobLimits)
    -> Result<(Int8SemanticSourceDocumentJobPlanner, Arc<ExtractionVocabulary>), Failure> {
    let (compiler, vocabulary) = super::document_corpus::planner_for_policy(facts, document,
        options, envelope.config, envelope.review, envelope.work)?;
    let planner = Int8SemanticSourceDocumentJobPlanner::new(compiler, job).map_err(batch_failure)?;
    Ok((planner, vocabulary))
}
fn check_factory(document: &DocumentLimits, options: &Int8SourceSemanticOptions,
    envelope: JobEnvelope, host: JobHostLimits, job: JobLimits, input: JobInputMemory,
    factory: &Int8SemanticSourceDocumentJobPlanner)
    -> Result<Int8SourceSemanticDocumentJobRequirements, Failure> {
    factory.check_job_limits(job).map_err(batch_failure)?;
    if !factory.matches_declaration(envelope.config, options, semantic_cli::judge_limits(options),
        envelope.review, document.encoding(), document.encoding_work(), envelope.work).map_err(batch_failure)? {
        return Err(Failure::usage("semantic_document_job_factory_mismatch"));
    }
    let actual = factory.batch_planner();
    int8_source_semantic_document_job_requirements(actual.config(), actual.options(),
        actual.judge_planning_limits(), actual.review_limits(), actual.document_encoding(),
        actual.encoding_work_limits(), actual.limits(), host, job, input,
        document.reduction_reserve_bytes(), document.prefill(),
        (document.shared().compute.threads > 1).then_some(document.shared().compute.threads)).map_err(host_failure)
}
fn minimum_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticDocumentJobRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<u64, CandidateError> {
    super::corpus::minimum_memory(args, limits, Int8SourceSemanticCorpusRequirements {
        native: quote.native, native_workspace_bytes: quote.native_workspace_bytes,
        preparation_bytes: quote.preparation_bytes, input_bytes: quote.input_bytes,
        output_bytes: quote.output_bytes, team_workspace_bytes: quote.team_workspace_bytes,
    }, prefill)
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticDocumentJobRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill)? > limits.memory_bytes { return Err(CandidateError::Memory); }
    Ok(())
}
fn metadata<'a, T: Serialize>(response: &'a T, document: &'a DocumentLimits, envelope: JobEnvelope)
    -> Metadata<'a, T> {
    let limits = document.shared();
    Metadata { response, protocol: command::PROTOCOL,
        execution: INT8_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION,
        durable_unit: "complete_original_document_with_generation_and_review",
        generation_mode: document.generation_mode(), generation_execution: document.execution(),
        same_model_correlated: true, calibration: SOURCE_SEMANTIC_CALIBRATION,
        evidence_scope: match envelope.config {
            Int8SemanticSourceDocumentConfig::Summary(_) => SEMANTIC_SUMMARY_DOCUMENT_SCOPE,
            Int8SemanticSourceDocumentConfig::Question(_) => SEMANTIC_QUESTION_DOCUMENT_SCOPE,
        },
        compute_threads: (limits.compute.threads > 1).then_some(limits.compute.threads),
        prefill_rows: document.prefill().map(|p| p.max_batch_rows),
        input_encoding: input_encoding::reported_policy(document.encoding()),
        document_encoding_work_limits: document.encoding_work(),
        invocation_encoding_work_limits: envelope.work.max_encoding_work,
        encoding_work_accounting: document.encoding_work().map(|_| SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING),
        native_work_accounting: "full-combined-declaration-per-durable-attempt-v1",
    }
}
#[derive(Serialize)]
struct Metadata<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    protocol: &'static str, execution: &'static str, durable_unit: &'static str,
    generation_mode: &'static str, generation_execution: &'static str,
    same_model_correlated: bool, calibration: &'static str, evidence_scope: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")] compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] document_encoding_work_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")] invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")] encoding_work_accounting: Option<&'static str>,
    native_work_accounting: &'static str,
}
#[cfg(test)] mod tests;
