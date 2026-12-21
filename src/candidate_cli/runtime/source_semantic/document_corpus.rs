//! One admitted resident population of complete-document generation and review.
//! Fixed policy is read under the preparation owner; population and model IO
//! follow the complete declared quote. The hosted owner drains physical workers
//! before the terminal frame, retaining each complete original through its join.
use super::*;
use super::corpus::{batch_failure, cancelled, checked_stage, host_failure, minimum_memory, stage_failure};
use std::io::{BufRead, BufReader};
use crate::{
    batch::source::quantized::{
        question::{Int8QuestionDocumentBatchPlanner, semantic::SEMANTIC_QUESTION_DOCUMENT_SCOPE},
        summary::{Int8SummaryDocumentBatchPlanner, semantic::SEMANTIC_SUMMARY_DOCUMENT_SCOPE},
        semantic::document::{Int8SemanticSourceDocumentBatchPlanner, Int8SemanticSourceDocumentConfig,
            INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION,
            SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING}},
    candidate_cli::{
        batch::{CandidateWriter, IO_BUFFER_BYTES},
        source_semantic::{self as semantic_cli, document_corpus::{self as command,
            BatchEnvelope, Command as CorpusCommand, DocumentLimits}},
        stream::Failure},
    hosted::corpus::{CorpusLimits, source_semantic::{Int8SourceSemanticCorpusRequirements,
        document::int8_source_semantic_document_corpus_requirements}},
    tasks::{BuiltInTask, extract::ExtractionVocabulary,
        source_planning::quantized::semantic::{Int8SourceSemanticOptions,
            SOURCE_SEMANTIC_CALIBRATION}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};
use super::super::source_tasks;

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(
    command: CorpusCommand, admitted: DocumentLimits, mut input: R, output: W)
    -> Result<(), Failure> {
    let document = command.validate().map_err(semantic_cli::corpus::population_failure)?;
    if std::mem::discriminant(&document) != std::mem::discriminant(&admitted)
        || document.shared() != admitted.shared()
        || document.encoding() != admitted.encoding()
        || document.encoding_work() != admitted.encoding_work()
        || !super::document::same_prefill(document.prefill(), admitted.prefill())
        || document.generation_mode() != admitted.generation_mode()
        || document.execution() != admitted.execution() {
        return Err(Failure::usage("semantic_document_corpus_schedule_admission"));
    }
    let args = document.common();
    let limits = document.shared();
    let prefill = document.prefill();
    let session = Session::new_with_prefill(args, limits, prefill)
        .map_err(semantic_cli::corpus::population_failure)?;
    let text = session.read(command.semantic_options(), &mut input, semantic_cli::OPTIONS_BYTES)
        .map_err(semantic_cli::corpus::population_failure)?;
    let options = checked_stage(&session, || semantic_cli::parse_options(&text)
        .map_err(semantic_cli::corpus::population_failure))?;
    drop(text);
    let source_options = command.source_options().map(|path|
        session.read(path, &mut input, source::OPTIONS_BYTES)
            .map_err(semantic_cli::corpus::population_failure)).transpose()?;
    let envelope = checked_stage(&session, || command.policy_limits(&document, source_options.as_deref(), &options)
        .map_err(semantic_cli::corpus::population_failure))?;
    drop(source_options);
    let host = host_limits(&session, &document, envelope)
        .map_err(semantic_cli::corpus::population_failure)?;
    let quote = requirements(&document, &options, envelope, host)?;
    admit_memory(args, limits, quote, prefill).map_err(semantic_cli::corpus::population_failure)?;

    // Policy declarations already cover every original, map frontier, final
    // statement review, tokenizer reservation, output frame and physical team.
    // No corpus reader or model asset has been opened before this admission.
    let facts = checked_stage(&session, || session.facts_with_error_detail(args).map_err(stage_failure))?;
    let (planner, vocabulary) = checked_stage(&session, || planner(&facts, &document,
        options.clone(), envelope))?;
    let actual = check_factory(&document, &options, envelope, host, &planner)?;
    if actual != quote { return Err(Failure::usage("semantic_document_corpus_quote_mismatch")); }
    admit_memory(args, limits, actual, prefill).map_err(semantic_cli::corpus::population_failure)?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(args, limits, &facts,
        cancellation.clone()).map_err(stage_failure))?;
    let provenance = provenance(&command, &document, &facts, envelope);
    let writer = checked_stage(&session, || CandidateWriter::new(output, &provenance,
        envelope.transport.max_output_line_bytes, envelope.output_bytes)
            .map_err(semantic_cli::corpus::population_failure))?;
    let reader: Box<dyn BufRead + Send> = checked_stage(&session, || {
        if command.input().as_os_str() == "-" {
            Ok(Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input)) as Box<dyn BufRead + Send>)
        } else {
            let file = crate::local_io::open_document(command.input())
                .map_err(|_| semantic_cli::corpus::population_failure(CandidateError::Input))?;
            Ok(Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, file)) as Box<dyn BufRead + Send>)
        }
    })?;
    // Re-read the remaining deadline after fixed-policy/model/reader work;
    // the stream receives no renewed invocation allowance.
    let host = host_limits(&session, &document, envelope)
        .map_err(semantic_cli::corpus::population_failure)?;
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let summary = session.engine.corpus_int8_semantic_source_documents_scheduled(
        &model, planner, vocabulary, host, document.reduction_reserve_bytes(),
        prefill, team, reader, writer, cancellation.clone()).map_err(host_failure)?;
    if let Some(cause) = cancellation.cause() { return Err(cancelled(cause)); }
    session.remaining().map_err(semantic_cli::corpus::population_failure)?;
    command::completed(summary)
}

fn host_limits(session: &Session, document: &DocumentLimits, envelope: BatchEnvelope)
    -> Result<CorpusLimits, CandidateError> {
    Ok(CorpusLimits { native: session.native(document.common())?, transport: envelope.transport,
        preparation_reserve_bytes: document.shared().preparation_bytes,
        io_reserve_bytes: envelope.io_bytes })
}
fn requirements(document: &DocumentLimits, options: &Int8SourceSemanticOptions,
    envelope: BatchEnvelope, host: CorpusLimits) -> Result<Int8SourceSemanticCorpusRequirements, Failure> {
    int8_source_semantic_document_corpus_requirements(envelope.config, options,
        semantic_cli::judge_limits(options), envelope.review, document.encoding(),
        document.encoding_work(), envelope.work, host, document.reduction_reserve_bytes(),
        document.prefill(), (document.shared().compute.threads > 1).then_some(document.shared().compute.threads))
        .map_err(host_failure)
}

fn planner(facts: &ArtifactIdentity, document: &DocumentLimits,
    options: Int8SourceSemanticOptions, envelope: BatchEnvelope)
    -> Result<(Arc<Int8SemanticSourceDocumentBatchPlanner>, Arc<ExtractionVocabulary>), Failure> {
    planner_for_policy(facts, document, options, envelope.config, envelope.review, envelope.work)
}

/// One actual source/judge compiler construction serves resident and durable
/// complete-document routes; transport never changes its semantic policy.
pub(super) fn planner_for_policy(facts: &ArtifactIdentity, document: &DocumentLimits,
    options: Int8SourceSemanticOptions, config: Int8SemanticSourceDocumentConfig,
    review: crate::tasks::judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits,
    work: crate::batch::source::quantized::semantic::document::Int8SemanticSourceDocumentBatchLimits)
    -> Result<(Arc<Int8SemanticSourceDocumentBatchPlanner>, Arc<ExtractionVocabulary>), Failure> {
    let (source, vocabulary) = source_tasks::planner().map_err(semantic_cli::corpus::population_failure)?;
    let source = Arc::new(source);
    let registry = pinned_controls::pinned()
        .map_err(|_| semantic_cli::corpus::population_failure(CandidateError::Identity))?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or_else(|| semantic_cli::corpus::population_failure(CandidateError::Identity))?;
    let judge = Arc::new(JudgePlanner::pinned(controls, eos)
        .map_err(|_| semantic_cli::corpus::population_failure(CandidateError::Planning))?
        .with_document_encoding(document.encoding().clone())
        .map_err(|_| semantic_cli::corpus::population_failure(CandidateError::Planning))?);
    let judge_planning = semantic_cli::judge_limits(&options);
    let planner = match config {
        Int8SemanticSourceDocumentConfig::Summary(config) => {
            let identity = source_tasks::source_identity(facts, &source, BuiltInTask::Summarize)
                .map_err(semantic_cli::corpus::population_failure)?;
            let factory = Int8SummaryDocumentBatchPlanner::for_model(facts, source, identity, config)
                .map_err(batch_failure)?;
            let factory = match document.encoding_work() {
                Some(total) => factory.with_map_document_encoding(document.encoding().clone(), total)
                    .map_err(batch_failure)?,
                None => factory,
            };
            let identity = judge_identity(factory.execution_identity().clone(), &judge);
            Int8SemanticSourceDocumentBatchPlanner::summary(Arc::new(factory), judge, identity,
                judge_planning, options, review, work).map_err(batch_failure)?
        }
        Int8SemanticSourceDocumentConfig::Question(config) => {
            let identity = source_tasks::source_identity(facts, &source, BuiltInTask::Answer)
                .map_err(semantic_cli::corpus::population_failure)?;
            let factory = Int8QuestionDocumentBatchPlanner::for_model(facts, source, identity, config)
                .map_err(batch_failure)?;
            let factory = match document.encoding_work() {
                Some(total) => factory.with_map_document_encoding(document.encoding().clone(), total)
                    .map_err(batch_failure)?,
                None => factory,
            };
            let identity = judge_identity(factory.execution_identity().clone(), &judge);
            Int8SemanticSourceDocumentBatchPlanner::question(Arc::new(factory), judge, identity,
                judge_planning, options, review, work).map_err(batch_failure)?
        }
    };
    Ok((Arc::new(planner), Arc::new(vocabulary)))
}

fn judge_identity(
    mut identity: crate::execution_identity::ExecutionIdentity,
    judge: &JudgePlanner,
) -> crate::execution_identity::ExecutionIdentity {
    identity.task_spec = "judge-v1".to_owned();
    identity.tokenizer_digest = judge.tokenizer_digest();
    identity.template_digest = *judge.template_digest();
    identity
}

fn check_factory(document: &DocumentLimits, options: &Int8SourceSemanticOptions,
    envelope: BatchEnvelope, host: CorpusLimits, planner: &Int8SemanticSourceDocumentBatchPlanner)
    -> Result<Int8SourceSemanticCorpusRequirements, Failure> {
    let expected_policy = options.policy_digest()
        .map_err(|error| semantic_cli::corpus::population_failure(super::document::semantic_error(error)))?;
    let actual_policy = planner.options().policy_digest()
        .map_err(|error| semantic_cli::corpus::population_failure(super::document::semantic_error(error)))?;
    if planner.document_encoding() != document.encoding()
        || planner.encoding_work_limits() != document.encoding_work()
        || planner.limits().max_model_work != envelope.work.max_model_work
        || planner.limits().max_encoding_work != envelope.work.max_encoding_work
        || expected_policy != actual_policy
        || std::mem::discriminant(&planner.config()) != std::mem::discriminant(&envelope.config) {
        return Err(Failure::usage("semantic_document_corpus_factory_mismatch"));
    }
    int8_source_semantic_document_corpus_requirements(planner.config(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), host, document.reduction_reserve_bytes(),
        document.prefill(), (document.shared().compute.threads > 1).then_some(document.shared().compute.threads))
        .map_err(host_failure)
}

fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticCorpusRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill)? > limits.memory_bytes { return Err(CandidateError::Memory); }
    Ok(())
}

fn provenance<'a>(command: &CorpusCommand, document: &'a DocumentLimits,
    facts: &'a ArtifactIdentity, envelope: BatchEnvelope) -> Provenance<'a> {
    let limits = document.shared();
    let prefill = document.prefill();
    Provenance {
        protocol: command::PROTOCOL, schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", task: command.task_name(),
        execution: INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION,
        source_mode: "complete_document", generation_mode: document.generation_mode(),
        generation_execution: document.execution(), same_model_correlated: true,
        calibration: SOURCE_SEMANTIC_CALIBRATION, evidence_scope: match envelope.config {
            Int8SemanticSourceDocumentConfig::Summary(_) => SEMANTIC_SUMMARY_DOCUMENT_SCOPE,
            Int8SemanticSourceDocumentConfig::Question(_) => SEMANTIC_QUESTION_DOCUMENT_SCOPE,
        },
        model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id,
        compute_threads: (limits.compute.threads > 1).then_some(limits.compute.threads),
        prefill_rows: prefill.map(|p| p.max_batch_rows),
        input_encoding: input_encoding::reported_policy(document.encoding()),
        document_encoding_work_limits: document.encoding_work(),
        corpus_encoding_work_limits: envelope.work.max_encoding_work,
        encoding_work_accounting: document.encoding_work()
            .map(|_| SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING),
        native_work_accounting: "nonrefundable-complete-document-reservations-before-admission-v1",
        corpus_native_work_limits: envelope.work.max_model_work,
    }
}

#[derive(Serialize)]
struct Provenance<'a> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str,
    task: &'static str, execution: &'static str, source_mode: &'static str,
    generation_mode: &'static str, generation_execution: &'static str,
    same_model_correlated: bool, calibration: &'static str, evidence_scope: &'static str,
    model_id: &'a str, source_revision: &'a str, source_root_sha256: &'a str,
    logical_model_sha256: &'a str, quant_recipe: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")] compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] document_encoding_work_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")] corpus_encoding_work_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")] encoding_work_accounting: Option<&'static str>,
    native_work_accounting: &'static str,
    corpus_native_work_limits: crate::native_engine::strict_int8::Int8Work,
}

#[cfg(test)] mod tests;
