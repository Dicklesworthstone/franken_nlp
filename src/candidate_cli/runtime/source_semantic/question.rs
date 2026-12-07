//! One complete synthesized answer and original-source review under one owner.
use super::*;
use super::document::{batch_error, budget, checked_stage, host_error, review_error,
    same_prefill, semantic_error, stage_error};
use crate::{
    batch::source::quantized::question::{Int8QuestionDocumentBatchPlanner,
        semantic::{PreparedInt8SemanticQuestionDocument, Int8SemanticQuestionDocumentError}},
    candidate_cli::{question_corpus::{self as question_cli, QuestionDocumentLimits},
        source_semantic::{self as semantic_cli, question::QuestionSemanticDocumentCommand},
        runtime::source_tasks},
    hosted::{Int8SemanticQuestionDocumentHostLimits, Int8SemanticQuestionDocumentRequirements,
        int8_semantic_question_document_requirements},
    tasks::BuiltInTask,
};

pub(in crate::candidate_cli) fn execute(command: QuestionSemanticDocumentCommand,
    admitted: QuestionDocumentLimits, input: &mut impl Read, output: &mut impl Write)
    -> Result<(), CandidateError> {
    let document = command.validate()?;
    if document.shared != admitted.shared || document.encoding != admitted.encoding
        || document.encoding_work != admitted.encoding_work || !same_prefill(document.prefill, admitted.prefill) {
        return Err(CandidateError::Identity);
    }
    let args = &document.common;
    let limits = document.shared;
    let prefill = document.prefill;
    let session = Session::new_with_prefill(args, limits, prefill)?;
    let semantic_text = session.read(&command.semantic_options, input, semantic_cli::OPTIONS_BYTES)?;
    let options = checked_stage(&session, || semantic_cli::parse_options(&semantic_text))?;
    drop(semantic_text);
    let source_text = command.document.options.as_ref().map(|path|
        session.read(path, input, source::OPTIONS_BYTES)).transpose()?;
    let source_options = checked_stage(&session, || question_cli::parse_options(source_text.as_deref()))?;
    drop(source_text);
    let config = command.configuration(&document, source_options, &options)?;
    let review = command.review_limits(&document, &options)?;
    let envelope_bytes = QuestionSemanticDocumentCommand::envelope_bytes(&options)?;
    let mut host = Int8SemanticQuestionDocumentHostLimits {
        native: session.native(args)?, judge_planning: semantic_cli::judge_limits(&options), review,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: document.reduction_reserve_bytes,
    };
    let threads = (limits.compute.threads > 1).then_some(limits.compute.threads);
    let quote = int8_semantic_question_document_requirements(config, &options, &document.encoding,
        document.encoding_work, host, prefill, threads).map_err(host_error)?;
    let caller_output = (envelope_bytes as u64).checked_mul(2).ok_or(CandidateError::Memory)?;
    admit_memory(args, limits, quote, caller_output, prefill)?;
    let lease = session.engine.resources().acquire_lease();
    let _publication = lease.reserve(MemoryClass::JobBuffers, caller_output)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;

    // Admit generation, review, native, worker and publication storage before
    // opening either private original input or the selected model artifact.
    let question = session.read(&command.question, input, document.max_question_bytes)?;
    if !question.chars().any(|c| !c.is_whitespace()) { return Err(CandidateError::Input); }
    let source = session.read(&command.input, input, args.max_input_bytes)?;
    if source.is_empty() { return Err(CandidateError::Input); }
    let facts = checked_stage(&session, || session.facts_with_error_detail(args).map_err(stage_error))?;
    let (planner, vocabulary) = checked_stage(&session, source_tasks::planner)?;
    let identity = source_tasks::source_identity(&facts, &planner, BuiltInTask::Answer)?;
    let factory = Int8QuestionDocumentBatchPlanner::for_model(&facts, Arc::new(planner), identity, config)
        .map_err(batch_error)?;
    let factory = match document.encoding_work {
        Some(total) => factory.with_map_document_encoding(document.encoding.clone(), total).map_err(batch_error)?,
        None => factory,
    };
    if factory.document_encoding() != &document.encoding
        || factory.map_document_encoding_limits() != document.encoding_work {
        return Err(CandidateError::Identity);
    }
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or(CandidateError::Identity)?;
    let judge = checked_stage(&session, || Ok(Arc::new(JudgePlanner::pinned(controls, eos)
        .map_err(|_| CandidateError::Planning)?.with_document_encoding(document.encoding.clone())
        .map_err(|_| CandidateError::Planning)?)))?;
    let mut judge_identity = factory.execution_identity().clone();
    judge_identity.task_spec = "judge-v1".to_owned();
    judge_identity.tokenizer_digest = judge.tokenizer_digest();
    judge_identity.template_digest = *judge.template_digest();
    let option_digest = options.policy_digest().map_err(semantic_error)?;
    let prepared = checked_stage(&session, || PreparedInt8SemanticQuestionDocument::new(
        Arc::new(factory), source, question, judge, judge_identity, host.judge_planning,
        options, review, &mut session.control()).map_err(document_error))?;
    let actual = int8_semantic_question_document_requirements(*prepared.generation_config(),
        prepared.options(), prepared.input_encoding(), prepared.encoding_work_limits(),
        host, prefill, threads).map_err(host_error)?;
    if actual != quote || prepared.input_encoding() != &document.encoding
        || prepared.encoding_work_limits() != document.encoding_work
        || prepared.options().policy_digest().map_err(semantic_error)? != option_digest
        || prepared.source_bytes() == 0 || prepared.source_bytes() > args.max_input_bytes
        || prepared.source_capacity_bytes() > args.max_input_bytes.checked_add(1).ok_or(CandidateError::Memory)?
        || prepared.question_bytes() == 0 || prepared.question_bytes() > document.max_question_bytes
        || prepared.question_capacity_bytes() > document.max_question_bytes.checked_add(1).ok_or(CandidateError::Memory)? {
        return Err(CandidateError::Identity);
    }
    let expected = prepared.preflight_metadata();
    admit_memory(args, limits, actual, caller_output, prefill)?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(args, limits, &facts,
        cancellation.clone()).map_err(stage_error))?;
    host.native.run.max_elapsed = session.remaining()?;
    let vocabulary = Arc::new(vocabulary);
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(match prefill {
            None => session.engine.execute_int8_semantic_question_document(&model, prepared, vocabulary, host, cancellation.clone()),
            Some(prefill) => session.engine.execute_int8_semantic_question_document_layer_major(&model,
                prepared, vocabulary, host, prefill, cancellation.clone()),
        }.map_err(host_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match prefill {
            None => session.engine.execute_int8_semantic_question_document_with_threads(&model,
                prepared, vocabulary, host, kernel, limits.compute.threads, cancellation.clone()),
            Some(prefill) => session.engine.execute_int8_semantic_question_document_layer_major_with_threads(&model,
                prepared, vocabulary, host, kernel, limits.compute.threads, prefill, cancellation.clone()),
        }.map_err(host_error)?)
    };
    let check = || {
        if let Some(cause) = cancellation.cause() { return Err(CandidateError::cancelled(cause)); }
        session.remaining().map(|_| ())
    };
    check()?;
    expected.verify_completed_with_control(result.result(), &mut session.control()).map_err(document_error)?;
    check()?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: result.result() };
    let response = QuestionResponse { response: &response, source_mode: "complete_document",
        answer_mode: document.answer_mode(), generation_execution: document.execution(),
        answer_synthesis: document.synthesis, answer_hierarchy: document.hierarchy,
        prefill_rows: prefill.map(|limits| limits.max_batch_rows) };
    let response = compute::Response { response: &response, compute: result.compute() };
    // The actual source/question owner survives physical join; guarded complete
    // output and caller publication storage survive serialization/write/flush.
    publish_checked(&response, envelope_bytes, output, &check)
}

#[derive(Serialize)]
struct QuestionResponse<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    source_mode: &'static str, answer_mode: &'static str, generation_execution: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    answer_synthesis: Option<crate::tasks::source_planning::quantized::long::question::synthesis::QuestionSynthesisLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    answer_hierarchy: Option<crate::tasks::source_planning::quantized::long::question::synthesis::hierarchy::QuestionHierarchyLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
}

fn minimum_memory(args: &CandidateArgs, limits: Limits,
    quote: Int8SemanticQuestionDocumentRequirements, caller_output: u64, prefill: Option<Int8PrefillLimits>)
    -> Result<u64, CandidateError> {
    let native = Int8MemoryRequirement::for_context(args.context_tokens).map_err(|_| CandidateError::Arguments)?;
    let extra = prefill.map(Int8PrefillLimits::validate).transpose().map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let workspace = native.rope_bytes.checked_add(native.scratch_payload_bound)
        .and_then(|n| n.checked_add(64 * MIB)).and_then(|n| n.checked_add(extra)).ok_or(CandidateError::Memory)?;
    if quote.native != native || limits.kv_bytes != native.kv_bytes || quote.workspace_bytes != workspace
        || quote.team_workspace_bytes != limits.compute.workspace_bytes
        || limits.compute != args.compute.admit_prefill(prefill)? {
        return Err(CandidateError::Identity);
    }
    let execution = quote.total_bytes().map_err(host_error)?;
    [limits.preparation_bytes, caller_output, limits.weight_bytes, 192 * MIB,
        execution.max(64 * 1024), 65_536].into_iter()
        .try_fold(0_u64, |total, bytes| total.checked_add(bytes)).ok_or(CandidateError::Memory)
}
fn admit_memory(args: &CandidateArgs, limits: Limits,
    quote: Int8SemanticQuestionDocumentRequirements, caller_output: u64, prefill: Option<Int8PrefillLimits>)
    -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, caller_output, prefill)? > limits.memory_bytes {
        return Err(CandidateError::Memory);
    }
    Ok(())
}

pub(super) fn document_error(error: Int8SemanticQuestionDocumentError) -> CandidateError {
    if let Some(cause) = error.cancellation() { return CandidateError::cancelled(cause); }
    match error {
        Int8SemanticQuestionDocumentError::Contract => CandidateError::Arguments,
        Int8SemanticQuestionDocumentError::WorkBudget | Int8SemanticQuestionDocumentError::ClaimBudget
            | Int8SemanticQuestionDocumentError::OutputBudget => budget(),
        Int8SemanticQuestionDocumentError::Allocation => CandidateError::Memory,
        Int8SemanticQuestionDocumentError::Accounting | Int8SemanticQuestionDocumentError::Serialization
            | Int8SemanticQuestionDocumentError::AlreadyExecuted => CandidateError::Execution,
        Int8SemanticQuestionDocumentError::Cancelled(cause) => CandidateError::cancelled(cause),
        Int8SemanticQuestionDocumentError::Source(error) => batch_error(error),
        Int8SemanticQuestionDocumentError::Semantic(error) => semantic_error(error),
        Int8SemanticQuestionDocumentError::Judge(error) => review_error(error),
    }
}

#[cfg(test)] mod tests;
