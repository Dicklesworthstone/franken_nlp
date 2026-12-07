//! One complete summary and all final-bullet reviews under one admitted owner.
use super::*;
use crate::{
    batch::{BatchCode, BatchFault, source::quantized::summary::{Int8SummaryDocumentBatchPlanner,
        semantic::{PreparedInt8SemanticSummaryDocument, Int8SemanticSummaryDocumentError}}},
    candidate_cli::{summary_corpus::{self as summary_cli, SummaryDocumentLimits},
        source_semantic::{self as semantic_cli, document::SummarySemanticDocumentCommand},
        runtime::source_tasks::{self, SessionStageError}},
    hosted::{Int8SemanticSummaryDocumentHostLimits, Int8SemanticSummaryDocumentRequirements,
        int8_semantic_summary_document_requirements},
    native_engine::lmhead::scoring::ScoringError,
    tasks::{BuiltInTask, judge::{FaithfulnessAggregationError, JudgeError,
            quantized::{Int8JudgeError, faithfulness_map::Int8FaithfulnessMapError}},
        mapreduce::MapReduceError},
};

pub(in crate::candidate_cli) fn execute(command: SummarySemanticDocumentCommand,
    admitted: SummaryDocumentLimits, input: &mut impl Read, output: &mut impl Write)
    -> Result<(), CandidateError> {
    let document = command.validate()?;
    if document.shared != admitted.shared || document.encoding != admitted.encoding
        || document.encoding_work != admitted.encoding_work || !same_prefill(document.prefill, admitted.prefill) {
        return Err(CandidateError::Identity);
    }
    let args = &document.common;
    let limits = document.shared;
    let prefill = document.prefill;
    // The caller preparation owner precedes every fixed policy, original
    // source, native factory and output allocation. It survives publication.
    let session = Session::new_with_prefill(args, limits, prefill)?;
    let semantic_text = session.read(&command.semantic_options, input, semantic_cli::OPTIONS_BYTES)?;
    let options = checked_stage(&session, || semantic_cli::parse_options(&semantic_text))?;
    drop(semantic_text);
    let source_text = command.document.options.as_ref().map(|path|
        session.read(path, input, source::OPTIONS_BYTES)).transpose()?;
    let source_options = checked_stage(&session, || summary_cli::parse_options(source_text.as_deref()))?;
    drop(source_text);
    let config = command.configuration(&document, source_options, &options)?;
    let review = command.review_limits(&document, &options)?;
    let envelope_bytes = SummarySemanticDocumentCommand::envelope_bytes(&options)?;
    let mut host = Int8SemanticSummaryDocumentHostLimits {
        native: session.native(args)?, judge_planning: semantic_cli::judge_limits(&options), review,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: document.reduction_reserve_bytes,
    };
    let threads = (limits.compute.threads > 1).then_some(limits.compute.threads);
    let quote = int8_semantic_summary_document_requirements(config, &options, &document.encoding,
        document.encoding_work, host, prefill, threads).map_err(host_error)?;
    let caller_output = (envelope_bytes as u64).checked_mul(2).ok_or(CandidateError::Memory)?;
    admit_memory(args, limits, quote, caller_output, prefill)?;
    let lease = session.engine.resources().acquire_lease();
    let _publication = lease.reserve(MemoryClass::JobBuffers, caller_output)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;

    // No original-source or model IO precedes the complete declared generation,
    // review, native cache, tokenizer, worker and publication admission above.
    let source = session.read(&command.input, input, args.max_input_bytes)?;
    if source.is_empty() { return Err(CandidateError::Input); }
    let facts = checked_stage(&session, || session.facts_with_error_detail(args).map_err(stage_error))?;
    let (planner, vocabulary) = checked_stage(&session, source_tasks::planner)?;
    let identity = source_tasks::source_identity(&facts, &planner, BuiltInTask::Summarize)?;
    let factory = Int8SummaryDocumentBatchPlanner::for_model(&facts, Arc::new(planner), identity, config)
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
    let prepared = checked_stage(&session, || PreparedInt8SemanticSummaryDocument::new(
        Arc::new(factory), source, judge, judge_identity, host.judge_planning,
        options, review, &mut session.control()).map_err(document_error))?;
    let actual = int8_semantic_summary_document_requirements(*prepared.generation_config(),
        prepared.options(), prepared.input_encoding(), prepared.encoding_work_limits(),
        host, prefill, threads).map_err(host_error)?;
    if actual != quote || prepared.input_encoding() != &document.encoding
        || prepared.encoding_work_limits() != document.encoding_work
        || prepared.options().policy_digest().map_err(semantic_error)? != option_digest
        || prepared.source_bytes() == 0 || prepared.source_bytes() > args.max_input_bytes
        || prepared.source_capacity_bytes() > args.max_input_bytes.checked_add(1).ok_or(CandidateError::Memory)? {
        return Err(CandidateError::Identity);
    }
    // This opaque receipt binds the unchanged root summary, exact source
    // coordinates, complete bullet order and generation/review work together.
    let expected = prepared.preflight_metadata();
    admit_memory(args, limits, actual, caller_output, prefill)?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(args, limits, &facts,
        cancellation.clone()).map_err(stage_error))?;
    host.native.run.max_elapsed = session.remaining()?;
    let vocabulary = Arc::new(vocabulary);
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(match prefill {
            None => session.engine.execute_int8_semantic_summary_document(&model, prepared, vocabulary, host, cancellation.clone()),
            Some(prefill) => session.engine.execute_int8_semantic_summary_document_layer_major(&model,
                prepared, vocabulary, host, prefill, cancellation.clone()),
        }.map_err(host_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match prefill {
            None => session.engine.execute_int8_semantic_summary_document_with_threads(&model,
                prepared, vocabulary, host, kernel, limits.compute.threads, cancellation.clone()),
            Some(prefill) => session.engine.execute_int8_semantic_summary_document_layer_major_with_threads(&model,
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
    let response = SummaryResponse { response: &response, source_mode: "complete_document",
        summary_mode: document.summary_mode(), generation_execution: document.execution(),
        summary_synthesis: document.synthesis.map(summary_cli::SynthesisPolicy::from),
        summary_hierarchy: document.hierarchy, prefill_rows: prefill.map(|limits| limits.max_batch_rows) };
    let response = compute::Response { response: &response, compute: result.compute() };
    // Combined output guards, caller preparation and explicit publication
    // storage remain live through canonical serialization, writing and flush.
    publish_checked(&response, envelope_bytes, output, &check)
}

#[derive(Serialize)]
struct SummaryResponse<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    source_mode: &'static str, summary_mode: &'static str, generation_execution: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary_synthesis: Option<summary_cli::SynthesisPolicy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary_hierarchy: Option<crate::tasks::source_planning::quantized::long::summary::synthesis::hierarchy::SummaryHierarchyLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
}

pub(super) fn same_prefill(a: Option<Int8PrefillLimits>, b: Option<Int8PrefillLimits>) -> bool {
    a.map(|v| (v.max_batch_rows, v.max_extra_scratch_bytes))
        == b.map(|v| (v.max_batch_rows, v.max_extra_scratch_bytes))
}
fn minimum_memory(args: &CandidateArgs, limits: Limits,
    quote: Int8SemanticSummaryDocumentRequirements, caller_output: u64, prefill: Option<Int8PrefillLimits>)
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
    quote: Int8SemanticSummaryDocumentRequirements, caller_output: u64, prefill: Option<Int8PrefillLimits>)
    -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, caller_output, prefill)? > limits.memory_bytes {
        return Err(CandidateError::Memory);
    }
    Ok(())
}
pub(super) fn checked_stage<T>(session: &Session, stage: impl FnOnce() -> Result<T, CandidateError>)
    -> Result<T, CandidateError> {
    check_stage(stage, || session.remaining().map(|_| ()))
}
fn check_stage<T>(stage: impl FnOnce() -> Result<T, CandidateError>,
    mut check: impl FnMut() -> Result<(), CandidateError>) -> Result<T, CandidateError> {
    check()?;
    let result = stage();
    let terminal = check();
    if result.as_ref().err().is_some_and(|error| error.cancellation().is_some()) { return result; }
    terminal?; result
}
pub(super) fn stage_error(error: SessionStageError) -> CandidateError {
    match error {
        SessionStageError::Setup(error) => error,
        SessionStageError::Artifact(error) => crate::candidate_cli::failure::artifact(error),
        SessionStageError::Host(error) => host_error(error),
    }
}
pub(super) fn budget() -> CandidateError { CandidateError::classified(ErrorCode::BudgetOrTimeout) }
pub(super) fn batch_error(error: BatchFault) -> CandidateError {
    if let Some(cause) = error.cancellation { return CandidateError::cancelled(cause); }
    match error.code {
        BatchCode::InvalidLimits | BatchCode::Planning => CandidateError::Arguments,
        BatchCode::Admission | BatchCode::Allocation => CandidateError::Memory,
        BatchCode::LineLimit | BatchCode::DocumentLimit | BatchCode::EpochIdLimit | BatchCode::InputLimit
            | BatchCode::RequestLimit | BatchCode::OutputLineLimit | BatchCode::OutputLimit | BatchCode::WorkLimit => budget(),
        BatchCode::InvalidUtf8 | BatchCode::InvalidJson | BatchCode::InvalidEnvelope
            | BatchCode::InvalidId | BatchCode::DuplicateId | BatchCode::InputIo => CandidateError::Input,
        BatchCode::OutputIo => CandidateError::Output,
        _ => CandidateError::Execution,
    }
}
fn document_error(error: Int8SemanticSummaryDocumentError) -> CandidateError {
    if let Some(cause) = error.cancellation() { return CandidateError::cancelled(cause); }
    match error {
        Int8SemanticSummaryDocumentError::Contract => CandidateError::Arguments,
        Int8SemanticSummaryDocumentError::WorkBudget | Int8SemanticSummaryDocumentError::ClaimBudget
            | Int8SemanticSummaryDocumentError::OutputBudget => budget(),
        Int8SemanticSummaryDocumentError::Allocation => CandidateError::Memory,
        Int8SemanticSummaryDocumentError::Accounting | Int8SemanticSummaryDocumentError::Serialization
            | Int8SemanticSummaryDocumentError::AlreadyExecuted => CandidateError::Execution,
        Int8SemanticSummaryDocumentError::Cancelled(cause) => CandidateError::cancelled(cause),
        Int8SemanticSummaryDocumentError::Source(error) => batch_error(error),
        Int8SemanticSummaryDocumentError::Semantic(error) => semantic_error(error),
        Int8SemanticSummaryDocumentError::Judge(error) => review_error(error),
    }
}
pub(super) fn semantic_error(error: Int8SourceSemanticError) -> CandidateError {
    match error {
        Int8SourceSemanticError::Contract => CandidateError::Arguments,
        Int8SourceSemanticError::InputMismatch => CandidateError::Identity,
        Int8SourceSemanticError::WorkBudget | Int8SourceSemanticError::ClaimBudget => budget(),
        Int8SourceSemanticError::Allocation => CandidateError::Memory,
        Int8SourceSemanticError::Accounting | Int8SourceSemanticError::Serialization => CandidateError::Execution,
        Int8SourceSemanticError::Cancelled(cause) => CandidateError::cancelled(cause),
        Int8SourceSemanticError::Source(error) => source_error(error),
        Int8SourceSemanticError::Judge(error) => judge_error(error),
    }
}
fn source_error(error: crate::tasks::source_planning::quantized::Int8SourceError) -> CandidateError {
    use crate::tasks::{extract::{ExtractError, quantized::Int8ExtractError},
        source_planning::{SourcePlanningError, quantized::Int8SourceError}, summarize::SummaryError};
    match error {
        Int8SourceError::Planning(SourcePlanningError::InputBudget | SourcePlanningError::ContextBudget) => budget(),
        Int8SourceError::Planning(SourcePlanningError::Extraction(error)
            | SourcePlanningError::Summary(SummaryError::Extraction(error)))
        | Int8SourceError::Extraction(Int8ExtractError::Extraction(error)) => match error {
            ExtractError::Contract("cumulative source encoding budget exceeded"
                | "source encoding work budget exceeded" | "source context token budget exceeded"
                | "source token budget exceeded" | "source encoding byte budget exceeded"
                | "source and context exceed aggregate byte or token budget") => budget(),
            error => CandidateError::from(HostedError::Extraction(Int8ExtractError::Extraction(error))),
        },
        error => crate::candidate_cli::failure::source(error),
    }
}
fn source_map_error(error: crate::tasks::source_planning::quantized::long::Int8SourceMapError) -> CandidateError {
    use crate::tasks::{mapreduce::ExecutionError, source_planning::quantized::long::Int8SourceMapError};
    if let Some(cause) = error.cancellation() { return CandidateError::cancelled(cause); }
    match error {
        Int8SourceMapError::InvalidLimits => CandidateError::Arguments,
        Int8SourceMapError::EmptySource => CandidateError::Input,
        Int8SourceMapError::WorkLimit => budget(),
        Int8SourceMapError::Admission | Int8SourceMapError::Allocation => CandidateError::Memory,
        Int8SourceMapError::Chunk(error) => chunk_error(error),
        Int8SourceMapError::Source(error) | Int8SourceMapError::Reduction(ExecutionError::Task { source: error, .. }) =>
            source_error(error),
        Int8SourceMapError::Reduction(error) => match error {
            ExecutionError::InvalidLimits | ExecutionError::InvalidPolicy => CandidateError::Arguments,
            ExecutionError::EmptySource => CandidateError::Input,
            ExecutionError::WorkBudget | ExecutionError::ValueBudget | ExecutionError::LiveValueBudget
                | ExecutionError::TotalValueBudget | ExecutionError::ResultBudget => budget(),
            ExecutionError::AllocationRefused => CandidateError::Memory,
            ExecutionError::Checkpoint(error) => chunk_error(error),
            _ => CandidateError::Execution,
        },
    }
}
fn chunk_error(error: MapReduceError) -> CandidateError {
    match error {
        MapReduceError::InvalidLimits => CandidateError::Arguments,
        MapReduceError::InputBudget | MapReduceError::ChunkBudget | MapReduceError::TokenBudget
            | MapReduceError::TokenizerBudget => budget(),
        MapReduceError::AllocationRefused => CandidateError::Memory,
        _ => CandidateError::Execution,
    }
}
pub(super) fn review_error(error: Int8FaithfulnessMapError) -> CandidateError {
    match error {
        Int8FaithfulnessMapError::Limits => CandidateError::Arguments,
        Int8FaithfulnessMapError::EmptySource => CandidateError::Input,
        Int8FaithfulnessMapError::Work | Int8FaithfulnessMapError::Output => budget(),
        Int8FaithfulnessMapError::Admission | Int8FaithfulnessMapError::Allocation => CandidateError::Memory,
        Int8FaithfulnessMapError::Serialization => CandidateError::Execution,
        Int8FaithfulnessMapError::Chunk(error) => chunk_error(error),
        Int8FaithfulnessMapError::Judge(error) => judge_error(error),
        Int8FaithfulnessMapError::Aggregation(error) => match error {
            FaithfulnessAggregationError::Policy => CandidateError::Arguments,
            FaithfulnessAggregationError::Allocation => CandidateError::Memory,
            FaithfulnessAggregationError::Cancelled(cause) => CandidateError::cancelled(cause),
            FaithfulnessAggregationError::Coverage | FaithfulnessAggregationError::Result | FaithfulnessAggregationError::Evidence =>
                CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        },
    }
}
fn judge_error(error: Int8JudgeError) -> CandidateError {
    use crate::native_engine::strict_int8::scoring::Int8ScoringError;
    match error {
        Int8JudgeError::Cancelled(cause) => CandidateError::cancelled(cause),
        Int8JudgeError::Identity => CandidateError::Identity,
        Int8JudgeError::WorkBudget => budget(),
        Int8JudgeError::Accounting => CandidateError::Execution,
        Int8JudgeError::Native(error) => CandidateError::from(HostedError::Native(error)),
        Int8JudgeError::Task(error) => match error {
            JudgeError::Contract(_) => CandidateError::Arguments,
            JudgeError::Limit(_) => budget(),
            JudgeError::Scoring(error) => scoring_error(error),
            JudgeError::InvalidScores => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
            JudgeError::AllocationRefused => CandidateError::Memory,
            JudgeError::Serialization => CandidateError::Execution,
            JudgeError::Cancelled(cause) => CandidateError::cancelled(cause),
        },
        Int8JudgeError::Scoring(error) => match error {
            Int8ScoringError::Input => CandidateError::Arguments,
            Int8ScoringError::Identity => CandidateError::Identity,
            Int8ScoringError::Allocation => CandidateError::Memory,
            Int8ScoringError::OutputBudget => budget(),
            Int8ScoringError::Scoring(error) => scoring_error(error),
            Int8ScoringError::Native(error) => CandidateError::from(HostedError::Native(error)),
            _ => CandidateError::Execution,
        },
    }
}
fn scoring_error(error: ScoringError) -> CandidateError {
    match error {
        ScoringError::LimitExceeded(_) => budget(),
        ScoringError::AllocationRefused => CandidateError::Memory,
        _ => CandidateError::Execution,
    }
}
pub(super) fn host_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::SemanticSummaryDocument(error) => document_error(error),
        HostedError::SemanticQuestionDocument(error) => super::question::document_error(error),
        HostedError::SourceSemantic(error) => semantic_error(error),
        HostedError::SourceMap(error) => source_map_error(error),
        HostedError::Source(error) => source_error(error),
        HostedError::FaithfulnessMap(error) => review_error(error),
        HostedError::Judge(error) => judge_error(error),
        HostedError::BatchSetup(error) => batch_error(error),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_error(*error),
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    return CandidateError::Classified { code: host_error(*error).code(), cancellation: Some(stop.kind) };
                }
            }
            CandidateError::cancelled(stop.kind)
        }
        other => CandidateError::from(other),
    }
}

#[cfg(test)] mod tests;
