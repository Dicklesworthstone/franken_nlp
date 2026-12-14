//! Pure admission for durable private-question documents. Both public job
//! variants share the parent runtime and its physical-lifetime owner.
use super::*;

/// Quote complete source/question preparation, final review and durable
/// storage before private population, retained storage, key or model IO.
#[allow(clippy::too_many_arguments)]
pub fn int4_semantic_question_document_job_requirements(width: usize, config: Int4QuestionDocumentBatchConfig,
    options: &Int4SourceSemanticOptions, judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    work: Int4SemanticSourceDocumentBatchLimits, limits: JobHostLimits, job: JobLimits,
    input: JobInputMemory, reduction_reserve_bytes: u64, compute_threads: Option<usize>)
    -> Result<Int4SemanticSourceDocumentJobRequirements, HostedJobError> {
    question_durable::check_declaration(config, options, encoding, encoding_limits, work, job)
        .map_err(HostedError::BatchSetup)?;
    let buffers = limits.required_buffer_bytes_for_input(job, input)?;
    let document = super::super::super::int4_semantic_question_document_requirements(width, config,
        options, judge_planning, review, encoding, encoding_limits, work,
        Int4SemanticSourceDocumentHostLimits { native: limits.native,
            preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
        compute_threads)?;
    let source = original_capacity_bound(config.mapping.chunks.max_input_bytes)
        .map_err(HostedError::BatchSetup)? as u64;
    let question = original_capacity_bound(config.max_question_bytes).map_err(HostedError::BatchSetup)? as u64;
    let backup = sum(&[source, question])?;
    let logical = sum(&[config.mapping.chunks.max_input_bytes as u64, config.max_question_bytes as u64])?;
    let excess = backup.checked_sub(logical)
        .ok_or(HostedError::Limits("INT4 semantic question job input capacity"))?;
    // Exact original allocations coexist with the consuming preparation's
    // active source/question copies. The comprehensive generation recipe is
    // owned in addition to simultaneous serialized and canonical buffers.
    let recipe = INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_RECIPE_BYTES as u64;
    let preparation_bytes = sum(&[document.preparation_bytes, backup, excess, 4096, recipe, recipe, recipe])?;
    let staging = buffers.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT4 semantic question job preparation arithmetic"))?;
    let required = Int4SemanticSourceDocumentJobRequirements {
        native: document.native, workspace_bytes: document.workspace_bytes, preparation_bytes,
        input_bytes: sum(&[preparation_bytes, staging])?,
        output_reservation_bytes: document.output_reservation_bytes,
        team_workspace_bytes: document.team_workspace_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}
pub(super) fn planner_requirements(planner: &Int4SemanticQuestionDocumentBatchPlanner, limits: JobHostLimits,
    job: JobLimits, input: JobInputMemory, reduction_reserve_bytes: u64, threads: Option<usize>)
    -> Result<Int4SemanticSourceDocumentJobRequirements, HostedJobError> {
    int4_semantic_question_document_job_requirements(planner.group_width(), *planner.config(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, job, input, reduction_reserve_bytes, threads)
}

pub(super) fn check_request(planner: &Int4SemanticQuestionDocumentBatchPlanner,
    required: Int4SemanticSourceDocumentJobRequirements, job: JobLimits,
    request: &Int4SemanticSourceDocumentAdmission<'_>) -> Result<(), BatchItemFailure> {
    planner.verify_prepared(request.prepared)?;
    let p = request.prepared;
    let config = planner.config();
    let source = config.mapping.chunks.max_input_bytes;
    let source_capacity = original_capacity_bound(source).map_err(BatchItemFailure::fatal)?;
    let question_capacity = original_capacity_bound(config.max_question_bytes).map_err(BatchItemFailure::fatal)?;
    if p.group_width() != planner.group_width()
        || p.factory().execution_identity() != planner.base_execution_identity()
        || p.judge_identity() != planner.judge_identity()
        || request.kv_reservation_bytes != required.native.kv_bytes
        || required.native.kv_bytes != config.budget.max_kv_bytes
        || p.options().max_model_work != planner.options().max_model_work
        || !fits(p.source_reserved_work(), p.options().max_model_work)
        || !nonzero(p.source_reserved_work())
        || p.reserved_mask_visits() > job.max_work.mask_node_visits
        || p.source_bytes() == 0 || p.source_bytes() > source
        || p.question_bytes() == 0 || p.question_bytes() > config.max_question_bytes
        || p.source_bytes().checked_add(p.question_bytes()).is_none_or(|bytes| bytes > job.max_input_bytes_per_item)
        || p.source_capacity_bytes() > source_capacity
        || p.factory().retained_defaults_bytes().map_err(BatchItemFailure::fatal)? > question_capacity as u64
        || p.input_encoding() != planner.document_encoding()
        || p.encoding_work_limits() != planner.encoding_work_limits() {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    if p.max_result_bytes() != planner.max_result_bytes()
        || p.max_result_bytes() > required.output_reservation_bytes
        || p.max_result_bytes() > job.max_result_bytes as u64 {
        return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
    }
    p.input_encoding_work().map_err(|error| match error.cancellation() {
        Some(cause) => BatchItemFailure::fatal(crate::batch::BatchFault::cancelled(cause)),
        None => BatchItemFailure::fatal(BatchCode::Admission),
    })?;
    Ok(())
}

#[cfg(test)] mod tests;
