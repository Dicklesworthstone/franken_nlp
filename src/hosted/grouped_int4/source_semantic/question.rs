//! Pure admission for complete source/question populations. The configured
//! question bound prices private storage before the first record is read.
use super::*;
use crate::{
    batch::source::grouped_int4::{question::{Int4QuestionDocumentBatchConfig,
        semantic::check_configuration}, document::semantic::corpus::{
            Int4SemanticSourceDocumentBatchLimits, original_capacity_bound}},
    hosted::corpus::CorpusLimits,
    tasks::{judge::grouped_int4::faithfulness_map::Int4FaithfulnessMapLimits,
        source_planning::grouped_int4::semantic::Int4SourceSemanticOptions},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

/// Complete generation, final-source review and output ownership for one
/// source/question pair. No private question or placeholder is allocated.
#[allow(clippy::too_many_arguments)]
pub fn int4_semantic_question_document_requirements(width: usize, config: Int4QuestionDocumentBatchConfig,
    options: &Int4SourceSemanticOptions, judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    work: Int4SemanticSourceDocumentBatchLimits, limits: Int4SemanticSourceDocumentHostLimits,
    compute_threads: Option<usize>) -> Result<Int4SemanticSourceDocumentRequirements, HostedError> {
    check_configuration(config, width, options, judge_planning, review, encoding, encoding_limits, work)
        .map_err(HostedError::BatchSetup)?;
    let passes = config.mapping.chunks.max_chunks.checked_add(config.continuation_passes())
        .ok_or(HostedError::Limits("INT4 semantic question permitted source passes"))? as u64;
    let generation = super::super::source_map::workspace::question_document_bytes(config, limits.reduction_reserve_bytes)?;
    let question = original_capacity_bound(config.max_question_bytes).map_err(HostedError::BatchSetup)? as u64;
    document::complete_document_requirements(width, config.budget, config.planning, config.mapping,
        passes, generation, question, options, judge_planning, review, encoding, encoding_limits, limits, compute_threads)
}

/// One bounded record frontier and complete ordered transport. Native state
/// is shared across the population; record count never multiplies its memory.
#[allow(clippy::too_many_arguments)]
pub fn int4_semantic_question_document_corpus_requirements(width: usize, config: Int4QuestionDocumentBatchConfig,
    options: &Int4SourceSemanticOptions, judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    work: Int4SemanticSourceDocumentBatchLimits, limits: CorpusLimits,
    reduction_reserve_bytes: u64, compute_threads: Option<usize>)
    -> Result<Int4SourceSemanticCorpusRequirements, HostedError> {
    if config.mapping.chunks.max_input_bytes != limits.transport.max_document_bytes
        || config.mapping.chunks.max_input_bytes.checked_add(config.max_question_bytes)
            .is_none_or(|bytes| bytes > limits.transport.max_line_bytes)
        || options.limits.max_output_bytes > limits.transport.max_output_line_bytes as u64
        || work.max_model_work.forward_positions > limits.transport.max_work.forward_positions
        || work.max_model_work.projected_logits > limits.transport.max_work.projected_logits {
        return Err(HostedError::Limits("INT4 semantic question complete population envelope"));
    }
    let transport = limits.reservation_bytes()?;
    let document = int4_semantic_question_document_requirements(width, config, options, judge_planning,
        review, encoding, encoding_limits, work, Int4SemanticSourceDocumentHostLimits {
            native: limits.native, preparation_reserve_bytes: limits.preparation_reserve_bytes,
            reduction_reserve_bytes }, compute_threads)?;
    let source_capacity = original_capacity_bound(config.mapping.chunks.max_input_bytes)
        .map_err(HostedError::BatchSetup)? as u64;
    let question_capacity = original_capacity_bound(config.max_question_bytes).map_err(HostedError::BatchSetup)? as u64;
    // Exact original allocations coexist with the consuming constructor's
    // active copies even after successful preparation and during physical join.
    let backup = sum(&[source_capacity, question_capacity])?;
    let logical = sum(&[config.mapping.chunks.max_input_bytes as u64, config.max_question_bytes as u64])?;
    let excess = backup.checked_sub(logical).ok_or(HostedError::Limits("INT4 semantic question input capacity"))?;
    let preparation_bytes = sum(&[document.preparation_bytes, backup, excess, 4096])?;
    let staging = transport.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT4 semantic question transport preparation"))?;
    let required = Int4SourceSemanticCorpusRequirements {
        native: document.native, workspace_bytes: document.workspace_bytes, preparation_bytes,
        input_bytes: sum(&[preparation_bytes, staging])?,
        output_reservation_bytes: document.output_reservation_bytes,
        team_workspace_bytes: document.team_workspace_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}

#[cfg(test)] mod tests;
