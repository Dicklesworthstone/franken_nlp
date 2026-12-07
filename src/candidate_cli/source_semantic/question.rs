//! Final synthesized QA reviewed against the complete unchanged original source.
use super::*;
use super::document::{ReviewArgs, meet, scale_verification};
use crate::{
    batch::source::quantized::question::Int8QuestionDocumentBatchConfig,
    candidate_cli::question_corpus::{self as question_cli, QuestionDocumentArgs, QuestionDocumentLimits},
    tasks::{answer::AnswerOptions, judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits},
    tokenizer::untrusted::{SafeBpeLimits, SafeBpeWork},
};

pub(crate) struct QuestionSemanticDocumentCommand {
    pub(in crate::candidate_cli) input: PathBuf,
    pub(in crate::candidate_cli) question: PathBuf,
    pub(in crate::candidate_cli) document: QuestionDocumentArgs,
    pub(in crate::candidate_cli) semantic_options: PathBuf,
    review: ReviewArgs,
}

#[derive(Args)]
struct RequestArgs {
    /// Complete original UTF-8 source; '-' reads stdin without trimming.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Exact private question in a local UTF-8 file; '-' is not accepted.
    #[arg(long, value_name = "FILE")]
    question: PathBuf,
    /// Fixed Int8SourceSemanticOptions JSON with experimental_opt_in=true.
    #[arg(long, value_name = "FILE")]
    semantic_options: PathBuf,
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    let mut command = question_cli::document_definition(ReviewArgs::augment_args(RequestArgs::augment_args(
        clap::Command::new("answer-semantic-map")
            .about("Synthesize a complete-document answer and review it against all original source")
            .long_about(concat!(
                "Losslessly map one complete UTF-8 document with its unchanged private question, then synthesize one final cited answer. ",
                "Explicit --synthesize-answer is required; --hierarchical-answer permits existing quotation-selection passes. ",
                "The final canonical question/answer claim is reviewed against ALL original-source chunks and their evidence windows, ",
                "including potential counterevidence outside the quotations selected for synthesis. ",
                "The complete answer, source citations and generation transcripts remain unchanged beside review diagnostics. ",
                "Generation reservations and review share the semantic options' five native-work ceilings; no phase or chunk renews them. ",
                "One resident model, native context, deadline and optional persistent worker team cover discovery, synthesis and review. ",
                "All generation and review heads use full-vocabulary projection. ",
                "Combined success requires complete source coverage, bounded results and successful final write/flush. ",
                "Reviews are uncalibrated, same-model-correlated second reads and do not repair, accept or certify the answer.")))))
        .mut_arg("synthesize_answer", |arg| arg.required(true))
        .mut_arg("max_input_bytes", |arg| arg.help("Maximum bytes in the COMPLETE original document; semantic max_source_bytes must cover this declaration"))
        .mut_arg("max_question_bytes", |arg| arg.help("Exact private question byte ceiling; semantic claim limits must also accommodate the canonical final question/answer claim"))
        .mut_arg("max_result_bytes", |arg| arg.help("Constrained result bytes for EACH generation pass; --max-map-result-bytes bounds the complete answer and transcripts"))
        .mut_arg("max_map_result_bytes", |arg| arg.help("Complete original answer and generation transcripts; semantic limits.max_output_bytes additionally bounds the combined reviewed result"))
        .mut_arg("options", |arg| arg.help("Fixed complete AnswerOptions JSON for discovery and synthesis; defaults when omitted"))
        .mut_arg("semantic_options", |arg| arg.help("Explicit Int8SourceSemanticOptions JSON; work, claim and output limits cover the complete combined operation"))
        .mut_arg("review_max_chunks", |arg| arg.help("Maximum lossless original-source chunks for the final canonical question/answer review"))
        .mut_arg("compute_threads", |arg| arg.help("One persistent INT8 team, 1..=64, across all generation and full-source review heads"))
        .mut_arg("max_checkpoints", |arg| arg.help("Cooperative checkpoint ceiling across the COMPLETE generation and review invocation"))
        .mut_arg("max_tokenizer_pair_checks", |arg| arg.help("Safe-BPE pair comparisons per source encoding or COMPLETE question/answer review preparation; an additional invocation ledger covers all phases"))
        .mut_arg("max_tokenizer_pair_bytes", |arg| arg.help("Safe-BPE examined bytes per source encoding or COMPLETE question/answer review preparation; the invocation ledger never renews"))
        .after_long_help(concat!(
            "Only the final synthesized answer is reviewed. The question is part of the claim, never source evidence. ",
            "An abstained answer, no collected evidence or exhausted hierarchical evidence is explicitly not_checked. ",
            "Review does not establish single-context equivalence, independent factual proof or exhaustive discovery of relevant evidence. ",
            "No sampling, selected-row generation, cohort scheduling, job storage or retries are accepted. ",
            "Compact input is explicit. The input/token policy bounds each source encoding and the COMPLETE review preparation to 1 MiB, ",
            "including claim/source probes and every head; user pair-work caps have the same scope. ",
            "One additional nonrenewable --max-total-tokenizer-* ledger covers preparation, rejected probes, reconstruction, ",
            "every synthesis pass and full-source review. ",
            "The declared memory frontier is admitted after bounded fixed-policy reads and before original source, question or model IO. ",
            "Original source and question survive physical worker join; combined output reservations survive checked publication."));
    for name in ["max_total_tokenizer_input_bytes", "max_total_tokenizer_output_tokens",
        "max_total_tokenizer_pair_checks", "max_total_tokenizer_pair_bytes"] {
        command = command.mut_arg(name, |arg| arg.help(
            "One nonrenewable tokenizer allowance across complete question/source preparation, reconstruction, all synthesis passes and final-answer review; safe-bpe-v1 only"));
    }
    command
}

impl QuestionSemanticDocumentCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let request = RequestArgs::from_arg_matches(matches)?;
        Ok(Self { input: request.input, question: request.question, semantic_options: request.semantic_options,
            document: QuestionDocumentArgs::from_matches(matches)?, review: ReviewArgs::from_arg_matches(matches)? })
    }

    pub(in crate::candidate_cli) fn validate(&self) -> Result<QuestionDocumentLimits, CandidateError> {
        local_options_path(&self.question)?;
        admit_document(&self.document, self.input.clone(), &self.semantic_options, &self.review)
    }

    pub(in crate::candidate_cli) fn configuration(&self, document: &QuestionDocumentLimits,
        source_options: AnswerOptions, options: &Int8SourceSemanticOptions)
        -> Result<Int8QuestionDocumentBatchConfig, CandidateError> {
        configuration_for_document(&self.document, document, source_options, options)
    }

    pub(in crate::candidate_cli) fn review_limits(&self, document: &QuestionDocumentLimits,
        options: &Int8SourceSemanticOptions) -> Result<Int8FaithfulnessMapLimits, CandidateError> {
        self.review.limits(document.common.context_tokens, document.shared.kv_bytes,
            document.common.max_input_bytes, options)
    }

    pub(in crate::candidate_cli) fn envelope_bytes(options: &Int8SourceSemanticOptions) -> Result<usize, CandidateError> {
        document::SummarySemanticDocumentCommand::envelope_bytes(options)
    }

    pub(in crate::candidate_cli) fn execute(self, input: &mut impl Read, output: &mut impl Write)
        -> Result<(), CandidateError> {
        let document = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { crate::candidate_cli::runtime::source_semantic::question::execute(self, document, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, document, input, output); Err(CandidateError::Unavailable) }
    }
}

/// The complete QA policy also serves per-record questions in resident streams.
/// This validates only fixed declarations; no placeholder question path is needed.
pub(super) fn admit_document(document: &QuestionDocumentArgs, input: PathBuf,
    semantic_options: &std::path::Path, review: &ReviewArgs)
    -> Result<QuestionDocumentLimits, CandidateError> {
    local_options_path(semantic_options)?;
    if let Some(path) = &document.options { local_options_path(path)?; }
    review.validate()?;
    let mut limits = document.admit(input)?;
    if limits.synthesis.is_none() { return Err(CandidateError::Arguments); }
    // Review repeats the independently bounded canonical claim alongside
    // original evidence. Both phases use exactly this admitted policy.
    if let UntrustedEncoding::SafeBpeV1(call) = &mut limits.encoding {
        call.max_input_bytes = SafeBpeLimits::MAX_INPUT_BYTES;
        call.max_output_tokens = SafeBpeLimits::MAX_OUTPUT_TOKENS;
        let total = limits.encoding_work.ok_or(CandidateError::Arguments)?;
        if total.remaining_call(SafeBpeWork::default(), *call).ok() != Some(*call) {
            return Err(CandidateError::Arguments);
        }
    }
    let workspace = match &limits.encoding {
        UntrustedEncoding::ByteFallback => 0,
        UntrustedEncoding::SafeBpeV1(call) => call.requirements().map_err(|_| CandidateError::Arguments)?
            .workspace_bytes.checked_add(1024).ok_or(CandidateError::Arguments)?,
    };
    let per_chunk = (limits.common.context_tokens as u64).checked_mul(32)
        .and_then(|n| n.checked_add(u64::from(limits.task.max_grammar_states) * 512))
        .and_then(|n| n.checked_add(source::OPTIONS_BYTES as u64 * 2)).ok_or(CandidateError::Arguments)?;
    let input_bytes = limits.common.max_input_bytes.checked_add(limits.max_question_bytes)
        .ok_or(CandidateError::Arguments)?;
    let floor = [per_chunk.checked_mul(limits.mapping.chunks.max_chunks as u64).ok_or(CandidateError::Arguments)?,
        256 * MIB, (input_bytes as u64).checked_mul(64).ok_or(CandidateError::Arguments)?,
        (limits.mapping.reduction.max_result_bytes as u64).checked_add(4096)
            .and_then(|n| n.checked_mul(2)).ok_or(CandidateError::Arguments)?,
        workspace, OPTIONS_BYTES as u64 * 16, source::OPTIONS_BYTES as u64 * 16]
        .into_iter().try_fold(0_u64, |sum, n| sum.checked_add(n)).ok_or(CandidateError::Arguments)?;
    if floor > limits.shared.preparation_bytes { return Err(CandidateError::Memory); }
    Ok(limits)
}

pub(super) fn configuration_for_document(args: &QuestionDocumentArgs, document: &QuestionDocumentLimits,
    source_options: AnswerOptions, options: &Int8SourceSemanticOptions)
    -> Result<Int8QuestionDocumentBatchConfig, CandidateError> {
    options.validate().map_err(|_| CandidateError::Arguments)?;
    if document.synthesis.is_none() { return Err(CandidateError::Arguments); }
    let passes = document.hierarchy.map_or(1, |limits| limits.max_passes);
    let calls = document.mapping.chunks.max_chunks.checked_add(passes).ok_or(CandidateError::Arguments)?;
    let verification = scale_verification(document.verification, calls)?;
    let mut config = args.configuration(document, source_options,
        document.mapping.max_model_work, document.mapping.max_mask_visits, verification)?;
    config.mapping.max_model_work = meet(config.mapping.max_model_work, options.max_model_work);
    config.max_model_work = config.mapping.max_model_work;
    config.validate().map_err(|_| CandidateError::Arguments)?;
    if config.mapping.chunks.max_input_bytes > options.limits.max_source_bytes
        || config.max_question_bytes > options.limits.max_claim_bytes
        || config.max_question_bytes > options.limits.max_total_claim_bytes
        || config.mapping.reduction.max_result_bytes as u64 > options.limits.max_output_bytes
        || config.budget.max_output_bytes > options.limits.max_output_bytes {
        return Err(CandidateError::Arguments);
    }
    Ok(config)
}

#[cfg(test)] pub(in crate::candidate_cli) mod tests;
