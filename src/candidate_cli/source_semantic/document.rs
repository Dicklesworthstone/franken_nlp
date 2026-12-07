//! One complete cited summary with independent review of every FINAL bullet.
use super::*;
use crate::{
    batch::source::quantized::summary::Int8SummaryDocumentBatchConfig,
    candidate_cli::summary_corpus::{self as summary_cli, SummaryDocumentArgs, SummaryDocumentLimits},
    native_engine::{portable_int8::ProjectionWork, strict_int8::Int8Work},
    tasks::{judge::{FaithfulnessAggregationPolicy, quantized::faithfulness_map::Int8FaithfulnessMapLimits},
        mapreduce::ChunkLimits, summarize::SummaryOptions},
    tokenizer::untrusted::{SafeBpeLimits, SafeBpeWork},
    validation::grounded_fields::GroundingBudget,
};

pub(crate) struct SummarySemanticDocumentCommand {
    pub(in crate::candidate_cli) input: PathBuf,
    pub(in crate::candidate_cli) document: SummaryDocumentArgs,
    pub(in crate::candidate_cli) semantic_options: PathBuf,
    review: ReviewArgs,
}

#[derive(Args)]
struct RequestArgs {
    /// Complete original UTF-8 source; '-' reads stdin without trimming.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Fixed Int8SourceSemanticOptions JSON with experimental_opt_in=true.
    #[arg(long, value_name = "FILE")]
    semantic_options: PathBuf,
}

#[derive(Args)]
pub(super) struct ReviewArgs {
    /// Maximum lossless original-source chunks for EACH final bullet.
    #[arg(long, default_value_t = 64)]
    review_max_chunks: usize,
    #[arg(long)]
    review_max_chunk_bytes: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    review_max_tokenizer_calls: usize,
    #[arg(long, default_value_t = 16_777_216)]
    review_max_retained_result_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)]
    review_max_result_bytes: u64,
    #[arg(long, default_value_t = 1_000_000)]
    review_minimum_classified_coverage_ppm: u32,
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    let mut command = summary_cli::document_definition(ReviewArgs::augment_args(RequestArgs::augment_args(
        clap::Command::new("summarize-semantic-map")
            .about("Summarize a complete document and review every final bullet against all original source")
            .long_about(concat!(
                "Losslessly map one complete UTF-8 document, then form one final cited summary using exact bullet/evidence union, ",
                "explicit --synthesize-summary, or --synthesize-summary --hierarchical-summary. ",
                "Only the FINAL root bullets are reviewed, each against ALL original-source chunks and their evidence windows. ",
                "Evidence can include counterevidence outside the discovery chunk or quotations selected for synthesis. ",
                "The complete original summary, citations and generation receipts remain unchanged beside the review diagnostics. ",
                "All dynamic final-bullet review plans preflight before the first review forward. ",
                "Generation reservations and every review share the semantic options' five native-work ceilings; no phase or chunk renews them. ",
                "One model, native context, deadline and optional persistent worker team cover every map, continuation and review. ",
                "All generation and review heads use full-vocabulary projection. ",
                "Combined success requires complete source coverage, bounded results and successful final write/flush; no partial combined result is published. ",
                "Reviews are uncalibrated, same-model-correlated second reads and do not repair, accept or certify the summary.")))))
        .mut_arg("max_input_bytes", |arg| arg.help("Maximum bytes in the COMPLETE original document; semantic max_source_bytes must cover this declaration"))
        .mut_arg("max_result_bytes", |arg| arg.help("Constrained result bytes for EACH generation pass; --max-map-result-bytes bounds the full summary"))
        .mut_arg("max_map_result_bytes", |arg| arg.help("Complete original summary and generation receipts; semantic limits.max_output_bytes additionally bounds the combined reviewed result"))
        .mut_arg("options", |arg| arg.help("Fixed complete SummaryOptions JSON; defaults when omitted"))
        .mut_arg("semantic_options", |arg| arg.help("Explicit Int8SourceSemanticOptions JSON; native work and statement/output limits cover the complete combined operation"))
        .mut_arg("compute_threads", |arg| arg.help("One persistent INT8 team, 1..=64, across all generation and full-source review heads"))
        .mut_arg("max_checkpoints", |arg| arg.help("Cooperative checkpoint ceiling across the COMPLETE generation and review invocation"))
        .mut_arg("max_tokenizer_pair_checks", |arg| arg.help("Safe-BPE pair comparisons per source encoding or COMPLETE bullet-review preparation; an additional invocation ledger covers all phases"))
        .mut_arg("max_tokenizer_pair_bytes", |arg| arg.help("Safe-BPE examined bytes per source encoding or COMPLETE bullet-review preparation; the invocation ledger never renews"))
        .after_long_help(concat!(
            "Exact union applies --summary-bullets only at the final root. Synthesis uses --synthesis-bullets; hierarchy preserves its existing evidence-selection semantics. ",
            "Every final bullet's exact text is one claim, with source-aligned coverage and conservative contradiction/abstention reduction. ",
            "This does not establish single-context equivalence, atomic-claim coverage, citation entailment or independent factual proof. ",
            "An empty final summary is explicitly not_checked. No sampling, selected-row generation, cohort scheduling, job storage or retries are accepted. ",
            "Compact input is explicit. The input/token policy bounds each source encoding and EACH COMPLETE bullet-review preparation to 1 MiB, including that review's claim/source probes and every head. User pair-work caps have the same scope. One additional nonrenewable --max-total-tokenizer-* ledger ",
            "covering preparation, rejected probes, reconstruction, every synthesis pass and every full-source review. ",
            "The complete declared memory frontier is admitted after bounded fixed-policy reads and before original-source or model IO. ",
            "The original source survives physical worker join; guarded combined output and its reservations survive final checked publication."));
    for name in ["max_total_tokenizer_input_bytes", "max_total_tokenizer_output_tokens",
        "max_total_tokenizer_pair_checks", "max_total_tokenizer_pair_bytes"] {
        command = command.mut_arg(name, |arg| arg.help(
            "One nonrenewable tokenizer allowance across complete summary preparation/reconstruction, all continuations and every final-bullet review; safe-bpe-v1 only"));
    }
    command
}

impl SummarySemanticDocumentCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let request = RequestArgs::from_arg_matches(matches)?;
        Ok(Self { input: request.input, semantic_options: request.semantic_options,
            document: SummaryDocumentArgs::from_matches(matches)?, review: ReviewArgs::from_arg_matches(matches)? })
    }

    pub(in crate::candidate_cli) fn validate(&self) -> Result<SummaryDocumentLimits, CandidateError> {
        local_options_path(&self.semantic_options)?;
        if let Some(path) = &self.document.options { local_options_path(path)?; }
        self.review.validate()?;
        let mut limits = self.document.admit(self.input.clone())?;
        // Summary-only calls size compact input from discovery chunks. Review
        // repeats an independently bounded final claim alongside evidence; the
        // SAME policy must price that combined geometry before either phase.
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
        let floor = [per_chunk.checked_mul(limits.mapping.chunks.max_chunks as u64).ok_or(CandidateError::Arguments)?,
            256 * MIB, (limits.common.max_input_bytes as u64).checked_mul(64).ok_or(CandidateError::Arguments)?,
            (limits.mapping.reduction.max_result_bytes as u64).checked_add(4096)
                .and_then(|n| n.checked_mul(2)).ok_or(CandidateError::Arguments)?,
            workspace, OPTIONS_BYTES as u64 * 16, source::OPTIONS_BYTES as u64 * 16]
            .into_iter().try_fold(0_u64, |sum, n| sum.checked_add(n)).ok_or(CandidateError::Arguments)?;
        if floor > limits.shared.preparation_bytes { return Err(CandidateError::Memory); }
        Ok(limits)
    }

    pub(in crate::candidate_cli) fn configuration(&self, document: &SummaryDocumentLimits,
        source_options: SummaryOptions, options: &Int8SourceSemanticOptions)
        -> Result<Int8SummaryDocumentBatchConfig, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        let passes = document.hierarchy.map_or(usize::from(document.synthesis.is_some()), |limits| limits.max_passes);
        let calls = document.mapping.chunks.max_chunks.checked_add(passes).ok_or(CandidateError::Arguments)?;
        let verification = scale_verification(document.planning.source.verification, calls)?;
        let synthesis_verification = document.synthesis.map_or(GroundingBudget {
            max_fields: 0, max_matches: 0, max_scan_steps: 0,
        }, |limits| limits.verification);
        let summary_scan = if document.synthesis.is_none() { document.aggregation.aggregation.max_scan_steps } else { 0 };
        let mut config = self.document.configuration(document, source_options,
            document.mapping.max_model_work, document.mapping.max_mask_visits,
            verification, synthesis_verification, summary_scan)?;
        config.mapping.max_model_work = meet(config.mapping.max_model_work, options.max_model_work);
        config.max_model_work = config.mapping.max_model_work;
        config.validate().map_err(|_| CandidateError::Arguments)?;
        let final_bullets = if config.synthesis.is_some() { config.synthesis_options.max_bullets }
            else { config.aggregation.max_bullets };
        if final_bullets > options.limits.max_statements
            || config.mapping.chunks.max_input_bytes > options.limits.max_source_bytes
            || config.max_result_bytes() > options.limits.max_output_bytes
            || config.budget.max_output_bytes > options.limits.max_output_bytes {
            return Err(CandidateError::Arguments);
        }
        Ok(config)
    }

    pub(in crate::candidate_cli) fn review_limits(&self, document: &SummaryDocumentLimits,
        options: &Int8SourceSemanticOptions) -> Result<Int8FaithfulnessMapLimits, CandidateError> {
        self.review.limits(document.common.context_tokens, document.shared.kv_bytes,
            document.common.max_input_bytes, options)
    }

    pub(in crate::candidate_cli) fn envelope_bytes(options: &Int8SourceSemanticOptions) -> Result<usize, CandidateError> {
        usize::try_from(options.limits.max_output_bytes).ok().and_then(|n| n.checked_add(16 * 1024))
            .ok_or(CandidateError::Arguments)
    }

    pub(in crate::candidate_cli) fn execute(self, input: &mut impl Read, output: &mut impl Write)
        -> Result<(), CandidateError> {
        let document = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { crate::candidate_cli::runtime::source_semantic::document::execute(self, document, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, document, input, output); Err(CandidateError::Unavailable) }
    }
}

impl ReviewArgs {
    pub(super) fn limits(&self, context_tokens: usize, kv_bytes: u64,
        max_source_bytes: usize, options: &Int8SourceSemanticOptions)
        -> Result<Int8FaithfulnessMapLimits, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        self.validate()?;
        let budget = options.judge_budget;
        if budget.max_kv_bytes != kv_bytes
            || budget.max_input_tokens as usize > context_tokens
            || budget.max_input_tokens.checked_add(budget.max_output_tokens).and_then(|n| n.checked_sub(1))
                .is_none_or(|n| n as usize > context_tokens)
            || !(1..=1024).contains(&budget.max_output_tokens)
            || !(1..=65_536).contains(&budget.max_grammar_states)
            || budget.max_output_bytes > self.review_max_retained_result_bytes
            || self.review_max_result_bytes > options.limits.max_output_bytes {
            return Err(CandidateError::Arguments);
        }
        let chunks = ChunkLimits {
            max_input_bytes: max_source_bytes.checked_add(options.limits.max_claim_bytes)
                .ok_or(CandidateError::Arguments)?,
            max_chunk_bytes: self.review_max_chunk_bytes.unwrap_or(context_tokens).min(max_source_bytes),
            max_chunk_tokens: budget.max_input_tokens as usize,
            context_tokens, reserved_tokens: budget.max_output_tokens as usize,
            max_chunks: self.review_max_chunks, max_tokenizer_calls: self.review_max_tokenizer_calls,
        };
        let review = Int8FaithfulnessMapLimits { chunks, max_model_work: options.max_model_work,
            max_retained_result_bytes: self.review_max_retained_result_bytes,
            max_result_bytes: self.review_max_result_bytes,
            aggregation: FaithfulnessAggregationPolicy {
                minimum_classified_coverage_ppm: self.review_minimum_classified_coverage_ppm },
        };
        review.validate(budget).map_err(|_| CandidateError::Arguments)?;
        Ok(review)
    }

    pub(super) fn validate(&self) -> Result<(), CandidateError> {
        if !(1..=256).contains(&self.review_max_chunks)
            || !(1..=1_000_000).contains(&self.review_max_tokenizer_calls)
            || self.review_max_chunk_bytes.is_some_and(|n| !(4..=MAX_INPUT_BYTES).contains(&n))
            || !(1..=64 * MIB).contains(&self.review_max_retained_result_bytes)
            || !(1..=64 * MIB).contains(&self.review_max_result_bytes)
            || self.review_minimum_classified_coverage_ppm > 1_000_000 {
            return Err(CandidateError::Arguments);
        }
        Ok(())
    }
}

pub(super) fn scale_verification(budget: GroundingBudget, calls: usize) -> Result<GroundingBudget, CandidateError> {
    Ok(GroundingBudget {
        max_fields: budget.max_fields.checked_mul(calls).ok_or(CandidateError::Arguments)?,
        max_matches: budget.max_matches.checked_mul(calls).ok_or(CandidateError::Arguments)?,
        max_scan_steps: budget.max_scan_steps.checked_mul(calls as u64).ok_or(CandidateError::Arguments)?,
    })
}
pub(super) fn meet(a: Int8Work, b: Int8Work) -> Int8Work {
    Int8Work { forward_positions: a.forward_positions.min(b.forward_positions),
        projected_logits: a.projected_logits.min(b.projected_logits),
        attention_pairs: a.attention_pairs.min(b.attention_pairs),
        projections: ProjectionWork { dot_products: a.projections.dot_products.min(b.projections.dot_products),
            multiply_accumulates: a.projections.multiply_accumulates.min(b.projections.multiply_accumulates) } }
}

#[cfg(test)] pub(in crate::candidate_cli) mod tests;
