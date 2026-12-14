//! Final complete-document summaries and synthesized answers with full-source review.
use super::*;
use crate::{
    candidate_cli::stream::Failure,
    tasks::{judge::{FaithfulnessAggregationPolicy,
        grouped_int4::faithfulness_map::Int4FaithfulnessMapLimits}, mapreduce::ChunkLimits},
};

#[cfg(feature = "asupersync-runtime")]
mod runtime;
#[cfg(feature = "asupersync-runtime")]
mod population;
pub(in crate::candidate_cli::int4) mod corpus;
pub(in crate::candidate_cli::int4) mod jobs;
#[cfg(test)]
mod tests;

#[derive(Clone, Eq, PartialEq)]
pub(in crate::candidate_cli::int4) struct DocumentArgs {
    document: source_map::MapArgs,
    semantic_options: PathBuf,
    review: ReviewArgs,
}
impl std::fmt::Debug for DocumentArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SemanticSourceDocumentArgs")
    }
}
#[derive(Args, Clone, Copy, Debug, Eq, PartialEq)]
struct ReviewArgs {
    /// Maximum original-source chunks for each final claim; excess refuses.
    #[arg(long, default_value_t = 64)]
    review_max_chunks: usize,
    #[arg(long)]
    review_max_chunk_bytes: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    review_max_tokenizer_calls: usize,
    /// Retained evidence and results for one complete-source claim review.
    #[arg(long, default_value_t = 16_777_216)]
    review_max_retained_result_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)]
    review_max_result_bytes: u64,
    #[arg(long, default_value_t = 1_000_000)]
    review_minimum_classified_coverage_ppm: u32,
}

pub(in crate::candidate_cli::int4) fn definitions() -> Vec<clap::Command> {
    source_map::semantic_document_definitions().into_iter().map(|command| {
        let answer = command.get_name() == "answer-map";
        let command = ReviewArgs::augment_args(command)
            .name(if answer { "answer-semantic-map" } else { "summarize-semantic-map" })
            .about("Generate one complete-document result and review its final claims across the full original source")
            .long_about("Run the complete-document INT4 source pipeline, then review only its final complete summary bullets or final question/answer claim. Summaries support the exact cited union, --synthesize-summary, or explicit --hierarchical-summary; answers require --synthesize-answer and optionally --hierarchical-answer. Each final claim is checked against EVERY original-source chunk, including uncited and contradictory evidence. Generated prose never replaces the original evidence. All generation, hierarchy, review probes and native passes share one nonrenewable five-axis work allowance and one compact-tokenization ledger. A failed stage produces no partial combined result. The original generation, source citations and native receipts are preserved; the separate review is an experimental, uncalibrated, same-model-correlated diagnostic. Abstained answers and empty summaries are explicitly not_checked. --compute-threads N keeps one admitted numerical team across generation and review, and all workers join before completion. Fixed options and the actual private question are read under bounded preparation admission; the complete execution quote precedes source/model IO. Source conversion and independently pinned snapshot reload share this path. Blocking IO observes one end-to-end deadline cooperatively.")
            .arg(clap::Arg::new("semantic_options").long("semantic-options").required(true)
                .value_name("FILE").value_parser(clap::value_parser!(PathBuf))
                .help("Complete explicit Int4SourceSemanticOptions JSON; max_model_work bounds generation plus every full-source review"))
            .mut_arg("max_map_result_bytes", |arg| arg.help(
                "Original complete generation cap; semantic limits.max_output_bytes bounds the combined result"))
            .mut_arg("compute_threads", |arg| arg.help(
                "One persistent INT4 numerical team across generation and review, 1..=64; runtime threads are additional"))
            .after_long_help("Byte fallback is the default. --input-encoding safe-bpe-v1 uses ONE ledger for every source probe, generation plan, hierarchy pass, final claim and review head, including failed preparation. Review may encode a source window plus the claim up to the encoder's one-MiB per-call bound; the complete tokenizer grant must fund a declared call. Generation and review have separate lossless chunking limits. No selected-row projection, native chunk/group cohorts, packed prompt prefill, sampling, thinking or automatic repair is available on this route. Optional snapshot save follows actual source preparation and admission; later review failure can still return no combined result.");
        if answer { command.mut_arg("synthesize_answer", |arg| arg.required(true)) } else { command }
    }).collect()
}

impl DocumentArgs {
    pub(in crate::candidate_cli::int4) fn from_matches(kind: Kind, matches: &clap::ArgMatches)
        -> Result<Self, clap::Error> {
        if matches.value_source("prefill_rows") == Some(clap::parser::ValueSource::CommandLine) {
            return Err(clap::Error::raw(clap::error::ErrorKind::ArgumentConflict,
                "complete-document semantic review does not support --prefill-rows"));
        }
        let semantic_options = matches.get_one::<PathBuf>("semantic_options").cloned().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingRequiredArgument, "semantic options file required"))?;
        Ok(Self { document: source_map::MapArgs::from_matches(kind, matches)?, semantic_options,
            review: ReviewArgs::from_arg_matches(matches)? })
    }
    fn validate(&self, args: &Int4Args) -> Result<source_map::MapLimits, CandidateError> {
        crate::candidate_cli::extract::check_schema_path(&self.semantic_options)?;
        let remote = |path: &std::path::Path| path.to_str().is_some_and(|text| text.contains("://"));
        if remote(&self.semantic_options) || self.document.source.options_path().is_some_and(remote)
            || self.document.question_path().is_some_and(remote) {
            return Err(CandidateError::Arguments);
        }
        self.review.validate()?;
        self.document.validate_semantic_document(args)
    }
    fn review_limits(&self, args: &Int4Args, common: Int4Limits, options: &Int4SourceSemanticOptions)
        -> Result<Int4FaithfulnessMapLimits, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        self.review.validate()?;
        let budget = options.judge_budget;
        if args.max_input_bytes > options.limits.max_source_bytes
            || budget.max_kv_bytes != common.native.kv_bytes
            || budget.max_input_tokens as usize > args.context_tokens
            || budget.max_output_tokens == 0 || budget.max_output_tokens > 1024
            || budget.max_input_tokens.checked_add(budget.max_output_tokens)
                .and_then(|tokens| tokens.checked_sub(1)).is_none_or(|tokens| tokens as usize > args.context_tokens)
            || !(1..=65_536).contains(&budget.max_grammar_states)
            || budget.max_output_bytes > options.limits.max_output_bytes
            || self.review.review_max_result_bytes > options.limits.max_output_bytes
            || budget.max_output_bytes > self.review.review_max_retained_result_bytes {
            return Err(CandidateError::Arguments);
        }
        let chunks = ChunkLimits {
            max_input_bytes: args.max_input_bytes.checked_add(options.limits.max_claim_bytes)
                .ok_or(CandidateError::Arguments)?,
            max_chunk_bytes: self.review.review_max_chunk_bytes.unwrap_or(args.context_tokens)
                .min(args.max_input_bytes),
            max_chunk_tokens: budget.max_input_tokens as usize,
            context_tokens: args.context_tokens, reserved_tokens: budget.max_output_tokens as usize,
            max_chunks: self.review.review_max_chunks,
            max_tokenizer_calls: self.review.review_max_tokenizer_calls,
        };
        chunks.effective_token_limit().map_err(|_| CandidateError::Arguments)?;
        let aggregation = FaithfulnessAggregationPolicy {
            minimum_classified_coverage_ppm: self.review.review_minimum_classified_coverage_ppm,
        };
        aggregation.validate().map_err(|_| CandidateError::Arguments)?;
        Ok(Int4FaithfulnessMapLimits { chunks, max_model_work: options.max_model_work,
            max_retained_result_bytes: self.review.review_max_retained_result_bytes,
            max_result_bytes: self.review.review_max_result_bytes, aggregation })
    }
    pub(in crate::candidate_cli::int4) fn run(self, args: Int4Args, input: &mut impl Read,
        output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        match self.execute(args, input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let _ = writeln!(diagnostics, "fnlp candidate semantic source map: {}", failure.code);
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute(self, args: Int4Args, input: &mut impl Read, output: &mut impl Write) -> Result<(), Failure> {
        let limits = self.validate(&args)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute(args, self, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output);
            Err(Failure::usage("semantic_source_map_profile_unavailable")) }
    }
}
impl ReviewArgs {
    fn validate(self) -> Result<(), CandidateError> {
        if !(1..=256).contains(&self.review_max_chunks)
            || !(1..=1_000_000).contains(&self.review_max_tokenizer_calls)
            || self.review_max_chunk_bytes.is_some_and(|bytes| !(4..=MAX_INPUT_BYTES).contains(&bytes))
            || !(1..=64 * MIB).contains(&self.review_max_retained_result_bytes)
            || !(1..=64 * MIB).contains(&self.review_max_result_bytes)
            || self.review_minimum_classified_coverage_ppm > 1_000_000 {
            return Err(CandidateError::Arguments);
        }
        Ok(())
    }
}
