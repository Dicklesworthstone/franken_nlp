//! Explicit INT8 source generation and complete-statement semantic review.
pub(super) mod corpus;
pub(super) mod jobs;
pub(super) mod document;
pub(super) mod question;
pub(super) mod document_corpus;
pub(super) mod document_jobs;
use super::*;
use crate::{
    native_engine::{lmhead::scoring::ScoringLimits, strict_int8::prefill::Int8PrefillLimits},
    tasks::{judge::JudgeLimits, source_planning::quantized::semantic::{
        Int8SourceSemanticOptions, SourceSemanticInputFacts}},
    tokenizer::untrusted::UntrustedEncoding,
};

pub(super) const OPTIONS_BYTES: usize = 1024 * 1024;

#[derive(Args)]
pub(super) struct SourceSemanticArgs {
    /// Exact source text, or {question,passages:[{id,text}]} for answer; '-' reads stdin.
    #[arg(default_value = "-")]
    pub input: PathBuf,
    #[command(flatten)]
    pub host: source::SourceHostArgs,
    #[command(flatten)]
    pub prefill: source::prefill::SourcePrefillArgs,
    /// Only the one-request definitions expose this generation strategy.
    #[arg(skip)]
    pub head: extract::selected::SelectedRowsArgs,
    /// Complete SummaryOptions or AnswerOptions JSON in a bounded local file.
    #[arg(long, value_name = "FILE")]
    pub options: Option<PathBuf>,
    /// Complete Int8SourceSemanticOptions JSON with experimental_opt_in=true.
    #[arg(long, value_name = "FILE")]
    pub semantic_options: PathBuf,
    #[arg(skip)]
    pub compute: compute::Args,
    #[arg(skip)]
    pub encoding: input_encoding::DocumentInputEncodingArgs,
}
pub(crate) struct SourceSemanticCommand {
    pub(super) kind: source::Kind,
    pub(super) args: SourceSemanticArgs,
}

pub(super) fn definitions() -> Vec<clap::Command> { definitions_with_head(true) }
fn population_definitions() -> Vec<clap::Command> { definitions_with_head(false) }
fn definitions_with_head(selected_rows: bool) -> Vec<clap::Command> {
    ["summarize-semantic", "answer-semantic"].into_iter().map(|name| {
        let command = compute::definition(input_encoding::semantic_definition(SourceSemanticArgs::augment_args(
            clap::Command::new(name)
                .about("Generate a cited result and review complete statements against all original evidence")
                .long_about("Run native INT8 cited summarization or passage QA, then review each complete bullet or question/answer pair with the same model's faithfulness judge. --semantic-options must explicitly opt in and supply the judge policy, statement limits and whole-request native work ceilings. Review covers the complete original source or all original passages; question text and passage IDs are not evidence. The original result and citations remain unchanged, alongside entailed, contradicted, unsupported, judge_abstained or not_checked diagnostics. These are uncalibrated, correlated second reads, not independent proof, citation entailment, complete atomic-claim coverage or automatic acceptance. An abstained answer or empty summary remains not_checked. All dynamic judge plans preflight before review inference. Generation and every review share one nonrenewable work allowance, optional compact tokenizer allowance, native context, invocation deadline and optional persistent CPU team. --prefill-rows composes with --compute-threads. Failure produces no successful combined result; output ownership lasts through final flushing. Optional --selected-rows projects every legal grammar row during generation; exceeding the cap refuses without pruning or retry. All review heads retain full-vocabulary scoring. No sampling, thinking, tools or retry is accepted."))))
            .mut_arg("max_result_bytes", |arg| arg.help("Original source result cap; combined output uses semantic limits.max_output_bytes"))
            .mut_arg("compute_threads", |arg| arg.help("Coordinator plus persistent INT8 workers, 1..=64; one team spans source generation and all reviews"))
            .mut_arg("prefill_rows", |arg| arg.help("Layer-major prompt morsels, 1..=64 rows; one reusable workspace spans source generation and every review head"));
        if selected_rows {
            extract::selected::SelectedRowsArgs::augment_args(command)
                .mut_arg("selected_rows", |arg| arg.help("Generation only: project every legal grammar row, refusing above this cap; review heads always score full vocabulary"))
        } else { command }
    }).collect()
}
impl SourceSemanticCommand {
    pub(super) fn from_matches(name: &str, matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let kind = match name {
            "summarize-semantic" => source::Kind::Summarize,
            "answer-semantic" => source::Kind::Answer,
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source review task refused")),
        };
        let mut args = SourceSemanticArgs::from_arg_matches(matches)?;
        if matches.try_contains_id("selected_rows").unwrap_or(false) {
            args.head = extract::selected::SelectedRowsArgs::from_arg_matches(matches)?;
        }
        args.compute = compute::Args::from_matches(matches)?;
        args.encoding = input_encoding::DocumentInputEncodingArgs::from_matches(matches)?;
        Ok(Self { kind, args })
    }
    pub(super) fn validate(&self) -> Result<(CandidateArgs, Limits), CandidateError> {
        self.args.head.limits()?;
        let prefill = self.args.prefill.limits()?;
        let compute = self.args.compute.admit_prefill(prefill)?;
        local_options_path(&self.args.semantic_options)?;
        if let Some(path) = &self.args.options { local_options_path(path)?; }
        let (mut common, mut limits) = self.args.host.common(self.args.input.clone())?;
        common.compute = self.args.compute; limits.compute = compute;
        let workspace = self.args.encoding.workspace_bytes()?;
        let floor = (256 * MIB).checked_add(self.args.host.max_input_bytes as u64 * 32)
            .and_then(|n| n.checked_add(self.args.host.max_result_bytes as u64 * 16))
            .and_then(|n| n.checked_add(OPTIONS_BYTES as u64 * 16))
            .and_then(|n| n.checked_add(source::OPTIONS_BYTES as u64 * 16))
            .and_then(|n| n.checked_add(workspace)).ok_or(CandidateError::Arguments)?;
        if floor > limits.preparation_bytes { return Err(CandidateError::Arguments); }
        Ok((common, limits))
    }
    pub(super) fn encoding_policy(&self) -> Result<UntrustedEncoding, CandidateError> {
        self.args.encoding.policy()
    }
    pub(super) fn prefill(&self) -> Result<Option<Int8PrefillLimits>, CandidateError> {
        self.args.prefill.limits()
    }
    pub(super) fn admit_options(&self, common: &CandidateArgs, limits: Limits,
        options: &Int8SourceSemanticOptions) -> Result<usize, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        let judge = options.judge_budget;
        if judge.max_kv_bytes != limits.kv_bytes || judge.max_input_tokens as usize > common.context_tokens
            || judge.max_output_tokens == 0 || judge.max_output_tokens > 1024
            || judge.max_input_tokens.checked_add(judge.max_output_tokens)
                .and_then(|n| n.checked_sub(1)).is_none_or(|n| n as usize > common.context_tokens)
            || !(1..=65_536).contains(&judge.max_grammar_states)
            || self.args.host.task_budget(limits).max_output_bytes > options.limits.max_output_bytes {
            return Err(CandidateError::Arguments);
        }
        usize::try_from(options.limits.max_output_bytes).ok()
            .and_then(|n| n.checked_add(4096)).ok_or(CandidateError::Arguments)
    }
    pub(super) fn input_ceiling(&self, options: &Int8SourceSemanticOptions) -> SourceSemanticInputFacts {
        let source_bytes = self.args.host.max_input_bytes.min(options.limits.max_source_bytes);
        match self.kind {
            source::Kind::Answer => SourceSemanticInputFacts { source_bytes,
                question_bytes: self.args.host.max_input_bytes.min(options.limits.max_claim_bytes),
                passage_count: source::MAX_PASSAGES },
            _ => SourceSemanticInputFacts { source_bytes, question_bytes: 0, passage_count: 0 },
        }
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let (args, limits) = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::source_semantic::execute(self, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(CandidateError::Unavailable) }
    }
}
fn local_options_path(path: &std::path::Path) -> Result<(), CandidateError> {
    extract::check_schema_path(path)?;
    if path.to_str().is_some_and(|text| text.contains("://")) { return Err(CandidateError::Arguments); }
    Ok(())
}
pub(super) fn parse_options(text: &str) -> Result<Int8SourceSemanticOptions, CandidateError> {
    if text.len() > OPTIONS_BYTES { return Err(CandidateError::Input); }
    let value = canonjson::parse_str_with_limits(text, canonjson::ParseLimits {
        max_depth: 16, max_string_bytes: OPTIONS_BYTES,
    }).map_err(|_| CandidateError::Input)?;
    let options: Int8SourceSemanticOptions = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
    options.validate().map_err(|_| CandidateError::Arguments)?;
    Ok(options)
}
pub(super) fn judge_limits(options: &Int8SourceSemanticOptions) -> JudgeLimits {
    let budget = options.judge_budget; let nodes = budget.max_grammar_states as usize;
    let logits = options.limits.max_total_projected_logits.min(options.max_model_work.projected_logits);
    JudgeLimits { per_head: ScoringLimits { max_candidates: 3, max_total_tokens: nodes.saturating_sub(1),
        max_nodes: nodes, max_depth: budget.max_output_tokens as usize, max_candidate_id_bytes: 64,
        max_projected_logits: logits }, max_total_prompt_tokens: options.limits.max_total_prompt_tokens,
        max_total_candidate_tokens: nodes, max_total_projected_logits: logits, max_output_bytes: budget.max_output_bytes }
}

#[cfg(test)] pub(super) mod tests;
