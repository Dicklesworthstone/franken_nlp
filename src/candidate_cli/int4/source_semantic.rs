//! Explicit summary/QA generation plus an unchanged correlated second reader.
use super::*;
use crate::{
    batch::source::semantic::Int4SemanticSourceBatchTask,
    candidate_cli::source::Kind,
    grammar::runtime::JsonValidationSchema,
    native_engine::lmhead::scoring::ScoringLimits,
    tasks::{answer::AnswerOptions, ir::TaskBudget, judge::JudgeLimits,
        source_planning::{SourcePlanningLimits,
            grouped_int4::semantic::{Int4SourceSemanticOptions, SourceSemanticInputFacts}},
        summarize::SummaryOptions},
};

pub(super) const OPTIONS_BYTES: usize = 1024 * 1024;
#[cfg(feature = "asupersync-runtime")] mod runtime;
pub(in crate::candidate_cli::int4) mod document;
pub(in crate::candidate_cli::int4) mod corpus;
pub(in crate::candidate_cli::int4) mod jobs;
#[cfg(test)] mod tests;

#[derive(Clone, Eq, PartialEq)]
pub(super) struct SemanticSourceArgs {
    source: source::SourceArgs,
    semantic_options: PathBuf,
    input_encoding: input_encoding::DocumentInputEncodingArgs,
}
impl std::fmt::Debug for SemanticSourceArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("SemanticSourceArgs") }
}
pub(super) fn definitions() -> Vec<clap::Command> {
    definitions_with_selected_rows(true)
}
fn definitions_with_selected_rows(selected_rows: bool) -> Vec<clap::Command> {
    [(Kind::Summarize, "summarize-semantic"), (Kind::Answer, "answer-semantic")].into_iter().map(|(kind, name)| {
        let command = input_encoding::semantic_definition(compute::definition(source::definition(kind))).name(name)
            .about("Generate a cited source result and explicitly review it against the complete original evidence")
            .long_about(concat!(
                "Run the existing cited-summary or passage-answer task, then the native faithfulness judge for each complete summary bullet or question/answer pair. --semantic-options requires a complete Int4SourceSemanticOptions JSON with experimental_opt_in=true, explicit judge policy/budget, statement limits and five-axis whole-request work ceilings. ",
                "The original result, generated tokens, citations and semantic_support=not_assessed remain unchanged. Separate entailed/contradicted/unsupported/judge_abstained/not_checked diagnostics are uncalibrated and same-model correlated. Review sees the COMPLETE original document or all original passages, not just displayed citations; it does not certify citation-only entailment or atomize material claims. Question and passage IDs are not evidence. Exact question/answer rendering and passage layout bind the original request. ",
                "An abstained answer or empty summary is explicitly not_checked; failed decoding, review admission, cancellation or native execution never becomes abstention. All dynamic judgments compile and preflight before any review forward. One native engine and one nonrenewable source-reservation-plus-review allowance cover the complete result. ",
                "Optional --max-selected-rows projects every legal grammar row during generation and refuses a set above its cap without pruning, fallback or retry. Every review head keeps its full-vocabulary score denominator. --prefill-rows selects bounded layer-major prompts for both stages; --compute-threads N keeps one admitted numerical team throughout. Coordinator and worker prompt storage are quoted before private input/model IO; all workers join before completion. ",
                "Source conversion and independently pinned snapshots share the route. Optional snapshot saving follows policy, evidence and memory admission. --input-encoding safe-bpe-v1 shares one bounded tokenizer allowance across source/question/passage preparation and every review claim/evidence window. No repair, retry, sampling, thinking, tools or durable resume. Blocking IO observes one end-to-end deadline cooperatively."))
            .arg(clap::Arg::new("semantic_options").long("semantic-options").required(true)
                .value_name("FILE").value_parser(clap::value_parser!(PathBuf))
                .help("Complete explicit Int4SourceSemanticOptions JSON; bounded local file, never stdin"))
            .mut_arg("max_result_bytes", |arg| arg.help("Original source result cap; combined output uses semantic limits.max_output_bytes"));
        if selected_rows {
            command.arg(clap::Arg::new("max_selected_rows").long("max-selected-rows")
                .value_name("N").value_parser(clap::value_parser!(usize))
                .help("Generation only: project every legal grammar row under this 1..=166144 cap; review always scores full vocabulary"))
        } else { command }
    }).collect()
}
impl SemanticSourceArgs {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Self::from_matches_with_prefill(matches)
    }
    pub(super) fn from_matches_with_prefill(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let source = source::SourceArgs::from_matches_with_prefill(matches)?;
        let semantic_options = matches.get_one::<PathBuf>("semantic_options").cloned().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingRequiredArgument, "semantic options file required"))?;
        Ok(Self { source, semantic_options,
            input_encoding: input_encoding::DocumentInputEncodingArgs::from_matches(matches)? })
    }
    pub(super) fn validate(&self, args: &Int4Args) -> Result<Int4Limits, CandidateError> {
        self.validate_with_prefill(args)
    }
    /// Stream and retained recipes bind their own full-head generation path.
    /// A selected one-request plan cannot silently replace that authority.
    fn validate_population(&self, args: &Int4Args) -> Result<Int4Limits, CandidateError> {
        if self.source.selected_rows()?.is_some() { return Err(CandidateError::Arguments); }
        self.validate(args)
    }
    fn validate_with_prefill(&self, args: &Int4Args) -> Result<Int4Limits, CandidateError> {
        crate::candidate_cli::extract::check_schema_path(&self.semantic_options)?;
        let remote = |path: &std::path::Path| path.to_str().is_some_and(|text| text.contains("://"));
        if remote(&self.semantic_options) || self.source.options_path().is_some_and(remote) {
            return Err(CandidateError::Arguments);
        }
        if !args.input_encoding.is_default() {
            return Err(CandidateError::Arguments);
        }
        let common = self.source.validate_population_with_threaded_prefill(args)?;
        self.storage(args, common, common.result_bytes)
    }
    fn storage(&self, args: &Int4Args, original: Int4Limits, result_bytes: usize)
        -> Result<Int4Limits, CandidateError> {
        let source = self.source.budget(args, original);
        let extra = sum(&[128 * MIB, crate::candidate_cli::source::OPTIONS_BYTES as u64 * 16,
            source.max_output_bytes * 16, u64::from(source.max_grammar_states) * 32, OPTIONS_BYTES as u64 * 16,
            self.input_encoding.workspace_bytes()?])?;
        args.validate_storage_with_team_prefill(result_bytes, args.max_new_tokens,
            original.max_prompt_tokens, 0, extra, None, true)
    }
    fn admit_options(&self, args: &Int4Args, common: Int4Limits, options: &Int4SourceSemanticOptions)
        -> Result<Int4Limits, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        let judge = options.judge_budget; let source = self.source.budget(args, common);
        if judge.max_kv_bytes != common.native.kv_bytes || judge.max_input_tokens as usize > args.context_tokens
            || judge.max_output_tokens == 0 || judge.max_output_tokens > 1024
            || judge.max_input_tokens.checked_add(judge.max_output_tokens).and_then(|n| n.checked_sub(1))
                .is_none_or(|n| n as usize > args.context_tokens)
            || !(1..=65_536).contains(&judge.max_grammar_states)
            || source.max_output_bytes > options.limits.max_output_bytes {
            return Err(CandidateError::Arguments);
        }
        self.storage(args, common, usize::try_from(options.limits.max_output_bytes).map_err(|_| CandidateError::Arguments)?)
    }
    pub(super) fn execute(self, kind: Kind, args: Int4Args, input: &mut impl Read, output: &mut impl Write)
        -> Result<(), CandidateError> {
        if !matches!(kind, Kind::Summarize | Kind::Answer) { return Err(CandidateError::Arguments); }
        let limits = self.validate_with_prefill(&args)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute(kind, args, self, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, kind, args, limits, input, output); Err(CandidateError::Unavailable) }
    }
}
fn parse_options(text: &str) -> Result<Int4SourceSemanticOptions, CandidateError> {
    if text.len() > OPTIONS_BYTES { return Err(CandidateError::Input); }
    let value = crate::canonjson::parse_str(text).map_err(|_| CandidateError::Input)?;
    let options: Int4SourceSemanticOptions = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
    options.validate().map_err(|_| CandidateError::Arguments)?;
    Ok(options)
}
/// The resident and retained routes share the exact typed source defaults and
/// declaration validation. Neither accepts per-record options or budgets.
fn load_task(kind: Kind, json: Option<&str>, budget: TaskBudget, planning: SourcePlanningLimits,
    semantic: &Int4SourceSemanticOptions) -> Result<Int4SemanticSourceBatchTask, CandidateError> {
    let (task, schema) = match kind {
        Kind::Summarize => {
            let options: SummaryOptions = crate::candidate_cli::source::options(json)?;
            let schema = options.schema_source().map_err(|_| CandidateError::Planning)?;
            (Int4SemanticSourceBatchTask::Summarize { options, budget }, schema)
        }
        Kind::Answer => {
            let options: AnswerOptions = crate::candidate_cli::source::options(json)?;
            let schema = options.schema_source().map_err(|_| CandidateError::Planning)?;
            (Int4SemanticSourceBatchTask::Answer { options, budget }, schema)
        }
        _ => return Err(CandidateError::Arguments),
    };
    task.validate_semantic(semantic).map_err(|_| CandidateError::Planning)?;
    JsonValidationSchema::compile(&schema, planning.compiler).map_err(|_| CandidateError::Planning)?;
    Ok(task)
}
fn judge_limits(options: &Int4SourceSemanticOptions) -> JudgeLimits {
    let budget = options.judge_budget; let nodes = budget.max_grammar_states as usize;
    let logits = options.limits.max_total_projected_logits.min(options.max_model_work.projected_logits);
    JudgeLimits { per_head: ScoringLimits { max_candidates: 3, max_total_tokens: nodes.saturating_sub(1),
        max_nodes: nodes, max_depth: budget.max_output_tokens as usize, max_candidate_id_bytes: 64,
        max_projected_logits: logits }, max_total_prompt_tokens: options.limits.max_total_prompt_tokens,
        max_total_candidate_tokens: nodes, max_total_projected_logits: logits, max_output_bytes: budget.max_output_bytes }
}
fn input_ceiling(kind: Kind, args: &Int4Args, options: &Int4SourceSemanticOptions)
    -> Result<SourceSemanticInputFacts, CandidateError> {
    let source_bytes = args.max_input_bytes.min(options.limits.max_source_bytes);
    Ok(match kind {
        Kind::Summarize => SourceSemanticInputFacts { source_bytes, question_bytes: 0, passage_count: 0 },
        Kind::Answer => SourceSemanticInputFacts { source_bytes,
            question_bytes: args.max_input_bytes.min(options.limits.max_claim_bytes),
            passage_count: crate::candidate_cli::source::MAX_PASSAGES },
        _ => return Err(CandidateError::Arguments),
    })
}
