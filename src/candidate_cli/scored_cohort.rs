//! A finite, complete population of real INT8 scoring tasks in one native cohort.
//! This command has one aggregate result, not streaming record/flush semantics.
use super::*;
use std::io::BufRead;
use serde::de::DeserializeOwned;
use crate::{batch::{BatchDocument, classify::ClassificationBatchArgs, judge::JudgeBatchArgs},
    native_engine::strict_int8::Int8Work,
    tasks::sentiment::batch::SentimentBatchArgs,
    tokenizer::untrusted::UntrustedEncoding};
use super::{scored::ScoredArgs, scored_batch::{Defaults, ScoreTask}};
pub(super) use super::scored_batch::DEFAULTS_BYTES;

pub(super) const PROTOCOL: &str = "fnlp-candidate-int8-score-cohort-v1";
const MAX_WIRE_BYTES: u64 = 64 * MIB;

#[derive(Args)]
pub(crate) struct ScoreCohortCommand {
    #[arg(long, value_parser = ["classify", "sentiment", "judge"])]
    pub(super) task: String,
    #[command(flatten)]
    pub(super) host: ScoredArgs,
    #[arg(skip)]
    pub(super) encoding: input_encoding::InputEncodingArgs,
    #[arg(skip)]
    pub(super) judge_encoding: super::judge::EncodingArgs,
    #[arg(skip)]
    pub(super) compute: compute::Args,
    /// Fixed task settings, using the exact score-batch defaults schema.
    #[arg(long, value_name = "FILE")]
    pub(super) defaults: Option<PathBuf>,
    /// Maximum complete documents retained before the one native invocation.
    #[arg(long)]
    pub(super) max_documents: usize,
    /// Maximum simultaneous native heads across ALL documents, 1..=64.
    #[arg(long)]
    pub(super) max_heads: usize,
    /// Entire NDJSON input including whitespace and line endings.
    #[arg(long, default_value_t = 8 * MIB)]
    pub(super) max_total_input_bytes: u64,
    /// Whole completed JSON response including IDs, provenance and newline.
    #[arg(long, default_value_t = 16 * MIB)]
    pub(super) max_total_output_bytes: u64,
    /// Maximum wire bytes in one record, including CR/LF.
    #[arg(long, default_value_t = 1_048_576)]
    pub(super) max_line_bytes: usize,
}

pub(super) fn definition() -> clap::Command {
    compute::definition(super::judge::encoding_definition(ScoreCohortCommand::augment_args(
        clap::Command::new("score-cohort")
            .about("Score one finite collection of complete documents in a real INT8 native cohort")
            .long_about(concat!(
                "Read a bounded ordered {id,text,task_args?} NDJSON population and publish one completed JSON response. ",
                "--task selects classify, sentiment or judge. Defaults and per-record task_args use the exact score-batch schemas; ",
                "a non-null task_args replaces the whole default and may only shrink the host task budget. ",
                "Every document retains all labels, axes, pairwise orders, rubric criteria and original-source evidence heads. ",
                "--max-heads counts ALL these heads, not just documents, and is at most 64. Complete documents are never split. ",
                "The finite population must end at EOF; empty populations, duplicate IDs, malformed records and flush controls are refused. ",
                "No result is published until every head and original task finalizer succeeds. A later failure never yields partial document success. ",
                "All five native work flags cover the whole population and are never multiplied by document or head counts. ",
                "Simultaneous KV, retained plans, every per-document output, aggregate staging and optional worker rows are admitted before input/model IO. ",
                "--compute-threads keeps one physically joined numerical team for the entire cohort. ",
                "This route shares actual projections across documents; it does not apply packed prompt-prefill, silently fall back to serial tasks, ",
                "change score spaces, persist content, or alter score-batch and score-job contracts.")))
        .mut_arg("input", |arg| arg.help("Finite {id,text,task_args?} NDJSON file, or '-' for stdin; EOF closes the population"))
        .mut_arg("context_tokens", |arg| arg.help("Per-head context ceiling; the complete simultaneous head set is admitted"))
        .mut_arg("max_result_bytes", |arg| arg.help("Complete result ceiling for EACH original document; intermediate results remain charged"))
        .mut_arg("max_checkpoints", |arg| arg.help("One native checkpoint allowance for the ENTIRE finite cohort"))))
        .after_long_help(concat!(
            "The result preserves input order and each original task result, with separate native cohort and optional compute receipts. ",
            "A successful command requires the complete JSON object and exit 0; a broken pipe or expired publication is an error. ",
            "--input-encoding safe-bpe-v1 gives each complete record one tokenizer allowance shared by all untrusted segments and heads. ",
            "Judgment additionally accepts --max-tokenizer-input-bytes and --max-tokenizer-output-tokens for complete-record work. ",
            "Byte-fallback remains the default. No sampling, thinking, tools, prompt-row schedule, retry or calibrated-confidence claim. ",
            "Input, planning, model loading, execution and publication observe one cooperative deadline; blocking IO is not preempted."))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Envelope {
    pub max_documents: usize,
    pub max_heads: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub work: Int8Work,
}
impl ScoreCohortCommand {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut command = Self::from_arg_matches(matches)?;
        command.encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        command.judge_encoding = super::judge::EncodingArgs::from_arg_matches(matches)?;
        command.compute = compute::Args::from_matches(matches)?;
        Ok(command)
    }
    pub(super) fn kind(&self) -> Result<ScoreTask, CandidateError> {
        ScoreTask::named(&self.task).ok_or(CandidateError::Arguments)
    }
    pub(super) fn encoding_policy(&self) -> Result<UntrustedEncoding, CandidateError> {
        if self.kind()? == ScoreTask::Judge { self.judge_encoding.policy(&self.encoding) }
        else {
            if !self.judge_encoding.is_default() { return Err(CandidateError::Arguments); }
            self.host.encoding_policy(&self.encoding)
        }
    }
    pub(super) fn validate(&self) -> Result<(CandidateArgs, Limits, Envelope), CandidateError> {
        self.kind()?;
        if self.max_documents == 0 || self.max_documents > self.max_heads || self.max_heads > 64
            || !(1..=MAX_WIRE_BYTES).contains(&self.max_total_input_bytes)
            || !(1..=MAX_WIRE_BYTES).contains(&self.max_total_output_bytes)
            || self.max_line_bytes < self.host.max_input_bytes || self.max_line_bytes > 4 * 1024 * 1024
            || self.defaults.as_ref().is_some_and(|path| path.as_os_str().is_empty()
                || path.as_os_str() == "-" || path.to_str().is_some_and(|p| p.contains("://"))) {
            return Err(CandidateError::Arguments);
        }
        let encoding = self.encoding_policy()?;
        let selected = if self.kind()? == ScoreTask::Judge { input_encoding::InputEncodingArgs::default() }
            else { self.encoding.clone() };
        let (mut args, mut limits) = self.host.common_with_encoding(&selected)?;
        args.compute = self.compute;
        limits.compute = self.compute.admit_cohort_rows(self.max_heads)?;
        let contexts = [self.host.context_tokens; 64];
        limits.kv_bytes = Int8MemoryRequirement::for_cohort(&contexts[..self.max_heads])
            .map_err(|_| CandidateError::Arguments)?.kv_bytes;
        let encoder = match encoding {
            UntrustedEncoding::ByteFallback => 0,
            UntrustedEncoding::SafeBpeV1(policy) => policy.requirements()
                .map_err(|_| CandidateError::Arguments)?.workspace_bytes,
        };
        // The first owner covers every parsed record, the one transient JSON
        // tree/encoder, defaults, compiled prompts and publication staging.
        // It stays live alongside the separately transferred host-plan charge.
        let floor = sum(&[256 * MIB, product(self.max_total_input_bytes, 8)?,
            product(self.max_line_bytes as u64, 32)?, product(DEFAULTS_BYTES as u64, 8)?,
            product(self.host.max_forward_positions, 64)?, product(self.max_total_output_bytes, 2)?,
            product(self.max_documents as u64, 65_536)?, encoder])?;
        if limits.preparation_bytes < floor { return Err(CandidateError::Arguments); }
        let envelope = Envelope { max_documents: self.max_documents, max_heads: self.max_heads,
            input_bytes: self.max_total_input_bytes, output_bytes: self.max_total_output_bytes,
            work: self.host.work_ceiling() };
        #[cfg(feature = "asupersync-runtime")]
        {
            let quote = self.requirements(limits)?;
            if self.peak_bytes(limits, quote)? > limits.memory_bytes { return Err(CandidateError::Memory); }
        }
        Ok((args, limits, envelope))
    }
    pub(super) fn parse_defaults(&self, text: Option<&str>, limits: Limits) -> Result<Defaults, CandidateError> {
        scored_batch::parse_defaults(self.kind()?, &self.host, text, self.host.budget(limits))
    }
    #[cfg(feature = "asupersync-runtime")]
    pub(super) fn requirements(&self, limits: Limits)
        -> Result<crate::hosted::Int8ScoredDocumentCohortRequirements, CandidateError> {
        crate::hosted::Int8ScoredDocumentCohortBounds {
            max_documents: self.max_documents, max_heads: self.max_heads, context_tokens: self.host.context_tokens,
            preparation_reserve_bytes: limits.preparation_bytes, max_model_work: self.host.work_ceiling(),
            max_document_output_bytes: self.host.max_result_bytes as u64,
            max_output_bytes: self.max_total_output_bytes, allocator_reserve_bytes: 64 * MIB,
        }.requirements((limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(CandidateError::from)
    }
    #[cfg(feature = "asupersync-runtime")]
    pub(super) fn peak_bytes(&self, limits: Limits, quote: crate::hosted::Int8ScoredDocumentCohortRequirements)
        -> Result<u64, CandidateError> {
        sum(&[limits.weight_bytes, 128 * MIB, 64 * MIB, limits.preparation_bytes,
            quote.total_bytes().map_err(CandidateError::from)?, 65_536, 64 * 1024])
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let (args, limits, envelope) = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { let _ = args; runtime::scored_tasks::cohort::execute(self, limits, envelope, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, envelope, input, output); Err(CandidateError::Unavailable) }
    }
}

/// Each branch retains the exact existing stream argument type. There is no
/// permissive JSON patch, synthesized fallback or executable input identity.
pub(super) enum Records {
    Classify(Vec<BatchDocument<ClassificationBatchArgs>>),
    Sentiment(Vec<BatchDocument<SentimentBatchArgs>>),
    Judge(Vec<BatchDocument<JudgeBatchArgs>>),
}
pub(super) fn read_records(command: &ScoreCohortCommand, input: &mut impl BufRead,
    check: &impl Fn() -> Result<(), CandidateError>) -> Result<(Records, u64), CandidateError> {
    match command.kind()? {
        ScoreTask::Classify => read_population(command, input, check).map(|(records, bytes)| (Records::Classify(records), bytes)),
        ScoreTask::Sentiment => read_population(command, input, check).map(|(records, bytes)| (Records::Sentiment(records), bytes)),
        ScoreTask::Judge => read_population(command, input, check).map(|(records, bytes)| (Records::Judge(records), bytes)),
    }
}
fn read_population<A: DeserializeOwned>(command: &ScoreCohortCommand, input: &mut impl BufRead,
    check: &impl Fn() -> Result<(), CandidateError>) -> Result<(Vec<BatchDocument<A>>, u64), CandidateError> {
    let mut records: Vec<BatchDocument<A>> = Vec::new();
    records.try_reserve_exact(command.max_documents).map_err(|_| CandidateError::Memory)?;
    let mut total = 0_u64;
    loop {
        check()?;
        let next = text_batch::read_line(input, command.max_line_bytes, &mut total, command.max_total_input_bytes);
        check()?;
        let Some(line) = next? else { break; };
        if line.trim().is_empty() { continue; }
        if records.len() == command.max_documents { return Err(CandidateError::Input); }
        let parsed = parse_record(&line, command.max_line_bytes, command.host.max_input_bytes);
        check()?;
        let record: BatchDocument<A> = parsed?;
        if records.iter().any(|prior| prior.id == record.id) { return Err(CandidateError::Input); }
        records.push(record);
    }
    if records.is_empty() { return Err(CandidateError::Input); }
    Ok((records, total))
}
fn parse_record<A: DeserializeOwned>(line: &str, wire_cap: usize, source_cap: usize)
    -> Result<BatchDocument<A>, CandidateError> {
    if line.len() > wire_cap { return Err(CandidateError::Input); }
    let value = canonjson::parse_str_with_limits(line, canonjson::ParseLimits {
        max_depth: 16, max_string_bytes: wire_cap,
    }).map_err(|_| CandidateError::Input)?;
    let record: BatchDocument<A> = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
    if record.id.is_empty() || record.id.len() > 128 || record.id.chars().any(char::is_control)
        || record.text.len() > source_cap { return Err(CandidateError::Input); }
    Ok(record)
}
fn product(value: u64, count: u64) -> Result<u64, CandidateError> {
    value.checked_mul(count).ok_or(CandidateError::Arguments)
}
fn sum(values: &[u64]) -> Result<u64, CandidateError> {
    values.iter().try_fold(0_u64, |sum, &n| sum.checked_add(n)).ok_or(CandidateError::Arguments)
}

#[cfg(test)] pub(super) mod tests;
