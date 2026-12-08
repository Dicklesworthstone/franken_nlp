//! One finite population of schema/source tasks in a real selected-row INT8 cohort.
use super::*;
use std::io::BufRead;
use crate::{
    batch::{BatchDocument, extract::ExtractionBatchArgs,
        source::{SourceBatchArgs, quantized::MAX_SOURCE_ARGUMENT_BYTES}},
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
        portable_int8::ProjectionWork, strict_int8::Int8Work},
    tasks::{BuiltInTask, ir::TaskBudget},
    tokenizer::untrusted::UntrustedEncoding,
};
use source::{Kind, SourceHostArgs};

pub(super) const PROTOCOL: &str = "fnlp-candidate-int8-structured-cohort-v1";
pub(super) const DEFAULTS_BYTES: usize = MAX_SOURCE_ARGUMENT_BYTES;
const MAX_WIRE_BYTES: u64 = 64 * MIB;

#[derive(Args)]
pub(crate) struct StructuredCohortCommand {
    /// Finite {id,text,task_args?} NDJSON file; '-' reads stdin until EOF.
    #[arg(default_value = "-")]
    pub(super) input: PathBuf,
    #[arg(long, value_parser = ["extract", "ner", "keyphrases", "summarize", "answer"])]
    pub(super) task: String,
    #[command(flatten)]
    pub(super) host: SourceHostArgs,
    /// Complete typed task defaults, using the existing batch task schema.
    #[arg(long, value_name = "FILE")]
    pub(super) defaults: Option<PathBuf>,
    /// Extract only: one exact schema shared by all original documents.
    #[arg(long, value_name = "FILE", conflicts_with = "defaults")]
    pub(super) schema: Option<PathBuf>,
    /// Extract only: compile shared schema membership against EACH document.
    #[arg(long, requires = "schema")]
    pub(super) source_membership: bool,
    /// Maximum complete documents in the one native cohort, 1..=64.
    #[arg(long)]
    pub(super) max_documents: usize,
    /// Score every legal row; exceeding this cap refuses instead of pruning.
    #[arg(long, default_value_t = 166_144)]
    pub(super) max_selected_rows: usize,
    /// Entire NDJSON wire input, including whitespace and line endings.
    #[arg(long, default_value_t = 8 * MIB)]
    pub(super) max_total_input_bytes: u64,
    /// Whole completed JSON response, including IDs, provenance and newline.
    #[arg(long, default_value_t = 16 * MIB)]
    pub(super) max_total_output_bytes: u64,
    /// Maximum wire bytes in one record, including CR/LF.
    #[arg(long, default_value_t = 1_048_576)]
    pub(super) max_line_bytes: usize,
    /// Whole-population native forward positions; never multiplied by rows.
    #[arg(long, default_value_t = 131_072)]
    pub(super) max_forward_positions: u64,
    /// Whole-population projected logits, including every legal selected row.
    #[arg(long, default_value_t = 100_000_000)]
    pub(super) max_projected_logits: u64,
    #[arg(long, default_value_t = 100_000_000_000)]
    pub(super) max_attention_pairs: u64,
    #[arg(long, default_value_t = 100_000_000_000)]
    pub(super) max_dot_products: u64,
    #[arg(long, default_value_t = 1_000_000_000_000_000)]
    pub(super) max_multiply_accumulates: u64,
    #[arg(skip)]
    pub(super) encoding: input_encoding::InputEncodingArgs,
    #[arg(skip)]
    pub(super) compute: compute::Args,
}

pub(super) fn definition() -> clap::Command {
    compute::definition(input_encoding::definition(StructuredCohortCommand::augment_args(
        clap::Command::new("structured-cohort")
            .about("Execute a finite collection of complete schema/source tasks in one INT8 native cohort")
            .long_about(concat!(
                "Read bounded ordered {id,text,task_args?} NDJSON through EOF and publish one completed JSON response. ",
                "--task selects extract, ner, keyphrases, summarize or answer. Every document keeps its original exact schema, ",
                "source bytes, causal context, grammar, citations and semantic finalizer. ",
                "Defaults and per-record task_args use the existing batch schemas; a non-null override replaces the whole default. ",
                "For answer, text is the question and task_args supplies the passages. Extract may use --schema, --defaults, ",
                "or a complete exact schema string in every task_args. --source-membership binds the shared schema to each source. ",
                "The decoder scores the complete legal selected-row set at every step. --max-selected-rows is a refusal bound, ",
                "never a top-k or approximate pruning rule. --compute-threads shares one physically joined numerical team. ",
                "All five native work flags cover the entire population and are never multiplied by documents or workers. ",
                "Per-document task and mask limits remain separate. Every record, complete plan, simultaneous KV allocation, ",
                "worker row and retained result is bounded before model weights are materialized. ",
                "Empty populations, duplicate IDs, malformed members and flush controls refuse the whole collection. ",
                "No output is published until every original task succeeds.")))))
        .mut_arg("context_tokens", |arg| arg.help("Per-document native context ceiling; each document keeps its original task KV authority"))
        .mut_arg("max_result_bytes", |arg| arg.help("Complete result byte ceiling for EACH original task"))
        .mut_arg("max_checkpoints", |arg| arg.help("One checkpoint allowance for the ENTIRE finite collection"))
        .mut_arg("max_mask_node_visits", |arg| arg.help("Mask traversal allowance PER document; aggregate admission uses the checked document ceiling"))
        .after_long_help(concat!(
            "Input, planning, model loading, execution and final publication observe one cooperative deadline; blocking IO is not preempted. ",
            "Safe-BPE uses one bounded tokenizer allowance for every untrusted segment of each complete record; ",
            "extraction shares that allowance between exact schema and source. Original source bytes are retained. ",
            "Results preserve input order and exact extraction JSON strings, with separate cohort and optional compute metadata. ",
            "A successful command requires the complete JSON object and exit 0. There are no streaming flushes, chunking, ",
            "packed-prefill, sampling, retries or durable jobs on this finite route."))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Envelope {
    pub max_documents: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub work: Int8Work,
    pub task: TaskBudget,
    pub max_mask_node_visits: u64,
}

impl StructuredCohortCommand {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut command = Self::from_arg_matches(matches)?;
        command.encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        command.compute = compute::Args::from_matches(matches)?;
        Ok(command)
    }
    pub(super) fn kind(&self) -> Result<Kind, CandidateError> {
        Kind::named(&self.task).ok_or(CandidateError::Arguments)
    }
    pub(super) fn task(&self) -> Result<BuiltInTask, CandidateError> {
        if self.task == "extract" { return Ok(BuiltInTask::Extract); }
        Ok(match self.kind()? { Kind::Ner => BuiltInTask::Ner, Kind::Keyphrases => BuiltInTask::Keyphrases,
            Kind::Summarize => BuiltInTask::Summarize, Kind::Answer => BuiltInTask::Answer })
    }
    pub(super) fn selected_rows(&self) -> Result<Int8JsonSparseLimits, CandidateError> {
        let limits = Int8JsonSparseLimits { max_rows_per_step: self.max_selected_rows };
        limits.validate().map_err(|_| CandidateError::Arguments)?;
        Ok(limits)
    }
    pub(super) fn work_ceiling(&self) -> Int8Work {
        Int8Work { forward_positions: self.max_forward_positions, projected_logits: self.max_projected_logits,
            attention_pairs: self.max_attention_pairs, projections: ProjectionWork {
                dot_products: self.max_dot_products, multiply_accumulates: self.max_multiply_accumulates } }
    }
    fn validate_files(&self) -> Result<(), CandidateError> {
        if self.task != "extract" && (self.schema.is_some() || self.source_membership)
            || self.schema.is_some() && self.defaults.is_some()
            || self.source_membership && self.schema.is_none() {
            return Err(CandidateError::Arguments);
        }
        for path in self.defaults.iter().chain(self.schema.iter()) {
            if path.as_os_str().is_empty() || path.as_os_str() == "-"
                || path.to_str().is_some_and(|text| text.contains("://")) {
                return Err(CandidateError::Arguments);
            }
        }
        Ok(())
    }
    pub(super) fn encoding_policy(&self, limits: Limits) -> Result<UntrustedEncoding, CandidateError> {
        if self.task == "extract" { extract::encoding_policy(&self.host, &self.encoding, limits) }
        else { self.encoding.policy(self.host.max_input_bytes, limits.max_prompt_tokens) }
    }
    pub(super) fn validate(&self) -> Result<(CandidateArgs, Limits, Envelope), CandidateError> {
        self.task()?;
        self.validate_files()?;
        self.selected_rows()?;
        if !(1..=64).contains(&self.max_documents)
            || !(1..=MAX_WIRE_BYTES).contains(&self.max_total_input_bytes)
            || !(1..=MAX_WIRE_BYTES).contains(&self.max_total_output_bytes)
            || self.max_line_bytes < self.host.max_input_bytes || self.max_line_bytes > 4 * 1024 * 1024
            || self.max_forward_positions == 0 || self.max_forward_positions > 16 * 1024 * 1024
            || self.max_projected_logits == 0 || self.max_attention_pairs == 0
            || self.max_dot_products == 0 || self.max_multiply_accumulates == 0 {
            return Err(CandidateError::Arguments);
        }
        let (mut args, mut limits) = self.host.common_with_encoding(self.input.clone(), &self.encoding)?;
        args.compute = self.compute;
        limits.compute = self.compute.admit_cohort_rows(self.max_documents)?;
        // Keep this single-context KV ceiling in every original TaskBudget.
        // The separately quoted native cohort owns simultaneous process KV.
        let task = self.host.task_budget(limits);
        task.validate().map_err(|_| CandidateError::Arguments)?;
        let encoding = self.encoding_policy(limits)?;
        if self.task == "extract" { extract::validate_preparation(&self.host, &encoding, limits)?; }
        if limits.preparation_bytes < self.preparation_floor(&encoding)? { return Err(CandidateError::Arguments); }
        let envelope = Envelope { max_documents: self.max_documents, input_bytes: self.max_total_input_bytes,
            output_bytes: self.max_total_output_bytes, work: self.work_ceiling(), task,
            max_mask_node_visits: product(self.host.max_mask_node_visits, self.max_documents as u64)? };
        #[cfg(feature = "asupersync-runtime")]
        {
            let quote = self.requirements(limits)?;
            if self.peak_bytes(limits, quote)? > limits.memory_bytes { return Err(CandidateError::Memory); }
        }
        Ok((args, limits, envelope))
    }
    fn preparation_floor(&self, encoding: &UntrustedEncoding) -> Result<u64, CandidateError> {
        let encoder = match encoding {
            UntrustedEncoding::ByteFallback => 0,
            UntrustedEncoding::SafeBpeV1(policy) => policy.requirements()
                .map_err(|_| CandidateError::Arguments)?.workspace_bytes,
        };
        let planning = self.host.planning();
        let compiler = if self.task == "extract" { extract::compiler(&self.host) } else { planning.compiler };
        let source_bytes = self.host.max_input_bytes.min(planning.source.index.max_source_bytes);
        let source_index = sum(&[product(source_bytes as u64, 64)?, 65_536])?
            .min(planning.source.index.max_index_bytes as u64);
        // Every retained document owns compiled states/transitions, its schema
        // and source graph. The index term bounds construction and retained
        // payload; requests exceeding the independent index limit still refuse.
        let per_document = sum(&[product(self.host.max_input_bytes as u64, 32)?,
            product(compiler.max_schema_bytes as u64, 32)?, product(self.host.max_result_bytes as u64, 16)?,
            product(compiler.max_states as u64, 512)?, product(compiler.max_transitions as u64, 128)?,
            source_index, 65_536])?;
        sum(&[256 * MIB, product(self.max_total_input_bytes, 8)?,
            product(self.max_line_bytes as u64, 32)?, product(DEFAULTS_BYTES as u64, 8)?,
            product(self.max_forward_positions, 64)?, product(self.max_total_output_bytes, 2)?,
            product(per_document, self.max_documents as u64)?, encoder])
    }
    pub(super) fn parse_defaults(&self, schema: Option<String>, json: Option<&str>, limits: Limits)
        -> Result<Defaults, CandidateError> {
        self.validate_files()?;
        if schema.is_some() != self.schema.is_some() || json.is_some() != self.defaults.is_some() {
            return Err(CandidateError::Arguments);
        }
        let ceiling = self.host.task_budget(limits);
        if self.task == "extract" {
            batch::extraction::parse_extract_defaults(&self.host, schema, json, self.source_membership, ceiling)
                .map(Defaults::Extract)
        } else {
            batch::parse_source_defaults(self.kind()?, &self.host, json, ceiling).map(Defaults::Source)
        }
    }
    #[cfg(feature = "asupersync-runtime")]
    pub(super) fn requirements(&self, limits: Limits)
        -> Result<crate::hosted::Int8StructuredCohortRequirements, CandidateError> {
        crate::hosted::Int8StructuredCohortBounds {
            max_documents: self.max_documents, context_tokens: self.host.context_tokens,
            preparation_reserve_bytes: limits.preparation_bytes, max_model_work: self.work_ceiling(),
            max_output_tokens_per_document: self.host.max_new_tokens as u64,
            max_output_bytes: self.max_total_output_bytes, allocator_reserve_bytes: 64 * MIB,
        }.requirements((limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(CandidateError::from)
    }
    #[cfg(feature = "asupersync-runtime")]
    pub(super) fn peak_bytes(&self, limits: Limits, quote: crate::hosted::Int8StructuredCohortRequirements)
        -> Result<u64, CandidateError> {
        sum(&[limits.weight_bytes, 128 * MIB, 64 * MIB, limits.preparation_bytes,
            quote.total_bytes().map_err(CandidateError::from)?, 65_536, 64 * 1024])
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let (args, limits, envelope) = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { let _ = args; runtime::source_tasks::cohort::execute(self, limits, envelope, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, envelope, input, output); Err(CandidateError::Unavailable) }
    }
}

pub(super) enum Defaults {
    Extract(Option<ExtractionBatchArgs>),
    Source(Option<SourceBatchArgs>),
}
pub(super) enum Records {
    Extract(Vec<BatchDocument<ExtractionBatchArgs>>),
    Source(Vec<BatchDocument<SourceBatchArgs>>),
}
pub(super) fn read_records(command: &StructuredCohortCommand, input: &mut impl BufRead,
    check: &impl Fn() -> Result<(), CandidateError>) -> Result<(Records, u64), CandidateError> {
    command.task()?;
    let bounds = super::finite_records::Bounds { max_documents: command.max_documents,
        max_line_bytes: command.max_line_bytes, max_total_input_bytes: command.max_total_input_bytes,
        max_source_bytes: command.host.max_input_bytes };
    if command.task == "extract" {
        super::finite_records::read(bounds, input, check).map(|(records, bytes)| (Records::Extract(records), bytes))
    } else {
        super::finite_records::read(bounds, input, check).map(|(records, bytes)| (Records::Source(records), bytes))
    }
}
fn product(value: u64, count: u64) -> Result<u64, CandidateError> {
    value.checked_mul(count).ok_or(CandidateError::Arguments)
}
fn sum(values: &[u64]) -> Result<u64, CandidateError> {
    values.iter().try_fold(0_u64, |sum, &n| sum.checked_add(n)).ok_or(CandidateError::Arguments)
}

#[cfg(test)] pub(super) mod tests;
