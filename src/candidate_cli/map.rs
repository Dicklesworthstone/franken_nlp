//! One long original document, losslessly partitioned before native map/merge.
//! Optional evidence-union ranking is distinct from neural global synthesis.
use super::*;
pub(super) mod summary;
pub(super) mod question;
pub(super) mod extraction;
pub(super) mod keyphrase_reduction;
pub(super) mod entity_reduction;
pub(super) mod encoding;
mod cohort;
use serde::de::DeserializeOwned;
use crate::{native_engine::{portable_int8::ProjectionWork, strict_int8::Int8Work},
    tasks::{BuiltInTask, mapreduce::{ChunkLimits, ExecutionLimits},
        ner::NerOptions, keyphrases::KeyphraseOptions, summarize::SummaryOptions,
        source_planning::quantized::{capacity::Int8SourceMapCapacity,
            long::{Int8SourceMapLimits, SourceMapTask}}}};

const MAX_MAP_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNKS: usize = 256;

#[derive(Args)]
pub(crate) struct MapCommand {
    /// One exact UTF-8 document, not NDJSON; '-' reads stdin.
    #[arg(default_value = "-")]
    pub(super) input: PathBuf,
    #[arg(long, value_parser = ["ner", "keyphrases", "summarize", "answer", "extract"])]
    pub(super) task: String,
    /// Shared context/model resources. Output-token and result limits apply
    /// to each chunk; input bytes apply to the complete original document.
    #[command(flatten)]
    pub(super) host: source::SourceHostArgs,
    #[command(flatten)]
    pub(super) summary: summary::SummaryArgs,
    #[command(flatten)]
    pub(super) keyphrases: keyphrase_reduction::KeyphraseReductionArgs,
    #[command(flatten)]
    pub(super) entities: entity_reduction::EntityReductionArgs,
    #[command(flatten)]
    pub(super) question: question::QuestionArgs,
    #[command(flatten)]
    pub(super) extraction: extraction::ExtractionArgs,
    #[command(flatten)]
    pub(super) encoding: encoding::EncodingArgs,
    #[arg(skip)]
    pub(super) compute: compute::Args,
    #[arg(skip)]
    pub(super) cohort_chunks: Option<usize>,
    #[arg(skip)]
    pub(super) max_selected_rows: Option<usize>,
    /// Complete typed options for the selected task; never prompt instructions.
    #[arg(long, value_name = "FILE")]
    pub(super) options: Option<PathBuf>,
    /// Fail rather than silently truncating the document at this count.
    #[arg(long, default_value_t = 64)]
    pub(super) max_chunks: usize,
    /// Optional additional byte ceiling; actual context fit is derived from
    /// the pinned task/template/schema, then checked by the real source encoder.
    #[arg(long)]
    pub(super) max_chunk_bytes: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    pub(super) max_tokenizer_calls: usize,
    /// Complete map/merge result, not a per-chunk result ceiling.
    #[arg(long, default_value_t = 16_777_216)]
    pub(super) max_map_result_bytes: usize,
    #[arg(long, default_value_t = 33_554_432)]
    pub(super) max_live_value_bytes: usize,
    #[arg(long, default_value_t = 67_108_864)]
    pub(super) max_total_value_bytes: usize,
    /// Additional modeled reduction/allocator headroom, not an RSS guarantee.
    #[arg(long, default_value_t = 64)]
    pub(super) reduction_reserve_mib: u64,
    /// Whole-document allowance; never renewed by another chunk or merge.
    #[arg(long, default_value_t = 64_000_000_000)]
    pub(super) max_total_mask_node_visits: u64,
    #[arg(long, default_value_t = 262_144)]
    pub(super) max_forward_positions: u64,
    #[arg(long, default_value_t = 10_000_000_000)]
    pub(super) max_projected_logits: u64,
    #[arg(long, default_value_t = 1_000_000_000_000)]
    pub(super) max_attention_pairs: u64,
    #[arg(long, default_value_t = 1_000_000_000_000)]
    pub(super) max_dot_products: u64,
    #[arg(long, default_value_t = 10_000_000_000_000_000)]
    pub(super) max_multiply_accumulates: u64,
}

pub(super) fn definition() -> clap::Command {
    compute::definition(encoding::definition(MapCommand::augment_args(clap::Command::new("map")
        .about("Process a long document with source-aligned, independent native chunk results")
        .long_about("Losslessly partition one UTF-8 document using the actual pinned task scaffold and source encoder, then run NER, keyphrases or cited summaries on one resident candidate model. By default output retains ordered independent chunk results and original-document coordinates; it is not a global synthesized summary, global entity census or global ranking. Add --reduce-entities with --task ner for one document-wide union of exact surface/type pairs. Each group retains original byte/scalar evidence and ambiguity from every proposing chunk. Names and aliases are not resolved, and matching text in chunks that did not propose the type adds no evidence. Add --reduce-summary with --task summarize for exact bullet/evidence union and a final document-wide ranking of existing bullets, without a neural synthesis pass. Add --reduce-keyphrases with --task keyphrases for exact phrase/evidence union and one document-wide support/rank ordering; --document-keyphrases controls final top-k, never intermediate pruning. Use --task answer --question FILE for independent passage-scoped QA with original-source citations; all differing answer texts remain visible without majority voting or a global answer. Use --task extract --schema FILE for independent exact-schema JSON strings; --source-membership adds verbatim source evidence in original coordinates. Required fields must be satisfiable in each chunk by default. Add --reconcile-object to derive partial root objects by relaxing only root required fields, then combine complementary properties into one independently validated original-schema object. Exactly equal atomic values retain all origins; conflicting values or missing final required fields refuse the complete document. Nested objects and arrays remain atomic. This explicit mode supports the same compact input, bounded prompt morsels and persistent compute team. Source verification uses the remaining original whole-document allowance; no mode repairs or invents a missing value. No mode establishes overlapping-window analysis or single-context equivalence. No partial success is published."))))
        .mut_arg("compute_threads", |arg| arg.help("Coordinator plus persistent INT8 row workers, 1..=64, for complete source maps, extraction, QA and neural summary/answer synthesis. One fixed team spans every chunk, evidence pass and hierarchy level; --prefill-rows uses that same team. Default 1 is serial. Worker, prompt and complete-document storage are admitted before private IO"))
        .arg(clap::Arg::new("cohort_chunks").long("cohort-chunks").value_name("N")
            .value_parser(clap::value_parser!(usize)).conflicts_with("prefill_rows")
            .help("Execute up to N discovery chunks through shared native layers, 1..=64; supports exact reducers, flat or hierarchical neural summary/answer synthesis, persistent workers and compact input. Hierarchy continuation is scalar; packed prompt prefill uses a separate schedule"))
        .arg(clap::Arg::new("max_selected_rows").long("max-selected-rows").value_name("N")
            .value_parser(clap::value_parser!(usize)).requires("cohort_chunks")
            .help("Complete legal-token projection ceiling per cohort row, 1..=166144 (default 166144); exceeding it refuses, never prunes candidates"))
}

impl MapCommand {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut command = Self::from_arg_matches(matches)?;
        command.encoding.input = input_encoding::InputEncodingArgs::from_matches(matches)?;
        command.compute = compute::Args::from_matches(matches)?;
        command.cohort_chunks = matches.try_get_one::<usize>("cohort_chunks").ok().flatten().copied();
        command.max_selected_rows = matches.try_get_one::<usize>("max_selected_rows").ok().flatten().copied();
        Ok(command)
    }
    pub(super) fn kind(&self) -> Result<BuiltInTask, CandidateError> {
        match self.task.as_str() { "ner" => Ok(BuiltInTask::Ner), "keyphrases" => Ok(BuiltInTask::Keyphrases),
            "summarize" => Ok(BuiltInTask::Summarize), "answer" => Ok(BuiltInTask::Answer),
            "extract" => Ok(BuiltInTask::Extract), _ => Err(CandidateError::Arguments) }
    }
    pub(super) fn validate(&self) -> Result<(CandidateArgs, Limits), CandidateError> {
        self.kind()?;
        let encoding = self.encoding.limits(self)?;
        self.question.validate(&self.task)?;
        self.extraction.validate(&self.task)?;
        if self.task == "extract" && self.options.is_some() { return Err(CandidateError::Arguments); }
        self.summary.validate(&self.task, self.max_map_result_bytes)?;
        self.keyphrases.validate(&self.task, self.max_map_result_bytes)?;
        let (mut args, mut limits) = self.host.common(self.input.clone())?;
        let prefill = self.extraction.prefill()?;
        self.cohort_selection()?;
        args.compute = self.compute;
        limits.compute = match self.cohort_chunks {
            Some(rows) => self.compute.admit_cohort_rows(rows)?,
            None => self.compute.admit_prefill(prefill)?,
        };
        if self.host.max_input_bytes < 4 || !(1..=MAX_CHUNKS).contains(&self.max_chunks)
            || !(1..=1_000_000).contains(&self.max_tokenizer_calls)
            || self.max_chunk_bytes.is_some_and(|n| !(4..=MAX_INPUT_BYTES).contains(&n))
            || [self.max_map_result_bytes, self.max_live_value_bytes, self.max_total_value_bytes]
                .iter().any(|&n| !(1..=MAX_MAP_BYTES).contains(&n))
            || self.max_map_result_bytes > self.max_live_value_bytes
            || self.host.max_result_bytes > self.max_map_result_bytes
            || self.max_map_result_bytes > self.max_total_value_bytes
            || self.reduction_reserve_mib == 0
            || self.max_total_mask_node_visits < self.host.max_mask_node_visits
            || self.max_total_mask_node_visits > 1_000_000_000_000_000
            || self.max_forward_positions == 0 || self.max_forward_positions > 16 * 1024 * 1024
            || self.max_projected_logits == 0 || self.max_attention_pairs == 0
            || self.max_dot_products == 0 || self.max_multiply_accumulates == 0
            || self.options.as_ref().is_some_and(|p| p.as_os_str().is_empty() || p.as_os_str() == "-") {
            return Err(CandidateError::Arguments);
        }
        let reduction = self.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)?;
        if let Some(entities) = self.entities.limits(&self.task, self.max_map_result_bytes)? {
            if entities.workspace_bytes().map_err(|_| CandidateError::Arguments)? > reduction {
                return Err(CandidateError::Arguments);
            }
        }
        if reduction > limits.memory_bytes { return Err(CandidateError::Arguments); }
        // The host retains ALL prepared prompts/grammars before any forward.
        // Price that aggregate, plus complete-result staging, not one chunk's
        // tokenizer and a byte count masquerading as a whole-document charge.
        let per_chunk = (self.host.context_tokens as u64).checked_mul(32)
            .and_then(|n| n.checked_add(u64::from(self.host.max_grammar_states).checked_mul(512)?))
            .and_then(|n| n.checked_add(self.extraction.schema_reserve_per_chunk()))
            .ok_or(CandidateError::Arguments)?;
        let floor = per_chunk.checked_mul(self.max_chunks as u64)
            .and_then(|n| n.checked_add(256 * MIB))
            .and_then(|n| n.checked_add(self.host.max_input_bytes as u64 * 64))
            .and_then(|n| n.checked_add((self.max_map_result_bytes as u64
                + if self.cohort_chunks.is_some() { 8192 } else { 4096 }) * 2))
            .ok_or(CandidateError::Arguments)?;
        let floor = floor.checked_add(encoding.map(|limits| limits.workspace_bytes()).transpose()?.unwrap_or(0))
            .ok_or(CandidateError::Arguments)?;
        if limits.preparation_bytes < floor { return Err(CandidateError::Arguments); }
        self.question.synthesis.check_memory(self, limits)?;
        self.extraction.check_schedule_memory(self, &args, limits)?;
        Ok((args, limits))
    }
    pub(super) fn map_task(&self, raw: Option<&str>) -> Result<SourceMapTask, CandidateError> {
        let task = match self.kind()? {
            BuiltInTask::Ner => {
                let options = options::<NerOptions>(raw)?;
                options.schema_source().map_err(|_| CandidateError::Planning)?;
                SourceMapTask::Ner(options)
            }
            BuiltInTask::Keyphrases => {
                let options = options::<KeyphraseOptions>(raw)?;
                options.schema_source().map_err(|_| CandidateError::Planning)?;
                SourceMapTask::Keyphrases(options)
            }
            BuiltInTask::Summarize => {
                let options = options::<SummaryOptions>(raw)?;
                options.schema_source().map_err(|_| CandidateError::Planning)?;
                SourceMapTask::Summarize(options)
            }
            _ => return Err(CandidateError::Arguments),
        };
        Ok(task)
    }
    pub(super) fn work_ceiling(&self) -> Int8Work {
        Int8Work { forward_positions: self.max_forward_positions, projected_logits: self.max_projected_logits,
            attention_pairs: self.max_attention_pairs, projections: ProjectionWork {
                dot_products: self.max_dot_products, multiply_accumulates: self.max_multiply_accumulates } }
    }
    pub(super) fn admit_work(&self, work: Int8Work, masks: u64) -> Result<(), CandidateError> {
        let max = self.work_ceiling();
        if work.forward_positions > max.forward_positions || work.projected_logits > max.projected_logits
            || work.attention_pairs > max.attention_pairs || !work.projections.fits(max.projections)
            || masks > self.max_total_mask_node_visits { return Err(CandidateError::Planning); }
        Ok(())
    }
    pub(super) fn mapping(&self, capacity: Int8SourceMapCapacity) -> Result<Int8SourceMapLimits, CandidateError> {
        // Four bytes leave room for one UTF-8 scalar. The actual source count
        // still decides fit, and ChunkPlan preserves scalar and CRLF boundaries.
        if capacity.max_source_tokens() < 4 { return Err(CandidateError::Planning); }
        let default_bytes = if self.encoding.limits(self)?.is_some() {
            self.host.context_tokens
        } else { capacity.max_source_tokens() };
        let bytes = self.max_chunk_bytes.unwrap_or(default_bytes);
        let chunks = capacity.constrain_chunks(ChunkLimits {
            max_input_bytes: self.host.max_input_bytes,
            max_chunk_bytes: bytes.min(self.host.max_input_bytes.max(4)),
            max_chunk_tokens: capacity.max_source_tokens(), context_tokens: self.host.context_tokens,
            reserved_tokens: capacity.reserved_tokens(), max_chunks: self.max_chunks,
            max_tokenizer_calls: self.max_tokenizer_calls,
        }).map_err(|_| CandidateError::Planning)?;
        Ok(self.mapping_limits(chunks))
    }
    pub(super) fn mapping_limits(&self, chunks: ChunkLimits) -> Int8SourceMapLimits {
        Int8SourceMapLimits { chunks,
            reduction: ExecutionLimits { map_batch_chunks: self.cohort_chunks.unwrap_or(1), reduce_fan_in: 8,
                max_reduction_levels: 8, max_task_calls: 1024,
                max_value_bytes: self.max_map_result_bytes, max_live_value_bytes: self.max_live_value_bytes,
                max_total_value_bytes: self.max_total_value_bytes, max_result_bytes: self.max_map_result_bytes },
            max_model_work: self.work_ceiling(), mask_limits: self.host.masks(),
            mask_visits_per_chunk: self.host.max_mask_node_visits, max_mask_visits: self.max_total_mask_node_visits }
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let (args, limits) = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::map_tasks::execute(self, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(CandidateError::Unavailable) }
    }
}

fn options<T: DeserializeOwned + Default>(raw: Option<&str>) -> Result<T, CandidateError> {
    let Some(raw) = raw else { return Ok(T::default()); };
    if raw.len() > source::OPTIONS_BYTES { return Err(CandidateError::Input); }
    let value = canonjson::parse_str_with_limits(raw, canonjson::ParseLimits {
        max_depth: 8, max_string_bytes: source::OPTIONS_BYTES,
    }).map_err(|_| CandidateError::Input)?;
    serde_json::from_value(value).map_err(|_| CandidateError::Input)
}

#[cfg(test)] pub(super) mod tests;
