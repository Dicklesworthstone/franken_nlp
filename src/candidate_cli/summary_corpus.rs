//! Complete-document cited summaries over resident INT8 populations.
//! The same fixed document policy is authenticated by the durable route.
use super::*;
use crate::{
    batch::{BatchLimits, BatchWork, source::quantized::summary::{Int8SummaryDocumentBatchConfig,
        memory::{Int8SummaryDocumentMemoryLimits, Int8SummaryDocumentMemoryRequirement,
            Int8SummaryDocumentCohortMemoryRequirement}}},
    candidate_cli::{batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES}, stream::Failure},
    native_engine::{portable_int8::ProjectionWork, constrained_int8::sparse::Int8JsonSparseLimits,
        strict_int8::{Int8Work, prefill::Int8PrefillLimits}},
    corpus::summarize::CorpusSummaryLimits,
    tasks::{summarize::SummaryOptions, ir::TaskBudget, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::{SourcePlanningLimits, quantized::long::{Int8SourceMapLimits,
            summary::{Int8SummaryLimits, INT8_CORPUS_SUMMARY_EXECUTION,
                synthesis::{SummarySynthesisLimits, INT8_SUMMARY_SYNTHESIS_EXECUTION,
                    hierarchy::{SummaryHierarchyLimits, INT8_SUMMARY_HIERARCHY_EXECUTION}}}}}},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

/// Fixed options and limits for each complete original document. Records cannot
/// replace task options, reduction policy or any population authority.
#[derive(Args)]
pub(in crate::candidate_cli) struct SummaryDocumentArgs {
    #[command(flatten)]
    pub host: source::SourceHostArgs,
    #[command(flatten)]
    pub prefill: source::prefill::SourcePrefillArgs,
    #[command(flatten)]
    synthesis: map::summary::synthesis::SynthesisArgs,
    /// Explicitly select the default exact bullet/evidence union.
    #[arg(long, conflicts_with = "synthesize_summary")]
    reduce_summary: bool,
    /// Final document-wide bullet cap, applied once after the complete union.
    #[arg(long, conflicts_with = "synthesize_summary")]
    summary_bullets: Option<usize>,
    #[arg(long, conflicts_with = "synthesize_summary")]
    max_unique_summary_bullets: Option<usize>,
    #[arg(long, conflicts_with = "synthesize_summary")]
    max_summary_citations: Option<usize>,
    #[arg(long, conflicts_with = "synthesize_summary")]
    max_summary_evidence_spans: Option<usize>,
    #[arg(long, conflicts_with = "synthesize_summary")]
    max_summary_scan_steps: Option<u64>,
    /// Complete SummaryOptions JSON fixed for the population; defaults only when omitted.
    #[arg(long, value_name = "FILE")]
    pub options: Option<PathBuf>,
    #[arg(long, default_value_t = 64)]
    max_chunks: usize,
    /// Original source bytes per candidate chunk; the exact summary scaffold tightens token fit.
    #[arg(long)]
    max_chunk_bytes: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    max_tokenizer_calls: usize,
    /// Complete cited summary result, including retained discovery and continuation receipts.
    #[arg(long, default_value_t = 16_777_216)]
    max_map_result_bytes: usize,
    #[arg(long, default_value_t = 33_554_432)]
    max_live_value_bytes: usize,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_value_bytes: usize,
    #[arg(long, default_value_t = 64)]
    reduction_reserve_mib: u64,
    /// Complete-document mask allowance, separate from per-chunk and whole-run limits.
    #[arg(long, default_value_t = 64_000_000_000)]
    max_document_mask_node_visits: u64,
    #[arg(long, default_value_t = 262_144)]
    max_document_forward_positions: u64,
    #[arg(long, default_value_t = 10_000_000_000)]
    max_document_projected_logits: u64,
    #[arg(long, default_value_t = 1_000_000_000_000)]
    max_document_attention_pairs: u64,
    #[arg(long, default_value_t = 1_000_000_000_000)]
    max_document_dot_products: u64,
    #[arg(long, default_value_t = 10_000_000_000_000_000)]
    max_document_multiply_accumulates: u64,
    #[arg(skip)]
    encoding: input_encoding::InputEncodingArgs,
    #[command(flatten)]
    encoding_work: jobs::EncodingWorkArgs,
    #[arg(skip)]
    compute: compute::Args,
}

pub(in crate::candidate_cli) struct SummaryDocumentLimits {
    pub common: CandidateArgs,
    pub shared: Limits,
    pub task: TaskBudget,
    pub planning: SourcePlanningLimits,
    pub mapping: Int8SourceMapLimits,
    pub aggregation: Int8SummaryLimits,
    pub synthesis: Option<SummarySynthesisLimits>,
    pub hierarchy: Option<SummaryHierarchyLimits>,
    pub encoding: UntrustedEncoding,
    pub encoding_work: Option<SafeBpeWorkLimits>,
    pub prefill: Option<Int8PrefillLimits>,
    pub reduction_reserve_bytes: u64,
}

impl SummaryDocumentLimits {
    pub(in crate::candidate_cli) fn summary_mode(&self) -> &'static str {
        if self.hierarchy.is_some() { "hierarchical_quote_synthesis" }
        else if self.synthesis.is_some() { "collected_evidence_synthesis" }
        else { "exact_bullet_evidence_union" }
    }
    pub(in crate::candidate_cli) fn execution(&self) -> &'static str {
        if self.hierarchy.is_some() { INT8_SUMMARY_HIERARCHY_EXECUTION }
        else if self.synthesis.is_some() { INT8_SUMMARY_SYNTHESIS_EXECUTION }
        else { INT8_CORPUS_SUMMARY_EXECUTION }
    }
    #[cfg_attr(not(all(feature = "metadata-store", target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
    pub(in crate::candidate_cli) fn encoding_scope(&self) -> &'static str {
        "one-original-source-with-preparation-reconstruction-and-all-summary-passes-v1"
    }
}

/// Public provenance contains fixed policy only, never input or generated text.
#[derive(Serialize)]
pub(in crate::candidate_cli) struct SynthesisPolicy {
    max_evidence_segments: usize, max_evidence_bytes: usize, verification: GroundingBudget,
}
impl From<SummarySynthesisLimits> for SynthesisPolicy {
    fn from(limits: SummarySynthesisLimits) -> Self {
        let SummarySynthesisLimits { max_evidence_segments, max_evidence_bytes, verification } = limits;
        Self { max_evidence_segments, max_evidence_bytes, verification }
    }
}

/// Compose these fixed document options into either a live corpus or a durable
/// job definition. The caller supplies its own input and population arguments.
pub(in crate::candidate_cli) fn document_definition(command: clap::Command) -> clap::Command {
    compute::definition(input_encoding::definition(SummaryDocumentArgs::augment_args(command)))
        .mut_arg("max_input_bytes", |arg| arg.default_value("1048576")
            .help("Maximum decoded COMPLETE original source bytes per record"))
        .mut_arg("preparation_mib", |arg| arg.default_value("1024"))
        .mut_arg("max_mask_node_visits", |arg| arg.help("Per-native-pass mask visits, including the terminal EOS; discovery and continuation share document/run limits"))
        .mut_arg("max_checkpoints", |arg| arg.help("Original cooperative checkpoint ceiling across the complete population"))
        .mut_arg("compute_threads", |arg| arg.help("One persistent INT8 projection team, 1..=64, across every record, discovery chunk and synthesis pass; composes with --prefill-rows"))
        .mut_arg("max_total_tokenizer_input_bytes", |arg| arg.help("Bytes encoded across ONE complete original source operation, including preparation, reconstruction, failed probes and every synthesis pass; safe-bpe-v1 only"))
        .mut_arg("max_total_tokenizer_output_tokens", |arg| arg.help("Encoded tokens across ONE complete original source operation, including every synthesis pass; safe-bpe-v1 only"))
        .mut_arg("max_total_tokenizer_pair_checks", |arg| arg.help("BPE pair checks across ONE complete original source operation, including every synthesis pass; safe-bpe-v1 only"))
        .mut_arg("max_total_tokenizer_pair_bytes", |arg| arg.help("Examined BPE pair bytes across ONE complete original source operation, including every synthesis pass; safe-bpe-v1 only"))
}

impl SummaryDocumentArgs {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut args = Self::from_arg_matches(matches)?;
        args.encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        args.compute = compute::Args::from_matches(matches)?;
        Ok(args)
    }

    pub(in crate::candidate_cli) fn admit(&self, input: PathBuf) -> Result<SummaryDocumentLimits, CandidateError> {
        let (mut common, mut shared) = self.host.common(input)?;
        let prefill = self.prefill.limits()?;
        self.synthesis.validate("summarize", self.reduce_summary)?;
        let hierarchy = self.synthesis.hierarchy.limits(self.synthesis.synthesize_summary)?;
        if self.synthesis.synthesize_summary && (self.summary_bullets.is_some()
            || self.max_unique_summary_bullets.is_some() || self.max_summary_citations.is_some()
            || self.max_summary_evidence_spans.is_some() || self.max_summary_scan_steps.is_some()) {
            return Err(CandidateError::Arguments);
        }
        common.compute = self.compute;
        shared.compute = self.compute.admit_prefill(prefill)?;
        if self.options.as_ref().is_some_and(|p| p.as_os_str().is_empty() || p.as_os_str() == "-")
            || !(4..=MAX_INPUT_BYTES).contains(&self.host.max_input_bytes)
            || !(1..=256).contains(&self.max_chunks)
            || !(1..=1_000_000).contains(&self.max_tokenizer_calls)
            || self.max_chunk_bytes.is_some_and(|bytes| !(4..=MAX_INPUT_BYTES).contains(&bytes))
            || [self.max_map_result_bytes, self.max_live_value_bytes, self.max_total_value_bytes]
                .iter().any(|&bytes| !(1..=64 * 1024 * 1024).contains(&bytes))
            || self.host.max_result_bytes > self.max_map_result_bytes
            || self.max_map_result_bytes > self.max_live_value_bytes
            || self.max_map_result_bytes > self.max_total_value_bytes
            || self.max_document_mask_node_visits < self.host.max_mask_node_visits
            || self.max_document_mask_node_visits > 1_000_000_000_000_000
            || self.max_document_forward_positions > 16 * 1024 * 1024 {
            return Err(CandidateError::Arguments);
        }
        let task = self.host.task_budget(shared);
        let planning = self.host.planning();
        planning.validate().map_err(|_| CandidateError::Arguments)?;
        let synthesis = self.synthesis.synthesize_summary
            .then(|| self.synthesis.limits(planning)).transpose()?;
        let chunk_bytes = self.max_chunk_bytes.unwrap_or(self.host.context_tokens)
            .min(self.host.max_input_bytes);
        let chunks = ChunkLimits { max_input_bytes: self.host.max_input_bytes,
            max_chunk_bytes: chunk_bytes, max_chunk_tokens: self.host.context_tokens,
            context_tokens: self.host.context_tokens, reserved_tokens: self.host.max_new_tokens,
            max_chunks: self.max_chunks, max_tokenizer_calls: self.max_tokenizer_calls };
        chunks.effective_token_limit().map_err(|_| CandidateError::Arguments)?;
        let work = Int8Work { forward_positions: self.max_document_forward_positions,
            projected_logits: self.max_document_projected_logits, attention_pairs: self.max_document_attention_pairs,
            projections: ProjectionWork { dot_products: self.max_document_dot_products,
                multiply_accumulates: self.max_document_multiply_accumulates } };
        validate_work(work)?;
        let mapping = Int8SourceMapLimits { chunks,
            reduction: ExecutionLimits { map_batch_chunks: 1, reduce_fan_in: 8, max_reduction_levels: 8,
                max_task_calls: 1024, max_value_bytes: self.max_map_result_bytes,
                max_live_value_bytes: self.max_live_value_bytes, max_total_value_bytes: self.max_total_value_bytes,
                max_result_bytes: self.max_map_result_bytes },
            max_model_work: work, mask_limits: self.host.masks(), mask_visits_per_chunk: self.host.max_mask_node_visits,
            max_mask_visits: self.max_document_mask_node_visits };
        mapping.validate(task, planning).map_err(|_| CandidateError::Arguments)?;
        let defaults = CorpusSummaryLimits::default();
        let aggregation = Int8SummaryLimits {
            aggregation: CorpusSummaryLimits {
                max_unique_bullets: self.max_unique_summary_bullets.unwrap_or(defaults.max_unique_bullets),
                max_citations: self.max_summary_citations.unwrap_or(defaults.max_citations),
                max_evidence_spans: self.max_summary_evidence_spans.unwrap_or(defaults.max_evidence_spans),
                max_value_bytes: self.max_map_result_bytes,
                max_scan_steps: self.max_summary_scan_steps.unwrap_or(defaults.max_scan_steps),
            },
            max_bullets: self.summary_bullets.unwrap_or(16), max_result_bytes: self.max_map_result_bytes,
        };
        aggregation.validate(mapping).map_err(|_| CandidateError::Arguments)?;
        if aggregation.aggregation.max_scan_steps > 1_000_000_000_000 {
            return Err(CandidateError::Arguments);
        }
        // Collected quotations can exceed one discovery chunk's byte ceiling.
        let per_call_bytes = if synthesis.is_some() { planning.max_input_bytes } else { chunk_bytes };
        let encoding = self.encoding.policy(per_call_bytes, per_call_bytes)?;
        let encoding_work = self.encoding_work.for_document(&encoding).map_err(|_| CandidateError::Arguments)?;
        let encoding_workspace = match (&encoding, encoding_work) {
            (UntrustedEncoding::ByteFallback, None) => 0,
            (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
                if total.remaining_call(SafeBpeWork::default(), *call).ok() != Some(*call) {
                    return Err(CandidateError::Arguments);
                }
                call.requirements().map_err(|_| CandidateError::Arguments)?.workspace_bytes
                    .checked_add(1024).ok_or(CandidateError::Arguments)?
            }
            _ => return Err(CandidateError::Arguments),
        };
        let per_chunk = sum(&[self.host.context_tokens as u64 * 32,
            u64::from(task.max_grammar_states) * 512, source::OPTIONS_BYTES as u64 * 2])?;
        let floor = sum(&[mul(per_chunk, self.max_chunks as u64)?, 256 * MIB,
            mul(self.host.max_input_bytes as u64, 64)?,
            mul(self.max_map_result_bytes as u64 + 4096, 2)?, encoding_workspace])?;
        let reduction_reserve_bytes = self.reduction_reserve_mib.checked_mul(MIB)
            .filter(|&bytes| bytes != 0 && bytes <= shared.memory_bytes).ok_or(CandidateError::Arguments)?;
        if shared.preparation_bytes < floor { return Err(CandidateError::Arguments); }
        Ok(SummaryDocumentLimits { common, shared, task, planning, mapping, aggregation, synthesis, hierarchy,
            encoding, encoding_work, prefill, reduction_reserve_bytes })
    }

    pub(in crate::candidate_cli) fn configuration(&self, limits: &SummaryDocumentLimits, options: SummaryOptions,
        max_model_work: Int8Work, max_mask_visits: u64, max_verification: GroundingBudget,
        max_synthesis_verification: GroundingBudget, max_summary_scan_steps: u64)
        -> Result<Int8SummaryDocumentBatchConfig, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        validate_work(max_model_work)?;
        let synthesis_options = if limits.synthesis.is_some() {
            self.synthesis.request(options, limits.planning)?.synthesis_options
        } else { options };
        let config = Int8SummaryDocumentBatchConfig { options, synthesis_options,
            budget: limits.task, planning: limits.planning, mapping: limits.mapping,
            aggregation: limits.aggregation, synthesis: limits.synthesis, hierarchy: limits.hierarchy,
            max_model_work, max_mask_visits, max_verification, max_synthesis_verification, max_summary_scan_steps };
        config.validate().map_err(|_| CandidateError::Arguments)?;
        Ok(config)
    }
}

pub(in crate::candidate_cli) fn parse_options(raw: Option<&str>) -> Result<SummaryOptions, CandidateError> {
    let options = source::options::<SummaryOptions>(raw)?;
    options.validate().map_err(|_| CandidateError::Arguments)?;
    Ok(options)
}

pub(in crate::candidate_cli) fn document_memory_limits(limits: &SummaryDocumentLimits, io_bytes: u64)
    -> Int8SummaryDocumentMemoryLimits {
    Int8SummaryDocumentMemoryLimits { context_tokens: limits.common.context_tokens,
        allocator_reserve_bytes: 64 * MIB, preparation_reserve_bytes: limits.shared.preparation_bytes,
        io_reserve_bytes: io_bytes, reduction_reserve_bytes: limits.reduction_reserve_bytes }
}

#[derive(Args)]
struct StreamArgs {
    /// Simultaneous native discovery chunks within each original document.
    /// Independent of worker count; scalar synthesis follows complete discovery.
    #[arg(long, value_name = "N", conflicts_with = "prefill_rows")]
    cohort_chunks: Option<usize>,
    /// Exact legal-token row cap for discovery; an over-cap grammar refuses.
    #[arg(long, value_name = "N", requires = "cohort_chunks")]
    max_selected_rows: Option<usize>,
    #[arg(long, default_value_t = 1000)]
    max_requests: u64,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_input_bytes: u64,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_output_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)]
    max_line_bytes: usize,
    /// Nonrenewable native work across the entire stream, including failed attempts.
    #[arg(long, default_value_t = 16_777_216)]
    max_forward_positions: u64,
    #[arg(long, default_value_t = 1_000_000_000_000)]
    max_projected_logits: u64,
    #[arg(long, default_value_t = 100_000_000_000_000)]
    max_attention_pairs: u64,
    #[arg(long, default_value_t = 100_000_000_000_000)]
    max_dot_products: u64,
    #[arg(long, default_value_t = 1_000_000_000_000_000_000)]
    max_multiply_accumulates: u64,
    #[arg(long, default_value_t = 128_000_000_000_000)]
    max_run_mask_node_visits: u64,
    /// Native source-verification fields across every discovery and continuation.
    #[arg(long, default_value_t = 1_000_000_000)]
    max_run_source_fields: usize,
    #[arg(long, default_value_t = 1_000_000_000)]
    max_run_source_matches: usize,
    #[arg(long, default_value_t = 1_000_000_000_000_000)]
    max_run_source_scan_steps: u64,
    /// Independent quote collection/lift allowance across all synthesized documents.
    #[arg(long, default_value_t = 4_096_000)]
    max_run_synthesis_fields: usize,
    #[arg(long, default_value_t = 16_384_000)]
    max_run_synthesis_matches: usize,
    #[arg(long, default_value_t = 67_108_864_000)]
    max_run_synthesis_scan_steps: u64,
    /// Exact summary reducer work across the stream; failed attempts never refund it.
    #[arg(long, default_value_t = 536_870_912_000)]
    max_run_summary_scan_steps: u64,
}

pub(crate) struct SummaryCorpusCommand {
    pub(in crate::candidate_cli) input: PathBuf,
    pub(in crate::candidate_cli) document: SummaryDocumentArgs,
    stream: StreamArgs,
}
pub(in crate::candidate_cli) struct Admitted {
    pub document: SummaryDocumentLimits,
    pub config: Int8SummaryDocumentBatchConfig,
    pub transport: BatchLimits,
    pub memory: Int8SummaryDocumentMemoryRequirement,
    pub cohort: Option<Int8SummaryDocumentCohortMemoryRequirement>,
    pub selected: Option<Int8JsonSparseLimits>,
    pub output_bytes: u64,
    pub io_bytes: u64,
}

impl Admitted {
    pub(in crate::candidate_cli) fn execution(&self) -> &'static str {
        use crate::tasks::source_planning::quantized::long::{
            summary::INT8_CORPUS_SUMMARY_COHORT_EXECUTION,
            cohort::synthesis::{INT8_SYNTHESIS_COHORT_EXECUTION, INT8_HIERARCHY_COHORT_EXECUTION},
        };
        if self.selected.is_none() { return self.document.execution(); }
        if self.document.hierarchy.is_some() { INT8_HIERARCHY_COHORT_EXECUTION }
        else if self.document.synthesis.is_some() { INT8_SYNTHESIS_COHORT_EXECUTION }
        else { INT8_CORPUS_SUMMARY_COHORT_EXECUTION }
    }
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    StreamArgs::augment_args(document_definition(clap::Command::new("summarize-corpus")
        .about("Summarize complete original documents on one resident INT8 model")
        .after_long_help("Native discovery cohorts: --cohort-chunks N executes up to N independent chunks of each original document together (1..=64, at most --max-chunks). --max-selected-rows R bounds exact legal-token row selection for discovery; exceeding it refuses without pruning. --compute-threads is an independent worker count. Cohorts support exact union, synthesis, hierarchy and safe-bpe-v1; they cannot combine with --prefill-rows. Discovery drains before scalar continuation. All complete-document and invocation budgets remain in force.")
        .arg(clap::Arg::new("input").default_value("-").value_parser(clap::value_parser!(PathBuf))
            .help("NDJSON file or '-' for stdin; strict {id,text,task_args?}, with empty task_args"))))
        .long_about("Stream complete original documents through one resident INT8 model. Input is strict {id,text,task_args?} NDJSON; task_args may be absent, null or an empty object and cannot override fixed policy. Exact {\"flush\":true} controls reset duplicate-ID tracking only. By default, every cited chunk summary contributes to an exact bullet/evidence union and final ranking; --summary-bullets caps only the final selection. --synthesize-summary instead produces a new summary from verified original-source quotations. --hierarchical-summary explicitly allows bounded lossy quotation selection before the final synthesis. Generated map bullets never become source facts. All permitted continuation passes reserve native work, masks and verification before discovery. --options fixes complete SummaryOptions; --synthesis-bullets may independently cap neural reduce/final bullets. Every mode publishes one atomic document result; a failed pass never yields partial success or a fallback mode. --max-document-* bounds each complete document; the five --max-* native work flags and --max-run-* ceilings remain nonrenewable across the entire invocation, failures and flush controls. Native source verification, synthesis quotation verification and deterministic reducer scans have separate ceilings. Compact input retains one tokenizer ledger across preparation, reconstruction, failed probes and every continuation of one original source; each new record receives the same fixed document allowance. --prefill-rows and --compute-threads compose on one persistent native engine and team. Require run_complete and exit 0 for whole-stream success; earlier completed records remain valid after later failure. Citations establish exact source membership, not semantic entailment or equivalence to full-context inference.")
}

impl SummaryCorpusCommand {
    pub(in crate::candidate_cli) fn validate_selection(&self, admitted: &Admitted)
        -> Result<(), CandidateError> {
        let selected = self.stream.cohort_chunks.map(|_| Int8JsonSparseLimits {
            max_rows_per_step: self.stream.max_selected_rows
                .unwrap_or(crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE),
        });
        if selected != admitted.selected
            || self.stream.cohort_chunks.unwrap_or(1) != admitted.config.mapping.reduction.map_batch_chunks {
            return Err(CandidateError::Arguments);
        }
        Ok(())
    }
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self { input: matches.get_one::<PathBuf>("input").cloned().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingRequiredArgument, "input required"))?,
            document: SummaryDocumentArgs::from_matches(matches)?, stream: StreamArgs::from_arg_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn admit(&self) -> Result<Admitted, CandidateError> {
        self.admit_options(SummaryOptions::default())
    }
    pub(in crate::candidate_cli) fn admit_options(&self, options: SummaryOptions) -> Result<Admitted, CandidateError> {
        let mut document = self.document.admit(self.input.clone())?;
        let s = &self.stream;
        let selected = match s.cohort_chunks {
            Some(width) => {
                if document.prefill.is_some() || width > document.mapping.chunks.max_chunks {
                    return Err(CandidateError::Arguments);
                }
                document.shared.compute = document.common.compute.admit_cohort_rows(width)?;
                document.mapping.reduction.map_batch_chunks = width;
                let selected = Int8JsonSparseLimits { max_rows_per_step: s.max_selected_rows
                    .unwrap_or(crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE) };
                selected.validate().map_err(|_| CandidateError::Arguments)?;
                Some(selected)
            }
            None if s.max_selected_rows.is_some() => return Err(CandidateError::Arguments),
            None => None,
        };
        if !(1..=100_000).contains(&s.max_requests)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_output_bytes)
            || !(1..=4 * 1024 * 1024).contains(&s.max_line_bytes)
            || s.max_line_bytes < document.common.max_input_bytes
            || !(1..=1_000_000_000_000_000_000).contains(&s.max_run_mask_node_visits)
            || !(1..=1_000_000_000).contains(&s.max_run_source_fields)
            || !(1..=1_000_000_000).contains(&s.max_run_source_matches)
            || !(1..=1_000_000_000_000_000_000).contains(&s.max_run_source_scan_steps)
            || s.max_run_synthesis_fields > 1_000_000_000
            || s.max_run_synthesis_matches > 1_000_000_000
            || s.max_run_synthesis_scan_steps > 1_000_000_000_000_000_000
            || s.max_run_summary_scan_steps > 1_000_000_000_000_000_000
            || s.max_forward_positions > 16 * 1024 * 1024 {
            return Err(CandidateError::Arguments);
        }
        let work = Int8Work { forward_positions: s.max_forward_positions, projected_logits: s.max_projected_logits,
            attention_pairs: s.max_attention_pairs, projections: ProjectionWork {
                dot_products: s.max_dot_products, multiply_accumulates: s.max_multiply_accumulates } };
        let config = self.document.configuration(&document, options, work, s.max_run_mask_node_visits,
            GroundingBudget { max_fields: s.max_run_source_fields, max_matches: s.max_run_source_matches,
                max_scan_steps: s.max_run_source_scan_steps },
            GroundingBudget { max_fields: s.max_run_synthesis_fields, max_matches: s.max_run_synthesis_matches,
                max_scan_steps: s.max_run_synthesis_scan_steps }, s.max_run_summary_scan_steps)?;
        let framing = s.max_requests.checked_add(4).and_then(|count| count.checked_mul(FRAME_ALLOWANCE))
            .ok_or(CandidateError::Arguments)?;
        let envelope = if selected.is_some() {
            crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES as usize
        } else { 0 };
        let output_line = config.mapping.reduction.max_result_bytes.checked_add(envelope)
            .and_then(|bytes| bytes.checked_add(FRAME_ALLOWANCE as usize))
            .ok_or(CandidateError::Arguments)?;
        let transport = BatchLimits { max_line_bytes: s.max_line_bytes,
            max_document_bytes: document.common.max_input_bytes, max_id_bytes: 128,
            max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: s.max_total_input_bytes, max_requests: s.max_requests,
            max_output_line_bytes: output_line,
            max_output_bytes: s.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits } };
        transport.validate().map_err(|_| CandidateError::Arguments)?;
        let io_bytes = sum(&[output_line as u64, FRAME_ALLOWANCE, 2 * IO_BUFFER_BYTES as u64])?;
        let memory_limits = document_memory_limits(&document, io_bytes);
        let cohort = selected.map(|selected| memory_limits.cohort_requirements(config, transport, selected))
            .transpose().map_err(|_| CandidateError::Arguments)?;
        let memory = match cohort {
            Some(required) => required.document,
            None => memory_limits.requirements(config, transport).map_err(|_| CandidateError::Arguments)?,
        };
        let admitted = Admitted { document, config, transport, memory, cohort, selected,
            output_bytes: s.max_total_output_bytes, io_bytes };
        validate_peak(&admitted)?;
        Ok(admitted)
    }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        let result = self.admit().map_err(|_| Failure::usage("int8_summary_corpus_options"))
            .and_then(|admitted| {
                #[cfg(feature = "asupersync-runtime")]
                { runtime::summary_corpus::execute(self, admitted, input, output) }
                #[cfg(not(feature = "asupersync-runtime"))]
                { let _ = (self, admitted, input, output);
                    Err(Failure::usage("int8_summary_corpus_profile_unavailable")) }
            });
        match result { Ok(()) => ExitCode::SUCCESS, Err(failure) => report_failure(failure, diagnostics) }
    }
}

pub(in crate::candidate_cli) fn validate_peak(admitted: &Admitted) -> Result<u64, CandidateError> {
    let d = &admitted.document; let m = admitted.memory;
    let compute = match admitted.selected {
        Some(selected) => {
            if d.prefill.is_some() || d.mapping.reduction.map_batch_chunks > d.mapping.chunks.max_chunks
                || d.mapping.reduction.map_batch_chunks != admitted.config.mapping.reduction.map_batch_chunks {
                return Err(CandidateError::Arguments);
            }
            let expected = document_memory_limits(d, admitted.io_bytes)
                .cohort_requirements(admitted.config, admitted.transport, selected)
                .map_err(|_| CandidateError::Arguments)?;
            if admitted.cohort != Some(expected) || admitted.memory != expected.document {
                return Err(CandidateError::Arguments);
            }
            d.common.compute.admit_cohort_rows(d.mapping.reduction.map_batch_chunks)?
        }
        None => {
            if admitted.cohort.is_some() || d.mapping.reduction.map_batch_chunks != 1
                || admitted.config.mapping.reduction.map_batch_chunks != 1 {
                return Err(CandidateError::Arguments);
            }
            d.common.compute.admit_prefill(d.prefill)?
        }
    };
    if d.shared.compute != compute
        || d.aggregation != admitted.config.aggregation
        || d.synthesis != admitted.config.synthesis || d.hierarchy != admitted.config.hierarchy {
        return Err(CandidateError::Arguments);
    }
    let prefill = d.prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let loading = sum(&[d.shared.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[d.shared.weight_bytes, 192 * MIB, m.native.kv_bytes, m.workspace_bytes,
        m.input_bytes, m.document_workspace_bytes, m.output_reservation_bytes,
        d.shared.compute.workspace_bytes, prefill, 65_536])?;
    let peak = sum(&[d.shared.preparation_bytes, loading.max(execution)])?;
    if peak > d.shared.memory_bytes { return Err(CandidateError::Arguments); }
    Ok(peak)
}
fn validate_work(work: Int8Work) -> Result<(), CandidateError> {
    if work.forward_positions == 0
        || work.projected_logits == 0 || work.attention_pairs == 0
        || work.projections.dot_products == 0 || work.projections.multiply_accumulates == 0 {
        return Err(CandidateError::Arguments);
    }
    Ok(())
}
fn sum(values: &[u64]) -> Result<u64, CandidateError> {
    values.iter().try_fold(0_u64, |total, bytes| total.checked_add(*bytes).ok_or(CandidateError::Arguments))
}
fn mul(a: u64, b: u64) -> Result<u64, CandidateError> { a.checked_mul(b).ok_or(CandidateError::Arguments) }

pub(in crate::candidate_cli) fn report_failure(failure: Failure, diagnostics: &mut impl Write) -> ExitCode {
    match failure.cancellation {
        Some(cause) => { let _ = writeln!(diagnostics, "fnlp candidate summarize-corpus: {} ({cause:?})", failure.code); }
        None => { let _ = writeln!(diagnostics, "fnlp candidate summarize-corpus: {}", failure.code); }
    }
    failure.exit.as_process_exit()
}

#[cfg(test)] mod tests;
