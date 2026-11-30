//! Resident complete-document NER/keyphrase populations. Options and reducers
//! are fixed for the invocation; records never replace resource authority.
use super::*;
use crate::{
    batch::{BatchLimits, BatchWork, source::quantized::document::{
        Int8SourceDocumentBatchConfig, SourceDocumentReduction,
        memory::{Int8SourceDocumentMemoryLimits, Int8SourceDocumentMemoryRequirement}}},
    candidate_cli::{batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES}, stream::Failure},
    native_engine::{portable_int8::ProjectionWork, strict_int8::{Int8Work, prefill::Int8PrefillLimits}},
    tasks::{BuiltInTask, corpus_keyphrases::CorpusKeyphraseLimits, keyphrases::KeyphraseOptions,
        ner::NerOptions, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::quantized::long::{Int8SourceMapLimits, SourceMapTask,
            entity_reduction::Int8EntityLimits, keyphrase_reduction::Int8KeyphraseLimits}},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

#[derive(Args)]
struct Arguments {
    /// Strict {id,text,task_args?} NDJSON; '-' reads stdin. task_args must be empty.
    #[arg(default_value = "-")]
    input: PathBuf,
    #[command(flatten)]
    host: source::SourceHostArgs,
    #[command(flatten)]
    prefill: source::prefill::SourcePrefillArgs,
    /// Complete NerOptions or KeyphraseOptions JSON, fixed for every record.
    #[arg(long, value_name = "FILE")]
    options: Option<PathBuf>,
    /// Exact surface/type union with all contributing original-coordinate spans.
    #[arg(long, conflicts_with = "reduce_keyphrases")]
    reduce_entities: bool,
    #[arg(long, requires = "reduce_entities")]
    max_entity_proposals: Option<usize>,
    #[arg(long, requires = "reduce_entities")]
    max_entity_evidence_spans: Option<usize>,
    #[arg(long, requires = "reduce_entities")]
    max_entity_scan_work: Option<u64>,
    /// Rank the complete exact phrase/evidence union; no intermediate top-k.
    #[arg(long, conflicts_with = "reduce_entities")]
    reduce_keyphrases: bool,
    #[arg(long, requires = "reduce_keyphrases")]
    document_keyphrases: Option<usize>,
    #[arg(long, requires = "reduce_keyphrases")]
    max_unique_keyphrases: Option<usize>,
    #[arg(long, requires = "reduce_keyphrases")]
    max_keyphrase_evidence_spans: Option<usize>,
    #[arg(long, requires = "reduce_keyphrases")]
    max_keyphrase_scan_work: Option<u64>,
    #[arg(long, default_value_t = 64)]
    max_chunks: usize,
    #[arg(long)]
    max_chunk_bytes: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    max_tokenizer_calls: usize,
    /// Whole-document output cap, independent of each native chunk's result cap.
    #[arg(long, default_value_t = 16_777_216)]
    max_map_result_bytes: usize,
    #[arg(long, default_value_t = 33_554_432)]
    max_live_value_bytes: usize,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_value_bytes: usize,
    #[arg(long, default_value_t = 64)]
    reduction_reserve_mib: u64,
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
    #[arg(long, default_value_t = 1000)]
    max_requests: u64,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_input_bytes: u64,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_output_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)]
    max_line_bytes: usize,
    /// Whole-invocation native allowance; failures and flush controls never renew it.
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
    #[arg(long, default_value_t = 1_000_000_000)]
    max_run_source_fields: usize,
    #[arg(long, default_value_t = 1_000_000_000)]
    max_run_source_matches: usize,
    #[arg(long, default_value_t = 1_000_000_000_000_000)]
    max_run_source_scan_steps: u64,
    #[arg(long, default_value_t = 536_870_912_000)]
    max_run_reduction_scan_work: u64,
    #[command(flatten)]
    encoding_work: jobs::EncodingWorkArgs,
}

pub(crate) struct SourceDocumentCorpusCommand {
    kind: source::Kind,
    args: Arguments,
    encoding: input_encoding::InputEncodingArgs,
    compute: compute::Args,
}
pub(in crate::candidate_cli) struct Admitted {
    pub common: CandidateArgs,
    pub shared: Limits,
    pub config: Int8SourceDocumentBatchConfig,
    pub transport: BatchLimits,
    pub memory: Int8SourceDocumentMemoryRequirement,
    pub encoding: UntrustedEncoding,
    pub encoding_work: Option<SafeBpeWorkLimits>,
    pub prefill: Option<Int8PrefillLimits>,
    pub reduction_reserve_bytes: u64,
    pub output_bytes: u64,
    pub io_bytes: u64,
}

pub(in crate::candidate_cli) fn definitions() -> Vec<clap::Command> {
    ["ner-corpus", "keyphrases-corpus"].into_iter().map(|name|
        compute::definition(input_encoding::definition(Arguments::augment_args(clap::Command::new(name)
            .about("Process complete original source documents on one resident INT8 model"))))
            .mut_arg("max_input_bytes", |arg| arg.default_value("1048576")
                .help("Maximum decoded COMPLETE original source bytes in each record"))
            .mut_arg("preparation_mib", |arg| arg.default_value("1024"))
            .mut_arg("max_mask_node_visits", |arg| arg.help("Per-chunk grammar-mask allowance; document and invocation limits are additional"))
            .mut_arg("max_checkpoints", |arg| arg.help("One cooperative checkpoint ceiling across the complete invocation"))
            .mut_arg("compute_threads", |arg| arg.help("One persistent INT8 projection team, 1..=64, across all records and chunks; composes with --prefill-rows"))
            .long_about("Read strict {id,text,task_args?} NDJSON on one resident INT8 model. Each text is a complete original UTF-8 document, losslessly partitioned using the pinned task scaffold and exact encoder. task_args may be absent, null or an empty object; task options and limits are fixed by the command. Exact {\"flush\":true} controls reset duplicate-ID tracking only. Default output retains all independent chunk results with original-document coordinates. ner-corpus --reduce-entities instead unions exact surface/type pairs and all contributing occurrence evidence; it does not resolve aliases or infer mentions in unproposing chunks. keyphrases-corpus --reduce-keyphrases unions exact phrases and evidence, then applies one final document-wide ranking and --document-keyphrases cap. There is no intermediate top-k, stemming or neural reranking. A failed chunk/reducer cannot publish partial document success. --max-document-* bounds each complete document; native --max-* and --max-run-* ceilings remain spent across records, failures and flushes. Explicit safe-bpe-v1 retains ONE tokenizer ledger across the entire invocation, including sizing probes, preparation and reconstruction; the four --max-total-tokenizer-* flags never renew per document. Compact encoding preserves original bytes and excludes template controls, but changes prompt tokens and establishes no output/quality equivalence. --prefill-rows and --compute-threads compose on the same admitted native context and fixed team. Require run_complete plus exit 0 for whole-stream success; earlier completed records remain valid after a later failure. No input/result persistence, discovery, download, sampling, thinking, tools or implicit fallback."))
        .collect()
}

impl SourceDocumentCorpusCommand {
    pub(in crate::candidate_cli) fn from_matches(name: &str, matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let kind = match name { "ner-corpus" => source::Kind::Ner, "keyphrases-corpus" => source::Kind::Keyphrases,
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidValue, "source corpus task required")) };
        Ok(Self { kind, args: Arguments::from_arg_matches(matches)?,
            encoding: input_encoding::InputEncodingArgs::from_matches(matches)?,
            compute: compute::Args::from_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn task(&self) -> BuiltInTask {
        match self.kind { source::Kind::Ner => BuiltInTask::Ner, _ => BuiltInTask::Keyphrases }
    }
    pub(in crate::candidate_cli) fn name(&self) -> &'static str { self.kind.name() }
    pub(in crate::candidate_cli) fn options_path(&self) -> Option<&std::path::Path> { self.args.options.as_deref() }
    pub(in crate::candidate_cli) fn parse_options(&self, raw: Option<&str>) -> Result<SourceMapTask, CandidateError> {
        let task = match self.kind {
            source::Kind::Ner => SourceMapTask::Ner(source::options::<NerOptions>(raw)?),
            source::Kind::Keyphrases => SourceMapTask::Keyphrases(source::options::<KeyphraseOptions>(raw)?),
            _ => return Err(CandidateError::Arguments),
        };
        match &task {
            SourceMapTask::Ner(options) => { options.schema_source().map_err(|_| CandidateError::Arguments)?; }
            SourceMapTask::Keyphrases(options) => { options.schema_source().map_err(|_| CandidateError::Arguments)?; }
            _ => return Err(CandidateError::Arguments),
        }
        Ok(task)
    }
    pub(in crate::candidate_cli) fn admit(&self) -> Result<Admitted, CandidateError> {
        self.admit_options(self.parse_options(None)?)
    }
    pub(in crate::candidate_cli) fn admit_options(&self, task: SourceMapTask) -> Result<Admitted, CandidateError> {
        let a = &self.args;
        let (mut common, mut shared) = a.host.common(a.input.clone())?;
        let prefill = a.prefill.limits()?;
        common.compute = self.compute;
        shared.compute = self.compute.admit_prefill(prefill)?;
        if !matches!((&task, self.kind), (SourceMapTask::Ner(_), source::Kind::Ner)
            | (SourceMapTask::Keyphrases(_), source::Kind::Keyphrases))
            || a.options.as_ref().is_some_and(|p| p.as_os_str().is_empty() || p.as_os_str() == "-")
            || !(4..=MAX_INPUT_BYTES).contains(&a.host.max_input_bytes)
            || !(1..=256).contains(&a.max_chunks) || !(1..=1_000_000).contains(&a.max_tokenizer_calls)
            || a.max_chunk_bytes.is_some_and(|n| !(4..=MAX_INPUT_BYTES).contains(&n))
            || [a.max_map_result_bytes, a.max_live_value_bytes, a.max_total_value_bytes]
                .iter().any(|&n| !(1..=64 * 1024 * 1024).contains(&n))
            || a.host.max_result_bytes > a.max_map_result_bytes
            || a.max_map_result_bytes > a.max_live_value_bytes || a.max_map_result_bytes > a.max_total_value_bytes
            || !(1..=100_000).contains(&a.max_requests)
            || !(1..=16 * 1024 * MIB).contains(&a.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&a.max_total_output_bytes)
            || !(1..=4 * 1024 * 1024).contains(&a.max_line_bytes)
            || a.max_line_bytes < a.host.max_input_bytes
            || a.max_document_mask_node_visits < a.host.max_mask_node_visits
            || a.max_document_mask_node_visits > 1_000_000_000_000_000
            || a.max_run_mask_node_visits > 1_000_000_000_000_000_000
            || !(1..=1_000_000_000).contains(&a.max_run_source_fields)
            || !(1..=1_000_000_000).contains(&a.max_run_source_matches)
            || !(1..=1_000_000_000_000_000_000).contains(&a.max_run_source_scan_steps)
            || a.max_run_reduction_scan_work > 1_000_000_000_000_000_000 {
            return Err(CandidateError::Arguments);
        }
        let budget = a.host.task_budget(shared); let planning = a.host.planning();
        let chunk_bytes = a.max_chunk_bytes.unwrap_or(a.host.context_tokens).min(a.host.max_input_bytes);
        let document_work = work(a.max_document_forward_positions, a.max_document_projected_logits,
            a.max_document_attention_pairs, a.max_document_dot_products, a.max_document_multiply_accumulates)?;
        let max_model_work = work(a.max_forward_positions, a.max_projected_logits,
            a.max_attention_pairs, a.max_dot_products, a.max_multiply_accumulates)?;
        let mapping = Int8SourceMapLimits {
            chunks: ChunkLimits { max_input_bytes: a.host.max_input_bytes, max_chunk_bytes: chunk_bytes,
                max_chunk_tokens: a.host.context_tokens, context_tokens: a.host.context_tokens,
                reserved_tokens: a.host.max_new_tokens, max_chunks: a.max_chunks, max_tokenizer_calls: a.max_tokenizer_calls },
            reduction: ExecutionLimits { map_batch_chunks: 1, reduce_fan_in: 8, max_reduction_levels: 8,
                max_task_calls: 1024, max_value_bytes: a.max_map_result_bytes,
                max_live_value_bytes: a.max_live_value_bytes, max_total_value_bytes: a.max_total_value_bytes,
                max_result_bytes: a.max_map_result_bytes },
            max_model_work: document_work, mask_limits: a.host.masks(),
            mask_visits_per_chunk: a.host.max_mask_node_visits, max_mask_visits: a.max_document_mask_node_visits,
        };
        let reduction = self.reduction()?;
        let config = Int8SourceDocumentBatchConfig { task, budget, planning, mapping, reduction,
            max_model_work, max_mask_visits: a.max_run_mask_node_visits,
            max_verification: GroundingBudget { max_fields: a.max_run_source_fields,
                max_matches: a.max_run_source_matches, max_scan_steps: a.max_run_source_scan_steps },
            max_reduction_scan_work: a.max_run_reduction_scan_work };
        config.validate().map_err(|_| CandidateError::Arguments)?;
        let reduction_reserve_bytes = a.reduction_reserve_mib.checked_mul(MIB)
            .filter(|&n| n != 0 && n <= shared.memory_bytes).ok_or(CandidateError::Arguments)?;
        let encoding = self.encoding.policy(chunk_bytes, chunk_bytes)?;
        let encoding_work = a.encoding_work.for_document(&encoding).map_err(|_| CandidateError::Arguments)?;
        let encoding_workspace_bytes = encoding_workspace(&encoding, encoding_work)?;
        let per_chunk = sum(&[a.host.context_tokens as u64 * 32,
            u64::from(budget.max_grammar_states) * 512, source::OPTIONS_BYTES as u64 * 2])?;
        let preparation = sum(&[mul(per_chunk, a.max_chunks as u64)?, 256 * MIB,
            mul(a.host.max_input_bytes as u64, 64)?, mul(a.max_map_result_bytes as u64 + 4096, 2)?,
            encoding_workspace_bytes])?;
        if preparation > shared.preparation_bytes { return Err(CandidateError::Arguments); }
        let framing = a.max_requests.checked_add(4).and_then(|n| n.checked_mul(FRAME_ALLOWANCE))
            .ok_or(CandidateError::Arguments)?;
        let output_line = a.max_map_result_bytes.checked_add(FRAME_ALLOWANCE as usize).ok_or(CandidateError::Arguments)?;
        let transport = BatchLimits { max_line_bytes: a.max_line_bytes, max_document_bytes: a.host.max_input_bytes,
            max_id_bytes: 128, max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: a.max_total_input_bytes, max_requests: a.max_requests,
            max_output_line_bytes: output_line,
            max_output_bytes: a.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: max_model_work.forward_positions, projected_logits: max_model_work.projected_logits } };
        let io_bytes = sum(&[output_line as u64, FRAME_ALLOWANCE, 2 * IO_BUFFER_BYTES as u64])?;
        let memory = Int8SourceDocumentMemoryLimits { context_tokens: common.context_tokens,
            allocator_reserve_bytes: 64 * MIB, preparation_reserve_bytes: shared.preparation_bytes,
            io_reserve_bytes: io_bytes, reduction_reserve_bytes, encoding_workspace_bytes }
            .requirements(&config, transport).map_err(|_| CandidateError::Arguments)?;
        let admitted = Admitted { common, shared, config, transport, memory, encoding, encoding_work, prefill,
            reduction_reserve_bytes, output_bytes: a.max_total_output_bytes, io_bytes };
        validate_peak(&admitted)?;
        Ok(admitted)
    }
    fn reduction(&self) -> Result<SourceDocumentReduction, CandidateError> {
        let a = &self.args;
        if a.reduce_entities && a.reduce_keyphrases { return Err(CandidateError::Arguments); }
        if a.reduce_entities {
            if self.kind != source::Kind::Ner { return Err(CandidateError::Arguments); }
            let d = Int8EntityLimits::default();
            let limits = Int8EntityLimits { max_proposals: a.max_entity_proposals.unwrap_or(d.max_proposals),
                max_evidence_spans: a.max_entity_evidence_spans.unwrap_or(d.max_evidence_spans),
                max_scan_work: a.max_entity_scan_work.unwrap_or(d.max_scan_work), max_result_bytes: a.max_map_result_bytes };
            limits.workspace_bytes().map_err(|_| CandidateError::Arguments)?;
            Ok(SourceDocumentReduction::Entities(limits))
        } else if a.reduce_keyphrases {
            if self.kind != source::Kind::Keyphrases { return Err(CandidateError::Arguments); }
            let d = CorpusKeyphraseLimits::default();
            let aggregation = CorpusKeyphraseLimits {
                max_unique_phrases: a.max_unique_keyphrases.unwrap_or(d.max_unique_phrases),
                max_evidence_spans: a.max_keyphrase_evidence_spans.unwrap_or(d.max_evidence_spans),
                max_value_bytes: a.max_map_result_bytes, max_scan_work: a.max_keyphrase_scan_work.unwrap_or(d.max_scan_work) };
            let max_phrases = a.document_keyphrases.unwrap_or(16);
            if !(1..=4096).contains(&max_phrases) || aggregation.max_scan_work > 1_000_000_000_000 {
                return Err(CandidateError::Arguments);
            }
            aggregation.validate().map_err(|_| CandidateError::Arguments)?;
            Ok(SourceDocumentReduction::Keyphrases(Int8KeyphraseLimits { aggregation, max_phrases,
                max_result_bytes: a.max_map_result_bytes }))
        } else { Ok(SourceDocumentReduction::Independent) }
    }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        let result = self.admit().map_err(|_| Failure::usage("int8_source_corpus_options"))
            .and_then(|admitted| {
                #[cfg(feature = "asupersync-runtime")]
                { runtime::source_document_corpus::execute(self, admitted, input, output) }
                #[cfg(not(feature = "asupersync-runtime"))]
                { let _ = (self, admitted, input, output);
                    Err(Failure::usage("int8_source_corpus_profile_unavailable")) }
            });
        match result { Ok(()) => ExitCode::SUCCESS, Err(failure) => report_failure(failure, diagnostics) }
    }
}

pub(in crate::candidate_cli) fn encoding_workspace(encoding: &UntrustedEncoding,
    total: Option<SafeBpeWorkLimits>) -> Result<u64, CandidateError> {
    match (encoding, total) {
        (UntrustedEncoding::ByteFallback, None) => Ok(0),
        (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
            if total.remaining_call(SafeBpeWork::default(), *call).ok() != Some(*call) {
                return Err(CandidateError::Arguments);
            }
            call.requirements().map_err(|_| CandidateError::Arguments)?.workspace_bytes
                .checked_add(1024).ok_or(CandidateError::Arguments)
        }
        _ => Err(CandidateError::Arguments),
    }
}
pub(in crate::candidate_cli) fn validate_peak(a: &Admitted) -> Result<u64, CandidateError> {
    if a.shared.compute != a.common.compute.admit_prefill(a.prefill)? { return Err(CandidateError::Arguments); }
    let expected = Int8SourceDocumentMemoryLimits { context_tokens: a.common.context_tokens,
        allocator_reserve_bytes: 64 * MIB, preparation_reserve_bytes: a.shared.preparation_bytes,
        io_reserve_bytes: a.io_bytes, reduction_reserve_bytes: a.reduction_reserve_bytes,
        encoding_workspace_bytes: encoding_workspace(&a.encoding, a.encoding_work)? }
        .requirements(&a.config, a.transport).map_err(|_| CandidateError::Arguments)?;
    if a.memory != expected { return Err(CandidateError::Arguments); }
    let prefill = a.prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let loading = sum(&[a.shared.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[a.shared.weight_bytes, 192 * MIB,
        a.memory.total_bytes().map_err(|_| CandidateError::Arguments)?,
        a.shared.compute.workspace_bytes, prefill, 65_536])?;
    let peak = sum(&[a.shared.preparation_bytes, loading.max(execution)])?;
    if peak > a.shared.memory_bytes { return Err(CandidateError::Arguments); }
    Ok(peak)
}
pub(in crate::candidate_cli) fn reduction_name(reduction: SourceDocumentReduction) -> &'static str {
    match reduction { SourceDocumentReduction::Independent => "independent_chunk_results",
        SourceDocumentReduction::Entities(_) => "exact_surface_type_union",
        SourceDocumentReduction::Keyphrases(_) => "exact_phrase_evidence_ranking" }
}
fn work(positions: u64, logits: u64, attention: u64, dots: u64, macs: u64) -> Result<Int8Work, CandidateError> {
    if !(1..=16 * 1024 * 1024).contains(&positions) || logits == 0 || attention == 0 || dots == 0 || macs == 0 {
        return Err(CandidateError::Arguments);
    }
    Ok(Int8Work { forward_positions: positions, projected_logits: logits, attention_pairs: attention,
        projections: ProjectionWork { dot_products: dots, multiply_accumulates: macs } })
}
fn sum(values: &[u64]) -> Result<u64, CandidateError> {
    values.iter().try_fold(0_u64, |total, value| total.checked_add(*value).ok_or(CandidateError::Arguments))
}
fn mul(left: u64, right: u64) -> Result<u64, CandidateError> { left.checked_mul(right).ok_or(CandidateError::Arguments) }
pub(in crate::candidate_cli) fn report_failure(failure: Failure, diagnostics: &mut impl Write) -> ExitCode {
    match failure.cancellation {
        Some(cause) => { let _ = writeln!(diagnostics, "fnlp candidate source corpus: {} ({cause:?})", failure.code); }
        None => { let _ = writeln!(diagnostics, "fnlp candidate source corpus: {}", failure.code); }
    }
    failure.exit.as_process_exit()
}

#[cfg(test)] mod tests;
