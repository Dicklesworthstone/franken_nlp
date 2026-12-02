//! Complete-document object extraction and explicit original-source reviews.
use super::*;
use crate::{
    batch::extract::quantized::long::{Int8ExtractionMapLimits,
        object::Int8ObjectExtractionMapLimits},
    tasks::{extract::object_reconcile::RootObjectLimits,
        judge::{FaithfulnessAggregationPolicy, quantized::faithfulness_map::Int8FaithfulnessMapLimits},
        mapreduce::{ChunkLimits, ExecutionLimits}},
    validation::grounded_fields::GroundingBudget,
};

pub(in crate::candidate_cli) mod corpus;
pub(in crate::candidate_cli) mod jobs;

#[cfg(test)]
pub(in crate::candidate_cli) mod tests;

pub(crate) struct SemanticObjectDocumentCommand {
    pub(in crate::candidate_cli) source: SemanticCommand,
    mapping: MappingArgs,
    review: ReviewArgs,
}

#[derive(Args)]
struct MappingArgs {
    /// Maximum extraction chunks covering the complete original source.
    #[arg(long, default_value_t = 64)]
    max_chunks: usize,
    #[arg(long)]
    max_chunk_bytes: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    max_tokenizer_calls: usize,
    /// Original chunk results plus the exact reconciled object and its origins.
    #[arg(long, default_value_t = 4_194_304)]
    max_map_result_bytes: usize,
    #[arg(long, default_value_t = 33_554_432)]
    max_live_value_bytes: usize,
    #[arg(long, default_value_t = 67_108_864)]
    max_total_value_bytes: usize,
    #[arg(long, default_value_t = 64)]
    reduction_reserve_mib: u64,
    /// Nonrenewable grammar-mask allowance across all extraction chunks.
    #[arg(long, default_value_t = 64_000_000_000)]
    max_total_mask_node_visits: u64,
    #[arg(long, default_value_t = 4096)]
    max_object_properties: usize,
    #[arg(long, default_value_t = 16_384)]
    max_object_origins: usize,
    /// Final exact object bytes; omitted uses the semantic JSON-input ceiling.
    #[arg(long)]
    max_object_json_bytes: Option<usize>,
    #[arg(long, default_value_t = 262_144)]
    max_object_nodes: usize,
    /// Independent grounded-field checks shared by all chunks and the final object.
    #[arg(long, default_value_t = 4096)]
    max_extraction_fields: usize,
    #[arg(long, default_value_t = 16_384)]
    max_extraction_evidence_spans: usize,
    #[arg(long, default_value_t = 67_108_864)]
    max_extraction_scan_steps: u64,
}

#[derive(Args)]
struct ReviewArgs {
    /// Maximum complete-source chunks for EACH scalar claim; no source truncation.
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
    ReviewArgs::augment_args(MappingArgs::augment_args(super::definition()))
        .name("extract-semantic-map")
        .about("Reconcile a long document's root object and review fields against its complete source")
        .long_about("Extract complementary root-object properties from every lossless source chunk, reconcile exact atomic values, and validate the final JSON against the ORIGINAL schema. Conflicting values or missing required properties refuse the complete document. Review configured non-verbatim scalar claims against ALL original-source chunks, including counterevidence outside the extraction chunk. All actual field, chunk and evidence-head plans must pass admission before the first review forward. The original extraction stays unchanged. Reviews are uncalibrated same-model-correlated diagnostics; they do not repair fields or authorize acceptance. The original extraction reservation and all reviews share the semantic options' five native-work ceilings. All reviews share prompt and logit limits. One output limit bounds the complete combined result. Compact-tokenizer work is cumulative across extraction and review. No partial combined success is published.")
        .mut_arg("max_input_bytes", |arg| arg.help("Byte ceiling of the COMPLETE original document, independently of each native context"))
        .mut_arg("max_result_bytes", |arg| arg.help("Exact extraction result ceiling for EACH chunk; map and combined result limits also apply"))
        .mut_arg("max_mask_node_visits", |arg| arg.help("Mask-node allowance per extraction chunk; --max-total-mask-node-visits bounds their complete sum"))
        .mut_arg("semantic_options", |arg| arg.help("Explicit Int8SemanticOptions JSON: max_model_work bounds extraction plus ALL complete-source reviews"))
        .mut_arg("compute_threads", |arg| arg.help("Coordinator plus persistent INT8 row workers, 1..=64; one team spans every extraction chunk and review head"))
        .mut_arg("prefill_rows", |arg| arg.help("Bounded layer-major prompt morsels for every extraction chunk and review head, 1..=64; composes with --compute-threads"))
        .after_long_help("Only root required fields become optional during chunk extraction; nested objects and arrays remain atomic. Final source annotations are independently checked in original coordinates. The complete-source review reducer retains contradictions, abstentions and incomplete coverage and is not equivalent to one long-context judgment. Byte fallback is the default. --input-encoding safe-bpe-v1 shares one nonrenewable allowance across all source/schema probes and all review claims/evidence windows. Exhaustion returns no result, with no tokenizer fallback. Memory for the complete declared plan frontier, source, schemas, native cache and output is admitted before schema/source/model IO. One deadline continues through checked publication. This is a one-document candidate command; it does not change ordinary extraction or its acceptance policy.")
}

impl SemanticObjectDocumentCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self { source: SemanticCommand::from_matches(matches)?,
            mapping: MappingArgs::from_arg_matches(matches)?, review: ReviewArgs::from_arg_matches(matches)? })
    }

    fn validate(&self) -> Result<(CandidateArgs, Limits), CandidateError> {
        let (args, limits) = self.source.validate()?;
        self.mapping.validate(&self.source.host)?;
        self.review.validate()?;
        let reserve = self.mapping.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)?;
        if reserve > limits.memory_bytes { return Err(CandidateError::Arguments); }
        Ok((args, limits))
    }

    pub(in crate::candidate_cli) fn mapping_limits(&self, limits: Limits, options: &Int8SemanticOptions)
        -> Result<Int8ObjectExtractionMapLimits, CandidateError> {
        self.mapping.validate(&self.source.host)?;
        options.validate().map_err(|_| CandidateError::Arguments)?;
        let m = &self.mapping;
        let host = &self.source.host;
        let chunks = ChunkLimits { max_input_bytes: host.max_input_bytes,
            max_chunk_bytes: m.max_chunk_bytes.unwrap_or(host.context_tokens).min(host.max_input_bytes),
            max_chunk_tokens: host.context_tokens, context_tokens: host.context_tokens,
            reserved_tokens: host.max_new_tokens, max_chunks: m.max_chunks,
            max_tokenizer_calls: m.max_tokenizer_calls };
        chunks.effective_token_limit().map_err(|_| CandidateError::Arguments)?;
        let reconciliation = RootObjectLimits {
            max_properties: m.max_object_properties, max_origins: m.max_object_origins,
            max_input_bytes: m.max_total_value_bytes,
            max_json_bytes: m.max_object_json_bytes.unwrap_or(options.limits.max_input_json_bytes.min(m.max_map_result_bytes)),
            max_nodes: m.max_object_nodes, max_result_bytes: m.max_map_result_bytes,
        };
        reconciliation.workspace_bytes().map_err(|_| CandidateError::Arguments)?;
        if reconciliation.max_json_bytes > options.limits.max_input_json_bytes
            || reconciliation.max_json_bytes > m.max_map_result_bytes
            || m.max_map_result_bytes as u64 > options.limits.max_output_bytes
            || host.task_budget(limits).max_output_bytes > options.limits.max_output_bytes {
            return Err(CandidateError::Arguments);
        }
        let mapping = crate::tasks::source_planning::quantized::long::Int8SourceMapLimits {
            chunks, reduction: ExecutionLimits { map_batch_chunks: 1, reduce_fan_in: 8,
                max_reduction_levels: 8, max_task_calls: 1024,
                max_value_bytes: m.max_map_result_bytes, max_live_value_bytes: m.max_live_value_bytes,
                max_total_value_bytes: m.max_total_value_bytes, max_result_bytes: m.max_map_result_bytes },
            max_model_work: options.max_model_work, mask_limits: host.masks(),
            mask_visits_per_chunk: host.max_mask_node_visits, max_mask_visits: m.max_total_mask_node_visits,
        };
        Ok(Int8ObjectExtractionMapLimits { mapping: Int8ExtractionMapLimits { mapping,
            verification: GroundingBudget { max_fields: m.max_extraction_fields,
                max_matches: m.max_extraction_evidence_spans, max_scan_steps: m.max_extraction_scan_steps } },
            reconciliation })
    }

    pub(in crate::candidate_cli) fn review_limits(&self, args: &CandidateArgs, limits: Limits, options: &Int8SemanticOptions)
        -> Result<Int8FaithfulnessMapLimits, CandidateError> {
        self.source.admit_options(args, limits, options)?;
        self.review.validate()?;
        let r = &self.review;
        let budget = options.specification.judge_budget;
        let chunks = ChunkLimits {
            max_input_bytes: args.max_input_bytes.checked_add(options.limits.max_claim_bytes)
                .ok_or(CandidateError::Arguments)?,
            max_chunk_bytes: r.review_max_chunk_bytes.unwrap_or(args.context_tokens).min(args.max_input_bytes),
            max_chunk_tokens: budget.max_input_tokens as usize, context_tokens: args.context_tokens,
            reserved_tokens: budget.max_output_tokens as usize, max_chunks: r.review_max_chunks,
            max_tokenizer_calls: r.review_max_tokenizer_calls,
        };
        chunks.effective_token_limit().map_err(|_| CandidateError::Arguments)?;
        if r.review_max_result_bytes > options.limits.max_output_bytes
            || budget.max_output_bytes > r.review_max_retained_result_bytes {
            return Err(CandidateError::Arguments);
        }
        Ok(Int8FaithfulnessMapLimits { chunks, max_model_work: options.max_model_work,
            max_retained_result_bytes: r.review_max_retained_result_bytes,
            max_result_bytes: r.review_max_result_bytes,
            aggregation: FaithfulnessAggregationPolicy {
                minimum_classified_coverage_ppm: r.review_minimum_classified_coverage_ppm } })
    }

    pub(in crate::candidate_cli) fn execute(self, input: &mut impl Read, output: &mut impl Write)
        -> Result<(), CandidateError> {
        let (args, limits) = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { crate::candidate_cli::runtime::semantic::document::execute(self, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(CandidateError::Unavailable) }
    }

    pub(in crate::candidate_cli) fn reduction_reserve_bytes(&self) -> Result<u64, CandidateError> {
        self.mapping.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)
    }
}

impl MappingArgs {
    fn validate(&self, host: &source::SourceHostArgs) -> Result<(), CandidateError> {
        if host.max_input_bytes < 4 || !(1..=256).contains(&self.max_chunks)
            || !(1..=1_000_000).contains(&self.max_tokenizer_calls)
            || self.max_chunk_bytes.is_some_and(|n| !(4..=MAX_INPUT_BYTES).contains(&n))
            || [self.max_map_result_bytes, self.max_live_value_bytes, self.max_total_value_bytes]
                .iter().any(|n| !(1..=64 * 1024 * 1024).contains(n))
            || self.max_map_result_bytes > self.max_live_value_bytes
            || self.max_map_result_bytes > self.max_total_value_bytes
            || host.max_result_bytes > self.max_map_result_bytes
            || self.reduction_reserve_mib == 0
            || self.max_total_mask_node_visits < host.max_mask_node_visits
            || self.max_total_mask_node_visits > 1_000_000_000_000_000
            || [self.max_object_properties, self.max_object_origins, self.max_object_nodes,
                self.max_extraction_fields, self.max_extraction_evidence_spans]
                .iter().any(|n| !(1..=1_000_000).contains(n))
            || self.max_object_json_bytes.is_some_and(|n| n == 0 || n > self.max_map_result_bytes)
            || !(1..=1_000_000_000_000).contains(&self.max_extraction_scan_steps) {
            return Err(CandidateError::Arguments);
        }
        Ok(())
    }
}
impl ReviewArgs {
    fn validate(&self) -> Result<(), CandidateError> {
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
