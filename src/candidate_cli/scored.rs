//! Finite-score commands. Input is typed data, never a prompt or work certificate.
use super::*;
use serde::Deserialize;
use crate::{batch::BatchWork,
    native_engine::{lmhead::scoring::ScoringLimits,
        portable_int8::ProjectionWork, strict_int8::Int8Work},
    tasks::{classify::{ClassificationLabel, ClassificationLimits, ClassificationMode,
        ClassificationPolicy, ClassificationRequest}, ir::TaskBudget,
        sentiment::{SentimentAxis, SentimentLimits, SentimentPolicy, SentimentRequest}},
};

pub(super) mod prefill;
pub(super) mod inline_labels;

const MAX_LABELS: usize = 128;
const MAX_LABEL_BYTES: usize = 64 * 1024;
const SCORING_NODES: usize = 4096;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind { Classify, Sentiment }
impl Kind {
    pub(super) fn named(name: &str) -> Option<Self> {
        match name { "classify" => Some(Self::Classify), "sentiment" => Some(Self::Sentiment), _ => None }
    }
}

/// No sampling, generation, grammar-mask, tool or identity overrides. Candidate
/// depth includes EOS. Every work ceiling covers the ENTIRE bundle of heads.
#[derive(Args)]
pub(super) struct ScoredArgs {
    /// JSON request object; '-' reads stdin. Documents and labels stay exact.
    #[arg(default_value = "-")]
    pub input: PathBuf,
    /// Explicit local current-candidate INT8 .fnlpq; no discovery or download.
    #[arg(long, value_name = "FILE")]
    pub model: PathBuf,
    /// Process memory ledger in MiB; not an operating-system RSS limit.
    #[arg(long)]
    pub memory_mib: u64,
    /// Largest live head context; independent heads reuse this one allocation.
    #[arg(long, default_value_t = 2048)]
    pub context_tokens: usize,
    /// Maximum candidate depth INCLUDING EOS, not a generated-text length.
    #[arg(long, default_value_t = 16)]
    pub max_candidate_tokens: usize,
    /// Complete native task result; candidate provenance adds at most 4096 bytes.
    #[arg(long, default_value_t = 1_048_576)]
    pub max_result_bytes: usize,
    #[arg(long, default_value_t = 65_536)]
    pub max_input_bytes: usize,
    #[arg(long, default_value_t = 6144)]
    pub max_weight_mib: u64,
    /// Modeled tokenizer, input, repeated prompts, scorer and staging reserve.
    #[arg(long, default_value_t = 512)]
    pub preparation_mib: u64,
    /// Whole-invocation cooperative deadline. Blocking IO is not preempted.
    #[arg(long, default_value_t = 3600)]
    pub timeout_seconds: u64,
    #[arg(long, default_value_t = 1_000_000_000)]
    pub max_checkpoints: u64,
    #[arg(long, default_value_t = 131_072)]
    pub max_forward_positions: u64,
    #[arg(long, default_value_t = 100_000_000)]
    pub max_projected_logits: u64,
    #[arg(long, default_value_t = 100_000_000_000)]
    pub max_attention_pairs: u64,
    #[arg(long, default_value_t = 100_000_000_000)]
    pub max_dot_products: u64,
    #[arg(long, default_value_t = 1_000_000_000_000_000)]
    pub max_multiply_accumulates: u64,
}
impl ScoredArgs {
    pub(super) fn common(&self) -> Result<(CandidateArgs, Limits), CandidateError> {
        self.common_with_encoding(&input_encoding::InputEncodingArgs::default())
    }
    pub(super) fn common_with_encoding(&self, encoding: &input_encoding::InputEncodingArgs)
        -> Result<(CandidateArgs, Limits), CandidateError> {
        if !(2..=64).contains(&self.max_candidate_tokens) || self.max_candidate_tokens >= self.context_tokens
            || self.preparation_mib < 512 || self.max_forward_positions == 0
            || self.max_forward_positions > 16 * 1024 * 1024 || self.max_projected_logits == 0
            || self.max_attention_pairs == 0 || self.max_dot_products == 0 || self.max_multiply_accumulates == 0 {
            return Err(CandidateError::Arguments);
        }
        // Reuse only shared host/IO/memory arithmetic, never generation policy.
        let common = CandidateArgs { input: self.input.clone(), model: self.model.clone(), memory_mib: self.memory_mib,
            context_tokens: self.context_tokens, max_new_tokens: self.max_candidate_tokens,
            max_output_bytes: self.max_result_bytes, max_input_bytes: self.max_input_bytes,
            max_weight_mib: self.max_weight_mib, preparation_mib: self.preparation_mib,
            timeout_seconds: self.timeout_seconds, max_checkpoints: self.max_checkpoints,
            seed: None, temperature_milli: None, top_k: None, top_p_ppm: None, logprobs: false,
            policy: generation_policy::GenerationPolicyArgs::default(),
            compute: compute::Args::default(),
            input_encoding: encoding.clone() };
        let limits = common.validate()?;
        // In addition to the shared floor, price the worst permitted repeated
        // exact prompt/IR copies; user input cannot buy an uncharged head set.
        let prompt_bytes = self.max_forward_positions.checked_mul(32).ok_or(CandidateError::Arguments)?;
        let encoder_bytes = encoding.workspace_bytes(self.max_input_bytes,
            self.context_tokens - self.max_candidate_tokens)?;
        let floor = (256 * MIB).checked_add(prompt_bytes)
            .and_then(|n| n.checked_add(self.max_input_bytes as u64 * 32))
            .and_then(|n| n.checked_add(self.max_result_bytes as u64 * 16))
            .and_then(|n| n.checked_add(encoder_bytes))
            .ok_or(CandidateError::Arguments)?;
        if limits.preparation_bytes < floor { return Err(CandidateError::Arguments); }
        Ok((common, limits))
    }
    /// Only one-request commands expose this physical execution policy.
    /// Shared corpus/job arguments keep their existing scheduling contract.
    /// Validate both coordinator and child workspace before reading any input.
    pub(super) fn common_with_compute(&self, encoding: &input_encoding::InputEncodingArgs,
        compute: compute::Args, prefill: Option<crate::native_engine::strict_int8::prefill::Int8PrefillLimits>,
        transferred_preparation: bool) -> Result<(CandidateArgs, Limits), CandidateError> {
        let admission = compute.admit_prefill(prefill)?;
        let (mut common, mut limits) = self.common_with_encoding(encoding)?;
        common.compute = compute;
        limits.compute = admission;
        if admission.threads > 1
            && self.compute_peak_bytes(limits, prefill, transferred_preparation)? > limits.memory_bytes {
            return Err(CandidateError::Arguments);
        }
        Ok((common, limits))
    }

    fn compute_peak_bytes(&self, limits: Limits,
        prefill: Option<crate::native_engine::strict_int8::prefill::Int8PrefillLimits>,
        transferred_preparation: bool) -> Result<u64, CandidateError> {
        let native = Int8MemoryRequirement::for_context(self.context_tokens)
            .map_err(|_| CandidateError::Arguments)?;
        let extra = prefill.map(|limits| limits.validate()).transpose()
            .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
        // Classification/judgment borrow the caller's admitted preparation.
        // Sentiment additionally transfers an owned plan into the hosted call.
        let transferred = if transferred_preparation { limits.preparation_bytes } else { 0 };
        compute::request_peak_bytes(limits, native, self.max_result_bytes as u64,
            self.max_candidate_tokens as u64, 0, transferred)?
            .checked_add(extra).ok_or(CandidateError::Arguments)
    }

    pub(super) fn budget(&self, limits: Limits) -> TaskBudget {
        TaskBudget { max_input_tokens: (self.context_tokens - self.max_candidate_tokens) as u32,
            max_output_tokens: self.max_candidate_tokens as u32, max_output_bytes: self.max_result_bytes as u64,
            max_grammar_states: SCORING_NODES as u32, max_kv_bytes: limits.kv_bytes }
    }
    pub(super) fn encoding_policy(&self, encoding: &input_encoding::InputEncodingArgs)
        -> Result<crate::tokenizer::untrusted::UntrustedEncoding, CandidateError> {
        let tokens = self.context_tokens.checked_sub(self.max_candidate_tokens)
            .ok_or(CandidateError::Arguments)?;
        encoding.policy(self.max_input_bytes, tokens)
    }
    pub(super) fn work_ceiling(&self) -> Int8Work {
        Int8Work { forward_positions: self.max_forward_positions, projected_logits: self.max_projected_logits,
            attention_pairs: self.max_attention_pairs, projections: ProjectionWork {
                dot_products: self.max_dot_products, multiply_accumulates: self.max_multiply_accumulates } }
    }
    pub(super) fn admit_plan(&self, context: usize, work: Int8Work) -> Result<(), CandidateError> {
        let cap = self.work_ceiling();
        if context == 0 || context > self.context_tokens || work.forward_positions > cap.forward_positions
            || work.projected_logits > cap.projected_logits || work.attention_pairs > cap.attention_pairs
            || !work.projections.fits(cap.projections) { return Err(CandidateError::Planning); }
        Ok(())
    }
    fn scoring(&self) -> ScoringLimits {
        ScoringLimits { max_candidates: MAX_LABELS, max_total_tokens: SCORING_NODES - 1,
            max_nodes: SCORING_NODES, max_depth: self.max_candidate_tokens,
            max_candidate_id_bytes: 64, max_projected_logits: self.max_projected_logits }
    }
    pub(super) fn classification_limits(&self) -> ClassificationLimits {
        ClassificationLimits { max_labels: MAX_LABELS, max_input_bytes: self.max_input_bytes,
            max_label_id_bytes: 256, max_label_description_bytes: 4096, max_total_label_bytes: MAX_LABEL_BYTES,
            max_context_tokens: self.context_tokens, max_total_prompt_tokens: self.max_forward_positions as usize,
            max_work: BatchWork { forward_positions: self.max_forward_positions, projected_logits: self.max_projected_logits },
            scoring: self.scoring() }
    }
    pub(super) fn sentiment_limits(&self) -> SentimentLimits {
        SentimentLimits { per_axis: self.scoring(), max_total_prompt_tokens: self.max_forward_positions as usize,
            max_total_candidate_tokens: SCORING_NODES, max_total_nodes: SCORING_NODES + 4,
            max_total_projected_logits: self.max_projected_logits, max_output_bytes: self.max_result_bytes as u64 }
    }
}

pub(crate) struct ScoredCommand {
    pub(super) kind: Kind,
    pub(super) recipe: Option<PathBuf>,
    pub(super) labels: Option<inline_labels::InlineLabels>,
    pub(super) args: ScoredArgs,
    pub(super) prefill: prefill::ScoringPrefillArgs,
    pub(super) encoding: input_encoding::InputEncodingArgs,
    pub(super) compute: compute::Args,
}
pub(super) fn definitions() -> Vec<clap::Command> {
    [("classify", "Score every label exactly; exclusive or independent multi-label decisions"),
        ("sentiment", "Score independent affect dimensions; uncalibrated, not psychological measurements")]
        .into_iter().map(|(name, about)| {
            let command = ScoredArgs::augment_args(clap::Command::new(name).about(about));
            let command = if name == "classify" {
                inline_labels::definition(command.arg(recipes::argument().conflicts_with("labels")))
            } else { command };
            compute::definition(input_encoding::definition(prefill::ScoringPrefillArgs::augment_args(command)))
            .after_long_help("--input-encoding safe-bpe-v1 explicitly compacts exact untrusted document and label bytes without template-control tokens. One tokenizer allowance covers the complete request, including every label metadata segment; it is not renewed per head. Pair checks and examined bytes have separate finite caps. One transient encoder workspace is admitted before input/model IO. The exact policy binds prompt identity and appears on compact results. The default remains byte-fallback. Compact input changes prompt tokens and makes no model-output, quality or speed equivalence claim.") }).collect()
}
impl ScoredCommand {
    pub(super) fn from_matches(kind: Kind, matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let recipe = if kind == Kind::Classify { matches.get_one::<PathBuf>("recipe").cloned() } else { None };
        let labels = if kind == Kind::Classify { inline_labels::parse(matches)? } else { None };
        Ok(Self { kind, recipe, labels, args: ScoredArgs::from_arg_matches(matches)?,
            prefill: prefill::ScoringPrefillArgs::from_arg_matches(matches)?,
            encoding: input_encoding::InputEncodingArgs::from_matches(matches)?,
            compute: compute::Args::from_matches(matches)? })
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let (common, limits) = self.args.common_with_compute(&self.encoding, self.compute,
            self.prefill.limits()?, self.kind == Kind::Sentiment)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::scored_tasks::execute(self, common, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, common, limits, input, output); Err(CandidateError::Unavailable) }
    }
}

fn checked_label_bytes(labels: &[ClassificationLabel], mode: ClassificationMode) -> Result<usize, CandidateError> {
    if labels.is_empty() || labels.len() > MAX_LABELS || (mode == ClassificationMode::Exclusive && labels.len() < 2) {
        return Err(CandidateError::Input);
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut bytes = 0_usize;
    for label in labels {
        bytes = bytes.checked_add(label.id.len()).and_then(|n| n.checked_add(label.description.len()))
            .ok_or(CandidateError::Input)?;
        if label.id.trim().is_empty() || label.id.len() > 256 || label.id.chars().any(char::is_control)
            || label.description.len() > 4096 || bytes > MAX_LABEL_BYTES || !ids.insert(label.id.as_str()) {
            return Err(CandidateError::Input);
        }
    }
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClassificationInput {
    document: String,
    labels: Vec<ClassificationLabel>,
    #[serde(default = "exclusive")]
    mode: ClassificationMode,
    #[serde(default)]
    policy: ClassificationPolicy,
}
fn exclusive() -> ClassificationMode { ClassificationMode::Exclusive }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SentimentInput {
    document: String,
    #[serde(default = "all_axes")]
    axes: Vec<SentimentAxis>,
    #[serde(default = "sentiment_policy")]
    policy: SentimentPolicy,
}
fn all_axes() -> Vec<SentimentAxis> { SentimentAxis::ALL.to_vec() }
fn sentiment_policy() -> SentimentPolicy {
    SentimentPolicy { minimum_peak_weight_ppm: 0, maximum_normalized_entropy_ppm: 1_000_000 }
}

pub(super) enum Request {
    Classify(ClassificationRequest),
    Sentiment { request: SentimentRequest, policy: SentimentPolicy },
}
/// All wire fields are checked before model metadata is opened. The host, not
/// request JSON, supplies TaskBudget, model/identity, EOS and scoring semantics.
pub(super) fn request(kind: Kind, json: &str, budget: TaskBudget, cap: usize) -> Result<Request, CandidateError> {
    if cap == 0 || cap > MAX_INPUT_BYTES || json.len() > cap { return Err(CandidateError::Input); }
    let value = canonjson::parse_str_with_limits(json, canonjson::ParseLimits {
        max_depth: 8, max_string_bytes: cap,
    }).map_err(|_| CandidateError::Input)?;
    Ok(match kind {
        Kind::Classify => {
            let input: ClassificationInput = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
            if input.document.is_empty() || input.policy.minimum_candidate_weight_ppm > 1_000_000
                || input.policy.minimum_margin_ppm > 1_000_000 { return Err(CandidateError::Input); }
            checked_label_bytes(&input.labels, input.mode)?;
            Request::Classify(ClassificationRequest { document: input.document, labels: input.labels,
                mode: input.mode, policy: input.policy, budget })
        }
        Kind::Sentiment => {
            let input: SentimentInput = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
            if input.document.is_empty() || input.axes.is_empty() || input.axes.len() > 4
                || input.policy.minimum_peak_weight_ppm > 1_000_000
                || input.policy.maximum_normalized_entropy_ppm > 1_000_000 {
                return Err(CandidateError::Input);
            }
            let unique: std::collections::BTreeSet<_> = input.axes.iter().copied().collect();
            if unique.len() != input.axes.len() { return Err(CandidateError::Input); }
            Request::Sentiment { request: SentimentRequest { document: input.document, axes: input.axes, budget },
                policy: input.policy }
        }
    })
}

#[cfg(test)] pub(super) mod tests;
