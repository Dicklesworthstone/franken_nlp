//! Pinned, bounded generation and multi-turn chat planning.
//!
//! The template renderer sees only authored placeholders and typed roles.
//! Caller message bytes are separately encoded without privileged controls.
//! History is cold-prefilled in full; no silent truncation, cross-request KV
//! reuse, tool execution or thinking-mode downgrade is performed.

use std::{error::Error, fmt, sync::Arc};
use serde::{Deserialize, Serialize};
use crate::{
    canonjson, execution_identity::{ExecutionIdentity, NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    native_engine::{decode::{DecodeEventSink, DecodeScoreSpace, DecodeStepControl},
        generation::{GeneratedSequence, GenerationBudget, GenerationError, GenerationFinish, GenerationLimits,
            GenerationOptions, GenerationPlan, GenerationSampling, GenerationWork, GENERATION_VERSION,
            batched::BATCH_GENERATION_VERSION},
        hf_bf16_eager::{HfBf16EagerEngine, HF_BF16_EAGER_PROFILE}, lmhead::NANBEIGE_VOCAB_SIZE,
        sampler::Seed256},
    template::{Conversation, Message, MessageRole, RenderOptions, TemplateBuilder, ToolFormat, IM_START, IM_END, THINK_START, THINK_END},
    tokenizer::{bpe::EncodeOptions, embedded::{EmbeddedTokenizer, PINNED_TOKENIZER_DIGESTS}, specials::TemplateControlIds,
        untrusted::{SafeBpeWork, UntrustedDocumentEncoder, UntrustedEncoding}},
};
use super::{BuiltInTask,
    ir::{DecodeBudget, DecodeStrategy, DependencyScope, FinitePostcondition, GrammarReference, PlanContext,
        PromptSegment, PromptSegmentKind, TaskBudget, TaskIR, TaskPlan, TokenSequence}};
pub mod batched;
pub mod quantized;
pub mod grouped_int4;
mod bounds;

pub const CHAT_PROMPT_VERSION: &str = "pinned-segmented-chat-no-thinking-no-tools-v1";
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole { System, User, Assistant }
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage { pub role: ChatRole, pub content: String }
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub item_id: String,
    pub sample_index: u64,
    pub messages: Vec<ChatMessage>,
    pub generation: GenerationOptions,
    pub budget: TaskBudget,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GenerateRequest {
    pub item_id: String,
    pub sample_index: u64,
    pub prompt: String,
    pub generation: GenerationOptions,
    pub budget: TaskBudget,
}
#[derive(Clone, Copy, Debug)]
pub struct ChatLimits {
    pub max_messages: usize,
    pub max_message_bytes: usize,
    pub max_total_message_bytes: usize,
    pub generation: GenerationLimits,
}
impl Default for ChatLimits {
    fn default() -> Self { Self { max_messages: 128, max_message_bytes: 64 * 1024,
        max_total_message_bytes: 512 * 1024, generation: GenerationLimits::default() } }
}
#[derive(Debug)]
pub enum ChatError { Contract(&'static str), Limit(&'static str), Identity, Encoding, Allocation,
    Native(GenerationError), NoResult(&'static str), Serialization }
impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(axis) => write!(f, "chat contract refused: {axis}"),
            Self::Limit(axis) => write!(f, "chat budget exceeded: {axis}"),
            Self::Identity => f.write_str("chat execution identity refused"),
            Self::Encoding => f.write_str("chat exact token encoding failed"),
            Self::Allocation => f.write_str("chat allocation refused"),
            Self::Native(error) => write!(f, "chat native execution failed: {error}"),
            Self::NoResult(axis) => write!(f, "chat has no valid result: {axis}"),
            Self::Serialization => f.write_str("chat result serialization refused"),
        }
    }
}
impl Error for ChatError {}
impl From<GenerationError> for ChatError { fn from(error: GenerationError) -> Self { Self::Native(error) } }

/// Reused immutable assets and frozen host ceilings. This planner does not
/// load/activate model weights or invent model/backend identity facts.
pub struct ChatPlanner {
    tokenizer: Arc<EmbeddedTokenizer>, controls: TemplateControlIds,
    eos: u32, identity: ExecutionIdentity, ceiling: TaskBudget, limits: ChatLimits,
    byte_template_digest: Sha256Digest, document_encoding: UntrustedEncoding,
}
pub struct PreparedChat {
    task: TaskPlan, native: GenerationPlan, tokenizer: Arc<EmbeddedTokenizer>, sample_index: u64,
}
#[derive(Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatResult {
    pub schema_version: u32,
    pub task: String,
    pub execution: String,
    pub numerics_profile: String,
    pub request_seq: u64,
    pub sample_index: u64,
    /// Untrusted assistant data. No tool is parsed or executed by this surface.
    pub content: String,
    pub token_ids: Vec<u32>,
    pub finish_reason: GenerationFinish,
    pub effective_seed: Option<String>,
    pub token_logprobs: Option<Vec<f32>>,
    pub logprob_score_space: Option<DecodeScoreSpace>,
    pub native_work: GenerationWork,
}

impl ChatPlanner {
    pub fn pinned(controls: &TemplateControlIds, eos: u32, identity: ExecutionIdentity,
        ceiling: TaskBudget, limits: ChatLimits) -> Result<Self, ChatError> {
        Self::pinned_for_backend(controls, eos, identity, ceiling, limits, ChatBackend::Eager)
    }
    // Only the closed, typed planner constructors select a backend. Never
    // temporarily relabel an INT8 identity as BF16 to reuse prompt compilation.
    fn pinned_for_backend(controls: &TemplateControlIds, eos: u32, mut identity: ExecutionIdentity,
        ceiling: TaskBudget, limits: ChatLimits, backend: ChatBackend) -> Result<Self, ChatError> {
        identity.validate().map_err(|_| ChatError::Identity)?;
        ceiling.validate().map_err(|_| ChatError::Limit("host task ceiling"))?;
        if identity.numerics_profile != backend.profile() || identity.kv_dtype != "bf16"
            || identity.thinking_mode != ThinkingMode::Disabled || identity.tool_mode != ToolMode::None {
            return Err(ChatError::Contract("profile/thinking/tools"));
        }
        if backend == ChatBackend::Int8
            && identity.backend_semantic_version != crate::native_engine::strict_int8::STRICT_INT8_EXECUTION {
            return Err(ChatError::Identity);
        }
        if backend == ChatBackend::GroupedInt4
            && identity.backend_semantic_version != crate::native_engine::strict_int4::STRICT_INT4_EXECUTION {
            return Err(ChatError::Identity);
        }
        if limits.max_messages == 0 || limits.max_messages > 128 || limits.max_message_bytes == 0
            || limits.max_total_message_bytes == 0 || limits.generation.max_prompt_tokens == 0 {
            return Err(ChatError::Limit("planner limits"));
        }
        let tokenizer = Arc::new(EmbeddedTokenizer::pinned().map_err(|_| ChatError::Encoding)?);
        if tokenizer.eos_token_id() != Some(eos) {
            return Err(ChatError::Contract("chat EOS differs from tokenizer configuration"));
        }
        for marker in [IM_START, IM_END, THINK_START, THINK_END] {
            let ids = tokenizer.tokenizer().encode_ids_with_options(marker, EncodeOptions { add_bos: false, add_eos: false })
                .map_err(|_| ChatError::Encoding)?;
            if ids.len() != 1 || !controls.entry(ids[0]).is_some_and(|e| e.surface == marker) { return Err(ChatError::Identity); }
        }
        if controls.ids().iter().any(|&id| id as usize >= NANBEIGE_VOCAB_SIZE)
            || !controls.entry(eos).is_some_and(|entry| entry.special && entry.surface == IM_END) {
            return Err(ChatError::Contract("terminal EOS/control registry"));
        }
        let exemplar = render(&[Message::text(MessageRole::System, "FNLP_SYSTEM"), Message::text(MessageRole::User, "FNLP_USER"),
            Message::text(MessageRole::Assistant, "FNLP_ASSISTANT"), Message::text(MessageRole::User, "FNLP_LAST")])?;
        let census: Vec<_> = controls.entries().iter().map(|e| (e.id, e.special, e.surface.as_str())).collect();
        let assets = PINNED_TOKENIZER_DIGESTS.identity_assets();
        identity.template_digest = hash(&(CHAT_PROMPT_VERSION, exemplar, census, assets, eos))?;
        identity.tokenizer_digest = PINNED_TOKENIZER_DIGESTS.model;
        let byte_template_digest = identity.template_digest;
        Ok(Self { tokenizer, controls: controls.clone(), eos, identity, ceiling, limits,
            byte_template_digest, document_encoding: UntrustedEncoding::ByteFallback })
    }
    /// Explicitly select the untrusted-message tokenization contract. The
    /// default byte-only identity is retained; BPE and its cumulative work
    /// ceilings are separately bound before any prompt or native plan exists.
    /// The embedding host must admit the policy's workspace requirements.
    pub fn with_document_encoding(mut self, policy: UntrustedEncoding) -> Result<Self, ChatError> {
        policy.validate().map_err(|_| ChatError::Limit("document encoding policy"))?;
        self.identity.template_digest = match &policy {
            UntrustedEncoding::ByteFallback => self.byte_template_digest,
            UntrustedEncoding::SafeBpeV1(_) => hash(&(
                "chat-untrusted-encoding-v1", self.byte_template_digest, &policy))?,
        };
        self.document_encoding = policy;
        Ok(self)
    }
    pub fn document_encoding(&self) -> &UntrustedEncoding { &self.document_encoding }
    pub fn plan_chat(&self, request: &ChatRequest) -> Result<PreparedChat, ChatError> {
        self.plan_chat_with_control(request, &mut PlanningContinue)
    }
    pub fn plan_chat_with_control<C: DecodeStepControl>(&self, request: &ChatRequest,
        control: &mut C) -> Result<PreparedChat, ChatError> {
        self.compile(BuiltInTask::Chat, &request.item_id, request.sample_index, &request.messages,
            &request.generation, request.budget, control)
    }
    pub fn plan_generate(&self, request: &GenerateRequest) -> Result<PreparedChat, ChatError> {
        self.plan_generate_with_control(request, &mut PlanningContinue)
    }
    pub fn plan_generate_with_control<C: DecodeStepControl>(&self, request: &GenerateRequest,
        control: &mut C) -> Result<PreparedChat, ChatError> {
        // Check before the owned single-message conversion, not after cloning
        // an unbounded caller string into a second request representation.
        if request.prompt.len() > self.limits.max_message_bytes || request.prompt.len() > self.limits.max_total_message_bytes {
            return Err(ChatError::Limit("prompt bytes"));
        }
        self.compile(BuiltInTask::Generate, &request.item_id, request.sample_index,
            &[ChatMessage { role: ChatRole::User, content: request.prompt.clone() }], &request.generation, request.budget, control)
    }
    #[allow(clippy::too_many_arguments)]
    fn compile<C: DecodeStepControl>(&self, kind: BuiltInTask, item: &str, sample: u64, messages: &[ChatMessage],
        options: &GenerationOptions, budget: TaskBudget, control: &mut C) -> Result<PreparedChat, ChatError> {
        let input = self.compile_input_with_control(kind, messages, options, budget, control)?;
        let native = GenerationPlan::compile(input.prompt, input.options, input.identity,
            item, sample, self.limits.generation)?;
        Ok(PreparedChat { task: input.task, native, tokenizer: Arc::clone(&self.tokenizer), sample_index: sample })
    }
    fn compile_input_with_control<C: DecodeStepControl>(&self, kind: BuiltInTask, messages: &[ChatMessage],
        options: &GenerationOptions, budget: TaskBudget, control: &mut C) -> Result<ChatInput, ChatError> {
        self.compile_input_with_encoding_work(kind, messages, options, budget,
            &self.document_encoding, &mut SafeBpeWork::default(), control)
    }
    // Composed internal callers may tighten encoding work without changing the
    // frozen policy identity. They retain consumed work even when planning fails.
    #[allow(clippy::too_many_arguments)]
    fn compile_input_with_encoding_work<C: DecodeStepControl>(&self, kind: BuiltInTask,
        messages: &[ChatMessage], options: &GenerationOptions, budget: TaskBudget,
        encoding: &UntrustedEncoding, encoding_work: &mut SafeBpeWork, control: &mut C)
        -> Result<ChatInput, ChatError> {
        planning_checkpoint(control)?;
        // Reject invalid/oversized caller-owned option collections before
        // rendering, tokenizing messages or cloning them into a sealed plan.
        options.validate(self.limits.generation)?;
        validate_messages(messages, self.limits)?;
        budget.validate().map_err(|_| ChatError::Limit("task budget"))?;
        let ceiling = self.ceiling;
        if budget.max_input_tokens > ceiling.max_input_tokens || budget.max_output_tokens > ceiling.max_output_tokens
            || budget.max_output_bytes > ceiling.max_output_bytes || budget.max_grammar_states > ceiling.max_grammar_states
            || budget.max_kv_bytes > ceiling.max_kv_bytes { return Err(ChatError::Limit("task exceeds host ceiling")); }
        if options.eos_token_ids != [self.eos] || options.banned_token_ids.contains(&self.eos) {
            return Err(ChatError::Contract("chat EOS cannot be changed or banned"));
        }
        if options.max_new_tokens > budget.max_output_tokens as usize || options.max_output_bytes as u64 > budget.max_output_bytes {
            return Err(ChatError::Limit("generation exceeds task budget"));
        }
        let placeholders: Vec<_> = (0..messages.len()).map(|index| format!("FNLP_CHAT_SLOT_{index:04}_778cf")).collect();
        let authored: Vec<_> = messages.iter().zip(&placeholders).map(|(message, slot)| Message::text(match message.role {
            ChatRole::System => MessageRole::System, ChatRole::User => MessageRole::User, ChatRole::Assistant => MessageRole::Assistant,
        }, slot.clone())).collect();
        let rendered = render(&authored)?;
        // Reference flow is apply_chat_template(tokenize=false), followed by
        // tokenization with add_special_tokens=false. The template itself owns
        // the leading <|im_start|>; never prepend configured BOS here.
        let mut tail = rendered.as_str(); let mut segments = Vec::new();
        let mut token_total = 0_usize;
        // The same ledger covers every message in this transcript, including
        // failure; a composed caller additionally owns its enclosing allowance.
        let cap = (budget.max_input_tokens as usize).min(self.limits.generation.max_prompt_tokens);
        let encoder = UntrustedDocumentEncoder::new(self.tokenizer.tokenizer(), &self.controls);
        for (message, slot) in messages.iter().zip(&placeholders) {
            planning_checkpoint(control)?;
            let (before, rest) = tail.split_once(slot).ok_or(ChatError::Contract("template placeholder"))?;
            let scaffold = self.tokenizer.tokenizer().encode_ids_with_options(before, EncodeOptions { add_bos: false, add_eos: false })
                .map_err(|_| ChatError::Encoding)?;
            token_total = add_tokens(token_total, scaffold.len(), cap)?;
            // Byte fallback needs exactly one token per input byte. Refuse before
            // allocating IDs when the trusted scaffold leaves too little room.
            if matches!(encoding, UntrustedEncoding::ByteFallback)
                && message.content.len() > cap.saturating_sub(token_total) {
                return Err(ChatError::Encoding);
            }
            let mut cancelled = None;
            let encoded = encoder.encode_with_policy(message.content.as_bytes(), encoding, encoding_work, &mut || {
                cancelled = control.checkpoint(0);
                cancelled.is_none()
            });
            if let Some(cause) = cancelled { return Err(GenerationError::Cancelled(cause).into()); }
            let document_ids = encoded.map_err(|_| ChatError::Encoding)?.into_ids();
            token_total = add_tokens(token_total, document_ids.len(), cap)?;
            segments.push(PromptSegment::new(PromptSegmentKind::TaskInstruction, scaffold));
            segments.push(PromptSegment::new(PromptSegmentKind::Document, document_ids));
            tail = rest;
        }
        let suffix = self.tokenizer.tokenizer().encode_ids_with_options(tail, EncodeOptions { add_bos: false, add_eos: false })
            .map_err(|_| ChatError::Encoding)?;
        token_total = add_tokens(token_total, suffix.len(), cap)?;
        planning_checkpoint(control)?;
        segments.push(PromptSegment::new(PromptSegmentKind::AnswerScaffold, suffix));
        let ir = TaskIR::new(segments, DecodeStrategy::FreeText { stops: vec![TokenSequence::new(vec![self.eos])],
            budget: DecodeBudget { max_tokens: u32::try_from(options.max_new_tokens).map_err(|_| ChatError::Limit("decode tokens"))?,
                max_bytes: options.max_output_bytes as u64 } }, GrammarReference::none(), None,
            vec![FinitePostcondition::OutputWithinBudget], budget, DependencyScope::ItemLocal).map_err(|_| ChatError::Contract("TaskIR"))?;
        let mut identity = self.identity.clone(); identity.task_spec = kind.spec().identity();
        identity.taskir_digest = ir.digest().map_err(|_| ChatError::Identity)?;
        identity.grammar_compiler_version = "none".to_owned();
        identity.schema_digest = hash(&(kind.spec().request_schema(), kind.spec().response_schema(), CHAT_PROMPT_VERSION))?;
        let context = PlanContext::new(&identity, self.ceiling).map_err(|_| ChatError::Identity)?;
        let task = TaskPlan::new(kind.spec(), &context, ir).map_err(|_| ChatError::Contract("task plan"))?;
        let mut prompt = Vec::new(); prompt.try_reserve_exact(token_total).map_err(|_| ChatError::Allocation)?;
        prompt.extend(task.ir().prompt_segments().iter().flat_map(|s| s.token_ids().iter().copied()));
        let mut effective = options.clone();
        // Request options cannot turn role/thinking controls back on. Exact
        // rendered scaffold controls remain allowed only in the input prompt.
        effective.banned_token_ids.extend(self.controls.ids().iter().copied().filter(|&id| id != self.eos));
        Ok(ChatInput { task, prompt, options: effective, identity })
    }
}
impl PreparedChat {
    pub fn task_plan(&self) -> &TaskPlan { &self.task }
    pub fn native_plan(&self) -> &GenerationPlan { &self.native }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.native.execution_identity() }
    pub fn planned_work(&self) -> GenerationWork { self.native.planned_work() }
    pub fn preflight_eager(&self, admitted: &ExecutionIdentity, engine: &HfBf16EagerEngine,
        mut budget: GenerationBudget) -> Result<(), ChatError> {
        budget.max_kv_bytes = budget.max_kv_bytes.min(self.task.ir().budget().max_kv_bytes);
        self.native.preflight_eager(admitted, engine, budget).map_err(ChatError::from)
    }
    pub fn execute_eager<C: DecodeStepControl>(&self, admitted: &ExecutionIdentity,
        engine: &mut HfBf16EagerEngine, request_seq: u64, mut budget: GenerationBudget, control: &mut C) -> Result<ChatResult, ChatError> {
        budget.max_kv_bytes = budget.max_kv_bytes.min(self.task.ir().budget().max_kv_bytes);
        let raw = self.native.execute_eager(admitted, engine, self.tokenizer.tokenizer(), request_seq, budget, control)?;
        self.finish(raw, control)
    }
    pub fn execute_eager_with_sink<S: DecodeEventSink, C: DecodeStepControl>(&self, admitted: &ExecutionIdentity,
        engine: &mut HfBf16EagerEngine, request_seq: u64, mut budget: GenerationBudget, sink: &mut S, control: &mut C) -> Result<ChatResult, ChatError> {
        budget.max_kv_bytes = budget.max_kv_bytes.min(self.task.ir().budget().max_kv_bytes);
        let raw = self.native.execute_eager_with_sink(admitted, engine, self.tokenizer.tokenizer(), request_seq, budget, sink, control)?;
        self.finish(raw, control)
    }
    fn finish(&self, raw: GeneratedSequence, control: &mut impl DecodeStepControl) -> Result<ChatResult, ChatError> {
        ChatCompletion { task: &self.task, tokenizer: &self.tokenizer, options: self.native.options(),
            sample_index: self.sample_index, prompt_tokens: self.native.prompt_tokens(),
            max_forward_positions: self.native.planned_work().forward_positions, backend: ChatBackend::Eager }.finish(raw, control)
    }
}

struct ChatInput {
    task: TaskPlan, prompt: Vec<u32>, options: GenerationOptions, identity: ExecutionIdentity,
}
struct PlanningContinue;
impl DecodeStepControl for PlanningContinue {
    fn checkpoint(&mut self, _: usize) -> Option<crate::native_engine::decode::DecodeCancellationKind> { None }
}
fn planning_checkpoint<C: DecodeStepControl>(control: &mut C) -> Result<(), ChatError> {
    completion_checkpoint(control, 0)
}
fn completion_checkpoint(control: &mut impl DecodeStepControl, token_index: usize) -> Result<(), ChatError> {
    match control.checkpoint(token_index) {
        Some(cause) => Err(GenerationError::Cancelled(cause).into()),
        None => Ok(()),
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum ChatBackend { Eager, Int8, GroupedInt4 }
impl ChatBackend {
    fn profile(self) -> NumericsProfile {
        match self { Self::Eager => NumericsProfile::HfBf16Eager,
            Self::Int8 => NumericsProfile::StrictQuantized { version: 1 },
            Self::GroupedInt4 => NumericsProfile::StrictQuantized { version: 2 } }
    }
    fn label(self) -> &'static str {
        match self { Self::Eager => HF_BF16_EAGER_PROFILE,
            Self::Int8 => crate::native_engine::strict_int8::STRICT_INT8_PROFILE,
            Self::GroupedInt4 => crate::native_engine::strict_int4::STRICT_INT4_PROFILE }
    }
    fn accepts(self, execution: &str) -> bool {
        match self {
            Self::Eager => execution == GENERATION_VERSION || execution == BATCH_GENERATION_VERSION,
            Self::Int8 => execution == crate::native_engine::generation::quantized::INT8_GENERATION_VERSION,
            Self::GroupedInt4 => execution == crate::native_engine::generation::grouped_int4::INT4_GENERATION_VERSION,
        }
    }
}

// Independent task checks shared across explicitly separated native drivers.
// An arbitrary wire profile/version cannot select different validation rules.
struct ChatCompletion<'a> {
    task: &'a TaskPlan, tokenizer: &'a EmbeddedTokenizer, options: &'a GenerationOptions,
    sample_index: u64, prompt_tokens: usize, max_forward_positions: u64, backend: ChatBackend,
}
impl ChatCompletion<'_> {
    fn finish(self, raw: GeneratedSequence, control: &mut impl DecodeStepControl) -> Result<ChatResult, ChatError> {
        self.finish_retained(raw, 0, control)
    }
    /// Only the explicit private-prefix task adapter supplies a nonzero
    /// retained prefix. The ordinary path still requires its cold execution
    /// tag and full forward count; neither path relabels physical work.
    fn finish_retained(self, raw: GeneratedSequence, retained: usize,
        control: &mut impl DecodeStepControl) -> Result<ChatResult, ChatError> {
        let p = self.options;
        let next = raw.token_ids.len();
        completion_checkpoint(control, next)?;
        let expected_seed = match &p.sampling { GenerationSampling::Greedy => None,
            GenerationSampling::Seeded { effective_seed, .. } => Some(Seed256::from(*effective_seed).to_lower_hex()) };
        let selective_projection = matches!(self.backend, ChatBackend::Int8 | ChatBackend::GroupedInt4)
            || raw.execution == BATCH_GENERATION_VERSION;
        let execution_matches = if retained == 0 { self.backend.accepts(&raw.execution) }
            else { retained <= self.prompt_tokens && matches!(self.backend, ChatBackend::Int8)
                && raw.execution == crate::native_engine::generation::quantized::INT8_PREFIX_GENERATION_VERSION };
        if raw.schema_version != 1 || !execution_matches
            || raw.numerics_profile != self.backend.label()
            || raw.sample_index != self.sample_index || raw.effective_seed != expected_seed
            || raw.token_ids.len() > p.max_new_tokens || raw.content_bytes.len() > p.max_output_bytes
        {
            return Err(ChatError::NoResult("generation envelope"));
        }
        let eos = raw.finish_reason == GenerationFinish::Eos;
        let body_len = raw.token_ids.len().checked_sub(usize::from(eos)).ok_or(ChatError::NoResult("missing EOS"))?;
        if (eos && (!raw.token_ids.last().is_some_and(|id| p.eos_token_ids.contains(id)) || body_len < p.min_new_tokens))
            || (raw.finish_reason == GenerationFinish::TokenLimit && raw.token_ids.len() != p.max_new_tokens)
            || (raw.finish_reason == GenerationFinish::StopSuffix && (body_len < p.min_new_tokens
                || !p.stop_suffixes.iter().any(|s| raw.content_bytes.ends_with(s)))) {
            return Err(ChatError::NoResult("termination"));
        }
        // Recheck exact bytes without rebuilding a second response-sized buffer.
        let mut remaining = raw.content_bytes.as_slice();
        let mut marker_consumed = false;
        let mut piece = Vec::new();
        for (index, &id) in raw.token_ids.iter().enumerate() {
            if index % 256 == 0 { completion_checkpoint(control, next)?; }
            if id as usize >= NANBEIGE_VOCAB_SIZE || p.banned_token_ids.binary_search(&id).is_ok() {
                return Err(ChatError::NoResult("generation envelope"));
            }
            if index == body_len { break; }
            if p.eos_token_ids.binary_search(&id).is_ok() { return Err(ChatError::NoResult("termination")); }
            piece.clear();
            self.tokenizer.tokenizer().decode_piece_into(id, &mut marker_consumed, &mut piece)
                .map_err(|_| ChatError::NoResult("decoding"))?;
            remaining = remaining.strip_prefix(piece.as_slice()).ok_or(ChatError::NoResult("exact content bytes"))?;
        }
        if !remaining.is_empty() { return Err(ChatError::NoResult("exact content bytes")); }
        let proposals = raw.token_ids.len().checked_add(usize::from(raw.finish_reason == GenerationFinish::ByteLimit))
            .ok_or(ChatError::NoResult("work arithmetic"))?;
        let positions = self.prompt_tokens.checked_add(proposals).and_then(|n| n.checked_sub(1))
            .and_then(|n| n.checked_sub(retained)).ok_or(ChatError::NoResult("work arithmetic"))? as u64;
        let max_positions = self.max_forward_positions.checked_sub(retained as u64)
            .ok_or(ChatError::NoResult("work arithmetic"))?;
        let sampled = if expected_seed.is_some() { proposals as u64 } else { 0 };
        // Batched eager and quantized execution skip intermediate prompt lm heads.
        // Do not weaken the denominator check or rewrite work to look scalar.
        let projection_rows = if selective_projection { proposals as u64 } else { positions };
        if raw.native_work.forward_positions != positions || positions > max_positions
            || projection_rows.checked_mul(NANBEIGE_VOCAB_SIZE as u64) != Some(raw.native_work.projected_logits)
            || raw.native_work.sampled_steps != sampled { return Err(ChatError::NoResult("native work")); }
        match (&raw.token_logprobs, raw.logprob_score_space, p.capture_logprobs) {
            (Some(scores), Some(DecodeScoreSpace::FullVocabularyLogSoftmax), true)
                if scores.len() == next => {
                    for block in scores.chunks(256) {
                        completion_checkpoint(control, next)?;
                        if block.iter().any(|s| !s.is_finite() || *s > 0.0) {
                            return Err(ChatError::NoResult("raw score space"));
                        }
                    }
                },
            (None, None, false) => {}, _ => return Err(ChatError::NoResult("raw score space")),
        }
        let content = String::from_utf8(raw.content_bytes);
        completion_checkpoint(control, next)?;
        let content = content.map_err(|_| ChatError::NoResult("incomplete UTF-8"))?;
        let result = ChatResult { schema_version: 1, task: self.task.task_spec_identity().to_owned(), execution: raw.execution,
            numerics_profile: raw.numerics_profile, request_seq: raw.request_seq, sample_index: raw.sample_index, content,
            token_ids: raw.token_ids, finish_reason: raw.finish_reason, effective_seed: raw.effective_seed,
            token_logprobs: raw.token_logprobs, logprob_score_space: raw.logprob_score_space, native_work: raw.native_work };
        bounds::result(&result, self.task.ir().budget().max_output_bytes, control, next)?;
        Ok(result)
    }
}
fn render(messages: &[Message]) -> Result<String, ChatError> {
    TemplateBuilder::with_options(RenderOptions { add_generation_prompt: true, enable_thinking: false,
        preserve_thinking: false, tool_format: ToolFormat::Xml }).render(&Conversation::new(messages.to_vec())).map_err(|_| ChatError::Encoding)
}
fn validate_messages(messages: &[ChatMessage], limits: ChatLimits) -> Result<(), ChatError> {
    if messages.is_empty() || messages.len() > limits.max_messages { return Err(ChatError::Limit("message count")); }
    let mut expected = ChatRole::User; let mut bytes = 0_usize;
    for (index, message) in messages.iter().enumerate() {
        bytes = bytes.checked_add(message.content.len()).ok_or(ChatError::Limit("message bytes"))?;
        if message.content.len() > limits.max_message_bytes || bytes > limits.max_total_message_bytes { return Err(ChatError::Limit("message bytes")); }
        if index == 0 && message.role == ChatRole::System { continue; }
        if message.role != expected { return Err(ChatError::Contract("roles must alternate user/assistant after optional first system")); }
        expected = if expected == ChatRole::User { ChatRole::Assistant } else { ChatRole::User };
    }
    if messages.last().is_none_or(|m| m.role != ChatRole::User) { return Err(ChatError::Contract("last message must be user")); }
    Ok(())
}
fn add_tokens(total: usize, count: usize, cap: usize) -> Result<usize, ChatError> {
    total.checked_add(count).filter(|&n| n <= cap).ok_or(ChatError::Limit("complete transcript tokens"))
}
fn hash<T: Serialize>(value: &T) -> Result<Sha256Digest, ChatError> {
    canonjson::canonical_bytes(value).map(|bytes| Sha256Digest::of_bytes(&bytes)).map_err(|_| ChatError::Serialization)
}

#[cfg(test)] mod tests;
