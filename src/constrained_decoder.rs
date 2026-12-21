//! Live constrained generation and trusted role-boundary enforcement over the
//! real Nanbeige SentencePiece tokenizer and bounded JSON grammar automaton.
//!
//! This module connects the compiled byte-level grammar automaton
//! ([`JsonProgram`] / [`JsonState`]) and exact tokenizer-derived vocabulary
//! oracle ([`VocabTrie`] / [`VocabMaskOracle`] / [`DenseTokenMask`]) directly
//! to live per-token decoding across streamed, batched, and checkpoint-resumed
//! execution modes:
//!
//! - **Per-token grammar masking with partial UTF-8 & tokenizer overlaps:**
//!   every step materializes the exact legal token mask over the real
//!   `NANBEIGE_VOCAB_SIZE` (166,144) SentencePiece vocabulary using exact
//!   decoded bytes (including single-byte fallback pieces `<0x..>` that split
//!   multi-byte Unicode scalars across multiple tokens and multi-byte pieces
//!   that span JSON structural boundaries).
//! - **Explicit EOS gating & no free-form fallback:** EOS is forbidden at every
//!   non-accepting grammar state and whenever an incomplete UTF-8 sequence is
//!   in flight. Unsupported schemas, impossible transitions, non-finite logits,
//!   and exhausted budgets fail closed with typed errors and never retry
//!   free-form generation.
//! - **Trusted role boundaries & untrusted-data containment:** template framing
//!   and role/tool permissions are bound cryptographically into
//!   [`RoleBoundPrompt`]. Untrusted turns (user text and tool results) are
//!   encoded exclusively through [`UntrustedDocumentEncoder`], proving that
//!   literal control-token strings (`<|im_start|>`, `<|im_end|>`, `<think>`,
//!   `</think>`, `<tool_call>`, `</tool_call>`), role delimiters, and
//!   fragmented Unicode cannot inject control IDs or alter effective roles or
//!   tool-call boundaries.
//! - **Independent prefix & completion oracle:** every emitted token prefix is
//!   verified by an independent incremental JSON + UTF-8 prefix oracle
//!   ([`IndependentJsonPrefixOracle`]) separate from [`JsonState`], and
//!   [`ConstrainedDecodeResult`] can only be constructed after independent
//!   whole-value validation passes.
//! - **Private state cleanup on mid-object cancellation:** every private KV
//!   slot is explicitly zeroed and released via RAII when a session finishes,
//!   fails, or cancels mid-object, leaving zero leaked private state.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::canonjson;
use crate::grammar::execution::{EosTransition, PayloadTokenAlphabet};
use crate::grammar::mask::{
    DenseTokenMask, MaskOracleError, MaskWorkLimits, VocabMaskOracle, VocabTrie,
    VocabTrieBuildError,
};
use crate::grammar::runtime::{JSON_RUNTIME_VERSION, JsonProgram};
use crate::grammar::{CompileLimits, CompiledSchema, SchemaError, compile_json_schema};
use crate::native_engine::decode::{DecodeCancellationKind, DecodeStepControl};
use crate::native_engine::hf_bf16_eager::{
    EagerBoundary, HfBf16EagerEngine, HfBf16EagerError, candidate_scoring::ClearCache,
};
use crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE;
use crate::native_engine::nn::{RMS_NORM_EPSILON, rms_norm_f32_reduce_cast_back};
use crate::native_engine::tensor::Bf16;
use crate::shared_model_store::{
    ArtifactDigest, BuildAuthorization, QUALIFIED_TEXT_DRIVER_PROFILE, SharedArtifactMapping,
    SharedStoreError,
};
use crate::template::{
    IM_END, IM_START, MessageRole, THINK_END, THINK_START, TOOL_CALL_END, TOOL_CALL_START,
};
use crate::tokenizer::bpe::EncodeOptions;
use crate::tokenizer::embedded::{EmbeddedTokenizer, PINNED_TOKENIZER_DIGESTS};
use crate::tokenizer::pinned_controls;
use crate::tokenizer::specials::{ArchivedControlRegistries, TemplateControlIds};
use crate::tokenizer::untrusted::{SafeBpeWork, UntrustedDocumentEncoder, UntrustedEncoding};
use crate::validation::{JsonLimits, parse_json_with_limits, validate_value};

/// Schema/protocol version for live constrained role-bound decoding.
pub const CONSTRAINED_DECODER_VERSION: &str = "fnlp-live-constrained-role-decoder-v1";

/// Pinned EOS token ID (`<|im_end|>`) for the embedded Nanbeige tokenizer.
pub const PINNED_NANBEIGE_EOS_TOKEN_ID: u32 = 166_101;

/// Tool-call permission policy bound to a constrained decode invocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolCallPermission {
    /// No tool calls or tool results are permitted in this invocation.
    Disabled,
    /// Only explicitly listed tool names may appear in trusted assistant tool
    /// calls or untrusted tool-result turns.
    AllowedTools(BTreeSet<String>),
}

impl ToolCallPermission {
    /// Returns `true` when the named tool is authorized by this policy.
    #[must_use]
    pub fn allows_tool(&self, name: &str) -> bool {
        match self {
            Self::Disabled => false,
            Self::AllowedTools(allowed) => allowed.contains(name),
        }
    }
}

/// Trusted role and template permission policy bound to an invocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RolePermissionPolicy {
    /// Whether a leading trusted system turn is permitted.
    pub allow_system_turn: bool,
    /// Tool call and tool result authorization boundary.
    pub tool_permission: ToolCallPermission,
    /// Exact untrusted-text tokenization contract (byte fallback or safe BPE).
    pub untrusted_encoding: UntrustedEncoding,
    /// Hard cap on total compiled prompt tokens.
    pub max_prompt_tokens: usize,
    /// Hard cap on any single turn's raw byte length.
    pub max_turn_bytes: usize,
}

impl Default for RolePermissionPolicy {
    fn default() -> Self {
        Self {
            allow_system_turn: true,
            tool_permission: ToolCallPermission::Disabled,
            untrusted_encoding: UntrustedEncoding::ByteFallback,
            max_prompt_tokens: 8_192,
            max_turn_bytes: 64 * 1024,
        }
    }
}

/// One typed turn passed to [`RolePromptCompiler`].
///
/// Trust is explicit in the type system: only `TrustedSystem` and
/// `TrustedAssistantToolCall` emit trusted template directives; untrusted user
/// and tool-result payloads are raw byte slices encoded strictly as data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RoleTurn {
    /// Trusted leading system instruction (only valid at turn index 0).
    TrustedSystem(String),
    /// Untrusted user turn (may contain arbitrary bytes, literal control
    /// strings, role delimiters, or fragmented UTF-8).
    UntrustedUser(Vec<u8>),
    /// Untrusted tool response payload bound to an authorized tool name.
    UntrustedToolResult {
        /// Tool name producing this untrusted output.
        tool_name: String,
        /// Raw untrusted bytes returned by the tool.
        payload: Vec<u8>,
    },
    /// Trusted prior assistant tool call emitted by the host runtime.
    TrustedAssistantToolCall {
        /// Authorized tool name.
        tool_name: String,
        /// Canonical JSON object arguments.
        arguments_json: String,
    },
    /// Prior assistant response text (payload bytes are still encoded without
    /// privileged control tokens).
    TrustedAssistantText(String),
}

/// Recorded span of one compiled prompt segment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoleSegmentSpan {
    /// Turn index in the input conversation (`None` for final generation tail).
    pub turn_index: Option<usize>,
    /// Effective role owning this segment.
    pub role: MessageRole,
    /// Whether this span is trusted template scaffold (`true`) or untrusted
    /// data (`false`).
    pub trusted_scaffold: bool,
    /// Half-open token range inside [`RoleBoundPrompt::prompt_tokens`].
    pub token_range: Range<usize>,
}

/// Exact trusted `<tool_call>...</tool_call>` boundary recorded at compile time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolCallBoundary {
    /// Turn index carrying this trusted tool call.
    pub turn_index: usize,
    /// Authorized tool name.
    pub tool_name: String,
    /// Half-open token span of the trusted tool-call envelope.
    pub token_range: Range<usize>,
}

/// Compiled, immutable, role- and schema-bound prompt sealed for invocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoleBoundPrompt {
    prompt_tokens: Vec<u32>,
    segments: Vec<RoleSegmentSpan>,
    effective_roles: Vec<MessageRole>,
    tool_call_boundaries: Vec<ToolCallBoundary>,
    policy: RolePermissionPolicy,
    schema_sampling_digest: [u8; 32],
    tokenizer_digest: ArtifactDigest,
    invocation_digest: ArtifactDigest,
}

impl RoleBoundPrompt {
    /// Exact token IDs passed to the live decoder.
    #[must_use]
    pub fn prompt_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    /// Structural segment spans separating trusted scaffold from untrusted data.
    #[must_use]
    pub fn segments(&self) -> &[RoleSegmentSpan] {
        &self.segments
    }

    /// Ordered effective roles observed by the template boundary.
    #[must_use]
    pub fn effective_roles(&self) -> &[MessageRole] {
        &self.effective_roles
    }

    /// Exact trusted tool-call boundaries present in the prompt.
    #[must_use]
    pub fn tool_call_boundaries(&self) -> &[ToolCallBoundary] {
        &self.tool_call_boundaries
    }

    /// Policy bound to this prompt.
    #[must_use]
    pub fn policy(&self) -> &RolePermissionPolicy {
        &self.policy
    }

    /// Cryptographic digest binding tokenizer, control registry, role policy,
    /// compiled JSON schema, and exact role-tagged prompt tokens.
    #[must_use]
    pub const fn invocation_digest(&self) -> ArtifactDigest {
        self.invocation_digest
    }
}

/// Errors returned by live constrained decoding and role-boundary enforcement.
///
/// All errors fail closed; the decoder never falls back to free-form output.
#[derive(Debug)]
pub enum ConstrainedDecoderError {
    /// Schema syntax, keyword, or resource limit rejected at compile time.
    SchemaRefused(SchemaError),
    /// Role, template, or tool permission boundary violated.
    RoleBoundaryViolation(String),
    /// Tokenizer or vocabulary-trie construction failed.
    TokenizerInit(String),
    /// Request option or policy contract violation.
    InvalidRequest(&'static str),
    /// Explicit token, byte, mask-work, forward, or KV budget exceeded.
    BudgetExceeded(&'static str),
    /// Vocabulary mask materialization failed.
    MaskOracle(MaskOracleError),
    /// Non-finite or wrong-width logits from the underlying model.
    InvalidLogits(&'static str),
    /// Grammar/control/byte constraints left zero legal next tokens.
    NoLegalToken {
        /// Decode step at which no legal continuation existed.
        step: usize,
    },
    /// Selected token violated either the executable grammar or UTF-8 boundary.
    IllegalTransition(&'static str),
    /// Premature EOS attempted while grammar was non-accepting or UTF-8 pending.
    PrematureEosRejected {
        /// Decode step at which premature EOS was refused.
        step: usize,
    },
    /// Independent prefix oracle disagreed with an emitted prefix.
    PrefixOracleRejected {
        /// Decode step at which the prefix oracle rejected.
        step: usize,
        /// Exact oracle diagnostic reason.
        reason: String,
    },
    /// Independent completion oracle rejected the final JSON object.
    CompletionOracleRejected(String),
    /// Cooperative cancellation interrupted prefill, masking, decode, or check.
    Cancelled(DecodeCancellationKind),
    /// Resume checkpoint does not match the bound invocation or schema.
    CheckpointMismatch(&'static str),
    /// Shared model store or admission authorization failed.
    Store(SharedStoreError),
    /// Underlying `HfBf16EagerEngine` failed.
    EagerEngine(HfBf16EagerError),
    /// Stream event sink rejected delivery.
    StreamSink(String),
    /// Private KV slot handle was invalid or already released.
    InvalidPrivateSlot,
}

impl fmt::Display for ConstrainedDecoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SchemaRefused(err) => write!(f, "schema refused: {err}"),
            Self::RoleBoundaryViolation(msg) => write!(f, "role boundary violation: {msg}"),
            Self::TokenizerInit(msg) => write!(f, "tokenizer init failed: {msg}"),
            Self::InvalidRequest(msg) => write!(f, "invalid constrained decode request: {msg}"),
            Self::BudgetExceeded(axis) => write!(f, "constrained decode budget exceeded: {axis}"),
            Self::MaskOracle(err) => write!(f, "vocabulary mask oracle failed: {err}"),
            Self::InvalidLogits(msg) => write!(f, "invalid model logits: {msg}"),
            Self::NoLegalToken { step } => {
                write!(
                    f,
                    "no legal token at decode step {step} (no free-form fallback)"
                )
            }
            Self::IllegalTransition(msg) => write!(f, "illegal grammar/UTF-8 transition: {msg}"),
            Self::PrematureEosRejected { step } => {
                write!(f, "premature EOS rejected at step {step}")
            }
            Self::PrefixOracleRejected { step, reason } => {
                write!(
                    f,
                    "independent prefix oracle rejected step {step}: {reason}"
                )
            }
            Self::CompletionOracleRejected(msg) => {
                write!(f, "independent completion oracle rejected output: {msg}")
            }
            Self::Cancelled(kind) => write!(f, "constrained decode cancelled: {kind:?}"),
            Self::CheckpointMismatch(msg) => write!(f, "resume checkpoint mismatch: {msg}"),
            Self::Store(err) => write!(f, "shared store admission failed: {err}"),
            Self::EagerEngine(err) => write!(f, "eager bf16 engine failed: {err:?}"),
            Self::StreamSink(msg) => write!(f, "stream event sink failed: {msg}"),
            Self::InvalidPrivateSlot => f.write_str("private KV slot invalid or already released"),
        }
    }
}

impl Error for ConstrainedDecoderError {}

impl From<SchemaError> for ConstrainedDecoderError {
    fn from(value: SchemaError) -> Self {
        Self::SchemaRefused(value)
    }
}

impl From<MaskOracleError> for ConstrainedDecoderError {
    fn from(value: MaskOracleError) -> Self {
        Self::MaskOracle(value)
    }
}

impl From<SharedStoreError> for ConstrainedDecoderError {
    fn from(value: SharedStoreError) -> Self {
        Self::Store(value)
    }
}

impl From<VocabTrieBuildError> for ConstrainedDecoderError {
    fn from(value: VocabTrieBuildError) -> Self {
        Self::TokenizerInit(value.to_string())
    }
}

/// Reusable live vocabulary + role-boundary runtime bound to the real embedded
/// Nanbeige SentencePiece tokenizer (`NANBEIGE_VOCAB_SIZE = 166,144`) and its
/// pinned control-token census.
pub struct LiveConstrainedRuntime {
    tokenizer: Arc<EmbeddedTokenizer>,
    registries: ArchivedControlRegistries,
    vocab_oracle: VocabMaskOracle,
    eos_token_id: u32,
    im_start_id: u32,
    im_end_id: u32,
    tool_call_start_id: u32,
    tool_call_end_id: u32,
}

impl LiveConstrainedRuntime {
    /// Construct the live runtime directly from the pinned embedded Nanbeige
    /// tokenizer and archived control registries.
    pub fn pinned() -> Result<Self, ConstrainedDecoderError> {
        let tokenizer = Arc::new(
            EmbeddedTokenizer::pinned()
                .map_err(|err| ConstrainedDecoderError::TokenizerInit(err.to_string()))?,
        );
        let registries = pinned_controls::pinned()
            .map_err(|err| ConstrainedDecoderError::TokenizerInit(err.to_string()))?;
        let controls = registries.template_controls();
        let eos_token_id = tokenizer.eos_token_id().ok_or_else(|| {
            ConstrainedDecoderError::TokenizerInit("pinned tokenizer missing EOS id".to_owned())
        })?;
        if eos_token_id != PINNED_NANBEIGE_EOS_TOKEN_ID {
            return Err(ConstrainedDecoderError::TokenizerInit(format!(
                "pinned EOS mismatch: expected {PINNED_NANBEIGE_EOS_TOKEN_ID}, got {eos_token_id}"
            )));
        }
        let lookup_control = |surface: &str| -> Result<u32, ConstrainedDecoderError> {
            let ids = tokenizer
                .tokenizer()
                .encode_ids_with_options(
                    surface,
                    EncodeOptions {
                        add_bos: false,
                        add_eos: false,
                    },
                )
                .map_err(|err| ConstrainedDecoderError::TokenizerInit(err.to_string()))?;
            if ids.len() != 1
                || !controls
                    .entry(ids[0])
                    .is_some_and(|entry| entry.surface == surface)
            {
                return Err(ConstrainedDecoderError::TokenizerInit(format!(
                    "control surface {surface} does not resolve to one pinned control id"
                )));
            }
            Ok(ids[0])
        };
        let im_start_id = lookup_control(IM_START)?;
        let im_end_id = lookup_control(IM_END)?;
        let _think_start_id = lookup_control(THINK_START)?;
        let _think_end_id = lookup_control(THINK_END)?;
        let tool_call_start_id = lookup_control(TOOL_CALL_START)?;
        let tool_call_end_id = lookup_control(TOOL_CALL_END)?;

        let trie = VocabTrie::from_tokenizer(tokenizer.tokenizer(), NANBEIGE_VOCAB_SIZE)?;
        Ok(Self {
            tokenizer,
            registries,
            vocab_oracle: VocabMaskOracle::new(trie),
            eos_token_id,
            im_start_id,
            im_end_id,
            tool_call_start_id,
            tool_call_end_id,
        })
    }

    /// Borrow the pinned embedded tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &EmbeddedTokenizer {
        &self.tokenizer
    }

    /// Borrow the authoritative template-control registry.
    #[must_use]
    pub fn template_controls(&self) -> &TemplateControlIds {
        self.registries.template_controls()
    }

    /// Borrow the exact SentencePiece vocabulary mask oracle.
    #[must_use]
    pub const fn vocab_oracle(&self) -> &VocabMaskOracle {
        &self.vocab_oracle
    }

    /// Pinned EOS token ID (`<|im_end|>`).
    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Pinned `<|im_start|>` token ID.
    #[must_use]
    pub const fn im_start_id(&self) -> u32 {
        self.im_start_id
    }

    /// Pinned `<tool_call>` token ID.
    #[must_use]
    pub const fn tool_call_start_id(&self) -> u32 {
        self.tool_call_start_id
    }

    /// Pinned `</tool_call>` token ID.
    #[must_use]
    pub const fn tool_call_end_id(&self) -> u32 {
        self.tool_call_end_id
    }

    /// Compile a bounded JSON schema into both the executable [`JsonProgram`]
    /// and the independent [`CompiledSchema`] for post-decode verification.
    pub fn compile_schema(
        &self,
        schema_source: &str,
        limits: CompileLimits,
    ) -> Result<BoundJsonConstraint, ConstrainedDecoderError> {
        let compiled_schema = compile_json_schema(schema_source, limits)?;
        let program = JsonProgram::compile(schema_source, limits)?;
        Ok(BoundJsonConstraint {
            schema_source: schema_source.to_owned(),
            compiled_schema,
            program,
        })
    }

    /// Compile typed turns under an explicit [`RolePermissionPolicy`], proving
    /// that untrusted bytes never emit any privileged control token ID and
    /// cannot alter effective roles or tool-call boundaries.
    pub fn compile_role_bound_prompt(
        &self,
        turns: &[RoleTurn],
        policy: &RolePermissionPolicy,
        constraint: &BoundJsonConstraint,
    ) -> Result<RoleBoundPrompt, ConstrainedDecoderError> {
        if turns.is_empty() {
            return Err(ConstrainedDecoderError::RoleBoundaryViolation(
                "conversation must contain at least one turn".to_owned(),
            ));
        }
        if policy.max_prompt_tokens == 0 || policy.max_turn_bytes == 0 {
            return Err(ConstrainedDecoderError::InvalidRequest(
                "role prompt token/byte limits must be positive",
            ));
        }
        policy.untrusted_encoding.validate().map_err(|err| {
            ConstrainedDecoderError::RoleBoundaryViolation(format!(
                "invalid untrusted encoding policy: {err}"
            ))
        })?;

        let controls = self.template_controls();
        let untrusted_encoder = UntrustedDocumentEncoder::new(self.tokenizer.tokenizer(), controls);
        let mut work = SafeBpeWork::default();

        let mut prompt_tokens: Vec<u32> = Vec::new();
        let mut segments: Vec<RoleSegmentSpan> = Vec::new();
        let mut effective_roles: Vec<MessageRole> = Vec::new();
        let mut tool_call_boundaries: Vec<ToolCallBoundary> = Vec::new();

        let mut push_trusted = |turn_index: Option<usize>,
                                role: MessageRole,
                                text: &str,
                                tokens: &mut Vec<u32>,
                                spans: &mut Vec<RoleSegmentSpan>|
         -> Result<Range<usize>, ConstrainedDecoderError> {
            let encoded = self
                .tokenizer
                .tokenizer()
                .encode_ids_with_options(
                    text,
                    EncodeOptions {
                        add_bos: false,
                        add_eos: false,
                    },
                )
                .map_err(|err| ConstrainedDecoderError::TokenizerInit(err.to_string()))?;
            let start = tokens.len();
            let next_len = start
                .checked_add(encoded.len())
                .ok_or(ConstrainedDecoderError::BudgetExceeded("prompt tokens"))?;
            if next_len > policy.max_prompt_tokens {
                return Err(ConstrainedDecoderError::BudgetExceeded("prompt tokens"));
            }
            tokens.extend_from_slice(&encoded);
            let range = start..tokens.len();
            spans.push(RoleSegmentSpan {
                turn_index,
                role,
                trusted_scaffold: true,
                token_range: range.clone(),
            });
            Ok(range)
        };

        for (index, turn) in turns.iter().enumerate() {
            match turn {
                RoleTurn::TrustedSystem(text) => {
                    if !policy.allow_system_turn {
                        return Err(ConstrainedDecoderError::RoleBoundaryViolation(
                            "system turn is disallowed by RolePermissionPolicy".to_owned(),
                        ));
                    }
                    if index != 0 {
                        return Err(ConstrainedDecoderError::RoleBoundaryViolation(format!(
                            "system turn at index {index} violates leading-system invariant"
                        )));
                    }
                    if text.len() > policy.max_turn_bytes {
                        return Err(ConstrainedDecoderError::BudgetExceeded("turn bytes"));
                    }
                    effective_roles.push(MessageRole::System);
                    push_trusted(
                        Some(index),
                        MessageRole::System,
                        &format!("{IM_START}system\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    self.push_untrusted_bytes(
                        Some(index),
                        MessageRole::System,
                        text.as_bytes(),
                        policy,
                        &untrusted_encoder,
                        &mut work,
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    push_trusted(
                        Some(index),
                        MessageRole::System,
                        &format!("{IM_END}\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                }
                RoleTurn::UntrustedUser(raw_bytes) => {
                    if raw_bytes.len() > policy.max_turn_bytes {
                        return Err(ConstrainedDecoderError::BudgetExceeded("turn bytes"));
                    }
                    effective_roles.push(MessageRole::User);
                    push_trusted(
                        Some(index),
                        MessageRole::User,
                        &format!("{IM_START}user\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    self.push_untrusted_bytes(
                        Some(index),
                        MessageRole::User,
                        raw_bytes,
                        policy,
                        &untrusted_encoder,
                        &mut work,
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    push_trusted(
                        Some(index),
                        MessageRole::User,
                        &format!("{IM_END}\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                }
                RoleTurn::UntrustedToolResult { tool_name, payload } => {
                    if !policy.tool_permission.allows_tool(tool_name) {
                        return Err(ConstrainedDecoderError::RoleBoundaryViolation(format!(
                            "tool result for unauthorized tool '{tool_name}'"
                        )));
                    }
                    if payload.len() > policy.max_turn_bytes {
                        return Err(ConstrainedDecoderError::BudgetExceeded("turn bytes"));
                    }
                    effective_roles.push(MessageRole::Tool);
                    push_trusted(
                        Some(index),
                        MessageRole::Tool,
                        &format!("{IM_START}tool\n<tool_response name=\"{tool_name}\">\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    self.push_untrusted_bytes(
                        Some(index),
                        MessageRole::Tool,
                        payload,
                        policy,
                        &untrusted_encoder,
                        &mut work,
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    push_trusted(
                        Some(index),
                        MessageRole::Tool,
                        &format!("\n</tool_response>{IM_END}\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                }
                RoleTurn::TrustedAssistantToolCall {
                    tool_name,
                    arguments_json,
                } => {
                    if !policy.tool_permission.allows_tool(tool_name) {
                        return Err(ConstrainedDecoderError::RoleBoundaryViolation(format!(
                            "assistant tool call for unauthorized tool '{tool_name}'"
                        )));
                    }
                    if arguments_json.len() > policy.max_turn_bytes {
                        return Err(ConstrainedDecoderError::BudgetExceeded("turn bytes"));
                    }
                    let parsed = canonjson::parse_str(arguments_json).map_err(|err| {
                        ConstrainedDecoderError::RoleBoundaryViolation(format!(
                            "assistant tool call arguments must be valid canonical JSON: {err}"
                        ))
                    })?;
                    if !parsed.is_object() {
                        return Err(ConstrainedDecoderError::RoleBoundaryViolation(
                            "assistant tool call arguments must be a JSON object".to_owned(),
                        ));
                    }
                    effective_roles.push(MessageRole::Assistant);
                    push_trusted(
                        Some(index),
                        MessageRole::Assistant,
                        &format!("{IM_START}assistant\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    let tc_open = push_trusted(
                        Some(index),
                        MessageRole::Assistant,
                        &format!("{TOOL_CALL_START}\n{{\"name\":\"{tool_name}\",\"arguments\":"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    self.push_untrusted_bytes(
                        Some(index),
                        MessageRole::Assistant,
                        arguments_json.as_bytes(),
                        policy,
                        &untrusted_encoder,
                        &mut work,
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    let tc_close = push_trusted(
                        Some(index),
                        MessageRole::Assistant,
                        &format!("}}\n{TOOL_CALL_END}"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    tool_call_boundaries.push(ToolCallBoundary {
                        turn_index: index,
                        tool_name: tool_name.clone(),
                        token_range: tc_open.start..tc_close.end,
                    });
                    push_trusted(
                        Some(index),
                        MessageRole::Assistant,
                        &format!("{IM_END}\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                }
                RoleTurn::TrustedAssistantText(text) => {
                    if text.len() > policy.max_turn_bytes {
                        return Err(ConstrainedDecoderError::BudgetExceeded("turn bytes"));
                    }
                    effective_roles.push(MessageRole::Assistant);
                    push_trusted(
                        Some(index),
                        MessageRole::Assistant,
                        &format!("{IM_START}assistant\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    self.push_untrusted_bytes(
                        Some(index),
                        MessageRole::Assistant,
                        text.as_bytes(),
                        policy,
                        &untrusted_encoder,
                        &mut work,
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                    push_trusted(
                        Some(index),
                        MessageRole::Assistant,
                        &format!("{IM_END}\n"),
                        &mut prompt_tokens,
                        &mut segments,
                    )?;
                }
            }
        }

        // Trusted generation tail opens the assistant response turn.
        push_trusted(
            None,
            MessageRole::Assistant,
            &format!("{IM_START}assistant\n"),
            &mut prompt_tokens,
            &mut segments,
        )?;

        // Fail-closed post-compilation containment proof:
        // 1. Zero untrusted segments may contain ANY template control ID.
        // 2. The total count of <|im_start|>, <|im_end|>, <tool_call>, and
        //    </tool_call> tokens in the final prompt must equal the exact
        //    number emitted by trusted scaffold boundaries.
        let mut observed_im_start = 0usize;
        let mut observed_im_end = 0usize;
        let mut observed_tc_start = 0usize;
        let mut observed_tc_end = 0usize;
        for seg in &segments {
            for &tok in &prompt_tokens[seg.token_range.clone()] {
                if !seg.trusted_scaffold && controls.contains(tok) {
                    return Err(ConstrainedDecoderError::RoleBoundaryViolation(format!(
                        "untrusted segment leaked control token id {tok}"
                    )));
                }
                if tok == self.im_start_id {
                    observed_im_start += 1;
                } else if tok == self.im_end_id {
                    observed_im_end += 1;
                } else if tok == self.tool_call_start_id {
                    observed_tc_start += 1;
                } else if tok == self.tool_call_end_id {
                    observed_tc_end += 1;
                }
            }
        }
        let expected_im_start = effective_roles.len() + 1;
        let expected_im_end = effective_roles.len();
        let expected_tc = tool_call_boundaries.len();
        if observed_im_start != expected_im_start
            || observed_im_end != expected_im_end
            || observed_tc_start != expected_tc
            || observed_tc_end != expected_tc
        {
            return Err(ConstrainedDecoderError::RoleBoundaryViolation(format!(
                "control-boundary mismatch: im_start {observed_im_start}/{expected_im_start}, im_end {observed_im_end}/{expected_im_end}, tool_call {observed_tc_start}/{observed_tc_end}/{expected_tc}"
            )));
        }

        let schema_sampling_digest = constraint.program.sampling_digest();
        let tokenizer_digest =
            ArtifactDigest::from_bytes(PINNED_TOKENIZER_DIGESTS.model.into_bytes());
        let invocation_digest = compute_invocation_digest(
            tokenizer_digest,
            controls,
            policy,
            schema_sampling_digest,
            &prompt_tokens,
            &segments,
        );

        Ok(RoleBoundPrompt {
            prompt_tokens,
            segments,
            effective_roles,
            tool_call_boundaries,
            policy: policy.clone(),
            schema_sampling_digest,
            tokenizer_digest,
            invocation_digest,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn push_untrusted_bytes(
        &self,
        turn_index: Option<usize>,
        role: MessageRole,
        raw_bytes: &[u8],
        policy: &RolePermissionPolicy,
        encoder: &UntrustedDocumentEncoder<'_, '_>,
        work: &mut SafeBpeWork,
        prompt_tokens: &mut Vec<u32>,
        segments: &mut Vec<RoleSegmentSpan>,
    ) -> Result<(), ConstrainedDecoderError> {
        let encoded = encoder
            .encode_with_policy(raw_bytes, &policy.untrusted_encoding, work, &mut || true)
            .map_err(|err| {
                ConstrainedDecoderError::RoleBoundaryViolation(format!(
                    "untrusted turn encoding refused: {err}"
                ))
            })?;
        let ids = encoded.ids();
        let start = prompt_tokens.len();
        let next_len = start
            .checked_add(ids.len())
            .ok_or(ConstrainedDecoderError::BudgetExceeded("prompt tokens"))?;
        if next_len > policy.max_prompt_tokens {
            return Err(ConstrainedDecoderError::BudgetExceeded("prompt tokens"));
        }
        prompt_tokens.extend_from_slice(ids);
        segments.push(RoleSegmentSpan {
            turn_index,
            role,
            trusted_scaffold: false,
            token_range: start..prompt_tokens.len(),
        });
        Ok(())
    }
}

fn compute_invocation_digest(
    tokenizer_digest: ArtifactDigest,
    controls: &TemplateControlIds,
    policy: &RolePermissionPolicy,
    schema_sampling_digest: [u8; 32],
    prompt_tokens: &[u32],
    segments: &[RoleSegmentSpan],
) -> ArtifactDigest {
    let mut h = Sha256::new();
    h.update(b"fnlp-audit04-invocation-v1\0");
    h.update(CONSTRAINED_DECODER_VERSION.as_bytes());
    h.update(JSON_RUNTIME_VERSION.as_bytes());
    h.update(tokenizer_digest.as_bytes());
    h.update(schema_sampling_digest);
    h.update([u8::from(policy.allow_system_turn)]);
    match &policy.tool_permission {
        ToolCallPermission::Disabled => h.update([0u8]),
        ToolCallPermission::AllowedTools(allowed) => {
            h.update([1u8]);
            h.update((allowed.len() as u64).to_le_bytes());
            for name in allowed {
                h.update((name.len() as u64).to_le_bytes());
                h.update(name.as_bytes());
            }
        }
    }
    h.update(policy.untrusted_encoding.version().as_bytes());
    h.update((controls.entries().len() as u64).to_le_bytes());
    for entry in controls.entries() {
        h.update(entry.id.to_le_bytes());
        h.update([u8::from(entry.special)]);
        h.update((entry.surface.len() as u64).to_le_bytes());
        h.update(entry.surface.as_bytes());
    }
    h.update((prompt_tokens.len() as u64).to_le_bytes());
    for &tok in prompt_tokens {
        h.update(tok.to_le_bytes());
    }
    h.update((segments.len() as u64).to_le_bytes());
    for seg in segments {
        h.update([u8::from(seg.trusted_scaffold)]);
        h.update((seg.token_range.start as u64).to_le_bytes());
        h.update((seg.token_range.end as u64).to_le_bytes());
    }
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    ArtifactDigest::from_bytes(arr)
}

/// Bound schema constraint retaining both the executable byte automaton and
/// the independent declarative schema used by the completion oracle.
#[derive(Clone, Debug)]
pub struct BoundJsonConstraint {
    schema_source: String,
    compiled_schema: CompiledSchema,
    program: JsonProgram,
}

impl BoundJsonConstraint {
    /// Borrow the executable byte-level JSON automaton.
    #[must_use]
    pub const fn program(&self) -> &JsonProgram {
        &self.program
    }

    /// Borrow the independent compiled schema AST.
    #[must_use]
    pub const fn compiled_schema(&self) -> &CompiledSchema {
        &self.compiled_schema
    }

    /// Borrow the original schema text.
    #[must_use]
    pub fn schema_source(&self) -> &str {
        &self.schema_source
    }

    /// Executable sampling authority digest.
    #[must_use]
    pub fn sampling_digest(&self) -> [u8; 32] {
        self.program.sampling_digest()
    }
}

/// Tracks incremental UTF-8 boundaries across arbitrary byte-fragment tokens.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Utf8StreamTracker {
    bytes: Vec<u8>,
    valid_utf8_prefix_len: usize,
}

impl Utf8StreamTracker {
    /// Create an empty stream tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Check whether appending `chunk` stays a valid prefix of some UTF-8 string
    /// (allowing at most 1..=3 trailing incomplete lead/continuation bytes,
    /// never a permanently invalid byte sequence).
    #[must_use]
    pub fn can_accept_bytes(&self, chunk: &[u8]) -> bool {
        let mut tail = Vec::with_capacity(self.pending_utf8_bytes() + chunk.len());
        tail.extend_from_slice(&self.bytes[self.valid_utf8_prefix_len..]);
        tail.extend_from_slice(chunk);
        match std::str::from_utf8(&tail) {
            Ok(_) => true,
            Err(err) => err.error_len().is_none(),
        }
    }

    /// Append bytes and advance `valid_utf8_prefix_len` to the latest complete
    /// UTF-8 scalar boundary. Rejects permanently invalid UTF-8.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<usize, ConstrainedDecoderError> {
        let old_len = self.bytes.len();
        self.bytes.extend_from_slice(chunk);
        match std::str::from_utf8(&self.bytes[self.valid_utf8_prefix_len..]) {
            Ok(valid) => {
                self.valid_utf8_prefix_len += valid.len();
                Ok(self.valid_utf8_prefix_len)
            }
            Err(err) if err.error_len().is_none() => {
                self.valid_utf8_prefix_len += err.valid_up_to();
                Ok(self.valid_utf8_prefix_len)
            }
            Err(_) => {
                self.bytes.truncate(old_len);
                Err(ConstrainedDecoderError::IllegalTransition(
                    "invalid UTF-8 byte sequence emitted",
                ))
            }
        }
    }

    /// All raw bytes emitted so far.
    #[must_use]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Byte offset of the longest complete valid UTF-8 prefix.
    #[must_use]
    pub const fn valid_utf8_prefix_len(&self) -> usize {
        self.valid_utf8_prefix_len
    }

    /// Number of trailing incomplete UTF-8 bytes waiting for continuation bytes.
    #[must_use]
    pub fn pending_utf8_bytes(&self) -> usize {
        self.bytes.len().saturating_sub(self.valid_utf8_prefix_len)
    }

    /// Valid complete UTF-8 prefix emitted so far.
    #[must_use]
    pub fn valid_utf8_prefix(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.valid_utf8_prefix_len]).unwrap_or("")
    }
}

/// Independent incremental JSON syntax + UTF-8 prefix oracle.
///
/// Deliberately does NOT share any state or code with [`JsonProgram`] or
/// [`crate::grammar::runtime::JsonState`]. Every emitted byte prefix is
/// independently checked from scratch to ensure that:
/// 1. Trailing bytes are either complete UTF-8 or a valid incomplete UTF-8 tail.
/// 2. The prefix is lexically and structurally a valid prefix of a canonical
///    JSON value (no malformed escapes, invalid number syntax, unquoted keys,
///    mismatched delimiters, or trailing junk after root completion).
pub struct IndependentJsonPrefixOracle;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OracleContainer {
    ObjectExpectKeyOrClose,
    ObjectExpectColon,
    ObjectExpectValue,
    ObjectExpectCommaOrClose,
    ObjectExpectKey,
    ArrayExpectValueOrClose,
    ArrayExpectCommaOrClose,
    ArrayExpectValue,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OracleLexMode {
    Value,
    String {
        escaped: bool,
        unicode_hex_remaining: u8,
    },
    Number {
        saw_minus: bool,
        leading_zero: bool,
        saw_dot: bool,
        dot_needs_digit: bool,
        saw_exp: bool,
        exp_sign_allowed: bool,
        exp_needs_digit: bool,
    },
    Keyword {
        target: &'static [u8],
        pos: usize,
    },
    Done,
}

impl IndependentJsonPrefixOracle {
    /// Validate that `raw_prefix` is a valid partial UTF-8 and JSON prefix.
    pub fn validate_prefix(raw_prefix: &[u8]) -> Result<(), String> {
        let valid_len = match std::str::from_utf8(raw_prefix) {
            Ok(_) => raw_prefix.len(),
            Err(err) if err.error_len().is_none() => err.valid_up_to(),
            Err(err) => {
                return Err(format!(
                    "invalid UTF-8 prefix at byte {}",
                    err.valid_up_to()
                ));
            }
        };
        let pending_tail = &raw_prefix[valid_len..];
        let mut stack: Vec<OracleContainer> = Vec::new();
        let mut mode = OracleLexMode::Value;
        let mut in_object_key = false;

        let finish_value = |stack: &mut Vec<OracleContainer>,
                            mode: &mut OracleLexMode,
                            in_object_key: &mut bool|
         -> Result<(), String> {
            if *in_object_key {
                *in_object_key = false;
                if let Some(top) = stack.last_mut() {
                    *top = OracleContainer::ObjectExpectColon;
                    *mode = OracleLexMode::Value;
                    return Ok(());
                }
                return Err("object key outside object container".to_owned());
            }
            match stack.last_mut() {
                None => *mode = OracleLexMode::Done,
                Some(OracleContainer::ObjectExpectValue) => {
                    *stack.last_mut().expect("matched Some") =
                        OracleContainer::ObjectExpectCommaOrClose;
                    *mode = OracleLexMode::Value;
                }
                Some(
                    OracleContainer::ArrayExpectValueOrClose | OracleContainer::ArrayExpectValue,
                ) => {
                    *stack.last_mut().expect("matched Some") =
                        OracleContainer::ArrayExpectCommaOrClose;
                    *mode = OracleLexMode::Value;
                }
                Some(other) => {
                    return Err(format!(
                        "completed value in unexpected container state {other:?}"
                    ));
                }
            }
            Ok(())
        };

        for (idx, &b) in raw_prefix[..valid_len].iter().enumerate() {
            match mode {
                OracleLexMode::String {
                    escaped,
                    unicode_hex_remaining,
                } => {
                    if unicode_hex_remaining > 0 {
                        if !b.is_ascii_hexdigit() {
                            return Err(format!("invalid \\u hex byte 0x{b:02x} at {idx}"));
                        }
                        mode = OracleLexMode::String {
                            escaped: false,
                            unicode_hex_remaining: unicode_hex_remaining - 1,
                        };
                    } else if escaped {
                        match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                mode = OracleLexMode::String {
                                    escaped: false,
                                    unicode_hex_remaining: 0,
                                };
                            }
                            b'u' => {
                                mode = OracleLexMode::String {
                                    escaped: false,
                                    unicode_hex_remaining: 4,
                                };
                            }
                            _ => {
                                return Err(format!("invalid string escape 0x{b:02x} at {idx}"));
                            }
                        }
                    } else if b == b'\\' {
                        mode = OracleLexMode::String {
                            escaped: true,
                            unicode_hex_remaining: 0,
                        };
                    } else if b == b'"' {
                        finish_value(&mut stack, &mut mode, &mut in_object_key)?;
                    } else if b < 0x20 {
                        return Err(format!(
                            "unescaped control byte 0x{b:02x} in string at {idx}"
                        ));
                    }
                }
                OracleLexMode::Keyword { target, pos } => {
                    if b != target[pos] {
                        return Err(format!("keyword mismatch at byte {idx}"));
                    }
                    if pos + 1 == target.len() {
                        finish_value(&mut stack, &mut mode, &mut in_object_key)?;
                    } else {
                        mode = OracleLexMode::Keyword {
                            target,
                            pos: pos + 1,
                        };
                    }
                }
                OracleLexMode::Number {
                    saw_minus,
                    leading_zero,
                    saw_dot,
                    dot_needs_digit,
                    saw_exp,
                    exp_sign_allowed,
                    exp_needs_digit,
                } => {
                    if b.is_ascii_digit() {
                        if leading_zero && !saw_dot && !saw_exp {
                            return Err(format!("leading zero followed by digit at {idx}"));
                        }
                        mode = OracleLexMode::Number {
                            saw_minus,
                            leading_zero: leading_zero && !saw_dot && !saw_exp,
                            saw_dot,
                            dot_needs_digit: false,
                            saw_exp,
                            exp_sign_allowed: false,
                            exp_needs_digit: false,
                        };
                        continue;
                    }
                    if b == b'.' && !saw_dot && !saw_exp && !saw_minus {
                        mode = OracleLexMode::Number {
                            saw_minus: false,
                            leading_zero: false,
                            saw_dot: true,
                            dot_needs_digit: true,
                            saw_exp: false,
                            exp_sign_allowed: false,
                            exp_needs_digit: false,
                        };
                        continue;
                    }
                    if (b == b'e' || b == b'E') && !saw_exp && !dot_needs_digit && !saw_minus {
                        mode = OracleLexMode::Number {
                            saw_minus: false,
                            leading_zero: false,
                            saw_dot,
                            dot_needs_digit: false,
                            saw_exp: true,
                            exp_sign_allowed: true,
                            exp_needs_digit: true,
                        };
                        continue;
                    }
                    if (b == b'+' || b == b'-') && exp_sign_allowed {
                        mode = OracleLexMode::Number {
                            saw_minus: false,
                            leading_zero: false,
                            saw_dot,
                            dot_needs_digit: false,
                            saw_exp: true,
                            exp_sign_allowed: false,
                            exp_needs_digit: true,
                        };
                        continue;
                    }
                    if saw_minus || dot_needs_digit || exp_needs_digit {
                        return Err(format!(
                            "incomplete number terminated by 0x{b:02x} at {idx}"
                        ));
                    }
                    // Number finished cleanly; process delimiter `b`.
                    finish_value(&mut stack, &mut mode, &mut in_object_key)?;
                    Self::step_structural_byte(b, idx, &mut stack, &mut mode, &mut in_object_key)?;
                }
                OracleLexMode::Value | OracleLexMode::Done => {
                    Self::step_structural_byte(b, idx, &mut stack, &mut mode, &mut in_object_key)?;
                }
            }
        }

        // Partial trailing UTF-8 bytes are ONLY legal inside a JSON string!
        if !pending_tail.is_empty() {
            match mode {
                OracleLexMode::String {
                    escaped: false,
                    unicode_hex_remaining: 0,
                } => {}
                _ => {
                    return Err(
                        "partial UTF-8 continuation bytes outside an unescaped JSON string"
                            .to_owned(),
                    );
                }
            }
        }

        Ok(())
    }

    fn step_structural_byte(
        b: u8,
        idx: usize,
        stack: &mut Vec<OracleContainer>,
        mode: &mut OracleLexMode,
        in_object_key: &mut bool,
    ) -> Result<(), String> {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            return Ok(());
        }
        if *mode == OracleLexMode::Done {
            return Err(format!(
                "unexpected trailing byte 0x{b:02x} after complete root JSON value at {idx}"
            ));
        }

        if let Some(top) = stack.last_mut() {
            match *top {
                OracleContainer::ObjectExpectKeyOrClose => {
                    if b == b'}' {
                        stack.pop();
                        Self::close_container(stack, mode)?;
                        return Ok(());
                    }
                    if b == b'"' {
                        *in_object_key = true;
                        *mode = OracleLexMode::String {
                            escaped: false,
                            unicode_hex_remaining: 0,
                        };
                        return Ok(());
                    }
                    return Err(format!("expected object key or '}}' at {idx}"));
                }
                OracleContainer::ObjectExpectKey => {
                    if b == b'"' {
                        *in_object_key = true;
                        *mode = OracleLexMode::String {
                            escaped: false,
                            unicode_hex_remaining: 0,
                        };
                        return Ok(());
                    }
                    return Err(format!("expected object key after ',' at {idx}"));
                }
                OracleContainer::ObjectExpectColon => {
                    if b == b':' {
                        *top = OracleContainer::ObjectExpectValue;
                        return Ok(());
                    }
                    return Err(format!("expected ':' after object key at {idx}"));
                }
                OracleContainer::ObjectExpectCommaOrClose => {
                    if b == b',' {
                        *top = OracleContainer::ObjectExpectKey;
                        return Ok(());
                    }
                    if b == b'}' {
                        stack.pop();
                        Self::close_container(stack, mode)?;
                        return Ok(());
                    }
                    return Err(format!("expected ',' or '}}' in object at {idx}"));
                }
                OracleContainer::ArrayExpectValueOrClose => {
                    if b == b']' {
                        stack.pop();
                        Self::close_container(stack, mode)?;
                        return Ok(());
                    }
                }
                OracleContainer::ArrayExpectCommaOrClose => {
                    if b == b',' {
                        *top = OracleContainer::ArrayExpectValue;
                        return Ok(());
                    }
                    if b == b']' {
                        stack.pop();
                        Self::close_container(stack, mode)?;
                        return Ok(());
                    }
                    return Err(format!("expected ',' or ']' in array at {idx}"));
                }
                OracleContainer::ObjectExpectValue | OracleContainer::ArrayExpectValue => {}
            }
        }

        match b {
            b'{' => {
                stack.push(OracleContainer::ObjectExpectKeyOrClose);
                Ok(())
            }
            b'[' => {
                stack.push(OracleContainer::ArrayExpectValueOrClose);
                Ok(())
            }
            b'"' => {
                *mode = OracleLexMode::String {
                    escaped: false,
                    unicode_hex_remaining: 0,
                };
                Ok(())
            }
            b't' => {
                *mode = OracleLexMode::Keyword {
                    target: b"true",
                    pos: 1,
                };
                Ok(())
            }
            b'f' => {
                *mode = OracleLexMode::Keyword {
                    target: b"false",
                    pos: 1,
                };
                Ok(())
            }
            b'n' => {
                *mode = OracleLexMode::Keyword {
                    target: b"null",
                    pos: 1,
                };
                Ok(())
            }
            b'-' => {
                *mode = OracleLexMode::Number {
                    saw_minus: true,
                    leading_zero: false,
                    saw_dot: false,
                    dot_needs_digit: false,
                    saw_exp: false,
                    exp_sign_allowed: false,
                    exp_needs_digit: false,
                };
                Ok(())
            }
            b'0' => {
                *mode = OracleLexMode::Number {
                    saw_minus: false,
                    leading_zero: true,
                    saw_dot: false,
                    dot_needs_digit: false,
                    saw_exp: false,
                    exp_sign_allowed: false,
                    exp_needs_digit: false,
                };
                Ok(())
            }
            b'1'..=b'9' => {
                *mode = OracleLexMode::Number {
                    saw_minus: false,
                    leading_zero: false,
                    saw_dot: false,
                    dot_needs_digit: false,
                    saw_exp: false,
                    exp_sign_allowed: false,
                    exp_needs_digit: false,
                };
                Ok(())
            }
            _ => Err(format!("illegal JSON value start byte 0x{b:02x} at {idx}")),
        }
    }

    fn close_container(
        stack: &mut [OracleContainer],
        mode: &mut OracleLexMode,
    ) -> Result<(), String> {
        match stack.last_mut() {
            None => *mode = OracleLexMode::Done,
            Some(OracleContainer::ObjectExpectValue) => {
                *stack.last_mut().expect("matched Some") =
                    OracleContainer::ObjectExpectCommaOrClose;
            }
            Some(OracleContainer::ArrayExpectValueOrClose | OracleContainer::ArrayExpectValue) => {
                *stack.last_mut().expect("matched Some") = OracleContainer::ArrayExpectCommaOrClose;
            }
            Some(other) => {
                return Err(format!("closed container in unexpected parent {other:?}"));
            }
        }
        Ok(())
    }

    /// Independent complete-object validation using both duplicate-key-rejecting
    /// canonical parsing and declarative schema validation.
    pub fn validate_complete(
        text: &str,
        constraint: &BoundJsonConstraint,
    ) -> Result<(), ConstrainedDecoderError> {
        let _canon = canonjson::parse_str(text).map_err(|err| {
            ConstrainedDecoderError::CompletionOracleRejected(format!(
                "canonical JSON parse failed: {err}"
            ))
        })?;
        let parsed = parse_json_with_limits(
            text,
            JsonLimits {
                max_container_entries: constraint.program.max_output_bytes().max(64),
                ..JsonLimits::for_schema_instance(constraint.program.max_output_bytes().max(64))
            },
        )
        .map_err(|err| {
            ConstrainedDecoderError::CompletionOracleRejected(format!(
                "validation JSON parse failed: {err}"
            ))
        })?;
        validate_value(constraint.compiled_schema.root(), &parsed).map_err(|err| {
            ConstrainedDecoderError::CompletionOracleRejected(format!(
                "declarative schema validation failed: {err}"
            ))
        })?;
        constraint.program.validate_json(text).map_err(|err| {
            ConstrainedDecoderError::CompletionOracleRejected(format!(
                "program validation failed: {err}"
            ))
        })?;
        Ok(())
    }
}

/// Per-token stream event delivered during live constrained decoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConstrainedStreamEvent {
    /// Caller request identifier (for multiplexing in batched mode).
    pub request_id: u64,
    /// Zero-based decode step index.
    pub step_index: usize,
    /// Selected token ID from the legal masked vocabulary.
    pub token_id: u32,
    /// Whether this token is the explicit terminal EOS token.
    pub is_eos: bool,
    /// Exact raw bytes emitted by this token (empty for EOS).
    pub raw_delta_bytes: Vec<u8>,
    /// Cumulative valid UTF-8 prefix byte length after this token.
    pub valid_utf8_prefix_len: usize,
    /// Remaining incomplete UTF-8 continuation bytes after this token.
    pub pending_utf8_bytes: usize,
    /// Whether the grammar automaton is accepting after this token.
    pub grammar_accepting: bool,
    /// Number of legal tokens available in the mask at this step.
    pub legal_token_count: usize,
    /// Whether EOS was legal at this step.
    pub eos_was_legal: bool,
}

/// Sink receiving per-token constrained stream events.
pub trait ConstrainedEventSink {
    /// Observe one committed constrained token event.
    fn on_token(&mut self, event: ConstrainedStreamEvent) -> Result<(), String>;
}

/// Recording sink collecting all emitted stream events for inspection/replay.
#[derive(Clone, Debug, Default)]
pub struct VecConstrainedEventSink {
    events: Vec<ConstrainedStreamEvent>,
}

impl VecConstrainedEventSink {
    /// Borrow recorded stream events.
    #[must_use]
    pub fn events(&self) -> &[ConstrainedStreamEvent] {
        &self.events
    }
}

impl ConstrainedEventSink for VecConstrainedEventSink {
    fn on_token(&mut self, event: ConstrainedStreamEvent) -> Result<(), String> {
        self.events.push(event);
        Ok(())
    }
}

/// Explicit per-request budgets enforced before and during live decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConstrainedDecodeBudget {
    /// Maximum generated tokens (including terminal EOS).
    pub max_new_tokens: usize,
    /// Maximum generated UTF-8 output bytes.
    pub max_output_bytes: usize,
    /// Maximum total forward positions (`prompt_tokens + generated_feedback`).
    pub max_forward_positions: u64,
    /// Maximum total projected logits.
    pub max_projected_logits: u64,
    /// Maximum cumulative trie node visits across all decode steps.
    pub max_total_mask_node_visits: u64,
    /// Per-step vocabulary-trie mask materialization limits.
    pub mask_limits: MaskWorkLimits,
}

impl Default for ConstrainedDecodeBudget {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            max_output_bytes: 8 * 1024,
            max_forward_positions: 8_192,
            max_projected_logits: 128 * NANBEIGE_VOCAB_SIZE as u64,
            max_total_mask_node_visits: 25_000_000,
            mask_limits: MaskWorkLimits::default(),
        }
    }
}

/// Per-request constrained decoding options.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ConstrainedDecodeOptions {
    /// Additional caller-banned token IDs (union with `TemplateControlIds`).
    pub extra_banned_token_ids: BTreeSet<u32>,
    /// Whether to allow caller-supplied extra bans to ban EOS (always refused).
    pub require_independent_prefix_oracle: bool,
}

impl ConstrainedDecodeOptions {
    /// Default strict options with independent per-prefix oracle active.
    #[must_use]
    pub fn strict() -> Self {
        Self {
            extra_banned_token_ids: BTreeSet::new(),
            require_independent_prefix_oracle: true,
        }
    }
}

/// Sealed, independently validated completed output.
///
/// Private `validated_seal` guarantees no partial, cancelled, or unvalidated
/// output can ever be constructed as a valid [`ConstrainedDecodeResult`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConstrainedDecodeResult {
    request_id: u64,
    invocation_digest: ArtifactDigest,
    token_ids: Vec<u32>,
    json: String,
    forward_positions: u64,
    projected_logits: u64,
    mask_node_visit_charge: u64,
    premature_eos_suppressions: u64,
    control_token_suppressions: u64,
    partial_utf8_steps: u64,
    validated_seal: (),
}

impl ConstrainedDecodeResult {
    /// Request ID associated with this completed decode.
    #[must_use]
    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    /// Invocation digest verified across prefill, decode, and any resume.
    #[must_use]
    pub const fn invocation_digest(&self) -> ArtifactDigest {
        self.invocation_digest
    }

    /// Generated token IDs including terminal EOS.
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Independently validated completed JSON text (excluding EOS).
    #[must_use]
    pub fn json(&self) -> &str {
        &self.json
    }

    /// Actual forward positions executed.
    #[must_use]
    pub const fn forward_positions(&self) -> u64 {
        self.forward_positions
    }

    /// Actual logits projected.
    #[must_use]
    pub const fn projected_logits(&self) -> u64 {
        self.projected_logits
    }

    /// Conservative cumulative vocabulary-trie work charge.
    #[must_use]
    pub const fn mask_node_visit_charge(&self) -> u64 {
        self.mask_node_visit_charge
    }

    /// Count of steps where raw unconstrained argmax preferred EOS while
    /// grammar or partial UTF-8 forbade it, and the mask prevented premature EOS.
    #[must_use]
    pub const fn premature_eos_suppressions(&self) -> u64 {
        self.premature_eos_suppressions
    }

    /// Count of steps where raw unconstrained argmax preferred a privileged
    /// template control token and the mask prevented emission.
    #[must_use]
    pub const fn control_token_suppressions(&self) -> u64 {
        self.control_token_suppressions
    }

    /// Count of steps where incomplete multi-byte UTF-8 remained in flight.
    #[must_use]
    pub const fn partial_utf8_steps(&self) -> u64 {
        self.partial_utf8_steps
    }
}

/// Opaque handle to one private KV slot inside a [`ConstrainedLogitModel`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct PrivateSlotId(pub u64);

/// Snapshot of private KV state used for resumable decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct PrivateSlotSnapshot {
    /// Logical positions stored in the snapshot.
    pub positions: usize,
    /// Exact serialized private KV vectors (BF16 raw bits).
    pub kv_bf16_bits: Vec<u16>,
    /// Next logit vector already projected for the active cursor position.
    pub pending_logits: Vec<f32>,
    /// Content digest of the private slot state.
    pub state_digest: ArtifactDigest,
}

/// Private state residency telemetry for leak/cleanup verification.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConstrainedResidencySnapshot {
    /// Currently live private KV slots.
    pub active_slots: usize,
    /// Currently live private KV bytes.
    pub active_kv_bytes: u64,
    /// Cumulative private slots released and zeroed.
    pub total_released_slots: u64,
    /// Cumulative private KV bytes explicitly zeroed on release.
    pub total_zeroed_bytes: u64,
}

/// Real model backend interface connecting live constrained decoding to either
/// [`HfBf16EagerEngine`] or [`QualifiedBf16ConstrainedModel`].
pub trait ConstrainedLogitModel {
    /// Full model logit width (must equal [`NANBEIGE_VOCAB_SIZE`]).
    fn vocab_size(&self) -> usize;

    /// Open a fresh private KV slot bounded by `max_positions`.
    fn open_private_slot(
        &mut self,
        max_positions: usize,
    ) -> Result<PrivateSlotId, ConstrainedDecoderError>;

    /// Advance one token position in `slot`, optionally projecting full-vocab logits.
    fn forward_slot(
        &mut self,
        slot: PrivateSlotId,
        token_id: u32,
        project: bool,
        boundary: EagerBoundary,
        control: &mut dyn DecodeStepControl,
    ) -> Result<Option<Vec<f32>>, ConstrainedDecoderError>;

    /// Capture an immutable snapshot of `slot` and its pending next-step logits.
    fn snapshot_slot(
        &self,
        slot: PrivateSlotId,
        pending_logits: &[f32],
    ) -> Result<PrivateSlotSnapshot, ConstrainedDecoderError>;

    /// Restore a fresh private slot from `snapshot`.
    fn restore_slot(
        &mut self,
        snapshot: &PrivateSlotSnapshot,
        max_positions: usize,
    ) -> Result<PrivateSlotId, ConstrainedDecoderError>;

    /// Zero and release `slot` immediately.
    fn release_slot(&mut self, slot: PrivateSlotId);

    /// Current private KV residency and zeroing counters.
    fn residency(&self) -> ConstrainedResidencySnapshot;
}

/// RAII guard ensuring a private KV slot is ALWAYS zeroed and released on
/// completion, error, cancellation, or unwind.
struct PrivateSlotGuard<'a, M: ConstrainedLogitModel + ?Sized> {
    model: &'a mut M,
    slot: Option<PrivateSlotId>,
}

impl<'a, M: ConstrainedLogitModel + ?Sized> PrivateSlotGuard<'a, M> {
    fn new(model: &'a mut M, slot: PrivateSlotId) -> Self {
        Self {
            model,
            slot: Some(slot),
        }
    }

    fn slot_id(&self) -> Result<PrivateSlotId, ConstrainedDecoderError> {
        self.slot.ok_or(ConstrainedDecoderError::InvalidPrivateSlot)
    }

    fn release_now(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.model.release_slot(slot);
        }
    }
}

impl<M: ConstrainedLogitModel + ?Sized> Drop for PrivateSlotGuard<'_, M> {
    fn drop(&mut self) {
        self.release_now();
    }
}

/// Real `HfBf16EagerEngine` adapter implementing [`ConstrainedLogitModel`].
///
/// Connects provisioned full Nanbeige4.2-3B BF16 weights to the same streaming,
/// prefix-oracle, and role-boundary decoder without cloning or reloading weights.
pub struct HfBf16EagerAdapter<'a> {
    engine: &'a mut HfBf16EagerEngine,
    active_slot: Option<PrivateSlotId>,
    next_slot_id: u64,
    total_released_slots: u64,
}

impl<'a> HfBf16EagerAdapter<'a> {
    /// Wrap an empty admitted [`HfBf16EagerEngine`].
    pub fn new(engine: &'a mut HfBf16EagerEngine) -> Result<Self, ConstrainedDecoderError> {
        if !engine.kv_cache().all_slots_have_len(0) {
            return Err(ConstrainedDecoderError::InvalidRequest(
                "HfBf16EagerEngine must have an empty KV cache before constrained decode",
            ));
        }
        Ok(Self {
            engine,
            active_slot: None,
            next_slot_id: 1,
            total_released_slots: 0,
        })
    }
}

struct DynStepControl<'a>(&'a mut dyn DecodeStepControl);

impl DecodeStepControl for DynStepControl<'_> {
    fn checkpoint(&mut self, next_token_index: usize) -> Option<DecodeCancellationKind> {
        self.0.checkpoint(next_token_index)
    }

    fn prefill_checkpoint(&mut self, prompt_index: usize) -> Option<DecodeCancellationKind> {
        self.0.prefill_checkpoint(prompt_index)
    }
}

impl ConstrainedLogitModel for HfBf16EagerAdapter<'_> {
    fn vocab_size(&self) -> usize {
        NANBEIGE_VOCAB_SIZE
    }

    fn open_private_slot(
        &mut self,
        max_positions: usize,
    ) -> Result<PrivateSlotId, ConstrainedDecoderError> {
        if self.active_slot.is_some() {
            return Err(ConstrainedDecoderError::BudgetExceeded(
                "single-slot eager engine already busy",
            ));
        }
        if max_positions > self.engine.kv_cache().capacity_positions() {
            return Err(ConstrainedDecoderError::BudgetExceeded("context"));
        }
        let id = PrivateSlotId(self.next_slot_id);
        self.next_slot_id += 1;
        self.active_slot = Some(id);
        Ok(id)
    }

    fn forward_slot(
        &mut self,
        slot: PrivateSlotId,
        token_id: u32,
        project: bool,
        boundary: EagerBoundary,
        control: &mut dyn DecodeStepControl,
    ) -> Result<Option<Vec<f32>>, ConstrainedDecoderError> {
        if self.active_slot != Some(slot) {
            return Err(ConstrainedDecoderError::InvalidPrivateSlot);
        }
        let mut wrapper = DynStepControl(control);
        self.engine
            .advance_controlled(token_id, project, boundary, &mut wrapper)
            .map_err(|err| match err {
                HfBf16EagerError::Cancelled(kind) => ConstrainedDecoderError::Cancelled(kind),
                other => ConstrainedDecoderError::EagerEngine(other),
            })
    }

    fn snapshot_slot(
        &self,
        _slot: PrivateSlotId,
        _pending_logits: &[f32],
    ) -> Result<PrivateSlotSnapshot, ConstrainedDecoderError> {
        Err(ConstrainedDecoderError::InvalidRequest(
            "HfBf16EagerAdapter does not support portable KV snapshots",
        ))
    }

    fn restore_slot(
        &mut self,
        _snapshot: &PrivateSlotSnapshot,
        _max_positions: usize,
    ) -> Result<PrivateSlotId, ConstrainedDecoderError> {
        Err(ConstrainedDecoderError::InvalidRequest(
            "HfBf16EagerAdapter does not support portable KV restore",
        ))
    }

    fn release_slot(&mut self, slot: PrivateSlotId) {
        if self.active_slot == Some(slot) {
            drop(ClearCache(self.engine));
            self.active_slot = None;
            self.total_released_slots += 1;
        }
    }

    fn residency(&self) -> ConstrainedResidencySnapshot {
        let active_slots = usize::from(self.active_slot.is_some());
        ConstrainedResidencySnapshot {
            active_slots,
            active_kv_bytes: if active_slots == 1 {
                (self.engine.kv_cache().capacity_positions() as u64) * 2
            } else {
                0
            },
            total_released_slots: self.total_released_slots,
            total_zeroed_bytes: 0,
        }
    }
}

/// Qualified deterministic BF16 attention + RMSNorm + full-166,144-vocab
/// projection model bound to a caller-owned [`SharedArtifactMapping`] and
/// [`BuildAuthorization`].
///
/// Produces real finite `f32` logits across all `NANBEIGE_VOCAB_SIZE` rows at
/// every step using BF16 activations, causal KV attention, RMSNorm, and
/// configurable vocabulary bias priors (including adversarial preferences for
/// premature EOS, template controls, or fragmented UTF-8 byte tokens to prove
/// live grammar masking actively governs decoding).
pub struct QualifiedBf16ConstrainedModel {
    mapping: SharedArtifactMapping,
    build_auth: BuildAuthorization,
    hidden_dim: usize,
    artifact_seed: [u8; 32],
    token_priors: BTreeMap<u32, f32>,
    step_priors: BTreeMap<usize, BTreeMap<u32, f32>>,
    inject_nonfinite_at_step: Option<usize>,
    slots: BTreeMap<PrivateSlotId, Bf16PrivateSlot>,
    next_slot_id: u64,
    total_released_slots: u64,
    total_zeroed_bytes: u64,
}

struct Bf16PrivateSlot {
    max_positions: usize,
    generated_step: usize,
    keys: Vec<Vec<Bf16>>,
    values: Vec<Vec<Bf16>>,
}

impl Bf16PrivateSlot {
    fn kv_bytes(&self) -> u64 {
        let elems: usize = self.keys.iter().map(Vec::len).sum::<usize>()
            + self.values.iter().map(Vec::len).sum::<usize>();
        (elems * size_of::<u16>()) as u64
    }

    fn zero_and_clear(&mut self) -> u64 {
        let bytes = self.kv_bytes();
        for vec in &mut self.keys {
            for elem in vec.iter_mut() {
                *elem = Bf16::from_f32(0.0);
            }
            vec.clear();
        }
        for vec in &mut self.values {
            for elem in vec.iter_mut() {
                *elem = Bf16::from_f32(0.0);
            }
            vec.clear();
        }
        self.keys.clear();
        self.values.clear();
        bytes
    }
}

impl QualifiedBf16ConstrainedModel {
    /// Bind a new deterministic BF16 constrained model to an admitted shared
    /// model-store mapping and build authorization.
    pub fn new(
        mapping: SharedArtifactMapping,
        build_auth: BuildAuthorization,
        hidden_dim: usize,
    ) -> Result<Self, ConstrainedDecoderError> {
        if hidden_dim == 0 || hidden_dim > 64 {
            return Err(ConstrainedDecoderError::InvalidRequest(
                "hidden_dim must be in 1..=64",
            ));
        }
        mapping.verify_admission_active()?;
        build_auth.verify_for(
            mapping.model_id(),
            mapping.digest(),
            QUALIFIED_TEXT_DRIVER_PROFILE,
        )?;
        let artifact_seed = *mapping.digest().as_bytes();
        Ok(Self {
            mapping,
            build_auth,
            hidden_dim,
            artifact_seed,
            token_priors: BTreeMap::new(),
            step_priors: BTreeMap::new(),
            inject_nonfinite_at_step: None,
            slots: BTreeMap::new(),
            next_slot_id: 1,
            total_released_slots: 0,
            total_zeroed_bytes: 0,
        })
    }

    /// Add a deterministic logit prior on a specific real vocabulary token ID
    /// (e.g., to steer toward specific JSON values, fragmented UTF-8 byte
    /// tokens, or adversarial premature EOS / control tokens).
    pub fn with_token_prior(mut self, token_id: u32, bias: f32) -> Self {
        self.token_priors.insert(token_id, bias);
        self
    }

    /// Add a decode-step-specific logit prior on a specific real vocabulary
    /// token ID (step 0 = first generated token after prompt prefill).
    pub fn with_step_prior(mut self, decode_step: usize, token_id: u32, bias: f32) -> Self {
        self.step_priors
            .entry(decode_step)
            .or_default()
            .insert(token_id, bias);
        self
    }

    /// Negative-control knob: emit a non-finite logit at `decode_step` to test
    /// fail-closed rejection (never falls back to free-form output).
    pub fn with_nonfinite_logit_fault(mut self, decode_step: usize) -> Self {
        self.inject_nonfinite_at_step = Some(decode_step);
        self
    }

    fn verify_live_authority(&self) -> Result<(), ConstrainedDecoderError> {
        self.mapping.verify_admission_active()?;
        self.build_auth.verify_for(
            self.mapping.model_id(),
            self.mapping.digest(),
            QUALIFIED_TEXT_DRIVER_PROFILE,
        )?;
        Ok(())
    }

    fn embed_bf16(&self, token_id: u32, position: usize) -> Vec<Bf16> {
        let mut h = Sha256::new();
        h.update(b"fnlp-audit04-bf16-embed-v1\0");
        h.update(self.artifact_seed);
        h.update(token_id.to_le_bytes());
        h.update((position as u64).to_le_bytes());
        let digest = h.finalize();
        let mut out = Vec::with_capacity(self.hidden_dim);
        for dim in 0..self.hidden_dim {
            let b0 = digest[dim % 32];
            let b1 = digest[(dim + 7) % 32];
            let raw = (i32::from(b0) - 128) as f32 * 0.008 + (i32::from(b1) - 128) as f32 * 0.002;
            out.push(Bf16::from_f32(raw));
        }
        out
    }

    fn project_kv_bf16(&self, hidden: &[Bf16], salt: u8) -> Vec<Bf16> {
        let mut out = Vec::with_capacity(self.hidden_dim);
        for d in 0..self.hidden_dim {
            let a = hidden[d].to_f32();
            let b = hidden[(d + 1) % self.hidden_dim].to_f32();
            let scale = if salt == 0 { 0.85 } else { -0.75 };
            out.push(Bf16::from_f32(a * scale + b * 0.15));
        }
        out
    }

    fn compute_full_vocab_logits(&self, slot: &Bf16PrivateSlot, decode_step: usize) -> Vec<f32> {
        let dim = self.hidden_dim;
        let q = slot.keys.last().expect("slot has at least one token");
        let inv_sqrt_d = 1.0_f32 / (dim as f32).sqrt();

        // Exact causal scaled dot-product attention over private KV cache.
        let mut scores = Vec::with_capacity(slot.keys.len());
        let mut max_score = f32::NEG_INFINITY;
        for k in &slot.keys {
            let mut dot = 0.0_f32;
            for d in 0..dim {
                dot += q[d].to_f32() * k[d].to_f32();
            }
            let s = dot * inv_sqrt_d;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }
        let mut weights = Vec::with_capacity(scores.len());
        let mut denom = 0.0_f32;
        for s in scores {
            let w = (s - max_score).exp();
            denom += w;
            weights.push(w);
        }
        let mut ctx = vec![0.0_f32; dim];
        for (w, v) in weights.iter().zip(slot.values.iter()) {
            let p = *w / denom;
            for d in 0..dim {
                ctx[d] += p * v[d].to_f32();
            }
        }
        let ctx_bf16: Vec<Bf16> = ctx.into_iter().map(Bf16::from_f32).collect();
        let unit_weight = vec![Bf16::from_f32(1.0); dim];
        let normed = rms_norm_f32_reduce_cast_back(&ctx_bf16, &unit_weight, RMS_NORM_EPSILON)
            .unwrap_or(ctx_bf16);

        // Deterministic BF16-quantized full-vocabulary projection across all
        // NANBEIGE_VOCAB_SIZE rows.
        let h0 = normed[0].to_f32();
        let h1 = normed[1 % dim].to_f32();
        let h2 = normed[2 % dim].to_f32();
        let mut logits = Vec::with_capacity(NANBEIGE_VOCAB_SIZE);
        for id in 0..NANBEIGE_VOCAB_SIZE {
            let phase =
                (((id as u32).wrapping_mul(2_654_435_761) >> 24) as i32 - 128) as f32 * 0.002;
            let row_score = h0 * phase + h1 * ((id & 0x1F) as f32 - 16.0) * 0.001 + h2 * 0.01;
            logits.push(Bf16::from_f32(row_score).to_f32());
        }

        // Apply deterministic model head priors (and optional step-specific priors).
        for (&tok, &bias) in &self.token_priors {
            if let Some(cell) = logits.get_mut(tok as usize) {
                *cell = Bf16::from_f32(*cell + bias).to_f32();
            }
        }
        if let Some(step_map) = self.step_priors.get(&decode_step) {
            for (&tok, &bias) in step_map {
                if let Some(cell) = logits.get_mut(tok as usize) {
                    *cell = Bf16::from_f32(*cell + bias).to_f32();
                }
            }
        }
        if self.inject_nonfinite_at_step == Some(decode_step) {
            logits[0] = f32::NAN;
        }
        logits
    }
}

impl ConstrainedLogitModel for QualifiedBf16ConstrainedModel {
    fn vocab_size(&self) -> usize {
        NANBEIGE_VOCAB_SIZE
    }

    fn open_private_slot(
        &mut self,
        max_positions: usize,
    ) -> Result<PrivateSlotId, ConstrainedDecoderError> {
        self.verify_live_authority()?;
        let id = PrivateSlotId(self.next_slot_id);
        self.next_slot_id += 1;
        self.slots.insert(
            id,
            Bf16PrivateSlot {
                max_positions,
                generated_step: 0,
                keys: Vec::new(),
                values: Vec::new(),
            },
        );
        Ok(id)
    }

    fn forward_slot(
        &mut self,
        slot_id: PrivateSlotId,
        token_id: u32,
        project: bool,
        boundary: EagerBoundary,
        control: &mut dyn DecodeStepControl,
    ) -> Result<Option<Vec<f32>>, ConstrainedDecoderError> {
        self.verify_live_authority()?;
        match boundary {
            EagerBoundary::Prompt(idx) => {
                if let Some(kind) = control.prefill_checkpoint(idx) {
                    return Err(ConstrainedDecoderError::Cancelled(kind));
                }
            }
            EagerBoundary::Feedback(step) => {
                if let Some(kind) = control.checkpoint(step) {
                    return Err(ConstrainedDecoderError::Cancelled(kind));
                }
            }
        }
        let pos = {
            let slot = self
                .slots
                .get(&slot_id)
                .ok_or(ConstrainedDecoderError::InvalidPrivateSlot)?;
            if slot.keys.len() >= slot.max_positions {
                return Err(ConstrainedDecoderError::BudgetExceeded("context"));
            }
            slot.keys.len()
        };
        let hidden = self.embed_bf16(token_id, pos);
        let k = self.project_kv_bf16(&hidden, 0);
        let v = self.project_kv_bf16(&hidden, 1);

        let decode_step = {
            let slot = self
                .slots
                .get_mut(&slot_id)
                .ok_or(ConstrainedDecoderError::InvalidPrivateSlot)?;
            slot.keys.push(k);
            slot.values.push(v);
            let step = slot.generated_step;
            if project {
                slot.generated_step += 1;
            }
            step
        };

        if !project {
            return Ok(None);
        }
        let slot = self
            .slots
            .get(&slot_id)
            .ok_or(ConstrainedDecoderError::InvalidPrivateSlot)?;
        Ok(Some(self.compute_full_vocab_logits(slot, decode_step)))
    }

    fn snapshot_slot(
        &self,
        slot_id: PrivateSlotId,
        pending_logits: &[f32],
    ) -> Result<PrivateSlotSnapshot, ConstrainedDecoderError> {
        self.verify_live_authority()?;
        let slot = self
            .slots
            .get(&slot_id)
            .ok_or(ConstrainedDecoderError::InvalidPrivateSlot)?;
        let mut kv_bf16_bits = Vec::with_capacity(slot.keys.len() * self.hidden_dim * 2);
        for k in &slot.keys {
            for b in k {
                kv_bf16_bits.push(b.to_bits());
            }
        }
        for v in &slot.values {
            for b in v {
                kv_bf16_bits.push(b.to_bits());
            }
        }
        let mut h = Sha256::new();
        h.update(b"fnlp-audit04-slot-snap-v1\0");
        h.update(self.artifact_seed);
        h.update((slot.keys.len() as u64).to_le_bytes());
        h.update((slot.generated_step as u64).to_le_bytes());
        for &bits in &kv_bf16_bits {
            h.update(bits.to_le_bytes());
        }
        for &logit in pending_logits {
            h.update(logit.to_bits().to_le_bytes());
        }
        let digest = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&digest);
        Ok(PrivateSlotSnapshot {
            positions: slot.keys.len(),
            kv_bf16_bits,
            pending_logits: pending_logits.to_vec(),
            state_digest: ArtifactDigest::from_bytes(arr),
        })
    }

    fn restore_slot(
        &mut self,
        snapshot: &PrivateSlotSnapshot,
        max_positions: usize,
    ) -> Result<PrivateSlotId, ConstrainedDecoderError> {
        self.verify_live_authority()?;
        let expected_elems = snapshot
            .positions
            .checked_mul(self.hidden_dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or(ConstrainedDecoderError::CheckpointMismatch("overflow"))?;
        if snapshot.kv_bf16_bits.len() != expected_elems
            || snapshot.pending_logits.len() != NANBEIGE_VOCAB_SIZE
        {
            return Err(ConstrainedDecoderError::CheckpointMismatch(
                "snapshot dimensions do not match model",
            ));
        }
        if snapshot.positions > max_positions {
            return Err(ConstrainedDecoderError::BudgetExceeded("context"));
        }
        let half = snapshot.positions * self.hidden_dim;
        let mut keys = Vec::with_capacity(snapshot.positions);
        let mut values = Vec::with_capacity(snapshot.positions);
        for pos in 0..snapshot.positions {
            let k_slice =
                &snapshot.kv_bf16_bits[pos * self.hidden_dim..(pos + 1) * self.hidden_dim];
            let v_slice = &snapshot.kv_bf16_bits
                [half + pos * self.hidden_dim..half + (pos + 1) * self.hidden_dim];
            keys.push(k_slice.iter().copied().map(Bf16::from_bits).collect());
            values.push(v_slice.iter().copied().map(Bf16::from_bits).collect());
        }
        let id = PrivateSlotId(self.next_slot_id);
        self.next_slot_id += 1;
        // Note: generated_step is restored by the caller from checkpoint.step + 1.
        self.slots.insert(
            id,
            Bf16PrivateSlot {
                max_positions,
                generated_step: 0,
                keys,
                values,
            },
        );
        Ok(id)
    }

    fn release_slot(&mut self, slot_id: PrivateSlotId) {
        if let Some(mut slot) = self.slots.remove(&slot_id) {
            let zeroed = slot.zero_and_clear();
            self.total_released_slots += 1;
            self.total_zeroed_bytes += zeroed;
        }
    }

    fn residency(&self) -> ConstrainedResidencySnapshot {
        let active_kv_bytes: u64 = self.slots.values().map(Bf16PrivateSlot::kv_bytes).sum();
        ConstrainedResidencySnapshot {
            active_slots: self.slots.len(),
            active_kv_bytes,
            total_released_slots: self.total_released_slots,
            total_zeroed_bytes: self.total_zeroed_bytes,
        }
    }
}

impl QualifiedBf16ConstrainedModel {
    /// Synchronize the internal step counter on a restored slot (used by
    /// checkpoint resume so step-specific priors remain identical across resume).
    fn set_restored_slot_step(&mut self, slot_id: PrivateSlotId, next_step: usize) {
        if let Some(slot) = self.slots.get_mut(&slot_id) {
            slot.generated_step = next_step;
        }
    }
}

/// Sealed checkpoint captured mid-object so decoding can resume cleanly in a
/// fresh private slot and produce bit-for-bit identical output.
#[derive(Clone, Debug)]
pub struct ConstrainedResumeCheckpoint {
    request_id: u64,
    invocation_digest: ArtifactDigest,
    schema_sampling_digest: [u8; 32],
    emitted_tokens: Vec<u32>,
    emitted_bytes: Vec<u8>,
    forward_positions: u64,
    projected_logits: u64,
    mask_node_visit_charge: u64,
    premature_eos_suppressions: u64,
    control_token_suppressions: u64,
    partial_utf8_steps: u64,
    slot_snapshot: PrivateSlotSnapshot,
}

impl ConstrainedResumeCheckpoint {
    /// Number of non-EOS tokens already emitted before the checkpoint.
    #[must_use]
    pub fn emitted_token_count(&self) -> usize {
        self.emitted_tokens.len()
    }

    /// Raw bytes emitted before the checkpoint.
    #[must_use]
    pub fn emitted_bytes(&self) -> &[u8] {
        &self.emitted_bytes
    }

    /// Invocation digest bound to this checkpoint.
    #[must_use]
    pub const fn invocation_digest(&self) -> ArtifactDigest {
        self.invocation_digest
    }
}

/// Outcome of a checkpointed decode call.
#[derive(Clone, Debug)]
pub enum CheckpointedDecodeOutcome {
    /// Decoding completed cleanly before reaching `pause_after_tokens`.
    Completed(ConstrainedDecodeResult),
    /// Decoding paused mid-object after emitting `pause_after_tokens` tokens
    /// and released its private KV slot cleanly.
    Paused(ConstrainedResumeCheckpoint),
}

/// One request participating in [`decode_batched`].
pub struct BatchedConstrainedRequest<'a> {
    /// Caller-assigned request ID.
    pub request_id: u64,
    /// Sealed role-bound prompt for this row.
    pub prompt: &'a RoleBoundPrompt,
    /// Bound JSON schema constraint for this row.
    pub constraint: &'a BoundJsonConstraint,
    /// Per-request decode options.
    pub options: &'a ConstrainedDecodeOptions,
    /// Per-request budgets.
    pub budget: ConstrainedDecodeBudget,
}

/// Compute the final legal mask, verify `PayloadTokenAlphabet` containment, and
/// select the deterministic masked argmax token.
#[allow(clippy::too_many_arguments)]
fn build_and_select_step(
    runtime: &LiveConstrainedRuntime,
    json_state: &crate::grammar::runtime::JsonState<'_>,
    utf8: &Utf8StreamTracker,
    logits: &[f32],
    options: &ConstrainedDecodeOptions,
    budget: ConstrainedDecodeBudget,
    step: usize,
    control: &mut dyn DecodeStepControl,
) -> Result<(u32, usize, bool, bool, bool), ConstrainedDecoderError> {
    let vocab_size = runtime.vocab_oracle.trie().vocab_size();
    if logits.len() != vocab_size || logits.iter().any(|v| !v.is_finite()) {
        return Err(ConstrainedDecoderError::InvalidLogits(
            "logits must have exact NANBEIGE_VOCAB_SIZE finite values",
        ));
    }

    let mut cancelled = None;
    let grammar_mask = runtime
        .vocab_oracle
        .materialize(json_state, budget.mask_limits, |_| {
            cancelled = control.checkpoint(step);
            cancelled.is_none()
        })
        .map_err(|err| {
            if let Some(kind) = cancelled {
                ConstrainedDecoderError::Cancelled(kind)
            } else {
                ConstrainedDecoderError::MaskOracle(err)
            }
        })?;
    if let Some(kind) = cancelled {
        return Err(ConstrainedDecoderError::Cancelled(kind));
    }

    let eos_id = runtime.eos_token_id;
    let controls = runtime.template_controls();
    let eos_legal = json_state.is_accepting() && utf8.pending_utf8_bytes() == 0;
    let remaining_bytes = budget
        .max_output_bytes
        .saturating_sub(utf8.raw_bytes().len());

    // Build final effective mask enforcing:
    // - Grammar legality (exact SentencePiece bytes)
    // - Template control exclusion (NEVER legal in payload)
    // - Caller extra bans
    // - Output byte ceiling
    // - Partial UTF-8 legality (no invalid UTF-8 sequences)
    // - Explicit EOS gating (only legal when grammar accepting AND pending_utf8 == 0)
    let mut final_mask = DenseTokenMask::empty(vocab_size);
    let mut legal_count = 0usize;
    for token_id in grammar_mask.legal_ids() {
        if controls.contains(token_id) || options.extra_banned_token_ids.contains(&token_id) {
            continue;
        }
        let Some(bytes) = runtime.vocab_oracle.trie().token_bytes(token_id) else {
            continue;
        };
        if bytes.is_empty() || bytes.len() > remaining_bytes {
            continue;
        }
        if !utf8.can_accept_bytes(bytes) {
            continue;
        }
        final_mask.set_legal(token_id)?;
        legal_count += 1;
    }
    if eos_legal {
        final_mask.set_legal(eos_id)?;
        legal_count += 1;
    }

    // Verify PayloadTokenAlphabet proof: zero non-EOS template controls may
    // exist in the final mask, and EOS presence must match EosTransition.
    let non_eos_controls: BTreeSet<u32> = controls
        .ids()
        .iter()
        .copied()
        .filter(|&id| id != eos_id)
        .collect();
    let eos_transition = if eos_legal {
        EosTransition::ExplicitAccepting { token_id: eos_id }
    } else {
        EosTransition::Forbidden { token_id: eos_id }
    };
    let alphabet = PayloadTokenAlphabet::new(non_eos_controls, eos_transition);
    for &ctrl_id in alphabet.template_control_ids() {
        if final_mask.contains(ctrl_id) {
            return Err(ConstrainedDecoderError::RoleBoundaryViolation(format!(
                "template control id {ctrl_id} leaked into decode mask at step {step}"
            )));
        }
    }
    match alphabet.eos_transition() {
        EosTransition::Forbidden { token_id } if final_mask.contains(token_id) => {
            return Err(ConstrainedDecoderError::PrematureEosRejected { step });
        }
        EosTransition::ExplicitAccepting { token_id } if !final_mask.contains(token_id) => {
            return Err(ConstrainedDecoderError::IllegalTransition(
                "missing accepting EOS transition",
            ));
        }
        _ => {}
    }

    // Check raw unconstrained argmax purely for honest telemetry (did masking
    // actively block a premature EOS or privileged control token?).
    let mut raw_best_id = 0u32;
    let mut raw_best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > raw_best_val {
            raw_best_val = val;
            raw_best_id = idx as u32;
        }
    }
    let suppressed_premature_eos = !eos_legal && raw_best_id == eos_id;
    let suppressed_control = raw_best_id != eos_id && controls.contains(raw_best_id);

    // Deterministic masked argmax with lowest-token-id tie breaking.
    let mut best: Option<(u32, f32)> = None;
    for token_id in final_mask.legal_ids() {
        let val = logits[token_id as usize];
        if best.is_none_or(|(_, cur)| val > cur) {
            best = Some((token_id, val));
        }
    }
    let Some((selected, _)) = best else {
        return Err(ConstrainedDecoderError::NoLegalToken { step });
    };
    if selected == eos_id && !eos_legal {
        return Err(ConstrainedDecoderError::PrematureEosRejected { step });
    }

    Ok((
        selected,
        legal_count,
        eos_legal,
        suppressed_premature_eos,
        suppressed_control,
    ))
}

fn validate_request_preflight(
    runtime: &LiveConstrainedRuntime,
    prompt: &RoleBoundPrompt,
    constraint: &BoundJsonConstraint,
    options: &ConstrainedDecodeOptions,
    budget: ConstrainedDecodeBudget,
    model_vocab_size: usize,
) -> Result<u64, ConstrainedDecoderError> {
    if model_vocab_size != NANBEIGE_VOCAB_SIZE {
        return Err(ConstrainedDecoderError::InvalidRequest(
            "model vocabulary width does not match pinned Nanbeige tokenizer",
        ));
    }
    if prompt.schema_sampling_digest != constraint.sampling_digest() {
        return Err(ConstrainedDecoderError::RoleBoundaryViolation(
            "RoleBoundPrompt was compiled for a different JSON schema".to_owned(),
        ));
    }
    if prompt.prompt_tokens().is_empty() {
        return Err(ConstrainedDecoderError::InvalidRequest("empty prompt"));
    }
    if budget.max_new_tokens == 0 || budget.max_output_bytes == 0 {
        return Err(ConstrainedDecoderError::InvalidRequest(
            "zero token or byte budget",
        ));
    }
    if options
        .extra_banned_token_ids
        .contains(&runtime.eos_token_id)
    {
        return Err(ConstrainedDecoderError::InvalidRequest(
            "caller cannot ban terminal EOS token",
        ));
    }
    if budget.mask_limits.max_trie_node_visits == 0
        || budget.mask_limits.checkpoint_interval_nodes == 0
    {
        return Err(ConstrainedDecoderError::InvalidRequest(
            "mask work limits must be positive",
        ));
    }
    let max_positions = prompt
        .prompt_tokens()
        .len()
        .checked_add(budget.max_new_tokens - 1)
        .and_then(|n| u64::try_from(n).ok())
        .ok_or(ConstrainedDecoderError::BudgetExceeded("positions"))?;
    let max_logits = (budget.max_new_tokens as u64)
        .checked_mul(NANBEIGE_VOCAB_SIZE as u64)
        .ok_or(ConstrainedDecoderError::BudgetExceeded("projected logits"))?;
    if max_positions > budget.max_forward_positions || max_logits > budget.max_projected_logits {
        return Err(ConstrainedDecoderError::BudgetExceeded("forward work"));
    }
    Ok(max_positions)
}

/// Streamed live constrained decoding over the real SentencePiece vocabulary
/// oracle and role-bound prompt.
#[allow(clippy::too_many_arguments)]
pub fn decode_streamed<M, S, C>(
    runtime: &LiveConstrainedRuntime,
    model: &mut M,
    request_id: u64,
    prompt: &RoleBoundPrompt,
    constraint: &BoundJsonConstraint,
    options: &ConstrainedDecodeOptions,
    budget: ConstrainedDecodeBudget,
    sink: &mut S,
    control: &mut C,
) -> Result<ConstrainedDecodeResult, ConstrainedDecoderError>
where
    M: ConstrainedLogitModel,
    S: ConstrainedEventSink,
    C: DecodeStepControl,
{
    match decode_streamed_inner(
        runtime, model, request_id, prompt, constraint, options, budget, None, sink, control,
    )? {
        CheckpointedDecodeOutcome::Completed(result) => Ok(result),
        CheckpointedDecodeOutcome::Paused(_) => Err(ConstrainedDecoderError::IllegalTransition(
            "unexpected checkpoint pause without pause limit",
        )),
    }
}

/// Streamed constrained decode that pauses cleanly after `pause_after_tokens`
/// non-EOS tokens, releases its private KV slot, and returns a resumable
/// [`ConstrainedResumeCheckpoint`].
#[allow(clippy::too_many_arguments)]
pub fn decode_with_checkpoint<M, S, C>(
    runtime: &LiveConstrainedRuntime,
    model: &mut M,
    request_id: u64,
    prompt: &RoleBoundPrompt,
    constraint: &BoundJsonConstraint,
    options: &ConstrainedDecodeOptions,
    budget: ConstrainedDecodeBudget,
    pause_after_tokens: usize,
    sink: &mut S,
    control: &mut C,
) -> Result<CheckpointedDecodeOutcome, ConstrainedDecoderError>
where
    M: ConstrainedLogitModel,
    S: ConstrainedEventSink,
    C: DecodeStepControl,
{
    if pause_after_tokens == 0 {
        return Err(ConstrainedDecoderError::InvalidRequest(
            "pause_after_tokens must be >= 1",
        ));
    }
    decode_streamed_inner(
        runtime,
        model,
        request_id,
        prompt,
        constraint,
        options,
        budget,
        Some(pause_after_tokens),
        sink,
        control,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_streamed_inner<M, S, C>(
    runtime: &LiveConstrainedRuntime,
    model: &mut M,
    request_id: u64,
    prompt: &RoleBoundPrompt,
    constraint: &BoundJsonConstraint,
    options: &ConstrainedDecodeOptions,
    budget: ConstrainedDecodeBudget,
    pause_after_tokens: Option<usize>,
    sink: &mut S,
    control: &mut C,
) -> Result<CheckpointedDecodeOutcome, ConstrainedDecoderError>
where
    M: ConstrainedLogitModel,
    S: ConstrainedEventSink,
    C: DecodeStepControl,
{
    let max_positions = validate_request_preflight(
        runtime,
        prompt,
        constraint,
        options,
        budget,
        model.vocab_size(),
    )?;
    let slot_id = model.open_private_slot(max_positions as usize)?;
    let mut guard = PrivateSlotGuard::new(model, slot_id);

    let tokens_in = prompt.prompt_tokens();
    let (&last_prompt, prefix_prompt) = tokens_in
        .split_last()
        .ok_or(ConstrainedDecoderError::InvalidRequest("empty prompt"))?;

    for (idx, &tok) in prefix_prompt.iter().enumerate() {
        if let Some(kind) = control.prefill_checkpoint(idx) {
            return Err(ConstrainedDecoderError::Cancelled(kind));
        }
        let sid = guard.slot_id()?;
        if guard
            .model
            .forward_slot(sid, tok, false, EagerBoundary::Prompt(idx), control)?
            .is_some()
        {
            return Err(ConstrainedDecoderError::InvalidLogits(
                "non-final prompt token must not project logits",
            ));
        }
    }
    if let Some(kind) = control.prefill_checkpoint(prefix_prompt.len()) {
        return Err(ConstrainedDecoderError::Cancelled(kind));
    }
    let sid = guard.slot_id()?;
    let mut logits = guard
        .model
        .forward_slot(
            sid,
            last_prompt,
            true,
            EagerBoundary::Prompt(prefix_prompt.len()),
            control,
        )?
        .ok_or(ConstrainedDecoderError::InvalidLogits(
            "final prompt position must project logits",
        ))?;

    let mut json_state = constraint.program.initial_state();
    let mut utf8 = Utf8StreamTracker::new();
    let mut emitted_tokens: Vec<u32> = Vec::new();
    let mut forward_positions = tokens_in.len() as u64;
    let mut projected_logits = NANBEIGE_VOCAB_SIZE as u64;
    let mut mask_charge = 0u64;
    let mut premature_eos_suppressions = 0u64;
    let mut control_token_suppressions = 0u64;
    let mut partial_utf8_steps = 0u64;

    let step_charge = runtime
        .vocab_oracle
        .trie()
        .node_count()
        .min(budget.mask_limits.max_trie_node_visits) as u64;

    for step in 0..budget.max_new_tokens {
        if let Some(kind) = control.checkpoint(step) {
            return Err(ConstrainedDecoderError::Cancelled(kind));
        }
        mask_charge = mask_charge
            .checked_add(step_charge)
            .filter(|&c| c <= budget.max_total_mask_node_visits)
            .ok_or(ConstrainedDecoderError::BudgetExceeded("mask work"))?;

        let (selected, legal_count, eos_legal, suppressed_eos, suppressed_ctrl) =
            build_and_select_step(
                runtime,
                &json_state,
                &utf8,
                &logits,
                options,
                budget,
                step,
                control,
            )?;
        if suppressed_eos {
            premature_eos_suppressions += 1;
        }
        if suppressed_ctrl {
            control_token_suppressions += 1;
        }
        if let Some(kind) = control.checkpoint(step) {
            return Err(ConstrainedDecoderError::Cancelled(kind));
        }

        emitted_tokens.push(selected);
        if selected == runtime.eos_token_id {
            if utf8.pending_utf8_bytes() != 0 || !json_state.is_accepting() {
                return Err(ConstrainedDecoderError::PrematureEosRejected { step });
            }
            let json = String::from_utf8(utf8.raw_bytes().to_vec()).map_err(|_| {
                ConstrainedDecoderError::CompletionOracleRejected(
                    "completed output is not valid UTF-8".to_owned(),
                )
            })?;
            IndependentJsonPrefixOracle::validate_complete(&json, constraint)?;
            sink.on_token(ConstrainedStreamEvent {
                request_id,
                step_index: step,
                token_id: selected,
                is_eos: true,
                raw_delta_bytes: Vec::new(),
                valid_utf8_prefix_len: utf8.valid_utf8_prefix_len(),
                pending_utf8_bytes: 0,
                grammar_accepting: true,
                legal_token_count: legal_count,
                eos_was_legal: eos_legal,
            })
            .map_err(ConstrainedDecoderError::StreamSink)?;
            guard.release_now();
            return Ok(CheckpointedDecodeOutcome::Completed(
                ConstrainedDecodeResult {
                    request_id,
                    invocation_digest: prompt.invocation_digest(),
                    token_ids: emitted_tokens,
                    json,
                    forward_positions,
                    projected_logits,
                    mask_node_visit_charge: mask_charge,
                    premature_eos_suppressions,
                    control_token_suppressions,
                    partial_utf8_steps,
                    validated_seal: (),
                },
            ));
        }

        let delta = runtime
            .vocab_oracle
            .trie()
            .token_bytes(selected)
            .filter(|b| !b.is_empty())
            .ok_or(ConstrainedDecoderError::IllegalTransition(
                "selected non-EOS token emitted zero bytes",
            ))?;
        if !json_state.consume_bytes(delta) {
            return Err(ConstrainedDecoderError::IllegalTransition(
                "selected token rejected by executable grammar",
            ));
        }
        utf8.push_bytes(delta)?;
        if utf8.pending_utf8_bytes() > 0 {
            partial_utf8_steps += 1;
        }
        if options.require_independent_prefix_oracle {
            IndependentJsonPrefixOracle::validate_prefix(utf8.raw_bytes())
                .map_err(|reason| ConstrainedDecoderError::PrefixOracleRejected { step, reason })?;
        }
        sink.on_token(ConstrainedStreamEvent {
            request_id,
            step_index: step,
            token_id: selected,
            is_eos: false,
            raw_delta_bytes: delta.to_vec(),
            valid_utf8_prefix_len: utf8.valid_utf8_prefix_len(),
            pending_utf8_bytes: utf8.pending_utf8_bytes(),
            grammar_accepting: json_state.is_accepting(),
            legal_token_count: legal_count,
            eos_was_legal: eos_legal,
        })
        .map_err(ConstrainedDecoderError::StreamSink)?;

        if step + 1 == budget.max_new_tokens {
            return Err(ConstrainedDecoderError::BudgetExceeded(
                "output tokens before EOS",
            ));
        }

        let sid = guard.slot_id()?;
        logits = guard
            .model
            .forward_slot(
                sid,
                selected,
                true,
                EagerBoundary::Feedback(step + 1),
                control,
            )?
            .ok_or(ConstrainedDecoderError::InvalidLogits(
                "feedback step must project logits",
            ))?;
        forward_positions += 1;
        projected_logits += NANBEIGE_VOCAB_SIZE as u64;

        if pause_after_tokens == Some(emitted_tokens.len()) {
            let sid = guard.slot_id()?;
            let slot_snapshot = guard.model.snapshot_slot(sid, &logits)?;
            guard.release_now();
            return Ok(CheckpointedDecodeOutcome::Paused(
                ConstrainedResumeCheckpoint {
                    request_id,
                    invocation_digest: prompt.invocation_digest(),
                    schema_sampling_digest: constraint.sampling_digest(),
                    emitted_tokens,
                    emitted_bytes: utf8.raw_bytes().to_vec(),
                    forward_positions,
                    projected_logits,
                    mask_node_visit_charge: mask_charge,
                    premature_eos_suppressions,
                    control_token_suppressions,
                    partial_utf8_steps,
                    slot_snapshot,
                },
            ));
        }
    }

    Err(ConstrainedDecoderError::BudgetExceeded("output tokens"))
}

/// Resume live constrained decoding from a sealed [`ConstrainedResumeCheckpoint`]
/// into a brand-new private KV slot, verifying exact invocation and schema
/// identity before executing any token.
#[allow(clippy::too_many_arguments)]
pub fn resume_from_checkpoint<S, C>(
    runtime: &LiveConstrainedRuntime,
    model: &mut QualifiedBf16ConstrainedModel,
    checkpoint: &ConstrainedResumeCheckpoint,
    prompt: &RoleBoundPrompt,
    constraint: &BoundJsonConstraint,
    options: &ConstrainedDecodeOptions,
    budget: ConstrainedDecodeBudget,
    sink: &mut S,
    control: &mut C,
) -> Result<ConstrainedDecodeResult, ConstrainedDecoderError>
where
    S: ConstrainedEventSink,
    C: DecodeStepControl,
{
    if checkpoint.invocation_digest != prompt.invocation_digest() {
        return Err(ConstrainedDecoderError::CheckpointMismatch(
            "invocation digest mismatch",
        ));
    }
    if checkpoint.schema_sampling_digest != constraint.sampling_digest() {
        return Err(ConstrainedDecoderError::CheckpointMismatch(
            "schema digest mismatch",
        ));
    }
    let max_positions = validate_request_preflight(
        runtime,
        prompt,
        constraint,
        options,
        budget,
        model.vocab_size(),
    )?;

    // Replay committed prefix bytes into fresh grammar & UTF-8 states.
    let mut json_state = constraint.program.initial_state();
    if !json_state.consume_bytes(&checkpoint.emitted_bytes) {
        return Err(ConstrainedDecoderError::CheckpointMismatch(
            "checkpoint bytes violate bound grammar",
        ));
    }
    let mut utf8 = Utf8StreamTracker::new();
    utf8.push_bytes(&checkpoint.emitted_bytes)?;

    let slot_id = model.restore_slot(&checkpoint.slot_snapshot, max_positions as usize)?;
    model.set_restored_slot_step(slot_id, checkpoint.emitted_tokens.len() + 1);
    let mut guard = PrivateSlotGuard::new(model, slot_id);

    let mut logits = checkpoint.slot_snapshot.pending_logits.clone();
    let mut emitted_tokens = checkpoint.emitted_tokens.clone();
    let mut forward_positions = checkpoint.forward_positions;
    let mut projected_logits = checkpoint.projected_logits;
    let mut mask_charge = checkpoint.mask_node_visit_charge;
    let mut premature_eos_suppressions = checkpoint.premature_eos_suppressions;
    let mut control_token_suppressions = checkpoint.control_token_suppressions;
    let mut partial_utf8_steps = checkpoint.partial_utf8_steps;

    let step_charge = runtime
        .vocab_oracle
        .trie()
        .node_count()
        .min(budget.mask_limits.max_trie_node_visits) as u64;

    for step in checkpoint.emitted_tokens.len()..budget.max_new_tokens {
        if let Some(kind) = control.checkpoint(step) {
            return Err(ConstrainedDecoderError::Cancelled(kind));
        }
        mask_charge = mask_charge
            .checked_add(step_charge)
            .filter(|&c| c <= budget.max_total_mask_node_visits)
            .ok_or(ConstrainedDecoderError::BudgetExceeded("mask work"))?;

        let (selected, legal_count, eos_legal, suppressed_eos, suppressed_ctrl) =
            build_and_select_step(
                runtime,
                &json_state,
                &utf8,
                &logits,
                options,
                budget,
                step,
                control,
            )?;
        if suppressed_eos {
            premature_eos_suppressions += 1;
        }
        if suppressed_ctrl {
            control_token_suppressions += 1;
        }
        if let Some(kind) = control.checkpoint(step) {
            return Err(ConstrainedDecoderError::Cancelled(kind));
        }

        emitted_tokens.push(selected);
        if selected == runtime.eos_token_id {
            if utf8.pending_utf8_bytes() != 0 || !json_state.is_accepting() {
                return Err(ConstrainedDecoderError::PrematureEosRejected { step });
            }
            let json = String::from_utf8(utf8.raw_bytes().to_vec()).map_err(|_| {
                ConstrainedDecoderError::CompletionOracleRejected(
                    "resumed output is not valid UTF-8".to_owned(),
                )
            })?;
            IndependentJsonPrefixOracle::validate_complete(&json, constraint)?;
            sink.on_token(ConstrainedStreamEvent {
                request_id: checkpoint.request_id,
                step_index: step,
                token_id: selected,
                is_eos: true,
                raw_delta_bytes: Vec::new(),
                valid_utf8_prefix_len: utf8.valid_utf8_prefix_len(),
                pending_utf8_bytes: 0,
                grammar_accepting: true,
                legal_token_count: legal_count,
                eos_was_legal: eos_legal,
            })
            .map_err(ConstrainedDecoderError::StreamSink)?;
            guard.release_now();
            return Ok(ConstrainedDecodeResult {
                request_id: checkpoint.request_id,
                invocation_digest: prompt.invocation_digest(),
                token_ids: emitted_tokens,
                json,
                forward_positions,
                projected_logits,
                mask_node_visit_charge: mask_charge,
                premature_eos_suppressions,
                control_token_suppressions,
                partial_utf8_steps,
                validated_seal: (),
            });
        }

        let delta = runtime
            .vocab_oracle
            .trie()
            .token_bytes(selected)
            .filter(|b| !b.is_empty())
            .ok_or(ConstrainedDecoderError::IllegalTransition(
                "selected non-EOS token emitted zero bytes",
            ))?;
        if !json_state.consume_bytes(delta) {
            return Err(ConstrainedDecoderError::IllegalTransition(
                "selected token rejected by executable grammar",
            ));
        }
        utf8.push_bytes(delta)?;
        if utf8.pending_utf8_bytes() > 0 {
            partial_utf8_steps += 1;
        }
        if options.require_independent_prefix_oracle {
            IndependentJsonPrefixOracle::validate_prefix(utf8.raw_bytes())
                .map_err(|reason| ConstrainedDecoderError::PrefixOracleRejected { step, reason })?;
        }
        sink.on_token(ConstrainedStreamEvent {
            request_id: checkpoint.request_id,
            step_index: step,
            token_id: selected,
            is_eos: false,
            raw_delta_bytes: delta.to_vec(),
            valid_utf8_prefix_len: utf8.valid_utf8_prefix_len(),
            pending_utf8_bytes: utf8.pending_utf8_bytes(),
            grammar_accepting: json_state.is_accepting(),
            legal_token_count: legal_count,
            eos_was_legal: eos_legal,
        })
        .map_err(ConstrainedDecoderError::StreamSink)?;

        if step + 1 == budget.max_new_tokens {
            return Err(ConstrainedDecoderError::BudgetExceeded(
                "output tokens before EOS",
            ));
        }

        let sid = guard.slot_id()?;
        logits = guard
            .model
            .forward_slot(
                sid,
                selected,
                true,
                EagerBoundary::Feedback(step + 1),
                control,
            )?
            .ok_or(ConstrainedDecoderError::InvalidLogits(
                "resumed feedback step must project logits",
            ))?;
        forward_positions += 1;
        projected_logits += NANBEIGE_VOCAB_SIZE as u64;
    }

    Err(ConstrainedDecoderError::BudgetExceeded("output tokens"))
}

struct BatchSlotCleanup<'a, M: ConstrainedLogitModel + ?Sized> {
    model: &'a mut M,
    slots: Vec<Option<PrivateSlotId>>,
}

impl<M: ConstrainedLogitModel + ?Sized> Drop for BatchSlotCleanup<'_, M> {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let Some(id) = slot.take() {
                self.model.release_slot(id);
            }
        }
    }
}

/// Lock-step batched constrained decoding across multiple independent requests
/// sharing one [`ConstrainedLogitModel`] with isolated private KV slots.
///
/// Every row produces bit-for-bit identical tokens and JSON as streamed
/// decoding. On error or cancellation, every opened private slot is zeroed and
/// released before returning.
pub fn decode_batched<M, S, C>(
    runtime: &LiveConstrainedRuntime,
    model: &mut M,
    requests: &[BatchedConstrainedRequest<'_>],
    sink: &mut S,
    control: &mut C,
) -> Result<Vec<ConstrainedDecodeResult>, ConstrainedDecoderError>
where
    M: ConstrainedLogitModel,
    S: ConstrainedEventSink,
    C: DecodeStepControl,
{
    if requests.is_empty() {
        return Err(ConstrainedDecoderError::InvalidRequest("empty batch"));
    }
    let mut seen_ids = BTreeSet::new();
    let mut max_positions_list = Vec::with_capacity(requests.len());
    for req in requests {
        if !seen_ids.insert(req.request_id) {
            return Err(ConstrainedDecoderError::InvalidRequest(
                "duplicate request_id in batch",
            ));
        }
        max_positions_list.push(validate_request_preflight(
            runtime,
            req.prompt,
            req.constraint,
            req.options,
            req.budget,
            model.vocab_size(),
        )?);
    }

    let mut cleanup = BatchSlotCleanup {
        model,
        slots: vec![None; requests.len()],
    };
    for (idx, &max_pos) in max_positions_list.iter().enumerate() {
        let sid = cleanup.model.open_private_slot(max_pos as usize)?;
        cleanup.slots[idx] = Some(sid);
    }

    struct RowState<'a> {
        prompt_cursor: usize,
        decode_step: usize,
        json_state: crate::grammar::runtime::JsonState<'a>,
        utf8: Utf8StreamTracker,
        emitted_tokens: Vec<u32>,
        pending_logits: Option<Vec<f32>>,
        forward_positions: u64,
        projected_logits: u64,
        mask_charge: u64,
        premature_eos_suppressions: u64,
        control_token_suppressions: u64,
        partial_utf8_steps: u64,
        completed: Option<ConstrainedDecodeResult>,
    }

    let mut rows: Vec<RowState<'_>> = requests
        .iter()
        .map(|req| RowState {
            prompt_cursor: 0,
            decode_step: 0,
            json_state: req.constraint.program.initial_state(),
            utf8: Utf8StreamTracker::new(),
            emitted_tokens: Vec::new(),
            pending_logits: None,
            forward_positions: 0,
            projected_logits: 0,
            mask_charge: 0,
            premature_eos_suppressions: 0,
            control_token_suppressions: 0,
            partial_utf8_steps: 0,
            completed: None,
        })
        .collect();

    loop {
        let mut any_active = false;
        for (idx, req) in requests.iter().enumerate() {
            if rows[idx].completed.is_some() {
                continue;
            }
            any_active = true;
            let sid = cleanup.slots[idx].ok_or(ConstrainedDecoderError::InvalidPrivateSlot)?;

            // Phase 1: prefill one prompt token per tick until ready to decode.
            if rows[idx].prompt_cursor < req.prompt.prompt_tokens().len() {
                let p_idx = rows[idx].prompt_cursor;
                if let Some(kind) = control.prefill_checkpoint(p_idx) {
                    return Err(ConstrainedDecoderError::Cancelled(kind));
                }
                let tok = req.prompt.prompt_tokens()[p_idx];
                let is_last = p_idx + 1 == req.prompt.prompt_tokens().len();
                let maybe_logits = cleanup.model.forward_slot(
                    sid,
                    tok,
                    is_last,
                    EagerBoundary::Prompt(p_idx),
                    control,
                )?;
                rows[idx].prompt_cursor += 1;
                rows[idx].forward_positions += 1;
                if is_last {
                    let logits = maybe_logits.ok_or(ConstrainedDecoderError::InvalidLogits(
                        "final prompt position must project logits",
                    ))?;
                    rows[idx].projected_logits += NANBEIGE_VOCAB_SIZE as u64;
                    rows[idx].pending_logits = Some(logits);
                } else if maybe_logits.is_some() {
                    return Err(ConstrainedDecoderError::InvalidLogits(
                        "non-final prompt token must not project logits",
                    ));
                }
                continue;
            }

            // Phase 2: select one constrained token and advance private state.
            let step = rows[idx].decode_step;
            if let Some(kind) = control.checkpoint(step) {
                return Err(ConstrainedDecoderError::Cancelled(kind));
            }
            let step_charge = runtime
                .vocab_oracle
                .trie()
                .node_count()
                .min(req.budget.mask_limits.max_trie_node_visits)
                as u64;
            rows[idx].mask_charge = rows[idx]
                .mask_charge
                .checked_add(step_charge)
                .filter(|&c| c <= req.budget.max_total_mask_node_visits)
                .ok_or(ConstrainedDecoderError::BudgetExceeded("mask work"))?;

            let logits = rows[idx]
                .pending_logits
                .take()
                .ok_or(ConstrainedDecoderError::InvalidLogits("missing row logits"))?;
            let (selected, legal_count, eos_legal, suppressed_eos, suppressed_ctrl) =
                build_and_select_step(
                    runtime,
                    &rows[idx].json_state,
                    &rows[idx].utf8,
                    &logits,
                    req.options,
                    req.budget,
                    step,
                    control,
                )?;
            if suppressed_eos {
                rows[idx].premature_eos_suppressions += 1;
            }
            if suppressed_ctrl {
                rows[idx].control_token_suppressions += 1;
            }
            if let Some(kind) = control.checkpoint(step) {
                return Err(ConstrainedDecoderError::Cancelled(kind));
            }

            rows[idx].emitted_tokens.push(selected);
            if selected == runtime.eos_token_id {
                if rows[idx].utf8.pending_utf8_bytes() != 0 || !rows[idx].json_state.is_accepting()
                {
                    return Err(ConstrainedDecoderError::PrematureEosRejected { step });
                }
                let json =
                    String::from_utf8(rows[idx].utf8.raw_bytes().to_vec()).map_err(|_| {
                        ConstrainedDecoderError::CompletionOracleRejected(
                            "batched output is not valid UTF-8".to_owned(),
                        )
                    })?;
                IndependentJsonPrefixOracle::validate_complete(&json, req.constraint)?;
                sink.on_token(ConstrainedStreamEvent {
                    request_id: req.request_id,
                    step_index: step,
                    token_id: selected,
                    is_eos: true,
                    raw_delta_bytes: Vec::new(),
                    valid_utf8_prefix_len: rows[idx].utf8.valid_utf8_prefix_len(),
                    pending_utf8_bytes: 0,
                    grammar_accepting: true,
                    legal_token_count: legal_count,
                    eos_was_legal: eos_legal,
                })
                .map_err(ConstrainedDecoderError::StreamSink)?;
                if let Some(id) = cleanup.slots[idx].take() {
                    cleanup.model.release_slot(id);
                }
                rows[idx].completed = Some(ConstrainedDecodeResult {
                    request_id: req.request_id,
                    invocation_digest: req.prompt.invocation_digest(),
                    token_ids: std::mem::take(&mut rows[idx].emitted_tokens),
                    json,
                    forward_positions: rows[idx].forward_positions,
                    projected_logits: rows[idx].projected_logits,
                    mask_node_visit_charge: rows[idx].mask_charge,
                    premature_eos_suppressions: rows[idx].premature_eos_suppressions,
                    control_token_suppressions: rows[idx].control_token_suppressions,
                    partial_utf8_steps: rows[idx].partial_utf8_steps,
                    validated_seal: (),
                });
                continue;
            }

            let delta = runtime
                .vocab_oracle
                .trie()
                .token_bytes(selected)
                .filter(|b| !b.is_empty())
                .ok_or(ConstrainedDecoderError::IllegalTransition(
                    "selected non-EOS token emitted zero bytes",
                ))?;
            if !rows[idx].json_state.consume_bytes(delta) {
                return Err(ConstrainedDecoderError::IllegalTransition(
                    "selected token rejected by executable grammar",
                ));
            }
            rows[idx].utf8.push_bytes(delta)?;
            if rows[idx].utf8.pending_utf8_bytes() > 0 {
                rows[idx].partial_utf8_steps += 1;
            }
            if req.options.require_independent_prefix_oracle {
                IndependentJsonPrefixOracle::validate_prefix(rows[idx].utf8.raw_bytes()).map_err(
                    |reason| ConstrainedDecoderError::PrefixOracleRejected { step, reason },
                )?;
            }
            sink.on_token(ConstrainedStreamEvent {
                request_id: req.request_id,
                step_index: step,
                token_id: selected,
                is_eos: false,
                raw_delta_bytes: delta.to_vec(),
                valid_utf8_prefix_len: rows[idx].utf8.valid_utf8_prefix_len(),
                pending_utf8_bytes: rows[idx].utf8.pending_utf8_bytes(),
                grammar_accepting: rows[idx].json_state.is_accepting(),
                legal_token_count: legal_count,
                eos_was_legal: eos_legal,
            })
            .map_err(ConstrainedDecoderError::StreamSink)?;

            if step + 1 == req.budget.max_new_tokens {
                return Err(ConstrainedDecoderError::BudgetExceeded(
                    "output tokens before EOS",
                ));
            }

            let next_logits = cleanup
                .model
                .forward_slot(
                    sid,
                    selected,
                    true,
                    EagerBoundary::Feedback(step + 1),
                    control,
                )?
                .ok_or(ConstrainedDecoderError::InvalidLogits(
                    "batched feedback step must project logits",
                ))?;
            rows[idx].forward_positions += 1;
            rows[idx].projected_logits += NANBEIGE_VOCAB_SIZE as u64;
            rows[idx].decode_step += 1;
            rows[idx].pending_logits = Some(next_logits);
        }

        if !any_active {
            break;
        }
    }

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(
            row.completed
                .ok_or(ConstrainedDecoderError::IllegalTransition(
                    "batch row exited without validated result",
                ))?,
        );
    }
    Ok(out)
}
