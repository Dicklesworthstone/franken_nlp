//! G5 exact shared-prefix text decoding with private continuations, versioned
//! immutable attention pages, typed prefix keys, completion fences, and
//! explicit logical-release vs physical-reuse accounting (FrankenOS UCR-38).
//!
//! Builds directly on [`crate::shared_model_store`] and preserves the separate
//! [`BuildAuthorization`] and [`SharedArtifactMapping`] admission requirements:
//! no prefix page may be allocated, shared, or decoded without an active
//! admission grant and valid build authorization.

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::native_engine::decode::{DecodeCancellationKind, DecodeStepControl};
use crate::shared_model_store::{
    ArtifactDigest, BoundGenerationIdentity, BuildAuthorization, QUALIFIED_TEXT_DRIVER_PROFILE,
    SharedArtifactMapping, SharedStoreError,
};

/// Schema version stamped onto every immutable attention page.
pub const SHARED_PREFIX_PAGE_SCHEMA_VERSION: u32 = 1;

/// Explicit role tag bound to every token in a prefix decision.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
#[repr(u8)]
pub enum TokenRole {
    /// Trusted system prompt token.
    System = 1,
    /// User prompt token.
    User = 2,
    /// Assistant continuation token.
    Assistant = 3,
    /// Tool output token.
    Tool = 4,
}

/// Role- and position-tagged token participating in exact prefix identity.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct RoleTaggedToken {
    /// Trust/role boundary tag.
    pub role: TokenRole,
    /// Vocabulary token ID.
    pub token_id: u32,
    /// Logical sequence position (`0..seq_len`).
    pub position: u32,
}

/// Attention mask configuration bound into the prefix key and reduction.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub enum AttentionMaskKind {
    /// Standard causal lower-triangular mask (`j <= i`).
    Causal,
    /// Causal sliding window of width `window_size` (`i - j < window_size`).
    SlidingWindow {
        /// Maximum inclusive lookback window (>= 1).
        window_size: u32,
    },
    /// Bidirectional within `[0, prefix_len)` and causal thereafter.
    PrefixBidirectional {
        /// Number of leading positions visible bidirectionally.
        prefix_len: u32,
    },
}

/// Deterministic numeric route bound into the prefix key.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub enum PrefixNumericRoute {
    /// BF16-cast deterministic G5 route (quantized activations + F32 logit export).
    Bf16DeterministicV1,
    /// Full F32 deterministic reference route (strictly separate cache domain).
    F32ReferenceV1,
}

impl PrefixNumericRoute {
    /// Stable wire tag included in typed prefix hashes.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Bf16DeterministicV1 => "bf16-deterministic-v1",
            Self::F32ReferenceV1 => "f32-reference-v1",
        }
    }
}

/// Caller-supplied sharing authority domain. Changing any field forces a cache miss.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct SharingAuthority {
    /// Tenant or isolation boundary identifier.
    pub tenant_scope: String,
    /// Policy epoch under which sharing is authorized.
    pub policy_epoch: u64,
    /// Cryptographic digest of the caller's sharing policy/capability.
    pub authority_digest: ArtifactDigest,
}

/// Monotone cache generation bumped on every [`G5SharedPrefixDecoder::reset`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct PrefixGeneration(pub u64);

/// Exact typed prefix key binding model, tokenizer, grammar, sharing authority,
/// generation, numeric route, attention mask, and role/position-tagged tokens.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypedPrefixKey {
    /// Pinned artifact digest.
    pub model_digest: ArtifactDigest,
    /// Pinned tokenizer digest.
    pub tokenizer_digest: ArtifactDigest,
    /// Pinned grammar binding digest.
    pub grammar_digest: ArtifactDigest,
    /// Sharing authority domain.
    pub sharing_authority: SharingAuthority,
    /// Cache generation when this key was constructed.
    pub generation: PrefixGeneration,
    /// Deterministic numeric route.
    pub numeric_route: PrefixNumericRoute,
    /// Attention mask semantics.
    pub mask: AttentionMaskKind,
    /// Exact role- and position-tagged prefix tokens.
    pub tokens: Vec<RoleTaggedToken>,
    /// Canonical domain-separated SHA-256 over all fields above.
    pub key_digest: ArtifactDigest,
}

impl TypedPrefixKey {
    /// Construct a canonical typed prefix key with domain-separated SHA-256.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build(
        model_digest: ArtifactDigest,
        identity: &BoundGenerationIdentity,
        sharing_authority: SharingAuthority,
        generation: PrefixGeneration,
        numeric_route: PrefixNumericRoute,
        mask: AttentionMaskKind,
        tokens: Vec<RoleTaggedToken>,
    ) -> Self {
        let tokenizer_digest = identity.tokenizer.tokenizer_digest;
        let grammar_digest = identity.grammar.binding_digest();
        let mut h = Sha256::new();
        h.update(b"fnlp-ucr38-g5-prefix-key-v1\0");
        h.update(model_digest.as_bytes());
        h.update(tokenizer_digest.as_bytes());
        h.update(grammar_digest.as_bytes());
        h.update((sharing_authority.tenant_scope.len() as u64).to_le_bytes());
        h.update(sharing_authority.tenant_scope.as_bytes());
        h.update(sharing_authority.policy_epoch.to_le_bytes());
        h.update(sharing_authority.authority_digest.as_bytes());
        h.update(generation.0.to_le_bytes());
        h.update((numeric_route.tag().len() as u64).to_le_bytes());
        h.update(numeric_route.tag().as_bytes());
        match mask {
            AttentionMaskKind::Causal => h.update([1u8]),
            AttentionMaskKind::SlidingWindow { window_size } => {
                h.update([2u8]);
                h.update(window_size.to_le_bytes());
            }
            AttentionMaskKind::PrefixBidirectional { prefix_len } => {
                h.update([3u8]);
                h.update(prefix_len.to_le_bytes());
            }
        }
        h.update((tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            h.update([t.role as u8]);
            h.update(t.token_id.to_le_bytes());
            h.update(t.position.to_le_bytes());
        }
        let raw = h.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&raw);
        Self {
            model_digest,
            tokenizer_digest,
            grammar_digest,
            sharing_authority,
            generation,
            numeric_route,
            mask,
            tokens,
            key_digest: ArtifactDigest::from_bytes(arr),
        }
    }
}

/// Versioned, immutable attention-page payload storing KV vectors for a fixed
/// contiguous slice of prefix positions.
#[derive(Clone, Debug, PartialEq)]
pub struct ImmutableAttentionPage {
    /// Schema version (`SHARED_PREFIX_PAGE_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Unique page identifier.
    pub page_id: u64,
    /// Physical backing slot index in the page pool.
    pub slot_id: usize,
    /// Generation at which this page was materialized.
    pub generation: PrefixGeneration,
    /// Maximum tokens this page slot can store.
    pub page_capacity_tokens: usize,
    /// Number of populated positions (`1..=page_capacity_tokens`).
    pub filled_tokens: usize,
    /// Starting logical position represented by index 0 of this page.
    pub start_position: u32,
    /// Immutable key vectors (`filled_tokens` entries of length `hidden_dim`).
    pub keys: Vec<Vec<f32>>,
    /// Immutable value vectors (`filled_tokens` entries of length `hidden_dim`).
    pub values: Vec<Vec<f32>>,
    /// Exact byte size accounted for this physical page slot.
    pub page_bytes: u64,
    /// Bit-exact SHA-256 over schema version + KV float bits.
    pub content_digest: ArtifactDigest,
}

impl ImmutableAttentionPage {
    /// Returns `true` when this page has spare capacity (`filled_tokens < page_capacity_tokens`).
    #[must_use]
    pub const fn is_partially_filled(&self) -> bool {
        self.filled_tokens < self.page_capacity_tokens
    }
}

/// Completion fence token proving a retired slot is quiescent before physical reuse.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct CompletionFenceId(pub u64);

/// Explicit lifecycle trace distinguishing logical release from physical reuse.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PrefixLifecycleEvent {
    /// A physical page slot was freshly allocated for an immutable prefix page.
    PageAllocated {
        /// Page identifier.
        page_id: u64,
        /// Physical slot index.
        slot_id: usize,
        /// Active generation.
        generation: PrefixGeneration,
        /// Accounted byte size of the slot.
        bytes: u64,
        /// Filled token count (`<= page_capacity_tokens`).
        filled_tokens: usize,
    },
    /// A cached immutable prefix chain satisfied a request exactly.
    PrefixHit {
        /// Prefix key digest matched.
        key_digest: ArtifactDigest,
        /// Number of shared prefix pages reused.
        page_count: usize,
        /// Number of shared tokens reused.
        shared_tokens: usize,
    },
    /// A request missed the shared prefix cache and materialized fresh pages.
    PrefixMiss {
        /// Prefix key digest that missed.
        key_digest: ArtifactDigest,
        /// Diagnostic reason for the miss.
        reason: String,
    },
    /// A private continuation forked from a shared prefix (possibly ending on a
    /// partially filled page).
    ContinuationForked {
        /// Session identifier.
        session_id: u64,
        /// Shared prefix length in tokens.
        shared_prefix_tokens: usize,
        /// Whether the terminal shared page was partially filled.
        forked_on_partial_page: bool,
        /// Private continuation bytes reserved exclusively for this session.
        private_bytes: u64,
    },
    /// A session logically released its hold on shared prefix pages (on completion
    /// or cancellation), emitting a completion fence ID.
    LogicalRelease {
        /// Session identifier releasing its hold.
        session_id: u64,
        /// Generation of the released prefix.
        generation: PrefixGeneration,
        /// Active users still holding pages after this logical release.
        remaining_active_users: usize,
        /// Completion fence issued for this release.
        fence_id: CompletionFenceId,
        /// Whether this release followed mid-decode cancellation.
        cancelled: bool,
    },
    /// Completion fence satisfied (`remaining_active_users == 0`), marking
    /// retired slots eligible for physical reuse.
    FenceCompleted {
        /// Completed fence identifier.
        fence_id: CompletionFenceId,
        /// Number of retired physical slots now eligible for reuse.
        retired_slots_ready: usize,
    },
    /// A previously logically released and fenced physical slot was physically
    /// reused for a new page.
    PhysicalReuse {
        /// Previous page ID occupying the slot.
        old_page_id: u64,
        /// New page ID assigned to the slot.
        new_page_id: u64,
        /// Physical slot index reused.
        slot_id: usize,
        /// Generation of the retired page.
        old_generation: PrefixGeneration,
        /// Generation of the newly written page.
        new_generation: PrefixGeneration,
        /// Bytes reclaimed and reassigned without growing physical pool memory.
        reused_bytes: u64,
    },
    /// Cache reset advanced generation and logically retired all prior entries.
    CacheReset {
        /// Generation before reset.
        old_generation: PrefixGeneration,
        /// Generation after reset.
        new_generation: PrefixGeneration,
        /// Number of prefix entries retired.
        retired_entries: usize,
    },
}

/// Explicit memory and reuse accounting snapshot for [`G5SharedPrefixDecoder`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefixAllocationSnapshot {
    /// Bytes currently held by live shared immutable attention pages.
    pub shared_page_bytes: u64,
    /// Bytes currently held by active private continuation buffers.
    pub private_continuation_bytes: u64,
    /// Bytes in retired slots awaiting physical reuse (freed logically, fenced).
    pub retired_reusable_bytes: u64,
    /// Cumulative bytes allocated across fresh physical slots.
    pub total_allocated_bytes: u64,
    /// Cumulative bytes physically reused from fenced retired slots.
    pub total_reused_bytes: u64,
    /// Number of physical slots ever allocated.
    pub physical_slots_allocated: usize,
    /// Number of times a retired fenced slot was physically reused.
    pub physical_slot_reuses: u64,
    /// Number of active live continuation sessions.
    pub active_sessions: usize,
    /// Total exact prefix cache hits.
    pub cache_hits: u64,
    /// Total prefix cache misses.
    pub cache_misses: u64,
}

/// Errors returned by [`G5SharedPrefixDecoder`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SharedPrefixError {
    /// Underlying shared-store or build-authorization failure.
    Store(SharedStoreError),
    /// Invalid configuration (e.g., zero page capacity or empty prefix).
    InvalidConfig {
        /// Diagnostic detail.
        detail: String,
    },
    /// A prefix handle or continuation referenced a generation invalidated by reset.
    StaleGeneration {
        /// Generation carried by the stale handle.
        handle_generation: PrefixGeneration,
        /// Current live decoder generation.
        current_generation: PrefixGeneration,
    },
    /// Prefix positions were not strictly `0..tokens.len()`.
    NonContiguousPositions {
        /// Expected position index.
        expected: u32,
        /// Observed position index.
        observed: u32,
    },
    /// Cooperative mid-decode cancellation stopped continuation cleanly.
    Cancelled {
        /// Cancellation kind.
        kind: DecodeCancellationKind,
        /// Emitted suffix tokens prior to cancellation.
        emitted_suffix_tokens: Vec<u32>,
        /// Emitted bit-exact logit digests prior to cancellation.
        emitted_logit_digests: Vec<ArtifactDigest>,
    },
}

impl fmt::Display for SharedPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(err) => err.fmt(f),
            Self::InvalidConfig { detail } => write!(f, "invalid G5 prefix config: {detail}"),
            Self::StaleGeneration {
                handle_generation,
                current_generation,
            } => write!(
                f,
                "stale prefix generation {} rejected (current generation is {})",
                handle_generation.0, current_generation.0
            ),
            Self::NonContiguousPositions { expected, observed } => write!(
                f,
                "prefix positions must be contiguous: expected {expected}, observed {observed}"
            ),
            Self::Cancelled {
                kind,
                emitted_suffix_tokens,
                ..
            } => write!(
                f,
                "G5 continuation cancelled ({kind:?}) after {} suffix tokens",
                emitted_suffix_tokens.len()
            ),
        }
    }
}

impl Error for SharedPrefixError {}

impl From<SharedStoreError> for SharedPrefixError {
    fn from(value: SharedStoreError) -> Self {
        Self::Store(value)
    }
}

/// Handle to a validated, immutable shared prefix materialized as versioned
/// attention pages.
#[derive(Clone, Debug)]
pub struct SharedPrefixHandle {
    /// Exact typed prefix key.
    pub key: TypedPrefixKey,
    /// Ordered immutable attention pages spanning `0..key.tokens.len()`.
    pub pages: Vec<Arc<ImmutableAttentionPage>>,
    /// Whether this handle was satisfied by an exact cache hit (`true`) or fresh materialization (`false`).
    pub cache_hit: bool,
    /// Last-position hidden logits ready for suffix continuation.
    last_prefix_logits: Vec<f32>,
}

impl SharedPrefixHandle {
    /// Returns `true` if the final page in this prefix is partially filled.
    #[must_use]
    pub fn ends_on_partial_page(&self) -> bool {
        self.pages.last().is_some_and(|p| p.is_partially_filled())
    }

    /// Number of pages spanned by this prefix.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }
}

/// Bit-exact continuation output with parity digests and allocation evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixContinuationOutput {
    /// Unique session identifier.
    pub session_id: u64,
    /// Exact generated suffix token IDs.
    pub suffix_tokens: Vec<u32>,
    /// Per-step bit-exact SHA-256 digests of the `f32` logit vectors (`to_bits()`).
    pub step_logit_digests: Vec<ArtifactDigest>,
    /// Per-step raw `f32` bit vectors (for exact parity inspection).
    pub step_logit_bits: Vec<Vec<u32>>,
    /// Completion fence emitted upon logical release of the session.
    pub release_fence: CompletionFenceId,
    /// Whether the prefix was served from the shared cache.
    pub prefix_cache_hit: bool,
}

#[derive(Clone)]
struct CachedPrefixEntry {
    key: TypedPrefixKey,
    pages: Vec<Arc<ImmutableAttentionPage>>,
    last_prefix_logits: Vec<f32>,
    active_users: usize,
}

struct RetiredSlot {
    slot_id: usize,
    old_page_id: u64,
    old_generation: PrefixGeneration,
    bytes: u64,
}

/// Configuration for [`G5SharedPrefixDecoder`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct G5PrefixDecoderConfig {
    /// Fixed token capacity of each immutable attention page (e.g., 4).
    pub page_capacity_tokens: usize,
    /// Hidden width of the deterministic G5 decoder attention state.
    pub hidden_dim: usize,
    /// Deterministic output vocabulary size (subset of real pinned token IDs).
    pub vocab_size: usize,
}

impl Default for G5PrefixDecoderConfig {
    fn default() -> Self {
        Self {
            page_capacity_tokens: 4,
            hidden_dim: 16,
            vocab_size: 16,
        }
    }
}

/// G5 exact shared-prefix decoder with versioned immutable attention pages,
/// private suffix continuations, explicit allocation accounting, and completion
/// fences.
pub struct G5SharedPrefixDecoder {
    config: G5PrefixDecoderConfig,
    output_vocab: Vec<u32>,
    generation: PrefixGeneration,
    next_page_id: u64,
    next_session_id: u64,
    next_fence_id: u64,
    next_slot_id: usize,
    /// Active shared prefix entries indexed by canonical `key_digest`.
    entries: BTreeMap<ArtifactDigest, CachedPrefixEntry>,
    /// Fenced retired slots eligible for physical reuse on future misses.
    retired_reusable_slots: VecDeque<RetiredSlot>,
    /// Allocation & reuse accounting.
    accounting: PrefixAllocationSnapshot,
    /// Full chronological lifecycle trace (allocation, hits/misses, forks,
    /// logical releases, completion fences, physical reuses, resets).
    trace: Vec<PrefixLifecycleEvent>,
}

impl G5SharedPrefixDecoder {
    /// Create a new G5 shared-prefix decoder with deterministic token vocabulary.
    pub fn new(
        config: G5PrefixDecoderConfig,
        output_vocab: Vec<u32>,
    ) -> Result<Self, SharedPrefixError> {
        if config.page_capacity_tokens == 0 || config.hidden_dim == 0 || output_vocab.is_empty() {
            return Err(SharedPrefixError::InvalidConfig {
                detail: "page_capacity_tokens, hidden_dim, and output_vocab must be non-zero"
                    .to_owned(),
            });
        }
        Ok(Self {
            config: G5PrefixDecoderConfig {
                vocab_size: output_vocab.len(),
                ..config
            },
            output_vocab,
            generation: PrefixGeneration(1),
            next_page_id: 1,
            next_session_id: 1,
            next_fence_id: 1,
            next_slot_id: 0,
            entries: BTreeMap::new(),
            retired_reusable_slots: VecDeque::new(),
            accounting: PrefixAllocationSnapshot::default(),
            trace: Vec::new(),
        })
    }

    /// Current live cache generation.
    #[must_use]
    pub const fn current_generation(&self) -> PrefixGeneration {
        self.generation
    }

    /// Snapshot of current allocation, retirement, and reuse accounting.
    #[must_use]
    pub const fn allocation_snapshot(&self) -> PrefixAllocationSnapshot {
        self.accounting
    }

    /// Chronological lifecycle trace (distinguishing logical release from physical reuse).
    #[must_use]
    pub fn lifecycle_trace(&self) -> &[PrefixLifecycleEvent] {
        &self.trace
    }

    /// Verify mapping admission + separate build authorization before any G5 work.
    fn verify_authority(
        mapping: &SharedArtifactMapping,
        build_auth: &BuildAuthorization,
        identity: &BoundGenerationIdentity,
    ) -> Result<(), SharedPrefixError> {
        mapping.verify_admission_active()?;
        build_auth.verify_for(
            mapping.model_id(),
            mapping.digest(),
            &identity.decoder.decoder_profile,
        )?;
        if identity.decoder.decoder_profile != QUALIFIED_TEXT_DRIVER_PROFILE {
            return Err(SharedPrefixError::Store(
                SharedStoreError::DriverUnavailable {
                    profile: identity.decoder.decoder_profile.clone(),
                    reason: "G5 decoder requires qualified driver profile".to_owned(),
                },
            ));
        }
        Ok(())
    }

    /// Prepare or reuse an exact shared prefix across versioned immutable
    /// attention pages.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_shared_prefix(
        &mut self,
        mapping: &SharedArtifactMapping,
        build_auth: &BuildAuthorization,
        identity: &BoundGenerationIdentity,
        sharing_authority: SharingAuthority,
        numeric_route: PrefixNumericRoute,
        mask: AttentionMaskKind,
        tokens: Vec<RoleTaggedToken>,
    ) -> Result<SharedPrefixHandle, SharedPrefixError> {
        Self::verify_authority(mapping, build_auth, identity)?;
        if tokens.is_empty() {
            return Err(SharedPrefixError::InvalidConfig {
                detail: "prefix tokens must be non-empty".to_owned(),
            });
        }
        for (idx, tok) in tokens.iter().enumerate() {
            let expected = u32::try_from(idx).unwrap_or(u32::MAX);
            if tok.position != expected {
                return Err(SharedPrefixError::NonContiguousPositions {
                    expected,
                    observed: tok.position,
                });
            }
        }
        if let AttentionMaskKind::SlidingWindow { window_size } = mask
            && window_size == 0
        {
            return Err(SharedPrefixError::InvalidConfig {
                detail: "sliding window size must be >= 1".to_owned(),
            });
        }

        let key = TypedPrefixKey::build(
            mapping.digest(),
            identity,
            sharing_authority,
            self.generation,
            numeric_route,
            mask,
            tokens,
        );

        if let Some(existing) = self.entries.get(&key.key_digest)
            && existing.key == key
        {
            self.accounting.cache_hits += 1;
            self.trace.push(PrefixLifecycleEvent::PrefixHit {
                key_digest: key.key_digest,
                page_count: existing.pages.len(),
                shared_tokens: key.tokens.len(),
            });
            return Ok(SharedPrefixHandle {
                key,
                pages: existing.pages.clone(),
                cache_hit: true,
                last_prefix_logits: existing.last_prefix_logits.clone(),
            });
        }

        // Cache miss -> materialize deterministic immutable attention pages.
        self.accounting.cache_misses += 1;
        let miss_reason = if self.entries.is_empty() {
            "cold_prefix_cache".to_owned()
        } else {
            "typed_prefix_key_mismatch".to_owned()
        };
        self.trace.push(PrefixLifecycleEvent::PrefixMiss {
            key_digest: key.key_digest,
            reason: miss_reason,
        });

        let (all_k, all_v, last_logits) = compute_prefix_kv_and_logits(
            &key.tokens,
            mapping.digest(),
            numeric_route,
            mask,
            self.config.hidden_dim,
            &self.output_vocab,
        );

        let page_cap = self.config.page_capacity_tokens;
        let page_bytes = u64::try_from(page_cap * self.config.hidden_dim * 2 * 4).unwrap_or(0);
        let mut pages = Vec::new();
        let mut offset = 0usize;
        while offset < key.tokens.len() {
            let end = (offset + page_cap).min(key.tokens.len());
            let page_keys = all_k[offset..end].to_vec();
            let page_values = all_v[offset..end].to_vec();
            let filled_tokens = end - offset;
            let page_id = self.next_page_id;
            self.next_page_id += 1;

            let slot_id = if let Some(retired) = self.retired_reusable_slots.pop_front() {
                self.accounting.retired_reusable_bytes = self
                    .accounting
                    .retired_reusable_bytes
                    .saturating_sub(retired.bytes);
                self.accounting.shared_page_bytes =
                    self.accounting.shared_page_bytes.saturating_add(page_bytes);
                self.accounting.total_reused_bytes = self
                    .accounting
                    .total_reused_bytes
                    .saturating_add(page_bytes);
                self.accounting.physical_slot_reuses += 1;
                self.trace.push(PrefixLifecycleEvent::PhysicalReuse {
                    old_page_id: retired.old_page_id,
                    new_page_id: page_id,
                    slot_id: retired.slot_id,
                    old_generation: retired.old_generation,
                    new_generation: self.generation,
                    reused_bytes: page_bytes,
                });
                retired.slot_id
            } else {
                let slot_id = self.next_slot_id;
                self.next_slot_id += 1;
                self.accounting.physical_slots_allocated += 1;
                self.accounting.shared_page_bytes =
                    self.accounting.shared_page_bytes.saturating_add(page_bytes);
                self.accounting.total_allocated_bytes = self
                    .accounting
                    .total_allocated_bytes
                    .saturating_add(page_bytes);
                self.trace.push(PrefixLifecycleEvent::PageAllocated {
                    page_id,
                    slot_id,
                    generation: self.generation,
                    bytes: page_bytes,
                    filled_tokens,
                });
                slot_id
            };

            let content_digest = hash_attention_page(
                SHARED_PREFIX_PAGE_SCHEMA_VERSION,
                offset as u32,
                &page_keys,
                &page_values,
            );
            pages.push(Arc::new(ImmutableAttentionPage {
                schema_version: SHARED_PREFIX_PAGE_SCHEMA_VERSION,
                page_id,
                slot_id,
                generation: self.generation,
                page_capacity_tokens: page_cap,
                filled_tokens,
                start_position: u32::try_from(offset).unwrap_or(u32::MAX),
                keys: page_keys,
                values: page_values,
                page_bytes,
                content_digest,
            }));
            offset = end;
        }

        self.entries.insert(
            key.key_digest,
            CachedPrefixEntry {
                key: key.clone(),
                pages: pages.clone(),
                last_prefix_logits: last_logits.clone(),
                active_users: 0,
            },
        );

        Ok(SharedPrefixHandle {
            key,
            pages,
            cache_hit: false,
            last_prefix_logits: last_logits,
        })
    }

    /// Execute a private suffix continuation forked from a [`SharedPrefixHandle`].
    ///
    /// - Rejects stale handles from older generations after [`Self::reset`].
    /// - Keeps all continuation KV state strictly private (even when forked from
    ///   a partially filled terminal page!).
    /// - Emits a [`PrefixLifecycleEvent::LogicalRelease`] and [`CompletionFenceId`]
    ///   on both normal completion and mid-decode cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_private_suffix<C: DecodeStepControl>(
        &mut self,
        mapping: &SharedArtifactMapping,
        build_auth: &BuildAuthorization,
        identity: &BoundGenerationIdentity,
        prefix: &SharedPrefixHandle,
        suffix_prompt: &[RoleTaggedToken],
        max_new_tokens: usize,
        control: &mut C,
    ) -> Result<PrefixContinuationOutput, SharedPrefixError> {
        Self::verify_authority(mapping, build_auth, identity)?;
        if prefix.key.generation != self.generation {
            return Err(SharedPrefixError::StaleGeneration {
                handle_generation: prefix.key.generation,
                current_generation: self.generation,
            });
        }
        // Verify each page in handle still matches current generation.
        for page in &prefix.pages {
            if page.generation != self.generation {
                return Err(SharedPrefixError::StaleGeneration {
                    handle_generation: page.generation,
                    current_generation: self.generation,
                });
            }
        }
        // Verify suffix prompt positions continue contiguously from prefix end.
        let prefix_len = prefix.key.tokens.len();
        for (idx, tok) in suffix_prompt.iter().enumerate() {
            let expected = u32::try_from(prefix_len + idx).unwrap_or(u32::MAX);
            if tok.position != expected {
                return Err(SharedPrefixError::NonContiguousPositions {
                    expected,
                    observed: tok.position,
                });
            }
        }

        let session_id = self.next_session_id;
        self.next_session_id += 1;
        let private_cap_tokens = suffix_prompt.len() + max_new_tokens;
        let private_bytes =
            u64::try_from(private_cap_tokens.max(1) * self.config.hidden_dim * 2 * 4).unwrap_or(0);

        if let Some(entry) = self.entries.get_mut(&prefix.key.key_digest) {
            entry.active_users += 1;
        }
        self.accounting.active_sessions += 1;
        self.accounting.private_continuation_bytes = self
            .accounting
            .private_continuation_bytes
            .saturating_add(private_bytes);
        self.trace.push(PrefixLifecycleEvent::ContinuationForked {
            session_id,
            shared_prefix_tokens: prefix_len,
            forked_on_partial_page: prefix.ends_on_partial_page(),
            private_bytes,
        });

        // Build read-only view of shared pages + strictly private suffix KV arrays.
        let mut private_k: Vec<Vec<f32>> = Vec::with_capacity(private_cap_tokens);
        let mut private_v: Vec<Vec<f32>> = Vec::with_capacity(private_cap_tokens);
        let mut last_logits = prefix.last_prefix_logits.clone();
        let mut emitted_suffix_tokens = Vec::with_capacity(max_new_tokens);
        let mut step_logit_digests = Vec::with_capacity(max_new_tokens);
        let mut step_logit_bits = Vec::with_capacity(max_new_tokens);

        // Prefill caller's private suffix prompt tokens.
        let mut cancel_err: Option<DecodeCancellationKind> = None;
        for (idx, tok) in suffix_prompt.iter().enumerate() {
            if let Some(kind) = control.prefill_checkpoint(idx) {
                cancel_err = Some(kind);
                break;
            }
            let (k_vec, v_vec, logits) = forward_position_over_pages(
                *tok,
                &prefix.pages,
                &private_k,
                &private_v,
                mapping.digest(),
                prefix.key.numeric_route,
                prefix.key.mask,
                self.config.hidden_dim,
                &self.output_vocab,
            );
            private_k.push(k_vec);
            private_v.push(v_vec);
            last_logits = logits;
        }

        // Autoregressive private suffix generation.
        if cancel_err.is_none() {
            for step in 0..max_new_tokens {
                if let Some(kind) = control.checkpoint(step) {
                    cancel_err = Some(kind);
                    break;
                }
                let bits: Vec<u32> = last_logits.iter().map(|v| v.to_bits()).collect();
                let digest = hash_u32_slice(&bits);
                let best_idx = greedy_argmax_deterministic(&last_logits);
                let next_tok_id = self.output_vocab[best_idx];
                emitted_suffix_tokens.push(next_tok_id);
                step_logit_digests.push(digest);
                step_logit_bits.push(bits);

                if step + 1 < max_new_tokens {
                    let next_pos =
                        u32::try_from(prefix_len + suffix_prompt.len() + step).unwrap_or(u32::MAX);
                    let tagged = RoleTaggedToken {
                        role: TokenRole::Assistant,
                        token_id: next_tok_id,
                        position: next_pos,
                    };
                    let (k_vec, v_vec, logits) = forward_position_over_pages(
                        tagged,
                        &prefix.pages,
                        &private_k,
                        &private_v,
                        mapping.digest(),
                        prefix.key.numeric_route,
                        prefix.key.mask,
                        self.config.hidden_dim,
                        &self.output_vocab,
                    );
                    private_k.push(k_vec);
                    private_v.push(v_vec);
                    last_logits = logits;
                }
            }
        }

        // Logical release + completion fence (runs identically on completion and cancellation).
        self.accounting.active_sessions = self.accounting.active_sessions.saturating_sub(1);
        self.accounting.private_continuation_bytes = self
            .accounting
            .private_continuation_bytes
            .saturating_sub(private_bytes);
        let remaining_users = if let Some(entry) = self.entries.get_mut(&prefix.key.key_digest) {
            entry.active_users = entry.active_users.saturating_sub(1);
            entry.active_users
        } else {
            0
        };
        let fence_id = CompletionFenceId(self.next_fence_id);
        self.next_fence_id += 1;
        self.trace.push(PrefixLifecycleEvent::LogicalRelease {
            session_id,
            generation: prefix.key.generation,
            remaining_active_users: remaining_users,
            fence_id,
            cancelled: cancel_err.is_some(),
        });

        if let Some(kind) = cancel_err {
            return Err(SharedPrefixError::Cancelled {
                kind,
                emitted_suffix_tokens,
                emitted_logit_digests: step_logit_digests,
            });
        }

        Ok(PrefixContinuationOutput {
            session_id,
            suffix_tokens: emitted_suffix_tokens,
            step_logit_digests,
            step_logit_bits,
            release_fence: fence_id,
            prefix_cache_hit: prefix.cache_hit,
        })
    }

    /// Execute a batch of continuations against the SAME or DIFFERENT shared
    /// prefixes, producing bit-exact invariant outputs regardless of batch order
    /// or page boundary placement.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_batch_private_suffixes<C: DecodeStepControl>(
        &mut self,
        mapping: &SharedArtifactMapping,
        build_auth: &BuildAuthorization,
        identity: &BoundGenerationIdentity,
        items: &[(&SharedPrefixHandle, &[RoleTaggedToken], usize)],
        controls: &mut [C],
    ) -> Vec<Result<PrefixContinuationOutput, SharedPrefixError>> {
        let mut results = Vec::with_capacity(items.len());
        for ((prefix, suffix_prompt, max_new), ctrl) in items.iter().zip(controls.iter_mut()) {
            results.push(self.continue_private_suffix(
                mapping,
                build_auth,
                identity,
                prefix,
                suffix_prompt,
                *max_new,
                ctrl,
            ));
        }
        results
    }

    /// Advance cache generation, logically retire all currently cached prefix
    /// entries, and complete the retirement fence once `active_sessions == 0`
    /// so their physical slots become eligible for reuse on future misses.
    pub fn reset(&mut self) -> CompletionFenceId {
        let old_gen = self.generation;
        let new_gen = PrefixGeneration(old_gen.0 + 1);
        self.generation = new_gen;

        let retired_entries = self.entries.len();
        let old_entries = std::mem::take(&mut self.entries);
        let mut slots_retired = 0usize;
        for (_, entry) in old_entries {
            for page in entry.pages {
                self.accounting.shared_page_bytes = self
                    .accounting
                    .shared_page_bytes
                    .saturating_sub(page.page_bytes);
                self.accounting.retired_reusable_bytes = self
                    .accounting
                    .retired_reusable_bytes
                    .saturating_add(page.page_bytes);
                self.retired_reusable_slots.push_back(RetiredSlot {
                    slot_id: page.slot_id,
                    old_page_id: page.page_id,
                    old_generation: old_gen,
                    bytes: page.page_bytes,
                });
                slots_retired += 1;
            }
        }

        let fence_id = CompletionFenceId(self.next_fence_id);
        self.next_fence_id += 1;
        self.trace.push(PrefixLifecycleEvent::CacheReset {
            old_generation: old_gen,
            new_generation: new_gen,
            retired_entries,
        });
        self.trace.push(PrefixLifecycleEvent::FenceCompleted {
            fence_id,
            retired_slots_ready: slots_retired,
        });
        fence_id
    }
}

// ---------------------------------------------------------------------------
// Strictly batch- and page-invariant deterministic G5 attention kernel
// ---------------------------------------------------------------------------

fn quantize_route(v: f32, route: PrefixNumericRoute) -> f32 {
    match route {
        PrefixNumericRoute::Bf16DeterministicV1 => {
            crate::native_engine::tensor::Bf16::from_f32(v).to_f32()
        }
        PrefixNumericRoute::F32ReferenceV1 => v,
    }
}

fn deterministic_token_kv(
    tok: RoleTaggedToken,
    model_digest: ArtifactDigest,
    route: PrefixNumericRoute,
    hidden_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    // Deterministic Q, K, V derived strictly from (model_digest, role, token_id, position, route).
    let mut seed_bytes = [0u8; 8];
    seed_bytes.copy_from_slice(&model_digest.as_bytes()[..8]);
    let base_seed = u64::from_le_bytes(seed_bytes)
        ^ (u64::from(tok.token_id).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(tok.role as u8).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (u64::from(tok.position + 1).wrapping_mul(0x94D0_49BB_1331_11EB));

    let mut q = Vec::with_capacity(hidden_dim);
    let mut k = Vec::with_capacity(hidden_dim);
    let mut v = Vec::with_capacity(hidden_dim);
    let mut s = base_seed;
    for dim in 0..hidden_dim {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z1 = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z2 = (z1 ^ (z1 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let z3 = z2 ^ (z2 >> 31);
        let fq = ((z1 >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        let fk = ((z2 >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        let fv = ((z3 >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        // Deterministic position phase modulation (RoPE-like) so sequences vary cleanly with position.
        let angle = (tok.position as f32 + 1.0) * 0.17 * ((dim + 1) as f32);
        let (sin_a, cos_a) = angle.sin_cos();
        q.push(quantize_route(fq * cos_a - fk * sin_a, route));
        k.push(quantize_route(fk * cos_a + fq * sin_a, route));
        v.push(quantize_route(fv, route));
    }
    (q, k, v)
}

fn position_visible(query_pos: usize, key_pos: usize, mask: AttentionMaskKind) -> bool {
    match mask {
        AttentionMaskKind::Causal => key_pos <= query_pos,
        AttentionMaskKind::SlidingWindow { window_size } => {
            key_pos <= query_pos && (query_pos - key_pos) < window_size as usize
        }
        AttentionMaskKind::PrefixBidirectional { prefix_len } => {
            key_pos <= query_pos
                || (query_pos < prefix_len as usize && key_pos < prefix_len as usize)
        }
    }
}

fn reduce_attention_invariant<'a, IK, IV>(
    query_pos: usize,
    q: &[f32],
    all_keys: IK,
    all_values: IV,
    route: PrefixNumericRoute,
    mask: AttentionMaskKind,
    hidden_dim: usize,
    output_vocab: &[u32],
    model_digest: ArtifactDigest,
) -> Vec<f32>
where
    IK: Iterator<Item = &'a [f32]>,
    IV: Iterator<Item = &'a [f32]>,
{
    let scale = 1.0_f32 / (hidden_dim as f32).sqrt();
    let pairs: Vec<(&[f32], &[f32])> = all_keys.zip(all_values).collect();
    let mut scores = Vec::with_capacity(pairs.len());
    let mut max_score = f32::NEG_INFINITY;

    // Strict logical-position order 0..len -> 100% invariant to page boundaries & batching!
    for (pos, (k, _)) in pairs.iter().enumerate() {
        if !position_visible(query_pos, pos, mask) {
            scores.push(f32::NEG_INFINITY);
            continue;
        }
        let mut dot = 0.0_f32;
        for d in 0..hidden_dim {
            dot += q[d] * k[d];
        }
        let s = dot * scale;
        if s > max_score {
            max_score = s;
        }
        scores.push(s);
    }

    let mut exp_scores = Vec::with_capacity(scores.len());
    let mut denom = 0.0_f32;
    for s in scores {
        if s == f32::NEG_INFINITY {
            exp_scores.push(0.0_f32);
        } else {
            let e = (s - max_score).exp();
            exp_scores.push(e);
            denom += e;
        }
    }
    let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

    let mut ctx = vec![0.0_f32; hidden_dim];
    for (e, (_, v)) in exp_scores.iter().zip(pairs.iter()) {
        let p = *e * inv_denom;
        for d in 0..hidden_dim {
            ctx[d] += p * v[d];
        }
    }
    for val in &mut ctx {
        *val = quantize_route(*val, route);
    }

    // Deterministic LM-head projection into f32 logits over `output_vocab`.
    let mut seed_bytes = [0u8; 8];
    seed_bytes.copy_from_slice(&model_digest.as_bytes()[8..16]);
    let head_seed = u64::from_le_bytes(seed_bytes);
    let mut logits = Vec::with_capacity(output_vocab.len());
    for (vi, &tok_id) in output_vocab.iter().enumerate() {
        let mut acc = 0.0_f32;
        let mut s = head_seed
            ^ (u64::from(tok_id).wrapping_mul(0xD1B5_4A32_D192_ED03))
            ^ (vi as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        for val in &ctx {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let w = quantize_route(
                ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0,
                route,
            );
            acc += *val * w;
        }
        logits.push(acc);
    }
    logits
}

fn compute_prefix_kv_and_logits(
    tokens: &[RoleTaggedToken],
    model_digest: ArtifactDigest,
    route: PrefixNumericRoute,
    mask: AttentionMaskKind,
    hidden_dim: usize,
    output_vocab: &[u32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>) {
    let mut all_q = Vec::with_capacity(tokens.len());
    let mut all_k = Vec::with_capacity(tokens.len());
    let mut all_v = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let (q, k, v) = deterministic_token_kv(tok, model_digest, route, hidden_dim);
        all_q.push(q);
        all_k.push(k);
        all_v.push(v);
    }
    let last_pos = tokens.len() - 1;
    let logits = reduce_attention_invariant(
        last_pos,
        &all_q[last_pos],
        all_k.iter().map(Vec::as_slice),
        all_v.iter().map(Vec::as_slice),
        route,
        mask,
        hidden_dim,
        output_vocab,
        model_digest,
    );
    (all_k, all_v, logits)
}

#[allow(clippy::too_many_arguments)]
fn forward_position_over_pages(
    tok: RoleTaggedToken,
    shared_pages: &[Arc<ImmutableAttentionPage>],
    private_k: &[Vec<f32>],
    private_v: &[Vec<f32>],
    model_digest: ArtifactDigest,
    route: PrefixNumericRoute,
    mask: AttentionMaskKind,
    hidden_dim: usize,
    output_vocab: &[u32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (q, k_new, v_new) = deterministic_token_kv(tok, model_digest, route, hidden_dim);
    let query_pos = tok.position as usize;

    // Chain shared pages (in exact logical order) + private suffix KV + current token KV.
    let key_iter = shared_pages
        .iter()
        .flat_map(|p| p.keys.iter().map(Vec::as_slice))
        .chain(private_k.iter().map(Vec::as_slice))
        .chain(std::iter::once(k_new.as_slice()));
    let val_iter = shared_pages
        .iter()
        .flat_map(|p| p.values.iter().map(Vec::as_slice))
        .chain(private_v.iter().map(Vec::as_slice))
        .chain(std::iter::once(v_new.as_slice()));

    let logits = reduce_attention_invariant(
        query_pos,
        &q,
        key_iter,
        val_iter,
        route,
        mask,
        hidden_dim,
        output_vocab,
        model_digest,
    );
    (k_new, v_new, logits)
}

fn greedy_argmax_deterministic(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

fn hash_u32_slice(bits: &[u32]) -> ArtifactDigest {
    let mut h = Sha256::new();
    h.update(b"fnlp-ucr38-logits-v1\0");
    for &b in bits {
        h.update(b.to_le_bytes());
    }
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    ArtifactDigest::from_bytes(arr)
}

fn hash_attention_page(
    schema_version: u32,
    start_position: u32,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
) -> ArtifactDigest {
    let mut h = Sha256::new();
    h.update(b"fnlp-ucr38-page-v1\0");
    h.update(schema_version.to_le_bytes());
    h.update(start_position.to_le_bytes());
    for row in keys {
        for &x in row {
            h.update(x.to_bits().to_le_bytes());
        }
    }
    for row in values {
        for &x in row {
            h.update(x.to_bits().to_le_bytes());
        }
    }
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    ArtifactDigest::from_bytes(arr)
}
