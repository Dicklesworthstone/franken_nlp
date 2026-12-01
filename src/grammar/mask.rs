//! Vocabulary-trie token masks over exact tokenizer-emitted bytes.
//!
//! The grammar compiler is intentionally tokenizer-independent.  This module
//! joins a compiled byte-state with the approved SentencePiece tokenizer only
//! at constrained-decoding time.  It never treats a raw SentencePiece piece
//! string as emitted text: every token is first decoded with a byte-fallback
//! probe already in the stream, preserving dummy-prefix whitespace behavior.
//!
//! The cache here is deliberately schema-only.  Its key has no document
//! component and it accepts only a [`SchemaMaskKey`], so source products must
//! remain in request-owned state rather than entering this cross-request map.

use std::{collections::BTreeMap, error::Error, fmt, ops::Range};

use crate::tokenizer::bpe::{DecodeBytesError, EncodeError, SpBpeTokenizer};

use super::compiler::MASK_BYTES_PER_STATE;

/// A fixed-width legal-token bitset.  The Nanbeige logit width is supplied by
/// the artifact/model authority, so the 37 padded non-token rows stay false.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseTokenMask {
    vocab_size: usize,
    bytes: Vec<u8>,
}

impl DenseTokenMask {
    /// Allocate an all-illegal vocabulary mask.
    #[must_use]
    pub fn empty(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            bytes: vec![0; vocab_size.div_ceil(8)],
        }
    }

    fn try_empty(vocab_size: usize) -> Result<Self, MaskOracleError> {
        let byte_len = vocab_size.div_ceil(8);
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_len).map_err(|_| MaskOracleError::AllocationRefused)?;
        bytes.resize(byte_len, 0);
        Ok(Self { vocab_size, bytes })
    }

    /// Width of the model-logit vector this mask applies to.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of bytes charged to cache admission.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Checked legal-bit update for one model-logit row.
    pub fn set_legal(&mut self, token_id: u32) -> Result<(), MaskOracleError> {
        let index = usize::try_from(token_id).map_err(|_| MaskOracleError::TokenOutOfRange {
            token_id,
            vocab_size: self.vocab_size,
        })?;
        if index >= self.vocab_size {
            return Err(MaskOracleError::TokenOutOfRange {
                token_id,
                vocab_size: self.vocab_size,
            });
        }
        self.bytes[index / 8] |= 1 << (index % 8);
        Ok(())
    }

    /// Whether this model-logit row is legal at the materialized grammar state.
    #[must_use]
    pub fn contains(&self, token_id: u32) -> bool {
        let Ok(index) = usize::try_from(token_id) else {
            return false;
        };
        index < self.vocab_size && (self.bytes[index / 8] & (1 << (index % 8))) != 0
    }

    /// Little-endian groups of 64 rows. Unused bits in the last word stay zero.
    pub(crate) fn words(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.bytes.chunks(8).enumerate().map(|(index, bytes)| {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            (index * 64, u64::from_le_bytes(word))
        })
    }

    /// Enumerate only set bits, lowest row first.
    pub(crate) fn ids_in_word(base: usize, mut bits: u64) -> impl Iterator<Item = u32> {
        std::iter::from_fn(move || {
            if bits == 0 { return None; }
            let offset = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            u32::try_from(base + offset).ok()
        })
    }

    /// Iterate legal model-logit row ids in ascending order.
    pub fn legal_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.words().flat_map(|(base, bits)| Self::ids_in_word(base, bits))
    }
}

/// A one-token byte transition.  A state must reject a byte as soon as it
/// would make the token continuation impossible; it need not be accepting
/// after that token because later tokens may complete the output.
pub trait ByteState: Clone {
    /// Consume one emitted byte, returning false on an impossible transition.
    fn consume(&mut self, byte: u8) -> bool;
}

#[derive(Clone, Debug, Default)]
struct TrieNode {
    incoming: u8,
    children: Range<usize>,
    terminal_ids: Range<usize>,
}

/// Exact byte-emission transducer for one tokenizer and model-logit width.
///
/// The transducer is constructed by decoding every candidate after an emitted
/// byte-fallback probe, so its table already resolves SentencePiece's
/// context-sensitive leading-whitespace behavior before the trie is built.
#[derive(Clone, Debug)]
pub struct DetokenizationTransducer {
    // Consecutive boundaries describe each model row. An empty range is a
    // padding row or a non-emitting control piece.
    offsets: Vec<usize>,
    emitted: Vec<u8>,
    emitting_token_count: usize,
}

impl DetokenizationTransducer {
    /// Derive exact emitted bytes for every model-logit row from the approved
    /// tokenizer decoder, never from raw SentencePiece piece text.
    pub fn from_tokenizer(
        tokenizer: &SpBpeTokenizer,
        model_vocab_size: usize,
    ) -> Result<Self, VocabTrieBuildError> {
        if model_vocab_size == 0 {
            return Err(VocabTrieBuildError::ZeroVocabSize);
        }
        if u32::try_from(model_vocab_size - 1).is_err() {
            return Err(VocabTrieBuildError::VocabSizeOutOfRange { model_vocab_size });
        }
        let probe_ids = tokenizer
            .encode_byte_fallback_only(&[0])
            .map_err(VocabTrieBuildError::ProbeEncode)?;
        let [probe_id] = probe_ids.as_slice() else {
            return Err(VocabTrieBuildError::ProbeNotOneToken {
                token_count: probe_ids.len(),
            });
        };
        let mut probe = Vec::new();
        let mut after_probe = false;
        tokenizer.decode_piece_into(*probe_id, &mut after_probe, &mut probe)
            .map_err(|_| VocabTrieBuildError::ProbeRoundTrip)?;
        if probe != [0] { return Err(VocabTrieBuildError::ProbeRoundTrip); }

        let boundary_count = model_vocab_size.checked_add(1)
            .ok_or(VocabTrieBuildError::VocabSizeOutOfRange { model_vocab_size })?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(boundary_count).map_err(|_| VocabTrieBuildError::AllocationRefused)?;
        let mut emitted = Vec::new();
        let mut emitting_token_count = 0;
        offsets.push(0);
        for index in 0..model_vocab_size {
            let token_id = index as u32; // width was checked above
            let start = emitted.len();
            let mut marker_consumed = after_probe;
            match tokenizer.decode_piece_into(token_id, &mut marker_consumed, &mut emitted) {
                Ok(()) => emitting_token_count += usize::from(emitted.len() != start),
                Err(DecodeBytesError::UnknownTokenId { .. }) => emitted.truncate(start),
            }
            offsets.push(emitted.len());
        }
        Ok(Self {
            offsets,
            emitted,
            emitting_token_count,
        })
    }

    /// Model-logit width, including non-token padding rows.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Number of model-logit rows with a nonempty emitted byte sequence.
    #[must_use]
    pub const fn emitting_token_count(&self) -> usize {
        self.emitting_token_count
    }

    /// Exact bytes emitted after prior prompt/template output already exists.
    #[must_use]
    pub fn emitted_bytes(&self, token_id: u32) -> Option<&[u8]> {
        let index = usize::try_from(token_id).ok()?;
        let (start, end) = (*self.offsets.get(index)?, *self.offsets.get(index.checked_add(1)?)?);
        (start < end).then(|| &self.emitted[start..end])
    }
}

/// Trie of actual bytes emitted by every decodable model-logit row.
///
/// `token_bytes(id)` is `None` for padded model rows and for zero-byte control
/// pieces.  The latter cannot advance a grammar and are deliberately not legal
/// in a one-token constrained-decoding step.
#[derive(Clone, Debug)]
pub struct VocabTrie {
    nodes: Vec<TrieNode>,
    token_order: Vec<u32>,
    transducer: DetokenizationTransducer,
}

impl VocabTrie {
    /// Build the full model-width trie from tokenizer decoding semantics.
    ///
    /// A decoded byte-fallback NUL precedes each candidate token.  This makes
    /// a leading SentencePiece `▁` emit a real ASCII space instead of being
    /// mistaken for the decoder's suppressed dummy prefix.
    pub fn from_tokenizer(
        tokenizer: &SpBpeTokenizer,
        model_vocab_size: usize,
    ) -> Result<Self, VocabTrieBuildError> {
        Ok(Self::from_transducer(
            DetokenizationTransducer::from_tokenizer(tokenizer, model_vocab_size)?,
        ))
    }

    /// Build a trie from one already-audited exact-byte transducer.
    #[must_use]
    pub fn from_transducer(transducer: DetokenizationTransducer) -> Self {
        // Lexicographic order makes both terminals and each next-byte group
        // contiguous. Equal byte surfaces retain ascending model row IDs.
        let mut token_order = Vec::with_capacity(transducer.emitting_token_count());
        for index in 0..transducer.vocab_size() {
            let id = index as u32;
            if transducer.emitted_bytes(id).is_some() { token_order.push(id); }
        }
        let bytes = |id: u32| transducer.emitted_bytes(id).expect("indexed row emits bytes");
        token_order.sort_unstable_by(|&a, &b| bytes(a).cmp(bytes(b)).then(a.cmp(&b)));

        let mut nodes = vec![TrieNode::default()];
        let mut pending = vec![(0, 0..token_order.len(), 0)];
        while let Some((node_index, rows, depth)) = pending.pop() {
            let terminals = token_order[rows.clone()].partition_point(|&id| bytes(id).len() == depth);
            let mut start = rows.start + terminals;
            nodes[node_index].terminal_ids = rows.start..start;
            let first_child = nodes.len();
            while start < rows.end {
                let byte = bytes(token_order[start])[depth];
                let end = if bytes(token_order[rows.end - 1])[depth] == byte { rows.end } else {
                    start + token_order[start..rows.end].partition_point(|&id| bytes(id)[depth] <= byte)
                };
                let child = nodes.len();
                nodes.push(TrieNode { incoming: byte, ..TrieNode::default() });
                pending.push((child, start..end, depth + 1));
                start = end;
            }
            nodes[node_index].children = first_child..nodes.len();
        }
        Self { nodes, token_order, transducer }
    }

    /// The configured model-logit width, including any non-token padding rows.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.transducer.vocab_size()
    }

    /// Number of model-logit rows that emit nonempty bytes and enter the trie.
    #[must_use]
    pub const fn indexed_token_count(&self) -> usize {
        self.transducer.emitting_token_count()
    }

    /// Number of shared byte-prefix nodes retained by the vocabulary trie.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Exact emitted bytes for one candidate model-logit row.
    #[must_use]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.transducer.emitted_bytes(token_id)
    }

    /// The tokenizer-derived byte transducer that this trie indexes.
    #[must_use]
    pub const fn transducer(&self) -> &DetokenizationTransducer {
        &self.transducer
    }


}

/// Bounds one materialization and provides a cancellation checkpoint cadence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskWorkLimits {
    /// Total trie nodes a materialization may visit before it fails closed.
    pub max_trie_node_visits: usize,
    /// Invoke the caller checkpoint after this many node visits.
    pub checkpoint_interval_nodes: usize,
}

impl Default for MaskWorkLimits {
    fn default() -> Self {
        Self {
            max_trie_node_visits: 1_000_000,
            checkpoint_interval_nodes: 1_024,
        }
    }
}

/// Aggregate, source-free work observation passed to cancellation checkpoints.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskWorkProgress {
    pub trie_node_visits: usize,
}

/// A vocabulary-trie mask oracle over one exact tokenizer surface.
#[derive(Clone, Debug)]
pub struct VocabMaskOracle {
    trie: VocabTrie,
}

impl VocabMaskOracle {
    #[must_use]
    pub const fn new(trie: VocabTrie) -> Self {
        Self { trie }
    }

    #[must_use]
    pub const fn trie(&self) -> &VocabTrie {
        &self.trie
    }

    /// Materialize a legal-token bitset by walking shared byte prefixes once.
    ///
    /// The callback runs before allocation, at the requested node cadence, and
    /// before publication, including for masks smaller than that cadence.
    /// Returning false aborts without returning a partial success mask.
    ///
    /// Traversal is iterative and depth-first. Only ancestors with unvisited
    /// siblings retain a state; long single-child token prefixes do not grow
    /// the native stack or accumulate one state per byte. The fallible pending
    /// stack is bounded by the smaller of the trie and the node-visit budget.
    pub fn materialize<S, F>(
        &self,
        initial_state: &S,
        limits: MaskWorkLimits,
        mut checkpoint: F,
    ) -> Result<DenseTokenMask, MaskOracleError>
    where
        S: ByteState,
        F: FnMut(MaskWorkProgress) -> bool,
    {
        if limits.max_trie_node_visits == 0 || limits.checkpoint_interval_nodes == 0 {
            return Err(MaskOracleError::InvalidWorkLimits);
        }
        if !checkpoint(MaskWorkProgress { trie_node_visits: 0 }) {
            return Err(MaskOracleError::CancelledAtCheckpoint { trie_node_visits: 0 });
        }
        let mut mask = DenseTokenMask::try_empty(self.trie.vocab_size())?;
        let mut visits = 0_usize;
        let maximum_pending = self.trie.node_count().min(limits.max_trie_node_visits);
        let mut pending: Vec<(S, Range<usize>)> = Vec::new();
        let mut next = Some((0, initial_state.clone()));
        while let Some((node_index, mut state)) = next.take() {
            visits = visits.checked_add(1).ok_or(MaskOracleError::WorkCounterOverflow)?;
            if visits > limits.max_trie_node_visits {
                return Err(MaskOracleError::WorkBudgetExceeded {
                    max_trie_node_visits: limits.max_trie_node_visits,
                });
            }
            if visits % limits.checkpoint_interval_nodes == 0
                && !checkpoint(MaskWorkProgress { trie_node_visits: visits })
            {
                return Err(MaskOracleError::CancelledAtCheckpoint { trie_node_visits: visits });
            }
            let node = &self.trie.nodes[node_index];
            for &token_id in &self.trie.token_order[node.terminal_ids.clone()] {
                mask.set_legal(token_id)?;
            }
            let mut children = node.children.clone();
            loop {
                if let Some(child) = children.next() {
                    let byte = self.trie.nodes[child].incoming;
                    let mut child_state = state.clone();
                    if child_state.consume(byte) {
                        if children.len() != 0 {
                            if pending.len() == pending.capacity() {
                                let remaining = maximum_pending.checked_sub(pending.len())
                                    .filter(|&count| count != 0)
                                    .ok_or(MaskOracleError::WorkBudgetExceeded {
                                        max_trie_node_visits: limits.max_trie_node_visits,
                                    })?;
                                let additional = pending.len().max(1).min(remaining);
                                pending.try_reserve_exact(additional)
                                    .map_err(|_| MaskOracleError::AllocationRefused)?;
                            }
                            pending.push((state, children));
                        }
                        next = Some((child, child_state));
                        break;
                    }
                } else if let Some((parent, siblings)) = pending.pop() {
                    state = parent;
                    children = siblings;
                } else {
                    break;
                }
            }
        }
        if !checkpoint(MaskWorkProgress { trie_node_visits: visits }) {
            return Err(MaskOracleError::CancelledAtCheckpoint { trie_node_visits: visits });
        }
        Ok(mask)
    }
}

/// An immutable, source-free identity for schema×tokenizer mask reuse.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SchemaMaskKey {
    pub tokenizer_digest: [u8; 32],
    pub schema_digest: [u8; 32],
    pub grammar_version: u32,
}

/// Aggregate cache state safe to expose in health/eviction telemetry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskCacheStats {
    pub schema_entries: usize,
    pub state_masks: usize,
    pub used_bytes: usize,
    pub capacity_bytes: usize,
}

/// Whether a schema-only mask came from the cache or a fresh trie walk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskCacheDisposition {
    Hit,
    Materialized,
}

/// One source-free cache event suitable for health or eviction telemetry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskCacheEvent {
    pub key: SchemaMaskKey,
    pub schema_state_id: u32,
    pub disposition: MaskCacheDisposition,
    pub mask_bytes: usize,
    pub cache_bytes_remaining: usize,
}

/// Byte-budgeted cache of immutable schema masks only.
#[derive(Clone, Debug)]
pub struct SchemaMaskCache {
    capacity_bytes: usize,
    used_bytes: usize,
    entries: BTreeMap<SchemaMaskKey, BTreeMap<u32, DenseTokenMask>>,
}

impl SchemaMaskCache {
    #[must_use]
    pub const fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            entries: BTreeMap::new(),
        }
    }

    /// Return a copied mask without exposing internal cache storage.
    #[must_use]
    pub fn get(&self, key: SchemaMaskKey, schema_state_id: u32) -> Option<DenseTokenMask> {
        self.entries
            .get(&key)
            .and_then(|states| states.get(&schema_state_id))
            .cloned()
    }

    /// Lazily materialize and cache exactly one reusable schema state.
    ///
    /// A hit returns before invoking the checkpoint, while a miss cannot be
    /// observed until the full trie walk and strict byte-budget admission both
    /// succeed.  Request/source state is deliberately absent from this API.
    pub fn get_or_materialize<S, F>(
        &mut self,
        key: SchemaMaskKey,
        schema_state_id: u32,
        oracle: &VocabMaskOracle,
        schema_state: &S,
        limits: MaskWorkLimits,
        checkpoint: F,
    ) -> Result<(DenseTokenMask, MaskCacheEvent), MaskCacheMaterializationError>
    where
        S: ByteState,
        F: FnMut(MaskWorkProgress) -> bool,
    {
        if let Some(mask) = self.get(key, schema_state_id) {
            return Ok((
                mask.clone(),
                MaskCacheEvent {
                    key,
                    schema_state_id,
                    disposition: MaskCacheDisposition::Hit,
                    mask_bytes: mask.byte_len(),
                    cache_bytes_remaining: self.capacity_bytes - self.used_bytes,
                },
            ));
        }
        let mask = oracle
            .materialize(schema_state, limits, checkpoint)
            .map_err(MaskCacheMaterializationError::Oracle)?;
        self.insert(key, schema_state_id, mask.clone())
            .map_err(MaskCacheMaterializationError::Cache)?;
        Ok((
            mask.clone(),
            MaskCacheEvent {
                key,
                schema_state_id,
                disposition: MaskCacheDisposition::Materialized,
                mask_bytes: mask.byte_len(),
                cache_bytes_remaining: self.capacity_bytes - self.used_bytes,
            },
        ))
    }

    /// Admit one schema-only mask, replacing an existing same-key state mask.
    pub fn insert(
        &mut self,
        key: SchemaMaskKey,
        schema_state_id: u32,
        mask: DenseTokenMask,
    ) -> Result<(), MaskCacheError> {
        let replacing = self
            .entries
            .get(&key)
            .and_then(|states| states.get(&schema_state_id))
            .map(DenseTokenMask::byte_len)
            .unwrap_or(0);
        let prospective = self
            .used_bytes
            .checked_sub(replacing)
            .and_then(|used| used.checked_add(mask.byte_len()))
            .ok_or(MaskCacheError::AccountingOverflow)?;
        if prospective > self.capacity_bytes {
            return Err(MaskCacheError::ByteBudgetExceeded {
                capacity_bytes: self.capacity_bytes,
                used_bytes: self.used_bytes,
                requested_bytes: mask.byte_len(),
                replacing_bytes: replacing,
            });
        }
        self.entries
            .entry(key)
            .or_default()
            .insert(schema_state_id, mask);
        self.used_bytes = prospective;
        Ok(())
    }

    /// Source-free aggregate telemetry; no document-derived keys or values are
    /// representable in this cache API.
    #[must_use]
    pub fn stats(&self) -> MaskCacheStats {
        MaskCacheStats {
            schema_entries: self.entries.len(),
            state_masks: self.entries.values().map(BTreeMap::len).sum(),
            used_bytes: self.used_bytes,
            capacity_bytes: self.capacity_bytes,
        }
    }
}

/// Vocab-trie construction refused the claimed tokenizer/model surface.
#[derive(Debug)]
pub enum VocabTrieBuildError {
    ZeroVocabSize,
    AllocationRefused,
    VocabSizeOutOfRange { model_vocab_size: usize },
    ProbeEncode(EncodeError),
    ProbeNotOneToken { token_count: usize },
    ProbeRoundTrip,
    ProbePrefixLost { token_id: u32 },
}

impl fmt::Display for VocabTrieBuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationRefused => formatter.write_str("vocabulary offset table allocation refused"),
            Self::ZeroVocabSize => {
                formatter.write_str("vocab trie requires a nonzero model vocabulary size")
            }
            Self::VocabSizeOutOfRange { model_vocab_size } => {
                write!(
                    formatter,
                    "model vocabulary size {model_vocab_size} does not fit token ids"
                )
            }
            Self::ProbeEncode(error) => {
                write!(formatter, "vocab-trie byte probe could not encode: {error}")
            }
            Self::ProbeNotOneToken { token_count } => write!(
                formatter,
                "vocab-trie byte probe must produce one byte-piece id, observed {token_count}"
            ),
            Self::ProbeRoundTrip => {
                formatter.write_str("vocab-trie byte probe did not decode to its sentinel byte")
            }
            Self::ProbePrefixLost { token_id } => write!(
                formatter,
                "vocab-trie token id={token_id} lost the byte-probe prefix during exact decode"
            ),
        }
    }
}

impl Error for VocabTrieBuildError {}

/// Mask materialization refused an invalid state/budget rather than publishing
/// an incomplete legal set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaskOracleError {
    InvalidWorkLimits,
    AllocationRefused,
    WorkCounterOverflow,
    WorkBudgetExceeded { max_trie_node_visits: usize },
    CancelledAtCheckpoint { trie_node_visits: usize },
    TokenOutOfRange { token_id: u32, vocab_size: usize },
}

impl fmt::Display for MaskOracleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWorkLimits => formatter.write_str("mask work limits must both be nonzero"),
            Self::AllocationRefused => formatter.write_str("mask materialization allocation refused"),
            Self::WorkCounterOverflow => {
                formatter.write_str("mask trie-node work counter overflowed")
            }
            Self::WorkBudgetExceeded {
                max_trie_node_visits,
            } => write!(
                formatter,
                "mask trie expansion exceeded node budget {max_trie_node_visits}"
            ),
            Self::CancelledAtCheckpoint { trie_node_visits } => write!(
                formatter,
                "mask trie expansion cancelled at node checkpoint {trie_node_visits}"
            ),
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => write!(
                formatter,
                "token id={token_id} is outside model vocabulary width {vocab_size}"
            ),
        }
    }
}

impl Error for MaskOracleError {}

/// Cache admission failures.  They contain only byte counts and immutable
/// schema-state ids, never source text or source-derived identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaskCacheError {
    AccountingOverflow,
    ByteBudgetExceeded {
        capacity_bytes: usize,
        used_bytes: usize,
        requested_bytes: usize,
        replacing_bytes: usize,
    },
}

impl fmt::Display for MaskCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AccountingOverflow => {
                formatter.write_str("mask-cache byte accounting overflowed")
            }
            Self::ByteBudgetExceeded {
                capacity_bytes,
                used_bytes,
                requested_bytes,
                replacing_bytes,
            } => write!(
                formatter,
                "mask-cache byte budget exceeded capacity={capacity_bytes} used={used_bytes} requested={requested_bytes} replacing={replacing_bytes}"
            ),
        }
    }
}

impl Error for MaskCacheError {}

/// Lazy materialization failed either before a complete mask existed or during
/// schema-only cache admission.  It never returns a partial legal set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaskCacheMaterializationError {
    Oracle(MaskOracleError),
    Cache(MaskCacheError),
}

impl fmt::Display for MaskCacheMaterializationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oracle(error) => write!(formatter, "mask materialization failed: {error}"),
            Self::Cache(error) => write!(formatter, "mask-cache admission failed: {error}"),
        }
    }
}

impl Error for MaskCacheMaterializationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Oracle(error) => Some(error),
            Self::Cache(error) => Some(error),
        }
    }
}

/// The compiler's fixed Nanbeige dense-mask size is retained here as an
/// explicit cross-check for integrations that bind the standard model width.
pub const NANBEIGE_MASK_BYTES_PER_STATE: usize = MASK_BYTES_PER_STATE as usize;
