//! Byte-preserving untrusted-document encoding.
//!
//! This proves **marker containment**, not a prompt-injection firewall.  The
//! resulting ids cannot be template-control ids, but instruction-shaped prose
//! remains document data that the model may react to.  All derived output is
//! likewise untrusted data.

use std::{collections::BTreeSet, error::Error, fmt};

use serde::{Deserialize, Serialize};

use super::{
    bpe::{DecodeBytesError, EncodeError, SpBpeTokenizer},
    specials::TemplateControlIds,
};

/// The existing one-byte/one-token policy remains the default. The compact
/// policy is a separately named semantic choice, not ordinary tokenizer parity
/// and not a claim about model quality. Bind the complete policy to the prompt
/// identity whenever it is selected.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", content = "limits", rename_all = "snake_case", deny_unknown_fields)]
pub enum UntrustedEncoding {
    #[default]
    ByteFallback,
    SafeBpeV1(SafeBpeLimits),
}

impl UntrustedEncoding {
    pub const fn version(&self) -> &'static str {
        match self {
            Self::ByteFallback => "untrusted-byte-fallback-v1",
            Self::SafeBpeV1(_) => "untrusted-safe-bpe-v1",
        }
    }

    /// Validate without loading a model or allocating tokenizer workspace.
    pub fn validate(&self) -> Result<(), UntrustedDocumentError> {
        match self {
            Self::ByteFallback => Ok(()),
            Self::SafeBpeV1(limits) => limits.validate(),
        }
    }
}

/// Cumulative limits for every untrusted segment in one admitted request.
/// Pair checks bound the intentionally simple merge search; pair bytes also
/// bound comparisons involving long candidate pieces. These are work units,
/// not a measured latency or RSS claim.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SafeBpeLimits {
    pub max_input_bytes: usize,
    pub max_output_tokens: usize,
    pub max_pair_checks: u64,
    pub max_pair_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SafeBpeRequirements {
    /// Conservative source/token/symbol/verification payload allowance. The
    /// host separately admits the existing immutable tokenizer and its maps.
    pub workspace_bytes: u64,
}

impl SafeBpeLimits {
    pub const DEFAULT_PAIR_CHECKS: u64 = 4 * 1024 * 1024;
    pub const DEFAULT_PAIR_BYTES: u64 = 64 * 1024 * 1024;
    pub const MAX_INPUT_BYTES: usize = 1 << 20;
    pub const MAX_OUTPUT_TOKENS: usize = 1 << 20;
    pub const MAX_PAIR_CHECKS: u64 = 1 << 26;
    pub const MAX_PAIR_BYTES: u64 = 1 << 29;

    pub fn validate(&self) -> Result<(), UntrustedDocumentError> {
        for (resource, value, maximum) in [
            ("input bytes", self.max_input_bytes as u64, Self::MAX_INPUT_BYTES as u64),
            ("output tokens", self.max_output_tokens as u64, Self::MAX_OUTPUT_TOKENS as u64),
            ("pair checks", self.max_pair_checks, Self::MAX_PAIR_CHECKS),
            ("pair bytes", self.max_pair_bytes, Self::MAX_PAIR_BYTES),
        ] {
            if value == 0 || value > maximum {
                return Err(UntrustedDocumentError::InvalidEncodingLimits { resource });
            }
        }
        Ok(())
    }

    /// The merge implementation stores spans into one bounded normalized
    /// string, so it never retains a new string for every merge. This loose
    /// bound also covers source copies and both independent decode checks.
    pub fn requirements(&self) -> Result<SafeBpeRequirements, UntrustedDocumentError> {
        self.validate()?;
        let workspace_bytes = (self.max_input_bytes as u64)
            .checked_mul(256)
            .and_then(|bytes| bytes.checked_add((self.max_output_tokens as u64) * 16))
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or(UntrustedDocumentError::InvalidEncodingLimits { resource: "workspace bytes" })?;
        Ok(SafeBpeRequirements { workspace_bytes })
    }
}

/// Reuse one counter across every message/segment of a request. Failed and
/// cancelled attempts retain consumed work; no implicit refund or reset occurs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct SafeBpeWork {
    input_bytes: usize,
    output_tokens: usize,
    pair_checks: u64,
    pair_bytes: u64,
}

impl SafeBpeWork {
    pub const fn input_bytes(&self) -> usize { self.input_bytes }
    pub const fn output_tokens(&self) -> usize { self.output_tokens }
    pub const fn pair_checks(&self) -> u64 { self.pair_checks }
    pub const fn pair_bytes(&self) -> u64 { self.pair_bytes }

    /// Accumulate completed, failed or cancelled encoding work without a
    /// refund. Composed callers separately retain the original limit envelope.
    pub fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            input_bytes: self.input_bytes.checked_add(other.input_bytes)?,
            output_tokens: self.output_tokens.checked_add(other.output_tokens)?,
            pair_checks: self.pair_checks.checked_add(other.pair_checks)?,
            pair_bytes: self.pair_bytes.checked_add(other.pair_bytes)?,
        })
    }

    /// Report one planning pass without renewing its enclosing operation's
    /// allowance. The cumulative owner remains charged across reconstruction.
    pub(crate) fn checked_sub(self, earlier: Self) -> Option<Self> {
        Some(Self {
            input_bytes: self.input_bytes.checked_sub(earlier.input_bytes)?,
            output_tokens: self.output_tokens.checked_sub(earlier.output_tokens)?,
            pair_checks: self.pair_checks.checked_sub(earlier.pair_checks)?,
            pair_bytes: self.pair_bytes.checked_sub(earlier.pair_bytes)?,
        })
    }

    fn check(&self, limits: SafeBpeLimits) -> Result<(), UntrustedDocumentError> {
        for (resource, exceeded) in [
            ("input bytes", self.input_bytes > limits.max_input_bytes),
            ("output tokens", self.output_tokens > limits.max_output_tokens),
            ("pair checks", self.pair_checks > limits.max_pair_checks),
            ("pair bytes", self.pair_bytes > limits.max_pair_bytes),
        ] {
            if exceeded { return Err(UntrustedDocumentError::EncodingBudget { resource }); }
        }
        Ok(())
    }

    pub(super) fn input(&mut self, bytes: usize, limits: SafeBpeLimits) -> Result<(), UntrustedDocumentError> {
        let next = self.input_bytes.checked_add(bytes)
            .filter(|&value| value <= limits.max_input_bytes)
            .ok_or(UntrustedDocumentError::EncodingBudget { resource: "input bytes" })?;
        self.input_bytes = next;
        Ok(())
    }

    pub(super) fn token(&mut self, limits: SafeBpeLimits) -> Result<(), UntrustedDocumentError> {
        let next = self.output_tokens.checked_add(1)
            .filter(|&value| value <= limits.max_output_tokens)
            .ok_or(UntrustedDocumentError::EncodingBudget { resource: "output tokens" })?;
        self.output_tokens = next;
        Ok(())
    }

    /// Charge a complete V1 adjacency scan atomically. If it cannot fit, the
    /// encoder replays the individual charges up to the same failing pair.
    pub(super) fn try_charge_pairs(&mut self, checks: usize, bytes: usize, limits: SafeBpeLimits) -> bool {
        let Some(checks) = self.pair_checks.checked_add(checks as u64)
            .filter(|&value| value <= limits.max_pair_checks) else { return false; };
        let Some(bytes) = self.pair_bytes.checked_add(bytes as u64)
            .filter(|&value| value <= limits.max_pair_bytes) else { return false; };
        self.pair_checks = checks;
        self.pair_bytes = bytes;
        true
    }

    pub(super) fn pair(&mut self, bytes: usize, limits: SafeBpeLimits) -> Result<(), UntrustedDocumentError> {
        let checks = self.pair_checks.checked_add(1)
            .filter(|&value| value <= limits.max_pair_checks)
            .ok_or(UntrustedDocumentError::EncodingBudget { resource: "pair checks" })?;
        let bytes = self.pair_bytes.checked_add(bytes as u64)
            .filter(|&value| value <= limits.max_pair_bytes)
            .ok_or(UntrustedDocumentError::EncodingBudget { resource: "pair bytes" })?;
        self.pair_checks = checks;
        self.pair_bytes = bytes;
        Ok(())
    }
}

/// A nonrenewable allowance for repeated encodings within one explicit
/// document operation. Each individual call still obeys `SafeBpeLimits` and
/// its bounded workspace; these counters also cover probes and replanning.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SafeBpeWorkLimits {
    pub max_input_bytes: u64,
    pub max_output_tokens: u64,
    pub max_pair_checks: u64,
    pub max_pair_bytes: u64,
}

impl SafeBpeWorkLimits {
    pub fn validate(self) -> Result<(), UntrustedDocumentError> {
        for (resource, value, cap) in [
            ("cumulative input bytes", self.max_input_bytes, (1_u64 << 40).min(usize::MAX as u64)),
            ("cumulative output tokens", self.max_output_tokens, (1_u64 << 40).min(usize::MAX as u64)),
            ("cumulative pair checks", self.max_pair_checks, 1_u64 << 44),
            ("cumulative pair bytes", self.max_pair_bytes, 1_u64 << 48),
        ] {
            if value == 0 || value > cap {
                return Err(UntrustedDocumentError::InvalidEncodingLimits { resource });
            }
        }
        Ok(())
    }

    /// Tighten a call before it performs work. Exhaustion remains exhaustion
    /// even if the previous call failed or the same document is replanned.
    pub fn remaining_call(self, used: SafeBpeWork, call: SafeBpeLimits)
        -> Result<SafeBpeLimits, UntrustedDocumentError> {
        self.validate()?;
        call.validate()?;
        let left = |resource, cap: u64, used: u64| {
            cap.checked_sub(used).filter(|&remaining| remaining != 0)
                .ok_or(UntrustedDocumentError::EncodingBudget { resource })
        };
        Ok(SafeBpeLimits {
            max_input_bytes: call.max_input_bytes.min(usize::try_from(left("cumulative input bytes",
                self.max_input_bytes, used.input_bytes as u64)?).map_err(|_| UntrustedDocumentError::AllocationRefused)?),
            max_output_tokens: call.max_output_tokens.min(usize::try_from(left("cumulative output tokens",
                self.max_output_tokens, used.output_tokens as u64)?).map_err(|_| UntrustedDocumentError::AllocationRefused)?),
            max_pair_checks: call.max_pair_checks.min(left("cumulative pair checks", self.max_pair_checks, used.pair_checks)?),
            max_pair_bytes: call.max_pair_bytes.min(left("cumulative pair bytes", self.max_pair_bytes, used.pair_bytes)?),
        })
    }
}

/// A document segment admitted through the only untrusted-text token boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UntrustedDocument {
    bytes: Vec<u8>,
    ids: Vec<u32>,
}

impl UntrustedDocument {
    /// Consume the verified segment when only its token sequence is needed.
    pub(crate) fn into_ids(self) -> Vec<u32> { self.ids }

    /// Exact source bytes retained for composition and receipt identity.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The complete token sequence, proven free of every template control id.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

/// Encoder coupled to a parsed archived `TemplateControlIds` registry.
///
/// The byte-only path intentionally does not run injected-token matching, so
/// literal `<think>`/`<|im_start|>` source bytes stay source bytes rather than
/// becoming privileged control ids.
#[derive(Debug)]
pub struct UntrustedDocumentEncoder<'tokenizer, 'registry> {
    tokenizer: &'tokenizer SpBpeTokenizer,
    template_controls: &'registry TemplateControlIds,
}

impl<'tokenizer, 'registry> UntrustedDocumentEncoder<'tokenizer, 'registry> {
    #[must_use]
    pub const fn new(
        tokenizer: &'tokenizer SpBpeTokenizer,
        template_controls: &'registry TemplateControlIds,
    ) -> Self {
        Self {
            tokenizer,
            template_controls,
        }
    }

    /// The exact authoritative forbidden set, exposed for registry-drift tests
    /// and never augmented with a local hand-maintained list.
    #[must_use]
    pub fn forbidden_ids(&self) -> &BTreeSet<u32> {
        self.template_controls.ids()
    }

    /// Encode a document through byte fallback, reject any forbidden id, and
    /// verify the exact decode before returning a typed untrusted segment.
    pub fn encode(&self, bytes: &[u8]) -> Result<UntrustedDocument, UntrustedDocumentError> {
        self.encode_byte_fallback(bytes, &mut || true)
    }

    fn encode_byte_fallback<F: FnMut() -> bool>(&self, bytes: &[u8], checkpoint: &mut F)
        -> Result<UntrustedDocument, UntrustedDocumentError> {
        poll(checkpoint)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(bytes.len()).map_err(|_| UntrustedDocumentError::AllocationRefused)?;
        for chunk in bytes.chunks(256) {
            poll(checkpoint)?;
            self.tokenizer.encode_byte_fallback(chunk, &mut ids).map_err(UntrustedDocumentError::Encode)?;
        }
        for (offset, &id) in ids.iter().enumerate() {
            if offset % 256 == 0 { poll(checkpoint)?; }
            if let Some(control) = self.template_controls.entry(id) {
                return Err(UntrustedDocumentError::ForbiddenControl {
                    token_offset: offset,
                    context: context_window(bytes, offset),
                    id,
                    piece_text: control.surface.clone(),
                });
            }
        }
        self.verify_document(bytes, ids, false, checkpoint)
    }

    fn verify_document<F: FnMut() -> bool>(&self, bytes: &[u8], ids: Vec<u32>,
        verify_embedding: bool, checkpoint: &mut F) -> Result<UntrustedDocument, UntrustedDocumentError> {
        let mut initial_marker_consumed = false;
        let mut decoded = Vec::new();
        let mut offset = 0;
        for (index, &id) in ids.iter().enumerate() {
            if index % 256 == 0 { poll(checkpoint)?; }
            decoded.clear();
            self.tokenizer.decode_piece_into(id, &mut initial_marker_consumed, &mut decoded)
                .map_err(UntrustedDocumentError::Decode)?;
            if !bytes[offset..].starts_with(&decoded) {
                let difference = first_difference(&bytes[offset..], &decoded);
                return Err(UntrustedDocumentError::BytePreservation {
                    byte_offset: offset + difference, expected: bytes.get(offset + difference).copied(),
                    observed: decoded.get(difference).copied(),
                });
            }
            offset += decoded.len();
        }
        if offset != bytes.len() {
            return Err(UntrustedDocumentError::BytePreservation {
                byte_offset: offset, expected: bytes.get(offset).copied(), observed: None,
            });
        }
        if let Some(&first) = ids.first().filter(|_| verify_embedding) {
            // Safe-BPE starts with one raw byte. Prove independently that
            // duplicating this first token emits that byte again and rejoins
            // exactly the standalone decoder state. The identical suffix is
            // then deterministic in both contexts; no second document-sized
            // id buffer or decoded byte stream is needed.
            let mut state = false;
            decoded.clear();
            self.tokenizer.decode_piece_into(first, &mut state, &mut decoded)
                .map_err(UntrustedDocumentError::Decode)?;
            let prefix_state = state;
            if Some(decoded.as_slice()) != bytes.get(..1) {
                return Err(UntrustedDocumentError::EmbeddedBytePreservation);
            }
            decoded.clear();
            self.tokenizer.decode_piece_into(first, &mut state, &mut decoded)
                .map_err(UntrustedDocumentError::Decode)?;
            if Some(decoded.as_slice()) != bytes.get(..1) || state != prefix_state {
                return Err(UntrustedDocumentError::EmbeddedBytePreservation);
            }
        }
        let mut source = Vec::new();
        poll(checkpoint)?;
        source.try_reserve_exact(bytes.len()).map_err(|_| UntrustedDocumentError::AllocationRefused)?;
        for chunk in bytes.chunks(16 * 1024) {
            poll(checkpoint)?;
            source.extend_from_slice(chunk);
        }
        poll(checkpoint)?;
        Ok(UntrustedDocument { bytes: source, ids })
    }

    /// Explicit compact encoding with cumulative admission and cancellation.
    /// `checkpoint` returns false to cancel. It is called before/after the
    /// operation and at bounded symbol/pair/byte intervals during encoding.
    /// ByteFallback keeps the existing byte-only semantics and does not consume
    /// SafeBpeWork; safe-BPE must reuse that counter across all request segments.
    pub fn encode_with_policy<F: FnMut() -> bool>(
        &self,
        bytes: &[u8],
        policy: &UntrustedEncoding,
        work: &mut SafeBpeWork,
        checkpoint: &mut F,
    ) -> Result<UntrustedDocument, UntrustedDocumentError> {
        policy.validate()?;
        poll(checkpoint)?;
        let UntrustedEncoding::SafeBpeV1(limits) = policy else {
            return self.encode_byte_fallback(bytes, checkpoint);
        };
        work.check(*limits)?;
        work.input(bytes.len(), *limits)?;
        let ids = self.tokenizer.encode_untrusted_bpe(bytes, self.forbidden_ids(), *limits, work, checkpoint)?;
        self.verify_document(bytes, ids, true, checkpoint)
    }
}

pub(super) fn poll<F: FnMut() -> bool>(checkpoint: &mut F) -> Result<(), UntrustedDocumentError> {
    if checkpoint() { Ok(()) } else { Err(UntrustedDocumentError::Cancelled) }
}

/// Typed preflight rejection.  There is no lossy/drop/substitution branch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UntrustedDocumentError {
    Encode(EncodeError),
    Decode(DecodeBytesError),
    ForbiddenControl {
        /// Index of the offending token in the encoded id stream, NOT a byte
        /// offset into the source. The current encode API does not surface
        /// per-token byte spans; callers needing a byte range must recompute
        /// it from the id stream.
        token_offset: usize,
        context: Vec<u8>,
        id: u32,
        piece_text: String,
    },
    BytePreservation {
        byte_offset: usize,
        expected: Option<u8>,
        observed: Option<u8>,
    },
    InvalidEncodingLimits { resource: &'static str },
    EncodingBudget { resource: &'static str },
    UnsafeTokenId { id: u32 },
    EmbeddedBytePreservation,
    AllocationRefused,
    Cancelled,
}

impl fmt::Display for UntrustedDocumentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
            Self::ForbiddenControl {
                token_offset,
                context,
                id,
                piece_text,
            } => write!(
                formatter,
                "UNTRUSTED violation id={id} piece={piece_text:?} token_offset={token_offset} context_hex={}",
                hex(context)
            ),
            Self::BytePreservation {
                byte_offset,
                expected,
                observed,
            } => write!(
                formatter,
                "UNTRUSTED byte-preservation failure byte_offset={byte_offset} expected={expected:?} observed={observed:?}"
            ),
            Self::InvalidEncodingLimits { resource } => write!(formatter, "UNTRUSTED invalid safe-BPE limit resource={resource}"),
            Self::EncodingBudget { resource } => write!(formatter, "UNTRUSTED safe-BPE budget exceeded resource={resource}"),
            Self::UnsafeTokenId { id } => write!(formatter, "UNTRUSTED safe-BPE rejects control or injected token id={id}"),
            Self::EmbeddedBytePreservation => formatter.write_str("UNTRUSTED safe-BPE embedded bytes differ from source"),
            Self::AllocationRefused => formatter.write_str("UNTRUSTED safe-BPE allocation refused"),
            Self::Cancelled => formatter.write_str("UNTRUSTED safe-BPE encoding cancelled"),
        }
    }
}

impl Error for UntrustedDocumentError {}

fn first_difference(expected: &[u8], observed: &[u8]) -> usize {
    expected
        .iter()
        .zip(observed)
        .position(|(left, right)| left != right)
        .unwrap_or_else(|| expected.len().min(observed.len()))
}

fn context_window(bytes: &[u8], offset: usize) -> Vec<u8> {
    let start = offset.saturating_sub(32);
    let end = offset.saturating_add(33).min(bytes.len());
    bytes[start..end].to_vec()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let mut rendered = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        let _ = write!(rendered, "{byte:02x}");
    }
    rendered
}
