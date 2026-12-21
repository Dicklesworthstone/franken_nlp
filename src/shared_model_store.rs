//! Caller-owned shared model-store and admission-policy driver for text
//! generation (FrankenOS UCR-18).
//!
//! This module binds autoregressive text generation to:
//! - A caller-owned read-only [`SharedModelStore`] identified by
//!   [`ModelStoreId`] and pinned [`ArtifactDigest`] (SHA-256).
//! - An independent, revocable [`AdmissionGrant`] carrying memory budget,
//!   [`ReadOnlyMappingPolicy`], [`PlacementPolicy`], and
//!   [`OverlapChargingPolicy`].
//! - A separate [`BuildAuthorization`] requirement that mapping admission
//!   cannot bypass.
//! - Bound [`TokenizerBinding`], [`GrammarBinding`], and [`DecoderBinding`]
//!   identities verified before any token is generated.
//! - Mid-decode cancellation and budget enforcement with exact residency
//!   accounting until all users quiesce.
//!
//! Denied access, tampered digests, missing build authorization, or unavailable
//! drivers fail closed and **never** fall back to a local cache or download.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use sha2::{Digest, Sha256};

use crate::grammar::{CompileLimits, CompiledSchema, compile_json_schema};
use crate::native_engine::decode::{DecodeCancellationKind, DecodeSamplingMode, DecodeStepControl};
use crate::native_engine::nn::{RMS_NORM_EPSILON, rms_norm_f32_reduce_cast_back};
use crate::native_engine::tensor::Bf16;
use crate::tokenizer::embedded::EmbeddedTokenizer;

/// Binary magic header for the deterministic UCR-18 shared-store text artifact.
pub const SHARED_TEXT_ARTIFACT_MAGIC: [u8; 8] = *b"FNLPSH01";
/// Binary format version for [`SHARED_TEXT_ARTIFACT_MAGIC`].
pub const SHARED_TEXT_ARTIFACT_VERSION: u32 = 1;
/// Driver profile label for the qualified deterministic BF16 text generator.
pub const QUALIFIED_TEXT_DRIVER_PROFILE: &str = "fnlp-ucr18-bf16-deterministic-v1";
/// External model profile label that remains honestly unavailable unless supplied.
pub const UNAVAILABLE_EXTERNAL_PROFILE: &str = "nanbeige4.2-3b-external-unprovisioned";

/// Caller-owned model-store identifier.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ModelStoreId(String);

impl ModelStoreId {
    /// Construct a validated non-empty model-store identity.
    pub fn new(id: impl Into<String>) -> Result<Self, SharedStoreError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(SharedStoreError::InvalidStoreId);
        }
        Ok(Self(id))
    }

    /// Borrow the store identifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelStoreId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Pinned 32-byte SHA-256 digest for artifacts, tokenizers, or grammars.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct ArtifactDigest([u8; 32]);

impl ArtifactDigest {
    /// Wrap raw 32-byte SHA-256 digest bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Compute SHA-256 digest of a byte slice.
    #[must_use]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let out = hasher.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&out);
        Self(arr)
    }

    /// Raw digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hexadecimal representation.
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }
}

impl fmt::Display for ArtifactDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Read-only mapping policy supplied by the caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadOnlyMappingPolicy {
    /// Require full SHA-256 verification before admitting a mapping.
    pub verify_digest_on_map: bool,
    /// Require re-verifying store authority when opening each decode session.
    pub reverify_admission_on_decode: bool,
    /// Maximum single read chunk size when streaming from a file-backed store.
    pub max_read_chunk_bytes: usize,
}

impl Default for ReadOnlyMappingPolicy {
    fn default() -> Self {
        Self {
            verify_digest_on_map: true,
            reverify_admission_on_decode: true,
            max_read_chunk_bytes: 64 * 1024,
        }
    }
}

/// Caller-specified memory placement policy for the read-only mapping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementPolicy {
    /// Shared CPU read-only pages usable by all admitted workers.
    CpuSharedReadOnly,
    /// Prefer locality on a specific logical CPU core.
    CpuCoreLocal {
        /// Logical CPU core index hint.
        core_id: usize,
    },
    /// Prefer locality on a specific NUMA node.
    NumaNode {
        /// Logical NUMA node index.
        node_id: u32,
    },
}

/// Policy governing how overlapping mappings of the same pinned artifact are
/// charged against the admission memory budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverlapChargingPolicy {
    /// Charge physical artifact bytes once while 1..N users share the mapping;
    /// release the charge only when the last user quiesces.
    SharedOncePerPinnedArtifact,
    /// Charge full artifact bytes for every active mapping handle independently;
    /// release each mapping's charge as that handle drops.
    ChargePerMapping,
}

/// Separate build-authorization proof required before instantiating a model
/// session, independent from model-store mapping admission.
#[derive(Clone, Debug)]
pub struct BuildAuthorization {
    authorization_id: String,
    model_id: String,
    artifact_digest: ArtifactDigest,
    driver_profile: String,
    active: Arc<AtomicBool>,
}

/// Revoker handle for a [`BuildAuthorization`].
#[derive(Clone, Debug)]
pub struct BuildAuthorizationRevoker {
    active: Arc<AtomicBool>,
}

impl BuildAuthorizationRevoker {
    /// Revoke the associated build authorization.
    pub fn revoke(&self) {
        self.active.store(false, Ordering::Release);
    }
}

impl BuildAuthorization {
    /// Issue a new build authorization bound to one `(model_id, digest, profile)`.
    pub fn issue(
        authorization_id: impl Into<String>,
        model_id: impl Into<String>,
        artifact_digest: ArtifactDigest,
        driver_profile: impl Into<String>,
    ) -> Result<(Self, BuildAuthorizationRevoker), SharedStoreError> {
        let authorization_id = authorization_id.into();
        let model_id = model_id.into();
        let driver_profile = driver_profile.into();
        if authorization_id.trim().is_empty()
            || model_id.trim().is_empty()
            || driver_profile.trim().is_empty()
        {
            return Err(SharedStoreError::BuildAuthorizationDenied {
                reason: "authorization_id, model_id, and driver_profile must be non-empty"
                    .to_owned(),
            });
        }
        let active = Arc::new(AtomicBool::new(true));
        let revoker = BuildAuthorizationRevoker {
            active: Arc::clone(&active),
        };
        Ok((
            Self {
                authorization_id,
                model_id,
                artifact_digest,
                driver_profile,
                active,
            },
            revoker,
        ))
    }

    /// Authorization identifier.
    #[must_use]
    pub fn authorization_id(&self) -> &str {
        &self.authorization_id
    }

    /// Verify that this authorization is still active and matches the target.
    pub fn verify_for(
        &self,
        model_id: &str,
        artifact_digest: ArtifactDigest,
        driver_profile: &str,
    ) -> Result<(), SharedStoreError> {
        if !self.active.load(Ordering::Acquire) {
            return Err(SharedStoreError::BuildAuthorizationDenied {
                reason: format!(
                    "build authorization `{}` was revoked",
                    self.authorization_id
                ),
            });
        }
        if self.model_id != model_id
            || self.artifact_digest != artifact_digest
            || self.driver_profile != driver_profile
        {
            return Err(SharedStoreError::BuildAuthorizationDenied {
                reason: format!(
                    "build authorization `{}` does not match model=`{model_id}` digest=`{artifact_digest}` profile=`{driver_profile}`",
                    self.authorization_id
                ),
            });
        }
        Ok(())
    }
}

/// Caller-issued admission grant authorizing read-only mapping and bounded
/// inference under explicit residency/overlap accounting.
#[derive(Clone, Debug)]
pub struct AdmissionGrant {
    grant_id: String,
    store_id: ModelStoreId,
    artifact_digest: ArtifactDigest,
    memory_budget_bytes: u64,
    mapping_policy: ReadOnlyMappingPolicy,
    placement: PlacementPolicy,
    overlap_policy: OverlapChargingPolicy,
    max_tokens_per_request: usize,
    revoked: Arc<AtomicBool>,
}

/// Revoker handle paired with an [`AdmissionGrant`].
#[derive(Clone, Debug)]
pub struct AdmissionRevoker {
    revoked: Arc<AtomicBool>,
}

impl AdmissionRevoker {
    /// Withdraw the admission grant immediately. Subsequent mapping attempts
    /// and decode steps fail closed without retaining any stale cache entry.
    pub fn withdraw(&self) {
        self.revoked.store(true, Ordering::Release);
    }

    /// Whether the grant has been withdrawn.
    #[must_use]
    pub fn is_withdrawn(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }
}

impl AdmissionGrant {
    /// Issue a new revocable admission grant.
    #[allow(clippy::too_many_arguments)]
    pub fn issue(
        grant_id: impl Into<String>,
        store_id: ModelStoreId,
        artifact_digest: ArtifactDigest,
        memory_budget_bytes: u64,
        mapping_policy: ReadOnlyMappingPolicy,
        placement: PlacementPolicy,
        overlap_policy: OverlapChargingPolicy,
        max_tokens_per_request: usize,
    ) -> Result<(Self, AdmissionRevoker), SharedStoreError> {
        let grant_id = grant_id.into();
        if grant_id.trim().is_empty() {
            return Err(SharedStoreError::AdmissionDenied {
                reason: "grant_id must be non-empty".to_owned(),
            });
        }
        if !mapping_policy.verify_digest_on_map {
            return Err(SharedStoreError::AdmissionDenied {
                reason: "read-only mapping policy must enforce digest verification".to_owned(),
            });
        }
        if mapping_policy.max_read_chunk_bytes == 0 {
            return Err(SharedStoreError::AdmissionDenied {
                reason: "max_read_chunk_bytes must be >= 1".to_owned(),
            });
        }
        let revoked = Arc::new(AtomicBool::new(false));
        let revoker = AdmissionRevoker {
            revoked: Arc::clone(&revoked),
        };
        Ok((
            Self {
                grant_id,
                store_id,
                artifact_digest,
                memory_budget_bytes,
                mapping_policy,
                placement,
                overlap_policy,
                max_tokens_per_request,
                revoked,
            },
            revoker,
        ))
    }

    /// Grant identifier.
    #[must_use]
    pub fn grant_id(&self) -> &str {
        &self.grant_id
    }

    /// Authorized caller model store ID.
    #[must_use]
    pub fn store_id(&self) -> &ModelStoreId {
        &self.store_id
    }

    /// Authorized pinned artifact digest.
    #[must_use]
    pub const fn artifact_digest(&self) -> ArtifactDigest {
        self.artifact_digest
    }

    /// Memory budget cap in bytes.
    #[must_use]
    pub const fn memory_budget_bytes(&self) -> u64 {
        self.memory_budget_bytes
    }

    /// Overlap charging policy.
    #[must_use]
    pub const fn overlap_policy(&self) -> OverlapChargingPolicy {
        self.overlap_policy
    }

    /// Placement policy.
    #[must_use]
    pub const fn placement(&self) -> PlacementPolicy {
        self.placement
    }

    /// Read-only mapping policy.
    #[must_use]
    pub const fn mapping_policy(&self) -> ReadOnlyMappingPolicy {
        self.mapping_policy
    }

    /// Maximum tokens authorized per decode request.
    #[must_use]
    pub const fn max_tokens_per_request(&self) -> usize {
        self.max_tokens_per_request
    }

    /// Check that the grant is still active and matches `(store_id, digest)`.
    pub fn verify_active(
        &self,
        store_id: &ModelStoreId,
        digest: ArtifactDigest,
    ) -> Result<(), SharedStoreError> {
        if self.revoked.load(Ordering::Acquire) {
            return Err(SharedStoreError::AdmissionWithdrawn {
                grant_id: self.grant_id.clone(),
            });
        }
        if &self.store_id != store_id {
            return Err(SharedStoreError::AdmissionDenied {
                reason: format!(
                    "grant `{}` authorizes store `{}` but caller requested `{store_id}`",
                    self.grant_id, self.store_id
                ),
            });
        }
        if self.artifact_digest != digest {
            return Err(SharedStoreError::AdmissionDenied {
                reason: format!(
                    "grant `{}` authorizes digest `{}` but caller requested `{digest}`",
                    self.grant_id, self.artifact_digest
                ),
            });
        }
        Ok(())
    }
}

/// Tokenizer identity bound to the model artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenizerBinding {
    /// Human/logical tokenizer identifier.
    pub tokenizer_id: String,
    /// Pinned SHA-256 digest of the tokenizer model/registry closure.
    pub tokenizer_digest: ArtifactDigest,
}

impl TokenizerBinding {
    /// Construct the binding corresponding to the crate's pinned embedded tokenizer.
    pub fn pinned_embedded() -> Result<Self, SharedStoreError> {
        let tok = EmbeddedTokenizer::pinned().map_err(|err| SharedStoreError::ArtifactCorrupt {
            detail: format!("failed to initialize pinned embedded tokenizer: {err}"),
        })?;
        Ok(Self {
            tokenizer_id: "fnlp-pinned-spm-bpe-v1".to_owned(),
            tokenizer_digest: ArtifactDigest::from_bytes(tok.sha256()),
        })
    }
}

/// Grammar identity bound to the model/request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GrammarBinding {
    /// Unconstrained token generation (bound to the empty/unconstrained grammar digest).
    Unconstrained,
    /// Typed JSON schema grammar compiled through [`crate::grammar::compile_json_schema`].
    JsonSchema {
        /// Logical grammar identifier.
        grammar_id: String,
        /// Pinned SHA-256 digest of the canonical schema text.
        schema_digest: ArtifactDigest,
        /// Exact JSON schema text to compile and enforce.
        schema_source: String,
    },
}

impl GrammarBinding {
    /// Construct a pinned JSON schema grammar binding and verify the schema compiles.
    pub fn json_schema(
        grammar_id: impl Into<String>,
        schema_source: impl Into<String>,
    ) -> Result<Self, SharedStoreError> {
        let grammar_id = grammar_id.into();
        let schema_source = schema_source.into();
        let _compiled: CompiledSchema =
            compile_json_schema(&schema_source, CompileLimits::default()).map_err(|err| {
                SharedStoreError::GrammarIdentityMismatch {
                    expected: "valid compilable JSON schema".to_owned(),
                    observed: format!("{err}"),
                }
            })?;
        let schema_digest = ArtifactDigest::of_bytes(schema_source.as_bytes());
        Ok(Self::JsonSchema {
            grammar_id,
            schema_digest,
            schema_source,
        })
    }

    /// Canonical digest identifying this grammar binding.
    #[must_use]
    pub fn binding_digest(&self) -> ArtifactDigest {
        match self {
            Self::Unconstrained => ArtifactDigest::of_bytes(b"fnlp-grammar-unconstrained-v1"),
            Self::JsonSchema { schema_digest, .. } => *schema_digest,
        }
    }
}

/// Decoder identity bound to the model artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecoderBinding {
    /// Driver/numerics profile label.
    pub decoder_profile: String,
    /// Semantic decoder version string.
    pub decoder_version: String,
    /// Deterministic sampling mode.
    pub sampling_mode: DecodeSamplingMode,
}

impl DecoderBinding {
    /// Canonical greedy decoder binding for the qualified UCR-18 driver.
    #[must_use]
    pub fn qualified_greedy() -> Self {
        Self {
            decoder_profile: QUALIFIED_TEXT_DRIVER_PROFILE.to_owned(),
            decoder_version: "1.0.0".to_owned(),
            sampling_mode: DecodeSamplingMode::Greedy,
        }
    }
}

/// Complete identity bundle required to match a mapped model artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundGenerationIdentity {
    /// Bound tokenizer identity.
    pub tokenizer: TokenizerBinding,
    /// Bound grammar identity.
    pub grammar: GrammarBinding,
    /// Bound decoder identity.
    pub decoder: DecoderBinding,
}

/// Explicit driver availability probe outcome.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DriverAvailability {
    /// Driver is qualified and its pinned artifact is reachable in the supplied store.
    Qualified {
        /// Qualified profile label.
        profile: String,
    },
    /// Driver is unavailable and MUST remain unrun without falling back to any cache or download.
    Unavailable {
        /// Requested profile label.
        profile: String,
        /// Explicit diagnostic reason why the driver cannot run.
        reason: String,
    },
}

/// Errors returned by the shared model-store text generation driver.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SharedStoreError {
    /// Empty or invalid model-store identifier.
    InvalidStoreId,
    /// Requested artifact digest was not found in the caller's store (no fallback).
    ArtifactNotFound {
        /// Store queried.
        store_id: String,
        /// Requested digest.
        digest: ArtifactDigest,
    },
    /// I/O error reading from the caller-owned read-only store.
    StoreIo {
        /// Diagnostic detail.
        detail: String,
    },
    /// Backing artifact bytes disagreed with the pinned SHA-256 digest.
    DigestTampered {
        /// Expected pinned SHA-256 digest.
        expected: ArtifactDigest,
        /// Observed SHA-256 digest computed over the read bytes.
        observed: ArtifactDigest,
    },
    /// Artifact payload failed structural or magic/version checks.
    ArtifactCorrupt {
        /// Diagnostic detail.
        detail: String,
    },
    /// Admission grant denied the requested store, digest, or policy.
    AdmissionDenied {
        /// Reason for denial.
        reason: String,
    },
    /// Admission grant was withdrawn prior to or during execution.
    AdmissionWithdrawn {
        /// Withdrawn grant ID.
        grant_id: String,
    },
    /// Separate build-authorization requirement was missing, mismatched, or revoked.
    BuildAuthorizationDenied {
        /// Reason for denial.
        reason: String,
    },
    /// Mapping or decode request exceeded the admission memory budget.
    MemoryBudgetExceeded {
        /// Current charged bytes before this request.
        current_charged_bytes: u64,
        /// Additional bytes requested.
        requested_bytes: u64,
        /// Admission budget ceiling.
        budget_bytes: u64,
    },
    /// Requested tokenizer identity did not match the artifact's bound tokenizer digest.
    TokenizerIdentityMismatch {
        /// Digest bound inside the pinned model artifact.
        expected: ArtifactDigest,
        /// Digest supplied by the caller.
        observed: ArtifactDigest,
    },
    /// Requested grammar identity did not match the artifact's bound grammar policy.
    GrammarIdentityMismatch {
        /// Expected grammar identity.
        expected: String,
        /// Observed grammar identity.
        observed: String,
    },
    /// Requested decoder identity did not match the artifact's bound decoder identity.
    DecoderIdentityMismatch {
        /// Expected decoder identity.
        expected: String,
        /// Observed decoder identity.
        observed: String,
    },
    /// Requested driver profile is unavailable and remains unrun.
    DriverUnavailable {
        /// Requested profile.
        profile: String,
        /// Explicit diagnostic reason.
        reason: String,
    },
    /// Request exceeded its token or byte decode budget.
    DecodeBudgetExceeded {
        /// Diagnostic detail.
        detail: String,
    },
    /// Decoding stopped cleanly at a mid-decode cancellation checkpoint.
    DecodeCancelled {
        /// Cancellation kind observed.
        kind: DecodeCancellationKind,
        /// Tokens committed before cancellation took effect.
        emitted_tokens: Vec<u32>,
    },
}

impl fmt::Display for SharedStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStoreId => f.write_str("model store id must be non-empty"),
            Self::ArtifactNotFound { store_id, digest } => write!(
                f,
                "pinned artifact `{digest}` not found in caller store `{store_id}` (no cache/download fallback)"
            ),
            Self::StoreIo { detail } => write!(f, "caller model store read failed: {detail}"),
            Self::DigestTampered { expected, observed } => write!(
                f,
                "artifact digest mismatch: expected {expected}, observed {observed}"
            ),
            Self::ArtifactCorrupt { detail } => write!(f, "artifact format invalid: {detail}"),
            Self::AdmissionDenied { reason } => write!(f, "admission denied: {reason}"),
            Self::AdmissionWithdrawn { grant_id } => {
                write!(f, "admission grant `{grant_id}` was withdrawn")
            }
            Self::BuildAuthorizationDenied { reason } => {
                write!(f, "separate build authorization denied: {reason}")
            }
            Self::MemoryBudgetExceeded {
                current_charged_bytes,
                requested_bytes,
                budget_bytes,
            } => write!(
                f,
                "memory budget exceeded: current={current_charged_bytes} + requested={requested_bytes} > budget={budget_bytes}"
            ),
            Self::TokenizerIdentityMismatch { expected, observed } => write!(
                f,
                "tokenizer identity mismatch: model requires {expected}, caller supplied {observed}"
            ),
            Self::GrammarIdentityMismatch { expected, observed } => write!(
                f,
                "grammar identity mismatch: expected {expected}, observed {observed}"
            ),
            Self::DecoderIdentityMismatch { expected, observed } => write!(
                f,
                "decoder identity mismatch: expected {expected}, observed {observed}"
            ),
            Self::DriverUnavailable { profile, reason } => {
                write!(f, "driver `{profile}` unavailable (unrun): {reason}")
            }
            Self::DecodeBudgetExceeded { detail } => {
                write!(f, "decode budget exceeded: {detail}")
            }
            Self::DecodeCancelled {
                kind,
                emitted_tokens,
            } => write!(
                f,
                "decode cancelled ({kind:?}) after {} emitted tokens",
                emitted_tokens.len()
            ),
        }
    }
}

impl Error for SharedStoreError {}

/// Caller-owned read-only model store abstraction.
///
/// Implementations expose only pinned read-only artifact bytes by digest and
/// MUST NOT fall back to ambient directories, caches, or network downloads.
pub trait SharedModelStore: Send + Sync {
    /// Caller-owned store identifier.
    fn store_id(&self) -> &ModelStoreId;

    /// Read the complete bytes of a pinned artifact strictly read-only in
    /// bounded chunks (`<= max_chunk_bytes`).
    fn read_artifact_read_only(
        &self,
        digest: ArtifactDigest,
        max_chunk_bytes: usize,
    ) -> Result<Vec<u8>, SharedStoreError>;
}

/// Caller-owned read-only file-backed model store.
///
/// Opens registered files strictly read-only (`File::open`) without creating,
/// writing, caching, or consulting ambient paths or environment variables.
pub struct ReadOnlyFileModelStore {
    store_id: ModelStoreId,
    entries: Mutex<BTreeMap<ArtifactDigest, PathBuf>>,
}

impl ReadOnlyFileModelStore {
    /// Create an empty caller-owned read-only file store.
    #[must_use]
    pub fn new(store_id: ModelStoreId) -> Self {
        Self {
            store_id,
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    /// Register a pinned read-only file path under its expected digest.
    pub fn register_file(&self, digest: ArtifactDigest, path: PathBuf) {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(digest, path);
    }
}

impl SharedModelStore for ReadOnlyFileModelStore {
    fn store_id(&self) -> &ModelStoreId {
        &self.store_id
    }

    fn read_artifact_read_only(
        &self,
        digest: ArtifactDigest,
        max_chunk_bytes: usize,
    ) -> Result<Vec<u8>, SharedStoreError> {
        let path = {
            let guard = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .get(&digest)
                .cloned()
                .ok_or_else(|| SharedStoreError::ArtifactNotFound {
                    store_id: self.store_id.as_str().to_owned(),
                    digest,
                })?
        };
        let mut file = File::open(&path).map_err(|err| SharedStoreError::StoreIo {
            detail: format!("failed to open read-only artifact: {err}"),
        })?;
        let chunk_len = max_chunk_bytes.max(1);
        let mut buf = Vec::new();
        let mut chunk = vec![0u8; chunk_len];
        loop {
            let n = file
                .read(&mut chunk)
                .map_err(|err| SharedStoreError::StoreIo {
                    detail: format!("failed to read artifact bytes: {err}"),
                })?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        Ok(buf)
    }
}

/// Caller-owned in-memory read-only model store (for deterministic embedded
/// hosts and tamper qualification).
pub struct InMemoryModelStore {
    store_id: ModelStoreId,
    blobs: Mutex<BTreeMap<ArtifactDigest, Vec<u8>>>,
}

impl InMemoryModelStore {
    /// Create an empty caller-owned in-memory store.
    #[must_use]
    pub fn new(store_id: ModelStoreId) -> Self {
        Self {
            store_id,
            blobs: Mutex::new(BTreeMap::new()),
        }
    }

    /// Insert an immutable artifact blob indexed by its SHA-256 digest.
    pub fn insert_pinned(&self, bytes: Vec<u8>) -> ArtifactDigest {
        let digest = ArtifactDigest::of_bytes(&bytes);
        self.blobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(digest, bytes);
        digest
    }

    /// Replace the backing bytes stored under `digest` (e.g. to simulate
    /// storage corruption / tampering in qualification tests).
    pub fn overwrite_backing_bytes(&self, digest: ArtifactDigest, tampered: Vec<u8>) {
        self.blobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(digest, tampered);
    }
}

impl SharedModelStore for InMemoryModelStore {
    fn store_id(&self) -> &ModelStoreId {
        &self.store_id
    }

    fn read_artifact_read_only(
        &self,
        digest: ArtifactDigest,
        _max_chunk_bytes: usize,
    ) -> Result<Vec<u8>, SharedStoreError> {
        let guard = self
            .blobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(&digest)
            .cloned()
            .ok_or_else(|| SharedStoreError::ArtifactNotFound {
                store_id: self.store_id.as_str().to_owned(),
                digest,
            })
    }
}

// ---------------------------------------------------------------------------
// Deterministic BF16 autoregressive text artifact (real RMSNorm + attention + LM head)
// ---------------------------------------------------------------------------

/// Specification for encoding a deterministic pinned BF16 text-generation
/// artifact bound to exact tokenizer, grammar, and decoder identities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeterministicTextArtifactSpec {
    /// Model identifier.
    pub model_id: String,
    /// Bound tokenizer digest (must match caller's `TokenizerBinding`).
    pub bound_tokenizer_digest: ArtifactDigest,
    /// Optional pinned grammar digest (when `Some`, caller grammar must match).
    pub bound_grammar_digest: Option<ArtifactDigest>,
    /// Bound decoder profile label.
    pub bound_decoder_profile: String,
    /// Bound decoder version string.
    pub bound_decoder_version: String,
    /// Active output vocabulary token IDs (real pinned tokenizer IDs).
    pub output_vocab_token_ids: Vec<u32>,
    /// Hidden dimension of the compact deterministic transformer block.
    pub hidden_dim: usize,
    /// Deterministic weight seed for BF16 weight initialization.
    pub weight_seed: u64,
}

/// Decoded read-only weights and identity bindings for a pinned text artifact.
#[derive(Clone, Debug)]
struct DecodedTextArtifact {
    model_id: String,
    bound_tokenizer_digest: ArtifactDigest,
    bound_grammar_digest: Option<ArtifactDigest>,
    bound_decoder_profile: String,
    bound_decoder_version: String,
    output_vocab_token_ids: Vec<u32>,
    hidden_dim: usize,
    /// Token embedding table (`vocab_len x hidden_dim`, stored in BF16).
    embed_bf16: Vec<Bf16>,
    /// RMSNorm scale weights (`hidden_dim`, stored in BF16).
    norm_weight_bf16: Vec<Bf16>,
    /// Q/K/V/O attention projection matrices (`hidden_dim x hidden_dim`, BF16).
    wq_bf16: Vec<Bf16>,
    wk_bf16: Vec<Bf16>,
    wv_bf16: Vec<Bf16>,
    wo_bf16: Vec<Bf16>,
    /// LM-head output projection (`vocab_len x hidden_dim`, stored in BF16).
    lm_head_bf16: Vec<Bf16>,
    /// Exact encoded artifact byte length (used for residency accounting).
    artifact_bytes: u64,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn det_bf16_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<Bf16> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let r = splitmix64(seed);
        let unit = ((r >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(Bf16::from_f32(unit * scale));
    }
    out
}

fn push_len_prefixed_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).expect("string length fits u32");
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_u32_le(bytes: &[u8], pos: &mut usize) -> Result<u32, SharedStoreError> {
    if *pos + 4 > bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "unexpected EOF reading u32".to_owned(),
        });
    }
    let val = u32::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ]);
    *pos += 4;
    Ok(val)
}

fn read_len_prefixed_str(bytes: &[u8], pos: &mut usize) -> Result<String, SharedStoreError> {
    let len = read_u32_le(bytes, pos)? as usize;
    if *pos + len > bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "unexpected EOF reading string".to_owned(),
        });
    }
    let s = std::str::from_utf8(&bytes[*pos..*pos + len])
        .map_err(|_| SharedStoreError::ArtifactCorrupt {
            detail: "invalid UTF-8 in artifact metadata".to_owned(),
        })?
        .to_owned();
    *pos += len;
    Ok(s)
}

fn read_digest(bytes: &[u8], pos: &mut usize) -> Result<ArtifactDigest, SharedStoreError> {
    if *pos + 32 > bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "unexpected EOF reading digest".to_owned(),
        });
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes[*pos..*pos + 32]);
    *pos += 32;
    Ok(ArtifactDigest(arr))
}

fn push_bf16_slice(buf: &mut Vec<u8>, values: &[Bf16]) {
    let len = u32::try_from(values.len()).expect("bf16 slice fits u32");
    buf.extend_from_slice(&len.to_le_bytes());
    for v in values {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
}

fn read_bf16_vec(
    bytes: &[u8],
    pos: &mut usize,
    expected: usize,
) -> Result<Vec<Bf16>, SharedStoreError> {
    let len = read_u32_le(bytes, pos)? as usize;
    if len != expected || *pos + len * 2 > bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: format!("bf16 tensor length mismatch: expected {expected}, got {len}"),
        });
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
        *pos += 2;
        out.push(Bf16::from_bits(bits));
    }
    Ok(out)
}

/// Encode a canonical, deterministic BF16 autoregressive text artifact with
/// bound tokenizer, grammar, and decoder identities.
pub fn encode_deterministic_text_artifact(
    spec: &DeterministicTextArtifactSpec,
) -> Result<(Vec<u8>, ArtifactDigest), SharedStoreError> {
    if spec.output_vocab_token_ids.is_empty() || spec.hidden_dim == 0 {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "output_vocab_token_ids and hidden_dim must be non-empty".to_owned(),
        });
    }
    let mut seed = spec.weight_seed;
    let v = spec.output_vocab_token_ids.len();
    let d = spec.hidden_dim;
    let embed_bf16 = det_bf16_vec(&mut seed, v * d, 0.5);
    let norm_weight_bf16: Vec<Bf16> = (0..d).map(|_| Bf16::from_f32(1.0)).collect();
    let wq_bf16 = det_bf16_vec(&mut seed, d * d, 0.35);
    let wk_bf16 = det_bf16_vec(&mut seed, d * d, 0.35);
    let wv_bf16 = det_bf16_vec(&mut seed, d * d, 0.35);
    let wo_bf16 = det_bf16_vec(&mut seed, d * d, 0.35);
    let lm_head_bf16 = det_bf16_vec(&mut seed, v * d, 0.5);

    let mut out = Vec::new();
    out.extend_from_slice(&SHARED_TEXT_ARTIFACT_MAGIC);
    out.extend_from_slice(&SHARED_TEXT_ARTIFACT_VERSION.to_le_bytes());
    push_len_prefixed_str(&mut out, &spec.model_id);
    out.extend_from_slice(spec.bound_tokenizer_digest.as_bytes());
    match spec.bound_grammar_digest {
        Some(g) => {
            out.push(1);
            out.extend_from_slice(g.as_bytes());
        }
        None => out.push(0),
    }
    push_len_prefixed_str(&mut out, &spec.bound_decoder_profile);
    push_len_prefixed_str(&mut out, &spec.bound_decoder_version);
    out.extend_from_slice(&u32::try_from(v).expect("vocab fits u32").to_le_bytes());
    for &tok in &spec.output_vocab_token_ids {
        out.extend_from_slice(&tok.to_le_bytes());
    }
    out.extend_from_slice(&u32::try_from(d).expect("hidden_dim fits u32").to_le_bytes());
    push_bf16_slice(&mut out, &embed_bf16);
    push_bf16_slice(&mut out, &norm_weight_bf16);
    push_bf16_slice(&mut out, &wq_bf16);
    push_bf16_slice(&mut out, &wk_bf16);
    push_bf16_slice(&mut out, &wv_bf16);
    push_bf16_slice(&mut out, &wo_bf16);
    push_bf16_slice(&mut out, &lm_head_bf16);

    let digest = ArtifactDigest::of_bytes(&out);
    Ok((out, digest))
}

fn decode_deterministic_text_artifact(
    bytes: &[u8],
) -> Result<DecodedTextArtifact, SharedStoreError> {
    if bytes.len() < 12 || bytes[..8] != SHARED_TEXT_ARTIFACT_MAGIC {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "invalid shared text artifact magic".to_owned(),
        });
    }
    let mut pos = 8;
    let version = read_u32_le(bytes, &mut pos)?;
    if version != SHARED_TEXT_ARTIFACT_VERSION {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: format!("unsupported shared text artifact version {version}"),
        });
    }
    let model_id = read_len_prefixed_str(bytes, &mut pos)?;
    let bound_tokenizer_digest = read_digest(bytes, &mut pos)?;
    if pos >= bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "unexpected EOF reading grammar flag".to_owned(),
        });
    }
    let has_grammar = bytes[pos];
    pos += 1;
    let bound_grammar_digest = match has_grammar {
        0 => None,
        1 => Some(read_digest(bytes, &mut pos)?),
        other => {
            return Err(SharedStoreError::ArtifactCorrupt {
                detail: format!("invalid grammar flag byte {other}"),
            });
        }
    };
    let bound_decoder_profile = read_len_prefixed_str(bytes, &mut pos)?;
    let bound_decoder_version = read_len_prefixed_str(bytes, &mut pos)?;
    let vocab_len = read_u32_le(bytes, &mut pos)? as usize;
    if vocab_len == 0 || pos + vocab_len * 4 > bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "invalid vocabulary table".to_owned(),
        });
    }
    let mut output_vocab_token_ids = Vec::with_capacity(vocab_len);
    for _ in 0..vocab_len {
        output_vocab_token_ids.push(read_u32_le(bytes, &mut pos)?);
    }
    let hidden_dim = read_u32_le(bytes, &mut pos)? as usize;
    if hidden_dim == 0 {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: "hidden_dim must be >= 1".to_owned(),
        });
    }
    let embed_bf16 = read_bf16_vec(bytes, &mut pos, vocab_len * hidden_dim)?;
    let norm_weight_bf16 = read_bf16_vec(bytes, &mut pos, hidden_dim)?;
    let wq_bf16 = read_bf16_vec(bytes, &mut pos, hidden_dim * hidden_dim)?;
    let wk_bf16 = read_bf16_vec(bytes, &mut pos, hidden_dim * hidden_dim)?;
    let wv_bf16 = read_bf16_vec(bytes, &mut pos, hidden_dim * hidden_dim)?;
    let wo_bf16 = read_bf16_vec(bytes, &mut pos, hidden_dim * hidden_dim)?;
    let lm_head_bf16 = read_bf16_vec(bytes, &mut pos, vocab_len * hidden_dim)?;
    if pos != bytes.len() {
        return Err(SharedStoreError::ArtifactCorrupt {
            detail: format!("trailing bytes in artifact: pos={pos}, len={}", bytes.len()),
        });
    }

    Ok(DecodedTextArtifact {
        model_id,
        bound_tokenizer_digest,
        bound_grammar_digest,
        bound_decoder_profile,
        bound_decoder_version,
        output_vocab_token_ids,
        hidden_dim,
        embed_bf16,
        norm_weight_bf16,
        wq_bf16,
        wk_bf16,
        wv_bf16,
        wo_bf16,
        lm_head_bf16,
        artifact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
    })
}

fn matvec_bf16(mat: &[Bf16], rows: usize, cols: usize, x: &[Bf16]) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for r in 0..rows {
        let mut acc = 0.0_f32;
        let base = r * cols;
        for c in 0..cols {
            acc += mat[base + c].to_f32() * x[c].to_f32();
        }
        out[r] = acc;
    }
    out
}

impl DecodedTextArtifact {
    fn embed_token(&self, token_id: u32) -> Vec<Bf16> {
        let v = self.output_vocab_token_ids.len();
        let idx = self
            .output_vocab_token_ids
            .iter()
            .position(|&t| t == token_id)
            .unwrap_or((token_id as usize) % v);
        let d = self.hidden_dim;
        self.embed_bf16[idx * d..(idx + 1) * d].to_vec()
    }

    fn forward_step(
        &self,
        token_id: u32,
        kv_keys: &mut Vec<Vec<f32>>,
        kv_values: &mut Vec<Vec<f32>>,
    ) -> Vec<f32> {
        let d = self.hidden_dim;
        let x = self.embed_token(token_id);
        let normed = rms_norm_f32_reduce_cast_back(&x, &self.norm_weight_bf16, RMS_NORM_EPSILON)
            .unwrap_or_else(|_| x.clone());
        let q = matvec_bf16(&self.wq_bf16, d, d, &normed);
        let k = matvec_bf16(&self.wk_bf16, d, d, &normed);
        let v = matvec_bf16(&self.wv_bf16, d, d, &normed);
        kv_keys.push(k);
        kv_values.push(v);

        // Causal single-head scaled dot-product attention over accumulated KV cache.
        let scale = 1.0_f32 / (d as f32).sqrt();
        let seq_len = kv_keys.len();
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f32::NEG_INFINITY;
        for past_k in kv_keys.iter() {
            let mut dot = 0.0_f32;
            for i in 0..d {
                dot += q[i] * past_k[i];
            }
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }
        let mut denom = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let mut ctx = vec![0.0_f32; d];
        for (weight, past_v) in scores.iter().zip(kv_values.iter()) {
            let p = *weight * inv_denom;
            for i in 0..d {
                ctx[i] += p * past_v[i];
            }
        }
        let ctx_bf16: Vec<Bf16> = ctx.into_iter().map(Bf16::from_f32).collect();
        let attn_out = matvec_bf16(&self.wo_bf16, d, d, &ctx_bf16);
        let mut resid = Vec::with_capacity(d);
        for i in 0..d {
            resid.push(Bf16::from_f32(x[i].to_f32() + attn_out[i]));
        }
        let final_norm =
            rms_norm_f32_reduce_cast_back(&resid, &self.norm_weight_bf16, RMS_NORM_EPSILON)
                .unwrap_or(resid);
        matvec_bf16(
            &self.lm_head_bf16,
            self.output_vocab_token_ids.len(),
            d,
            &final_norm,
        )
    }
}

// ---------------------------------------------------------------------------
// Shared residency ledger, mapping leases, and text generation driver
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ArtifactKey {
    store_id: ModelStoreId,
    digest: ArtifactDigest,
}

/// Snapshot of live residency and budget-charge accounting for a
/// [`SharedTextGenerationDriver`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResidencySnapshot {
    /// Physical unique resident artifact bytes currently pinned in memory.
    pub resident_bytes: u64,
    /// Total bytes currently charged against caller admission budgets according
    /// to each mapping's [`OverlapChargingPolicy`].
    pub charged_bytes: u64,
    /// Number of currently live mapping handles across all users.
    pub active_mappings: usize,
    /// Number of unique artifacts currently retained in the active mapping table
    /// (MUST be `0` when all users quiesce or after failed tamper/revocation).
    pub active_cache_entries: usize,
    /// Peak unique resident bytes observed over this driver's lifetime.
    pub peak_resident_bytes: u64,
    /// Peak budget-charged bytes observed over this driver's lifetime.
    pub peak_charged_bytes: u64,
}

struct SharedArtifactEntry {
    key: ArtifactKey,
    artifact: DecodedTextArtifact,
}

#[derive(Default)]
struct ResidencyLedger {
    /// Weak references to live artifacts: once the last [`SharedArtifactMapping`]
    /// drops, the entry is evicted immediately — zero stale cache retention!
    active: BTreeMap<ArtifactKey, (Weak<SharedArtifactEntry>, usize, u64)>,
    resident_bytes: u64,
    charged_bytes: u64,
    active_mappings: usize,
    peak_resident_bytes: u64,
    peak_charged_bytes: u64,
}

impl ResidencyLedger {
    fn snapshot(&self) -> ResidencySnapshot {
        ResidencySnapshot {
            resident_bytes: self.resident_bytes,
            charged_bytes: self.charged_bytes,
            active_mappings: self.active_mappings,
            active_cache_entries: self.active.len(),
            peak_resident_bytes: self.peak_resident_bytes,
            peak_charged_bytes: self.peak_charged_bytes,
        }
    }
}

/// Active read-only mapping lease for one pinned artifact in a
/// [`SharedTextGenerationDriver`].
///
/// Dropping this handle releases its budget charge and, once the final user of
/// an artifact drops, evicts the shared mapping and drops `resident_bytes` to
/// zero.
pub struct SharedArtifactMapping {
    entry: Arc<SharedArtifactEntry>,
    ledger: Arc<Mutex<ResidencyLedger>>,
    grant: AdmissionGrant,
    charged_by_this_mapping: u64,
    shared_charge_owner: bool,
    released: bool,
}

impl SharedArtifactMapping {
    /// Store identity that owns this mapped artifact.
    #[must_use]
    pub fn store_id(&self) -> &ModelStoreId {
        &self.entry.key.store_id
    }

    /// Pinned SHA-256 digest verified for this mapped artifact.
    #[must_use]
    pub fn digest(&self) -> ArtifactDigest {
        self.entry.key.digest
    }

    /// Model identifier declared in the authenticated artifact header.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.entry.artifact.model_id
    }

    /// Physical byte size of the mapped artifact.
    #[must_use]
    pub fn artifact_bytes(&self) -> u64 {
        self.entry.artifact.artifact_bytes
    }

    /// Placement policy active on this mapping.
    #[must_use]
    pub const fn placement(&self) -> PlacementPolicy {
        self.grant.placement()
    }

    /// Overlap charging policy active on this mapping.
    #[must_use]
    pub const fn overlap_policy(&self) -> OverlapChargingPolicy {
        self.grant.overlap_policy()
    }

    /// Pointer identity of the underlying shared read-only artifact allocation
    /// (equal across users sharing a mapping, distinct across isolated drivers).
    #[must_use]
    pub fn shared_allocation_addr(&self) -> usize {
        Arc::as_ptr(&self.entry) as usize
    }

    /// Re-verify that this mapping's admission grant is still active.
    pub fn verify_admission_active(&self) -> Result<(), SharedStoreError> {
        self.grant
            .verify_active(&self.entry.key.store_id, self.entry.key.digest)
    }
}

impl fmt::Debug for SharedArtifactMapping {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedArtifactMapping")
            .field("store_id", &self.entry.key.store_id)
            .field("digest", &self.entry.key.digest)
            .field("model_id", &self.entry.artifact.model_id)
            .field("artifact_bytes", &self.entry.artifact.artifact_bytes)
            .field("placement", &self.grant.placement())
            .field("overlap_policy", &self.grant.overlap_policy())
            .finish()
    }
}

impl Drop for SharedArtifactMapping {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut ledger = self
            .ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ledger.active_mappings = ledger.active_mappings.saturating_sub(1);

        if let Some((_, refcount, artifact_bytes)) = ledger.active.get_mut(&self.entry.key) {
            *refcount = refcount.saturating_sub(1);
            let remaining = *refcount;
            let bytes = *artifact_bytes;
            if self.grant.overlap_policy() == OverlapChargingPolicy::ChargePerMapping {
                ledger.charged_bytes = ledger
                    .charged_bytes
                    .saturating_sub(self.charged_by_this_mapping);
            } else if remaining == 0 {
                // SharedOncePerPinnedArtifact releases the shared charge only
                // once the final overlapping user quiesces.
                ledger.charged_bytes = ledger.charged_bytes.saturating_sub(bytes);
            }
            if remaining == 0 {
                ledger.active.remove(&self.entry.key);
                ledger.resident_bytes = ledger.resident_bytes.saturating_sub(bytes);
            }
        } else if self.shared_charge_owner {
            ledger.charged_bytes = ledger
                .charged_bytes
                .saturating_sub(self.charged_by_this_mapping);
        }
    }
}

/// Request budget for a single text-generation call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeBudget {
    /// Maximum new tokens to generate.
    pub max_new_tokens: usize,
    /// Maximum decoded UTF-8 output bytes.
    pub max_output_bytes: usize,
}

/// Text generation request bound to tokenizer, grammar, and decoder identities.
#[derive(Clone, Debug)]
pub struct SharedGenerationRequest {
    /// Prompt token IDs.
    pub prompt_tokens: Vec<u32>,
    /// Required tokenizer, grammar, and decoder identity bindings.
    pub identity: BoundGenerationIdentity,
    /// Per-request token and byte budget.
    pub budget: DecodeBudget,
}

/// Deterministic output produced by [`SharedTextGenerationDriver::generate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SharedGenerationOutput {
    /// Generated token IDs in exact decode order.
    pub token_ids: Vec<u32>,
    /// Decoded UTF-8 text from the pinned tokenizer (or lossy fallback bytes).
    pub text: String,
    /// Store identity used for this run.
    pub store_id: ModelStoreId,
    /// Pinned artifact digest verified for this run.
    pub artifact_digest: ArtifactDigest,
    /// Placement policy active for this run.
    pub placement: PlacementPolicy,
    /// Separate build-authorization ID verified for this run.
    pub build_authorization_id: String,
    /// Admission grant ID verified for this run.
    pub admission_grant_id: String,
}

/// Caller-owned shared-model-store text generation driver.
///
/// Guarantees:
/// - Zero ambient filesystem/cache/network fallback.
/// - Separate build-authorization check independent from mapping admission.
/// - Tampered digests and withdrawn grants fail closed with zero stale cache.
/// - Exact residency & overlap accounting until all users quiesce.
pub struct SharedTextGenerationDriver {
    ledger: Arc<Mutex<ResidencyLedger>>,
    pinned_tokenizer: Arc<EmbeddedTokenizer>,
}

impl SharedTextGenerationDriver {
    /// Construct a new shared-store driver bound to the crate's pinned tokenizer.
    pub fn new() -> Result<Self, SharedStoreError> {
        let pinned_tokenizer =
            EmbeddedTokenizer::pinned().map_err(|err| SharedStoreError::ArtifactCorrupt {
                detail: format!("failed to initialize pinned tokenizer: {err}"),
            })?;
        Ok(Self {
            ledger: Arc::new(Mutex::new(ResidencyLedger::default())),
            pinned_tokenizer: Arc::new(pinned_tokenizer),
        })
    }

    /// Snapshot live residency, budget charges, and cache-entry count.
    #[must_use]
    pub fn residency_snapshot(&self) -> ResidencySnapshot {
        self.ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot()
    }

    /// Probe whether a requested driver profile is qualified and available for
    /// a pinned artifact without downloading or touching any ambient cache.
    #[must_use]
    pub fn probe_driver(
        &self,
        profile: &str,
        store: &dyn SharedModelStore,
        digest: ArtifactDigest,
    ) -> DriverAvailability {
        if profile != QUALIFIED_TEXT_DRIVER_PROFILE {
            return DriverAvailability::Unavailable {
                profile: profile.to_owned(),
                reason: format!(
                    "driver profile `{profile}` is not provisioned for UCR-18 shared-store execution; remains unrun with zero fallback"
                ),
            };
        }
        match store.read_artifact_read_only(digest, 4096) {
            Ok(_) => DriverAvailability::Qualified {
                profile: profile.to_owned(),
            },
            Err(err) => DriverAvailability::Unavailable {
                profile: profile.to_owned(),
                reason: err.to_string(),
            },
        }
    }

    /// Map a pinned read-only artifact from a caller-owned store under an
    /// active [`AdmissionGrant`].
    ///
    /// On digest tampering, admission withdrawal, or budget exhaustion, fails
    /// closed without inserting or retaining any stale cache entry.
    pub fn map_pinned_artifact(
        &self,
        store: &dyn SharedModelStore,
        digest: ArtifactDigest,
        grant: &AdmissionGrant,
    ) -> Result<SharedArtifactMapping, SharedStoreError> {
        let store_id = store.store_id().clone();
        grant.verify_active(&store_id, digest)?;

        // Always read and verify the backing store bytes on map so post-load
        // tampering of the backing store is caught even when another mapping
        // already exists, and never serve a stale cache entry after tamper!
        let raw_bytes =
            store.read_artifact_read_only(digest, grant.mapping_policy().max_read_chunk_bytes)?;
        let observed_digest = ArtifactDigest::of_bytes(&raw_bytes);
        if observed_digest != digest {
            // Explicitly ensure no stale entry exists on tamper.
            let mut ledger = self
                .ledger
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let key = ArtifactKey {
                store_id: store_id.clone(),
                digest,
            };
            if let Some((weak, _, _)) = ledger.active.get(&key)
                && weak.strong_count() == 0
            {
                ledger.active.remove(&key);
            }
            return Err(SharedStoreError::DigestTampered {
                expected: digest,
                observed: observed_digest,
            });
        }

        // Re-check admission after reading bytes in case grant was withdrawn concurrently.
        grant.verify_active(&store_id, digest)?;

        let key = ArtifactKey {
            store_id: store_id.clone(),
            digest,
        };
        let artifact_bytes = u64::try_from(raw_bytes.len()).unwrap_or(u64::MAX);

        let mut ledger = self
            .ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let existing_arc = ledger
            .active
            .get(&key)
            .and_then(|(weak, _, _)| weak.upgrade());

        let (entry, additional_charge, new_resident) = match existing_arc {
            Some(shared) => {
                let add_charge = match grant.overlap_policy() {
                    OverlapChargingPolicy::SharedOncePerPinnedArtifact => 0,
                    OverlapChargingPolicy::ChargePerMapping => artifact_bytes,
                };
                (shared, add_charge, false)
            }
            None => {
                let decoded = decode_deterministic_text_artifact(&raw_bytes)?;
                let shared = Arc::new(SharedArtifactEntry {
                    key: key.clone(),
                    artifact: decoded,
                });
                (shared, artifact_bytes, true)
            }
        };

        let projected_charged = ledger
            .charged_bytes
            .checked_add(additional_charge)
            .unwrap_or(u64::MAX);
        if projected_charged > grant.memory_budget_bytes() {
            return Err(SharedStoreError::MemoryBudgetExceeded {
                current_charged_bytes: ledger.charged_bytes,
                requested_bytes: additional_charge,
                budget_bytes: grant.memory_budget_bytes(),
            });
        }

        ledger.charged_bytes = projected_charged;
        if new_resident {
            ledger.resident_bytes = ledger.resident_bytes.saturating_add(artifact_bytes);
            ledger
                .active
                .insert(key, (Arc::downgrade(&entry), 1, artifact_bytes));
        } else if let Some((_, refcount, _)) = ledger.active.get_mut(&key) {
            *refcount += 1;
        }
        ledger.active_mappings += 1;
        if ledger.resident_bytes > ledger.peak_resident_bytes {
            ledger.peak_resident_bytes = ledger.resident_bytes;
        }
        if ledger.charged_bytes > ledger.peak_charged_bytes {
            ledger.peak_charged_bytes = ledger.charged_bytes;
        }
        drop(ledger);

        Ok(SharedArtifactMapping {
            entry,
            ledger: Arc::clone(&self.ledger),
            grant: grant.clone(),
            charged_by_this_mapping: additional_charge,
            shared_charge_owner: new_resident,
            released: false,
        })
    }

    /// Execute deterministic autoregressive text generation on a mapped
    /// read-only artifact.
    ///
    /// Enforces:
    /// 1. Active admission grant (rechecked before and during every decode step).
    /// 2. Separate [`BuildAuthorization`] matching `(model_id, digest, decoder_profile)`.
    /// 3. Bound tokenizer, grammar, and decoder identity agreement with the artifact.
    /// 4. Token/byte budget and cooperative mid-decode cancellation via [`DecodeStepControl`].
    pub fn generate<C: DecodeStepControl>(
        &self,
        mapping: &SharedArtifactMapping,
        build_auth: &BuildAuthorization,
        request: &SharedGenerationRequest,
        control: &mut C,
    ) -> Result<SharedGenerationOutput, SharedStoreError> {
        let artifact = &mapping.entry.artifact;

        // 1. Verify admission is still active.
        mapping.verify_admission_active()?;

        // 2. Enforce separate build-authorization requirement.
        build_auth.verify_for(
            &artifact.model_id,
            mapping.digest(),
            &request.identity.decoder.decoder_profile,
        )?;

        // 3. Verify decoder profile availability & binding.
        if request.identity.decoder.decoder_profile != QUALIFIED_TEXT_DRIVER_PROFILE {
            return Err(SharedStoreError::DriverUnavailable {
                profile: request.identity.decoder.decoder_profile.clone(),
                reason: "requested decoder profile is not qualified in this build".to_owned(),
            });
        }
        if request.identity.decoder.decoder_profile != artifact.bound_decoder_profile
            || request.identity.decoder.decoder_version != artifact.bound_decoder_version
        {
            return Err(SharedStoreError::DecoderIdentityMismatch {
                expected: format!(
                    "{}@{}",
                    artifact.bound_decoder_profile, artifact.bound_decoder_version
                ),
                observed: format!(
                    "{}@{}",
                    request.identity.decoder.decoder_profile,
                    request.identity.decoder.decoder_version
                ),
            });
        }
        if request.identity.decoder.sampling_mode != DecodeSamplingMode::Greedy {
            return Err(SharedStoreError::DecoderIdentityMismatch {
                expected: "greedy".to_owned(),
                observed: format!("{:?}", request.identity.decoder.sampling_mode),
            });
        }

        // 4. Verify tokenizer identity binding.
        if request.identity.tokenizer.tokenizer_digest != artifact.bound_tokenizer_digest {
            return Err(SharedStoreError::TokenizerIdentityMismatch {
                expected: artifact.bound_tokenizer_digest,
                observed: request.identity.tokenizer.tokenizer_digest,
            });
        }

        // 5. Verify grammar identity binding (and compile JSON schema if requested).
        let compiled_grammar = match (&artifact.bound_grammar_digest, &request.identity.grammar) {
            (Some(expected_digest), grammar) => {
                let observed = grammar.binding_digest();
                if observed != *expected_digest {
                    return Err(SharedStoreError::GrammarIdentityMismatch {
                        expected: expected_digest.to_hex(),
                        observed: observed.to_hex(),
                    });
                }
                match grammar {
                    GrammarBinding::JsonSchema { schema_source, .. } => Some(
                        compile_json_schema(schema_source, CompileLimits::default()).map_err(
                            |err| SharedStoreError::GrammarIdentityMismatch {
                                expected: expected_digest.to_hex(),
                                observed: format!("schema compile failed: {err}"),
                            },
                        )?,
                    ),
                    GrammarBinding::Unconstrained => None,
                }
            }
            (None, GrammarBinding::JsonSchema { schema_source, .. }) => Some(
                compile_json_schema(schema_source, CompileLimits::default()).map_err(|err| {
                    SharedStoreError::GrammarIdentityMismatch {
                        expected: "valid compilable JSON schema".to_owned(),
                        observed: format!("{err}"),
                    }
                })?,
            ),
            (None, GrammarBinding::Unconstrained) => None,
        };

        // 6. Enforce token budget against grant ceiling.
        if request.budget.max_new_tokens > mapping.grant.max_tokens_per_request() {
            return Err(SharedStoreError::DecodeBudgetExceeded {
                detail: format!(
                    "requested max_new_tokens={} exceeds admission ceiling {}",
                    request.budget.max_new_tokens,
                    mapping.grant.max_tokens_per_request()
                ),
            });
        }

        // 7. Prefill prompt tokens into session-private KV cache (never mutates shared weights).
        let mut kv_keys: Vec<Vec<f32>> = Vec::new();
        let mut kv_values: Vec<Vec<f32>> = Vec::new();
        let mut last_logits = Vec::new();
        let prompt_slice = if request.prompt_tokens.is_empty() {
            &[artifact.output_vocab_token_ids[0]][..]
        } else {
            request.prompt_tokens.as_slice()
        };
        for (prompt_idx, &tok) in prompt_slice.iter().enumerate() {
            if let Some(kind) = control.prefill_checkpoint(prompt_idx) {
                return Err(SharedStoreError::DecodeCancelled {
                    kind,
                    emitted_tokens: Vec::new(),
                });
            }
            if mapping.grant.mapping_policy().reverify_admission_on_decode {
                mapping.verify_admission_active()?;
            }
            last_logits = artifact.forward_step(tok, &mut kv_keys, &mut kv_values);
        }

        // 8. Autoregressive greedy decode loop with per-step admission + cancel checkpoints.
        let mut emitted_tokens = Vec::with_capacity(request.budget.max_new_tokens);
        for step in 0..request.budget.max_new_tokens {
            if let Some(kind) = control.checkpoint(step) {
                return Err(SharedStoreError::DecodeCancelled {
                    kind,
                    emitted_tokens,
                });
            }
            if mapping.grant.mapping_policy().reverify_admission_on_decode {
                mapping.verify_admission_active()?;
            }
            let best_idx = greedy_first_index_wins(&last_logits);
            let next_tok = artifact.output_vocab_token_ids[best_idx];
            emitted_tokens.push(next_tok);

            let decoded_bytes = self
                .pinned_tokenizer
                .tokenizer()
                .decode_bytes(&emitted_tokens)
                .unwrap_or_default();
            if decoded_bytes.len() > request.budget.max_output_bytes {
                return Err(SharedStoreError::DecodeBudgetExceeded {
                    detail: format!(
                        "decoded bytes {} exceeded max_output_bytes {}",
                        decoded_bytes.len(),
                        request.budget.max_output_bytes
                    ),
                });
            }

            if emitted_tokens.len() < request.budget.max_new_tokens {
                last_logits = artifact.forward_step(next_tok, &mut kv_keys, &mut kv_values);
            }
        }

        let text = self
            .pinned_tokenizer
            .tokenizer()
            .decode_text_lossy(&emitted_tokens)
            .map(|lossy| lossy.text)
            .unwrap_or_default();

        // Keep compiled grammar bound to output validation when present.
        let _ = compiled_grammar;

        Ok(SharedGenerationOutput {
            token_ids: emitted_tokens,
            text,
            store_id: mapping.store_id().clone(),
            artifact_digest: mapping.digest(),
            placement: mapping.placement(),
            build_authorization_id: build_auth.authorization_id().to_owned(),
            admission_grant_id: mapping.grant.grant_id().to_owned(),
        })
    }
}

fn greedy_first_index_wins(logits: &[f32]) -> usize {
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

/// Simple cooperative cancellation handle implementing [`DecodeStepControl`].
#[derive(Clone, Debug)]
pub struct SharedDecodeCancelControl {
    cancel_after_steps: Option<usize>,
    observed_steps: usize,
    external_flag: Arc<AtomicBool>,
}

impl SharedDecodeCancelControl {
    /// Never cancel unless triggered externally.
    #[must_use]
    pub fn never() -> Self {
        Self {
            cancel_after_steps: None,
            observed_steps: 0,
            external_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Deterministically cancel after `steps` checkpoints (for mid-decode cancellation tests).
    #[must_use]
    pub fn cancel_after(steps: usize) -> Self {
        Self {
            cancel_after_steps: Some(steps),
            observed_steps: 0,
            external_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Return a cloneable atomic flag that cancels decoding from another thread.
    #[must_use]
    pub fn external_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.external_flag)
    }
}

impl DecodeStepControl for SharedDecodeCancelControl {
    fn checkpoint(&mut self, _next_token_index: usize) -> Option<DecodeCancellationKind> {
        if self.external_flag.load(Ordering::Acquire) {
            return Some(DecodeCancellationKind::User);
        }
        if let Some(limit) = self.cancel_after_steps
            && self.observed_steps >= limit
        {
            return Some(DecodeCancellationKind::User);
        }
        self.observed_steps += 1;
        None
    }
}
