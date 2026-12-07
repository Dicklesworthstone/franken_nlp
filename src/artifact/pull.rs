//! Verified local reconstruction for immutable release parts.
//!
//! Network acquisition and model-root activation remain separate authority
//! boundaries. This module only consumes an explicit local release manifest
//! whose ordinary SHA-256 was obtained through an independent trusted
//! channel, verifies every local part, reconstructs one staged Generic fnlpq,
//! verifies the complete artifact and its internal identities, and then
//! publishes the final pathname with a no-replace hard link.
//!
//! A failed reconstruction deliberately leaves the caller-named staging file
//! in place for forensic inspection. This module never deletes or overwrites
//! caller files and never treats a checksum as publisher authentication.
//!
//! Explicit resume authenticates every byte already present before appending.
//! Paths and file contents must remain stable in a caller-controlled workspace
//! for the invocation. This is not the hostile/shared-root transaction profile
//! or a model activation capability; same-user concurrent mutation is outside
//! this local candidate operation's authority.
//! Cooperative acquisitions hold exclusive writer access to their staging file
//! from open through verification, rollback, and publication. Independent stages
//! can progress concurrently. Mutable staging must have exactly one filesystem
//! link. A retained stage that aliases a published file may be read as a cache entry,
//! but is never reopened for append or recovery.

#[cfg(feature = "asupersync-runtime")]
pub mod http;

use std::{
    error::Error,
    fmt,
    fs::{self, File, Metadata, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use crate::artifact::{
    converter::census_digest,
    format::SectionKind,
    manifest::{
        release_manifest_sha256, ManifestError, ReleaseManifest, ReleasePart,
        NANBEIGE42_INT8_V1_COMPATIBILITY, MAX_RELEASE_MANIFEST_BYTES,
    },
    reader::{FnlpqRangeReader, FnlpqReadError},
    safetensors::SafetensorDtype,
};
use crate::native_engine::decode::DecodeCancellationKind;

const COPY_CHUNK_BYTES: usize = 1024 * 1024;

/// Conservative process-ledger workspace for local release verification and
/// reconstruction. The 1-MiB header and 256-KiB manifest caps bound serialized
/// metadata, not the temporary canonical JSON trees and parsed tables. This
/// reserve covers those representations, the bounded directory/census, one
/// 1-MiB copy/hash buffer and the range reader's fixed-chunk scratch.
///
/// Hosts charge this modeled workspace before reading input and retain it
/// through result publication. It does not allocate 128 MiB, grow with artifact
/// payload size, cover transport bookkeeping, or claim an exhaustive RSS cap.
pub const LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

/// Explicit offline reconstruction request.
///
/// `expected_release_manifest_sha256` is the ordinary SHA-256 of the exact
/// canonical manifest bytes, obtained from an independently trusted channel.
/// The manifest file and release parts themselves are therefore not allowed
/// to choose their own authority root.
#[derive(Clone, Debug)]
pub struct LocalReconstructRequest {
    pub manifest: PathBuf,
    pub expected_release_manifest_sha256: String,
    pub parts_dir: PathBuf,
    /// Caller-owned create-new staging pathname. It remains after success.
    pub staging_output: PathBuf,
    /// Final create-new pathname. Publication uses `hard_link`, never replace.
    pub output: PathBuf,
}

/// Explicit restart and new-copy limits for one local reconstruction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LocalReconstructOptions {
    /// Open an existing regular staging file and authenticate its entire prefix
    /// before appending. False preserves the create-new-only default.
    pub resume: bool,
    /// Maximum bytes newly appended by this invocation. Verification reads do
    /// not spend this allowance. Zero permits verification/publication of an
    /// already complete staging file, but cannot add bytes to an incomplete one.
    pub max_new_bytes: Option<u64>,
}

/// Bounded reconstruction phase reported at cooperative checkpoints.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LocalReconstructPhase {
    VerifyPrefix,
    Copy,
    VerifyArtifact,
    Publish,
}

/// Metadata-only progress; byte counters never contain input contents.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocalReconstructProgress {
    pub phase: LocalReconstructPhase,
    pub part_index: Option<usize>,
    /// Retained bytes whose containing source parts have passed their digests.
    pub verified_prefix_bytes: u64,
    /// Bytes appended during this invocation, excluding the retained prefix.
    pub copied_bytes: u64,
    /// Manifest-declared complete artifact length, not a completion claim.
    /// Zero at the initial checkpoint before the manifest has been read.
    pub artifact_bytes: u64,
}

/// Successful reconstruction evidence.
///
/// `directory_durability_confirmed` is intentionally false: safe portable
/// std does not provide the owner/no-follow directory fsync surface required by
/// the product's activation contract. This report is therefore not an
/// activation receipt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalReconstructReport {
    pub release_manifest_sha256: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub part_count: usize,
    pub resumed_bytes: u64,
    pub copied_bytes: u64,
    pub logical_model_sha256: String,
    pub output: PathBuf,
    pub staging_output: PathBuf,
    pub directory_durability_confirmed: bool,
}

/// Read-only verification of an existing caller-owned artifact.
///
/// Every invocation authenticates the supplied manifest pin, rehashes the
/// complete held file, and checks its envelope/census/semantic identities. No
/// release parts, staging paths or network are accessed. This is a cache-hit
/// receipt for the local candidate workflow, never model-root activation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalArtifactVerificationReport {
    pub release_manifest_sha256: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub part_count: usize,
    pub logical_model_sha256: String,
    pub output: PathBuf,
    pub activation_authority: bool,
}

/// Typed refusal for local reconstruction. Default formatting avoids embedding
/// arbitrary file contents or network responses.
#[derive(Debug)]
pub enum PullError {
    InvalidExpectedManifestDigest,
    ManifestIo { operation: &'static str, detail: String },
    Manifest(ManifestError),
    ManifestDigestMismatch { expected: String, observed: String },
    InactiveManifest { state: String },
    InvalidPath(&'static str),
    ResumeLength { expected_max: u64, observed: u64 },
    ResumePrefixMismatch { part: usize, offset: u64 },
    StagingChanged(&'static str),
    Cancelled { cause: DecodeCancellationKind, progress: LocalReconstructProgress },
    CopyBudgetExceeded {
        limit: u64,
        copied_bytes: u64,
        retained_bytes: u64,
        artifact_bytes: u64,
    },
    PartIo { part: usize, operation: &'static str, detail: String },
    PartLength { part: usize, expected: u64, observed: u64 },
    PartDigest { part: usize, expected: String, observed: String },
    ArtifactLength { expected: u64, observed: u64 },
    ArtifactDigest { expected: String, observed: String },
    ExistingArtifact { operation: &'static str, detail: String },
    Container(FnlpqReadError),
    ContainerIdentity(&'static str),
    Publish { operation: &'static str, detail: String },
}

impl fmt::Display for PullError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExpectedManifestDigest => {
                f.write_str("local pull refused: expected manifest digest must be lowercase SHA-256")
            }
            Self::ManifestIo { operation, detail } => {
                write!(f, "local pull manifest {operation} failed: {detail}")
            }
            Self::Manifest(error) => write!(f, "local pull manifest refused: {error}"),
            Self::ManifestDigestMismatch { expected, observed } => write!(
                f,
                "local pull manifest digest mismatch expected={expected} observed={observed}"
            ),
            Self::InactiveManifest { state } => {
                write!(f, "local pull refused: manifest lifecycle state is {state}")
            }
            Self::InvalidPath(reason) => write!(f, "local pull path refused: {reason}"),
            Self::ResumeLength { expected_max, observed } => write!(
                f,
                "local pull resume refused: staging length {observed} exceeds artifact length {expected_max}"
            ),
            Self::ResumePrefixMismatch { part, offset } => write!(
                f,
                "local pull resume refused: staging prefix differs from part {part} at artifact offset {offset}"
            ),
            Self::StagingChanged(reason) => {
                write!(f, "local pull staging changed during reconstruction: {reason}")
            }
            Self::Cancelled { cause, progress } => write!(
                f,
                "local pull cancelled: {cause:?}; phase={:?} verified_prefix_bytes={} copied_bytes={}",
                progress.phase, progress.verified_prefix_bytes, progress.copied_bytes
            ),
            Self::CopyBudgetExceeded { limit, copied_bytes, retained_bytes, artifact_bytes } => write!(
                f,
                "local pull copy budget exhausted: limit={limit} copied_bytes={copied_bytes} retained_bytes={retained_bytes} artifact_bytes={artifact_bytes}; staging preserved for explicit resume"
            ),
            Self::PartIo { part, operation, detail } => {
                write!(f, "local pull part {part} {operation} failed: {detail}")
            }
            Self::PartLength { part, expected, observed } => write!(
                f,
                "local pull part {part} length mismatch expected={expected} observed={observed}"
            ),
            Self::PartDigest { part, expected, observed } => write!(
                f,
                "local pull part {part} digest mismatch expected={expected} observed={observed}"
            ),
            Self::ArtifactLength { expected, observed } => write!(
                f,
                "local pull artifact length mismatch expected={expected} observed={observed}"
            ),
            Self::ArtifactDigest { expected, observed } => write!(
                f,
                "local pull artifact digest mismatch expected={expected} observed={observed}"
            ),
            Self::ExistingArtifact { operation, detail } => {
                write!(f, "local pull cached artifact {operation} failed: {detail}")
            }
            Self::Container(error) => write!(f, "local pull fnlpq verification failed: {error}"),
            Self::ContainerIdentity(field) => {
                write!(f, "local pull fnlpq identity disagrees with manifest field {field}")
            }
            Self::Publish { operation, detail } => {
                write!(f, "local pull publish {operation} failed: {detail}")
            }
        }
    }
}

impl Error for PullError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Manifest(error) => Some(error),
            Self::Container(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ManifestError> for PullError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<FnlpqReadError> for PullError {
    fn from(error: FnlpqReadError) -> Self {
        Self::Container(error)
    }
}

/// Check an existing final artifact before considering any acquisition work.
///
/// `Ok(None)` means the final path was absent after authenticating an active,
/// compatible manifest. An existing corrupt, symlinked, non-regular or unreadable
/// file is an error, never a cache miss that authorizes replacement/download.
/// The held descriptor is used for both the whole-file hash and checked reader.
/// Paths and contents must remain stable in the caller-controlled workspace;
/// observed Unix and Windows pathname replacement rejects, but this is not a hostile-root
/// transaction or an immutability capability.
///
/// The embedding host owns memory admission. The CLI reserves
/// [`LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES`] from its process ledger before
/// invoking this API and retains that charge through receipt publication.
pub fn verify_local_release_cache(
    manifest_path: &Path,
    expected_release_manifest_sha256: &str,
    artifact_path: &Path,
    mut checkpoint: impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<Option<LocalArtifactVerificationReport>, PullError> {
    let mut progress = LocalReconstructProgress {
        phase: LocalReconstructPhase::VerifyArtifact,
        part_index: None,
        verified_prefix_bytes: 0,
        copied_bytes: 0,
        artifact_bytes: 0,
    };
    let result = verify_local_release_cache_inner(
        manifest_path, expected_release_manifest_sha256, artifact_path,
        &mut progress, &mut checkpoint,
    );
    finish_local_operation(progress, &mut checkpoint, result)
}

fn verify_local_release_cache_inner(
    manifest_path: &Path,
    expected_release_manifest_sha256: &str,
    artifact_path: &Path,
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<Option<LocalArtifactVerificationReport>, PullError> {
    reconstruction_checkpoint(*progress, checkpoint)?;
    if manifest_path.as_os_str().is_empty() || artifact_path.as_os_str().is_empty()
        || artifact_path.file_name().is_none()
    {
        return Err(PullError::InvalidPath("manifest and artifact paths must be explicit files"));
    }
    let manifest = read_pinned_manifest(manifest_path, expected_release_manifest_sha256)?;
    verify_authenticated_cache_inner(&manifest, expected_release_manifest_sha256,
        artifact_path, progress, checkpoint)
}

/// Reuse one already authenticated manifest across a complete acquisition.
/// This private seam does not reopen a manifest path or grant new authority.
#[cfg(feature = "asupersync-runtime")]
fn verify_authenticated_release_cache(
    manifest: &ReleaseManifest,
    expected_release_manifest_sha256: &str,
    artifact_path: &Path,
    mut checkpoint: impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<Option<LocalArtifactVerificationReport>, PullError> {
    let mut progress = LocalReconstructProgress {
        phase: LocalReconstructPhase::VerifyArtifact, part_index: None,
        verified_prefix_bytes: 0, copied_bytes: 0, artifact_bytes: manifest.artifact.bytes,
    };
    let result = verify_authenticated_cache_inner(manifest, expected_release_manifest_sha256,
        artifact_path, &mut progress, &mut checkpoint);
    finish_local_operation(progress, &mut checkpoint, result)
}

fn verify_authenticated_cache_inner(
    manifest: &ReleaseManifest,
    expected_release_manifest_sha256: &str,
    artifact_path: &Path,
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<Option<LocalArtifactVerificationReport>, PullError> {
    progress.artifact_bytes = manifest.artifact.bytes;
    reconstruction_checkpoint(*progress, checkpoint)?;
    if artifact_path.as_os_str().is_empty() || artifact_path.file_name().is_none() {
        return Err(PullError::InvalidPath("artifact path must be an explicit file"));
    }
    let named = match fs::symlink_metadata(artifact_path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(PullError::ExistingArtifact {
            operation: "inspect path", detail: error.to_string(),
        }),
    };
    if named.file_type().is_symlink() || !named.is_file() {
        return Err(PullError::ExistingArtifact {
            operation: "regular-file check",
            detail: "existing artifact must be a non-symlink regular file".to_owned(),
        });
    }
    if named.len() != manifest.artifact.bytes {
        return Err(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: named.len(),
        });
    }
    let mut file = File::open(artifact_path).map_err(|error| PullError::ExistingArtifact {
        operation: "open", detail: error.to_string(),
    })?;
    let opened = file.metadata().map_err(|error| PullError::ExistingArtifact {
        operation: "inspect held file", detail: error.to_string(),
    })?;
    if !opened.is_file() || opened.len() != named.len() || !same_file_identity(&named, &opened) {
        return Err(PullError::ExistingArtifact {
            operation: "path stability", detail: "artifact changed while opening".to_owned(),
        });
    }
    let mut buffer = vec![0_u8; COPY_CHUNK_BYTES];
    verify_staged_artifact(&mut file, manifest, &mut buffer, *progress, checkpoint)?;
    let pinned_file = file.try_clone().map_err(|error| PullError::ExistingArtifact {
        operation: "clone held descriptor", detail: error.to_string(),
    })?;
    let reader = match FnlpqRangeReader::from_file_with_checkpoint(
        pinned_file, || checkpoint(*progress),
    ) {
        Ok(reader) => reader,
        Err(FnlpqReadError::Cancelled(cause)) => return Err(PullError::Cancelled { cause, progress: *progress }),
        Err(error) => return Err(PullError::Container(error)),
    };
    verify_container_identity(&reader, manifest, *progress, checkpoint)?;
    reconstruction_checkpoint(*progress, checkpoint)?;
    check_staging_path(&file, artifact_path, manifest.artifact.bytes)?;
    Ok(Some(LocalArtifactVerificationReport {
        release_manifest_sha256: expected_release_manifest_sha256.to_owned(),
        artifact_sha256: manifest.artifact.sha256.clone(),
        artifact_bytes: manifest.artifact.bytes,
        part_count: manifest.parts.len(),
        logical_model_sha256: manifest.digests.logical_model_sha256.clone(),
        output: artifact_path.to_owned(),
        activation_authority: false,
    }))
}

/// Reconstruct one explicit local release package without network access.
///
/// Ordering is deliberate:
/// 1. authenticate and compatibility-check the manifest before opening parts;
/// 2. create the staging output with create-new semantics;
/// 3. verify every part while copying in canonical order;
/// 4. sync and re-read the complete staged artifact;
/// 5. validate the fnlpq container and manifest-bound identities;
/// 6. atomically create the final name with a no-replace hard link.
///
/// This does not activate the model and does not grant model-root authority.
pub fn reconstruct_local_release(
    request: &LocalReconstructRequest,
) -> Result<LocalReconstructReport, PullError> {
    reconstruct_local_release_with_options(request, &LocalReconstructOptions::default(), |_| None)
}

/// Reconstruct or explicitly resume one local package with bounded copy work.
///
/// Resume never trusts the staging filename, length, or an unauthenticated
/// journal as evidence of its contents. Every retained byte is compared with
/// its source part, and each such source part is hashed in full, before the
/// first append. Even an incomplete last part must pass that preflight. A
/// mismatch refuses the operation without truncation or repair. Source parts
/// remain required when resuming an already complete staging file.
///
/// Checkpoints occur before manifest/staging/part work and between bounded reads/writes,
/// including prefix, whole-file and container verification. A synchronous
/// filesystem call cannot be preempted. Cancellation and copy-budget failure
/// preserve staging and return no successful report; only final publication
/// produces success. The byte budget counts new copied bytes, not verification
/// reads, and is not a claim about total IO, wall time, or durable activation.
pub fn reconstruct_local_release_with_options(
    request: &LocalReconstructRequest,
    options: &LocalReconstructOptions,
    checkpoint: impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<LocalReconstructReport, PullError> {
    reconstruct_with_prefix_policy(request, options, PrefixSource::ReleaseParts(&request.parts_dir), checkpoint)
}

/// Resume offline from independently authenticated complete parts in staging.
/// Only the incomplete and subsequent parts need to be present in `parts_dir`.
/// A partial part has no digest of its own, so it must match the corresponding
/// prefix of a full, digest-verified source part before copying can continue.
pub fn resume_local_release_from_staged_parts(
    request: &LocalReconstructRequest,
    max_new_bytes: Option<u64>,
    checkpoint: impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<LocalReconstructReport, PullError> {
    let options = LocalReconstructOptions { resume: true, max_new_bytes };
    reconstruct_with_prefix_policy(request, &options, PrefixSource::StagedCompleteParts(&request.parts_dir), checkpoint)
}

#[derive(Clone, Copy)]
enum PrefixSource<'a> {
    ReleaseParts(&'a Path),
    StagedCompleteParts(&'a Path),
}

impl<'a> PrefixSource<'a> {
    fn parts_dir(self) -> &'a Path {
        match self {
            Self::ReleaseParts(path) | Self::StagedCompleteParts(path) => path,
        }
    }
}

fn reconstruct_with_prefix_policy(
    request: &LocalReconstructRequest,
    options: &LocalReconstructOptions,
    prefix_source: PrefixSource<'_>,
    mut checkpoint: impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<LocalReconstructReport, PullError> {
    let mut progress = LocalReconstructProgress {
        phase: if options.resume {
            LocalReconstructPhase::VerifyPrefix
        } else {
            LocalReconstructPhase::Copy
        },
        part_index: None,
        verified_prefix_bytes: 0,
        copied_bytes: 0,
        // No manifest IO is authorized until the original caller control has
        // accepted this phase. The complete size is unknown at that boundary.
        artifact_bytes: 0,
    };
    let result = reconstruct_local_release_inner(request, options, prefix_source, &mut progress, &mut checkpoint);
    finish_local_operation(progress, &mut checkpoint, result)
}

fn reconstruct_local_release_inner(
    request: &LocalReconstructRequest,
    options: &LocalReconstructOptions,
    prefix_source: PrefixSource<'_>,
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<LocalReconstructReport, PullError> {
    reconstruction_checkpoint(*progress, checkpoint)?;
    validate_request_paths(request)?;
    let manifest = read_pinned_manifest(&request.manifest, &request.expected_release_manifest_sha256)?;
    reconstruct_authenticated_inner(ReconstructionPaths::from_request(request),
        &request.expected_release_manifest_sha256, &manifest, options, prefix_source, progress, checkpoint)
}

#[derive(Clone, Copy)]
struct ReconstructionPaths<'a> {
    parts_dir: &'a Path,
    staging_output: &'a Path,
    output: &'a Path,
}

impl<'a> ReconstructionPaths<'a> {
    fn from_request(request: &'a LocalReconstructRequest) -> Self {
        Self { parts_dir: &request.parts_dir, staging_output: &request.staging_output, output: &request.output }
    }
}

/// Complete local reconstruction from the same pinned manifest that authorized
/// network acquisition. No manifest file is created, reopened or re-fetched.
#[cfg(feature = "asupersync-runtime")]
fn reconstruct_authenticated_release(
    paths: ReconstructionPaths<'_>,
    expected_release_manifest_sha256: &str,
    manifest: &ReleaseManifest,
    options: &LocalReconstructOptions,
    mut checkpoint: impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<LocalReconstructReport, PullError> {
    let mut progress = LocalReconstructProgress {
        phase: if options.resume { LocalReconstructPhase::VerifyPrefix } else { LocalReconstructPhase::Copy },
        part_index: None, verified_prefix_bytes: 0, copied_bytes: 0,
        artifact_bytes: manifest.artifact.bytes,
    };
    let result = reconstruct_authenticated_inner(paths, expected_release_manifest_sha256, manifest,
        options, PrefixSource::ReleaseParts(paths.parts_dir), &mut progress, &mut checkpoint);
    finish_local_operation(progress, &mut checkpoint, result)
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_authenticated_inner(
    paths: ReconstructionPaths<'_>,
    expected_release_manifest_sha256: &str,
    manifest: &ReleaseManifest,
    options: &LocalReconstructOptions,
    prefix_source: PrefixSource<'_>,
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<LocalReconstructReport, PullError> {
    reconstruction_checkpoint(*progress, checkpoint)?;
    validate_reconstruction_paths(paths)?;
    progress.artifact_bytes = manifest.artifact.bytes;
    reconstruction_checkpoint(*progress, checkpoint)?;
    let mut staging = open_staging(paths.staging_output, options.resume)?;
    let resumed_bytes = staging.metadata().map_err(|error| PullError::Publish {
        operation: "inspect opened staging length",
        detail: error.to_string(),
    })?.len();
    if resumed_bytes > manifest.artifact.bytes {
        return Err(PullError::ResumeLength {
            expected_max: manifest.artifact.bytes,
            observed: resumed_bytes,
        });
    }
    let mut buffer = vec![0_u8; COPY_CHUNK_BYTES];
    let prefix = if resumed_bytes == 0 {
        VerifiedPrefix { bytes: 0, partial: None }
    } else {
        verify_retained_prefix(
            &mut staging, manifest, prefix_source, resumed_bytes, &mut buffer, progress, checkpoint,
        )?
    };
    check_staging_path(&staging, paths.staging_output, resumed_bytes)?;
    progress.phase = LocalReconstructPhase::Copy;
    progress.part_index = None;
    copy_remaining_parts(
        &mut staging, manifest, paths.parts_dir, prefix, options,
        progress, checkpoint,
    )?;

    verify_and_publish_staged_artifact(
        &mut staging, manifest, paths.staging_output, paths.output,
        &mut buffer, progress, checkpoint,
    )?;

    Ok(LocalReconstructReport {
        release_manifest_sha256: expected_release_manifest_sha256.to_owned(),
        artifact_sha256: manifest.artifact.sha256.clone(),
        artifact_bytes: manifest.artifact.bytes,
        part_count: manifest.parts.len(),
        resumed_bytes,
        copied_bytes: progress.copied_bytes,
        logical_model_sha256: manifest.digests.logical_model_sha256.clone(),
        output: paths.output.to_owned(),
        staging_output: paths.staging_output.to_owned(),
        directory_durability_confirmed: false,
    })
}

/// Shared final integrity and no-replace publication boundary for explicit
/// caller-controlled local and direct-network candidate staging.
fn verify_and_publish_staged_artifact(
    staging: &mut File,
    manifest: &ReleaseManifest,
    staging_output: &Path,
    output: &Path,
    buffer: &mut [u8],
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<(), PullError> {
    check_mutable_staging_file(staging)?;
    staging.flush().map_err(|error| PullError::Publish {
        operation: "flush staging output",
        detail: error.to_string(),
    })?;
    staging.sync_all().map_err(|error| PullError::Publish {
        operation: "sync staging output",
        detail: error.to_string(),
    })?;
    progress.phase = LocalReconstructPhase::VerifyArtifact;
    progress.part_index = None;
    verify_staged_artifact(
        staging, manifest, buffer, *progress, checkpoint,
    )?;
    let pinned_file = staging.try_clone().map_err(|error| PullError::Publish {
        operation: "clone held staging descriptor",
        detail: error.to_string(),
    })?;
    let reader = match FnlpqRangeReader::from_file_with_checkpoint(
        pinned_file, || checkpoint(*progress),
    ) {
        Ok(reader) => reader,
        Err(FnlpqReadError::Cancelled(cause)) => {
            return Err(PullError::Cancelled { cause, progress: *progress });
        }
        Err(error) => return Err(PullError::Container(error)),
    };
    verify_container_identity(&reader, manifest, *progress, checkpoint)?;

    progress.phase = LocalReconstructPhase::Publish;
    reconstruction_checkpoint(*progress, checkpoint)?;
    check_staging_path(staging, staging_output, manifest.artifact.bytes)?;
    check_mutable_staging_file(staging)?;
    // Hard-link publication cannot replace an existing destination. The held
    // descriptor stays alive through validation and publication; path checks
    // also detect observed replacement. They are not a no-follow transaction
    // against concurrent hostile mutation of the caller-controlled workspace.
    fs::hard_link(staging_output, output).map_err(|error| PullError::Publish {
        operation: "create final no-replace hard link",
        detail: error.to_string(),
    })?;
    check_staging_path(staging, output, manifest.artifact.bytes)?;
    // Publication may already be visible when the enclosing invocation stops.
    // Keep the verified file, but never turn that late stop into success.
    reconstruction_checkpoint(*progress, checkpoint)
}

fn reconstruction_checkpoint(
    progress: LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<(), PullError> {
    match checkpoint(progress) {
        Some(cause) => Err(PullError::Cancelled { cause, progress }),
        None => Ok(()),
    }
}

fn finish_local_operation<T>(
    progress: LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
    result: Result<T, PullError>,
) -> Result<T, PullError> {
    if matches!(&result, Err(PullError::Cancelled { .. })) {
        return result;
    }
    // Every error path participates, including failed manifest reads, held
    // file validation, synchronization and no-replace publication. These
    // synchronous operations cannot preempt the original caller's stop.
    reconstruction_checkpoint(progress, checkpoint)?;
    result
}

/// Take exclusive writer ownership without waiting on another acquisition's
/// network or disk work. Keep the returned handle until publication or abort.
/// Read-only observers (including verification of a newly linked final) are
/// permitted. Close/process exit releases ownership without lockfile cleanup.
fn open_staging_writer(
    path: &Path,
    options: &mut OpenOptions,
) -> std::io::Result<File> {
    #[cfg(windows)]
    {
        // A byte-range lock on Windows would also exclude ordinary readers,
        // even through the published hard link. Deny sharing write access at
        // open instead. Keep read and delete sharing for readers and links.
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        const FILE_SHARE_DELETE: u32 = 0x4;
        options.share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
    }
    let file = options.open(path)?;
    #[cfg(not(windows))]
    file.try_lock().map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => std::io::Error::new(
            std::io::ErrorKind::WouldBlock, "another acquisition holds the staging file",
        ),
        std::fs::TryLockError::Error(error) => error,
    })?;
    Ok(file)
}

fn open_staging(path: &Path, resume: bool) -> Result<File, PullError> {
    let retained = if resume {
        let metadata = fs::symlink_metadata(path).map_err(|error| PullError::Publish {
            operation: "inspect existing resume staging",
            detail: error.to_string(),
        })?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(PullError::InvalidPath(
                "resume staging must be an existing non-symlink regular file",
            ));
        }
        Some(metadata)
    } else {
        None
    };
    // Windows append mode omits FILE_WRITE_DATA, which set_len needs to
    // discard failed ranges and verified quarantine suffixes. The exclusive
    // writer establishes every subsequent write position during verification
    // or rollback. Keep kernel append semantics on platforms that support both.
    let mut file = open_staging_writer(
        path, OpenOptions::new().read(true).write(true).append(!cfg!(windows)).create_new(!resume),
    )
        .map_err(|error| PullError::Publish {
            operation: if resume { "open existing resume staging" } else { "create-new staging output" },
            detail: error.to_string(),
        })?;
    let opened = file.metadata().map_err(|error| PullError::Publish {
        operation: "inspect opened staging",
        detail: error.to_string(),
    })?;
    if !opened.is_file() {
        return Err(PullError::InvalidPath("staging handle must refer to a regular file"));
    }
    if retained.as_ref().is_some_and(|before| {
        before.len() != opened.len() || !same_file_identity(before, &opened)
    }) {
        return Err(PullError::StagingChanged("resume target changed while opening"));
    }
    check_mutable_staging_file(&file)?;
    if cfg!(windows) && resume {
        file.seek(SeekFrom::End(0)).map_err(|error| PullError::Publish {
            operation: "seek retained staging end", detail: error.to_string(),
        })?;
    }
    Ok(file)
}

/// A no-replace publication deliberately leaves staging and final names on
/// one inode. Reopening that stage for append/truncation would modify the
/// published artifact through its alias. Require a unique held file before
/// every mutation, separately from readonly path/identity verification.
/// This detects observed aliases within the stable-path candidate contract;
/// it does not create a hostile-root or concurrent-writer capability.
fn check_mutable_staging_file(file: &File) -> Result<(), PullError> {
    let metadata = file.metadata().map_err(|error| PullError::Publish {
        operation: "inspect mutable staging links", detail: error.to_string(),
    })?;
    if !metadata.is_file() || !has_one_file_link(&metadata) {
        return Err(PullError::StagingChanged(
            "mutable staging must be a regular file with exactly one filesystem link",
        ));
    }
    Ok(())
}

fn has_one_file_link(metadata: &Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        metadata.nlink() == 1
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Unknown link ownership is not authority to change retained bytes.
        metadata.number_of_links() == Some(1)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = metadata;
        false
    }
}

// Unix path metadata includes the device and inode. Windows path metadata may
// omit identifiers; check_staging_path compares open handles on that target.
#[cfg(unix)]
fn same_file_identity(left: &Metadata, right: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    left.dev() == right.dev() && left.ino() == right.ino()
}

#[cfg(not(unix))]
fn same_file_identity(_left: &Metadata, _right: &Metadata) -> bool {
    true
}

fn check_staging_path(file: &File, path: &Path, expected_len: u64) -> Result<(), PullError> {
    let held = file.metadata().map_err(|error| PullError::Publish {
        operation: "inspect held staging",
        detail: error.to_string(),
    })?;
    let named = fs::symlink_metadata(path).map_err(|error| PullError::Publish {
        operation: "inspect named staging",
        detail: error.to_string(),
    })?;
    if !held.is_file() || !named.is_file() || named.file_type().is_symlink()
        || !same_file_identity(&held, &named)
    {
        return Err(PullError::StagingChanged("held and named regular files disagree"));
    }
    if held.len() != expected_len || named.len() != expected_len {
        return Err(PullError::StagingChanged("staging length changed unexpectedly"));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        // Obtain the pathname's identity through a second handle. Opening the
        // reparse point itself prevents a link from borrowing its target's ID.
        let named = OpenOptions::new().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path).and_then(|file| file.metadata()).map_err(|error| PullError::Publish {
                operation: "inspect named file identity", detail: error.to_string(),
            })?;
        let identity = |meta: &Metadata| meta.volume_serial_number().zip(meta.file_index());
        let held_id = identity(&held).ok_or(PullError::StagingChanged("held file identity unavailable"))?;
        if !named.is_file() || named.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
            || named.len() != expected_len || Some(held_id) != identity(&named)
        {
            return Err(PullError::StagingChanged("held and named regular files disagree"));
        }
    }
    Ok(())
}

fn open_part(parts_dir: &Path, index: usize, part: &ReleasePart) -> Result<File, PullError> {
    let path = parts_dir.join(&part.name);
    let before = fs::symlink_metadata(&path).map_err(|error| PullError::PartIo {
        part: index, operation: "symlink_metadata", detail: error.to_string(),
    })?;
    if !before.is_file() || before.file_type().is_symlink() {
        return Err(PullError::PartIo {
            part: index,
            operation: "regular-file check",
            detail: "release part must be a non-symlink regular file".to_owned(),
        });
    }
    let file = File::open(&path).map_err(|error| PullError::PartIo {
        part: index, operation: "open", detail: error.to_string(),
    })?;
    let after = file.metadata().map_err(|error| PullError::PartIo {
        part: index, operation: "opened metadata", detail: error.to_string(),
    })?;
    if !after.is_file() || !same_file_identity(&before, &after) {
        return Err(PullError::PartIo {
            part: index,
            operation: "opened regular-file check",
            detail: "release part changed while opening".to_owned(),
        });
    }
    if before.len() != part.bytes || after.len() != part.bytes {
        return Err(PullError::PartLength {
            part: index, expected: part.bytes,
            observed: if after.len() != part.bytes { after.len() } else { before.len() },
        });
    }
    Ok(file)
}

fn read_part_chunk(
    file: &mut File,
    buffer: &mut [u8],
    index: usize,
    part: &ReleasePart,
    read_bytes: &mut u64,
) -> Result<usize, PullError> {
    let read = file.read(buffer).map_err(|error| PullError::PartIo {
        part: index, operation: "read", detail: error.to_string(),
    })?;
    *read_bytes = read_bytes.checked_add(read as u64).ok_or(PullError::PartLength {
        part: index, expected: part.bytes, observed: u64::MAX,
    })?;
    if *read_bytes > part.bytes {
        return Err(PullError::PartLength {
            part: index, expected: part.bytes, observed: *read_bytes,
        });
    }
    Ok(read)
}

fn verify_part(
    index: usize,
    part: &ReleasePart,
    read_bytes: u64,
    hasher: Sha256,
) -> Result<(), PullError> {
    if read_bytes != part.bytes {
        return Err(PullError::PartLength {
            part: index, expected: part.bytes, observed: read_bytes,
        });
    }
    let observed = hex_lower(&hasher.finalize());
    if observed != part.sha256 {
        return Err(PullError::PartDigest {
            part: index, expected: part.sha256.clone(), observed,
        });
    }
    Ok(())
}

// For a partial last part, keep the authenticated descriptor and SHA-256
// state at the staging boundary. Copy can begin at the first missing byte.
struct VerifiedPrefix {
    bytes: u64,
    partial: Option<(File, Sha256)>,
}

fn verify_retained_prefix(
    staging: &mut File,
    manifest: &ReleaseManifest,
    prefix_source: PrefixSource<'_>,
    retained_bytes: u64,
    buffer: &mut [u8],
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<VerifiedPrefix, PullError> {
    staging.seek(SeekFrom::Start(0)).map_err(|error| PullError::Publish {
        operation: "seek retained staging prefix", detail: error.to_string(),
    })?;
    let mut retained = vec![0_u8; buffer.len()];
    let mut part_start = 0_u64;
    let mut partial = None;
    for (index, part) in manifest.parts.iter().enumerate() {
        if part_start >= retained_bytes {
            break;
        }
        progress.part_index = Some(index);
        reconstruction_checkpoint(*progress, checkpoint)?;
        let prefix_in_part = (retained_bytes - part_start).min(part.bytes);
        if matches!(prefix_source, PrefixSource::StagedCompleteParts(_)) && prefix_in_part == part.bytes {
            let mut hasher = Sha256::new();
            let mut remaining = part.bytes;
            while remaining != 0 {
                reconstruction_checkpoint(*progress, checkpoint)?;
                let count = remaining.min(buffer.len() as u64) as usize;
                staging.read_exact(&mut buffer[..count]).map_err(|error| PullError::Publish {
                    operation: "read complete retained part", detail: error.to_string(),
                })?;
                hasher.update(&buffer[..count]);
                remaining -= count as u64;
            }
            verify_part(index, part, part.bytes, hasher)?;
        } else {
            let mut source = open_part(prefix_source.parts_dir(), index, part)?;
            let mut part_bytes = 0_u64;
            let mut boundary_hash = None;
            let mut hasher = Sha256::new();
            loop {
                reconstruction_checkpoint(*progress, checkpoint)?;
                let before = part_bytes;
                let read = read_part_chunk(&mut source, buffer, index, part, &mut part_bytes)?;
                if read == 0 {
                    break;
                }
                let compare = prefix_in_part.saturating_sub(before).min(read as u64) as usize;
                if compare != 0 {
                    staging.read_exact(&mut retained[..compare]).map_err(|error| PullError::Publish {
                        operation: "read retained staging prefix", detail: error.to_string(),
                    })?;
                    if let Some(mismatch) = retained[..compare].iter()
                        .zip(&buffer[..compare]).position(|(left, right)| left != right)
                    {
                        return Err(PullError::ResumePrefixMismatch {
                            part: index, offset: part_start + before + mismatch as u64,
                        });
                    }
                    hasher.update(&buffer[..compare]);
                    if prefix_in_part < part.bytes && before + compare as u64 == prefix_in_part {
                        boundary_hash = Some(hasher.clone());
                    }
                }
                hasher.update(&buffer[compare..read]);
            }
            verify_part(index, part, part_bytes, hasher)?;
            if let Some(boundary_hash) = boundary_hash {
                source.seek(SeekFrom::Start(prefix_in_part)).map_err(|error| PullError::PartIo {
                    part: index, operation: "seek verified part suffix", detail: error.to_string(),
                })?;
                partial = Some((source, boundary_hash));
            }
        }
        progress.verified_prefix_bytes = part_start + prefix_in_part;
        reconstruction_checkpoint(*progress, checkpoint)?;
        part_start = part_start.checked_add(part.bytes).ok_or(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: u64::MAX,
        })?;
    }
    if progress.verified_prefix_bytes != retained_bytes {
        return Err(PullError::StagingChanged("retained prefix exceeds the verified part sequence"));
    }
    Ok(VerifiedPrefix { bytes: retained_bytes, partial })
}

fn copy_remaining_parts(
    staging: &mut File,
    manifest: &ReleaseManifest,
    parts_dir: &Path,
    prefix: VerifiedPrefix,
    options: &LocalReconstructOptions,
    progress: &mut LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<(), PullError> {
    let VerifiedPrefix { bytes: retained_bytes, mut partial } = prefix;
    let mut buffer = vec![0_u8; COPY_CHUNK_BYTES];
    let mut part_start = 0_u64;
    for (index, part) in manifest.parts.iter().enumerate() {
        let part_end = part_start.checked_add(part.bytes).ok_or(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: u64::MAX,
        })?;
        if part_end <= retained_bytes {
            part_start = part_end;
            continue;
        }
        progress.part_index = Some(index);
        reconstruction_checkpoint(*progress, checkpoint)?;
        let mut part_bytes = retained_bytes.saturating_sub(part_start);
        let (mut source, mut hasher) = if part_bytes == 0 {
            (open_part(parts_dir, index, part)?, Sha256::new())
        } else {
            partial.take().ok_or(PullError::StagingChanged("missing verified part suffix"))?
        };
        let copied_before_part = progress.copied_bytes;
        let integrity = loop {
            reconstruction_checkpoint(*progress, checkpoint)?;
            let read = match read_part_chunk(&mut source, &mut buffer, index, part, &mut part_bytes) {
                Ok(bytes) => bytes,
                Err(error @ PullError::PartLength { .. }) => break Err(error),
                Err(error) => return Err(error),
            };
            if read == 0 {
                break verify_part(index, part, part_bytes, hasher);
            }
            hasher.update(&buffer[..read]);
            let allowed = options.max_new_bytes
                .map_or(read as u64, |limit| limit.saturating_sub(progress.copied_bytes))
                .min(read as u64) as usize;
            if allowed != 0 {
                check_mutable_staging_file(staging)?;
                staging.write_all(&buffer[..allowed]).map_err(|error| PullError::Publish {
                    operation: "append staging output", detail: error.to_string(),
                })?;
                progress.copied_bytes = progress.copied_bytes.checked_add(allowed as u64)
                    .ok_or(PullError::ArtifactLength {
                        expected: manifest.artifact.bytes, observed: u64::MAX,
                    })?;
                reconstruction_checkpoint(*progress, checkpoint)?;
            }
            if allowed < read {
                return Err(PullError::CopyBudgetExceeded {
                    limit: options.max_new_bytes.unwrap_or(0),
                    copied_bytes: progress.copied_bytes,
                    retained_bytes: retained_bytes.checked_add(progress.copied_bytes)
                        .ok_or(PullError::ArtifactLength {
                            expected: manifest.artifact.bytes, observed: u64::MAX,
                        })?,
                    artifact_bytes: manifest.artifact.bytes,
                });
            }
        };
        if let Err(error) = integrity {
            // A repaired source must be able to resume. Leave the invocation's
            // original prefix and every earlier accepted part byte-for-byte
            // intact, discarding only writes from this rejected source part.
            if progress.copied_bytes > copied_before_part {
                let expected = retained_bytes.checked_add(progress.copied_bytes)
                    .ok_or(PullError::StagingChanged("copy length overflow before rollback"))?;
                check_mutable_staging_file(staging)?;
                let current = staging.metadata().map_err(|error| PullError::Publish {
                    operation: "inspect rejected part staging", detail: error.to_string(),
                })?.len();
                if current != expected {
                    return Err(PullError::StagingChanged("unexpected length before rejected part rollback"));
                }
                staging.set_len(part_start.max(retained_bytes)).map_err(|error| PullError::Publish {
                    operation: "roll back rejected local part", detail: error.to_string(),
                })?;
                progress.copied_bytes = copied_before_part;
                staging.sync_all().map_err(|error| PullError::Publish {
                    operation: "sync rejected local part rollback", detail: error.to_string(),
                })?;
            }
            return Err(error);
        }
        part_start = part_end;
    }
    let completed = retained_bytes.checked_add(progress.copied_bytes)
        .ok_or(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: u64::MAX,
        })?;
    if completed != manifest.artifact.bytes {
        return Err(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: completed,
        });
    }
    Ok(())
}

fn verify_staged_artifact(
    staging: &mut File,
    manifest: &ReleaseManifest,
    buffer: &mut [u8],
    progress: LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<(), PullError> {
    reconstruction_checkpoint(progress, checkpoint)?;
    staging.seek(SeekFrom::Start(0)).map_err(|error| PullError::Publish {
        operation: "seek complete staging artifact", detail: error.to_string(),
    })?;
    let mut bytes = 0_u64;
    let mut hasher = Sha256::new();
    loop {
        reconstruction_checkpoint(progress, checkpoint)?;
        let read = staging.read(buffer).map_err(|error| PullError::Publish {
            operation: "rehash complete staging artifact", detail: error.to_string(),
        })?;
        if read == 0 {
            break;
        }
        bytes = bytes.checked_add(read as u64).ok_or(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: u64::MAX,
        })?;
        if bytes > manifest.artifact.bytes {
            return Err(PullError::ArtifactLength {
                expected: manifest.artifact.bytes, observed: bytes,
            });
        }
        hasher.update(&buffer[..read]);
    }
    if bytes != manifest.artifact.bytes {
        return Err(PullError::ArtifactLength {
            expected: manifest.artifact.bytes, observed: bytes,
        });
    }
    let observed = hex_lower(&hasher.finalize());
    if observed != manifest.artifact.sha256 {
        return Err(PullError::ArtifactDigest {
            expected: manifest.artifact.sha256.clone(), observed,
        });
    }
    Ok(())
}

fn read_pinned_manifest(path: &Path, expected: &str) -> Result<ReleaseManifest, PullError> {
    validate_sha256_text(expected).ok_or(PullError::InvalidExpectedManifestDigest)?;
    let bytes = read_manifest(path)?;
    parse_pinned_manifest(&bytes, expected)
}

fn parse_pinned_manifest(bytes: &[u8], expected: &str) -> Result<ReleaseManifest, PullError> {
    validate_sha256_text(expected).ok_or(PullError::InvalidExpectedManifestDigest)?;
    let observed = release_manifest_sha256(bytes);
    if observed != expected {
        return Err(PullError::ManifestDigestMismatch {
            expected: expected.to_owned(), observed,
        });
    }
    let manifest = ReleaseManifest::parse(bytes)?;
    manifest.validate_for(NANBEIGE42_INT8_V1_COMPATIBILITY)?;
    if manifest.lifecycle.state != "active" {
        return Err(PullError::InactiveManifest { state: manifest.lifecycle.state.clone() });
    }
    Ok(manifest)
}

fn read_manifest(path: &Path) -> Result<Vec<u8>, PullError> {
    let metadata = fs::symlink_metadata(path).map_err(|error| PullError::ManifestIo {
        operation: "symlink_metadata",
        detail: error.to_string(),
    })?;
    if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
        return Err(PullError::ManifestIo {
            operation: "regular-file check",
            detail: "manifest must be a non-symlink regular file".to_owned(),
        });
    }
    if metadata.len() > MAX_RELEASE_MANIFEST_BYTES as u64 {
        return Err(PullError::ManifestIo {
            operation: "size check",
            detail: format!("manifest exceeds {MAX_RELEASE_MANIFEST_BYTES} bytes"),
        });
    }
    let file = File::open(path).map_err(|error| PullError::ManifestIo {
        operation: "open",
        detail: error.to_string(),
    })?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(MAX_RELEASE_MANIFEST_BYTES + 1)
        .map_err(|_| PullError::ManifestIo {
            operation: "allocation",
            detail: "manifest allocation refused".to_owned(),
        })?;
    file.take(MAX_RELEASE_MANIFEST_BYTES as u64 + 1).read_to_end(&mut bytes)
        .map_err(|error| PullError::ManifestIo {
            operation: "read",
            detail: error.to_string(),
        })?;
    if bytes.len() > MAX_RELEASE_MANIFEST_BYTES {
        return Err(PullError::ManifestIo {
            operation: "size check",
            detail: format!("manifest exceeds {MAX_RELEASE_MANIFEST_BYTES} bytes"),
        });
    }
    Ok(bytes)
}

fn validate_request_paths(request: &LocalReconstructRequest) -> Result<(), PullError> {
    if request.manifest.as_os_str().is_empty() {
        return Err(PullError::InvalidPath("all paths must be explicit and non-empty"));
    }
    validate_reconstruction_paths(ReconstructionPaths::from_request(request))
}

fn validate_reconstruction_paths(paths: ReconstructionPaths<'_>) -> Result<(), PullError> {
    if paths.parts_dir.as_os_str().is_empty() || paths.staging_output.as_os_str().is_empty()
        || paths.output.as_os_str().is_empty()
    {
        return Err(PullError::InvalidPath("all paths must be explicit and non-empty"));
    }
    if paths.staging_output == paths.output {
        return Err(PullError::InvalidPath(
            "staging output and final output must be different paths",
        ));
    }
    let staging_parent = paths.staging_output.parent().unwrap_or_else(|| Path::new("."));
    let output_parent = paths.output.parent().unwrap_or_else(|| Path::new("."));
    if staging_parent != output_parent {
        return Err(PullError::InvalidPath(
            "staging output and final output must have the same parent directory",
        ));
    }
    if paths.staging_output.file_name().is_none() || paths.output.file_name().is_none() {
        return Err(PullError::InvalidPath("output paths must name files"));
    }
    Ok(())
}

pub(super) fn verify_container_identity(
    reader: &FnlpqRangeReader,
    manifest: &ReleaseManifest,
    progress: LocalReconstructProgress,
    checkpoint: &mut impl FnMut(LocalReconstructProgress) -> Option<DecodeCancellationKind>,
) -> Result<(), PullError> {
    if reader.prelude().file_len != manifest.artifact.bytes {
        return Err(PullError::ContainerIdentity("artifact.bytes"));
    }
    if reader.model_id() != manifest.model_id {
        return Err(PullError::ContainerIdentity("model_id"));
    }
    if reader.revision() != manifest.source_revision {
        return Err(PullError::ContainerIdentity("source_revision"));
    }
    if reader.recipe_id() != manifest.compatibility.recipe_id {
        return Err(PullError::ContainerIdentity("compatibility.recipe_id"));
    }
    if reader.source_root_sha256() != manifest.source.source_root_sha256 {
        return Err(PullError::ContainerIdentity("source.source_root_sha256"));
    }
    if reader.logical_model_sha256() != manifest.digests.logical_model_sha256 {
        return Err(PullError::ContainerIdentity("digests.logical_model_sha256"));
    }
    if reader.packing_set_sha256() != manifest.digests.packing_set_sha256 {
        return Err(PullError::ContainerIdentity("digests.packing_set_sha256"));
    }
    if reader.license_bundle_sha256() != manifest.license_bundle_sha256 {
        return Err(PullError::ContainerIdentity("license_bundle_sha256"));
    }
    // The admitted Nanbeige reader has already checked all 201 sorted BF16
    // names and shapes. Census rows use original logical bytes, even when
    // the physical data mapping contains quantized weights.
    let census = census_digest(reader.tensors().iter().map(|tensor| {
        (tensor.name.as_str(), SafetensorDtype::Bf16, tensor.shape.as_slice(), tensor.logical_bytes)
    })).map_err(|_| PullError::ContainerIdentity("digests.census_sha256"))?;
    if census != manifest.digests.census_sha256 {
        return Err(PullError::ContainerIdentity("digests.census_sha256"));
    }
    // Source files embedded verbatim can be checked against both the source
    // inventory and (for the tokenizer) the task-facing digest in one read.
    // The chat template is extracted from the source tokenizer configuration.
    for (kind, source_name, digest, field) in [
        (SectionKind::TokenizerModel, Some("tokenizer.model"), Some(&manifest.digests.tokenizer_sha256), "digests.tokenizer_sha256"),
        (SectionKind::ChatTemplate, None, Some(&manifest.digests.template_sha256), "digests.template_sha256"),
        (SectionKind::ModelConfig, Some("config.json"), None, "config.json"),
        (SectionKind::TokenizerConfig, Some("tokenizer_config.json"), None, "tokenizer_config.json"),
    ] {
        let source = source_name.and_then(|name| {
            manifest.source.files.iter().find(|entry| entry.name == name).map(|entry| (name, entry))
        });
        if digest.is_none() && source.is_none() {
            continue;
        }
        let section = reader.sections().iter().find(|section| section.kind == kind)
            .ok_or(PullError::ContainerIdentity(field))?;
        if let Some((name, entry)) = source
            && section.stored_len != entry.bytes
        {
            return Err(PullError::ContainerIdentity(name));
        }
        let raw = match reader.raw_section_sha256_with_checkpoint(section.ordinal, || checkpoint(progress)) {
            Ok(digest) => hex_lower(&digest),
            Err(FnlpqReadError::Cancelled(cause)) => return Err(PullError::Cancelled { cause, progress }),
            Err(error) => return Err(PullError::Container(error)),
        };
        if digest.is_some_and(|expected| *expected != raw) {
            return Err(PullError::ContainerIdentity(field));
        }
        if let Some((name, entry)) = source
            && entry.sha256 != raw
        {
            return Err(PullError::ContainerIdentity(name));
        }
    }
    Ok(())
}

fn validate_sha256_text(value: &str) -> Option<()> {
    (value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    .then_some(())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use crate::artifact::manifest::{
        ReleaseArtifact, ReleaseCompatibility, ReleaseDigests, ReleaseLifecycle,
        ReleaseSourceClosure,
    };

    static NEXT_TRANSFER_FIXTURE: AtomicU64 = AtomicU64::new(0);

    // Only the private byte-transfer helpers consume this scaled inventory.
    // Public reconstruction still passes ReleaseManifest::parse/validate_for
    // and therefore cannot select a test-sized nonfinal release part.
    fn transfer_fixture() -> (PathBuf, ReleaseManifest, Vec<u8>) {
        let sequence = NEXT_TRANSFER_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "fnlp-local-transfer-{}-{sequence}", std::process::id(),
        ));
        fs::create_dir(&root).expect("new transfer fixture directory");
        let mut combined = Vec::new();
        let mut parts = Vec::new();
        for (index, bytes) in [b"abc".as_slice(), b"DEFG", b"hijkl"].iter().enumerate() {
            let name = format!("fixture.part{index:02}");
            let mut file = OpenOptions::new().write(true).create_new(true)
                .open(root.join(&name)).expect("create unique source part");
            file.write_all(bytes).expect("write source part");
            combined.extend_from_slice(bytes);
            parts.push(ReleasePart {
                id: index as u32, name, bytes: bytes.len() as u64,
                sha256: hex_lower(&Sha256::digest(bytes)), mirrors: Vec::new(),
            });
        }
        let manifest = ReleaseManifest {
            manifest_schema: String::new(), model_id: String::new(),
            source_revision: String::new(), artifact_id: String::new(),
            release_tag: String::new(),
            artifact: ReleaseArtifact {
                logical_name: "fixture.fnlpq".to_owned(), bytes: combined.len() as u64,
                sha256: hex_lower(&Sha256::digest(&combined)),
            },
            parts,
            source: ReleaseSourceClosure { files: Vec::new(), source_root_sha256: String::new() },
            compatibility: ReleaseCompatibility {
                recipe_id: String::new(), converter_id: String::new(),
                fnlpq_format: String::new(), pull_api: String::new(),
            },
            digests: ReleaseDigests {
                tokenizer_sha256: String::new(), template_sha256: String::new(),
                census_sha256: String::new(), logical_model_sha256: String::new(),
                packing_set_sha256: String::new(),
            },
            license_bundle_sha256: String::new(), packing_policy: String::new(),
            lifecycle: ReleaseLifecycle {
                state: "active".to_owned(), superseded_by: None, revocation_reason: None,
            },
        };
        (root, manifest, combined)
    }

    fn transfer_progress(bytes: u64) -> LocalReconstructProgress {
        LocalReconstructProgress {
            phase: LocalReconstructPhase::VerifyPrefix, part_index: None,
            verified_prefix_bytes: 0, copied_bytes: 0, artifact_bytes: bytes,
        }
    }

    #[test]
    fn scaled_multipart_resume_preserves_every_boundary_and_partial_part() {
        let (root, manifest, combined) = transfer_fixture();
        for retained in 0..=combined.len() {
            let path = root.join(format!("retained-{retained}.stage"));
            let mut stage = open_staging(&path, false).expect("create stage");
            stage.write_all(&combined[..retained]).expect("seed prefix");
            let mut progress = transfer_progress(combined.len() as u64);
            let mut buffer = [0_u8; 2];
            let mut prefix = verify_retained_prefix(
                &mut stage, &manifest, PrefixSource::ReleaseParts(&root), retained as u64, &mut buffer,
                &mut progress, &mut |_| None,
            ).expect("authenticate complete prefix");
            assert_eq!(progress.verified_prefix_bytes, retained as u64);
            let start = [0, 3, 7, 12].into_iter().filter(|&n| n <= retained).max().unwrap();
            if start == retained {
                assert!(prefix.partial.is_none());
            } else {
                let (source, hash) = prefix.partial.as_mut().expect("carry the partial part");
                assert_eq!(source.stream_position().unwrap(), (retained - start) as u64);
                assert_eq!(hash.clone().finalize(), Sha256::digest(&combined[start..retained]));
            }
            progress.phase = LocalReconstructPhase::Copy;
            copy_remaining_parts(
                &mut stage, &manifest, &root, prefix,
                &LocalReconstructOptions::default(), &mut progress, &mut |_| None,
            ).expect("append exact suffix across parts");
            assert_eq!(progress.copied_bytes, (combined.len() - retained) as u64);
            assert_eq!(fs::read(&path).expect("read completed stage"), combined);
            verify_staged_artifact(
                &mut stage, &manifest, &mut buffer, progress, &mut |_| None,
            ).expect("independent whole-file rehash");
        }
    }

    #[test]
    fn copy_budget_spanning_parts_retains_exact_resumable_prefix() {
        let (root, manifest, combined) = transfer_fixture();
        let path = root.join("budget.stage");
        let mut stage = open_staging(&path, false).expect("create stage");
        stage.write_all(&combined[..2]).expect("seed prefix");
        let mut progress = transfer_progress(combined.len() as u64);
        let mut buffer = [0_u8; 2];
        let prefix = verify_retained_prefix(
            &mut stage, &manifest, PrefixSource::ReleaseParts(&root), 2, &mut buffer, &mut progress, &mut |_| None,
        ).expect("authenticate original prefix");
        progress.phase = LocalReconstructPhase::Copy;
        let error = copy_remaining_parts(
            &mut stage, &manifest, &root, prefix,
            &LocalReconstructOptions { resume: true, max_new_bytes: Some(4) },
            &mut progress, &mut |_| None,
        ).expect_err("new-byte allowance ends in part one");
        assert!(matches!(error, PullError::CopyBudgetExceeded {
            limit: 4, copied_bytes: 4, retained_bytes: 6, ..
        }));
        assert_eq!(fs::read(&path).expect("read retained prefix"), combined[..6]);
        let mut resumed = transfer_progress(combined.len() as u64);
        let prefix = verify_retained_prefix(
            &mut stage, &manifest, PrefixSource::ReleaseParts(&root), 6, &mut buffer, &mut resumed, &mut |_| None,
        ).expect("rehash both retained parts");
        copy_remaining_parts(
            &mut stage, &manifest, &root, prefix, &LocalReconstructOptions::default(),
            &mut resumed, &mut |_| None,
        ).expect("finish remaining parts");
        assert_eq!(fs::read(&path).expect("read completed stage"), combined);
    }

    #[test]
    fn artifact_writer_can_shorten_fresh_and_reopened_staging_and_continue_at_the_boundary() {
        let (root, _, _) = transfer_fixture();
        let path = root.join("shorten-and-resume.stage");
        {
            let mut file = open_staging(&path, false).unwrap();
            file.write_all(b"prefix-bad").unwrap();
            file.set_len(6).expect("roll back a newly created stage");
        }
        {
            let mut file = open_staging(&path, true).unwrap();
            file.write_all(b" discarded").expect("append after reopening");
            assert_eq!(fs::read(&path).unwrap(), b"prefix discarded");
            file.set_len(6).expect("roll back a reopened stage");
            file.seek(SeekFrom::Start(6)).unwrap();
            file.write_all(b" good").unwrap();
        }
        assert_eq!(fs::read(path).unwrap(), b"prefix good");
    }

    #[test]
    fn rejected_fresh_part_retains_completed_parts_and_repaired_source_can_resume() {
        let (root, manifest, combined) = transfer_fixture();
        let path = root.join("fresh-corrupt-part.stage");
        let source = root.join(&manifest.parts[2].name);
        fs::write(&source, b"bad!!").unwrap();
        let mut stage = open_staging(&path, false).unwrap();
        let mut progress = transfer_progress(combined.len() as u64);
        let result = copy_remaining_parts(&mut stage, &manifest, &root,
            VerifiedPrefix { bytes: 0, partial: None }, &LocalReconstructOptions::default(),
            &mut progress, &mut |_| None);
        assert!(matches!(result, Err(PullError::PartDigest { part: 2, .. })));
        assert_eq!(progress.copied_bytes, 7);
        assert_eq!(fs::read(&path).unwrap(), combined[..7]);

        fs::write(source, &combined[7..]).unwrap();
        drop(stage);
        let mut resumed = open_staging(&path, true).unwrap();
        let mut progress = transfer_progress(combined.len() as u64);
        let prefix = verify_retained_prefix(&mut resumed, &manifest,
            PrefixSource::StagedCompleteParts(&root), 7, &mut [0; 2],
            &mut progress, &mut |_| None).unwrap();
        copy_remaining_parts(&mut resumed, &manifest, &root, prefix,
            &LocalReconstructOptions::default(), &mut progress, &mut |_| None).unwrap();
        assert_eq!(progress.copied_bytes, 5);
        assert_eq!(fs::read(path).unwrap(), combined);
    }

    #[test]
    fn newly_linked_stage_is_never_shortened_after_a_local_digest_rejection() {
        let (root, manifest, combined) = transfer_fixture();
        let path = root.join("rollback-alias.stage");
        let published = root.join("concurrent-link");
        fs::write(root.join(&manifest.parts[2].name), b"bad!!").unwrap();
        let mut stage = open_staging(&path, false).unwrap();
        let mut progress = transfer_progress(combined.len() as u64);
        let mut linked = false;
        let result = copy_remaining_parts(&mut stage, &manifest, &root,
            VerifiedPrefix { bytes: 0, partial: None }, &LocalReconstructOptions::default(),
            &mut progress, &mut |snapshot| {
                if !linked && snapshot.copied_bytes == combined.len() as u64 {
                    fs::hard_link(&path, &published).unwrap();
                    linked = true;
                }
                None
            });
        assert!(linked);
        assert!(matches!(result, Err(PullError::StagingChanged(_))));
        assert_eq!(fs::read(path).unwrap(), b"abcDEFGbad!!");
        assert_eq!(fs::read(published).unwrap(), b"abcDEFGbad!!");
    }

    #[test]
    fn source_change_after_resume_authentication_rolls_back_only_the_new_suffix() {
        for short in [false, true] {
            let (root, manifest, combined) = transfer_fixture();
            let path = root.join("partial-corrupt-part.stage");
            let mut stage = open_staging(&path, false).unwrap();
            stage.write_all(&combined[..8]).unwrap();
            let mut progress = transfer_progress(combined.len() as u64);
            let prefix = verify_retained_prefix(&mut stage, &manifest,
                PrefixSource::StagedCompleteParts(&root), 8, &mut [0; 2],
                &mut progress, &mut |_| None).unwrap();
            let replacement: &[u8] = if short { b"hi" } else { b"hXXXl" };
            fs::write(root.join(&manifest.parts[2].name), replacement).unwrap();
            let result = copy_remaining_parts(&mut stage, &manifest, &root, prefix,
                &LocalReconstructOptions::default(), &mut progress, &mut |_| None);
            if short {
                assert!(matches!(result, Err(PullError::PartLength { part: 2, .. })));
            } else {
                assert!(matches!(result, Err(PullError::PartDigest { part: 2, .. })));
            }
            assert_eq!(fs::read(path).unwrap(), combined[..8]);
            assert_eq!(progress.copied_bytes, 0);
        }
    }

    #[test]
    fn damaged_later_source_part_cannot_extend_verified_earlier_prefix() {
        let (root, manifest, combined) = transfer_fixture();
        let path = root.join("damaged-source.stage");
        let mut stage = open_staging(&path, false).expect("create stage");
        stage.write_all(&combined[..8]).expect("seed prefix through part two");
        let mut source = OpenOptions::new().write(true)
            .open(root.join(&manifest.parts[2].name)).expect("open fixture source");
        source.seek(SeekFrom::End(-1)).expect("seek unseen source suffix");
        source.write_all(b"X").expect("mutate source suffix only");
        let mut progress = transfer_progress(combined.len() as u64);
        let result = verify_retained_prefix(
            &mut stage, &manifest, PrefixSource::ReleaseParts(&root), 8, &mut [0_u8; 2],
            &mut progress, &mut |_| None,
        );
        assert!(matches!(result, Err(PullError::PartDigest { part: 2, .. })));
        assert_eq!(fs::read(path).expect("read untouched stage"), combined[..8]);
        assert_eq!(progress.copied_bytes, 0);
    }

    #[test]
    fn staged_part_resume_reads_only_incomplete_and_remaining_source_parts() {
        let (root, manifest, combined) = transfer_fixture();
        let suffix_dir = root.join("suffix");
        fs::create_dir(&suffix_dir).unwrap();
        let last = &manifest.parts[2].name;
        fs::copy(root.join(last), suffix_dir.join(last)).unwrap();

        for retained in [7, 8, combined.len()] {
            let path = root.join(format!("staged-parts-{retained}"));
            let mut stage = open_staging(&path, false).unwrap();
            stage.write_all(&combined[..retained]).unwrap();
            let mut progress = transfer_progress(combined.len() as u64);
            let prefix = verify_retained_prefix(
                &mut stage, &manifest, PrefixSource::StagedCompleteParts(&suffix_dir), retained as u64, &mut [0; 2], &mut progress, &mut |_| None,
            ).unwrap();
            assert_eq!(progress.verified_prefix_bytes, retained as u64);
            copy_remaining_parts(
                &mut stage, &manifest, &suffix_dir, prefix,
                &LocalReconstructOptions::default(), &mut progress, &mut |_| None,
            ).unwrap();
            assert_eq!(fs::read(path).unwrap(), combined);
        }

        // The old source still exists and is good. Damage in a staged
        // complete part must fail at that part, before any copy or repair.
        let path = root.join("damaged-complete-part");
        let mut stage = open_staging(&path, false).unwrap();
        stage.write_all(b"abcXXXXh").unwrap();
        let mut progress = transfer_progress(combined.len() as u64);
        let result = verify_retained_prefix(
            &mut stage, &manifest, PrefixSource::StagedCompleteParts(&root), 8,
            &mut [0; 2], &mut progress, &mut |_| None,
        );
        assert!(matches!(result, Err(PullError::PartDigest { part: 1, .. })));
        assert_eq!(progress.verified_prefix_bytes, 3);
        assert_eq!(fs::read(path).unwrap(), b"abcXXXXh");
    }

    fn request(staging: &str, output: &str) -> LocalReconstructRequest {
        LocalReconstructRequest {
            manifest: "release.manifest.json".into(),
            expected_release_manifest_sha256: "ab".repeat(32),
            parts_dir: "parts".into(),
            staging_output: staging.into(),
            output: output.into(),
        }
    }

    #[test]
    fn trusted_manifest_pin_requires_exact_lowercase_sha256() {
        assert!(validate_sha256_text(&"00".repeat(32)).is_some());
        assert!(validate_sha256_text(&"af".repeat(32)).is_some());
        assert!(validate_sha256_text(&"AF".repeat(32)).is_none());
        assert!(validate_sha256_text(&"0".repeat(63)).is_none());
        assert!(validate_sha256_text(&"g0".repeat(32)).is_none());
    }

    #[test]
    fn staging_and_final_names_are_distinct_and_same_directory() {
        assert!(validate_request_paths(&request("cache/model.stage", "cache/model.fnlpq")).is_ok());
        assert!(validate_request_paths(&request("model.stage", "model.fnlpq")).is_ok());
        assert!(validate_request_paths(&request("model.fnlpq", "model.fnlpq")).is_err());
        assert!(validate_request_paths(&request("a/model.stage", "b/model.fnlpq")).is_err());
        assert!(validate_request_paths(&request("", "model.fnlpq")).is_err());
    }

    #[test]
    fn hex_rendering_is_fixed_lowercase() {
        assert_eq!(hex_lower(&[0x00, 0x0f, 0xa5, 0xff]), "000fa5ff");
    }
}
