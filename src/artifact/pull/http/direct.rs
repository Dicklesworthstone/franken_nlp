//! Acquire an explicit candidate artifact directly or through verified parts.
//!
//! Each response range appends directly to one caller-controlled staging file.
//! Complete retained parts are authenticated before the first request. A
//! retained incomplete part is rehashed, but is not trusted until its complete
//! manifest digest passes. Failed mirrors restore the exact pre-attempt file
//! length, including the already authenticated earlier parts; spent network
//! bytes are never refunded. A successful bounded partial remains resumable.
//! If completing a resumed partial reveals a digest mismatch, its original
//! unverified tail is quarantined before one fresh retry of that part. Earlier
//! authenticated parts remain in place. A bad complete staged part and all
//! following bytes are preserved in quarantine before downloading from that
//! part again. A verification-only call preserves the original staging file.
//! Range-ignoring mirrors may stream a complete part at its boundary after
//! full-response byte admission. A nonzero retained tail is preserved before
//! one fresh pass if no mirror can resume it; earlier verified parts remain.
//!
//! This is the same stable-path candidate workspace contract as local
//! reconstruction, not a hostile model-root transaction or activation journal.
//! Staging remains after every outcome. Final publication uses the shared
//! whole-artifact/container checks and no-replace hard-link boundary.

use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use asupersync::{CancelKind, cx::Cx, http::HttpClient};
use sha2::{Digest, Sha256};

use super::{
    COPY_BUFFER_BYTES, ManifestSource, NetworkPartsOptions, NetworkPullError, PullCheckpoints,
    PartRetries, wait_for_retry,
    ResumeMirrorPasses, TransferRange, USER_AGENT, download_verified_parts, manifest::load_manifest,
    checkpoint, check_mutable_part, drive_attempt, exhausted_mirrors, fetch_range,
    finish_network_operation, hex_lower,
    next_range_end, quarantine_resumed_prefix, restart_part_from_boundary,
    restore_window_prefix, staging_error, validate_options,
};
use super::super::{
    LocalReconstructOptions, LocalReconstructPhase, LocalReconstructProgress, PullError, ReconstructionPaths,
    check_staging_path, open_staging, reconstruct_authenticated_release,
    verify_and_publish_staged_artifact, verify_authenticated_release_cache,
};
use crate::{
    artifact::manifest::{ReleaseManifest, ReleasePart},
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
};

#[derive(Clone, Debug)]
pub enum NetworkArtifactMode {
    Direct,
    Parts { parts_dir: PathBuf, max_new_copy_bytes: Option<u64> },
}

#[derive(Clone, Debug)]
pub struct NetworkArtifactRequest {
    pub manifest: ManifestSource,
    pub mode: NetworkArtifactMode,
    pub expected_release_manifest_sha256: String,
    /// Explicit caller-controlled staging file; retained after every outcome.
    pub staging_output: PathBuf,
    /// Same-parent final pathname. Existing files must pass full verification.
    pub output: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetworkArtifactReport {
    pub release_manifest_sha256: String,
    pub artifact_sha256: String,
    pub logical_model_sha256: String,
    pub artifact_bytes: u64,
    pub part_count: usize,
    /// True only after independently rechecking an existing complete artifact.
    pub cache_hit: bool,
    /// Original staging bytes retained in the valid artifact, excluding any
    /// rejected prefix preserved in quarantine (zero on a cache hit).
    pub resumed_bytes: u64,
    /// Body bytes received for the HTTPS manifest, or zero for a local source.
    pub manifest_downloaded_bytes: u64,
    /// All manifest and artifact body bytes, including discarded attempts.
    pub downloaded_bytes: u64,
    /// Fully verified part bytes reused from the parts workspace; zero in direct mode.
    pub reused_part_bytes: u64,
    /// Bytes copied from parts into staging; zero in direct mode or on a cache hit.
    pub copied_bytes: u64,
    /// Newly appended artifact bytes, excluding discarded mirror attempts.
    pub retained_new_bytes: u64,
    pub output: PathBuf,
    pub staging_output: PathBuf,
    pub directory_durability_confirmed: bool,
    pub activation_authority: bool,
}

/// Acquire one explicit artifact with direct streaming or a parts workspace.
///
/// Authenticate the local or HTTPS manifest once, then reuse that immutable
/// authority for cache verification, every transfer and final reconstruction.
/// Direct mode reads no parts directory. A missing staging path uses create-new;
/// `options.resume` permits an existing regular stage in either mode. A fully
/// verified artifact is reused before parts or staging IO. HTTPS cache hits
/// still fetch the manifest and charge its bytes to the same network allowance.
///
/// The caller must admit local verification and network workspace before this
/// call. `NlpEngine::acquire_release_artifact_candidate` supplies those modeled
/// ledger reservations. Synchronous filesystem operations are cooperative.
/// Cancellation after publication can leave a verified final pathname without
/// a success receipt; retry authenticates that pathname as a cache hit.
/// `control` is the caller's original invocation control, including time spent
/// before runtime entry. It covers cache rehash, every range/mirror, final
/// container verification and publication without renewing any allowance.
pub async fn acquire_release_artifact(
    cx: &Cx,
    request: &NetworkArtifactRequest,
    options: NetworkPartsOptions,
    control: &mut impl DecodeStepControl,
) -> Result<NetworkArtifactReport, NetworkPullError> {
    let checkpoints = PullCheckpoints::new(cx, control);
    let result = acquire_release_artifact_inner(&checkpoints, request, options).await;
    finish_network_operation(&checkpoints, result)
}

async fn acquire_release_artifact_inner(
    cx: &PullCheckpoints<'_>,
    request: &NetworkArtifactRequest,
    options: NetworkPartsOptions,
) -> Result<NetworkArtifactReport, NetworkPullError> {
    validate_options(options)?;
    checkpoint(cx, None)?;
    validate_request(request)?;
    let mut manifest_downloaded_bytes = 0;
    let manifest = load_manifest(cx, &request.manifest, &request.expected_release_manifest_sha256,
        options, &mut manifest_downloaded_bytes).await?;
    let cached = verify_authenticated_release_cache(
        &manifest, &request.expected_release_manifest_sha256, &request.output, |_| local_cancellation(cx),
    ).map_err(local_error)?;
    if let Some(cached) = cached {
        checkpoint(cx, None)?;
        return Ok(NetworkArtifactReport {
            release_manifest_sha256: cached.release_manifest_sha256,
            artifact_sha256: cached.artifact_sha256,
            logical_model_sha256: cached.logical_model_sha256,
            artifact_bytes: cached.artifact_bytes,
            part_count: cached.part_count,
            cache_hit: true,
            resumed_bytes: 0,
            manifest_downloaded_bytes,
            downloaded_bytes: manifest_downloaded_bytes,
            reused_part_bytes: 0,
            copied_bytes: 0,
            retained_new_bytes: 0,
            output: request.output.clone(),
            staging_output: request.staging_output.clone(),
            directory_durability_confirmed: false,
            activation_authority: false,
        });
    }

    if let NetworkArtifactMode::Parts { parts_dir, max_new_copy_bytes } = &request.mode {
        return acquire_from_parts(cx, request, &manifest, options, manifest_downloaded_bytes,
            parts_dir, *max_new_copy_bytes).await;
    }
    checkpoint(cx, None)?;
    let retained = match fs::symlink_metadata(&request.staging_output) {
        Ok(_) => options.resume,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(PullError::Publish {
            operation: "inspect direct acquisition staging", detail: error.to_string(),
        }.into()),
    };
    let mut staging = open_staging(&request.staging_output, retained)?;
    let staging_len = staging.metadata().map_err(|error| PullError::Publish {
        operation: "inspect direct acquisition staging length", detail: error.to_string(),
    })?.len();
    check_staging_path(&staging, &request.staging_output, staging_len)?;
    let prefix = authenticate_prefix(
        &mut staging, (&request.staging_output, &request.output), &manifest, staging_len,
        remaining_artifact_allowance(options.max_new_bytes, manifest_downloaded_bytes)?,
        &mut |part| checkpoint(cx, part),
    )?;
    let mut resumed_bytes = prefix.retained_bytes;
    check_staging_path(&staging, &request.staging_output, resumed_bytes)?;
    let mut downloaded_bytes = manifest_downloaded_bytes;
    if prefix.complete_parts < manifest.parts.len() {
        let max_part = manifest.parts.iter().map(|part| part.bytes).max().unwrap_or(1);
        // The pinned streaming transport separately caps frames/buffering;
        // this is its aggregate response-byte cap, not a payload allocation.
        let max_body = usize::try_from(max_part)
            .map_err(|_| NetworkPullError::InvalidOptions("part length does not fit host usize"))?;
        let client = HttpClient::builder()
            .no_redirects().no_retries().no_cookie_store().user_agent(USER_AGENT)
            .max_body_size(max_body).request_timeout(options.request_timeout).build();
        let mut artifact_offset = prefix.verified_bytes;
        for (index, part) in manifest.parts.iter().enumerate().skip(prefix.complete_parts) {
            checkpoint(cx, Some(index))?;
            let mut start = if index == prefix.complete_parts {
                resumed_bytes - artifact_offset
            } else { 0 };
            let mut prefix_hasher = if index == prefix.complete_parts {
                prefix.partial_hasher.clone()
            } else { Sha256::new() };
            if part.mirrors.is_empty() {
                return Err(NetworkPullError::NoMirrors { part: index });
            }
            let mut retained = start;
            let mut retained_hasher = prefix_hasher.clone();
            let mut success = false;
            let mut last_error = None;
            let mut passes = ResumeMirrorPasses::new(start);
            let mut retries = PartRetries::new(options.max_transient_retries);
            loop {
                for (mirror_index, mirror) in part.mirrors.iter().enumerate() {
                    passes.begin_mirror()?;
                    let mut inherited_windows = retained > start;
                    loop {
                        checkpoint(cx, Some(index))?;
                        let end = artifact_range_end(index, artifact_offset, retained, part.bytes,
                            manifest.artifact.bytes, options.max_new_bytes, downloaded_bytes)?;
                        let base_len = artifact_offset.checked_add(retained)
                            .ok_or(NetworkPullError::InvalidOptions("artifact offset overflow"))?;
                        check_staging_path(&staging, &request.staging_output, base_len)?;
                        staging.seek(SeekFrom::Start(base_len))
                            .map_err(|error| staging_error(index, "seek-artifact-append", error))?;
                        let mut hasher = retained_hasher.clone();
                        let result = drive_attempt(cx, index, mirror_index, options.request_timeout,
                            fetch_range(cx, &client, index, mirror_index, mirror,
                                TransferRange { start: retained, end, part_bytes: part.bytes,
                                    artifact_offset, artifact_bytes: manifest.artifact.bytes },
                                &mut staging, &mut hasher, &mut downloaded_bytes, options)).await;
                        let (response_end, result) = match result {
                            Ok(Some(response)) => (response.end, Ok(response.bytes)),
                            Ok(None) => {
                                // Do not append a complete body at a partial
                                // part offset. Later mirrors keep the same
                                // retained windows before a bounded fresh pass.
                                passes.require_full_body();
                                last_error = Some(NetworkPullError::Response { part: index,
                                    mirror: mirror_index, detail: "mirror requires a complete-part restart" });
                                break;
                            }
                            Err(error) => (end, Err(error)),
                        };
                        match finish_artifact_attempt(index, mirror_index, part, artifact_offset,
                            retained, response_end, &mut staging, &hasher, result) {
                            Ok(received) => {
                                staging.flush().map_err(|error| staging_error(index, "flush-artifact-window", error))?;
                                staging.sync_all().map_err(|error| staging_error(index, "sync-artifact-window", error))?;
                                retained = retained.checked_add(received)
                                    .ok_or(NetworkPullError::InvalidOptions("retained part length overflow"))?;
                                retained_hasher = hasher;
                                if retained == part.bytes {
                                    success = true;
                                    break;
                                }
                            }
                            Err(error @ (NetworkPullError::Cancelled { .. }
                                | NetworkPullError::Staging { .. })) => return Err(error),
                            Err(error @ NetworkPullError::Digest { .. }) => {
                                // Try every suffix mirror before rejecting the
                                // original tail. Earlier authenticated parts stay.
                                restore_window_prefix(index, &mut staging, artifact_offset, start)?;
                                passes.reject_digest();
                                retained = start;
                                retained_hasher = prefix_hasher.clone();
                                last_error = Some(error);
                                if inherited_windows {
                                    inherited_windows = false;
                                    continue;
                                }
                                break;
                            }
                            Err(error) => {
                                // The failed window was restored at its absolute
                                // artifact offset before this point. Retrying
                                // neither refunds received bytes nor renews the
                                // part allowance or enclosing deadline.
                                if let Some(delay) = retries.next_delay(&error) {
                                    artifact_range_end(index, artifact_offset, retained, part.bytes,
                                        manifest.artifact.bytes, options.max_new_bytes, downloaded_bytes)?;
                                    wait_for_retry(cx, index, delay).await?;
                                    passes.begin_mirror()?;
                                    continue;
                                }
                                last_error = Some(error);
                                break;
                            }
                        }
                    }
                    if success { break; }
                }
                if !passes.restart_after_pass(success) { break; }
                resumed_bytes = restart_part_from_boundary(index, &mut staging,
                    (&request.staging_output, &request.output), artifact_offset, start,
                    resumed_bytes, &prefix_hasher, || checkpoint(cx, Some(index)))?;
                start = 0;
                prefix_hasher = Sha256::new();
                retained = 0;
                retained_hasher = Sha256::new();
            }
            if !success {
                artifact_range_end(index, artifact_offset, retained, part.bytes,
                    manifest.artifact.bytes, options.max_new_bytes, downloaded_bytes)?;
                return Err(exhausted_mirrors(index, passes.attempted, last_error));
            }
            artifact_offset = artifact_offset.checked_add(part.bytes)
                .ok_or(NetworkPullError::InvalidOptions("artifact offset overflow"))?;
        }
    }
    checkpoint(cx, None)?;
    let retained_new_bytes = manifest.artifact.bytes.checked_sub(resumed_bytes)
        .ok_or(NetworkPullError::InvalidOptions("retained artifact length overflow"))?;
    let mut progress = LocalReconstructProgress {
        phase: LocalReconstructPhase::VerifyArtifact,
        part_index: None,
        verified_prefix_bytes: resumed_bytes,
        copied_bytes: retained_new_bytes,
        artifact_bytes: manifest.artifact.bytes,
    };
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    verify_and_publish_staged_artifact(
        &mut staging, &manifest, &request.staging_output, &request.output,
        &mut buffer, &mut progress, &mut |_| local_cancellation(cx),
    ).map_err(local_error)?;
    checkpoint(cx, None)?;
    Ok(NetworkArtifactReport {
        release_manifest_sha256: request.expected_release_manifest_sha256.clone(),
        artifact_sha256: manifest.artifact.sha256.clone(),
        logical_model_sha256: manifest.digests.logical_model_sha256.clone(),
        artifact_bytes: manifest.artifact.bytes,
        part_count: manifest.parts.len(),
        cache_hit: false,
        resumed_bytes,
        manifest_downloaded_bytes,
        downloaded_bytes,
        reused_part_bytes: 0,
        copied_bytes: 0,
        retained_new_bytes,
        output: request.output.clone(),
        staging_output: request.staging_output.clone(),
        directory_durability_confirmed: false,
        activation_authority: false,
    })
}

async fn acquire_from_parts(
    cx: &PullCheckpoints<'_>,
    request: &NetworkArtifactRequest,
    manifest: &ReleaseManifest,
    options: NetworkPartsOptions,
    manifest_downloaded_bytes: u64,
    parts_dir: &Path,
    max_new_copy_bytes: Option<u64>,
) -> Result<NetworkArtifactReport, NetworkPullError> {
    let network = download_verified_parts(cx, manifest, &request.expected_release_manifest_sha256,
        parts_dir, options, manifest_downloaded_bytes).await?;
    checkpoint(cx, None)?;
    let resume = match fs::symlink_metadata(&request.staging_output) {
        Ok(_) => options.resume,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(PullError::Publish {
            operation: "inspect reconstruction staging", detail: error.to_string(),
        }.into()),
    };
    let reconstructed = reconstruct_authenticated_release(
        ReconstructionPaths { parts_dir, staging_output: &request.staging_output, output: &request.output },
        &request.expected_release_manifest_sha256, manifest,
        &LocalReconstructOptions { resume, max_new_bytes: max_new_copy_bytes },
        |_| local_cancellation(cx),
    ).map_err(local_error)?;
    checkpoint(cx, None)?;
    Ok(NetworkArtifactReport {
        release_manifest_sha256: reconstructed.release_manifest_sha256,
        artifact_sha256: reconstructed.artifact_sha256,
        logical_model_sha256: reconstructed.logical_model_sha256,
        artifact_bytes: reconstructed.artifact_bytes,
        part_count: reconstructed.part_count,
        cache_hit: false,
        resumed_bytes: reconstructed.resumed_bytes,
        manifest_downloaded_bytes,
        downloaded_bytes: network.downloaded_bytes,
        reused_part_bytes: network.reused_bytes,
        copied_bytes: reconstructed.copied_bytes,
        retained_new_bytes: reconstructed.copied_bytes,
        output: reconstructed.output,
        staging_output: reconstructed.staging_output,
        directory_durability_confirmed: false,
        activation_authority: false,
    })
}

fn validate_request(request: &NetworkArtifactRequest) -> Result<(), NetworkPullError> {
    request.manifest.validate()?;
    if request.staging_output.as_os_str().is_empty() || request.output.as_os_str().is_empty()
        || request.staging_output.file_name().is_none() || request.output.file_name().is_none()
    {
        return Err(NetworkPullError::InvalidOptions("staging and output must be explicit file paths"));
    }
    if request.staging_output == request.output || request.manifest.local_path()
        .is_some_and(|path| path == request.staging_output.as_path() || path == request.output.as_path())
    {
        return Err(NetworkPullError::InvalidOptions("manifest, staging and output paths must be distinct"));
    }
    if request.staging_output.parent() != request.output.parent() {
        return Err(NetworkPullError::InvalidOptions("staging and output must have the same parent directory"));
    }
    if let NetworkArtifactMode::Parts { parts_dir, .. } = &request.mode {
        if parts_dir.as_os_str().is_empty() {
            return Err(NetworkPullError::InvalidOptions("parts_dir must be explicit"));
        }
    }
    Ok(())
}

fn remaining_artifact_allowance(limit: Option<u64>, manifest_bytes: u64)
    -> Result<Option<u64>, NetworkPullError> {
    limit.map(|limit| limit.checked_sub(manifest_bytes)
        .ok_or(NetworkPullError::ManifestDownloadBudgetExceeded {
            limit, downloaded_bytes: manifest_bytes,
        })).transpose()
}

struct RetainedPrefix {
    retained_bytes: u64,
    complete_parts: usize,
    verified_bytes: u64,
    partial_hasher: Sha256,
}

fn authenticate_prefix(
    staging: &mut File, paths: (&Path, &Path), manifest: &ReleaseManifest, length: u64,
    max_new_bytes: Option<u64>,
    check: &mut impl FnMut(Option<usize>) -> Result<(), NetworkPullError>,
) -> Result<RetainedPrefix, NetworkPullError> {
    check(None)?;
    if length > manifest.artifact.bytes {
        return Err(PullError::ResumeLength {
            expected_max: manifest.artifact.bytes, observed: length,
        }.into());
    }
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    let mut prefix = RetainedPrefix {
        retained_bytes: length, complete_parts: 0, verified_bytes: 0, partial_hasher: Sha256::new(),
    };
    staging.seek(SeekFrom::Start(0))
        .map_err(|error| staging_error(0, "seek-artifact-prefix", error))?;
    for (index, part) in manifest.parts.iter().enumerate() {
        if prefix.verified_bytes == length { break; }
        check(Some(index))?;
        let retained = (length - prefix.verified_bytes).min(part.bytes);
        let mut hasher = Sha256::new();
        hash_staged_bytes(staging, index, retained, &mut hasher, &mut buffer, check)?;
        if retained < part.bytes {
            prefix.partial_hasher = hasher;
            break;
        }
        check(Some(index))?;
        let observed = hex_lower(&hasher.clone().finalize());
        if observed != part.sha256 {
            if max_new_bytes == Some(0) || part.mirrors.is_empty() {
                return Err(NetworkPullError::Digest { part: index, expected: part.sha256.clone(), observed });
            }
            // A crash can leave a full-length part before its digest gate runs.
            // The append-only writer must preserve the entire rejected suffix,
            // including bytes from later parts, before rewinding to this part.
            let suffix_bytes = length - prefix.verified_bytes;
            hash_staged_bytes(staging, index, suffix_bytes - retained, &mut hasher, &mut buffer, check)?;
            drop(buffer); // Quarantine owns the one admitted copy buffer.
            quarantine_resumed_prefix(index, staging, paths, prefix.verified_bytes, suffix_bytes,
                &hasher, || check(Some(index)))?;
            prefix.retained_bytes = prefix.verified_bytes;
            return Ok(prefix);
        }
        prefix.verified_bytes += part.bytes;
        prefix.complete_parts += 1;
    }
    check(None)?;
    staging.seek(SeekFrom::Start(length))
        .map_err(|error| staging_error(prefix.complete_parts, "seek-retained-artifact-end", error))?;
    Ok(prefix)
}

fn hash_staged_bytes(
    staging: &mut File, index: usize, mut remaining: u64, hasher: &mut Sha256, buffer: &mut [u8],
    check: &mut impl FnMut(Option<usize>) -> Result<(), NetworkPullError>,
) -> Result<(), NetworkPullError> {
    while remaining != 0 {
        check(Some(index))?;
        let want = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        let read = staging.read(&mut buffer[..want])
            .map_err(|error| staging_error(index, "read-artifact-prefix", error))?;
        if read == 0 {
            return Err(NetworkPullError::Staging { part: index, operation: "read-artifact-prefix",
                detail: "retained artifact ended before its metadata length".to_owned() });
        }
        hasher.update(&buffer[..read]);
        remaining -= read as u64;
    }
    Ok(())
}

fn artifact_range_end(
    part: usize, artifact_offset: u64, start: u64, part_bytes: u64, artifact_bytes: u64,
    limit: Option<u64>, downloaded_bytes: u64,
) -> Result<u64, NetworkPullError> {
    next_range_end(part, start, part_bytes, artifact_bytes, limit, downloaded_bytes)
        .map_err(|error| match error {
            NetworkPullError::DownloadBudgetExceeded {
                limit, downloaded_bytes, retained_bytes, total_bytes, part,
            } => NetworkPullError::DownloadBudgetExceeded {
                limit, downloaded_bytes, retained_bytes: artifact_offset + retained_bytes,
                total_bytes, part,
            },
            error => error,
        })
}

/// Remote ranges are part-relative; truncation and seek must be artifact-relative.
fn finish_artifact_attempt(
    index: usize, mirror: usize, part: &ReleasePart, artifact_offset: u64,
    start: u64, end: u64, file: &mut File, hasher: &Sha256,
    result: Result<u64, NetworkPullError>,
) -> Result<u64, NetworkPullError> {
    let checked = result.and_then(|received| {
        if end.checked_sub(start).and_then(|bytes| bytes.checked_add(1)) != Some(received) {
            return Err(NetworkPullError::Response { part: index, mirror,
                detail: "body length differs from requested range" });
        }
        if end.checked_add(1) == Some(part.bytes) {
            let observed = hex_lower(&hasher.clone().finalize());
            if observed != part.sha256 {
                return Err(NetworkPullError::Digest { part: index, expected: part.sha256.clone(), observed });
            }
        }
        Ok(received)
    });
    if checked.is_err() {
        let rollback: Result<(), NetworkPullError> = (|| {
            let base_len = artifact_offset.checked_add(start)
                .ok_or(NetworkPullError::InvalidOptions("artifact rollback offset overflow"))?;
            check_mutable_part(index, file)?;
            file.set_len(base_len).map_err(|error| staging_error(index, "rollback-artifact-attempt", error))?;
            file.seek(SeekFrom::Start(base_len)).map_err(|error| staging_error(index, "seek-artifact-rollback", error))?;
            file.sync_all().map_err(|error| staging_error(index, "sync-artifact-rollback", error))?;
            Ok(())
        })();
        // The cancelled transfer is already physically dropped. Attempt its
        // safe rollback, retaining the first terminal cause even if cleanup
        // refuses an aliased stage or encounters a local filesystem error.
        if !matches!(&checked, Err(NetworkPullError::Cancelled { .. })) {
            rollback?;
        }
    }
    checked
}

fn local_cancellation(cx: &PullCheckpoints<'_>) -> Option<DecodeCancellationKind> {
    if checkpoint(cx, None).is_ok() { return None; }
    Some(match cx.cause.get() {
        Some(CancelKind::User) => DecodeCancellationKind::User,
        Some(CancelKind::Timeout) => DecodeCancellationKind::Timeout,
        Some(CancelKind::Deadline) => DecodeCancellationKind::Deadline,
        Some(CancelKind::PollQuota) => DecodeCancellationKind::PollQuota,
        Some(CancelKind::CostBudget) => DecodeCancellationKind::CostBudget,
        Some(CancelKind::FailFast) | None => DecodeCancellationKind::FailFast,
        Some(CancelKind::RaceLost) => DecodeCancellationKind::RaceLost,
        Some(CancelKind::ParentCancelled) => DecodeCancellationKind::ParentCancelled,
        Some(CancelKind::ResourceUnavailable) => DecodeCancellationKind::ResourceUnavailable,
        Some(CancelKind::Shutdown) => DecodeCancellationKind::Shutdown,
        Some(CancelKind::LinkedExit) => DecodeCancellationKind::LinkedExit,
    })
}

fn local_error(error: PullError) -> NetworkPullError {
    match error {
        PullError::Cancelled { cause, progress } => NetworkPullError::cancelled(cause, progress.part_index),
        error => NetworkPullError::Manifest(error),
    }
}

#[cfg(test)]
mod tests;
