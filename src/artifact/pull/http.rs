//! Candidate HTTPS acquisition for immutable release parts.
//!
//! This is the real pinned asupersync transport, but deliberately not an
//! activation capability. The caller supplies an explicit structured Cx; the
//! manifest is authenticated and compatibility-checked before an artifact
//! request. Requests prefer bounded byte ranges with identity encoding. A
//! mirror that ignores Range may stream one exact complete part from byte
//! zero when the remaining transfer allowance admits it. A retained prefix is
//! preserved before a single fresh pass if no mirror can resume it.
//! Mirrors are attempted sequentially in manifest order. A failed attempt
//! rolls the staging file back to the exact pre-attempt length. If a complete
//! part digest rejects a resumed prefix, its original bytes are copied into a
//! synced, independently rehashed quarantine file before one fresh mirror pass.
//!
//! Filesystem calls are synchronous and checkpointed between bounded network
//! frames. Pending transfers also check cancellation on a 100 ms runtime timer;
//! synchronous filesystem work remains cooperative. This candidate therefore
//! does not claim the final G0 HTTPS/platform
//! qualification; it closes the missing executable acquisition path without
//! weakening those gates.

pub mod direct;
mod manifest;
mod retry;
pub use manifest::{ManifestSource, RELEASE_MANIFEST_WORKSPACE_RESERVE_BYTES};
use retry::{PartRetries, client_error, http_body_error, http_status_error, wait_for_retry};

use std::{
    cell::{Cell, RefCell},
    error::Error,
    fmt,
    fs::{self, File, OpenOptions},
    future::{Future, poll_fn},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    pin::Pin,
    task::Poll,
    time::Duration,
};

use asupersync::{
    CancelKind,
    bytes::Buf,
    cx::Cx,
    http::{Body, Frame, HttpClient, Method, ParsedUrl, Scheme},
};
use sha2::{Digest, Sha256};

use super::PullError;
use crate::artifact::manifest::{ReleaseManifest, ReleasePart};
use crate::native_engine::decode::{DecodeCancellationKind, DecodeStepControl};

const USER_AGENT: &str = "franken_nlp-agent (+https://github.com/Dicklesworthstone/franken_nlp)";
const STAGING_SUFFIX: &str = ".partial";
const COPY_BUFFER_BYTES: usize = 1024 * 1024;
// A release part is almost 2 GB. Bound each separately timed request so a
// healthy slower link can commit progress without finishing that whole part.
const MAX_RANGE_BYTES: u64 = 8 * 1024 * 1024;
const DEFAULT_REDIRECTS: u32 = 5;
const CANCELLATION_CHECK_INTERVAL: Duration = Duration::from_millis(100);
// Signed asset URLs can be longer than the manifest's immutable mirror URLs.
// Bound them independently without altering their path or query bytes.
const MAX_DOWNLOAD_URL_BYTES: usize = 16 * 1024;
const GITHUB_RELEASE_REDIRECT_HOSTS: [&str; 3] = [
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "github-releases.githubusercontent.com",
];

#[derive(Clone, Debug)]
pub struct NetworkPartsRequest {
    pub manifest: ManifestSource,
    pub expected_release_manifest_sha256: String,
    /// Caller-controlled cache/workspace. This is not the hostile model root.
    pub parts_dir: PathBuf,
}

#[derive(Clone, Copy, Debug)]
pub struct NetworkPartsOptions {
    /// Reuse and extend existing `.partial` files. A complete-part mismatch
    /// quarantines a rejected retained prefix before restarting that part.
    /// Final verified parts are always reused after a complete digest check,
    /// regardless of this flag.
    pub resume: bool,
    /// Allowance for manifest and requested part-body bytes across ALL attempts.
    /// Received bytes remain charged when an attempt fails or rolls back. A
    /// range that exhausts the allowance before completion is retained and
    /// returns DownloadBudgetExceeded; ordinary bounded windows continue.
    /// A Range-ignoring mirror must fit its complete part within the remaining
    /// allowance before its response body is polled.
    /// This is not a wire-byte cap: HTTP/TLS overhead and unsolicited bytes
    /// from a server that violates its requested range cannot be prevented.
    pub max_new_bytes: Option<u64>,
    /// Total timeout for one range or complete-part attempt on a mirror,
    /// including redirects, response headers and the complete streaming body.
    /// Each new request gets this timeout, always meet-composed with the same
    /// parent Cx; a full-body fallback never renews it while receiving data.
    pub request_timeout: Duration,
    /// Maximum explicit HTTPS redirect hops for one mirror.
    pub max_redirects: u32,
    /// Additional transient retries for one artifact part, shared across all
    /// windows, mirrors and any fresh-prefix pass. Successful windows do not
    /// replenish it. Zero disables retries; the maximum is 16. Manifest
    /// acquisition keeps its separate single-attempt contract.
    pub max_transient_retries: u32,
}

impl Default for NetworkPartsOptions {
    fn default() -> Self {
        Self {
            resume: true,
            max_new_bytes: None,
            request_timeout: Duration::from_secs(300),
            max_redirects: DEFAULT_REDIRECTS,
            max_transient_retries: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NetworkPartState {
    Reused,
    Downloaded,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetworkPartReport {
    pub part: usize,
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
    pub state: NetworkPartState,
    /// Mirror that completed the part; earlier windows may use prior mirrors.
    pub mirror_index: Option<usize>,
    /// Original prefix bytes retained in the valid final part. Quarantined
    /// rejected prefixes are excluded.
    pub resumed_bytes: u64,
    /// Body bytes received for this part, including discarded mirror attempts.
    pub downloaded_bytes: u64,
    pub path: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetworkPartsReport {
    pub release_manifest_sha256: String,
    pub parts: Vec<NetworkPartReport>,
    pub reused_bytes: u64,
    /// Body bytes received for the HTTPS manifest, or zero for a local source.
    pub manifest_downloaded_bytes: u64,
    /// Total manifest and part body bytes across all attempts, including failures.
    pub downloaded_bytes: u64,
    pub complete_bytes: u64,
    pub parts_dir: PathBuf,
    /// Explicitly false: acquisition does not grant model-root activation.
    pub activation_authority: bool,
}

#[derive(Debug)]
pub enum NetworkPullError {
    Manifest(PullError),
    ManifestRequestTimeout,
    ManifestDownloadBudgetExceeded { limit: u64, downloaded_bytes: u64 },
    ManifestRedirect { detail: &'static str },
    ManifestResponse { detail: &'static str },
    ManifestBody { detail: String },
    InvalidOptions(&'static str),
    PartsDirectory { operation: &'static str, detail: String },
    PartPath { part: usize, detail: &'static str },
    ExistingPart { part: usize, detail: &'static str },
    Staging { part: usize, operation: &'static str, detail: String },
    NoMirrors { part: usize },
    MirrorExhausted { part: usize, attempts: usize, last: String },
    Redirect { part: usize, mirror: usize, detail: &'static str },
    Response { part: usize, mirror: usize, detail: &'static str },
    /// A server status, with a usable minimum retry delay when supplied.
    /// Some(0) means the server omitted Retry-After; None means that its
    /// value is unsupported, ambiguous or exceeds the bounded retry policy.
    HttpStatus { part: usize, mirror: usize, status: u16, retry_after: Option<Duration> },
    /// A typed underlying IO failure. Only the explicit transient-kind
    /// allowlist may consume a retry; error strings never grant that right.
    Transport { part: usize, mirror: usize, kind: std::io::ErrorKind },
    Body { part: usize, mirror: usize, detail: String },
    RequestTimeout { part: usize, mirror: usize },
    Digest { part: usize, expected: String, observed: String },
    DownloadBudgetExceeded {
        limit: u64,
        downloaded_bytes: u64,
        retained_bytes: u64,
        total_bytes: u64,
        part: usize,
    },
    Cancelled { cause: Option<CancelKind>, part: Option<usize> },
}

impl fmt::Display for NetworkPullError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest(error) => write!(f, "network pull manifest refused: {error}"),
            Self::ManifestRequestTimeout => f.write_str("network pull manifest complete-response timeout"),
            Self::ManifestDownloadBudgetExceeded { limit, downloaded_bytes } =>
                write!(f, "network pull manifest byte budget exhausted limit={limit} downloaded={downloaded_bytes}"),
            Self::ManifestRedirect { detail } => write!(f, "network pull manifest redirect refused: {detail}"),
            Self::ManifestResponse { detail } => write!(f, "network pull manifest response refused: {detail}"),
            Self::ManifestBody { detail } => write!(f, "network pull manifest transfer failed: {detail}"),
            Self::InvalidOptions(detail) => write!(f, "network pull options refused: {detail}"),
            Self::PartsDirectory { operation, detail } => write!(f, "network pull parts directory {operation}: {detail}"),
            Self::PartPath { part, detail } => write!(f, "network pull part {part} path refused: {detail}"),
            Self::ExistingPart { part, detail } => write!(f, "network pull part {part} existing final refused: {detail}"),
            Self::Staging { part, operation, detail } => write!(f, "network pull part {part} staging {operation}: {detail}"),
            Self::NoMirrors { part } => write!(f, "network pull part {part} has no mirrors"),
            Self::MirrorExhausted { part, attempts, last } => write!(f, "network pull part {part} exhausted {attempts} mirror passes: {last}"),
            Self::Redirect { part, mirror, detail } => write!(f, "network pull part {part} mirror {mirror} redirect refused: {detail}"),
            Self::Response { part, mirror, detail } => write!(f, "network pull part {part} mirror {mirror} response refused: {detail}"),
            Self::HttpStatus { part, mirror, status, .. } => write!(f, "network pull part {part} mirror {mirror} returned HTTP status {status}"),
            Self::Transport { part, mirror, kind } => write!(f, "network pull part {part} mirror {mirror} transport failed: {kind:?}"),
            Self::Body { part, mirror, detail } => write!(f, "network pull part {part} mirror {mirror} body failed: {detail}"),
            Self::RequestTimeout { part, mirror } => write!(f, "network pull part {part} mirror {mirror} complete-response timeout"),
            Self::Digest { part, expected, observed } => write!(f, "network pull part {part} digest mismatch expected={expected} observed={observed}"),
            Self::DownloadBudgetExceeded { limit, downloaded_bytes, retained_bytes, total_bytes, part } =>
                write!(f, "network pull byte budget exhausted part={part} limit={limit} downloaded={downloaded_bytes} retained={retained_bytes} total={total_bytes}; partial staging retained"),
            Self::Cancelled { cause, part } => write!(f, "network pull cancelled cause={cause:?} part={part:?}"),
        }
    }
}
impl Error for NetworkPullError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Manifest(error) => Some(error), _ => None }
    }
}
impl From<PullError> for NetworkPullError {
    fn from(error: PullError) -> Self { Self::Manifest(error) }
}

impl NetworkPullError {
    pub(crate) fn cancelled(cause: DecodeCancellationKind, part: Option<usize>) -> Self {
        Self::Cancelled { cause: Some(runtime_cancellation_kind(cause)), part }
    }
}

/// Borrow the caller's one invocation control without renewing its deadline,
/// checkpoint allowance or cancellation token at a range/mirror boundary.
/// The synchronous hook borrow ends before any future is polled or awaited.
/// The attempt's timer and transfer can therefore share this adapter without
/// retaining a mutable borrow across an await. The first observed stop wins.
struct PullCheckpoints<'a> {
    runtime: &'a Cx,
    caller: RefCell<&'a mut dyn DecodeStepControl>,
    stopped: Cell<bool>,
    cause: Cell<Option<CancelKind>>,
}

impl<'a> PullCheckpoints<'a> {
    fn new(runtime: &'a Cx, caller: &'a mut dyn DecodeStepControl) -> Self {
        Self { runtime, caller: RefCell::new(caller), stopped: Cell::new(false), cause: Cell::new(None) }
    }
}

fn runtime_cancellation_kind(cause: DecodeCancellationKind) -> CancelKind {
    match cause {
        DecodeCancellationKind::User => CancelKind::User,
        DecodeCancellationKind::Timeout => CancelKind::Timeout,
        DecodeCancellationKind::Deadline => CancelKind::Deadline,
        DecodeCancellationKind::PollQuota => CancelKind::PollQuota,
        DecodeCancellationKind::CostBudget => CancelKind::CostBudget,
        DecodeCancellationKind::FailFast => CancelKind::FailFast,
        DecodeCancellationKind::RaceLost => CancelKind::RaceLost,
        DecodeCancellationKind::ParentCancelled => CancelKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable => CancelKind::ResourceUnavailable,
        DecodeCancellationKind::Shutdown => CancelKind::Shutdown,
        DecodeCancellationKind::LinkedExit => CancelKind::LinkedExit,
    }
}

/// Acquire every immutable part named by an independently pinned manifest.
///
/// Success means every final part is a regular file whose exact complete
/// SHA-256 matches the manifest. It does not reconstruct, pack or activate the
/// model. Callers may feed the resulting directory to the existing local
/// reconstruction path. `control` must retain the same enclosing invocation
/// deadline, work allowance and cancellation source across those phases.
pub async fn download_release_parts(
    cx: &Cx,
    request: &NetworkPartsRequest,
    options: NetworkPartsOptions,
    control: &mut impl DecodeStepControl,
) -> Result<NetworkPartsReport, NetworkPullError> {
    let checkpoints = PullCheckpoints::new(cx, control);
    let result = download_release_parts_inner(&checkpoints, request, options).await;
    finish_network_operation(&checkpoints, result)
}

async fn download_release_parts_inner(
    cx: &PullCheckpoints<'_>,
    request: &NetworkPartsRequest,
    options: NetworkPartsOptions,
) -> Result<NetworkPartsReport, NetworkPullError> {
    validate_options(options)?;
    checkpoint(cx, None)?;
    if request.parts_dir.as_os_str().is_empty() {
        return Err(NetworkPullError::InvalidOptions("parts_dir must be explicit"));
    }
    let mut manifest_downloaded_bytes = 0;
    let manifest = manifest::load_manifest(cx, &request.manifest,
        &request.expected_release_manifest_sha256, options, &mut manifest_downloaded_bytes).await?;
    download_verified_parts(cx, &manifest, &request.expected_release_manifest_sha256,
        &request.parts_dir, options, manifest_downloaded_bytes).await
}

/// All phases share this immutable manifest and the already spent download
/// allowance. No source path or URL is reopened by part acquisition.
async fn download_verified_parts(
    cx: &PullCheckpoints<'_>,
    manifest: &ReleaseManifest,
    expected_release_manifest_sha256: &str,
    parts_dir: &Path,
    options: NetworkPartsOptions,
    manifest_downloaded_bytes: u64,
) -> Result<NetworkPartsReport, NetworkPullError> {
    checkpoint(cx, None)?;
    validate_parts_dir(parts_dir)?;
    checkpoint(cx, None)?;

    let max_part = manifest.parts.iter().map(|part| part.bytes).max().unwrap_or(1);
    // At the selected pin, max_body_size limits aggregate streamed bytes,
    // not an allocation: ClientIncomingBody keeps <=64-KiB data frames and a
    // separate 256-KiB buffer ceiling. Admit a complete-part response head so
    // a Range-ignoring mirror can use the same bounded streaming path.
    let max_body = usize::try_from(max_part)
        .map_err(|_| NetworkPullError::InvalidOptions("part length does not fit host usize"))?;
    let client = HttpClient::builder()
        .no_redirects()
        .no_retries()
        .no_cookie_store()
        .user_agent(USER_AGENT)
        .max_body_size(max_body)
        .request_timeout(options.request_timeout)
        .build();

    let mut reports = Vec::new();
    reports.try_reserve_exact(manifest.parts.len())
        .map_err(|_| NetworkPullError::InvalidOptions("part report allocation refused"))?;
    let mut downloaded_total = manifest_downloaded_bytes;
    let mut reused_total = 0_u64;

    for (index, part) in manifest.parts.iter().enumerate() {
        checkpoint(cx, Some(index))?;
        let final_path = parts_dir.join(&part.name);
        if final_path.file_name().and_then(|name| name.to_str()) != Some(part.name.as_str()) {
            return Err(NetworkPullError::PartPath { part: index, detail: "manifest part must remain a portable basename" });
        }
        let final_exists = match fs::symlink_metadata(&final_path) {
            Ok(_) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => return Err(NetworkPullError::ExistingPart { part: index, detail: "cannot inspect final" }),
        };
        if final_exists {
            verify_final(index, part, &final_path, || checkpoint(cx, Some(index)))?;
            reused_total = reused_total.checked_add(part.bytes)
                .ok_or(NetworkPullError::InvalidOptions("reused byte arithmetic overflow"))?;
            reports.push(NetworkPartReport {
                part: index, name: part.name.clone(), bytes: part.bytes, sha256: part.sha256.clone(),
                state: NetworkPartState::Reused, mirror_index: None, resumed_bytes: part.bytes,
                downloaded_bytes: 0, path: final_path,
            });
            continue;
        }
        let staging_path = parts_dir.join(format!("{}{}", part.name, STAGING_SUFFIX));
        let mut staging = open_partial(index, &staging_path, options.resume)?;
        let mut start = staging.metadata().map_err(|error| staging_error(index, "inspect", error))?.len();
        if start > part.bytes {
            return Err(NetworkPullError::Staging { part: index, operation: "length", detail: "partial exceeds declared part length".to_owned() });
        }
        let mut prefix_hasher = hash_prefix(index, &mut staging, start, cx)?;
        let mut resumed = start;
        if start == part.bytes {
            let observed = hex_lower(&prefix_hasher.clone().finalize());
            if observed == part.sha256 {
                publish_part(index, part, &mut staging, &staging_path, &final_path,
                    || checkpoint(cx, Some(index)))?;
                reused_total = reused_total.checked_add(part.bytes)
                    .ok_or(NetworkPullError::InvalidOptions("reused byte arithmetic overflow"))?;
                reports.push(NetworkPartReport {
                    part: index, name: part.name.clone(), bytes: part.bytes, sha256: part.sha256.clone(),
                    state: NetworkPartState::Reused, mirror_index: None, resumed_bytes: part.bytes,
                    downloaded_bytes: 0, path: final_path,
                });
                continue;
            }
            quarantine_resumed_prefix(index, &mut staging, (&staging_path, &final_path), 0, start,
                &prefix_hasher, || checkpoint(cx, Some(index)))?;
            start = 0;
            resumed = 0;
            prefix_hasher = Sha256::new();
        }

        let downloaded_before_part = downloaded_total;
        let mut retained = start;
        let mut retained_hasher = prefix_hasher.clone();
        let mut success = None;
        let mut last_error = None;
        if part.mirrors.is_empty() { return Err(NetworkPullError::NoMirrors { part: index }); }

        let mut passes = ResumeMirrorPasses::new(start);
        let mut retries = PartRetries::new(options.max_transient_retries);
        loop {
            for (mirror_index, mirror) in part.mirrors.iter().enumerate() {
                passes.begin_mirror()?;
                // A later mirror may inherit complete, but unauthenticated,
                // windows from an interrupted earlier mirror. It gets at most
                // one fresh suffix attempt if those windows fail the digest.
                let mut inherited_windows = retained > start;
                loop {
                    checkpoint(cx, Some(index))?;
                    // Failed traffic is never refunded. Recompute the allowance
                    // before every window and mirror, before contacting it.
                    let request_end = next_range_end(index, retained, part.bytes,
                        manifest.artifact.bytes, options.max_new_bytes, downloaded_total)?;
                    let mut hasher = retained_hasher.clone();
                    let result = drive_attempt(cx, index, mirror_index, options.request_timeout,
                        fetch_range(cx, &client, index, mirror_index, mirror,
                            TransferRange { start: retained, end: request_end, part_bytes: part.bytes,
                                artifact_offset: 0, artifact_bytes: manifest.artifact.bytes },
                            &mut staging, &mut hasher, &mut downloaded_total, options)).await;
                    let (response_end, result) = match result {
                        Ok(Some(response)) => (response.end, Ok(response.bytes)),
                        Ok(None) => {
                            // No body bytes were consumed. Keep completed
                            // windows while later mirrors try the same suffix.
                            passes.require_full_body();
                            last_error = Some(NetworkPullError::Response { part: index,
                                mirror: mirror_index, detail: "mirror requires a complete-part restart" });
                            break;
                        }
                        Err(error) => (request_end, Err(error)),
                    };
                    match finish_attempt(index, mirror_index, part, retained, response_end,
                        &mut staging, &hasher, result) {
                        Ok(received) => {
                            staging.flush().map_err(|error| staging_error(index, "flush-window", error))?;
                            staging.sync_all().map_err(|error| staging_error(index, "sync-window", error))?;
                            retained = retained.checked_add(received)
                                .ok_or(NetworkPullError::InvalidOptions("part length arithmetic overflow"))?;
                            retained_hasher = hasher;
                            if retained == part.bytes {
                                success = Some(mirror_index);
                                break;
                            }
                        }
                        // Cancellation and local storage errors are terminal.
                        // Earlier completed windows remain synced and resumable.
                        Err(error @ (NetworkPullError::Cancelled { .. } | NetworkPullError::Staging { .. })) => return Err(error),
                        Err(error @ NetworkPullError::Digest { .. }) => {
                            // Try the remaining suffix mirrors before deciding
                            // whether the original prefix needs a fresh pass.
                            restore_window_prefix(index, &mut staging, 0, start)?;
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
                            // finish_attempt has already restored and synced
                            // the exact window boundary. Reprice spent bytes
                            // before waiting, and retain this part's one retry
                            // allowance through every subsequent window/pass.
                            if let Some(delay) = retries.next_delay(&error) {
                                next_range_end(index, retained, part.bytes, manifest.artifact.bytes,
                                    options.max_new_bytes, downloaded_total)?;
                                wait_for_retry(cx, index, delay).await?;
                                passes.begin_mirror()?;
                                continue;
                            }
                            last_error = Some(error);
                            break;
                        }
                    }
                }
                if success.is_some() { break; }
            }
            if !passes.restart_after_pass(success.is_some()) { break; }
            // All suffix mirrors failed. A digest rejection or a checked
            // Range-ignoring response permits one fresh pass. Preserve any
            // original caller prefix before discarding it; windows written
            // by this invocation are already covered by ordinary rollback.
            resumed = restart_part_from_boundary(index, &mut staging, (&staging_path, &final_path),
                0, start, resumed, &prefix_hasher, || checkpoint(cx, Some(index)))?;
            start = 0;
            prefix_hasher = Sha256::new();
            retained = 0;
            retained_hasher = Sha256::new();
        }
        let Some(mirror_index) = success else {
            // Give exhausted enclosing work its typed budget outcome even if
            // the last available mirror consumed the final allowance.
            next_range_end(index, retained, part.bytes, manifest.artifact.bytes,
                options.max_new_bytes, downloaded_total)?;
            return Err(exhausted_mirrors(index, passes.attempted, last_error));
        };
        publish_part(index, part, &mut staging, &staging_path, &final_path,
            || checkpoint(cx, Some(index)))?;
        reports.push(NetworkPartReport {
            part: index, name: part.name.clone(), bytes: part.bytes, sha256: part.sha256.clone(),
            state: NetworkPartState::Downloaded, mirror_index: Some(mirror_index), resumed_bytes: resumed,
            downloaded_bytes: downloaded_total - downloaded_before_part, path: final_path,
        });
    }
    checkpoint(cx, None)?;
    Ok(NetworkPartsReport {
        release_manifest_sha256: expected_release_manifest_sha256.to_owned(),
        parts: reports, reused_bytes: reused_total, manifest_downloaded_bytes,
        downloaded_bytes: downloaded_total,
        complete_bytes: manifest.artifact.bytes, parts_dir: parts_dir.to_owned(),
        activation_authority: false,
    })
}

/// At selected asupersync revision 362dc5b174427f66cfa76ab2bdd68cce1a95c6cc,
/// `HttpClient::request_streaming` ends its timeout at the response head.
/// Own one timer around the entire attempt instead: a server that supplies
/// headers and then never yields a body frame must still release its file
/// borrow and return through `finish_attempt` before another mirror starts.
/// Redirects and body frames share this deadline; neither renews it.
///
/// This pin exposes no public Cx cancellation notification future or Waker
/// registration. A separate runtime timer checkpoints pending work every
/// 100 ms, subject to runtime scheduling and cooperative synchronous work.
/// The timer does not cancel/recreate the transfer or renew its deadline.
async fn drive_attempt<T>(
    cx: &PullCheckpoints<'_>,
    part: usize,
    mirror: usize,
    timeout: Duration,
    future: impl Future<Output = Result<T, NetworkPullError>>,
) -> Result<T, NetworkPullError> {
    drive_response_attempt(cx, Some(part), timeout,
        || NetworkPullError::RequestTimeout { part, mirror }, future).await
}

/// Share the exact whole-response deadline and cancellation owner with small
/// manifest requests, which have no artifact part or mirror index.
async fn drive_response_attempt<T>(
    cx: &PullCheckpoints<'_>,
    part: Option<usize>,
    timeout: Duration,
    timeout_error: impl Fn() -> NetworkPullError,
    future: impl Future<Output = Result<T, NetworkPullError>>,
) -> Result<T, NetworkPullError> {
    checkpoint(cx, part)?;
    let parent_deadline = cx.runtime.budget().deadline;
    let deadline = cx.runtime.budget_for_timeout(timeout).deadline
        .ok_or(NetworkPullError::InvalidOptions("mirror attempt requires a deadline"))?;
    let parent_limited = parent_deadline.is_some_and(|parent| parent <= deadline);
    let expired = || if parent_limited {
        NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part }
    } else {
        timeout_error()
    };
    if deadline <= cx.runtime.now() { return Err(expired()); }
    let result = {
        let mut attempt = std::pin::pin!(future);
        let mut cancellation = std::pin::pin!(async {
            loop {
                asupersync::time::sleep(cx.runtime.now(), CANCELLATION_CHECK_INTERVAL).await;
                if let Err(error) = checkpoint(cx, part) { break error; }
            }
        });
        let observed = poll_fn(|task_cx| {
            if let Poll::Ready(error) = cancellation.as_mut().poll(task_cx) {
                return Poll::Ready(Err(error));
            }
            attempt.as_mut().poll(task_cx)
        });
        asupersync::time::timeout_at(deadline, observed).await
        // Both owned futures are dropped here, before rollback or retry.
    };
    // Preserve any real parent cancellation, including its precise kind.
    // Synchronous file work is cooperative; detect a late ready result too.
    checkpoint(cx, part)?;
    match result {
        Ok(result) if cx.runtime.now() <= deadline => result,
        _ => Err(expired()),
    }
}

/// One ordered suffix pass may be followed by one fresh pass after a complete
/// digest rejection or a checked Range-ignoring response. Later mirrors get
/// their chance before any original prefix is quarantined. Transport failures
/// alone never authorize a restart. A whole-response refusal can also restart
/// windows acquired during this invocation, when no original prefix existed.
struct ResumeMirrorPasses {
    resumed: bool,
    rejected: bool,
    full_body_required: bool,
    restarted: bool,
    attempted: usize,
}

impl ResumeMirrorPasses {
    fn new(prefix_bytes: u64) -> Self {
        Self { resumed: prefix_bytes != 0, rejected: false, full_body_required: false,
            restarted: false, attempted: 0 }
    }

    fn begin_mirror(&mut self) -> Result<(), NetworkPullError> {
        self.attempted = self.attempted.checked_add(1)
            .ok_or(NetworkPullError::InvalidOptions("mirror attempt count overflow"))?;
        Ok(())
    }

    fn reject_digest(&mut self) { self.rejected = true; }

    fn require_full_body(&mut self) { self.full_body_required = true; }

    fn restart_after_pass(&mut self, complete: bool) -> bool {
        if complete || self.restarted
            || !(self.full_body_required || (self.resumed && self.rejected))
        {
            return false;
        }
        self.restarted = true;
        true
    }
}

fn exhausted_mirrors(part: usize, attempts: usize, last: Option<NetworkPullError>) -> NetworkPullError {
    match last {
        // Keep typed timeout and admission failures for the CLI's budget exit.
        // Either remains retryable when a later mirror can finish the part.
        Some(error @ (NetworkPullError::RequestTimeout { .. }
            | NetworkPullError::DownloadBudgetExceeded { .. })) => error,
        last => NetworkPullError::MirrorExhausted { part, attempts,
            last: last.map_or_else(|| "no mirror attempted".to_owned(), |error| error.to_string()) },
    }
}

fn next_range_end(
    part: usize, start: u64, part_bytes: u64, artifact_bytes: u64,
    limit: Option<u64>, downloaded_bytes: u64,
) -> Result<u64, NetworkPullError> {
    let remaining = part_bytes.checked_sub(start).filter(|&bytes| bytes != 0)
        .ok_or(NetworkPullError::InvalidOptions("invalid incomplete part range"))?;
    let window = remaining.min(MAX_RANGE_BYTES);
    let length = limit.map_or(window, |limit| window.min(limit.saturating_sub(downloaded_bytes)));
    if length == 0 {
        return Err(NetworkPullError::DownloadBudgetExceeded {
            limit: limit.unwrap_or(0), downloaded_bytes, retained_bytes: start,
            total_bytes: artifact_bytes, part,
        });
    }
    // length <= part_bytes - start, so this addition cannot overflow.
    Ok(start + length - 1)
}

/// Complete or roll back one real transfer, including its digest gate.
fn finish_attempt(
    index: usize, mirror: usize, part: &ReleasePart, start: u64, end: u64,
    file: &mut File, hasher: &Sha256, result: Result<u64, NetworkPullError>,
) -> Result<u64, NetworkPullError> {
    let checked = result.and_then(|received| {
        if end.checked_sub(start).and_then(|bytes| bytes.checked_add(1)) != Some(received) {
            return Err(NetworkPullError::Response { part: index, mirror, detail: "body length differs from requested range" });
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
            check_mutable_part(index, file)?;
            file.set_len(start).map_err(|error| staging_error(index, "rollback-attempt", error))?;
            file.seek(SeekFrom::Start(start)).map_err(|error| staging_error(index, "seek-after-rollback", error))?;
            file.sync_all().map_err(|error| staging_error(index, "sync-rollback", error))?;
            Ok(())
        })();
        // Cleanup is still attempted, but a failed rollback must not replace
        // the already observed terminal cause. Retained bytes remain subject
        // to full authentication on the next explicit invocation.
        if !matches!(&checked, Err(NetworkPullError::Cancelled { .. })) {
            rollback?;
        }
    }
    checked
}

/// Restore a part boundary after a whole-part digest failure. Callers preserve
/// the original resume prefix unless quarantine_resumed_prefix has first
/// retained and authenticated its copy. Earlier complete artifact parts are
/// never rewritten. The network charge is unchanged.
fn restore_window_prefix(
    part: usize, file: &mut File, artifact_offset: u64, start: u64,
) -> Result<(), NetworkPullError> {
    let length = artifact_offset.checked_add(start)
        .ok_or(NetworkPullError::InvalidOptions("window rollback offset overflow"))?;
    check_mutable_part(part, file)?;
    file.set_len(length).map_err(|error| staging_error(part, "rollback-part-windows", error))?;
    file.seek(SeekFrom::Start(length)).map_err(|error| staging_error(part, "seek-part-windows", error))?;
    file.sync_all().map_err(|error| staging_error(part, "sync-part-windows", error))?;
    Ok(())
}

/// Begin the one permitted fresh pass without discarding caller-owned bytes.
/// New windows are rolled back, while an original part prefix is first copied
/// into verified quarantine. The returned count still describes bytes retained
/// from before this invocation: restarting a later newly downloaded part must
/// not relabel its earlier new parts as resumed bytes.
fn restart_part_from_boundary(
    part: usize, file: &mut File, paths: (&Path, &Path), artifact_offset: u64,
    original_part_prefix: u64, original_artifact_prefix: u64, prefix_hasher: &Sha256,
    mut check: impl FnMut() -> Result<(), NetworkPullError>,
) -> Result<u64, NetworkPullError> {
    check()?;
    restore_window_prefix(part, file, artifact_offset, original_part_prefix)?;
    if original_part_prefix != 0 {
        quarantine_resumed_prefix(part, file, paths, artifact_offset,
            original_part_prefix, prefix_hasher, &mut check)?;
    }
    check()?;
    Ok(original_artifact_prefix.min(artifact_offset))
}

/// Preserve a caller-provided prefix before restarting its part.
///
/// Call only after a complete-part digest mismatch or a checked response that
/// requires a full-part restart, after rolling back new windows to the exact
/// original prefix. A parts workspace retains at most one
/// part. Direct acquisition can retain the suffix from its first bad part to
/// the original end of staging. A same-directory create-new copy is independently
/// rehashed and synced before the active file is shortened. Copy/verification
/// failures and their cancellation checkpoints leave the active prefix
/// unchanged; after reset starts, its original bytes remain in the verified
/// copy. Incomplete copies are retained, never deleted.
///
/// This assumes the existing stable-path/single-writer candidate contract
/// and does not protect against concurrent same-user mutation or promise
/// directory-entry durability across a crash.
fn quarantine_resumed_prefix(
    part: usize, file: &mut File, (path, final_path): (&Path, &Path), artifact_offset: u64,
    length: u64, expected: &Sha256,
    mut check: impl FnMut() -> Result<(), NetworkPullError>,
) -> Result<PathBuf, NetworkPullError> {
    check()?;
    check_mutable_part(part, file)?;
    if length == 0 {
        return Err(NetworkPullError::InvalidOptions("cannot quarantine an empty resume prefix"));
    }
    let source_length = artifact_offset.checked_add(length)
        .ok_or(NetworkPullError::InvalidOptions("resume quarantine range overflow"))?;
    super::check_staging_path(file, path, source_length)?;
    let expected_digest = hex_lower(&expected.clone().finalize());
    // Fixed-size names avoid exceeding component limits for a long original
    // basename. The source-path digest separates unrelated staging files.
    let source_id = hex_lower(&Sha256::digest(path.as_os_str().as_encoded_bytes()));
    // Direct callers choose their final basename. Keep even a deliberately
    // chosen quarantine-like name outside the copy namespace before opening it.
    const COPY_PREFIX: &str = "fnlp-rejected-resume";
    let collides = final_path.file_name().is_some_and(|name| {
        name.as_encoded_bytes().get(..COPY_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(COPY_PREFIX.as_bytes()))
    });
    let copy_prefix = if collides { "rejected-fnlp-resume" } else { COPY_PREFIX };
    let mut created = None;
    for slot in 0..32_u8 {
        check()?;
        let retained_path = path.with_file_name(format!(
            "{copy_prefix}-{source_id}-{part:02}-{expected_digest}-{slot:02}",
        ));
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&retained_path) {
            Ok(copy) => { created = Some((retained_path, copy)); break; }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(staging_error(part, "create-resume-quarantine", error)),
        }
    }
    let (retained_path, mut copy) = created.ok_or_else(|| NetworkPullError::Staging {
        part, operation: "create-resume-quarantine",
        detail: "all bounded quarantine names already exist; original prefix retained".to_owned(),
    })?;
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    file.seek(SeekFrom::Start(artifact_offset))
        .map_err(|error| staging_error(part, "seek-resume-quarantine", error))?;
    let mut remaining = length;
    let mut copied = Sha256::new();
    while remaining != 0 {
        check()?;
        let want = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        file.read_exact(&mut buffer[..want])
            .map_err(|error| staging_error(part, "read-resume-quarantine", error))?;
        check_mutable_part(part, &copy)?;
        copy.write_all(&buffer[..want])
            .map_err(|error| staging_error(part, "write-resume-quarantine", error))?;
        copied.update(&buffer[..want]);
        remaining -= want as u64;
    }
    if hex_lower(&copied.finalize()) != expected_digest {
        return Err(NetworkPullError::Staging { part, operation: "verify-resume-quarantine",
            detail: "retained prefix changed after its initial hash; original bytes retained".to_owned() });
    }
    copy.flush().map_err(|error| staging_error(part, "flush-resume-quarantine", error))?;
    copy.sync_all().map_err(|error| staging_error(part, "sync-resume-quarantine", error))?;
    // Verify the held copy itself before discarding any bytes from the active
    // file; hashing only the input to write_all would not establish this.
    copy.seek(SeekFrom::Start(0))
        .map_err(|error| staging_error(part, "seek-quarantine-verification", error))?;
    let mut remaining = length;
    let mut verified = Sha256::new();
    while remaining != 0 {
        check()?;
        let want = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        copy.read_exact(&mut buffer[..want])
            .map_err(|error| staging_error(part, "read-quarantine-verification", error))?;
        verified.update(&buffer[..want]);
        remaining -= want as u64;
    }
    if hex_lower(&verified.finalize()) != expected_digest {
        return Err(NetworkPullError::Staging { part, operation: "verify-resume-quarantine",
            detail: "quarantine copy does not preserve the retained prefix".to_owned() });
    }
    check()?;
    super::check_staging_path(&copy, &retained_path, length)?;
    super::check_staging_path(file, path, source_length)?;
    restore_window_prefix(part, file, artifact_offset, 0)?;
    Ok(retained_path)
}

fn charge_body_bytes(downloaded: &mut u64, bytes: usize) -> Result<(), NetworkPullError> {
    let bytes = u64::try_from(bytes)
        .map_err(|_| NetworkPullError::InvalidOptions("body byte length does not fit u64"))?;
    *downloaded = downloaded.checked_add(bytes)
        .ok_or(NetworkPullError::InvalidOptions("downloaded byte arithmetic overflow"))?;
    Ok(())
}

fn append_range_chunk(
    part: usize, file: &mut File, hasher: &mut Sha256, bytes: &[u8],
) -> Result<(), NetworkPullError> {
    check_mutable_part(part, file)?;
    file.write_all(bytes).map_err(|error| staging_error(part, "write-range", error))?;
    hasher.update(bytes);
    Ok(())
}

/// Fetch one preferred range. Some(response) means its complete admitted
/// body was streamed. None means a checked full-part response cannot be
/// appended at this nonzero offset; no body frame has been polled.
async fn fetch_range(
    cx: &PullCheckpoints<'_>,
    client: &HttpClient,
    part: usize,
    mirror: usize,
    initial_url: &str,
    range: TransferRange,
    file: &mut File,
    hasher: &mut Sha256,
    downloaded_total: &mut u64,
    options: NetworkPartsOptions,
) -> Result<Option<ResponseRange>, NetworkPullError> {
    let redirect_policy = MirrorRedirectPolicy::new(initial_url)
        .map_err(|detail| NetworkPullError::Redirect { part, mirror, detail })?;
    let mut url = initial_url.to_owned();
    for redirects in 0..=options.max_redirects {
        checkpoint(cx, Some(part))?;
        let response = redirect_policy.with_authorized_target(&url, |target| {
            client.request_streaming(
                cx.runtime,
                Method::Get,
                target,
                vec![
                    ("Range".to_owned(), format!("bytes={}-{}", range.start, range.end)),
                    ("Accept-Encoding".to_owned(), "identity".to_owned()),
                ],
                Vec::new(),
            )
        }).map_err(|detail| NetworkPullError::Redirect { part, mirror, detail })?.await;
        // A cancelled request must not become a retryable transport error.
        checkpoint(cx, Some(part))?;
        let response = response.map_err(|error| client_error(part, mirror, error))?;
        if matches!(response.head.status, 301 | 302 | 303 | 307 | 308) {
            if redirects == options.max_redirects {
                return Err(NetworkPullError::Redirect { part, mirror, detail: "redirect limit exceeded" });
            }
            let location = unique_header(&response.head.headers, "location")
                .map_err(|_| NetworkPullError::Redirect { part, mirror, detail: "duplicate Location header" })?
                .ok_or(NetworkPullError::Redirect { part, mirror, detail: "redirect missing Location" })?;
            // Validate before copying Location or constructing the next
            // request. A redirect cannot grant authority for a later hop.
            url = redirect_policy.with_authorized_target(location, str::to_owned)
                .map_err(|detail| NetworkPullError::Redirect { part, mirror, detail })?;
            continue;
        }
        let extent = validate_response_head(part, mirror, response.head.status,
            &response.head.headers, range.start, range.end, range.part_bytes)?;
        let Some(accepted) = admit_response(part, range, extent,
            options.max_new_bytes, *downloaded_total)? else {
            // Drop this response without polling its body. The coordinator
            // tries remaining mirrors before preserving the original tail
            // and beginning one fresh pass at the part boundary.
            return Ok(None);
        };
        read_response_body(cx, part, mirror, accepted.bytes, response.body,
            file, hasher, downloaded_total, |error| http_body_error(part, mirror, error)).await?;
        return Ok(Some(accepted));
    }
    Err(NetworkPullError::Redirect { part, mirror, detail: "redirect state exhausted" })
}

/// Requested part-relative bytes plus the artifact coordinates used for a
/// typed transfer-budget refusal. The standalone part path uses offset zero.
#[derive(Clone, Copy)]
struct TransferRange {
    start: u64,
    end: u64,
    part_bytes: u64,
    artifact_offset: u64,
    artifact_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResponseExtent {
    RequestedRange,
    CompletePart,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ResponseRange {
    end: u64,
    bytes: u64,
}

/// Admission happens before polling any body frame. A full response is only
/// appendable at part offset zero, and all of its declared bytes must fit the
/// remaining caller allowance. No body size is used to allocate a payload Vec.
fn admit_response(
    part: usize, range: TransferRange, extent: ResponseExtent,
    limit: Option<u64>, downloaded_bytes: u64,
) -> Result<Option<ResponseRange>, NetworkPullError> {
    let requested_bytes = range.end.checked_sub(range.start)
        .and_then(|bytes| bytes.checked_add(1))
        .filter(|_| range.end < range.part_bytes)
        .ok_or(NetworkPullError::InvalidOptions("invalid response admission range"))?;
    let bytes = match extent {
        ResponseExtent::RequestedRange => requested_bytes,
        ResponseExtent::CompletePart => range.part_bytes,
    };
    if let Some(limit) = limit {
        if bytes > limit.saturating_sub(downloaded_bytes) {
            let retained_bytes = range.artifact_offset.checked_add(range.start)
                .ok_or(NetworkPullError::InvalidOptions("response admission offset overflow"))?;
            return Err(NetworkPullError::DownloadBudgetExceeded {
                limit, downloaded_bytes, retained_bytes,
                total_bytes: range.artifact_bytes, part,
            });
        }
    }
    if extent == ResponseExtent::CompletePart && range.start != 0 {
        return Ok(None);
    }
    let end = match extent {
        ResponseExtent::RequestedRange => range.end,
        ResponseExtent::CompletePart => range.part_bytes - 1,
    };
    Ok(Some(ResponseRange { end, bytes }))
}

/// Shared bounded-body consumer for exact 206 ranges and admitted 200 parts.
/// The outer attempt retains its original timer and cancellation observer
/// across every frame, including a full-part fallback.
async fn read_response_body<B>(
    cx: &PullCheckpoints<'_>, part: usize, mirror: usize, expected_bytes: u64,
    mut body: B, file: &mut File, hasher: &mut Sha256, downloaded_total: &mut u64,
    map_body_error: impl Fn(B::Error) -> NetworkPullError,
) -> Result<(), NetworkPullError>
where
    B: Body + Unpin,
{
    checkpoint(cx, Some(part))?;
    let mut received = 0_u64;
    while let Some(frame) = poll_fn(|task_cx| Pin::new(&mut body).poll_frame(task_cx)).await {
        checkpoint(cx, Some(part))?;
        let frame = frame.map_err(&map_body_error)?;
        match frame {
            Frame::Data(mut data) => {
                // Charge the whole delivered frame before inspecting or
                // writing it, including overlong bytes and failed writes.
                charge_body_bytes(downloaded_total, data.remaining())?;
                while data.remaining() != 0 {
                    let bytes = data.chunk();
                    if bytes.is_empty() {
                        return Err(NetworkPullError::Response { part, mirror, detail: "body yielded empty data chunk" });
                    }
                    let next = received.checked_add(bytes.len() as u64)
                        .ok_or(NetworkPullError::Response { part, mirror, detail: "body length overflow" })?;
                    if next > expected_bytes {
                        return Err(NetworkPullError::Response { part, mirror, detail: "body exceeds admitted response length" });
                    }
                    append_range_chunk(part, file, hasher, bytes)?;
                    received = next;
                    let consumed = bytes.len();
                    data.advance(consumed);
                }
            }
            Frame::Trailers(_) => {
                return Err(NetworkPullError::Response { part, mirror, detail: "authenticated response trailers are not accepted" });
            }
        }
        // Even an always-ready stream must return control between bounded
        // frames so the outer attempt can poll its original deadline and
        // cancellation observer. Debit and write this frame before yielding.
        yield_after_frame().await;
    }
    checkpoint(cx, Some(part))?;
    if received != expected_bytes {
        return Err(NetworkPullError::Response { part, mirror, detail: "body length differs from admitted response length" });
    }
    Ok(())
}

async fn yield_after_frame() {
    let mut yielded = false;
    poll_fn(|task_cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            task_cx.waker().wake_by_ref();
            Poll::Pending
        }
    }).await;
}

/// Every hop remains bound to the independently pinned mirror's original host.
/// Public github.com release URLs may also use the exact documented GitHub
/// asset hosts. Custom mirrors retain same-host redirects; neither a sibling
/// mirror nor a CDN response can widen this policy.
struct MirrorRedirectPolicy {
    original_host: String,
}

impl MirrorRedirectPolicy {
    fn new(mirror: &str) -> Result<Self, &'static str> {
        Ok(Self { original_host: parse_download_target(mirror)?.host })
    }

    /// Construct transport work only after validating the exact URL that is
    /// passed to it. The callback also lets model-free tests prove refusal
    /// happens before any request is constructed; retaining a Location uses
    /// the same guard after its bounded transport parse.
    fn with_authorized_target<'url, T>(
        &self,
        url: &'url str,
        send: impl FnOnce(&'url str) -> T,
    ) -> Result<T, &'static str> {
        let target = parse_download_target(url)?;
        let same_host = target.host.eq_ignore_ascii_case(&self.original_host);
        let github_asset = self.original_host.eq_ignore_ascii_case("github.com")
            && GITHUB_RELEASE_REDIRECT_HOSTS.iter()
                .any(|host| target.host.eq_ignore_ascii_case(host));
        if !same_host && !github_asset {
            return Err("target host is outside the original mirror's redirect allowlist");
        }
        Ok(send(url))
    }
}

/// Use the transport's parser, with the product's stricter URL authority
/// policy applied first. The selected asupersync pin permits explicit ports
/// and retains fragments in ParsedUrl::path; neither is allowed here. Errors
/// deliberately omit the URL, whose signed query may contain credentials.
fn parse_download_target(url: &str) -> Result<ParsedUrl, &'static str> {
    if url.len() > MAX_DOWNLOAD_URL_BYTES || !url.is_ascii()
        || url.bytes().any(|byte| byte <= b' ' || byte == 0x7f || matches!(byte, b'\\' | b'#'))
    {
        return Err("target must be bounded ASCII without whitespace, controls, backslashes or fragments");
    }
    let rest = url.strip_prefix("https://")
        .ok_or("target must be an absolute HTTPS URL")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.len() > 253
        || authority.split('.').any(|label| label.is_empty() || label.len() > 63
            || label.starts_with('-') || label.ends_with('-')
            || !label.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'))
    {
        return Err("target authority must be a hostname without credentials, ports or escapes");
    }
    let parsed = ParsedUrl::parse(url).map_err(|_| "target URL is invalid for the selected transport")?;
    if parsed.scheme != Scheme::Https || parsed.port != 443 || parsed.host != authority {
        return Err("target authority disagrees with the selected HTTPS transport");
    }
    Ok(parsed)
}

fn validate_response_head(
    part: usize, mirror: usize, status: u16, headers: &[(String, String)],
    start: u64, end: u64, total: u64,
) -> Result<ResponseExtent, NetworkPullError> {
    let requested_len = end.checked_sub(start).and_then(|n| n.checked_add(1))
        .filter(|_| end < total)
        .ok_or(NetworkPullError::Response { part, mirror, detail: "invalid requested range" })?;
    if !matches!(status, 200 | 206) {
        return Err(http_status_error(part, mirror, status, headers));
    }
    let content_encoding = unique_header(headers, "content-encoding")
        .map_err(|_| NetworkPullError::Response { part, mirror, detail: "duplicate Content-Encoding" })?;
    if content_encoding.is_some_and(|value| !value.eq_ignore_ascii_case("identity")) {
        return Err(NetworkPullError::Response { part, mirror, detail: "unexpected Content-Encoding" });
    }
    if unique_header(headers, "transfer-encoding")
        .map_err(|_| NetworkPullError::Response { part, mirror, detail: "duplicate Transfer-Encoding" })?
        .is_some() {
        return Err(NetworkPullError::Response { part, mirror, detail: "Transfer-Encoding is not accepted for authenticated responses" });
    }
    let expected_len = if status == 200 { total } else { requested_len };
    let length = unique_header(headers, "content-length")
        .map_err(|_| NetworkPullError::Response { part, mirror, detail: "duplicate Content-Length" })?
        .ok_or(NetworkPullError::Response { part, mirror, detail: "missing Content-Length" })?;
    if length.parse::<u64>().ok() != Some(expected_len) {
        return Err(NetworkPullError::Response { part, mirror, detail: "Content-Length differs from admitted response extent" });
    }
    let content_range = unique_header(headers, "content-range")
        .map_err(|_| NetworkPullError::Response { part, mirror, detail: "duplicate Content-Range" })?;
    if status == 200 {
        if content_range.is_some() {
            return Err(NetworkPullError::Response { part, mirror, detail: "complete-part response must omit Content-Range" });
        }
        return Ok(ResponseExtent::CompletePart);
    }
    let content_range = content_range
        .ok_or(NetworkPullError::Response { part, mirror, detail: "missing Content-Range" })?;
    if parse_content_range(content_range) != Some((start, end, total)) {
        return Err(NetworkPullError::Response { part, mirror, detail: "Content-Range differs from requested range" });
    }
    Ok(ResponseExtent::RequestedRange)
}

fn parse_content_range(value: &str) -> Option<(u64, u64, u64)> {
    let rest = value.strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let start = parse_decimal(start)?;
    let end = parse_decimal(end)?;
    let total = parse_decimal(total)?;
    (start <= end && end < total).then_some((start, end, total))
}

fn parse_decimal(value: &str) -> Option<u64> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit())
        || (value.len() > 1 && value.starts_with('0')) {
        return None;
    }
    value.parse().ok()
}

fn unique_header<'a>(headers: &'a [(String, String)], name: &str) -> Result<Option<&'a str>, ()> {
    let mut found = None;
    for (header, value) in headers {
        if header.eq_ignore_ascii_case(name) {
            if found.is_some() { return Err(()); }
            found = Some(value.as_str());
        }
    }
    Ok(found)
}

fn validate_options(options: NetworkPartsOptions) -> Result<(), NetworkPullError> {
    if options.request_timeout.is_zero() || options.max_redirects > 16
        || options.max_transient_retries > retry::MAX_TRANSIENT_RETRIES
    {
        return Err(NetworkPullError::InvalidOptions("request timeout must be nonzero, redirects <=16 and transient retries <=16"));
    }
    Ok(())
}

fn validate_parts_dir(path: &Path) -> Result<(), NetworkPullError> {
    let metadata = fs::symlink_metadata(path).map_err(|error| NetworkPullError::PartsDirectory {
        operation: "inspect", detail: error.to_string(),
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(NetworkPullError::PartsDirectory {
            operation: "type-check", detail: "parts_dir must be an existing non-symlink directory".to_owned(),
        });
    }
    Ok(())
}

fn open_partial(part: usize, path: &Path, resume: bool) -> Result<File, NetworkPullError> {
    let file = if path.exists() {
        if !resume {
            return Err(NetworkPullError::Staging { part, operation: "open", detail: "partial exists and resume is disabled".to_owned() });
        }
        let metadata = fs::symlink_metadata(path).map_err(|error| staging_error(part, "inspect", error))?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(NetworkPullError::Staging { part, operation: "type-check", detail: "partial must be a non-symlink regular file".to_owned() });
        }
        super::open_staging_writer(path, OpenOptions::new().read(true).write(true))
            .map_err(|error| staging_error(part, "open-resume", error))?
    } else {
        super::open_staging_writer(path, OpenOptions::new().read(true).write(true).create_new(true))
            .map_err(|error| staging_error(part, "create-new", error))?
    };
    check_mutable_part(part, &file)?;
    Ok(file)
}

fn check_mutable_part(part: usize, file: &File) -> Result<(), NetworkPullError> {
    super::check_mutable_staging_file(file).map_err(|error| NetworkPullError::Staging {
        part, operation: "mutable-stage-ownership", detail: error.to_string(),
    })
}

fn hash_prefix(part: usize, file: &mut File, length: u64, cx: &PullCheckpoints<'_>) -> Result<Sha256, NetworkPullError> {
    file.seek(SeekFrom::Start(0)).map_err(|error| staging_error(part, "seek-prefix", error))?;
    let mut remaining = length;
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    let mut hasher = Sha256::new();
    while remaining != 0 {
        checkpoint(cx, Some(part))?;
        let want = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        let read = file.read(&mut buffer[..want]).map_err(|error| staging_error(part, "read-prefix", error))?;
        if read == 0 {
            return Err(NetworkPullError::Staging { part, operation: "read-prefix", detail: "partial ended before its metadata length".to_owned() });
        }
        hasher.update(&buffer[..read]);
        remaining -= read as u64;
    }
    file.seek(SeekFrom::Start(length)).map_err(|error| staging_error(part, "seek-append", error))?;
    Ok(hasher)
}

fn verify_final(part: usize, expected: &ReleasePart, path: &Path,
    mut check: impl FnMut() -> Result<(), NetworkPullError>) -> Result<(), NetworkPullError> {
    check()?;
    let metadata = fs::symlink_metadata(path).map_err(|error| NetworkPullError::ExistingPart {
        part, detail: if error.kind() == std::io::ErrorKind::NotFound { "final disappeared" } else { "cannot inspect final" },
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() != expected.bytes {
        return Err(NetworkPullError::ExistingPart { part, detail: "final is not the declared regular file length" });
    }
    let mut file = File::open(path).map_err(|_| NetworkPullError::ExistingPart { part, detail: "cannot open final" })?;
    check_part_path(part, &file, path, expected.bytes)?;
    verify_part_bytes(part, expected, &mut file, &mut check)?;
    check_part_path(part, &file, path, expected.bytes)?;
    Ok(())
}

fn verify_part_bytes(
    part: usize, expected: &ReleasePart, file: &mut File,
    check: &mut impl FnMut() -> Result<(), NetworkPullError>,
) -> Result<(), NetworkPullError> {
    file.rewind().map_err(|error| staging_error(part, "rewind-part", error))?;
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    let mut hasher = Sha256::new();
    let mut remaining = expected.bytes;
    while remaining > 0 {
        check()?;
        let take = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..take]).map_err(|error| staging_error(part, "read-part", error))?;
        hasher.update(&buffer[..take]);
        remaining -= take as u64;
    }
    check()?;
    let observed = hex_lower(&hasher.finalize());
    if observed != expected.sha256 {
        return Err(NetworkPullError::Digest { part, expected: expected.sha256.clone(), observed });
    }
    Ok(())
}

/// Authenticate the held bytes before creating the no-replace final name.
/// A failed readback or cancellation must leave the stage eligible for retry.
fn publish_part(
    part: usize, expected: &ReleasePart, file: &mut File, staging: &Path, final_path: &Path,
    mut check: impl FnMut() -> Result<(), NetworkPullError>,
) -> Result<(), NetworkPullError> {
    check()?;
    check_mutable_part(part, file)?;
    check_part_path(part, file, staging, expected.bytes)?;
    file.sync_all().map_err(|error| staging_error(part, "sync-before-publication", error))?;
    verify_part_bytes(part, expected, file, &mut check)?;
    check()?;
    check_part_path(part, file, staging, expected.bytes)?;
    fs::hard_link(staging, final_path).map_err(|error| staging_error(part, "publish-no-replace-hard-link", error))?;
    check_part_path(part, file, final_path, expected.bytes)?;
    Ok(())
}

fn check_part_path(
    part: usize, held: &File, path: &Path, expected_len: u64,
) -> Result<(), NetworkPullError> {
    super::check_staging_path(held, path, expected_len)
        .map_err(|error| NetworkPullError::Staging {
            part, operation: "check-part-path", detail: error.to_string(),
        })
}

fn staging_error(part: usize, operation: &'static str, error: std::io::Error) -> NetworkPullError {
    NetworkPullError::Staging { part, operation, detail: error.to_string() }
}

/// Synchronous verification, publication and cleanup may observe a stop after
/// their last checkpoint, including when they return an ordinary error. Poll
/// the original control before accepting that result. Never replace an
/// earlier typed cancellation with a later cause or another checkpoint debit.
fn finish_network_operation<T>(
    cx: &PullCheckpoints<'_>,
    result: Result<T, NetworkPullError>,
) -> Result<T, NetworkPullError> {
    if matches!(&result, Err(NetworkPullError::Cancelled { .. })) {
        return result;
    }
    checkpoint(cx, None)?;
    result
}

fn checkpoint(cx: &PullCheckpoints<'_>, part: Option<usize>) -> Result<(), NetworkPullError> {
    if cx.stopped.get() {
        return Err(NetworkPullError::Cancelled { cause: cx.cause.get(), part });
    }
    let caller_stop = { cx.caller.borrow_mut().checkpoint(0) };
    if let Some(cause) = caller_stop {
        cx.cause.set(Some(runtime_cancellation_kind(cause)));
        cx.stopped.set(true);
    } else if cx.runtime.checkpoint().is_err() {
        cx.cause.set(cx.runtime.cancel_reason().map(|reason| reason.kind));
        cx.stopped.set(true);
    }
    if cx.stopped.get() {
        return Err(NetworkPullError::Cancelled { cause: cx.cause.get(), part });
    }
    Ok(())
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
    use std::{cell::Cell, sync::Arc, task::{Context, Waker}};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ATTEMPT_FIXTURE: AtomicU64 = AtomicU64::new(0);

    pub(super) struct NeverStopped;
    impl DecodeStepControl for NeverStopped {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }

    struct TokenControl(crate::hosted::CancellationToken);
    impl DecodeStepControl for TokenControl {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0.cause() }
    }

    const CALLER_CAUSES: [DecodeCancellationKind; 11] = [
        DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit,
    ];

    struct AttemptDrop<'a>(&'a Cell<bool>);
    impl Drop for AttemptDrop<'_> {
        fn drop(&mut self) { self.0.set(true); }
    }

    fn virtual_attempt_runtime() -> (asupersync::runtime::Runtime, Arc<asupersync::time::VirtualClock>) {
        let clock = Arc::new(asupersync::time::VirtualClock::starting_at(
            asupersync::types::Time::from_secs(17),
        ));
        let driver = asupersync::time::TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .with_timer_driver(driver).build().unwrap();
        (runtime, clock)
    }

    fn attempt_path() -> PathBuf {
        let sequence = NEXT_ATTEMPT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "fnlp-network-attempt-{}-{sequence}", std::process::id(),
        ))
    }

    fn attempt_fixture(prefix: &[u8], complete: &[u8]) -> (File, ReleasePart, Sha256) {
        let mut file = OpenOptions::new().read(true).write(true).create_new(true)
            .open(attempt_path()).expect("create unique attempt fixture");
        file.write_all(prefix).unwrap();
        let mut hasher = Sha256::new();
        hasher.update(prefix);
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(),
            bytes: complete.len() as u64, sha256: hex_lower(&Sha256::digest(complete)),
            mirrors: vec!["https://first.invalid/part".to_owned(), "https://second.invalid/part".to_owned()] };
        (file, part, hasher)
    }

    #[test]
    fn network_and_local_writers_exclude_each_other_until_the_stage_is_released() {
        let path = attempt_path();
        let other = attempt_path();
        let mut network = open_partial(0, &path, false).unwrap();
        network.write_all(b"retained").unwrap();
        assert!(open_partial(0, &path, true).is_err());
        assert!(super::super::open_staging(&path, true).is_err());
        let independent = super::super::open_staging(&other, false).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"retained");

        drop(network);
        let mut local = super::super::open_staging(&path, true).unwrap();
        assert!(open_partial(0, &path, true).is_err());
        local.write_all(b" suffix").unwrap();
        drop(local);
        let mut resumed = open_partial(0, &path, true).unwrap();
        let mut actual = Vec::new();
        resumed.read_to_end(&mut actual).unwrap();
        assert_eq!(actual, b"retained suffix");
        drop(independent);
    }

    #[test]
    fn published_part_staging_is_not_mutable_but_verified_final_stays_reusable() {
        let path = attempt_path();
        let final_path = path.with_extension("part");
        let mut file = open_partial(0, &path, false).unwrap();
        file.write_all(b"abcdef").unwrap();
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: 6,
            sha256: hex_lower(&Sha256::digest(b"abcdef")), mirrors: Vec::new() };
        publish_part(0, &part, &mut file, &path, &final_path, || Ok(())).unwrap();
        drop(file);
        assert!(matches!(open_partial(0, &path, true), Err(NetworkPullError::Staging {
            operation: "mutable-stage-ownership", ..
        })));
        verify_final(0, &part, &final_path, || Ok(())).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"abcdef");
        assert_eq!(fs::read(&final_path).unwrap(), b"abcdef");
    }

    #[test]
    fn failed_readback_or_cancelled_publication_leaves_final_available_for_retry() {
        let path = attempt_path();
        let final_path = path.with_extension("part");
        let mut file = open_partial(0, &path, false).unwrap();
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: 4,
            sha256: hex_lower(&Sha256::digest(b"good")), mirrors: Vec::new() };
        file.write_all(b"oops").unwrap();
        assert!(matches!(publish_part(0, &part, &mut file, &path, &final_path, || Ok(())),
            Err(NetworkPullError::Digest { .. })));
        assert!(!final_path.exists());
        file.rewind().unwrap();
        file.write_all(b"good").unwrap();
        let mut polls = 0;
        assert!(matches!(publish_part(0, &part, &mut file, &path, &final_path, || {
            polls += 1;
            if polls == 3 { Err(NetworkPullError::cancelled(DecodeCancellationKind::Deadline, Some(0))) }
            else { Ok(()) }
        }), Err(NetworkPullError::Cancelled { .. })));
        assert!(!final_path.exists());
        publish_part(0, &part, &mut file, &path, &final_path, || Ok(())).unwrap();
        assert_eq!(fs::read(final_path).unwrap(), b"good");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn replaced_staging_name_is_rejected_even_if_length_and_digest_match() {
        let path = attempt_path();
        let final_path = path.with_extension("part");
        let mut file = open_partial(0, &path, false).unwrap();
        file.write_all(b"good").unwrap();
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: 4,
            sha256: hex_lower(&Sha256::digest(b"good")), mirrors: Vec::new() };
        fs::rename(&path, path.with_extension("original")).unwrap();
        fs::write(&path, b"good").unwrap();
        assert!(publish_part(0, &part, &mut file, &path, &final_path, || Ok(())).is_err());
        assert!(!final_path.exists());
    }

    #[test]
    fn network_append_rechecks_links_before_changing_staging_or_its_hash() {
        let path = attempt_path();
        let alias = path.with_extension("published");
        let mut file = open_partial(0, &path, false).unwrap();
        let mut hasher = Sha256::new();
        append_range_chunk(0, &mut file, &mut hasher, b"abc").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"abc", "unique staging remains appendable");
        let before = hex_lower(&hasher.clone().finalize());
        fs::hard_link(&path, &alias).unwrap();
        let mut downloaded = 0;
        charge_body_bytes(&mut downloaded, 2).unwrap();
        assert!(matches!(append_range_chunk(0, &mut file, &mut hasher, b"DE"),
            Err(NetworkPullError::Staging { operation: "mutable-stage-ownership", .. })));
        assert_eq!(downloaded, 2, "refused writes do not refund received traffic");
        assert_eq!(hex_lower(&hasher.finalize()), before);
        assert_eq!(fs::read(&path).unwrap(), b"abc");
        assert_eq!(fs::read(&alias).unwrap(), b"abc");
    }

    #[test]
    fn part_rollback_and_quarantine_refuse_an_alias_added_after_open() {
        let path = attempt_path();
        let alias = path.with_extension("published");
        let mut file = open_partial(0, &path, false).unwrap();
        let mut hasher = Sha256::new();
        append_range_chunk(0, &mut file, &mut hasher, b"abcd").unwrap();
        fs::hard_link(&path, &alias).unwrap();
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: 6,
            sha256: hex_lower(&Sha256::digest(b"abcdef")), mirrors: Vec::new() };
        let failed = Err(NetworkPullError::RequestTimeout { part: 0, mirror: 0 });
        assert!(matches!(finish_attempt(0, 0, &part, 2, 5, &mut file, &hasher, failed),
            Err(NetworkPullError::Staging { operation: "mutable-stage-ownership", .. })));
        assert!(matches!(restore_window_prefix(0, &mut file, 0, 2),
            Err(NetworkPullError::Staging { operation: "mutable-stage-ownership", .. })));
        assert!(matches!(quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 4, &hasher, || Ok(())),
            Err(NetworkPullError::Staging { operation: "mutable-stage-ownership", .. })));
        assert_eq!(fs::read(&path).unwrap(), b"abcd");
        assert_eq!(fs::read(&alias).unwrap(), b"abcd");
    }

    #[test]
    fn cancelled_part_keeps_its_cause_when_rollback_refuses_a_published_alias() {
        for cause in CALLER_CAUSES.into_iter()
            .map(|cause| Some(runtime_cancellation_kind(cause))).chain([None])
        {
            let path = attempt_path();
            let alias = path.with_extension("published");
            let mut file = open_partial(0, &path, false).unwrap();
            let mut hasher = Sha256::new();
            append_range_chunk(0, &mut file, &mut hasher, b"abcd").unwrap();
            fs::hard_link(&path, &alias).unwrap();
            let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: 6,
                sha256: hex_lower(&Sha256::digest(b"abcdef")), mirrors: Vec::new() };
            let mut downloaded = 0;
            charge_body_bytes(&mut downloaded, 2).unwrap();
            let cancelled = Err(NetworkPullError::Cancelled { cause, part: Some(0) });
            assert!(matches!(finish_attempt(0, 0, &part, 2, 5,
                &mut file, &hasher, cancelled),
                Err(NetworkPullError::Cancelled { cause: observed, part: Some(0) })
                    if observed == cause));
            assert_eq!(file.stream_position().unwrap(), 4);
            assert_eq!(fs::read(&path).unwrap(), b"abcd");
            assert_eq!(fs::read(&alias).unwrap(), b"abcd");
            assert_eq!(downloaded, 2, "a refused rollback never refunds received traffic");
            assert_eq!(hex_lower(&hasher.finalize()), hex_lower(&Sha256::digest(b"abcd")));
        }
    }

    #[test]
    fn network_acceptance_preserves_original_stops_after_sync_work_and_cleanup() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        for cause in CALLER_CAUSES {
            for failed in [false, true] {
                runtime.block_on(async {
                    let cx = Cx::current().unwrap();
                    let token = crate::hosted::CancellationToken::default();
                    let mut caller = TokenControl(token.clone());
                    let checks = PullCheckpoints::new(&cx, &mut caller);
                    checkpoint(&checks, None).unwrap();
                    let result = if failed {
                        Err(NetworkPullError::Staging {
                            part: 3, operation: "sync-rollback", detail: "fixture failure".to_owned(),
                        })
                    } else { Ok(17_u64) };
                    token.cancel(cause);
                    assert!(matches!(finish_network_operation(&checks, result),
                        Err(NetworkPullError::Cancelled { cause: Some(observed), part: None })
                            if observed == runtime_cancellation_kind(cause)));
                    assert!(!cx.is_cancel_requested());
                });
            }
        }
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            struct MustNotPoll;
            impl DecodeStepControl for MustNotPoll {
                fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                    panic!("an earlier terminal result cannot debit or replace its control");
                }
            }
            let mut caller = MustNotPoll;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let original = Err::<u64, _>(NetworkPullError::Cancelled {
                cause: Some(CancelKind::RaceLost), part: Some(2),
            });
            assert!(matches!(finish_network_operation(&checks, original),
                Err(NetworkPullError::Cancelled { cause: Some(CancelKind::RaceLost), part: Some(2) })));

            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            assert_eq!(finish_network_operation(&checks, Ok(17_u64)).unwrap(), 17);
            let failure = Err::<u64, _>(NetworkPullError::Staging {
                part: 3, operation: "sync-rollback", detail: "fixture failure".to_owned(),
            });
            assert!(matches!(finish_network_operation(&checks, failure),
                Err(NetworkPullError::Staging { part: 3, operation: "sync-rollback", detail })
                    if detail == "fixture failure"));
        });
    }

    #[test]
    fn public_parts_acquisition_polls_original_control_after_failed_manifest_io() {
        struct StopAfterRead { checks: usize, cause: DecodeCancellationKind }
        impl DecodeStepControl for StopAfterRead {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                self.checks += 1;
                (self.checks == 2).then_some(self.cause)
            }
        }
        let path = attempt_path();
        fs::write(&path, b"{}").unwrap();
        let request = NetworkPartsRequest { manifest: ManifestSource::Local(path.clone()),
            expected_release_manifest_sha256: "00".repeat(32),
            parts_dir: path.with_extension("unopened-parts") };
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        for cause in CALLER_CAUSES {
            runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let mut caller = StopAfterRead { checks: 0, cause };
                assert!(matches!(download_release_parts(&cx, &request,
                    NetworkPartsOptions::default(), &mut caller).await,
                    Err(NetworkPullError::Cancelled { cause: Some(observed), part: None })
                        if observed == runtime_cancellation_kind(cause)));
                assert_eq!(caller.checks, 2);
            });
        }
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            assert!(matches!(download_release_parts(&cx, &request,
                NetworkPartsOptions::default(), &mut NeverStopped).await,
                Err(NetworkPullError::Manifest(PullError::ManifestDigestMismatch { .. }))));
        });
        assert_eq!(fs::read(path).unwrap(), b"{}");
        assert!(!request.parts_dir.exists());
    }

    #[test]
    fn stalled_body_times_out_drops_the_attempt_and_rolls_back_without_refunding_bytes() {
        use std::sync::atomic::AtomicBool;
        struct DropSignal<'a>(&'a AtomicBool);
        impl Drop for DropSignal<'_> {
            fn drop(&mut self) { self.0.store(true, Ordering::SeqCst); }
        }
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        let (mut file, part, mut hasher) = attempt_fixture(b"ab", b"abcdef");
        let mut downloaded = 0;
        file.write_all(b"cd").unwrap(); hasher.update(b"cd");
        charge_body_bytes(&mut downloaded, 2).unwrap();
        let dropped = AtomicBool::new(false);
        let guard = DropSignal(&dropped);
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            drive_attempt(&checks, 0, 0, Duration::from_millis(100), async move {
                let _guard = guard;
                std::future::pending::<Result<u64, NetworkPullError>>().await
            }).await
        });
        assert!(dropped.load(Ordering::SeqCst), "the timed-out attempt must be dropped before retry");
        assert!(matches!(result, Err(NetworkPullError::RequestTimeout { part: 0, mirror: 0 })));
        assert!(matches!(finish_attempt(0, 0, &part, 2, 5, &mut file, &hasher, result),
            Err(NetworkPullError::RequestTimeout { .. })));
        assert_eq!(file.metadata().unwrap().len(), 2);
        assert_eq!(file.stream_position().unwrap(), 2);
        assert_eq!(downloaded, 2, "timeout never refunds consumed network bytes");
        assert_eq!(next_range_end(0, 2, 6, 6, Some(4), downloaded).unwrap(), 3);
    }

    #[test]
    fn silent_attempt_observes_each_cancellation_kind_at_the_next_timer_check() {
        assert_eq!(CANCELLATION_CHECK_INTERVAL, Duration::from_millis(100));
        for cause in [CancelKind::User, CancelKind::Timeout, CancelKind::Deadline,
            CancelKind::PollQuota, CancelKind::CostBudget, CancelKind::FailFast,
            CancelKind::RaceLost, CancelKind::ParentCancelled, CancelKind::ResourceUnavailable,
            CancelKind::Shutdown, CancelKind::LinkedExit] {
            let (runtime, clock) = virtual_attempt_runtime();
            runtime.block_on(async {
                let cx = Cx::current().unwrap();
                assert_eq!(cx.now(), asupersync::types::Time::from_secs(17));
                let dropped = Cell::new(false);
                let mut task = Context::from_waker(Waker::noop());
                let mut caller = NeverStopped;
                let checks = PullCheckpoints::new(&cx, &mut caller);
                let mut attempt = std::pin::pin!(drive_attempt(&checks, 2, 1, Duration::from_secs(60), async {
                    let _guard = AttemptDrop(&dropped);
                    std::future::pending::<Result<u64, NetworkPullError>>().await
                }));
                assert!(attempt.as_mut().poll(&mut task).is_pending());
                cx.cancel_with(cause, None);
                clock.advance(50_000_000);
                assert!(attempt.as_mut().poll(&mut task).is_pending());
                assert!(!dropped.get(), "pending timer checks must retain the transfer");
                clock.advance(50_000_000);
                let result = match attempt.as_mut().poll(&mut task) {
                    Poll::Ready(result) => result,
                    Poll::Pending => panic!("silent cancellation must not wait for the 60 second deadline"),
                };
                assert!(matches!(result, Err(NetworkPullError::Cancelled { cause: Some(observed), part: Some(2) })
                    if observed == cause));
                assert!(dropped.get(), "cancellation must release the owned transfer before returning");
            });
        }
    }

    #[test]
    fn silent_cancellation_rolls_back_without_refunding_received_bytes() {
        let (runtime, clock) = virtual_attempt_runtime();
        let (mut file, part, mut hasher) = attempt_fixture(b"ab", b"abcdef");
        let mut downloaded = 0;
        let dropped = Cell::new(false);
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap();
            assert_eq!(cx.now(), asupersync::types::Time::from_secs(17));
            let mut task = Context::from_waker(Waker::noop());
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let mut attempt = std::pin::pin!(drive_attempt(&checks, 0, 0, Duration::from_secs(60), async {
                let _guard = AttemptDrop(&dropped);
                file.write_all(b"cd").unwrap(); hasher.update(b"cd");
                charge_body_bytes(&mut downloaded, 2).unwrap();
                std::future::pending::<Result<u64, NetworkPullError>>().await
            }));
            assert!(attempt.as_mut().poll(&mut task).is_pending());
            cx.cancel_with(CancelKind::User, None);
            clock.advance(100_000_000);
            match attempt.as_mut().poll(&mut task) {
                Poll::Ready(result) => result,
                Poll::Pending => panic!("cancelled transfer must finish on the cancellation timer"),
            }
        });
        assert!(dropped.get());
        assert!(matches!(finish_attempt(0, 0, &part, 2, 5, &mut file, &hasher, result),
            Err(NetworkPullError::Cancelled { cause: Some(CancelKind::User), part: Some(0) })));
        assert_eq!(file.metadata().unwrap().len(), 2);
        assert_eq!(file.stream_position().unwrap(), 2);
        assert_eq!(downloaded, 2, "cancellation never refunds consumed network bytes");
        assert_eq!(next_range_end(0, 2, 6, 6, Some(4), downloaded).unwrap(), 3);
    }

    #[test]
    fn caller_cancellation_stops_silent_attempts_and_rolls_back_every_cause() {
        for cause in CALLER_CAUSES {
            let (runtime, clock) = virtual_attempt_runtime();
            let (mut file, part, mut hasher) = attempt_fixture(b"ab", b"abcdef");
            let mut downloaded = 0;
            let dropped = Cell::new(false);
            let token = crate::hosted::CancellationToken::default();
            let mut caller = TokenControl(token.clone());
            let result = runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let checks = PullCheckpoints::new(&cx, &mut caller);
                let mut task = Context::from_waker(Waker::noop());
                let mut attempt = std::pin::pin!(drive_attempt(&checks, 0, 0, Duration::from_secs(60), async {
                    let _guard = AttemptDrop(&dropped);
                    file.write_all(b"cd").unwrap(); hasher.update(b"cd");
                    charge_body_bytes(&mut downloaded, 2).unwrap();
                    std::future::pending::<Result<u64, NetworkPullError>>().await
                }));
                assert!(attempt.as_mut().poll(&mut task).is_pending());
                token.cancel(cause);
                clock.advance(100_000_000);
                let Poll::Ready(result) = attempt.as_mut().poll(&mut task) else {
                    panic!("caller cancellation must interrupt a pending body at the next timer poll");
                };
                assert!(!cx.is_cancel_requested(), "a caller token must not cancel unrelated runtime work");
                result
            });
            assert!(dropped.get(), "release transfer borrow before rollback");
            assert!(matches!(finish_attempt(0, 0, &part, 2, 5, &mut file, &hasher, result),
                Err(NetworkPullError::Cancelled { cause: Some(observed), part: Some(0) })
                if observed == runtime_cancellation_kind(cause)));
            assert_eq!(file.metadata().unwrap().len(), 2);
            assert_eq!(file.stream_position().unwrap(), 2);
            assert_eq!(downloaded, 2, "cancelled traffic remains spent");
        }
    }

    #[test]
    fn caller_deadline_is_shared_across_windows_and_mirrors_and_does_not_renew() {
        struct Deadline<'a>(&'a Cx);
        impl DecodeStepControl for Deadline<'_> {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                (self.0.now() >= asupersync::types::Time::from_secs(18))
                    .then_some(DecodeCancellationKind::Deadline)
            }
        }
        let (runtime, clock) = virtual_attempt_runtime();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = Deadline(&cx);
            let checks = PullCheckpoints::new(&cx, &mut caller);
            assert_eq!(drive_attempt(&checks, 0, 0, Duration::from_secs(60), async {
                clock.advance(400_000_000); Ok(4_u64)
            }).await.unwrap(), 4);
            assert!(matches!(drive_attempt(&checks, 0, 0, Duration::from_secs(60), async {
                clock.advance(400_000_000);
                Err::<u64, _>(NetworkPullError::Response { part: 0, mirror: 0, detail: "retryable fixture" })
            }).await, Err(NetworkPullError::Response { .. })));

            let dropped = Cell::new(false);
            let mut task = Context::from_waker(Waker::noop());
            let mut retry = std::pin::pin!(drive_attempt(&checks, 0, 1, Duration::from_secs(60), async {
                let _guard = AttemptDrop(&dropped);
                std::future::pending::<Result<u64, NetworkPullError>>().await
            }));
            assert!(retry.as_mut().poll(&mut task).is_pending());
            clock.advance(200_000_000);
            assert!(matches!(retry.as_mut().poll(&mut task), Poll::Ready(Err(
                NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(0) }
            ))));
            assert!(dropped.get());
            assert!(matches!(drive_attempt(&checks, 1, 0, Duration::from_secs(60), async {
                panic!("a later part must not restart expired work");
                #[allow(unreachable_code)] Ok::<u64, NetworkPullError>(0)
            }).await, Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(1) })));
        });
    }

    #[test]
    fn caller_stop_latches_even_if_a_custom_control_later_clears_it() {
        struct OneStop(Option<DecodeCancellationKind>);
        impl DecodeStepControl for OneStop {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0.take() }
        }
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = OneStop(Some(DecodeCancellationKind::CostBudget));
            let checks = PullCheckpoints::new(&cx, &mut caller);
            for part in [None, Some(0), Some(1)] {
                assert!(matches!(checkpoint(&checks, part), Err(NetworkPullError::Cancelled {
                    cause: Some(CancelKind::CostBudget), part: observed,
                }) if observed == part));
            }
            assert!(!cx.is_cancel_requested());
        });
    }

    #[test]
    fn public_parts_acquisition_checks_every_caller_cause_before_manifest_io() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        let request = NetworkPartsRequest { manifest: ManifestSource::Local(PathBuf::new()),
            expected_release_manifest_sha256: String::new(), parts_dir: PathBuf::new() };
        for cause in CALLER_CAUSES {
            let token = crate::hosted::CancellationToken::default();
            token.cancel(cause);
            let mut caller = TokenControl(token);
            runtime.block_on(async {
                let cx = Cx::current().unwrap();
                assert!(matches!(download_release_parts(&cx, &request, NetworkPartsOptions::default(),
                    &mut caller).await, Err(NetworkPullError::Cancelled { cause: Some(observed), part: None })
                    if observed == runtime_cancellation_kind(cause)));
                assert!(!cx.is_cancel_requested());
            });
        }
    }

    #[test]
    fn cancellation_ticks_keep_one_transfer_and_never_renew_the_attempt_deadline() {
        let (runtime, clock) = virtual_attempt_runtime();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            assert_eq!(cx.now(), asupersync::types::Time::from_secs(17));
            let starts = Cell::new(0);
            let polls = Cell::new(0);
            let dropped = Cell::new(false);
            let mut task = Context::from_waker(Waker::noop());
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let mut attempt = std::pin::pin!(drive_attempt(&checks, 0, 0, Duration::from_millis(250), async {
                starts.set(starts.get() + 1);
                let _guard = AttemptDrop(&dropped);
                poll_fn(|_| {
                    polls.set(polls.get() + 1);
                    if polls.get() == 4 { Poll::Ready(Ok(4_u64)) } else { Poll::Pending }
                }).await
            }));
            assert!(attempt.as_mut().poll(&mut task).is_pending());
            for _ in 0..2 {
                clock.advance(100_000_000);
                assert!(attempt.as_mut().poll(&mut task).is_pending());
                assert_eq!(starts.get(), 1);
                assert!(!dropped.get(), "a timer tick must not drop or restart the transfer");
            }
            clock.advance(50_000_001);
            assert!(matches!(attempt.as_mut().poll(&mut task),
                Poll::Ready(Err(NetworkPullError::RequestTimeout { part: 0, mirror: 0 }))));
            assert_eq!(polls.get(), 3, "expired work must not receive a late completion poll");
            assert!(dropped.get());
        });
    }

    #[test]
    fn complete_attempt_preserves_the_result_and_transport_error() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            assert_eq!(drive_attempt(&checks, 2, 3, Duration::from_secs(60), async { Ok(17_u64) }).await.unwrap(), 17);
            let result = drive_attempt(&checks, 2, 3, Duration::from_secs(60), async {
                Err::<u64, _>(NetworkPullError::Response { part: 2, mirror: 3, detail: "invalid range" })
            }).await;
            assert!(matches!(result, Err(NetworkPullError::Response { part: 2, mirror: 3, .. })));
        });
    }

    #[test]
    fn an_expired_attempt_does_not_start_request_or_body_work() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let result = drive_attempt(&checks, 1, 2, Duration::ZERO, async {
                panic!("expired work must never be polled");
                #[allow(unreachable_code)] Ok::<u64, NetworkPullError>(0)
            }).await;
            assert!(matches!(result, Err(NetworkPullError::RequestTimeout { part: 1, mirror: 2 })));
        });
    }

    #[test]
    fn parent_cancellation_wins_over_a_ready_attempt_without_losing_its_kind() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        for cause in [CancelKind::User, CancelKind::Timeout, CancelKind::Deadline,
            CancelKind::PollQuota, CancelKind::CostBudget, CancelKind::FailFast,
            CancelKind::RaceLost, CancelKind::ParentCancelled, CancelKind::ResourceUnavailable,
            CancelKind::Shutdown, CancelKind::LinkedExit] {
            runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let mut caller = NeverStopped;
                let checks = PullCheckpoints::new(&cx, &mut caller);
                let result = drive_attempt(&checks, 2, 1, Duration::from_secs(60), async {
                    cx.cancel_with(cause, None);
                    Ok(4_u64)
                }).await;
                assert!(matches!(result, Err(NetworkPullError::Cancelled { cause: Some(observed), part: Some(2) })
                    if observed == cause));
            });
        }
    }

    #[test]
    fn exhausted_mirror_timeout_retains_its_typed_budget_outcome() {
        assert!(matches!(exhausted_mirrors(2, 4,
            Some(NetworkPullError::RequestTimeout { part: 2, mirror: 3 })),
            NetworkPullError::RequestTimeout { part: 2, mirror: 3 }));
        assert!(matches!(exhausted_mirrors(2, 4,
            Some(NetworkPullError::Response { part: 2, mirror: 3, detail: "invalid range" })),
            NetworkPullError::MirrorExhausted { part: 2, attempts: 4, .. }));
    }

    #[test]
    fn corrupt_complete_mirror_rolls_back_before_a_valid_mirror_succeeds() {
        let (mut file, part, prefix) = attempt_fixture(b"ab", b"abcdef");
        let mut downloaded = 0;
        let mut attempted = Vec::new();
        for (mirror, bytes) in [b"XXXX".as_slice(), b"cdef"].into_iter().enumerate() {
            attempted.push(mirror);
            let end = next_range_end(0, 2, part.bytes, part.bytes, Some(8), downloaded).unwrap();
            let mut hasher = prefix.clone();
            charge_body_bytes(&mut downloaded, bytes.len()).unwrap();
            file.write_all(bytes).unwrap(); hasher.update(bytes);
            match finish_attempt(0, mirror, &part, 2, end, &mut file, &hasher, Ok(bytes.len() as u64)) {
                Ok(received) => { assert_eq!(received, 4); break; }
                Err(NetworkPullError::Digest { .. }) => {
                    assert_eq!(mirror, 0);
                    assert_eq!(file.metadata().unwrap().len(), 2);
                    assert_eq!(file.stream_position().unwrap(), 2);
                    assert_eq!(downloaded, 4, "rollback never refunds transferred bytes");
                }
                Err(error) => panic!("unexpected failure: {error}"),
            }
        }
        assert_eq!(attempted, [0, 1]);
        assert_eq!(downloaded, 8);
        file.rewind().unwrap();
        let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"abcdef");
    }

    #[test]
    fn a_failed_attempt_shrinks_the_next_range_without_refunding_its_bytes() {
        let (mut file, part, prefix) = attempt_fixture(b"ab", b"abcdef");
        let mut downloaded = 0;
        let end = next_range_end(0, 2, part.bytes, 12, Some(5), downloaded).unwrap();
        assert_eq!(end, 5);
        let mut hasher = prefix.clone();
        charge_body_bytes(&mut downloaded, 3).unwrap();
        file.write_all(b"bad").unwrap(); hasher.update(b"bad");
        let failure = NetworkPullError::Body { part: 0, mirror: 0, detail: "interrupted".to_owned() };
        assert!(matches!(finish_attempt(0, 0, &part, 2, end, &mut file, &hasher, Err(failure)),
            Err(NetworkPullError::Body { .. })));
        assert_eq!(file.metadata().unwrap().len(), 2);
        let end = next_range_end(0, 2, part.bytes, 12, Some(5), downloaded).unwrap();
        assert_eq!(end, 3, "only two body bytes remain for the next mirror");
        let mut hasher = prefix;
        charge_body_bytes(&mut downloaded, 2).unwrap();
        file.write_all(b"cd").unwrap(); hasher.update(b"cd");
        assert_eq!(finish_attempt(0, 1, &part, 2, end, &mut file, &hasher, Ok(2)).unwrap(), 2);
        assert_eq!(file.metadata().unwrap().len(), 4, "a valid partial is retained for explicit resume");
        assert!(matches!(next_range_end(0, 4, part.bytes, 12, Some(5), downloaded),
            Err(NetworkPullError::DownloadBudgetExceeded {
                limit: 5, downloaded_bytes: 5, retained_bytes: 4, total_bytes: 12, part: 0,
            })));
    }

    #[test]
    fn corrupt_body_cannot_buy_another_attempt_with_an_exhausted_budget() {
        let (mut file, part, mut hasher) = attempt_fixture(b"ab", b"abcdef");
        let mut downloaded = 0;
        charge_body_bytes(&mut downloaded, 4).unwrap();
        file.write_all(b"bad!").unwrap(); hasher.update(b"bad!");
        assert!(matches!(finish_attempt(0, 0, &part, 2, 5, &mut file, &hasher, Ok(4)),
            Err(NetworkPullError::Digest { .. })));
        assert!(matches!(next_range_end(0, 2, part.bytes, part.bytes, Some(4), downloaded),
            Err(NetworkPullError::DownloadBudgetExceeded { downloaded_bytes: 4, retained_bytes: 2, .. })));
        assert_eq!(file.metadata().unwrap().len(), 2);
    }

    #[test]
    fn short_overlong_cancelled_and_storage_failed_attempts_restore_the_prefix() {
        for kind in 0..4 {
            let (mut file, part, mut hasher) = attempt_fixture(b"ab", b"abcdef");
            let bytes = if kind == 1 { b"cdefEXTRA".as_slice() } else { b"cd".as_slice() };
            let mut downloaded = 0;
            charge_body_bytes(&mut downloaded, bytes.len()).unwrap();
            file.write_all(bytes).unwrap(); hasher.update(bytes);
            let result = match kind {
                0 | 1 => Ok(bytes.len() as u64),
                2 => Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(0) }),
                _ => Err(NetworkPullError::Staging { part: 0, operation: "write-range", detail: "full".to_owned() }),
            };
            let error = finish_attempt(0, 0, &part, 2, 5, &mut file, &hasher, result).unwrap_err();
            match kind {
                0 | 1 => assert!(matches!(error, NetworkPullError::Response { .. })),
                2 => assert!(matches!(error, NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), .. })),
                _ => assert!(matches!(error, NetworkPullError::Staging { operation: "write-range", .. })),
            }
            assert_eq!(file.metadata().unwrap().len(), 2);
            assert_eq!(file.stream_position().unwrap(), 2);
            assert_eq!(downloaded, bytes.len() as u64);
            file.rewind().unwrap();
            let mut prefix = Vec::new(); file.read_to_end(&mut prefix).unwrap();
            assert_eq!(prefix, b"ab");
        }
    }

    #[test]
    fn transfer_budget_and_range_arithmetic_refuse_overflow_and_empty_ranges() {
        assert_eq!(next_range_end(0, u64::MAX - 2, u64::MAX, u64::MAX, None, 0).unwrap(), u64::MAX - 1);
        assert_eq!(next_range_end(0, 5, 10, 10, Some(1), 0).unwrap(), 5);
        for (start, total) in [(0, 0), (10, 10), (11, 10)] {
            assert!(matches!(next_range_end(0, start, total, total, None, 0), Err(NetworkPullError::InvalidOptions(_))));
        }
        for downloaded in [4, 5, u64::MAX] {
            assert!(matches!(next_range_end(0, 2, 6, 6, Some(4), downloaded),
                Err(NetworkPullError::DownloadBudgetExceeded { .. })));
        }
        let mut downloaded = u64::MAX;
        assert!(charge_body_bytes(&mut downloaded, 1).is_err());
        assert_eq!(downloaded, u64::MAX);
    }

    #[test]
    fn large_release_parts_use_bounded_contiguous_windows_without_gaps() {
        let total = 1_957_046_720_u64;
        let mut start = 0;
        let mut windows = 0;
        while start < total {
            let end = next_range_end(0, start, total, total, None, start).unwrap();
            assert!(end >= start && end < total);
            assert!(end - start + 1 <= 8 * 1024 * 1024);
            start = end + 1;
            windows += 1;
        }
        assert_eq!(start, total);
        assert_eq!(windows, 234);
        assert_eq!(next_range_end(0, 0, total, total, Some(3), 0).unwrap(), 2);
        assert!(matches!(next_range_end(0, MAX_RANGE_BYTES, total, total,
            Some(MAX_RANGE_BYTES), MAX_RANGE_BYTES),
            Err(NetworkPullError::DownloadBudgetExceeded {
                downloaded_bytes: MAX_RANGE_BYTES, retained_bytes: MAX_RANGE_BYTES, ..
            })));
    }

    #[test]
    fn separate_windows_can_complete_after_more_than_one_request_timeout() {
        let (runtime, clock) = virtual_attempt_runtime();
        let (mut file, part, mut prefix) = attempt_fixture(b"ab", b"abcdefgh");
        let mut downloaded = 0;
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            assert_eq!(cx.now(), asupersync::types::Time::from_secs(17));
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            for (index, bytes) in [b"cd", b"ef", b"gh"].into_iter().enumerate() {
                let start = 2 + index as u64 * 2;
                let mut hasher = prefix.clone();
                let result = drive_attempt(&checks, 0, 0, Duration::from_secs(1), async {
                    // Each bounded response is healthy, even though the complete
                    // transfer lasts longer than the per-request timeout.
                    clock.advance(750_000_000);
                    file.write_all(bytes).unwrap();
                    hasher.update(bytes);
                    charge_body_bytes(&mut downloaded, bytes.len()).unwrap();
                    Ok(2)
                }).await;
                assert_eq!(finish_attempt(0, 0, &part, start, start + 1,
                    &mut file, &hasher, result).unwrap(), 2);
                file.sync_all().unwrap();
                prefix = hasher;
            }
            assert!(cx.now() > asupersync::types::Time::from_secs(19));
        });
        assert_eq!(downloaded, 6);
        assert_eq!(hex_lower(&prefix.finalize()), part.sha256);
        file.rewind().unwrap();
        let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"abcdefgh");
    }

    #[test]
    fn window_transport_failure_retains_completed_progress_and_spent_bytes() {
        let (mut file, part, mut prefix) = attempt_fixture(b"ab", b"abcdefgh");
        let mut downloaded = 0;
        file.write_all(b"cd").unwrap(); prefix.update(b"cd");
        charge_body_bytes(&mut downloaded, 2).unwrap();
        assert_eq!(finish_attempt(0, 0, &part, 2, 3,
            &mut file, &prefix, Ok(2)).unwrap(), 2);
        file.sync_all().unwrap();
        let mut failed = prefix.clone();
        file.write_all(b"e").unwrap(); failed.update(b"e");
        charge_body_bytes(&mut downloaded, 1).unwrap();
        assert!(matches!(finish_attempt(0, 0, &part, 4, 7, &mut file, &failed,
            Err(NetworkPullError::RequestTimeout { part: 0, mirror: 0 })),
            Err(NetworkPullError::RequestTimeout { .. })));
        assert_eq!(file.metadata().unwrap().len(), 4);
        assert_eq!(file.stream_position().unwrap(), 4);
        assert_eq!(downloaded, 3);
        let end = next_range_end(0, 4, part.bytes, part.bytes, Some(7), downloaded).unwrap();
        let mut next = prefix;
        file.write_all(b"efgh").unwrap(); next.update(b"efgh");
        charge_body_bytes(&mut downloaded, 4).unwrap();
        assert_eq!(finish_attempt(0, 1, &part, 4, end,
            &mut file, &next, Ok(4)).unwrap(), 4);
        assert_eq!(downloaded, 7, "fallback includes the discarded timeout bytes");
        file.rewind().unwrap();
        let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"abcdefgh");
    }

    #[test]
    fn final_digest_failure_discards_all_new_windows_before_mirror_recovery() {
        let (mut file, part, prefix) = attempt_fixture(b"ab", b"abcdefgh");
        let mut hasher = prefix.clone();
        let mut downloaded = 0;
        for (start, bytes) in [(2, b"XX"), (4, b"ef")] {
            file.write_all(bytes).unwrap(); hasher.update(bytes);
            charge_body_bytes(&mut downloaded, 2).unwrap();
            assert_eq!(finish_attempt(0, 0, &part, start, start + 1,
                &mut file, &hasher, Ok(2)).unwrap(), 2);
            file.sync_all().unwrap();
        }
        file.write_all(b"gh").unwrap(); hasher.update(b"gh");
        charge_body_bytes(&mut downloaded, 2).unwrap();
        assert!(matches!(finish_attempt(0, 1, &part, 6, 7,
            &mut file, &hasher, Ok(2)), Err(NetworkPullError::Digest { .. })));
        restore_window_prefix(0, &mut file, 0, 2).unwrap();
        assert_eq!(file.metadata().unwrap().len(), 2);
        assert_eq!(file.stream_position().unwrap(), 2);
        assert_eq!(downloaded, 6);
        let mut repaired = prefix;
        file.write_all(b"cdefgh").unwrap(); repaired.update(b"cdefgh");
        charge_body_bytes(&mut downloaded, 6).unwrap();
        assert_eq!(finish_attempt(0, 1, &part, 2, 7,
            &mut file, &repaired, Ok(6)).unwrap(), 6);
        assert_eq!(downloaded, 12, "corrupt windows never refund their network cost");
        file.rewind().unwrap();
        let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"abcdefgh");
    }

    #[test]
    fn cached_part_verification_checks_cancellation_before_open_and_between_reads() {
        let path = attempt_path();
        let bytes = vec![b'x'; COPY_BUFFER_BYTES + 1];
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: bytes.len() as u64,
            sha256: hex_lower(&Sha256::digest(&bytes)), mirrors: Vec::new() };
        let cancelled = || NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(0) };
        assert!(matches!(verify_final(0, &part, &path, || Err(cancelled())),
            Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), .. })));
        let mut file = OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        file.write_all(&bytes).unwrap(); file.sync_all().unwrap(); drop(file);
        let mut checks = 0;
        assert!(matches!(verify_final(0, &part, &path, || {
            checks += 1;
            if checks == 3 { Err(cancelled()) } else { Ok(()) }
        }), Err(NetworkPullError::Cancelled { .. })));
        assert_eq!(checks, 3, "cancellation is observed before hashing the second block");
        assert!(verify_final(0, &part, &path, || Ok(())).is_ok());
    }

    #[test]
    fn custom_mirror_redirects_keep_the_original_host_without_granting_github_authority() {
        let policy = MirrorRedirectPolicy::new("https://mirror.example/releases/download/v1/part00").unwrap();
        for target in [
            "https://mirror.example/download?sig=unchanged",
            "https://MIRROR.EXAMPLE/signed/part00",
            "https://mirror.example",
        ] {
            assert_eq!(policy.with_authorized_target(target, |url| url).unwrap(), target);
        }
        for target in [
            "https://other-mirror.example/part00",
            "https://child.mirror.example/part00",
            "https://mirror.example.attacker.invalid/part00",
            "https://github.com/owner/repo/releases/download/v1/part00",
            "https://release-assets.githubusercontent.com/part00",
        ] {
            assert!(policy.with_authorized_target(target, |_| {
                panic!("an unapproved redirect must not construct transport work");
            }).is_err());
        }
    }

    #[test]
    fn github_release_redirects_match_exact_hosts_and_remain_bound_across_hops() {
        let policy = MirrorRedirectPolicy::new("https://GitHub.com/owner/repo/releases/download/v1/part00").unwrap();
        let mut contacted = Vec::new();
        for target in [
            "https://github.com/owner/renamed/releases/download/v1/part00",
            "https://release-assets.githubusercontent.com/signed/part00?sig=one",
            "https://OBJECTS.GITHUBUSERCONTENT.COM/signed/part00?sig=two",
            "https://github-releases.githubusercontent.com/signed/part00?sig=three",
        ] {
            policy.with_authorized_target(target, |url| contacted.push(url.to_owned())).unwrap();
        }
        assert_eq!(contacted.len(), 4);
        for target in [
            "https://release-assets.githubusercontent.com.attacker.invalid/part00",
            "https://child.release-assets.githubusercontent.com/part00",
            "https://attacker-release-assets.githubusercontent.com/part00",
            "https://github.com.attacker.invalid/part00",
            "https://attacker.invalid/release-assets.githubusercontent.com/part00",
            "https://attacker.invalid/part00?next=https://github.com",
            "https://storage.blob.core.windows.net/part00",
            "https://bucket.s3.amazonaws.com/part00",
        ] {
            assert!(policy.with_authorized_target(target, |url| contacted.push(url.to_owned())).is_err());
        }
        assert_eq!(contacted.len(), 4, "an allowed CDN hop cannot broaden the original policy");

        // A custom mirror directly naming one asset host gains only that host,
        // not the github.com mirror's explicit set of cross-host permissions.
        let asset = MirrorRedirectPolicy::new("https://objects.githubusercontent.com/part00").unwrap();
        assert!(asset.with_authorized_target("https://release-assets.githubusercontent.com/part00", |_| {
            panic!("a redirected or independently named CDN cannot expand authority");
        }).is_err());
    }

    #[test]
    fn malformed_initial_and_redirect_targets_are_refused_before_transport() {
        let policy = MirrorRedirectPolicy::new("https://github.com/owner/repo/releases/download/v1/part00").unwrap();
        let attempts = Cell::new(0);
        for target in [
            "", "http://github.com/part00", "ftp://github.com/part00",
            "HTTPS://github.com/part00", "//github.com/part00", "/part00",
            "https://", "https:///part00",
            "https://user@github.com/part00", "https://user:secret@github.com/part00",
            "https://github.com@attacker.invalid/part00",
            "https://github.com:443/part00", "https://github.com:0443/part00",
            "https://github.com:0/part00", "https://github.com:65536/part00",
            "https://[::1]/part00", "https://github.com%2Eattacker.invalid/part00",
            "https://github.com%2f@attacker.invalid/part00",
            "https://github.com\\@attacker.invalid/part00",
            "https://github.com/part00\\next", "https://github.com/part00#fragment",
            "https://github.com /part00", "https://github.com/part 00",
            "https://github.com/part00?sig=one\r\nHost:attacker.invalid",
            "https://github.com/part00?sig=one\t", "https://github.com/part00?sig=one\x7f",
            "https://gıthub.com/part00", "https://github..com/part00",
            "https://github.com./part00", "https://-github.com/part00",
            "https://github-.com/part00",
        ] {
            assert!(MirrorRedirectPolicy::new(target).is_err(), "initial target: {target:?}");
            assert!(policy.with_authorized_target(target, |_| attempts.set(attempts.get() + 1)).is_err(),
                "redirect target: {target:?}");
        }
        assert_eq!(attempts.get(), 0, "invalid Location must be refused before invoking transport");
    }

    #[test]
    fn signed_redirect_paths_and_queries_are_forwarded_without_normalization() {
        let policy = MirrorRedirectPolicy::new("https://github.com/owner/repo/releases/download/v1/part00").unwrap();
        let target = concat!(
            "https://release-assets.githubusercontent.com/github-production-release-asset/123/part%2F00",
            "?sp=r&sv=2018-11-09&sig=a%2Fb+%3D&jwt=header.payload.signature",
            "&response-content-disposition=attachment%3B%20filename%3Dpart00",
            "&redirect_uri=https%3A%2F%2Fgithub.com%2Fasset&literal=one@two:three%23four",
        );
        let mut observed = String::new();
        policy.with_authorized_target(target, |url| observed.push_str(url)).unwrap();
        assert_eq!(observed, target);
        let parsed = ParsedUrl::parse(&observed).unwrap();
        assert_eq!(parsed.scheme, Scheme::Https);
        assert_eq!(parsed.port, 443);
        assert_eq!(parsed.host, "release-assets.githubusercontent.com");
        assert_eq!(parsed.path, target.strip_prefix("https://release-assets.githubusercontent.com").unwrap());
    }

    #[test]
    fn oversized_redirects_and_hostnames_are_rejected_before_request_allocation() {
        let policy = MirrorRedirectPolicy::new("https://github.com/owner/repo/releases/download/v1/part00").unwrap();
        let prefix = "https://release-assets.githubusercontent.com/part00?sig=";
        let exact = format!("{prefix}{}", "a".repeat(MAX_DOWNLOAD_URL_BYTES - prefix.len()));
        assert_eq!(policy.with_authorized_target(&exact, str::len).unwrap(), MAX_DOWNLOAD_URL_BYTES);
        let oversized = format!("{exact}a");
        let attempts = Cell::new(0);
        assert!(policy.with_authorized_target(&oversized, |_| attempts.set(1)).is_err());
        let long_label = format!("https://{}.example/part00", "a".repeat(64));
        assert!(MirrorRedirectPolicy::new(&long_label).is_err());
        let long_host = format!("https://{0}.{0}.{0}.{0}/part00", "a".repeat(63));
        assert!(MirrorRedirectPolicy::new(&long_host).is_err());
        assert_eq!(attempts.get(), 0);
    }

    #[test]
    fn range_response_requires_exact_206_identity_length_and_total() {
        let headers = vec![
            ("Content-Range".to_owned(), "bytes 10-19/100".to_owned()),
            ("Content-Length".to_owned(), "10".to_owned()),
            ("Content-Encoding".to_owned(), "identity".to_owned()),
        ];
        assert!(validate_response_head(0, 0, 206, &headers, 10, 19, 100).is_ok());
        assert!(validate_response_head(0, 0, 200, &headers, 10, 19, 100).is_err());
        let mut wrong = headers.clone(); wrong[0].1 = "bytes 11-20/100".to_owned();
        assert!(validate_response_head(0, 0, 206, &wrong, 10, 19, 100).is_err());
        let mut encoded = headers.clone(); encoded[2].1 = "gzip".to_owned();
        assert!(validate_response_head(0, 0, 206, &encoded, 10, 19, 100).is_err());
        let mut short = headers.clone(); short[1].1 = "9".to_owned();
        assert!(validate_response_head(0, 0, 206, &short, 10, 19, 100).is_err());
    }

    #[test]
    fn range_ignoring_response_requires_exact_full_length_and_unambiguous_identity() {
        let headers = vec![("Content-Length".to_owned(), "100".to_owned())];
        for start in [0, 10] {
            assert_eq!(validate_response_head(0, 0, 200, &headers, start, 19, 100).unwrap(),
                ResponseExtent::CompletePart);
        }
        for extra in [("Content-Encoding", "gzip"), ("Transfer-Encoding", "chunked"),
            ("Content-Range", "bytes 0-99/100"), ("content-length", "100")]
        {
            let mut hostile = headers.clone();
            hostile.push((extra.0.to_owned(), extra.1.to_owned()));
            assert!(validate_response_head(0, 0, 200, &hostile, 0, 19, 100).is_err());
        }
        for length in ["19", "20", "101", "18446744073709551616"] {
            assert!(validate_response_head(0, 0, 200,
                &[("Content-Length".to_owned(), length.to_owned())], 0, 19, 100).is_err());
        }
        for (start, end, total) in [(0, 0, 0), (20, 19, 100), (0, 100, 100), (0, u64::MAX, u64::MAX)] {
            assert!(validate_response_head(0, 0, 200, &headers, start, end, total).is_err());
        }
        for status in [204, 304, 416, 500] {
            assert!(validate_response_head(0, 0, status, &headers, 0, 19, 100).is_err());
        }
    }

    #[test]
    fn complete_part_admission_prices_all_remaining_bytes_and_requires_a_part_boundary() {
        let total = 1_957_046_720;
        let range = TransferRange { start: 0, end: MAX_RANGE_BYTES - 1,
            part_bytes: total, artifact_offset: 0, artifact_bytes: total };
        let accepted = admit_response(0, range, ResponseExtent::CompletePart, Some(total + 7), 7)
            .unwrap().unwrap();
        assert_eq!(accepted, ResponseRange { end: total - 1, bytes: total });
        assert!(matches!(admit_response(0, range, ResponseExtent::CompletePart, Some(total + 7), 8),
            Err(NetworkPullError::DownloadBudgetExceeded { downloaded_bytes: 8, retained_bytes: 0, .. })));

        let range = TransferRange { start: 2, end: 3, part_bytes: 4,
            artifact_offset: 3, artifact_bytes: 12 };
        assert_eq!(admit_response(1, range, ResponseExtent::CompletePart, Some(9), 5).unwrap(), None);
        assert!(matches!(admit_response(1, range, ResponseExtent::CompletePart, Some(8), 5),
            Err(NetworkPullError::DownloadBudgetExceeded {
                limit: 8, downloaded_bytes: 5, retained_bytes: 5, total_bytes: 12, part: 1,
            })));
        assert_eq!(admit_response(1, range, ResponseExtent::RequestedRange, Some(7), 5).unwrap(),
            Some(ResponseRange { end: 3, bytes: 2 }), "a later range-capable mirror can still fit");
        let error = NetworkPullError::DownloadBudgetExceeded {
            limit: 8, downloaded_bytes: 5, retained_bytes: 5, total_bytes: 12, part: 1,
        };
        assert!(matches!(exhausted_mirrors(1, 2, Some(error)),
            NetworkPullError::DownloadBudgetExceeded { limit: 8, .. }));
    }

    pub(super) struct InterruptedBody {
        chunk: Option<&'static [u8]>,
        failed: bool,
    }

    impl InterruptedBody {
        pub(super) fn new(chunk: &'static [u8]) -> Self { Self { chunk: Some(chunk), failed: false } }
    }

    impl Body for InterruptedBody {
        type Data = asupersync::bytes::BytesCursor;
        type Error = asupersync::http::h1::HttpError;

        fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>)
            -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>>
        {
            if let Some(bytes) = self.chunk.take() {
                Poll::Ready(Some(Ok(Frame::Data(asupersync::bytes::BytesCursor::new(
                    asupersync::bytes::Bytes::from_static(bytes),
                )))))
            } else if !self.failed {
                self.failed = true;
                Poll::Ready(Some(Err(asupersync::http::h1::HttpError::Io(
                    std::io::Error::from(std::io::ErrorKind::ConnectionReset),
                ))))
            } else { Poll::Ready(None) }
        }
    }

    #[test]
    fn interrupted_part_retries_the_exact_window_after_rollback_without_refunding_bytes() {
        let (runtime, clock) = virtual_attempt_runtime();
        let (mut file, part, prefix) = attempt_fixture(b"ab", b"abcdef");
        let mut downloaded = 0;
        let mut retries = PartRetries::new(2);
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let mut first_hash = prefix.clone();
            let result = read_response_body(&checks, 0, 0, 4, InterruptedBody::new(b"cd"),
                &mut file, &mut first_hash, &mut downloaded, |error| http_body_error(0, 0, error))
                .await.map(|()| 4);
            let error = finish_attempt(0, 0, &part, 2, 5, &mut file, &first_hash, result).unwrap_err();
            assert!(matches!(error, NetworkPullError::Transport {
                part: 0, mirror: 0, kind: std::io::ErrorKind::ConnectionReset,
            }));
            assert_eq!(file.metadata().unwrap().len(), 2);
            assert_eq!(file.stream_position().unwrap(), 2);
            assert_eq!(downloaded, 2);
            let delay = retries.next_delay(&error).expect("typed reset admits a bounded retry");
            let end = next_range_end(0, 2, part.bytes, part.bytes, Some(6), downloaded).unwrap();
            assert_eq!(end, 5, "retry is repriced after the discarded traffic");
            let mut task = Context::from_waker(Waker::noop());
            {
                let mut wait = std::pin::pin!(wait_for_retry(&checks, 0, delay));
                assert!(wait.as_mut().poll(&mut task).is_pending());
                clock.advance(1_000_000_000);
                assert!(matches!(wait.as_mut().poll(&mut task), Poll::Ready(Ok(()))));
            }
            let mut second_hash = prefix;
            let body = asupersync::http::Full::new(asupersync::bytes::BytesCursor::new(
                asupersync::bytes::Bytes::from_static(b"cdef"),
            ));
            let result = read_response_body(&checks, 0, 0, 4, body,
                &mut file, &mut second_hash, &mut downloaded, |never| match never {})
                .await.map(|()| 4);
            assert_eq!(finish_attempt(0, 0, &part, 2, end,
                &mut file, &second_hash, result).unwrap(), 4);
        });
        assert_eq!(downloaded, 6, "both discarded and successful body bytes stay charged");
        file.rewind().unwrap();
        let mut actual = Vec::new(); file.read_to_end(&mut actual).unwrap();
        assert_eq!(actual, b"abcdef");
        verify_part_bytes(0, &part, &mut file, &mut || Ok(())).unwrap();
    }

    struct ChunkBody<'a> {
        chunks: std::vec::IntoIter<&'static [u8]>,
        stall_after_chunks: bool,
        dropped: Option<&'a Cell<bool>>,
    }

    impl Drop for ChunkBody<'_> {
        fn drop(&mut self) {
            if let Some(dropped) = self.dropped { dropped.set(true); }
        }
    }

    impl Body for ChunkBody<'_> {
        type Data = asupersync::bytes::BytesCursor;
        type Error = std::convert::Infallible;

        fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>)
            -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>>
        {
            match self.chunks.next() {
                Some(bytes) => Poll::Ready(Some(Ok(Frame::Data(asupersync::bytes::BytesCursor::new(
                    asupersync::bytes::Bytes::from_static(bytes),
                ))))),
                None if self.stall_after_chunks => Poll::Pending,
                None => Poll::Ready(None),
            }
        }
    }

    #[test]
    fn whole_response_larger_than_one_range_streams_chunks_and_checks_the_part_digest() {
        static CHUNK: [u8; 64 * 1024] = [b'x'; 64 * 1024];
        let chunks: Vec<&'static [u8]> = vec![CHUNK.as_slice(); 129];
        let bytes = CHUNK.len() as u64 * chunks.len() as u64;
        assert!(bytes > MAX_RANGE_BYTES);
        let mut expected = Sha256::new();
        for chunk in &chunks { expected.update(chunk); }
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes,
            sha256: hex_lower(&expected.finalize()), mirrors: Vec::new() };
        let (mut file, _, mut hasher) = attempt_fixture(b"", b"");
        let mut downloaded = 0;
        let response = admit_response(0, TransferRange { start: 0, end: MAX_RANGE_BYTES - 1,
            part_bytes: bytes, artifact_offset: 0, artifact_bytes: bytes },
            ResponseExtent::CompletePart, Some(bytes), 0).unwrap().unwrap();
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let body = ChunkBody { chunks: chunks.into_iter(), stall_after_chunks: false, dropped: None };
            read_response_body(&checks, 0, 0, response.bytes, body,
                &mut file, &mut hasher, &mut downloaded, |never| match never {}).await.map(|()| response.bytes)
        });
        assert_eq!(finish_attempt(0, 0, &part, 0, response.end,
            &mut file, &hasher, result).unwrap(), bytes);
        assert_eq!(file.metadata().unwrap().len(), bytes);
        assert_eq!(downloaded, bytes);
        verify_part_bytes(0, &part, &mut file, &mut || Ok(())).unwrap();
    }

    #[test]
    fn short_overlong_and_wrong_full_bodies_roll_back_without_refunding_traffic() {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        for bytes in [b"abc".as_slice(), b"abcdef!", b"abcdeX"] {
            let (mut file, part, mut hasher) = attempt_fixture(b"", b"abcdef");
            let mut downloaded = 0;
            let result = runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let mut caller = NeverStopped;
                let checks = PullCheckpoints::new(&cx, &mut caller);
                let body = ChunkBody { chunks: vec![bytes].into_iter(),
                    stall_after_chunks: false, dropped: None };
                read_response_body(&checks, 0, 0, 6, body,
                    &mut file, &mut hasher, &mut downloaded, |never| match never {}).await.map(|()| 6)
            });
            let error = finish_attempt(0, 0, &part, 0, 5, &mut file, &hasher, result).unwrap_err();
            if bytes.len() == 6 { assert!(matches!(error, NetworkPullError::Digest { .. })); }
            else { assert!(matches!(error, NetworkPullError::Response { .. })); }
            assert_eq!(file.metadata().unwrap().len(), 0);
            assert_eq!(file.stream_position().unwrap(), 0);
            assert_eq!(downloaded, bytes.len() as u64);
            assert!(matches!(admit_response(0, TransferRange {
                start: 0, end: 1, part_bytes: 6, artifact_offset: 0, artifact_bytes: 6,
            }, ResponseExtent::CompletePart, Some(6), downloaded),
                Err(NetworkPullError::DownloadBudgetExceeded { .. })));
        }
    }

    #[test]
    fn full_body_keeps_one_deadline_and_drops_before_timeout_or_cancellation_rollback() {
        for cause in std::iter::once(None).chain(CALLER_CAUSES.into_iter().map(Some)) {
            let (runtime, clock) = virtual_attempt_runtime();
            let (mut file, part, mut hasher) = attempt_fixture(b"", b"abcdef");
            let mut downloaded = 0;
            let dropped = Cell::new(false);
            let result = runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let token = crate::hosted::CancellationToken::default();
                let mut caller = TokenControl(token.clone());
                let checks = PullCheckpoints::new(&cx, &mut caller);
                let body = ChunkBody { chunks: vec![b"ab".as_slice()].into_iter(),
                    stall_after_chunks: true, dropped: Some(&dropped) };
                let mut task = Context::from_waker(Waker::noop());
                let mut attempt = std::pin::pin!(drive_attempt(&checks, 0, 0, Duration::from_millis(250),
                    read_response_body(&checks, 0, 0, 6, body,
                        &mut file, &mut hasher, &mut downloaded, |never| match never {})));
                assert!(attempt.as_mut().poll(&mut task).is_pending());
                assert!(!dropped.get());
                if let Some(cause) = cause { token.cancel(cause); }
                clock.advance(if cause.is_some() { 100_000_000 } else { 250_000_001 });
                match attempt.as_mut().poll(&mut task) {
                    Poll::Ready(result) => result.map(|()| 6),
                    Poll::Pending => panic!("full response must retain its one deadline and cancellation timer"),
                }
            });
            assert!(dropped.get(), "the transfer must physically drop before file rollback");
            let error = finish_attempt(0, 0, &part, 0, 5, &mut file, &hasher, result).unwrap_err();
            match cause {
                Some(cause) => assert!(matches!(error, NetworkPullError::Cancelled { cause: Some(actual), .. }
                    if actual == runtime_cancellation_kind(cause))),
                None => assert!(matches!(error, NetworkPullError::RequestTimeout { .. })),
            }
            assert_eq!(downloaded, 2);
            assert_eq!(file.metadata().unwrap().len(), 0);
        }
    }

    #[test]
    fn ready_full_body_yields_to_the_original_timeout_and_every_caller_cancellation() {
        for cause in std::iter::once(None).chain(CALLER_CAUSES.into_iter().map(Some)) {
            let (runtime, clock) = virtual_attempt_runtime();
            let (mut file, part, mut hasher) = attempt_fixture(b"", b"abcdef");
            let mut downloaded = 0;
            let dropped = Cell::new(false);
            let result = runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let token = crate::hosted::CancellationToken::default();
                let mut caller = TokenControl(token.clone());
                let checks = PullCheckpoints::new(&cx, &mut caller);
                // Every frame, including the terminal None, is immediately
                // ready. The consumer itself must yield after bounded work.
                let body = ChunkBody { chunks: vec![b"ab".as_slice(), b"cd", b"ef"].into_iter(),
                    stall_after_chunks: false, dropped: Some(&dropped) };
                let mut task = Context::from_waker(Waker::noop());
                let mut attempt = std::pin::pin!(drive_attempt(&checks, 0, 0, Duration::from_millis(250),
                    read_response_body(&checks, 0, 0, 6, body,
                        &mut file, &mut hasher, &mut downloaded, |never| match never {})));
                assert!(attempt.as_mut().poll(&mut task).is_pending(),
                    "one poll must not consume the whole immediately ready body");
                assert!(!dropped.get());
                if let Some(cause) = cause { token.cancel(cause); }
                clock.advance(if cause.is_some() { 100_000_000 } else { 250_000_001 });
                match attempt.as_mut().poll(&mut task) {
                    Poll::Ready(result) => result.map(|()| 6),
                    Poll::Pending => panic!("ready frames must not starve timeout or cancellation"),
                }
            });
            assert!(dropped.get(), "the body must drop before rollback");
            let error = finish_attempt(0, 0, &part, 0, 5, &mut file, &hasher, result).unwrap_err();
            match cause {
                Some(cause) => assert!(matches!(error, NetworkPullError::Cancelled { cause: Some(actual), .. }
                    if actual == runtime_cancellation_kind(cause))),
                None => assert!(matches!(error, NetworkPullError::RequestTimeout { .. })),
            }
            assert!(downloaded >= 2 && downloaded < 6,
                "consumed frames stay charged, but the full body must not drain");
            assert_eq!(file.metadata().unwrap().len(), 0);
        }
    }

    #[test]
    fn range_ignoring_mirror_defers_to_later_suffix_mirrors_and_restarts_at_most_once() {
        let mut resumed = ResumeMirrorPasses::new(2);
        resumed.begin_mirror().unwrap();
        resumed.require_full_body();
        resumed.begin_mirror().unwrap();
        assert!(!resumed.restart_after_pass(true), "a successful later suffix avoids quarantine");

        assert!(resumed.restart_after_pass(false));
        resumed.require_full_body();
        resumed.reject_digest();
        assert!(!resumed.restart_after_pass(false), "fresh recovery cannot recurse");

        let mut newly_downloaded = ResumeMirrorPasses::new(0);
        newly_downloaded.reject_digest();
        assert!(!newly_downloaded.restart_after_pass(false), "fresh corrupt bytes are not an old prefix");
        newly_downloaded.require_full_body();
        assert!(newly_downloaded.restart_after_pass(false),
            "a non-Range mirror can restart windows downloaded during this invocation");
        assert!(!newly_downloaded.restart_after_pass(false));
    }

    #[test]
    fn complete_part_restart_preserves_the_original_tail_before_streaming_from_zero() {
        let path = attempt_path();
        let final_path = path.with_extension("final");
        let mut file = open_partial(0, &path, false).unwrap();
        file.write_all(b"ab").unwrap();
        let mut prefix = Sha256::new();
        prefix.update(b"ab");
        let headers = vec![("Content-Length".to_owned(), "6".to_owned())];
        let extent = validate_response_head(0, 0, 200, &headers, 2, 3, 6).unwrap();
        assert_eq!(admit_response(0, TransferRange {
            start: 2, end: 3, part_bytes: 6, artifact_offset: 0, artifact_bytes: 6,
        }, extent, Some(6), 0).unwrap(), None);
        assert_eq!(fs::read(&path).unwrap(), b"ab");
        let source_id = hex_lower(&Sha256::digest(path.as_os_str().as_encoded_bytes()));
        let prefix_digest = hex_lower(&prefix.clone().finalize());
        let retained = path.with_file_name(format!("fnlp-rejected-resume-{source_id}-00-{prefix_digest}-00"));
        assert_eq!(restart_part_from_boundary(0, &mut file, (&path, &final_path),
            0, 2, 2, &prefix, || Ok(())).unwrap(), 0);
        assert_eq!(fs::read(&retained).unwrap(), b"ab");
        assert_eq!(file.metadata().unwrap().len(), 0);
        let response = admit_response(0, TransferRange {
            start: 0, end: 1, part_bytes: 6, artifact_offset: 0, artifact_bytes: 6,
        }, extent, Some(6), 0).unwrap().unwrap();
        let mut hasher = Sha256::new();
        let mut downloaded = 0;
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let body = ChunkBody { chunks: vec![b"ab".as_slice(), b"cd", b"ef"].into_iter(),
                stall_after_chunks: false, dropped: None };
            read_response_body(&checks, 0, 0, response.bytes, body,
                &mut file, &mut hasher, &mut downloaded, |never| match never {}).await.map(|()| response.bytes)
        });
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(), bytes: 6,
            sha256: hex_lower(&Sha256::digest(b"abcdef")), mirrors: Vec::new() };
        assert_eq!(finish_attempt(0, 0, &part, 0, response.end, &mut file, &hasher, result).unwrap(), 6);
        assert_eq!(fs::read(&path).unwrap(), b"abcdef");
        assert_eq!(fs::read(retained).unwrap(), b"ab");
        assert_eq!(downloaded, 6);
        assert!(!final_path.exists(), "only the separate verified publication path can publish");
    }

    #[test]
    fn range_parser_is_canonical_and_overflow_safe() {
        assert_eq!(parse_content_range("bytes 0-9/10"), Some((0, 9, 10)));
        assert_eq!(parse_content_range("bytes 10-19/100"), Some((10, 19, 100)));
        for invalid in ["bytes 01-9/10", "bytes 9-1/10", "bytes 0-10/10",
            "bytes */10", "bytes 0-1/*", "bytes 0-1/01", "Bytes 0-1/2",
            "bytes 0-18446744073709551616/18446744073709551617"] {
            assert_eq!(parse_content_range(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn duplicate_authority_headers_are_refused() {
        let headers = vec![
            ("Content-Range".to_owned(), "bytes 0-0/1".to_owned()),
            ("content-range".to_owned(), "bytes 0-0/1".to_owned()),
            ("Content-Length".to_owned(), "1".to_owned()),
        ];
        assert!(validate_response_head(0, 0, 206, &headers, 0, 0, 1).is_err());
    }


    #[test]
    fn rejected_resumed_prefix_is_quarantined_before_a_fresh_part_retry() {
        let path = attempt_path();
        let mut file = open_partial(0, &path, true).unwrap();
        file.write_all(b"aX").unwrap();
        let mut prefix = Sha256::new(); prefix.update(b"aX");
        let part = ReleasePart { id: 0, name: "fixture.part00".to_owned(),
            bytes: 6, sha256: hex_lower(&Sha256::digest(b"abcdef")), mirrors: Vec::new() };
        let mut downloaded = 0;
        let mut bad = prefix.clone();
        file.write_all(b"cdef").unwrap(); bad.update(b"cdef");
        charge_body_bytes(&mut downloaded, 4).unwrap();
        assert!(matches!(finish_attempt(0, 0, &part, 2, 5, &mut file, &bad, Ok(4)),
            Err(NetworkPullError::Digest { .. })));
        let retained = quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 2,
            &prefix, || Ok(())).unwrap();
        assert_eq!(fs::read(retained).unwrap(), b"aX");
        assert_eq!(fs::read(&path).unwrap(), b"");
        assert_eq!(file.stream_position().unwrap(), 0);
        let end = next_range_end(0, 0, part.bytes, part.bytes, Some(10), downloaded).unwrap();
        let mut fresh = Sha256::new();
        file.write_all(b"abcdef").unwrap(); fresh.update(b"abcdef");
        charge_body_bytes(&mut downloaded, 6).unwrap();
        assert_eq!(finish_attempt(0, 0, &part, 0, end, &mut file, &fresh, Ok(6)).unwrap(), 6);
        assert_eq!(fs::read(path).unwrap(), b"abcdef");
        assert_eq!(downloaded, 10, "the rejected suffix remains charged");
    }

    #[test]
    fn complete_rejected_partial_is_retained_and_a_zero_budget_cannot_fetch_again() {
        let path = attempt_path();
        let mut file = open_partial(0, &path, true).unwrap();
        file.write_all(b"wrong!").unwrap();
        let mut prefix = Sha256::new(); prefix.update(b"wrong!");
        let retained = quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 6,
            &prefix, || Ok(())).unwrap();
        assert_eq!(fs::read(retained).unwrap(), b"wrong!");
        assert_eq!(file.metadata().unwrap().len(), 0);
        assert!(matches!(next_range_end(0, 0, 6, 6, Some(0), 0),
            Err(NetworkPullError::DownloadBudgetExceeded {
                limit: 0, downloaded_bytes: 0, retained_bytes: 0, total_bytes: 6, part: 0,
            })));
        assert!(matches!(next_range_end(0, 0, 6, 6, Some(4), 4),
            Err(NetworkPullError::DownloadBudgetExceeded { downloaded_bytes: 4, .. })));
    }

    #[test]
    fn every_quarantine_cancellation_boundary_keeps_the_original_prefix() {
        let bytes = vec![b'X'; COPY_BUFFER_BYTES + 1];
        for stop in 1..=7 {
            let path = attempt_path();
            let mut file = open_partial(0, &path, true).unwrap();
            file.write_all(&bytes).unwrap();
            let mut prefix = Sha256::new(); prefix.update(&bytes);
            let mut calls = 0;
            let result = quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, bytes.len() as u64,
                &prefix, || {
                    calls += 1;
                    if calls == stop {
                        Err(NetworkPullError::Cancelled { cause: Some(CancelKind::CostBudget), part: Some(0) })
                    } else { Ok(()) }
                });
            assert!(matches!(result, Err(NetworkPullError::Cancelled {
                cause: Some(CancelKind::CostBudget), part: Some(0),
            })), "boundary {stop}");
            assert_eq!(calls, stop);
            assert_eq!(fs::read(path).unwrap(), bytes, "boundary {stop} must not truncate");
        }
    }

    #[test]
    fn quarantine_refuses_a_changed_prefix_even_when_its_length_is_unchanged() {
        let path = attempt_path();
        let mut file = open_partial(0, &path, true).unwrap();
        file.write_all(b"new").unwrap();
        let mut original = Sha256::new(); original.update(b"old");
        assert!(matches!(quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 3,
            &original, || Ok(())),
            Err(NetworkPullError::Staging { operation: "verify-resume-quarantine", .. })));
        assert_eq!(fs::read(path).unwrap(), b"new");
    }

    #[test]
    fn bounded_quarantine_namespace_preserves_every_copy_and_fails_closed_when_full() {
        let path = attempt_path();
        let mut file = open_partial(0, &path, true).unwrap();
        let mut prefix = Sha256::new(); prefix.update(b"bad");
        let mut retained = Vec::new();
        for _ in 0..32 {
            file.write_all(b"bad").unwrap();
            let copy = quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 3,
                &prefix, || Ok(())).unwrap();
            assert!(!retained.contains(&copy));
            retained.push(copy);
        }
        file.write_all(b"bad").unwrap();
        assert!(matches!(quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 3,
            &prefix, || Ok(())),
            Err(NetworkPullError::Staging { operation: "create-resume-quarantine", .. })));
        assert_eq!(fs::read(path).unwrap(), b"bad");
        for copy in retained { assert_eq!(fs::read(copy).unwrap(), b"bad"); }
    }

    #[test]
    fn quarantine_checks_source_identity_and_range_before_creating_a_copy() {
        let path = attempt_path();
        let other = attempt_path();
        let mut file = open_partial(0, &path, true).unwrap();
        file.write_all(b"bad").unwrap();
        let mut prefix = Sha256::new(); prefix.update(b"bad");
        assert!(quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), u64::MAX, 3,
            &prefix, || Ok(())).is_err());
        assert!(quarantine_resumed_prefix(0, &mut file, (&path, &path.with_extension("final")), 0, 4,
            &prefix, || Ok(())).is_err());
        assert!(quarantine_resumed_prefix(0, &mut file, (&other, &path.with_extension("final")), 0, 3,
            &prefix, || Ok(())).is_err());
        assert_eq!(fs::read(path).unwrap(), b"bad");
        assert!(!other.exists());
    }

    #[test]
    fn a_later_valid_suffix_mirror_preserves_the_prefix_within_a_tight_budget() {
        let (mut file, part, prefix) = attempt_fixture(b"ab", b"abcdef");
        let mut passes = ResumeMirrorPasses::new(2);
        let mut downloaded = 0;
        let mut complete = false;
        for (mirror, bytes) in [b"XXXX".as_slice(), b"cdef"].into_iter().enumerate() {
            passes.begin_mirror().unwrap();
            let end = next_range_end(0, 2, part.bytes, part.bytes, Some(8), downloaded).unwrap();
            let mut hasher = prefix.clone();
            file.write_all(bytes).unwrap(); hasher.update(bytes);
            charge_body_bytes(&mut downloaded, bytes.len()).unwrap();
            match finish_attempt(0, mirror, &part, 2, end, &mut file, &hasher, Ok(4)) {
                Ok(_) => { complete = true; break; }
                Err(NetworkPullError::Digest { .. }) => passes.reject_digest(),
                Err(error) => panic!("unexpected suffix error: {error}"),
            }
        }
        assert!(complete);
        assert!(!passes.restart_after_pass(complete), "success must never quarantine a valid prefix");
        assert_eq!(passes.attempted, 2);
        assert_eq!(downloaded, 8, "a needless full retry would exceed the admitted allowance");
        file.rewind().unwrap();
        let mut bytes = Vec::new(); file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"abcdef");
    }

    #[test]
    fn fresh_mirror_pass_requires_a_digest_rejection_and_runs_at_most_once() {
        let mut fresh = ResumeMirrorPasses::new(0);
        fresh.begin_mirror().unwrap();
        fresh.reject_digest();
        assert!(!fresh.restart_after_pass(false), "no original prefix exists to repair");

        let mut resumed = ResumeMirrorPasses::new(2);
        resumed.begin_mirror().unwrap();
        resumed.begin_mirror().unwrap();
        assert!(!resumed.restart_after_pass(false), "transient failures retain resumable progress");
        resumed.reject_digest();
        assert!(resumed.restart_after_pass(false));
        resumed.begin_mirror().unwrap();
        resumed.begin_mirror().unwrap();
        resumed.reject_digest();
        assert!(!resumed.restart_after_pass(false), "a malicious mirror cannot cause a retry loop");
        assert!(matches!(exhausted_mirrors(0, resumed.attempted,
            Some(NetworkPullError::Digest { part: 0, expected: "a".repeat(64), observed: "b".repeat(64) })),
            NetworkPullError::MirrorExhausted { attempts: 4, .. }));
    }

    #[test]
    fn options_are_finite_and_redirects_bounded() {
        assert!(validate_options(NetworkPartsOptions::default()).is_ok());
        let mut options = NetworkPartsOptions::default();
        options.request_timeout = Duration::ZERO;
        assert!(validate_options(options).is_err());
        options.request_timeout = Duration::from_secs(1);
        options.max_redirects = 17;
        assert!(validate_options(options).is_err());
    }
}
