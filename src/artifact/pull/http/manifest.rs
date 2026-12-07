//! One independently pinned manifest for the entire acquisition.
//!
//! HTTPS is explicit, carries no cookies or caller credentials, and uses the
//! same whole-response deadline and cancellation owner as artifact transfers.
//! Raw bytes are bounded before allocation; the existing canonical parser,
//! compatibility and active-lifecycle gates run before any artifact path IO.

use super::*;
use crate::artifact::manifest::MAX_RELEASE_MANIFEST_BYTES;
use super::super::{parse_pinned_manifest, read_pinned_manifest, validate_sha256_text};

/// Modeled peak for bounded raw/canonical bytes and parser-owned metadata.
/// This is separate from transport bookkeeping, not a measured RSS ceiling.
/// Complete-artifact acquisition includes it in the larger local workspace;
/// parts-only acquisition reserves it explicitly before source or network IO.
pub const RELEASE_MANIFEST_WORKSPACE_RESERVE_BYTES: u64 = 32 * 1024 * 1024;

/// No ambient catalog lookup: every source and independent raw SHA-256 pin
/// comes from the caller. HTTPS URLs are deliberately redacted from Debug.
#[derive(Clone, Eq, PartialEq)]
pub enum ManifestSource {
    Local(PathBuf),
    Https(String),
}

impl fmt::Debug for ManifestSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local(path) => f.debug_tuple("Local").field(path).finish(),
            Self::Https(_) => f.write_str("Https(<redacted>)"),
        }
    }
}

impl ManifestSource {
    pub(super) fn validate(&self) -> Result<(), NetworkPullError> {
        match self {
            Self::Local(path) if path.as_os_str().is_empty() || path.file_name().is_none() =>
                Err(NetworkPullError::InvalidOptions("manifest must be an explicit local file or HTTPS URL")),
            Self::Local(_) => Ok(()),
            Self::Https(url) => parse_download_target(url)
                .map(|_| ()).map_err(|detail| NetworkPullError::ManifestRedirect { detail }),
        }
    }

    pub(super) fn local_path(&self) -> Option<&Path> {
        match self { Self::Local(path) => Some(path), Self::Https(_) => None }
    }
}

pub(super) async fn load_manifest(
    cx: &PullCheckpoints<'_>,
    source: &ManifestSource,
    expected_sha256: &str,
    options: NetworkPartsOptions,
    downloaded_bytes: &mut u64,
) -> Result<ReleaseManifest, NetworkPullError> {
    checkpoint(cx, None)?;
    validate_sha256_text(expected_sha256)
        .ok_or(NetworkPullError::Manifest(PullError::InvalidExpectedManifestDigest))?;
    source.validate()?;
    let manifest = match source {
        ManifestSource::Local(path) => read_pinned_manifest(path, expected_sha256)?,
        ManifestSource::Https(url) => {
            // Refuse a zero remaining grant without contacting even the first
            // endpoint. The exact Content-Length is admitted before body poll.
            if options.max_new_bytes.is_some_and(|limit| *downloaded_bytes >= limit) {
                return Err(manifest_budget(options.max_new_bytes, *downloaded_bytes));
            }
            let client = HttpClient::builder()
                .no_redirects().no_retries().no_cookie_store().user_agent(USER_AGENT)
                .max_body_size(MAX_RELEASE_MANIFEST_BYTES)
                .request_timeout(options.request_timeout).build();
            let bytes = drive_response_attempt(cx, None, options.request_timeout,
                || NetworkPullError::ManifestRequestTimeout,
                fetch_manifest(cx, &client, url, options, downloaded_bytes)).await?;
            parse_pinned_manifest(&bytes, expected_sha256)?
        }
    };
    checkpoint(cx, None)?;
    Ok(manifest)
}

async fn fetch_manifest(
    cx: &PullCheckpoints<'_>,
    client: &HttpClient,
    initial_url: &str,
    options: NetworkPartsOptions,
    downloaded_bytes: &mut u64,
) -> Result<Vec<u8>, NetworkPullError> {
    let policy = MirrorRedirectPolicy::new(initial_url)
        .map_err(|detail| NetworkPullError::ManifestRedirect { detail })?;
    let mut url = initial_url.to_owned();
    for redirects in 0..=options.max_redirects {
        checkpoint(cx, None)?;
        let response = policy.with_authorized_target(&url, |target| {
            client.request_streaming(cx.runtime, Method::Get, target,
                vec![("Accept-Encoding".to_owned(), "identity".to_owned())], Vec::new())
        }).map_err(|detail| NetworkPullError::ManifestRedirect { detail })?.await;
        checkpoint(cx, None)?;
        // Transport errors may contain a signed URL. Keep them out of public
        // errors, receipts and retry diagnostics.
        let response = response.map_err(|_| NetworkPullError::ManifestBody {
            detail: "HTTPS request failed".to_owned(),
        })?;
        if matches!(response.head.status, 301 | 302 | 303 | 307 | 308) {
            if redirects == options.max_redirects {
                return Err(NetworkPullError::ManifestRedirect { detail: "redirect limit exceeded" });
            }
            let location = unique_header(&response.head.headers, "location")
                .map_err(|_| NetworkPullError::ManifestRedirect { detail: "duplicate Location header" })?
                .ok_or(NetworkPullError::ManifestRedirect { detail: "redirect missing Location" })?;
            url = policy.with_authorized_target(location, str::to_owned)
                .map_err(|detail| NetworkPullError::ManifestRedirect { detail })?;
            continue;
        }
        let length = admit_manifest_response(response.head.status, &response.head.headers,
            options.max_new_bytes, *downloaded_bytes)?;
        return read_manifest_body(cx, response.body, length, downloaded_bytes).await;
    }
    Err(NetworkPullError::ManifestRedirect { detail: "redirect state exhausted" })
}

fn manifest_budget(limit: Option<u64>, downloaded_bytes: u64) -> NetworkPullError {
    NetworkPullError::ManifestDownloadBudgetExceeded {
        limit: limit.unwrap_or(u64::MAX), downloaded_bytes,
    }
}

/// Exact, unencoded response extents are admitted before polling or allocating
/// the body. Chunked/unknown-length responses have no authority in this path.
fn admit_manifest_response(
    status: u16,
    headers: &[(String, String)],
    limit: Option<u64>,
    downloaded_bytes: u64,
) -> Result<usize, NetworkPullError> {
    let refused = |detail| NetworkPullError::ManifestResponse { detail };
    if status != 200 { return Err(refused("manifest requires HTTP 200")); }
    let length = unique_header(headers, "content-length")
        .map_err(|_| refused("duplicate Content-Length"))?
        .and_then(parse_decimal)
        .ok_or_else(|| refused("manifest requires one decimal Content-Length"))?;
    if length == 0 || length > MAX_RELEASE_MANIFEST_BYTES as u64 {
        return Err(refused("manifest Content-Length exceeds the bounded nonempty extent"));
    }
    let encoding = unique_header(headers, "content-encoding")
        .map_err(|_| refused("duplicate Content-Encoding"))?;
    if encoding.is_some_and(|value| !value.eq_ignore_ascii_case("identity")) {
        return Err(refused("manifest content encoding must be identity"));
    }
    if unique_header(headers, "content-range").map_err(|_| refused("duplicate Content-Range"))?.is_some()
        || unique_header(headers, "transfer-encoding")
            .map_err(|_| refused("duplicate Transfer-Encoding"))?.is_some()
    {
        return Err(refused("manifest range or transfer encoding is not accepted"));
    }
    let next = downloaded_bytes.checked_add(length)
        .ok_or_else(|| refused("manifest download accounting overflow"))?;
    if limit.is_some_and(|limit| next > limit) {
        return Err(manifest_budget(limit, downloaded_bytes));
    }
    usize::try_from(length).map_err(|_| refused("manifest extent does not fit this host"))
}

async fn read_manifest_body<B>(
    cx: &PullCheckpoints<'_>,
    mut body: B,
    expected_bytes: usize,
    downloaded_bytes: &mut u64,
) -> Result<Vec<u8>, NetworkPullError>
where
    B: Body + Unpin,
    B::Error: fmt::Display,
{
    checkpoint(cx, None)?;
    if expected_bytes == 0 || expected_bytes > MAX_RELEASE_MANIFEST_BYTES {
        return Err(NetworkPullError::ManifestResponse { detail: "manifest body extent was not admitted" });
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(expected_bytes)
        .map_err(|_| NetworkPullError::InvalidOptions("manifest body allocation refused"))?;
    while let Some(frame) = poll_fn(|task_cx| Pin::new(&mut body).poll_frame(task_cx)).await {
        // A cancellation observed after poll_frame cannot erase bytes already
        // delivered by that poll. Debit the complete frame before checking
        // control, while still refusing to copy cancelled data into metadata.
        if let Ok(Frame::Data(data)) = &frame {
            charge_body_bytes(downloaded_bytes, data.remaining())?;
        }
        checkpoint(cx, None)?;
        match frame.map_err(|_| NetworkPullError::ManifestBody {
            detail: "HTTPS response body failed".to_owned(),
        })? {
            Frame::Data(mut data) => {
                while data.remaining() != 0 {
                    let chunk = data.chunk();
                    if chunk.is_empty() {
                        return Err(NetworkPullError::ManifestResponse { detail: "manifest body yielded an empty data chunk" });
                    }
                    let next = bytes.len().checked_add(chunk.len())
                        .ok_or(NetworkPullError::ManifestResponse { detail: "manifest body length overflow" })?;
                    if next > expected_bytes {
                        return Err(NetworkPullError::ManifestResponse { detail: "manifest body exceeds its admitted length" });
                    }
                    bytes.extend_from_slice(chunk);
                    let consumed = chunk.len();
                    data.advance(consumed);
                }
            }
            Frame::Trailers(_) => return Err(NetworkPullError::ManifestResponse {
                detail: "manifest response trailers are not accepted",
            }),
        }
        yield_after_frame().await;
    }
    checkpoint(cx, None)?;
    if bytes.len() != expected_bytes {
        return Err(NetworkPullError::ManifestResponse { detail: "manifest body differs from its admitted length" });
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests;
