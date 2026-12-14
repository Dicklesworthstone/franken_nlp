# Candidate HTTPS release-part acquisition

The canonical release pipeline now has an executable **pre-activation** network
slice under the `asupersync-runtime` feature:

`artifact::pull::http::download_release_parts`

This API is intentionally narrower than the eventual `fnlp pull`. It obtains
the immutable `.partNN` objects named by an independently pinned canonical
release manifest and leaves them in a caller-controlled workspace for the
existing `models reconstruct` path. It does **not** activate a model, write a
model root, or weaken the blocked platform transaction contract.

## Trust boundary

The caller provides:

- an explicit local manifest pathname or absolute HTTPS manifest URL;
- the independently obtained standard SHA-256 of the exact canonical manifest bytes;
- an existing non-symlink parts directory;
- an explicit asupersync `Cx`.

Before artifact or cache access, the implementation:

1. validates the independent digest and admits manifest and transport workspace;
2. reads the bounded local manifest or fetches the explicit HTTPS manifest;
3. checks SHA-256 against the exact received bytes;
4. parses the closed release-manifest schema;
5. applies the installed binary's exact Nanbeige4.2-3B/int8 compatibility row;
6. refuses non-active lifecycle states.

The authenticated manifest remains owned throughout cache verification,
part acquisition and reconstruction. The invocation never fetches it again or
substitutes a later local-file read between phases. An invalid pin, schema,
recipe or lifecycle cannot authorize opening the artifact, parts or staging
paths.

The manifest pin and the report's `release_manifest_sha256` use ordinary
SHA-256 over the exact manifest bytes, as produced by `sha256sum` or
`shasum -a 256`. The hash does not prepend a domain or reserialize JSON.
Earlier domain-prefixed pins are rejected rather than silently accepted as a
second authority scheme. The supplied checksum must still come from an
independently trusted channel; hashing the downloaded manifest itself does not
authenticate its publisher.

A mirror URL never becomes its own trust root. Final success for a part requires
its full manifest-declared SHA-256.

## HTTPS manifest acquisition

Both acquisition modes and `models download-parts` accept an HTTPS URL in
`--manifest`. They require `--manifest-sha256` (also spelled
`--expected-sha256`) from an independently trusted channel. The CLI refuses
missing, malformed or uppercase digest text during argument parsing. It never
consults an environment variable or discovers a manifest URL implicitly.

Manifest requests use identity encoding, bounded response frames and an exact
`Content-Length`. A successful body must be nonempty and no larger than
256 KiB. Encoded bodies, transfer encoding, duplicate authority headers,
unexpected status, trailers, short bodies and oversized bodies are refused.
The ordinary raw-byte SHA-256 check precedes canonical parsing.

The same explicit redirect policy described below applies to the original
manifest URL. Each destination is authorized before contact; a redirect does
not widen the original host authority. Signed path/query bytes are preserved,
and refusal diagnostics do not reproduce the URL or response body.
One attempt deadline covers the headers, redirects and complete manifest body,
within the original invocation deadline and cancellation control.

The transfer allowance covers manifest **and** artifact body bytes.
`downloaded_bytes` / `network_downloaded_bytes` report that total;
`manifest_downloaded_bytes` identifies its manifest subset. A failed transfer
does not refund received bytes. A remote manifest therefore needs a positive
download allowance even when the final artifact is already cached. A local
manifest contributes zero network bytes and still supports fully verified
zero-download cache hits.

## Artifact transfer contract

Every artifact request is an explicit byte range and sends:

- `Range: bytes=<start>-<end>`;
- `Accept-Encoding: identity`;
- `User-Agent: franken_nlp-agent (+https://github.com/Dicklesworthstone/franken_nlp)`.

The pinned asupersync client is configured with no automatic redirects, no
automatic retries, no cookies and a finite request timeout. The aggregate
response cap admits the largest manifest-declared part so that an authorized
HTTP 200 complete-part fallback can stream without an artifact-sized allocation.
The pinned transport independently bounds data frames and buffering. Normal
range requests cover contiguous windows of at most **8 MiB**. Bounded range
windows do not change the immutable release-part size or content-digest checks. Redirects are followed explicitly so
that every hop is checked **before** the next request is constructed. Every
target must be an absolute HTTPS URL with a plain ASCII hostname, no userinfo,
no explicit port (including `:443`), and no whitespace, controls, backslashes or
fragment. The check uses the exact selected asupersync revision's
[`ParsedUrl` parser](https://github.com/Dicklesworthstone/asupersync/blob/362dc5b174427f66cfa76ab2bdd68cce1a95c6cc/src/http/h1/http_client.rs)
after the stricter product authority checks. Policy refusal messages omit the
URL and its potentially sensitive signed query.

Redirect authority remains bound to the original manifest mirror throughout
the attempt:

- A custom mirror may redirect to its own exact hostname, compared without
  case sensitivity. Subdomains, sibling mirrors and suffix lookalikes do not
  inherit permission.
- A mirror originally on `github.com` may also redirect to the exact hosts
  `release-assets.githubusercontent.com`, `objects.githubusercontent.com` and
  `github-releases.githubusercontent.com`. These names come from GitHub's
  [documented download-domain inventory](https://docs.github.com/en/actions/reference/runners/self-hosted-runners#accessible-domains-by-function):
  the release-assets host and two existing GitHub download hosts. No wildcard
  `githubusercontent.com`, Azure or S3 permission is granted.
- An accepted asset-host hop cannot broaden the original policy. A custom
  mirror that uses another CDN must keep the request on its declared hostname;
  arbitrary cross-host private-CDN redirects are refused.

Signed paths and queries are forwarded byte for byte, including percent
escapes and query parameters. Redirect URLs have a separate 16 KiB limit, so
they can exceed the immutable manifest URL's 2 KiB cap without becoming
unbounded. Mirror URLs are attempted sequentially in manifest order; a refused
redirect follows the existing rollback and fallback path.

One timeout covers each **complete range attempt on a mirror**: all redirect
hops, the response headers, and the streaming body. The effective deadline is
the earlier of that range's timeout and the caller's `Cx` deadline. Neither a
redirect nor a received body frame renews it. The next completed-window request
gets a new per-request timeout, always bounded by the same parent deadline.
This explicit outer timer is necessary because the pinned client's streaming
request timeout ends at the response head.

A complete release part may therefore take longer than one request timeout.
The previous implementation requested the entire remaining part in one attempt;
the new windows allow a slower healthy connection to retain progress without
finishing an almost 2 GB part within the default 300 seconds. This is a bounded
transfer policy, not a throughput guarantee. A response that cannot complete
its own 8 MiB window within its deadline still fails.

While a transfer is pending, an owned runtime timer also checks the caller's
`Cx` cancellation every 100 ms. The same transfer stays alive between checks;
the timer neither restarts it nor extends its attempt deadline. Cancellation
drops the transfer before rollback and preserves the original cancellation
cause. The interval is subject to runtime scheduling; synchronous filesystem
work remains cooperative between bounded operations.

A data response must be exactly:

- status `206`;
- one canonical `Content-Range` equal to the requested range and declared full
  part length;
- one exact `Content-Length`;
- no `Transfer-Encoding`;
- no content encoding other than absent or `identity`;
- exactly the requested number of streamed body bytes;
- no trailers.

Malformed or duplicate authority headers are refused.

## Resume and failure behavior

The final part name is never overwritten. An existing final part is reused only
after its length and complete SHA-256 pass again.

Incomplete work is stored at `<part-name>.partial`. With resume enabled, the
entire retained prefix is re-hashed before the next request. Each successful
window is flushed and synced before requesting the next window from the same
mirror. An interrupted or malformed range is rolled back to its exact
pre-attempt length, retaining earlier completed windows before trying the next
mirror. The same rollback applies to a stalled body's timeout, after the body
future has been dropped. Received bytes from failed attempts remain charged against
the invocation's download allowance. Exhausting mirrors on a timeout preserves
the typed timeout and CLI exit category 5; a caller's cancellation retains its
original cause.

The release manifest contains whole-part digests rather than per-range digests,
so an incomplete prefix is deliberately **not** described as verified release
content. It becomes trusted only after the final complete part hash passes.
If that final digest fails, all windows appended to this part during the current
invocation are discarded, and the original caller-supplied prefix and hash
state are restored. Earlier complete parts remain untouched. A mirror that
inherited windows from an interrupted earlier mirror gets at most one fresh
suffix attempt from that original prefix, so corrupt inherited windows do not
prevent a later good mirror from completing. Other digest failures advance to
the next mirror. If no suffix mirror succeeds and at least one complete
part digest fails, the downloader preserves it in a synced, independently rehashed quarantine
file before restarting the part from byte zero.

The part report's `mirror_index` identifies the mirror that completed and
authenticated the part. Earlier windows may have come from previous mirrors;
`downloaded_bytes` includes all of their received bytes, including retries.

`max_new_bytes` bounds newly received bytes across one invocation. When that
allowance ends inside a part, the successfully received range remains in the
partial file and the operation returns `DownloadBudgetExceeded`; a later call
can resume it. Cancellation similarly produces no success report.

Final publication uses a no-replace hard link from the completed partial file.
The partial is retained as forensic/resume evidence.

## CLI surface

With `asupersync-runtime` enabled, the process-owned runtime exposes the same
transport through:

```sh
fnlp models download-parts \
  --manifest /release/model.manifest.json \
  --manifest-sha256 "$INDEPENDENT_MANIFEST_SHA256" \
  --parts-dir /release/parts \
  --memory-mib 256
```

The command installs one ordinary `EngineResources` host and runs the HTTP
future on that owned runtime; it does not create a second nested runtime.
For a private mirror, substitute its explicit HTTPS manifest URL:

```sh
fnlp models download-parts \
  --manifest 'https://mirror.example/releases/model.manifest.json' \
  --expected-sha256 "$INDEPENDENT_MANIFEST_SHA256" \
  --parts-dir /release/parts \
  --memory-mib 256
```

The URL is fetched and authenticated before the parts directory is inspected.
Parts-only acquisition reserves 32 MiB for bounded manifest parsing and
retained metadata, plus the configured network reserve, before either local
or remote manifest IO.

For the complete remote-to-local-artifact candidate path with a reusable parts
workspace, use:

```sh
fnlp models acquire \
  --manifest /release/model.manifest.json \
  --manifest-sha256 "$INDEPENDENT_MANIFEST_SHA256" \
  --parts-dir /release/parts \
  --staging-output /models/model.fnlpq.stage \
  --output /models/model.fnlpq \
  --memory-mib 256
```

`models acquire` first admits 128 MiB of modeled local verification and
reconstruction workspace in the process memory ledger. It also admits the configured network reserve, then authenticates
the supplied local or HTTPS manifest and checks the final `--output` path. An existing
regular file is reused only after its complete length, SHA-256, checked
container structure, and manifest-bound semantic identities all pass again.
The held file descriptor is used throughout verification, and an observed
pathname replacement is refused. Corruption, truncation, symlinks, unreadable
files, or identity mismatches are errors; they never silently authorize a
replacement or download.

A verified final artifact succeeds without opening the parts directory or
staging path and without contacting any artifact mirror. The receipt includes
`cache_hit=true`, zero copy work, and `local_workspace_bytes=134217728`.
With a local manifest this also means zero network work and supports
`--max-download-bytes 0 --max-copy-bytes 0`, including when the original
parts have been removed. With an HTTPS manifest, the authenticated manifest
transfer is counted even on a cache hit. Cache hits still require the
`asupersync-runtime` feature for the real process ledger.

When the final path is absent, the same owned acquisition operation downloads
the verified parts and reconstructs against those final part files using the
already authenticated manifest.
The receipt includes `cache_hit=false`. Network failure never enters
reconstruction; reconstruction keeps the forensic/resume semantics of
`models reconstruct`. Both paths retain the local and transport workspace charges through
artifact verification and publication. That charge models bounded metadata representations and
streaming scratch; it is neither a 128 MiB allocation nor an exhaustive RSS cap.

`--no-resume` disables reuse of both network partials and a pre-existing
reconstruction staging file. Otherwise, reconstruction resumes only when the
named staging file already exists; a fresh invocation uses create-new semantics.
This option does not disable reuse of a completely verified final artifact.
The network and reconstruction byte ceilings remain independent:
`--max-download-bytes` bounds newly received manifest and artifact body
bytes, while `--max-copy-bytes` bounds newly appended reconstruction bytes.

`--network-reserve-mib` (default 16) creates an explicit process-ledger
reservation for HTTP/TLS/DNS/body bookkeeping. `--max-download-bytes` bounds
new network bytes for resumable invocations. `--no-resume` refuses an
existing partial file instead of extending it. `--request-timeout-seconds`
and `--max-redirects` are finite per-mirror controls. For `models acquire`, the
network reservation is additional to the 128 MiB local workspace, including
cache hits in either acquisition mode. An insufficient local memory ceiling is
refused before opening the manifest or artifact, with exit category 9.

Both commands accept `--timeout-seconds` (default 3600, minimum 1) for the
complete invocation. One deadline starts before runtime and file work and
spans cache verification, every mirror and range, reconstruction when needed,
and final publication. `--request-timeout-seconds` still bounds an individual
transfer attempt; a retry does not renew the whole-operation deadline.
Deadline checks are cooperative, including periodic checks while a transfer
is pending. If cancellation wins after a verified file has been published,
the command refuses success and preserves that file for authenticated retry.

The hosted and low-level network APIs take a final `&mut impl DecodeStepControl`
argument. Library callers retain and reuse that control through the complete
acquisition workflow, including any subsequent local reconstruction, so caller
cancellation and work limits retain their original cause and allowance.

A successful command prints metadata only to stderr. `download-parts` exits
zero after every part has a complete manifest digest; `acquire` exits zero only
after the complete final artifact is verified or reconstructed. Both retain
`activation_authority=false`.

## Recover transient part transfers

`models acquire` (both modes) and `models download-parts` accept
`--max-transient-retries 0..16`, with a default of two additional attempts
per artifact part. The library exposes the same value as
`NetworkPartsOptions::max_transient_retries`. One allowance spans all of a
part's windows, mirrors and any existing prefix-repair pass. A successful
window does not replenish it; zero keeps immediate mirror fallback.

The coordinator restores and syncs the failed window before retrying it.
Earlier completed windows and authenticated artifact parts remain in place.
Every received byte remains spent, including discarded response bytes, and
the next request is repriced against the remaining transfer allowance before
waiting or contacting the mirror. The same original invocation deadline and
cancellation control cover backoff and the repeated request.

Automatic retries accept only typed transient IO failures, a response-attempt
timeout, or HTTP 408, 429, 500, 502, 503 and 504. An early EOF after an admitted
exact Content-Length header is a truncated transfer; malformed length headers,
other framing errors, TLS failures, wrong digests, redirect refusals, storage
errors, invalid options and cancellation never grant a transient retry.
Existing authenticated-prefix repair and ordered mirror fallback retain their
separate contracts.

Backoff is deterministic: one, two, four, then at most eight seconds. A single
decimal-seconds `Retry-After` can increase that delay up to sixty seconds.
An HTTP date, duplicate, malformed or longer value prevents a same-mirror
automatic repeat; it is never silently shortened. Pending backoff polls the
original control at the existing 100 ms interval. HTTPS manifest acquisition
retains its separate single-attempt behavior; this allowance applies to parts.

## Acquire directly into one artifact

Add `--direct` when the goal is a complete checked artifact without retaining
a separate full-model parts workspace:

```sh
fnlp models acquire --direct \
  --manifest /release/model.manifest.json \
  --manifest-sha256 "$INDEPENDENT_MANIFEST_SHA256" \
  --staging-output /models/model.fnlpq.stage \
  --output /models/model.fnlpq \
  --memory-mib 256
```

Each bounded HTTPS response appends directly to the same staging file. There
is no second reconstruction write and no `.partNN` or per-part `.partial`
file. Staging and final output must have the same parent directory. Successful
publication creates a no-replace hard link, so the retained staging name and
final name refer to the same artifact storage. This avoids the separate
artifact-sized parts copy used by the default mode. It does not measure or
promise free disk space.

`--direct` rejects `--parts-dir` and `--max-copy-bytes` before IO. Without
`--direct`, the existing parts directory requirement and independent
download/copy limits remain. The direct mode uses `--max-download-bytes` for
newly received manifest and artifact body bytes across every part and mirror attempt. Discarded
failed-mirror bytes still spend that allowance. A successful partial range
retains its bytes when the enclosing allowance is exhausted, returns exit
category **5**, and can be resumed by repeating the command. Ordinary complete
8 MiB windows continue automatically in the same invocation. A failed range
preserves the exact pre-attempt prefix, including earlier completed windows
and complete parts; a whole-part digest failure uses the original-prefix
recovery described above.

An existing regular staging file is resumed by default. Before any request,
the command rehashes every retained complete part and compares it with the
pinned manifest. If it finds a complete part with a bad digest, it keeps every
earlier verified part in staging. It writes the rest of the original staging
file, starting at the bad part, to a new file in the same directory. After
syncing and rehashing that copy, it truncates staging to the verified boundary
and resumes downloading there under the original byte allowance. Quarantine
can require extra disk space equal to the rejected suffix. An unavailable
mirror list, a zero download allowance, or a failed quarantine copy leaves
the original staging bytes in place.

An incomplete trailing part is rehashed and authenticated when the complete
part digest becomes available. If suffix retries reveal a bad retained tail,
it is likewise preserved before the part restarts. `--no-resume` refuses any
existing staging file. Oversized staging, symlinks, and observed pathname
replacement are refused.

With a local manifest, a complete staging artifact can finish with
`--max-download-bytes 0` and without the original release parts. An HTTPS
manifest still consumes its separately reported bytes from the same allowance. Before creating the final name, the
shared publication boundary syncs staging, rehashes its entire length,
checks the manifest's whole-artifact SHA-256, and validates the checked
container and all manifest-bound semantic identities. An already existing
final artifact is independently verified first and succeeds as a cache hit
without touching staging or contacting artifact mirrors. An invalid existing
final file is never replaced.

The direct receipt includes `mode=direct`, `cache_hit`, `resumed_bytes`,
`network_downloaded_bytes`, `manifest_downloaded_bytes`, and
`retained_new_bytes`. Network bytes include manifest transfer and failed
artifact attempts; retained bytes count the newly retained artifact bytes.
A cache hit reports zero resumed and retained artifact bytes, with only the
manifest transfer contributing network bytes when the manifest is remote. Direct mode admits both the 128 MiB local
verification workspace and the configured network reserve before any IO,
including a cache hit; the default reserve therefore needs at least 144 MiB
of modeled memory allowance. The reservations model bounded metadata and
transport bookkeeping, not artifact-sized allocations or an exhaustive RSS
cap.

Library users can call
`artifact::pull::http::direct::acquire_release_artifact` with an explicit
`Cx`, `NetworkArtifactRequest`, and `NetworkPartsOptions`.
`NetworkArtifactRequest.manifest` is a `ManifestSource::Local(PathBuf)` or
`ManifestSource::Https(String)`. Its `NetworkArtifactMode` selects
`Direct` or `Parts { parts_dir, max_new_copy_bytes }`; both modes retain
the same authenticated manifest through the complete operation.
The synchronous `NlpEngine::acquire_release_artifact_candidate` adapter owns
the local and network reservations on the existing process runtime. Both return a
`NetworkArtifactReport` with `activation_authority=false` and
`directory_durability_confirmed=false`.

This remains a caller-controlled stable-path operation. It does not supply
the hostile model-root transaction or trusted activation journal. Cancellation
and synchronous filesystem failure can leave staging; cancellation detected
after publication can also leave a verified final pathname without a success
receipt. A retry verifies that pathname rather than overwriting it. The same
per-mirror timeout, cancellation, redirect, exact `206 Content-Range`, and
identity-encoding checks apply to both acquisition modes.

Source regressions cover multipart resume boundaries, corrupt prefixes and
tails, absolute-offset rollback, failed-mirror byte accounting, deterministic
timeout/cancellation, bounded window coverage of the fixed release-part size,
per-window deadlines across longer transfers, multiwindow digest recovery, and
the real current-format container's zero-network completion/cache paths. Their execution remains pending the repository's
controller-selected DSR checkpoint; this candidate is not release evidence.

## What this does not claim

This code closes the previously absent transport path, but the project still
requires the G0 HTTPS matrix to qualify proxy/private-CA behavior and target
evidence. This candidate therefore makes no release-certification claim.

In particular:

- proxy environment-variable behavior is not claimed;
- private mirror credentials are not implemented;
- relative redirects are refused;
- activation remains blocked by the model-root platform-surface gate;
- directory durability is not claimed;
- no model is selected or made active.

The complete candidate workflow is:

1. obtain the expected manifest SHA-256 through an independently trusted channel;
2. run `fnlp models acquire` with the explicit local or HTTPS manifest and
   either a parts workspace or `--direct`;
3. use candidate inference against the verified artifact where supported.

`models download-parts` followed by `models reconstruct` remains an
optional manual split when a caller deliberately retains the parts and a local
copy of the pinned manifest.

The future authoritative `fnlp pull` may compose these stages only after the
remaining G0 network and model-root authority gates close.
