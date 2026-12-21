<!-- fnlp-claim: portable-quant-v1-identity-or-fallback; wording=targeted -->
# Model release packaging runbook

This runbook packages one immutable Generic `.fnlpq` artifact for a draft GitHub Release. It never rewrites a release asset, uses no wildcard upload, and treats an old release as permanently downloadable by an offline client that already holds its manifest.

## Preconditions

- The converter output is a finished, independently verified Generic `.fnlpq` file.
- Supply the converter's canonical `fnlp-conversion-receipt-v4` sidecar. Both receipts use `fnlpq_file_sha256` for ordinary SHA-256 of the entire artifact. The conversion receipt also records `fnlpq_framed_sha256`, the separate candidate identity framed with `fnlpq-file-v1`. Packaging and standalone verification check both hashes and the exact length over the ordered byte stream. Older conversion receipts are rejected because v3 used the file checksum field for the framed value. Retain the old sidecar separately and rerun the original conversion to verify the existing bytes and issue a new receipt. This receipt revision leaves the candidate container layout unchanged.
- The three staged texts must reproduce the converter’s embedded license-bundle digest. The license directory contains exactly `APACHE-2.0.txt`, `ATTRIBUTION.txt`, and `MODIFICATION_NOTICE.txt`.
- The output staging directory does not exist. Packaging creates it once; a failed staging directory is retained for inspection and is never reused.

## Package and locally verify

```sh
fnlp release package-model \
  --artifact /absolute/path/nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq \
  --staging-dir /absolute/path/release-staging/nanbeige4.2-3b-v1 \
  --logical-artifact-name nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq \
  --conversion-receipt /absolute/path/CONVERSION_RECEIPT.json \
  --license-bundle-dir /absolute/path/license-bundle

fnlp release verify-model-package \
  --staging-dir /absolute/path/release-staging/nanbeige4.2-3b-v1
```

The package must contain only the ordered `.part00`, `.part01`, … files, `MODEL_ASSET_RECEIPT.json`, `SHA256SUMS`, `RECONSTRUCTION.txt`, `CONVERSION_RECEIPT.json`, and the three license-bundle files. Every non-final part is exactly 1,957,046,720 bytes. The verifier rehashes every member, rejects renamed/reordered/tampered parts, and computes the individual part and reconstructed artifact hashes from the same read of each part.

## Derive and recheck a local native candidate

On Linux x86-64 and AArch64, keep the verified Generic file immutable and use a
new output path in an owner-only directory (mode 0700). The explicit output
profile requires procfs, hard links and file and directory sync. For example,

```sh
mkdir -m 700 native-check
fnlp models derive --generic generic.fnlpq --arch x86-avx2 --output native-check/avx2.fnlpq --timeout-seconds 3600
fnlp models derive --generic generic.fnlpq --arch x86-avx2 --verify native-check/avx2.fnlpq --timeout-seconds 3600
```

Choose `x86-avx2`, `x86-vnni256`, `x86-vnni512`, `aarch64-sdot` or
`aarch64-i8mm`. The v1 table preserves row order. Each derived file retains
the Generic sections and adds one copy of the tensor payloads, scales and row
sums. Allow roughly twice the Generic size in additional disk space. Export
streams bounded chunks into a private stage, checks the envelope, then compares
every byte with a fresh derivation before publishing without replacement.
Use `--verify` to repeat the comparison without writing anything. Both modes
report the source checksum, content address and raw output checksum on stderr.
These checks establish equivalence to the supplied source. They do not
authenticate its publisher, qualify an ISA kernel or activate a managed cache.
Only the Generic artifact is packaged for distribution.

`--timeout-seconds` is a positive, representable whole-invocation deadline
(default 3600), shared by source authentication, source and native digests,
streaming output, candidate reload, complete-byte replay, the final source
rehash and publication. A phase never renews this budget. Checks surround
64-KiB streaming chunks and filesystem phase boundaries; they do not preempt
a blocked operating-system call or bounded metadata processing. Cancellation
retains its original typed cause. A stopped export never publishes a partial
file. If cancellation is observed after successful publication, the command
returns failure with `publication=complete recovery=verify-retained-output`
and preserves the complete output. Run `--verify` with a fresh deadline to
recheck it. An uncertain publication similarly requires inspecting and
verifying the retained output; retrying `--output` never replaces an existing
file. A verification failure leaves the candidate unchanged.

## Generate the manifest consumed by pull

After local verification, write the canonical manifest to a new file outside the package directory. The verifier checks the directory inventory exactly. The release tag and artifact ID in this example must match the proposed release.

```sh
fnlp release create-manifest \
  --staging-dir /absolute/path/release-staging/nanbeige4.2-3b-v1 \
  --artifact /absolute/path/nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq \
  --source-manifest docs/truth-pack/nanbeige4.2-3b.source.json \
  --artifact-id nanbeige42-int8-generic-v1 \
  --release-tag fnlp-model-v1 > /absolute/path/new-release.manifest.json
```

On success, stdout contains the exact canonical bytes and stderr reports their standard SHA-256. The command checks the ordered parts and license bundle, reads the original artifact through the same file handle used for digest verification, and runs the container-identity checks used by pull. It derives the ten source records from the pinned source manifest and constructs the part URLs for this repository and tag. Treat the manifest as a local release candidate until the release is qualified and the digest is distributed through a trusted channel. Review the exit status before using the redirected file.

## Create a draft and upload explicit assets

Create the draft release first. Then copy the exact paths from `MODEL_ASSET_RECEIPT.json` into the upload command. Do not use a glob and do not use `--clobber`.

```sh
gh release create fnlp-model-v1 --draft --title 'Nanbeige4.2-3B artifact v1'

gh release upload fnlp-model-v1 \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq.part00 \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq.part01 \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq.part02 \
  /absolute/path/new-release.manifest.json \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/MODEL_ASSET_RECEIPT.json \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/SHA256SUMS \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/RECONSTRUCTION.txt \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/CONVERSION_RECEIPT.json \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/APACHE-2.0.txt \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/ATTRIBUTION.txt \
  /absolute/path/release-staging/nanbeige4.2-3b-v1/MODIFICATION_NOTICE.txt
```

The example names the expected three parts of the int8-all artifact. Before running it, replace that list with every and only the explicit part paths named by the actual receipt; an artifact may have a different part count. Generate the final command from the receipt and review every expanded path before execution.

## Remote inventory and clean download

Query the draft inventory and compare it exactly to the local receipt. Download the package members into a newly created clean directory and run the same verifier there. Download the canonical manifest attachment separately, compare its bytes with the generated file, and verify its pinned digest.

```sh
gh release view fnlp-model-v1 --json assets

fnlp release verify-model-package \
  --staging-dir /absolute/path/clean-download/nanbeige4.2-3b-v1
```

Use `scripts/e2e_release_package_verify.sh --package-dir …` for the local package→verify→tamper-must-fail transcript. Publishing the draft is authorized only after both the local and clean-download verifiers pass and their receipts match.

## Revocation and supersession

Release assets are immutable. If a release is bad, publish a new artifact version and catalog entry; never replace bytes under the old tag/name. Revocation cannot recall a model that an offline client already downloaded or whose old embedded manifest still points at an immutable old release. State that limitation plainly in advisories and tooling output.
