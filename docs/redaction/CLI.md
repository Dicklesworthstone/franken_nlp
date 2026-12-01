# Redaction command contract

`fnlp redact` now dispatches to the rule/union/action/verification library path.
This is implemented code, not a release certification: compilation, Rust tests,
real-model inference and platform durability qualification have not been run
for this change under the current code-first policy.

## Scope and basic use

```sh
fnlp redact --rules-only --verify document.txt
fnlp redact --rules-only --action mask --json < document.txt
fnlp redact --rules-only --rules email,phone,date document.txt
```

`--rules-only` is mandatory. It does not run NER and does not find arbitrary
people, organizations or locations. The default rules are email, phone, URL,
IP address and Luhn-valid credit-card shapes. Dates are opt-in. The versioned
rules do not normalize or universally catch Unicode obfuscations.

Phone and payment-card rules first test the complete numeric expression. When
that yields no selected hit, they also recognize adjacent complete fields such
as `212-555-0199 415-555-0123` or two space-separated compact card numbers.
An explicit second international dial prefix can separate numbers containing
internal spaces. The fallback requires the entire expression to partition
into complete numeric fields. Separating spaces remain in the redacted output.
The receipt uses a new rule profile whenever phone or card detection is enabled.
Retained jobs started with the earlier numeric policy require their original
binary to resume with the same semantics.

Add `us-ssn` to `--rules` to recognize stand-alone ASCII `AAA-GG-SSSS`
values. For example, `--rules email,us-ssn` selects both detectors. JSON rule
sets use `us_ssn`. The detector excludes impossible area, group, and serial
numbers. It leaves undashed identifiers outside its scope. A match describes
the format and carries no evidence of issuance. See the [SSA assignment
rules](https://www.ssa.gov/employer/randomizationfaqs.html).

Add `iban` to `--rules` to redact international bank account numbers. The
detector checks the national length and character layout for all 89 entries
in SWIFT registry release 103 and verifies the MOD 97-10 check digits. It
accepts contiguous ASCII letters and digits or print groups of four separated
by one ASCII space. ASCII letters may use either case. The edit covers the
whole identifier, including internal spaces. Pseudonyms use the original
spelling. A match indicates a checksum-valid format; account existence and
ownership require independent evidence. [SWIFT IBAN registry, release 103](https://www.swift.com/swift-resource/9606/download).

```sh
fnlp redact --rules-only --rules email,iban --verify document.txt
```

The default action is `placeholder`; `mask` and `pseudonymize` are also
implemented. Verification reruns the selected rules on the transformed text by
default; `--verify` makes that intent explicit. `--no-verify` is an explicit
opt-out and the result says `not_requested`, never a clean pass. A clean scan
is a result about this declared rule set, not anonymity or compliance.

Plain output preserves all untouched bytes and adds no final newline. `--json`
emits one canonical result record with a final newline. Pre-output failures
leave stdout empty; structured, content-free error records go to stderr.
An output-stream failure can of course occur after a partial OS write.

## Choose the action for each detector

`--action` sets the default. Repeat `--type-action RULE=ACTION` to override it for specific enabled rules. Each rule accepts a single override. For example, this preserves a stable token for each email while masking phone numbers and using placeholders for URLs.

```sh
fnlp redact --rules-only --rules email,phone,url --action mask \
  --type-action email=pseudonymize --type-action url=placeholder \
  --key-file private/secret.key --key-id rotation-1 --namespace support document.txt
```

Overlapping detections with conflicting actions produce one mask covering the entire overlap. The short-pseudonym preflight counts only values that will actually receive a pseudonym.

## Keyed pseudonyms

Supply raw, high-entropy binary key material, 32 through 4096 bytes; byte
length checks cannot prove entropy. No key-value argv option exists. `--key-id`
is a public rotation identifier, not the secret. `--namespace` is required.

```sh
fnlp redact --rules-only --action pseudonymize \
  --key-stdin --key-id rotation-1 --namespace corpus-1 document.txt < secret.key

fnlp redact --rules-only --action pseudonymize \
  --key-file private/secret.key --key-id rotation-1 --namespace corpus-1 \
  --json < document.txt
```

Key stdin and document stdin cannot be combined. The command checks the open key and document handles, including redirected stdin,
and refuses an alias before reading either input. A redirected key input must
support file identity inspection on Windows. Keys are not trimmed,
logged, stored in maps, or used as random seeds. `--expected-key-commitment`
accepts a saved lowercase HMAC commitment and refuses the wrong key before
reading document input. An inherited-descriptor CLI option is not implemented.

By default, the complete document's pseudonymized values are preflighted before
any 128-bit token is emitted. Mixed-type overlap regions are conservatively
masked. A single invocation is a single-document job, not a corpus-wide
preflight. A larger job that cannot preflight its entire value set must select
`--full-digest` from the start. No automatic short-to-long mode switch occurs.
Preflight exhaustion fails; external-sort overflow is not implemented.

## Protected local files

```sh
mkdir -m 700 private-output
fnlp redact --rules-only --verify document.txt \
  -o private-output/redacted.txt --map-out private-output/coordinates.json
```

File keys, `-o` and `--map-out` currently have an explicit Linux x86_64/aarch64
implementation requiring procfs. Parent directories must already exist, be
owned by the process user, and have mode 0700. No symlink path components or
`..` traversal are accepted. Key files must be owner-only regular files with
one link. Final output paths must not exist; there is no overwrite flag.
`-o -` means stdout. `--map-out -` is refused. Other platforms refuse protected
file operations rather than substitute weaker path-based checks; stdin and
stdout redaction remain available.

The implementation pins directory handles, creates exclusive 0600 staging
files, writes/syncs complete bytes, and publishes with a same-directory,
no-replace hard link followed by directory sync. The staging namespace
`.fnlp-redact-*` is reserved. It does not grant model-root/cache authority.
This profile assumes a trustworthy procfs/local filesystem; same-UID/root
attackers and malicious mounts are outside its scope. No network-filesystem
or power-loss durability certification is claimed.

The coordinate map contains original and transformed byte/scalar intervals,
action/provenance, verification state, and public key/policy commitments. It
contains neither original matched values nor secret keys and is not a
re-identification dictionary. With `--map-out`, coordinates are emitted only
to that file, not duplicated in JSON stdout or diagnostics.

Both files are fully staged before either is published. They are **not an
atomic two-file transaction**: the map is published first and the main output
last. If the main output fails, the error reports `map_published: true` and the
map is retained. A failed publication/sync may leave a complete final file;
that is reported as uncertain publication, never success. No rollback deletes
final files. Interrupted cleanup may leave a private staging file.

## Bounds and failures

`--max-input-bytes` bounds document reads before buffering. Only one byte past
the limit is consumed to detect overflow. `--max-output-bytes` bounds the
library's complete result and the aggregate emitted document plus map bytes,
including JSON record newlines. Both byte settings have a 64 MiB CLI ceiling.
Detection counts and each complete rule scan have separate finite budgets.
`--max-preflight-values` and `--max-preflight-bytes` bound truncated-mode
preflight; use full digests explicitly rather than relying on a silent fallback.

Exit codes use the shared `ErrorCode` authority: invalid arguments 2, document
read/decode failure 4, rule work exhaustion 5, checked resource/file refusal 9,
and residual findings, collision or key-commitment mismatch 10. An output
stream/serialization failure uses 1. Failures never echo source or key bytes.
