# Explicit current-candidate inference CLI

`fnlp candidate generate` and `fnlp candidate chat` connect the existing pinned
prompt compiler, strict-INT8 engine and process-hosted runtime. They require a
binary built with `asupersync-runtime` and an explicitly selected local
current-candidate INT8 `.fnlpq` file. They do not download, discover, install or
activate a model. The ordinary default build retains the help surface but
refuses execution before reading input or opening the model.

This is a **non-authoritative candidate execution route**, not a certified
artifact/release path. The unresolved format, model-root, numerical-fidelity,
platform, runtime-certification and quality gates remain independent. The
JSON response states `scope=real-artifact-current-candidate` and
`evidence=non_authoritative`; neither option flags nor successful decoding
upgrade that grade.

## Commands

With an existing compatible candidate artifact and runtime-enabled binary:

```sh
printf '%s' 'Explain why the sky is blue.' |
  fnlp candidate generate --model ./local-int8-candidate.fnlpq --memory-mib 8192

fnlp candidate generate ./prompt.txt \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192 \
  --max-new-tokens 128 --context-tokens 2048

fnlp candidate chat ./messages.json \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192
```

The chat input is a JSON array, not JSONL or a whole API request:

```json
[
  {"role":"system","content":"Answer clearly and accurately."},
  {"role":"user","content":"What is a parse tree?"},
  {"role":"assistant","content":"A tree representing a syntactic analysis."},
  {"role":"user","content":"Give a small example."}
]
```

Only `system`, `user` and `assistant` messages are accepted. System messages
are permitted only first, the final message must be a user message, and the
existing task planner applies its complete history contract. Duplicate JSON
keys (including escaped equivalents), unknown fields, tool messages, invalid
UTF-8, excess nesting, excessive message counts and over-limit input refuse.
The complete history is prefilled without silent truncation.
The explicit private-prefix sample route below retains that completed history
within the invocation.
Caller text is encoded separately from trusted template controls, using all
six tokenizer-special IDs and four template-only thinking/tool IDs as the
untrusted exclusion set. The source bytes remain data; no tool is executed.

Greedy decoding is the default. To use the pinned Nanbeige sampling recipe, supply a replay seed:

```sh
fnlp candidate generate --model ./model.fnlpq --memory-mib 8192 \
  --sample --preset nanbeige --seed 42 prompt.txt
```

The preset sets temperature to 0.6, top-k to 20 and top-p to 0.95. It is available on INT8 and source-INT4 generate/chat commands, text streams, text batches and retained text jobs. To customize the three sampling parameters, omit the preset and supply the individual flags. For retained jobs, resume with the same effective recipe and seed.

A decimal u64 seed expands as SHA-256 over the bytes of `fnlp-seed-u64-v1` followed by the unsigned integer in eight-byte big-endian form. The reported 64-digit lowercase hexadecimal effective seed can be passed back verbatim. A seed alone preserves the existing explicit-sampling behavior. For example:

```sh
fnlp candidate generate ./prompt.txt \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192 \
  --seed 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f \
  --temperature-milli 800 --top-k 40 --top-p-ppm 950000 --logprobs
```

Temperature, top-k and top-p flags without a seed refuse rather than silently
changing greedy behavior. Log-probabilities are the existing raw
full-vocabulary scores, not processed sampling probabilities or confidence.
The default single-result surface uses item ID `cli`, sample index zero and
request sequence one. Reproducibility remains scoped to the same effective request, artifact,
backend and numerical profile; no cross-host parity claim is introduced.

## Multiple samples from one private prompt

Buffered INT8 `generate` and `chat` can produce several independently addressed
samples while prefilling the complete prompt once:

```sh
fnlp candidate generate ./prompt.txt \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192 \
  --samples 4 --private-prefix --seed 42 --preset nanbeige

fnlp candidate chat ./messages.json \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192 \
  --samples 4 --private-prefix --seed 42 \
  --input-encoding safe-bpe-v1 --max-new-tokens 128
```

`--samples N` accepts 1 through 32 and requires both `--private-prefix` and a
replay seed. The opt-in is available only on these buffered serial INT8 routes.
A worker width above one, `--prefill-rows`, and token-streaming sample flags
refuse; there is no automatic cold or serial fallback for an unsupported
combination. Omitting the sample flags preserves the existing single-result
command and response.

The pinned task compiler processes the original prompt or complete transcript
once. The exact compiled token IDs and their trusted TaskIR roles prepare an
immutable private prefix. Every sample starts from that same completed prompt
and receives independent suffix KV storage. No sample sees a previous sample's
generated tokens. The prefix owner retains the checked model and all shared KV
charges until the command finishes; the handle and its namespace never leave
this invocation. There is no prefix file, shared cache, lookup service, or reuse
across different full prompts. The canonical key still includes the complete
prompt digest.

All samples use stable item ID `cli`, the supplied effective seed, and sample
indices `0..N-1`. Output request sequences are `1..N` and only correlate
delivery. Increasing N or changing a resource ceiling does not change an
existing sample's prompt, policy or address. Sample zero retains the ordinary
single-request address. The native prefix execution tag and its physical-work
report differ from cold execution; model-present numerical equivalence remains
unqualified. Independently addressed draws can still produce identical text.

Success is one completely staged JSON object. `output.samples` is an ordered
array of the existing typed INT8 chat results. Each sample retains its content,
token IDs, finish reason, sample index, effective seed and requested raw
full-vocabulary log-probabilities. Its execution tag is
`portable-int8-addressed-generation-private-prefix-v1`. A completed sample
must pass the ordinary task finalizer, including exact decoded bytes, valid
UTF-8, stop/EOS rules and raw-score checks.

The containing `output.private_prefix` reports invocation-private ownership,
the retained token count, exactly one preparation, and its actual model work.
`output.model_work` includes that preparation once plus all actual continuation
work. Per-sample work includes only the suffix forwards and head projections
physically executed for that sample. If a fully retained prompt finishes on
its first decision, that sample reports zero forward positions while still
charging its output head. No reused prompt work is silently relabelled as
fresh inference.

### Complete invocation admission

The total worst-case native work is reserved before weight materialization:
one complete prefix preparation plus every planned sample continuation.
Early EOS, a stop suffix or failure never refunds this allowance. The
`reserved_model_work` output field reports this admitted bound, separately
from actual model work.

The default aggregate ceilings are derived from the selected context, maximum
new-token count and sample count. These optional flags can tighten the five
complete-invocation work axes:

- `--max-total-forward-positions`
- `--max-total-projected-logits`
- `--max-total-attention-pairs`
- `--max-total-dot-products`
- `--max-total-multiply-accumulates`

These limits include prefix preparation where that operation consumes the
specified work. They never become per-sample allowances. Every sum and product
uses checked arithmetic.

For this opt-in route, the original `--max-checkpoints` allowance is divided
into N + 2 fixed shares: one for local prompt planning, finalization and
publication, one for prefix preparation, and one for each sample's native
execution. Each share receives the integer floor of the original allowance
divided by N + 2. Unused shares and the division remainder are never reassigned.
The `checkpoint_budget` report describes these reserved shares rather than
measured checkpoint counts, and states their scope. Artifact inspection and
loading retain their separately bounded, checked-file-size checkpoint
allowances. The original `--timeout-seconds` deadline covers input, artifact
inspection/loading, prompt compilation, prefix preparation, every sample,
finalization and delivery; no stage receives a renewed full timeout.

Memory admission includes the model, retained prefix, simultaneous preparation
and native workspaces, sampler, every retained result guard, and staging for the
whole serialized response. The default limits admit the four-sample examples
above. Larger output-byte limits combined with many samples can require larger
`--preparation-mib` and `--memory-mib` values; reducing the number of live
native suffixes does not erase retained output storage. This remains a process
ledger model, not an operating-system RSS measurement.

No result is published until every sample has completed and passed task
validation. Cancellation or a failed sample causes command failure with no
successful partial sample array. All eleven typed cancellation causes remain
available through the existing diagnostics. The original control is checked
around final staging and delivery, and every model/prefix/result owner remains
charged through write and flush. A broken output transport can still receive
a partial byte sequence; it is never reported as successful command completion.

## Persistent INT8 CPU teams

Buffered and streamed `generate` and `chat` accept `--compute-threads N`, from 1 through 64.
Width 1 is the default and retains the existing serial response shape. A larger
width forms one fixed CPU team for the complete request:

```sh
fnlp candidate generate ./prompt.txt \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192 \
  --compute-threads 4 --input-encoding safe-bpe-v1
```

The configured width counts the coordinator and its persistent children; the
runtime's separately admitted worker is additional. Both decoder passes use
the team for Q, K, V, attention-output, gate, up, down and language-model-head
projections. Each participant computes complete output rows using the existing
integer reduction, floating epilogue and BF16 cast. The coordinator quantizes
each activation once and retains KV, token order, sampling and the sole native
work ledger. Every projection is fully charged before its row commands are
dispatched; failure does not refund that charge.

The team is formed and sealed before fallible task work begins. Fixed worker
buffers travel through capacity-one lanes and are reused across prompt and
generated tokens. Cancellation, errors and panics disconnect the lanes and
physically join all children. Input/native/output admission survives that join;
the original shared cancellation state is checked again afterward. Only then
may a completed result escape the dispatcher.

Threaded responses add a `compute` object with schedule
`int8-output-row-team-v1`, `compute_threads`, `completed_projections`,
`completed_rows`, and `completed_worker_rows`. These report physically completed
work, not speedup or a numerical-fidelity certificate. Width 1 adds no such
object. Compact encoding retains its ordinary request identity and input policy.

Buffered and streamed generation and chat can combine the team with bounded layer-major
prompt prefill. `--prefill-rows` accepts 1 through 64 rows per prompt morsel:

```sh
fnlp candidate generate ./prompt.txt \
  --model ./local-int8-candidate.fnlpq --memory-mib 8192 \
  --compute-threads 4 --prefill-rows 8 --input-encoding safe-bpe-v1
```

One fixed team handles every prompt morsel and subsequent decode. Each prompt
projection debits all activation/output-row work once before dispatch; children
cannot renew it. Attention still appends and reads one causal KV row at a time,
both decoder passes retain their post-pass norm, and only the final prompt
position computes the language-model head. Insufficient batch capacity refuses
before native work or KV mutation; there is no silent serial fallback.

The simultaneous memory floor includes the model allowance, preparation,
ordinary coordinator-native buffers, additional coordinator prefill scratch,
sampler, output and all fixed child buffers before input/model IO. Children
receive their maximum prompt-row capacity before formation and reuse it for
both prefill and decode. Vocabulary-head buffers retain single-row capacity.
The same shared startup verifies the admitted width and batch workspace.

Omitting `--prefill-rows` keeps token-ordered prefill. Width 1 keeps the existing
serial path. Live token streams retain their sink and preparation charges until
every worker joins and the terminal frame has been delivered; only that frame
includes the physical compute receipt. See [streaming](candidate-streaming.md#persistent-int8-workers).
INT8 text batches and retained text jobs do not expose compute-team controls.
One-shot source, extraction and scored tasks also compose workers and prompt
prefill under their own admission contracts. The composed schedule has regression definitions, including an
explicit artifact-dependent parity test, but no measured speedup or full-model
equivalence claim.

## Admission and delivery

`--memory-mib` is mandatory. It configures the existing process ledger, not an
OS-level RSS limiter. The route selects the current-thread preset and one blocking
coordinator, with `N - 1` scoped children only when a wider compute team is
explicitly selected. It does not create a second scheduler or
run an unadmitted native forward. Weight loading and execution use the existing
hosted calls, cancellation/drain ownership and checked native work budgets.

The modeled preparation reserve defaults to 256 MiB and is acquired before
reading input or constructing metadata/tokenizers/plans. `--preparation-mib`
can increase it; a conservative input/staging/tokenizer floor is enforced.
`--max-weight-mib` defaults to 6144 MiB. Loading separately reserves 128 MiB of
tokenizer/metadata headroom, 64 MiB allocator headroom and a 64 KiB streaming
chunk. Native execution separately prices the context-derived KV/RoPE/scratch
payload, 32 MiB sampler capacity, 64 MiB allocator headroom and bounded output.
These are explicit modeled reservations, not measured allocation/RSS receipts.
An insufficient aggregate memory ceiling fails admission; allocations are not
made cheaper by changing a label.

Input reads stop after the requested cap plus one byte, without consuming the
rest of an oversized pipe. Metadata inspection precedes prompt compilation;
weight materialization begins only after a valid bounded plan exists. The
metadata reader is dropped before loading. All retained model identity facts
are compared after the independent load to detect identity changes between
opens; the host also compares resident-model identity to the sealed plan.
This is not a publisher-authenticity guarantee or a replacement for unresolved
secure activation authority.

`--timeout-seconds` is a cooperative wall-time allowance including input,
preparation and loading. Remaining time, rather than a fresh full timeout, is
passed into each hosted stage and checked before publication. Blocking input,
metadata I/O and portions of loading are not preempted. Native checkpoints have
the separately named `--max-checkpoints` allowance. Artifact inspection and
loading have separate finite checkpoint ceilings derived from the checked
artifact file size. No signal-handler or hard-latency claim is made.

Successful output is one newline-terminated JSON object containing explicit
candidate evidence metadata and the existing typed INT8 chat result, including
complete model-work counters. The whole object is staged through a bounded
writer before stdout receives any bytes. The hosted output guard and preparation
charge survive serialization, write and flush. Parser/model/runtime diagnostics
use closed messages and do not echo paths, prompts, token strings or nested
exception details. A broken pipe or failed flush returns failure; transport may
already have received a prefix, but that is never reported as successful task
completion.

## Validation status

The implementation includes model-free command, option, input, control-registry,
identity-planning and output-delivery regression sources. The planner tests use
the real embedded tokenizer and template; no test fabricates a successful native
inference result. Compilation, Rust test execution, model-present inference,
performance measurement and controller DSR qualification were not performed in
the implementation environment. The controller remains responsible for the
validation flow specified in `WIRING.md`.

Team-specific regression definitions cover independent numerical row goldens,
selected-row ordering and idle workers, exact model/kernel binding, nonrefundable
native debit, one-time formation, shared checkpoint exhaustion, cancellation
during formation/in-flight work/join, worker and coordinator panic drain,
complete memory admission, and unchanged serial framing. Scoped protocol tests
use tiny projection-only fixtures under `asupersync-census`; they do not stand
in for whole-model parity or performance measurements. They remain unexecuted
pending the repository's authorized validation checkpoint.

Private-prefix sample regression definitions cover exact prompt/role reconstruction,
addressed sample identity, cold/prefix finalizer separation, all five aggregate
native-work axes, nonrenewable checkpoint shares, complete result storage,
unsupported-option refusals and typed cancellation. These definitions remain
unexecuted; they do not establish model-present parity or performance.
