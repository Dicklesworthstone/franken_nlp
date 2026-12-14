# Process-hosted current-candidate INT8 execution

With `asupersync-runtime`, `NlpEngine` now connects its real process resource
host to local candidate loading and native task execution:

- `load_current_candidate_int8(path, limits, cancellation)` creates a charged,
  shared `ResidentInt8` from the existing streamed candidate loader.
- `load_pinned_candidate_int8(file, expected_file_sha256, limits, cancellation)`
  consumes a caller-owned `std::fs::File` and its independent raw SHA-256 pin,
  with file preflight and materialization inside the same admitted host call.
- `execute_int8_chat(model, prepared, request_seq, native_limits,
  max_sampler_bytes, cancellation)` executes a `PreparedInt8Chat`, covering
  both generation and multi-turn chat.
- `execute_int8_chat_with_threads(model, prepared, request_seq, native_limits,
  max_sampler_bytes, kernel, compute_threads, cancellation)` uses one persistent
  output-row team for a complete buffered generation/chat request.
- `execute_int8_source_with_threads(model, prepared, vocabulary, source_limits,
  kernel, compute_threads, cancellation)` reuses the same team mechanism for
  NER, keyphrases, cited summarization and supplied-passage QA.
- `execute_int8_extract(model, prepared, vocabulary, native_limits,
  mask_limits, max_mask_node_visits, cancellation)` executes an
  `Int8ExtractPlan` with its existing schema/source finalizer.

These are real native library routes, not calls to a fake model or a second
runtime. They do not open a public model-backed CLI, install or activate a
catalog, ratify OQ-31, authenticate a publisher, or award numerical/task quality.
The current-candidate loader retains its explicit non-authoritative grade.
Prepared plans, their pinned tokenizers and extraction vocabularies are supplied
by the caller; existing preparation allocations are not secretly accounted as
new allocations made by the host. Their ownership remains explicit.

## Caller-owned model store files

An embedding application can supply a read-only file handle from its own model
store and a separately trusted **raw SHA-256 of the complete file**. This is the
ordinary `fnlpq_file_sha256` identity; it is distinct from the domain-framed
file digest, logical-model digest and source-root digest. The library consumes
that handle directly and keeps the same descriptor through preflight, tokenizer
binding and weight materialization. It performs no pathname lookup, download,
ambient cache selection or alternate-model fallback on this route.

```rust
let resident = engine.load_pinned_candidate_int8(
    store_file,
    expected_raw_sha256,
    load_limits,
    cancellation,
)?;
let request_model = resident.clone();
assert_eq!(request_model.expected_file_sha256(), Some(expected_raw_sha256));
```

Process weight, metadata, streaming and cleanup reservations precede every
descriptor read. Denied admission or a pre-cancelled request drops the supplied
handle without scanning it. The current candidate reader still validates its
stored sections, logical identities and frozen model/tokenizer contracts; a
matching file digest does not bypass those checks. A mismatched external pin
returns typed `ArtifactBridgeError::FileDigest { expected, observed }` before
model materialization.

The raw file identity is checked at source construction and again before and
after tensor materialization. Stable same-size edits are therefore detected at
those boundaries, even if the opened metadata still describes the old bytes.
The caller must keep the backing file immutable until loading returns and must
not concurrently seek or read a cloned descriptor sharing its cursor. Holding
the file protects against pathname replacement; it does not prevent another
writer from changing its contents or provide an operating-system immutable
snapshot. After success the resident owns materialized weights and no longer
requires the source descriptor.

`pinned_candidate_load_checkpoints(file_bytes)` quotes the finite whole-load
checkpoint allowance including all three additional file-pin scans. The same
caller cancellation, deadline and checkpoint allowance cover preflight,
hashing, tokenizer binding, materialization and completion; no scan renews that
allowance. Cancellation during a synchronous file failure is checked at the
failure boundary, and an already observed cancellation retains its original
kind. Whole-file hashing uses bounded chunks rather than an artifact-sized
allocation.

For callers that need to inspect metadata first,
`CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint` constructs
the retained checked source, and `load_checked_current_candidate_int8` transfers
it into the host. Such caller-side inspection needs the caller's own memory
and cancellation authority. The source and resulting `ResidentInt8` expose
`expected_file_sha256() -> Option<[u8; 32]>`: path-based construction returns
`None`, while a supplied pin remains `Some` across every shared resident clone.
Cloning retains the original one weight allocation, ledger charge and resource
host lease. This candidate API does not authenticate a publisher, install or
activate a catalog, or qualify the full FrankenOS model-store contract.

## Runtime and physical lifetime

Use an already installed `EngineResources` host with exactly one blocking
coordinator. The default entrypoints retain the serial native INT8 baseline.
The configured runtime can still have its separately counted scheduler workers;
no new runtime or ad-hoc thread pool is constructed. Each default serial call enters one
`Cx::spawn_blocking` closure and one coordinator-only `Cx::scoped_cpu(0)` scope.
The native callback receives a checkpoint-only restricted context, and its
ambient context is restricted as well. Re-entry from a synchronous call or
native callback refuses before new reservations or nested runtime entry.

The async wrapper's join and the closure's physical completion are different
observations. A capacity-one, closure-owned handoff retains the native outcome.
On wrapper cancellation, the caller marks the registered closure as outstanding
and waits for that handoff before returning. Captured buffers/reservations drop
before an unstarted discarded closure signals completion. Native errors, scoped
errors, wrapper errors and cancellation attribution are retained separately;
panic payload strings are not copied into the public error's Display/Debug.
The process's configured panic hook is not replaced or suppressed.

This uses the existing runtime's request context/root task ownership. It does
not claim a separately certified per-request region or the full OQ-28/OQ-29
lifecycle certificate. No scope/tree gate is closed by adding these methods.

### Explicit persistent projection teams

`execute_int8_chat_with_threads` admits widths 2–64 against the installed
`scoped_cpu_children_per_coordinator` envelope, with one coordinator plus
`compute_threads - 1` children. It crosses the blocking seam once and forms one
sealed `scoped_cpu` team for the complete request. There is no per-token or
per-projection spawn. The fixed worker payload can be quoted before execution
with `int8_chat_team_workspace_bytes`; native KV, scratch, sampler, output,
allocator and cleanup ownership are separate.

Workers borrow the same immutable validated weight view and checked kernel as
the coordinator. All seven decoder projections and the head partition output
rows. Each row keeps its serial numerical operations. Quantization, sequence
order, KV mutation, sampling and the sole nonrenewable native work ledger stay
on the coordinator. The whole projection is charged before dispatch. Selected
head rows retain their original ordering; an idle child acknowledges a command
without inventing row work. Any failed projection poisons the executor.

An outer admission bundle retains pending/committed KV, scratch, output and
lease ownership through physical join, even when native allocation or task
execution fails or panics. Capacity-one lanes disconnect before the scope joins
its children. A post-join checkpoint spends the original shared authority and
prevents a cancellation arriving during drain from being reported as success.
Returned `HostedInt8TeamResult` retains ordinary guarded output and exposes a
separate `Int8ComputeReceipt`; no result is returned while a worker is live.

For batched prompts, `execute_int8_chat_layer_major_with_threads` accepts
`Int8PrefillLimits` after the compute width and keeps the same team through
subsequent decode. Quote fixed child payload with
`int8_chat_prefill_team_workspace_bytes(compute_threads, max_batch_rows)`.
This is additional to the coordinator's
`Int8PrefillLimits::required_extra_scratch_bytes(max_batch_rows)` and ordinary
native reservations. Both prompt-row and thread capacities are fixed before
formation; worker buffers do not grow during execution.

All seven decoder BF16 projections batch across admitted prompt rows. The
coordinator validates and charges the complete M×N×K projection once, then
assembles each child's ordered output stripe. Each independent dot uses the
existing kernel and fixed epilogue. Causal KV append/read order and both
post-pass norms remain unchanged. The final language-model head retains a
single activation row; multirow head/f32 requests refuse. An executor without
sufficient batch capacity refuses before work or KV mutation.

The one-row dispatcher and its workspace quote remain compatible with existing
source-task callers. Streams and resident corpora retain separate entrypoints.
Regression definitions cover kernel tiers, batch/column tails, exact work,
all typed cancellations, stale replies, worker/coordinator panic and physical
drain. An explicitly ignored artifact test compares logits and all 44 KV slots.
These definitions remain unrun and establish no measured speedup, full-model
parity or completed runtime certificate.

`execute_int8_source_with_threads` uses the same fixed team with the original
`PreparedInt8SourceTask`, including its sealed full/selected-head policy and
compact encoding identity. It runs the existing constrained decoder and source
finalizer without changing grammar-mask or native-work authority. The outer
admission bundle also owns the transferred prepared task and vocabulary, so
their preparation charge survives child join alongside native reservations.
Callers must separately account for any preparation they retain themselves;
the candidate source CLI explicitly prices both coexisting owners. The result
type is `HostedInt8TeamResult<Int8SourceTaskRun>` and its guarded output remains
charged until the caller has finished delivery.

### Finite structured cohorts

Finite collections of prepared extraction and source tasks can share one
persistent projection team. Each plan occupies an independent causal row,
keeps its original grammar and source identity, and runs its original semantic
finalizer.

| Prepared collection | Coordinator method | Persistent-team method |
|---|---|---|
| Schema extraction | `execute_int8_extract_cohort` | `execute_int8_extract_cohort_with_threads` |
| NER, keyphrases, summaries and passage QA | `execute_int8_source_cohort` | `execute_int8_source_cohort_with_threads` |

Both team methods take the resident model, an owned vector of prepared plans,
an `Arc<ExtractionVocabulary>`, `SourceLimits`, the complete result byte cap,
an explicit `Int8Kernel`, the compute width and cancellation token, in that
order. They return `HostedInt8TeamResult<Int8ExtractCohortRun>` or
`HostedInt8TeamResult<Int8SourceCohortRun>`. Source cohorts can mix the existing
source-task kinds. Every plan must use the explicitly selected-row policy and
bind the admitted resident artifact; the host never repairs a foreign plan.

The collection must contain 1 through 64 rows. `compute_threads` is 2 through
64 including the coordinator, independently of row count, and must fit the
installed child envelope. Worker buffers are priced for the actual number of
resident rows using
`int8_chat_prefill_team_workspace_bytes(compute_threads, prepared.len())`.
This common quote prices numerical row capacity; these structured entrypoints
do not expose a packed prompt-prefill schedule.

`SourceLimits.native.context_tokens` and `max_mask_node_visits` remain
per-row ceilings. Admission sums all five native work axes, checks every
row's original KV authority and requires the complete result cap to cover all
original row result caps plus collection framing. The preparation reserve
covers the aggregate retained plans, vocabulary and variable grammar/source
state. Both coordinator and team methods additionally charge the **actual
transferred vector capacity**, context bookkeeping, token/cursor/mask storage
and simultaneous result/finalizer staging. Spare vector capacity is not free,
and optional worker memory supplements the native and result reservations.

The original vector, vocabulary, pending or committed native claims, output
reservation and lease remain in the outer owner through physical worker join.
The native engine releases its borrowed team before the compute receipt and
guarded result are formed. The complete collection returns only after every
row validates and the team joins; a failed later row or cancellation returns
no partial collection. Keep the returned result guard alive through the
embedding application's serialization, write and flush.

Seven added regression definitions cover transferred capacity, additional
workspace and overflow, worker row admission, late invalid rows, all eleven
cancellation causes, and owned input/result type contracts. Compilation,
executable tests, native parity, physical-drain qualification and performance
remain pending the controller-selected production DSR and model gates.

## Resource accounting

The loader reserves before constructing its tokenizer or materialized weights.
The caller explicitly supplies tokenizer/metadata and allocator headroom, while
weight and streaming payload caps come from `ArtifactLoadBudget`. A successful
resident model owns both storage and its committed ledger charge. `ResidentInt8`
clones share the same Arc and charge; copying or independently loading another
model pays separately. The model retains its resource-host lease after the
original loading `NlpEngine` is dropped.

Each task checks the actual resident model's name/revision/recipe/logical digest
against its sealed plan before native allocation. KV uses its own ledger class;
RoPE/reference scratch/sampler headroom and output use separate reservations.
Context-dependent payload requirements come from `Int8MemoryRequirement`.
The output reserve includes typed result/token payload and canonical staging.
Temporary storage drops before its committed charges. Returned `HostedOutput`
keeps the result charge until delivery/storage is finished; its serializer emits
only the result and there is no unguarded unwrap.

All claims are checked against the same process ledger. These are modeled
commitments, not an operating-system RSS limiter or a claim that caller-provided
allocator/preparation estimates were independently measured. Existing external
plans/vocabularies and other application allocations need the embedder's own
explicit reservation policy. Missing/zero overhead estimates and checked
arithmetic overflow refuse rather than constructing an unbounded private host.

## Cancellation and limits

`RunLimits` requires finite elapsed time, a finite checkpoint count and a
nonzero cleanup-memory reserve. Cleanup capacity is held separately through
physical drain; native compute cannot consume it. Time
includes the blocking-pool queue. Every native checkpoint and the final host
checkpoint consumes the same allowance; neither a task boundary nor an error
replenishes it. `CancellationToken` is explicit, cloneable caller state, with
first-cause-wins semantics. Native work still enforces its independent forward,
projection, attention, sampler and mask bounds.

Cancellation is cooperative. The existing file loader and native engine binding
have noninterruptible portions; a stopped load is observed before/after the
reader, not by abandoning its OS call or reporting cleanup before it finishes.
No p99 cancellation-latency bound is claimed. Finalization is checked again
before handing off success, and a cancelled wrapper cannot return a completed
native result as successful.

## Validation scope

The added unit cases exercise completion ownership, discarded queued captures,
output lifetime, cancellation-cause mapping, re-entry, identity comparisons and
memory arithmetic. A separate feature-gated integration target uses the actual
process runtime/blocking pool for missing-model failure, pre-cancellation,
reservation refusal and synchronous re-entry, checking drain and ledger balance.
It requires no model file and cannot produce an inference-success fixture.
Additional compact writer-envelope definitions cover read-only pinned files,
wrong raw/framed pins, same-size edits before and during materialization,
pathname replacement, exact cancellation on read failures and host admission
before descriptor access. An ignored real-model gate separately checks that
resident clones retain one weight charge, pin and host lease through the final
drop. It requires `FNLP_PINNED_INT8_MODEL`, an independently supplied raw
`FNLP_PINNED_INT8_MODEL_SHA256`, and a fresh controller-selected host process.
These definitions remain unrun and do not qualify model-store integration or
full resident lifecycle behavior by themselves.
Rust compilation/tests, controller DSR, real-model runs and performance
measurements were not executed in the implementation session.

## Whole-corpus methods with built-in admission

`NlpEngine::batch_int8_chat` accepts a shared `Int8ChatPlanner`, optional
`GenerationBatchArgs` defaults, `Int8BatchLimits`, `CorpusLimits`, and owned
reader/writer values. `NlpEngine::batch_int8_extract` takes an owned
`Int8ExtractionBatchPlanner`, shared `ExtractionVocabulary`, corresponding
`Int8ExtractionBatchLimits`, the same corpus envelope, and owned IO. Both take
a charged `ResidentInt8` and explicit `CancellationToken`.

Unlike the lower-level adapters, neither method asks the caller to implement
an admission trait. Both use a concrete admission provider backed by the same
`EngineLease` and process ledger. Each stream builds one native engine, then
retains its KV/workspace and the model/vocabulary across all documents. There
is one blocking crossing and one coordinator-only native scope for the entire
bounded corpus, not one per document. No neural batch-M, cache-sharing or
parallel-throughput claim is implied by resident stream execution.

`CorpusLimits` combines `NativeLimits`, the existing bounded `BatchLimits`,
an explicit preparation reserve and an explicit IO-buffer reserve. Both
reserves must be nonzero. A conservative checked staging model additionally
prices line/JSON copies, complete output-line staging and the epoch-ID tree.
Source/schema/TaskIR compiler memory and any whole-corpus reader or collecting
writer must be priced by the embedder; a cursor containing the whole input is
not assumed free. These remain modeled ledger commitments, not an allocator
interceptor or proof that unknown reader/writer/allocator behavior obeys a
measured RSS ceiling.

The stream's buffers and preparation reserve are owned together before the
pool admission. Per-document admission checks the actual resident model,
strict profile, full KV charge, sampler capacity and maximum result size. It
then reserves result storage in the real ledger. The output remains a live
reservation through allocation and final write/flush; because admission
precedes allocation, it does not falsely claim an allocation has committed.
The existing GuardedOutput drops result bytes before the reservation's explicit
abort/release. Corpus-wide KV and sampler storage are not charged again for
every item. Model and mask work retain their existing nonrefundable ledgers,
and epoch flush cannot renew wall-time/checkpoint limits or memory authority.

Readers and writers must be `Send + 'static`; they move into the real blocking
closure, so there is no unsafe borrowing across threads. They are dropped
before the completion signal. A discarded queued closure captures its complete
drop-ordered package rather than independently capturing buffer/guard fields.
The public API returns only the fixed-size `BatchSummary`, not an unaccounted
collecting writer. External sharing/retention performed by a caller-supplied
IO implementation remains that caller's responsibility.

A returned summary means the runner reached EOF and flushed its terminal
record; `summary.failed` still reports document refusals. `HostedError::Batch`
retains the actual `BatchRunError` and summary. Broken output is never retried
or followed by an invented error record. Runtime-wrapper failure or late
cancellation can still make the enclosing call fail after bytes were delivered;
those bytes are not retracted and no additional terminal record is appended.
Callers must check both host completion and per-document status. This is not
an exactly-once delivery, downstream acknowledgement or durable-job API.

Additional regression cases cover concrete admission inputs, profile/model
mismatch, complete KV/sampler accounting, output limits, checked corpus memory,
retained summaries, and discarded-closure capture order. The shared rejection
constructor now accepts either BatchCode or BatchFault, fixing the extraction
planner's incompatible call without discarding typed fault metadata. The
existing framing/runner body is otherwise byte-for-byte unchanged. These added
Rust cases also remain unexecuted in the implementation session.
