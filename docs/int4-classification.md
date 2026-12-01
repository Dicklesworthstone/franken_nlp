# Grouped-INT4 finite-label classification

The candidate INT4 path connects the existing pinned raw-text classification
compiler to grouped-INT4 execution, the charged `NlpEngine` host and the
`fnlp candidate source-int4 classify` command. It remains a non-certified
candidate, not a calibrated classifier or canonical FNLPQ format.

## Command-line execution

To score a plain UTF-8 document against label IDs, pass `--labels`. Use
`--multi` when a document may have several independent labels.

```sh
fnlp candidate source-int4 classify --source-dir model --source-manifest manifest.json \
  --memory-mib 8192 --labels billing,shipping,returns ticket.txt
```

The same flags work with `classify-map` for documents that span multiple
contexts, and with the snapshot input options. Both paths use the existing
classification planner, scoring policy and resource limits. For labels with
descriptions, custom thresholds or commas in the label text, use JSON.

A classification request uses the same JSON contract as `fnlp candidate classify`:

```json
{
  "document": "Please refund the duplicate invoice.",
  "labels": [
    {"id": "Billing issue", "description": "Invoices and payment problems"},
    {"id": "Refund", "description": "Requests to return a payment"}
  ],
  "mode": "multi_label",
  "policy": {
    "minimum_candidate_weight_ppm": 600000,
    "minimum_margin_ppm": 200000
  }
}
```

`mode` defaults to `exclusive` and `policy` defaults to zero thresholds. Labels
and descriptions are data, not privileged instructions. Request JSON cannot
supply a model identity, budget, EOS, scoring mode, work receipt or sampling
policy. Duplicate keys, unknown fields, duplicate labels and malformed requests
are refused before model loading. Omitting the path or passing `-` reads stdin.

```sh
fnlp candidate source-int4 classify request.json \
  --source-dir /models/nanbeige-source \
  --source-manifest /models/pinned-source-manifest.json \
  --memory-mib 8192 --group-width 128 --context-tokens 2048

fnlp candidate source-int4 classify request.json \
  --snapshot /models/nanbeige-g128.int4snap \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256_FROM_TRUSTED_CONVERSION" \
  --memory-mib 8192 --group-width 128
```

These use the existing source/snapshot loader and require `asupersync-runtime`.
The memory values are example ledger ceilings, not measured RSS requirements.
Source mode can add `--save-snapshot NEW_FILE`; snapshot mode requires an
independent content pin and cannot fall back to source conversion. Saving occurs
only after complete planning and all work-axis checks. Existing destinations and
failed partial files are preserved, and a successful save survives a later task
failure. The snapshot format and trust contract are unchanged.

Classification-specific flags are `--max-candidate-tokens` (default 16,
INCLUDING scored EOS), `--max-result-bytes` (default 1048576), and whole-request
ceilings `--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates`. The native group-dot ceiling counts each matrix's
actual groups, including tail groups; it is not an INT8 row count. All heads must
fit, not just the first head. Native context holds only the largest live head,
while compute allowances cover the complete bundle.

`--preparation-mib` defaults to 512 for this task. Its floor includes repeated
prompt/IR storage bounded by aggregate forward positions, not just input bytes.
Increasing that forward ceiling can require increasing preparation and process
memory. The host charges the complete allocated KV capacity and output, but no
sampler. Generation controls such as `--seed`, `--stop`, `--logprobs`,
`--max-new-tokens` and `--max-output-bytes` are rejected, even
when explicitly supplied with default values. Use the scored-task flags instead.

`--prefill-rows N` explicitly groups each scoring head's prompt into at most
1 through 64 rows per native pass. Continuation scoring, EOS, probability
denominators, work totals and the completed result remain unchanged. Extra
scratch is admitted once and reused across independent heads; the host holds
it through physical completion. Omitting the flag keeps sequential prompts.
See [INT4 prefill](int4-prefill.md) for memory, cancellation and qualification
boundaries. This option currently applies to the one-off classify, sentiment
and judge commands; scored corpus and retained-job workflows remain serial.

`--cohort-heads N` instead executes every head simultaneously, up to the explicit
1..64 head ceiling. It admits the sum of their KV capacities and retains the
same independent label scoring and finalizer. It cannot be combined with
`--prefill-rows`; a task exceeding the declared head ceiling refuses before
model loading. See [INT4 scoring cohorts](int4-scoring-cohorts.md) for complete
memory and output semantics.

The command emits one completed source-candidate JSON envelope. Its `output`
is the complete `Int4ClassificationRun`; provenance retains the existing
`real-source-current-candidate-int4` scope and `non_authoritative` evidence
label. Model content and group width derive from verified resident weights.
No source paths, private prompt digests or arbitrary loader diagnostics are
published. No label result is published before every head and finalizer succeeds.

## Classification over complete documents

`fnlp candidate source-int4 classify-map` accepts the same JSON request and
classifies every chunk of a document that exceeds one native context. Chunks
form a lossless partition of the original UTF-8 text, with byte and Unicode
scalar ranges. The pinned prompt compiler calculates the source capacity for
the supplied label codebook and every independent yes/no head. The complete
partition and all native work are checked before the first forward pass.

```sh
fnlp candidate source-int4 classify-map request.json \
  --snapshot /models/nanbeige-g128.int4snap \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256_FROM_TRUSTED_CONVERSION" \
  --memory-mib "$MEMORY_MIB" --group-width 128 --context-tokens 2048 \
  --max-chunks 64 --minimum-classified-coverage-ppm 1000000
```

The explicit `--source-dir` plus `--source-manifest` route is also supported.
An optional `--save-snapshot NEW_FILE` requires complete document planning
before creating the snapshot. One JSON object represents one complete source;
use `-` or omit its path for stdin. The default request ceiling is 1 MiB,
including JSON and label metadata. Generation controls and the single-request
`--prefill-rows` and `--cohort-heads` options are rejected.

| Document option | Default | Meaning |
| --- | ---: | --- |
| `--max-chunks` | 64 | Refuse a larger partition; never truncate the source |
| `--max-chunk-bytes` | Complete input cap | Optional additional bound below exact prompt capacity |
| `--max-tokenizer-calls` | 8192 | Bound the complete partitioning work |
| `--max-result-bytes` | 1048576 | Complete native result for each chunk |
| `--max-retained-result-bytes` | 67108864 | Sum of retained chunk results |
| `--max-map-result-bytes` | 16777216 | Complete semantic document result |
| `--minimum-classified-coverage-ppm` | 1000000 | Original-scalar coverage needed for an aggregate decision |
| `--cohort-chunks N` | Omitted: serial | Execute complete chunks together within the explicit native head ceiling |

Every chunk retains its exact full-vocabulary sequence scores, candidate
weights and classified/abstained decision. The `output.aggregate` is separately
labeled `classification-source-scalar-mixture-v1`: it weights each chunk by
its original Unicode scalar count, including abstained chunks. Exclusive
classification mixes the same complete label set across chunks. Multi-label
classification computes an independent yes/no mixture and coverage for each
label; one label cannot authorize another label's decision.

An aggregate decision requires both the requested coverage and the original
candidate-weight/margin policy. These mixtures are uncalibrated descriptive
scores. The output explicitly sets `single_context_equivalence:false`; it
does not claim that chunk aggregation reproduces full-context inference.

The serial path reuses one native KV cache. All five work ceilings cover the
entire document and all heads; they are never replenished per chunk. The
shared CLI/host memory quote includes all retained plans, native state, result
frontiers and complete publication before input is read. Preparation defaults
to 1024 MiB; its declared allowances and the chosen memory ceiling can refuse
large shapes before execution. These are ledger bounds, not measured RSS.
Any failed chunk yields no document result. Serialization finishes under the
same deadline before writing begins, and memory guards remain owned through
the physical write and flush.

### Native chunk cohorts

Add `--cohort-chunks N` to run windows of complete chunks through the native
shared-projection decoder. Each chunk keeps its own KV state and the original
classifier finalizer. Exclusive classification has one head per chunk,
regardless of its label count. Multi-label classification has one independent
yes/no head per label per chunk. The requested window must satisfy:

```text
1 <= N <= 64
N <= --max-chunks
N * heads_per_chunk <= 64
```

For example, a four-chunk window permits up to sixteen independent labels;
an exclusive classifier can use all 128 supported labels within its single
codebook head. `--cohort-chunks 1` still executes a multi-label chunk's heads
together, so it accepts at most 64 labels. Omit the option to retain serial
execution and its existing support for 128 sequential label heads.

```sh
fnlp candidate source-int4 classify-map request.json \
  --snapshot /models/nanbeige-g128.int4snap \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256_FROM_TRUSTED_CONVERSION" \
  --memory-mib "$MEMORY_MIB" --group-width 128 --context-tokens 2048 \
  --cohort-chunks 4
```

The complete requested window's head count is checked after strict request
parsing and before source conversion, snapshot loading or snapshot creation.
An oversized request fails even if the document would fit in fewer chunks;
the command never silently reduces the requested window or retries serially.
The final window may contain fewer chunks because the complete partition has
ended. All future windows, identities, work and context capacities are checked
before native execution begins. An optional snapshot save first uses the same
exact all-window admission path, including per-chunk summed KV and complete
native/workspace bounds, before creating the requested file.

The pre-input memory quote covers the largest valid label geometry for the
requested window because the JSON mode and labels have not yet been read.
It includes simultaneous KV, native scratch, all retained plans, the complete
window result frontier and final publication. This can require a higher
memory ceiling than the serial route. The five native work ceilings still
cover the whole document; a new window does not renew them.

The complete native window has a separate 64 MiB result ceiling, including
4096 bytes of framing. Consequently, `N * --max-result-bytes + 4096` must not
exceed 67108864. With the default 1 MiB per-chunk cap, a requested 64-chunk
window refuses before input access. Set a smaller explicit cap, such as
`--cohort-chunks 64 --max-result-bytes 524288`, when that shape is appropriate.
Every chunk must still fit its complete result cap; no result is truncated.

The response keeps the same complete semantic result under `output` and adds
a sibling `cohort` object containing `schema_version`, `execution`,
`max_chunks`, `chunk_cohorts`, `group_steps` and `projection_groups`. These
fields describe physical grouping, not task quality or measured speed.
Serial responses omit `cohort`. Chunk order, original source ranges,
full-vocabulary scores, abstention policy and the named aggregate estimator
use the same implementations in both schedules. Any failed window prevents
publication of the entire document result.

Embedders can call `NlpEngine::map_int4_classify_cohorts` with an explicit
window size. `Int4ClassificationMapHostConfig::cohort_requirements` supplies
the complete checked memory quote for the declared heads and chunks. Its task
workspace is already included in `memory.input_bytes`. The per-chunk task KV
budget must cover all of that chunk's simultaneous heads. Changing that task
budget changes the compiled task identity; parity comparisons should use the
same prepared task and budget in both schedules. The CLI fixes that logical
authority at the declared maximum of 128 labels for serial execution and
every cohort width, so selecting a schedule alone does not change TaskIR.
The physical quote still reserves one serial cache or the complete admitted
cohort window, according to the selected schedule. The
[complete-document guide](native-classification-map-int4.md) describes the
scoring, aggregation and validation scope in detail.

## Explicit integer kernels

`source-int4 classify`, `generate` and `chat` also accept `--kernel ID`. The
default is `s_scalar_i32`. A requested non-scalar kernel is checked against the
actual CPU before input, model loading or snapshot persistence; an unsupported
request fails instead of silently selecting scalar or another instruction set.
There is no `auto` option, environment-driven override or measured-winner claim.

The IDs are the existing native implementation identifiers:

| Family | Exact IDs |
| --- | --- |
| Scalar | `s_scalar_i32` |
| x86 AVX2 | `x3a_avx2_low7_high_bit`, `x3b_avx2_widened_i16` |
| x86 VNNI | `x2_avx_vnni`, `x1b_avx512_vnni_ymm`, `x1a_avx512_vnni_zmm` |
| AArch64 | `a2_dotprod`, `a3_autovec`, `a1_smmla` |

For example, on a host supporting the requested AVX2 implementation:

```sh
fnlp candidate source-int4 classify request.json \
  --snapshot /models/nanbeige-g128.int4snap \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256_FROM_TRUSTED_CONVERSION" \
  --memory-mib 8192 --group-width 128 --kernel x3b_avx2_widened_i16
```

The private admission record retains the actual checked executable handle and
passes that exact handle into the existing hosted engine. This changes only
the integer reduction implementation, not the model fingerprint, group layout,
floating epilogues, scoring or generation policy. The same group scratch,
algorithmic-work counters and memory ceilings apply. Sequential prefill and
head scheduling are unchanged; choosing a kernel does not enable batching.

Non-scalar responses add `integer_kernel` to the outer candidate envelope,
derived from the checked handle. It is physical-execution metadata, not a
packing identity, speed measurement or qualification receipt. Scalar responses
omit the field, including when scalar is explicitly selected. The complete
guarded task result stays under `output`; snapshots and their independent pins
remain portable between supported kernel selections.

## Task and host API

`tasks::classify::grouped_int4::Int4ClassificationPlanner::for_model` builds a
pinned planner from an actual `Int4ModelIdentity`. Obtain it from a source-
converted or independently pinned snapshot-loaded `ResidentInt4`. The factory
owns the pinned tokenizer/control/template setup, not a second model loader.

```rust,ignore
use franken_nlp::tasks::classify::grouped_int4::Int4ClassificationPlanner;
use franken_nlp::native_engine::int4::PackedInt4Kernel;

// The existing host and resident model share one resource domain. Admit
// preparation storage before constructing the planner/request and retain it
// through serialization, write and flush of the guarded result.
let planner = Int4ClassificationPlanner::for_model(
    model.model_identity(), task_ceiling, classification_limits,
)?;
let prepared = planner.plan_with_control(&request, &mut preparation_control)?;
let output = host.execute_int4_classify(
    &model, prepared, native_limits, PackedInt4Kernel::scalar(), cancellation,
)?;
// Borrow output.result() and retain output through delivery.
```

Embedders managing their own execution context can use
`ClassificationPlanner::plan_int4_with_control`. The context must already match
an actual model and explicitly select INT4. The compiler never repairs a BF16
or INT8 identity. Execution rechecks source revision, candidate format, group
recipe, content fingerprint and packed-layout identity against resident weights.
The prepared type cannot be coerced to an eager/INT8 plan or deserialized from
caller-provided native scores.

## Classification and finite-language semantics

Exclusive classification scores the entire opaque-code language, restores
original UTF-8 label IDs and applies candidate-weight/margin abstention policy.
Multi-label classification runs independent yes/no heads: several labels may be
included, and positive weights are not normalized against other labels. Both
modes use full-vocabulary denominators at every scored prefix and append and
score exactly one EOS per candidate. These are complete sequence scores, not
sampled responses or selected-token logits mislabeled as full probabilities.
A failed head is not a successful abstention or partial label list. Weights and
thresholds remain explicitly **uncalibrated**; no accuracy claim is implied.

The exact-token `native_engine::strict_int4::scoring::Int4CandidatePlan` also
supports trie-conditional and three sequence-score modes. These are different
score spaces, not interchangeable optimizations. That leaf requires its host to
bind the prompt/language/model identity; raw-text classification supplies the
composition and intentionally uses only full-vocabulary scoring.

The shared `CandidateScorer` owns probability, EOS and traversal semantics.
Native execution prefills once, forwards every unique continuation prefix once,
and backtracks by rewinding all 44 completed KV slots. Rewinds invalidate
stale descendant hidden state; they never retain an unpriced hidden/KV table or
replenish compute allowances. Attention is priced at actual branch depths.
Group dots use `ceil(K / group_width)` per matrix and MACs use logical, unpadded
K. Sequential heads reuse one context but sum all computation before execution.
Counters describe algorithmic work, not measured instructions or speedups.

## Lifetime, cancellation and output

The existing resource host checks the resident-model domain and reserves KV,
workspace, allocator allowance and complete result storage before dispatch.
The model and native guards remain in the blocking closure through physical
completion. Cancellation does not pretend to preempt a native operation or
release memory while it runs. CLI input, loading, planning, persistence and
execution share one cooperative deadline; classification planning checkpoints
also observe that deadline. Loading, persistence and native execution have
separate explicit checkpoint allowances, never refreshed per head.

A successful output guard retains result storage through delivery. The CLI's
typed completion wrapper borrows that guarded result for serialization instead
of making an unguarded JSON copy. Preparation and result reservations remain
live through write and flush. Native accounting, semantic completeness,
output-size and final cancellation checks precede success. An oversized result
or failed output write is an error, not a partial classification success.

Embedders must separately admit tokenizer, input, planner and publication
storage. These modeled process-ledger obligations are not OS RSS limits. Each
completed native head clears its KV context; incomplete native work poisons the
session and the existing RAII cleanup clears the cache.

## Validation status

Regression sources cover synthetic shared-scorer differential replay, group-
aware schedules, candidate/EOS completeness, independent labels, profile and
identity separation, all compute axes, late cancellation, CLI source/snapshot
modes, wire refusal, unsupported controls and process-memory arithmetic.
Model-present tests require the pinned local source closure and controller
admission. Synthetic tests are not full-model inference evidence.

Kernel regression sources check all nine canonical IDs on all three commands,
real-host admission or refusal before IO, unchanged memory/option contracts,
and optional physical metadata. An explicitly ignored full-model CLI test
compares source/scalar classification with snapshot/SIMD classification, then
checks completion of an independent multi-label bundle using the same snapshot.
It requires `FNLP_INT4_TEST_SOURCE_DIR`, `FNLP_INT4_TEST_SOURCE_MANIFEST`,
`FNLP_INT4_TEST_MEMORY_MIB`, an available non-scalar `FNLP_INT4_TEST_KERNEL`, and
`FNLP_INT4_TEST_CLASSIFICATION_SNAPSHOT` naming a NEW destination. It preserves
that snapshot even on later failure; it never deletes or overwrites a file.
The pin comes from the successful verified source conversion, never the file
being reloaded. This test has not been run.

The CLI addition was source-reviewed with independent memory-arithmetic checks.
Rust compilation, Rust tests, full-model execution, DSR, numerical qualification,
task quality and performance measurements were **not run**. No snapshot trust
requirement, canonical artifact gate or release qualification is weakened.
