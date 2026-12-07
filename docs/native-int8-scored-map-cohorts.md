# Complete-document INT8 classification and sentiment chunk cohorts

The candidate INT8 classification and dimensional-sentiment maps can execute
multiple complete source chunks through shared native layers. Every chunk keeps
all its independent heads, original source coordinates and existing semantic
finalizer. The complete-document reducer then receives those results in source
order.

This implements the batched-map path described in plan sections 6.7, 7.4, 7.5
and 7.10. Source review and regression definitions are present. Compilation,
executable tests, native model parity, task quality and performance remain
pending the controller-selected production DSR and model gates. No throughput
or model-equivalence claim follows from the implementation.

## Classification

Save a strict request as `classification-document.json`:

```json
{
  "document": "The invoice lists the wrong total.\nThe application also crashes during checkout.",
  "labels": [
    {"id": "billing", "description": "Invoices, payments and charges"},
    {"id": "technical", "description": "Software errors and technical support"}
  ],
  "mode": "multi_label",
  "policy": {
    "minimum_candidate_weight_ppm": 700000,
    "minimum_margin_ppm": 100000
  }
}
```

Select an explicit local current-candidate INT8 artifact and a process memory
budget suitable for the declared model and task:

```sh
fnlp candidate classify-map classification-document.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --context-tokens 2048 --max-chunks 64 --max-labels 2 \
  --cohort-chunks 2 --compute-threads 4
```

The classification modes retain their existing meanings:

- `exclusive` has one complete finite-label head per chunk.
- `multi_label` has one independent binary head per label per chunk. Labels do
  not compete in a cross-label softmax.
- Both keep full-vocabulary sequence scoring and scored EOS.

`--max-labels` declares the maximum accepted taxonomy size before private
input is read. It accepts 1 through 128 and defaults to 128. Set it to the
largest taxonomy the invocation needs. With a ceiling of two labels and a
two-chunk window, conservative native admission prices four heads; the default
ceiling prices up to 64. The input parser and planner refuse excess labels
instead of shrinking the taxonomy. The same label ceiling is available to
`classify-corpus`, whose chunk schedule remains sequential.

## Dimensional sentiment

Save a strict request as `sentiment-document.json`:

```json
{
  "document": "The first shipment arrived promptly.\nSupport never explained the delayed replacement.",
  "axes": ["valence", "approach"],
  "policy": {
    "minimum_peak_weight_ppm": 600000,
    "maximum_normalized_entropy_ppm": 700000
  }
}
```

```sh
fnlp candidate sentiment-map sentiment-document.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --context-tokens 2048 --max-chunks 64 \
  --cohort-chunks 2 --compute-threads 4
```

Each selected axis remains an independent five-bin candidate language. Omitting
`axes` selects valence, arousal, dominance and approach. The CLI retains its
existing full-vocabulary score mode. Library callers can also use the existing
trie-conditional and sum-logit, mean-logit or terminal-logit sequence score
spaces. Cohort accounting derives projection counts from the actual sealed
candidate schedules, so selected-row modes do not inherit a full-vocabulary
denominator.

The source-scalar-weighted mixtures remain descriptive and uncalibrated.
They are not a full-context model posterior or a psychological measurement.
Coverage, abstention, variance and the original peak/entropy policy retain the
existing complete-document reducer's definitions.

## Width, resources and failure behavior

`--cohort-chunks N` accepts 1 through 64 and cannot exceed `--max-chunks`.
Omitting it keeps the existing sequential-head schedule. Explicit width 1
executes all independent heads within one chunk as a native cohort; it is not
normalized to omission.

Every **actual window** must fit at most 64 simultaneous heads:

| Task | Heads in a full requested window |
|---|---|
| Exclusive classification | `chunks` |
| Independent multilabel classification | `chunks × labels` |
| Dimensional sentiment | `chunks × axes` |

For example, three multilabel heads across 21 chunks fit 63 rows; the same
three heads across 22 chunks exceed the ceiling. Four sentiment axes across
16 chunks fit 64 rows. A final shorter window is checked using its actual
geometry. The implementation does not drop heads, lower the requested width
or switch to serial execution when a real window is too wide.

The capacity quote can cap its maximum physical allocation at 64 rows because
larger actual windows are invalid. This does not authorize an overwide request.
Exact preflight checks every future window, including a later window requiring
more KV or workspace, before the first native call. The CLI performs this
artifact-bound planning before weight materialization.

Each original chunk's task KV allowance covers the **sum** of its independently
resident heads. The process also owns the aggregate window's KV, RoPE and native
scratch, retained source and plans, cursor workspace, complete intermediate
results and final publication staging. Fixed worker storage is a separate
charge derived from admitted head rows and worker width.

Complete chunk outputs can coexist before final serialization refuses a tight
outer cap. Admission therefore prices their original independent output caps
without clamping them to the final cohort cap. Output limits never grant extra
native work or permission to omit a chunk. The complete native window result,
including framing, must fit 64 MiB. At very large widths, lower the declared
per-chunk `--max-result-bytes` if its product with the width plus framing would
exceed that ceiling; the implementation will not lower it automatically.

The five whole-document counters remain cumulative across all windows:
forward positions, projected logits, attention pairs, projection dot products
and projection multiply-accumulates. A new cohort does not renew an allowance.
A failed or cancelled chunk returns no complete document result. Original
source coordinates, complete work accounting and result ownership are verified
before publication.

## Encoding and physical execution

Both routes support the existing explicit compact encoder:

```sh
fnlp candidate classify-map classification-document.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --max-labels 2 --cohort-chunks 2 --compute-threads 4 \
  --input-encoding safe-bpe-v1
```

The selected byte-preserving policy applies to source probes and every final
chunk/head plan. A bounded tokenizer ledger spans each complete preparation;
it is never reset between chunks. CLI preflight and owned hosted reconstruction
each perform a complete preparation under the same fixed policy. Their ledgers
are separate, and the receipt reports the completed preparation's work.
Compact encoding changes prompt tokens and makes no numerical-parity,
quality or speed claim.

`--compute-threads 2..=64` reuses one persistent numerical team across all
windows. One thread uses the coordinator route. Worker owners and native
claims remain outside the borrowed numerical callback until physical join,
including cancellation, errors and unwinding.

These finite scoring cohorts advance one position per active head per grouped
step. They cannot combine with packed prompt `--prefill-rows`; the parser and
runtime reject that combination before private IO. Corpus and durable-job
commands do not inherit `--cohort-chunks`.

## Result framing

The existing semantic map stays under `output`. Cohort execution adds separate
physical metadata:

```json
{
  "output": {"chunks": [], "aggregate": {}},
  "cohort": {
    "schema_version": 1,
    "execution": "portable-int8-classification-chunk-cohorts-v1",
    "max_chunks": 2,
    "chunk_cohorts": 3,
    "group_steps": 100,
    "projection_groups": 20
  }
}
```

This fragment illustrates field placement; it is not a valid complete result
or a benchmark. Sentiment uses
`portable-int8-sentiment-chunk-cohorts-v1`. The optional `compute` receipt
remains separate. Omitting cohorts omits this extra record.

Private process-local seals bind the physical width and counters to the
original source and nested complete semantic result. They are neither printed
nor reconstructible from serialized output. Transplanting a separately valid
result with identical public scores cannot replace the original owner.

The CLI retains result and staging guards through write and flush. Its original
cooperative deadline spans input, artifact inspection, planning, loading,
execution, reduction and publication; blocking IO is not preempted.

## Library entrypoints

| Family | Method |
|---|---|
| Classification, byte input | `NlpEngine::map_int8_classify_cohorts` |
| Classification, explicit encoding | `NlpEngine::map_int8_classify_cohorts_with_encoding` |
| Classification, persistent team | `NlpEngine::map_int8_classify_cohorts_with_threads` |
| Sentiment, planner-owned encoding and score space | `NlpEngine::map_int8_sentiment_cohorts` |
| Sentiment, persistent team | `NlpEngine::map_int8_sentiment_cohorts_with_threads` |

Classification accepts the owned request, base execution identity,
`Int8ClassificationMapHostConfig`, width and explicit kernel. Its
encoding/team methods additionally accept the selected encoding and thread
count. Sentiment accepts the owned request, `Arc<SentimentPlanner>`,
`Int8SentimentMapHostConfig`, width and kernel; its planner fixes encoding and
score space.

Both configs expose `cohort_requirements` and
`cohort_requirements_with_max_heads`. Use the latter only with a bound derived
from the fixed request policy. Hosted execution independently derives the
actual head count and validates every prepared window. The returned quote
exposes `memory`, `max_heads`, `task_workspace_bytes` and
`max_cohort_output_bytes`; `memory.input_bytes` already includes task workspace
and must not be charged twice.

The pure sentiment
`Int8SentimentMapMemoryLimits::cohort_requirements(task, planning, mapping, width)`
is also available without the runtime feature, allowing the CLI and library to
share the same pre-input resource contract.

Prepared classification and sentiment maps expose
`preflight_cohorts_with_control` and `execute_cohorts_with_control`.
Their preflight metadata exposes `verify_completed_cohorts_with_control`.
These lower-level calls require the caller to admit the quoted ownership.

Hosted results are `HostedOutput<Int8ClassificationMapCohortRun>` or
`HostedOutput<Int8SentimentMapCohortRun>`; team methods return the corresponding
`HostedInt8TeamResult<T>`. Keep the returned guard alive during processing and
serialization. Embedders control their own external writes, flushes and
publication deadlines.
