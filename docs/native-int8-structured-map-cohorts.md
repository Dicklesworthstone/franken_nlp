# Complete-document INT8 structured chunk cohorts

The native INT8 document planners can execute extraction, NER, keyphrases and
cited-summary chunks in shared-layer cohorts. Each row keeps an independent
prompt, causal KV state, grammar, task allowance and finalizer. The complete
original document is partitioned losslessly before inference; a failed later
window refuses the whole result.

This is candidate implementation. Source review and regression definitions do
not establish compilation, model parity, physical-drain qualification or a
throughput improvement. Closure requires the controller's clean-SHA
`production` DSR receipt and the named native/model/lifetime gates. The
production graph and DSR prerequisites remain separate blockers.

## Library entrypoints

| Task | Scalar coordinator | Persistent numerical team |
| --- | --- | --- |
| Exact-schema extraction | `NlpEngine::extract_int8_document_cohorts` | `NlpEngine::extract_int8_document_cohorts_with_threads` |
| NER, keyphrases, cited summaries | `NlpEngine::map_int8_source_cohorts` | `NlpEngine::map_int8_source_cohorts_with_threads` |

Both families accept the existing resident model, owned source, shared planner
and vocabulary, map configuration, explicit `Int8JsonSparseLimits`, kernel and
cancellation token. The team variant additionally accepts its total compute
thread count, including the coordinator. Its one persistent team spans every
chunk window; cohort width and thread count are independent.

For extraction, set `config.limits.mapping.reduction.map_batch_chunks`. For
source tasks, set `config.mapping.reduction.map_batch_chunks`. The width must be
1 through 64 and no greater than the declared document chunk ceiling. A short
final window retains its actual row count. These new methods opt into the
cohort schedule; existing serial methods keep their original behavior.

The source methods cover the existing `SourceMapTask` variants: NER,
keyphrases and cited summaries. Passage QA, neural synthesis, root-object
reconciliation and durable/corpus adapters require their own explicitly
composed entrypoints. The returned source document can be passed through the
existing independently verified entity-union reducer.

## Selected projection before admission

`Int8ExtractionBatchPlanner::plan_document_selected_with_control` and
`SourceTaskPlanner::plan_int8_map_selected_with_control` choose the bounded
selected-row policy before adding whole-document model work. The source
planner also exposes `preflight_int8_map_selected_with_control` for metadata
planning. This allows an exact selected projection allowance to be admitted
without first requiring the larger full-vocabulary work reservation.

`max_rows_per_step` ranges from 1 through 166144. Every legal token remains a
candidate: if the complete legal set exceeds the ceiling, decoding refuses
instead of pruning candidates. The selected policy, original source, task
options, schema and unused request ceilings remain bound to the prepared
request. A full-vocabulary or differently selected request cannot authorize
its completion.

Every actual window preflights all admitted identities, model bindings,
context/KV limits, mask work, native work and result bounds before the first
forward. Lower-level callers use the prepared map's
`preflight_cohorts_with_control` with authenticated model metadata and the
actual extraction vocabulary before materializing model weights.

## Simultaneous memory and whole-document authority

`ExtractionMapConfig::cohort_requirements` and
`SourceMapConfig::cohort_requirements` return a checked, input-independent
ceiling for the declared simultaneous window. Their memory-limit types are
`Int8ExtractionMapCohortMemoryLimits` and `Int8SourceMapCohortMemoryLimits`.
Prepared maps independently quote the componentwise peak over every actual
window, including the ragged final window.

The quote includes all simultaneous native contexts, native scratch and RoPE,
decoder/task workspace, and the complete transient per-row result envelopes.
A small final map-result cap cannot discount the larger transient result
allowances. It is additional to original source/schema preparation, retained
plans, full-document reduction, final output, allocator reserve and the
dispatcher-owned worker buffers. It is a modeled admission bound, not an RSS
measurement.

Each row's original task KV allowance still authorizes that row alone.
Whole-document native work, masks, exact-source verification and compact
tokenization ledgers do not renew when another window starts. The host checks
the actual peak against the declaration, then retains source, preparation and
native/reduction claims outside the team callback until physical join. The
returned guarded output retains its own charge through serialization and
delivery.

## Completion and exact source semantics

The result types are `Int8ExtractionMapCohortRun` and
`Int8SourceMapCohortRun`. Each has:

- `document`: the complete original map result, in source order;
- `cohorts`: actual cohort/chunk counts, shared decoder steps, planned work and
  actual model work;
- a process-private completion binding that cannot be supplied by callers.

Preserve the original `preflight_metadata()` and call its
`verify_completed_cohorts_with_control` on the returned wrapper. Verification
checks the original document's private seal and independently recomputes the
cohort count, row count, work totals and the sum of each window's longest row.
Changing a document, selected policy, schedule or public counter invalidates
the completion.

Extraction retains exact JSON strings, including bounded decimal spellings;
it does not round-trip them through a numeric JSON value. Source membership
and built-in task finalizers independently verify the original UTF-8 bytes,
Unicode-scalar coordinates and ambiguity. Chunk results remain independent;
cohort scheduling does not establish a global summary, a merged root object,
overlapping analysis or equivalence to a single long context.

Late cancellation prevents successful publication. When native work already
returned a typed cancellation, a later checkpoint preserves that original
cause while cleanup and worker joining proceed.
