# Complete-document INT8 structured chunk cohorts

The native INT8 document planners can execute extraction, root-object
reconciliation, NER, keyphrases, cited summaries and passage QA in shared-layer
cohorts. Each row keeps an independent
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
| Reconciled root-object extraction | `NlpEngine::extract_int8_object_document_cohorts` | `NlpEngine::extract_int8_object_document_cohorts_with_threads` |
| NER, keyphrases, cited summaries | `NlpEngine::map_int8_source_cohorts` | `NlpEngine::map_int8_source_cohorts_with_threads` |
| Complete exact summary reduction | `NlpEngine::summarize_int8_source_cohorts` | `NlpEngine::summarize_int8_source_cohorts_with_threads` |
| Complete exact keyphrase reduction | `NlpEngine::keyphrases_int8_source_cohorts` | `NlpEngine::keyphrases_int8_source_cohorts_with_threads` |
| Independent passage QA | `NlpEngine::answer_int8_document_cohorts` | `NlpEngine::answer_int8_document_cohorts_with_threads` |
| Flat cited-summary synthesis | `NlpEngine::synthesize_int8_summary_cohorts` | `NlpEngine::synthesize_int8_summary_cohorts_with_threads` |
| Flat document-answer synthesis | `NlpEngine::synthesize_int8_document_answer_cohorts` | `NlpEngine::synthesize_int8_document_answer_cohorts_with_threads` |
| Hierarchical cited-summary synthesis | `NlpEngine::synthesize_int8_summary_hierarchical_cohorts` | `NlpEngine::synthesize_int8_summary_hierarchical_cohorts_with_threads` |
| Hierarchical document-answer synthesis | `NlpEngine::synthesize_int8_document_answer_hierarchical_cohorts` | `NlpEngine::synthesize_int8_document_answer_hierarchical_cohorts_with_threads` |

All families accept the existing resident model, owned source, shared planner
and vocabulary, map configuration, explicit `Int8JsonSparseLimits`, kernel and
cancellation token. The team variant additionally accepts its total compute
thread count, including the coordinator. Its one persistent team spans every
chunk window; cohort width and thread count are independent.
Hierarchical methods additionally take `SummaryHierarchyLimits` or
`QuestionHierarchyLimits` immediately after the map configuration.

For extraction, set `config.limits.mapping.reduction.map_batch_chunks`; for
object extraction, set `config.mapping.limits.mapping.reduction.map_batch_chunks`.
For source tasks and QA, set `config.mapping.reduction.map_batch_chunks`. The width must be
1 through 64 and no greater than the declared document chunk ceiling. A short
final window retains its actual row count. These new methods opt into the
cohort schedule; existing serial methods keep their original behavior.

The generic source methods cover the existing `SourceMapTask` variants: NER,
keyphrases and cited summaries. Object extraction uses
`Int8ObjectExtractionMapConfig` and its original-schema planner. QA uses
`SourceMapConfig<SourceQuestion>` so the exact question, typed answer options
and complete citation-verification limits remain attached to every passage.
The returned source document can also be passed through the independently
verified entity-union reducer. Neural synthesis and durable/corpus adapters
retain their separate explicitly composed entrypoints.

The summary and keyphrase aggregate methods additionally accept
`Int8SummaryLimits` or `Int8KeyphraseLimits` after `SourceMapConfig`. They feed
real native windows directly into the existing complete-document reducer.
Every proposed bullet or phrase survives intermediate merges, with all of its
original-source evidence; final top-k runs once, after the complete union.
There is no second retained raw map and no additional neural pass. The
lower-level prepared map exposes `execute_summary_cohorts_with_control` and
`execute_keyphrases_cohorts_with_control` for callers that already own native
memory and the model.

Flat synthesis uses `SourceMapConfig<SourceSummarySynthesis>` or
`SourceMapConfig<SourceQuestionSynthesis>`. It runs the complete original
discovery map in native cohorts, verifies that map, then uses the existing
single evidence-only synthesis pass. Every discovery engine has dropped
before a fresh scalar engine allocates its context. The scalar engine is
created only when verified evidence exists; empty evidence preserves the
original abstention behavior. One persistent numerical team can serve both
phases without retaining discovery contexts during the continuation.

The prepared synthesis types expose `cohort_requirements`,
`preflight_cohorts_with_control` and `execute_cohorts_with_control`.
Prepared summary and question hierarchies expose the same cohort methods.
Durable job and corpus scheduling retain their separate entrypoints.

## Selected projection before admission

`Int8ExtractionBatchPlanner::plan_document_selected_with_control` and
`SourceTaskPlanner::plan_int8_map_selected_with_control` choose the bounded
selected-row policy before adding whole-document model work. The source
planner also exposes `preflight_int8_map_selected_with_control` for metadata
planning. This allows an exact selected projection allowance to be admitted
without first requiring the larger full-vocabulary work reservation.

Object extraction uses
`Int8ObjectExtractionPlanner::plan_document_selected_with_control`. QA uses
`SourceTaskPlanner::plan_int8_question_selected_with_control` and
`preflight_int8_question_selected_with_control`. They install the selected
policy before summing complete-document work, while preserving both original
and partial schema authorities or the exact repeated question and manifest.

Flat synthesis starts with
`SourceTaskPlanner::plan_int8_summary_synthesis_selected_with_control` or
`plan_int8_question_synthesis_selected_with_control`. Only discovery receives
the selected-row policy. Planning first reserves the complete dense final
pass, then admits selected discovery within the remaining original model
work and mask allowances. A small selected-row ceiling cannot discount the
final pass. The same retained document-encoding operation spans discovery
and evidence compilation; no phase receives a fresh compact-input ledger.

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

`Int8ObjectExtractionMapConfig::cohort_requirements` delegates the native
window quote while keeping its original/partial schemas and reconciliation
workspace separately charged. QA's prepared `cohort_requirements` uses
`Int8SourceMapCohortRequirement` and only real nonblank rows. Its host retains
the full logical source/result frontier and explicitly reserves custom
verification fields plus two sets of occurrence spans. Native token arrays
remain in transient workspace/reduction storage; the final QA result has a
tokenless output claim. The same verification reservation also applies to
ordinary hosted QA.

`SourceMapConfig::synthesis_cohort_requirements` and prepared synthesis plans
add the full scalar context through
`Int8SourceMapCohortRequirement::with_synthesis_context`. KV, RoPE and native
scratch use the componentwise maximum of the discovery-window peak and the
scalar continuation. They are sequential physical allocations; the
continuation's original per-task KV limit still applies even if discovery
uses short windows or ultimately yields no evidence. Input, plans, complete
discovery, evidence preparation, verification and final-output claims remain
separate simultaneous charges.

The flat synthesis host retains those claims through physical team join.
Summary output storage includes all discovery token transcripts and the one
final transcript. QA independently funds the original verification fields,
two occurrence-span sets and question capacity; its final envelope does not
retain native token IDs.

The quote includes all simultaneous native contexts, native scratch and RoPE,
decoder/task workspace, and the complete transient per-row result envelopes.
A small final map-result cap cannot discount the larger transient result
allowances. It is additional to original source/schema preparation, retained
plans, full-document reduction, final output, allocator reserve and the
dispatcher-owned worker buffers. It is a modeled admission bound, not an RSS
measurement.

Exact summary and keyphrase reduction adds the shared pure
`Int8SummaryLimits::cohort_reduction_workspace_bytes` or
`Int8KeyphraseLimits::cohort_reduction_workspace_bytes` quote. It prices the
full declared candidate/value frontier and independent occurrence scans,
including copied spans; summary reduction also prices citation storage.
These scans can reach their declared span ceiling before a serialized-value
check, so final result bytes alone are insufficient admission. Reducing the
final bullet or phrase count does not reduce this reservation. The aggregate
host adds this quote to ordinary map-reduction storage and retains it through
physical join. Generated token transcripts remain transient; the returned
aggregate output claim covers the complete semantic result and schedule.

Each row's original task KV allowance still authorizes that row alone.
Whole-document native work, masks, exact-source verification and compact
tokenization ledgers do not renew when another window starts. The host checks
the actual peak against the declaration, then retains source, preparation and
native/reduction claims outside the team callback until physical join. The
returned guarded output retains its own charge through serialization and
delivery.

## Completion and exact source semantics

The result types are `Int8ExtractionMapCohortRun`, `Int8SourceMapCohortRun`,
`Int8ObjectExtractionMapCohortRun` and `Int8QuestionCohortRun`. Each has:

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

Aggregate output uses `Int8CorpusSummaryCohortRun` or
`Int8CorpusKeyphraseCohortRun`, with the same `document` / `cohorts` separation.
Before execution, derive `summary_with_control` or `keyphrases_with_control`
from the original map preflight and the complete reducer limits. Call that
derived preflight's `verify_completed_cohorts_with_control` on the final
wrapper. Its private binding covers every result byte, unused original
allowance and schedule counter. The driver checks each window's longest row
while all native results are retained, then seals those counters alongside
the reduced output; a final top-k result cannot reconstruct discarded rows.
An equal-length foreign source or a changed scan limit cannot authorize the
completion.

Synthesis returns `Int8SummarySynthesisCohortRun` or
`Int8QuestionSynthesisCohortRun`. Their `document` is the original complete
synthesis result, while `discovery_cohorts` reports only the physical
discovery schedule. Final scalar work remains in the document's synthesis
accounting and is not counted as another discovery row or window. Preserve
the original synthesis preflight and call
`verify_completed_cohorts_with_control` before accepting the result.
Verification checks the original nested completions, the actual discovery
schedule and a private binding over the complete outer envelope. Changing
either phase, its source/request authority or a schedule counter refuses
publication. QA blank ranges retain the original logical coverage without
becoming native discovery rows.

Extraction retains exact JSON strings, including bounded decimal spellings;
it does not round-trip them through a numeric JSON value. Source membership
and built-in task finalizers independently verify the original UTF-8 bytes,
Unicode-scalar coordinates and ambiguity. Chunk results remain independent;
cohort scheduling alone does not establish a global summary, overlapping
analysis or equivalence to a single long context.

The explicit object family reconciles only the complete sealed partial map.
Its unchanged reducer validates against the original schema, preserves exact
bounded decimal values and all equal-value origins, and treats nested values
atomically. Conflicts or missing original required properties refuse the
whole document; no missing value is synthesized.

QA preserves all independent passage answers, abstentions and original
citations. Whitespace ranges retain their logical source coverage but allocate
no native row. Cohort windows follow the original logical chunk partition;
blank-only windows make no native call. Thus `.cohorts.chunks` equals the
document's native passage count and `.cohorts.cohorts` counts nonempty windows,
while the logical document may contain more chunks and map batches. The
private completion check independently recomputes these physical counters.
An entirely blank source is refused, and no answer is promoted by majority
vote or relabeled as a calibrated global answer.

Late cancellation prevents successful publication. When native work already
returned a typed cancellation, a later checkpoint preserves that original
cause while cleanup and worker joining proceed.

## Standalone map CLI

The explicit `--cohort-chunks` schedule composes with `--reduce-summary`,
`--reduce-keyphrases`, and flat or hierarchical `--synthesize-summary` and
`--synthesize-answer`. For example, with a locally prepared candidate model
and a memory allowance appropriate to the declared context and chunk limits:

```sh
fnlp candidate map document.txt --task summarize \
  --model candidate.fnlpq --memory-mib 32768 \
  --reduce-summary --summary-bullets 8 \
  --cohort-chunks 3 --compute-threads 4

fnlp candidate map document.txt --task keyphrases \
  --model candidate.fnlpq --memory-mib 32768 \
  --reduce-keyphrases --document-keyphrases 16 \
  --cohort-chunks 3 --compute-threads 4 --input-encoding safe-bpe-v1
```

These are command shapes, not executed inference or memory-performance
measurements. Cohort width controls simultaneous native chunk rows; compute
threads control the persistent numerical team, including its coordinator.
Omit `--compute-threads` for a scalar coordinator. Compact input retains exact
original-source coordinates. `--max-selected-rows` optionally bounds the
complete legal token set and fails if that set is larger than its allowance.

The CLI checks task/reducer compatibility and simultaneous memory admission
before private input IO. After reading the source, it selects the projection
policy and preflights every actual chunk/window before model weights are
materialized. It derives the original aggregate completion authority at that
point, then rechecks the returned semantic result and physical schedule before
bounded output delivery. Input, preparation and final-output reservations
remain owned for their full lifetimes: host input/native claims survive
physical worker join, and CLI preparation and final-output claims survive
serialization, writing and flushing.

Final `--summary-bullets` or `--document-keyphrases` limits affect only the
complete union. They do not prune intermediate candidates, reduce verification
work allowances or discount the full reducer workspace. A late invalid chunk,
exhausted whole-document allowance or failed aggregate verification refuses
the complete result. The JSON envelope contains the reduced document plus its
cohort counters and, when requested, compute and source-encoding reports.

Flat synthesis uses discovery cohorts followed by the existing evidence-only
scalar continuation:

```sh
fnlp candidate map document.txt --task summarize \
  --model candidate.fnlpq --memory-mib 32768 \
  --synthesize-summary --cohort-chunks 3 --compute-threads 4

fnlp candidate map document.txt --task answer --question question.txt \
  --model candidate.fnlpq --memory-mib 32768 \
  --synthesize-answer --cohort-chunks 3 --compute-threads 4 \
  --input-encoding safe-bpe-v1
```

The CLI validates flat synthesis selection and the complete phase-memory
quote before private source/question IO. It plans selected discovery and
preflights every actual row against authenticated model metadata before
weights load, while retaining the full dense continuation reserve. The same
planner and cumulative compact-input ledger then pass to hosted execution.
The original CLI preflight verifies the complete synthesis result and its
discovery-only schedule before guarded output serialization, writing and
flushing. The result separates `document` from `discovery_cohorts`; synthesis work
is not added to the discovery counters.

## Discovery cohorts with bounded hierarchy

Add `--cohort-chunks N` to an explicit summary or answer hierarchy. Optional
`--compute-threads N` supplies one persistent numerical team across discovery
and every hierarchy pass; omitting it keeps the scalar coordinator. For example:

```sh
fnlp candidate map document.txt --task summarize \
  --model candidate.fnlpq --memory-mib 32768 \
  --synthesize-summary --hierarchical-summary \
  --summary-max-levels 4 --summary-max-passes 8 \
  --cohort-chunks 3 --compute-threads 4

fnlp candidate map document.txt --task answer --question question.txt \
  --model candidate.fnlpq --memory-mib 32768 \
  --synthesize-answer --hierarchical-answer \
  --answer-max-levels 4 --answer-max-passes 8 \
  --cohort-chunks 3 --compute-threads 4 --input-encoding safe-bpe-v1
```

These are unexecuted command shapes, with finite admission ceilings that may
need adjustment for a particular document. Cohorts share native layers across
the original discovery chunks. Every hierarchy group then runs on one scalar
engine after all discovery engines have dropped. `--max-selected-rows` applies
only to discovery: every legal token must fit the declared ceiling, and an
oversized set refuses the operation without pruning. Each permitted hierarchy
pass keeps its maximum-context dense model-work and mask reservation, including
passes that ultimately are not needed. Increasing cohort width does not grant
more hierarchy levels, passes, tokenization work or verification work.

The CLI admits the complete simultaneous memory quote before source/question
IO, then preflights every actual selected discovery row before loading weights.
The native quote uses the componentwise maximum of the discovery-window and
full scalar-context KV, RoPE and scratch requirements. The original per-task KV
limit still applies to the scalar phase. Source and question capacity, all
discovery outcomes, hierarchy transcripts, evidence frontiers, verification
storage and final output remain separately charged. One cumulative compact
encoder and the original work/controller allowances span both phases and all
levels. An empty verified evidence frontier avoids allocating the hierarchy
engine while retaining the original discovery result and reserved allowance.

Hierarchy selection remains explicitly lossy. Only independently verified
verbatim quotes and their reachable original-source occurrences feed later
levels; generated assertions do not become evidence. Every intermediate native
receipt and lifted result remains in `document.passes`, with the final payload
indexed by `document.final_pass`. QA blank ranges keep logical source coverage
without adding native discovery rows. The wrapper's `discovery_cohorts` counts
discovery only; hierarchy work remains in the complete document accounting.

Library callers prepare selected hierarchies with
`SourceTaskPlanner::plan_int8_summary_hierarchy_selected_with_control` or
`plan_int8_question_hierarchy_selected_with_control`. Hosted methods appear in
the table above. Results are `Int8SummaryHierarchyCohortRun` and
`Int8QuestionHierarchyCohortRun`, with outer execution
`portable-int8-selected-discovery-cohorts-scalar-hierarchy-v1`. Preserve the
original hierarchy preflight and call `verify_completed_cohorts_with_control`;
the private binding covers every nested discovery/hierarchy receipt and the
actual physical discovery schedule before publication.

This increment has source review and regression definitions covering selected
work admission, dense continuation reserves, memory boundaries, empty evidence,
blank QA windows, mutated receipts, cancellation causes, retained transcripts
and the cumulative compact encoder. Those tests have not been executed.
Compilation, model-present parity, lifetime qualification, quality and
throughput remain pending their existing validation gates.

Packed prompt prefill remains mutually exclusive with `--cohort-chunks`.
Durable job and corpus adapters are unchanged. Existing
summary/keyphrase occurrence scans retain their preexisting internal
cancellation boundaries; bounded cancellation latency inside those scans
has not been established by this change.
