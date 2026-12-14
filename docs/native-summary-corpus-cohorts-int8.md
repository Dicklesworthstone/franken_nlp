# Native discovery cohorts for INT8 summary corpora

The candidate `fnlp candidate summarize-corpus` command accepts an explicit
native discovery cohort schedule. It keeps one resident checked INT8 model for
the stream and groups independent chunks **within each original document**.
Documents still execute in input order.

This extends the [complete-document summary population](native-summary-populations-int8.md)
with the existing selected-row discovery engines. It supports exact
bullet/evidence union, collected-evidence synthesis, and bounded hierarchical
synthesis. The candidate status and model qualification requirements remain in
force.

## Run a corpus

Input is strict NDJSON using the existing complete-document protocol:

```json
{"id":"document-1","text":"Complete original source text."}
{"id":"document-2","text":"Another complete original source."}
```

For exact union with two simultaneous discovery chunks and four numerical
workers:

```sh
fnlp candidate summarize-corpus documents.ndjson \
  --model ./current-candidate.fnlpq \
  --memory-mib 65536 \
  --cohort-chunks 2 \
  --compute-threads 4 \
  --input-encoding safe-bpe-v1
```

The memory flag is an explicit admission ceiling for this example, not a
measurement of resident memory. Actual admission uses the command's complete
declared source, context, evidence, output, and worker limits.

Add `--synthesize-summary` to produce a new summary from independently
verified quotations of the original source. Add `--hierarchical-summary`
with that option for the existing bounded hierarchy. For example:

```sh
fnlp candidate summarize-corpus documents.ndjson \
  --model ./current-candidate.fnlpq \
  --memory-mib 65536 \
  --cohort-chunks 2 \
  --compute-threads 4 \
  --synthesize-summary \
  --hierarchical-summary \
  --summary-max-passes 4
```

Hierarchy explicitly permits its existing lossy quotation selection.
Generated map summaries never become source facts, and every published citation
continues to refer to the original document. A failed discovery, reduction,
verification, or continuation produces no successful result for that document.

## Independent scheduling controls

| Option | Meaning |
| --- | --- |
| `--cohort-chunks N` | Explicit discovery window, 1 through 64 and at most `--max-chunks`. Even 1 selects the cohort execution contract. |
| `--compute-threads T` | Numerical worker count, independently 1 through 64. One persistent team serves the entire stream when more than one worker is selected. |
| `--max-selected-rows R` | Requires `--cohort-chunks`. Exact legal-token row cap, 1 through 166144; the default is 166144. |
| `--prefill-rows` | The existing packed prompt-prefill schedule. It cannot be combined with explicit discovery cohorts. |

Selected-row discovery enumerates the complete legal token set at each
decision. If that set exceeds the selected row cap, the operation refuses
instead of pruning candidates or silently switching schedules. Synthesis and
hierarchy continuation retain their dense output-head execution and full
reserved work.

The schedule composes with byte fallback and `safe-bpe-v1`. Compact encoding
keeps one original-source operation ledger through preparation, reconstruction,
failed probes, and all continuation passes. Neither a cohort boundary nor a
flush control replenishes that ledger.

The options are scoped to the live summary-corpus route. Durable summary jobs
retain their current scheduling contract; these command-line options do not
change stored job recipes.

## Complete resource admission

The pure CLI and hosted quotes use the same
`Int8SummaryDocumentCohortMemoryRequirement`:

- Every discovery row has its own native KV state. Worker count does not stand
  in for the number of simultaneous rows.
- Discovery drains before a scalar synthesis or hierarchy continuation starts.
  Native KV, RoPE, and scratch are priced by the componentwise maximum of
  these sequential phases.
- The complete original source, compiler, tokenizer rails, identities, map
  receipts, evidence frontier, exact reducer candidates, and retained
  continuation transcripts remain included.
- The final cohort envelope is added once to the result byte limit and its
  bounded output staging reservation.
- Worker scratch is a separate simultaneous charge for the declared discovery
  window and numerical team.
- The original invocation's native work, grammar masks, source verification,
  synthesis verification, and reducer scan budgets remain nonrenewable across
  documents, failures, and flush controls.

The hosted owner retains input, native/document reservations, and the resource
lease outside the numerical team's scoped callback. The terminal stream frame
is deferred until the physical team has joined. These are modeled commitments
with explicit reserves; they are not measured RSS or throughput claims.

## Library entry points

The low-level population adapter is
`batch::source::quantized::summary::cohort::Int8SummaryDocumentCohortBatchPlanner`.
Construct it from an existing owned `Int8SummaryDocumentBatchPlanner` and an
`Int8JsonSparseLimits`. Its preparation ownership is distinct from the dense
planner, so a prepared document cannot silently cross between schedules.

`NativeInt8SummaryDocumentCohortBatch` reuses the original invocation ledger
and native completed-summary verification. It allocates native state only
inside the admitted discovery windows or subsequent continuation phase.

Hosted callers use:

- `int8_summary_document_cohort_corpus_requirements` for pure admission.
- `NlpEngine::batch_int8_summary_document_cohorts` for a serial numerical route.
- `NlpEngine::batch_int8_summary_document_cohorts_with_threads` for one
  persistent numerical team.

Each successful document contains the native summary result and authenticated
discovery schedule. Public stream provenance reports `cohort_chunks`,
`max_selected_rows`, the selected summary execution version, and the
worker count when greater than one. It does not publish private source text,
prompt digests, task-IR digests, or local paths. As with other corpus modes,
whole-stream success requires `run_complete` and exit status zero.

## Verification status

Focused regression definitions cover selected discovery plus dense
continuation work, exact native and output memory boundaries, prepared-owner
isolation, original-source and policy binding, all typed cancellation causes,
host/CLI quote agreement, refusal before private IO, and public provenance.

These definitions are **UNRUN**. Source/API/ownership review and whitespace
checks do not establish compilation, actual INT8 model equality, summary
quality, or performance. Those require the repository's controller-selected
immutable-commit DSR checkpoint and the corresponding real-artifact evidence.
