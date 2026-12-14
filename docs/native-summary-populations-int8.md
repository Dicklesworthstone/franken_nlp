# Complete-document INT8 summary populations

`fnlp candidate summarize-corpus` processes an ordered population of
complete original documents through one resident INT8 model.
`fnlp candidate summarize-job start|resume` uses the same document
planner and native executor with authenticated retained results and explicit
input replay. Each input record produces its own complete-document result;
these commands do not merge different records into one corpus-wide summary.

The default combines cited chunk summaries with the existing exact bullet and
evidence reducer. Explicit synthesis produces a new summary from collected
verbatim source quotations. Hierarchical synthesis can select quotations over
several bounded levels when the evidence exceeds one native context. Every
required map and continuation must complete before that document succeeds.

These routes implement the long-document and batch-first composition in
comprehensive plan §§7.7, 7.10 and 8.4. They remain candidate interfaces.
Byte-verified citations establish structural source membership, not factual
entailment, semantic support or a measured summarization-quality guarantee.

## Records and immutable options

Use strict NDJSON envelopes:

```jsonl
{"id":"report-1","text":"Alice visited Shanghai. Bob stayed in Paris."}
{"id":"report-2","text":"The committee approved the budget. Work begins in June."}
```

`text` is the complete original document. The native chunk planner
preserves its bytes and byte/Unicode-scalar coordinates. Records cannot replace
the summary options, model, budgets, synthesis policy or execution schedule.
The source is not normalized or silently truncated to a prefix.
`task_args` may be omitted, null or an empty object; any supplied key,
array or scalar argument is rejected.

`--options FILE` fixes the native per-chunk `SummaryOptions`
for the population; omission uses the shipped defaults. The exact reducer has
its own complete-document bullet/evidence limits. In synthesized modes,
`--synthesis-bullets` controls the continuation's bullet limit while
retaining the other configured summary option bounds.

A prepared document privately retains the exact source, complete policy and
opaque native task commitment. Before model work, the executor reconstructs
the plan under the same original encoding operation and compares the complete
commitment and ordered discovery identities. The native completion verifier
then checks the finished result against that request. Matching input length,
chunk count or work counters alone never authorizes a substituted document.

## Three document modes

| Mode | CLI selection | Result |
|---|---|---|
| Exact aggregation | Default | All map candidates enter an exact bullet/evidence union; only the complete root is ranked and truncated |
| Flat synthesis | `--synthesize-summary` | Every discovery receipt plus one native summary over collected, verified source quotations |
| Hierarchical synthesis | `--synthesize-summary --hierarchical-summary` | Discovery receipts, bounded quotation-selection levels and the final native summary |

Exact aggregation is exact with respect to the model-produced chunk candidates.
It is not a claim that the model found every important fact. There is no
intermediate top-k that discards a candidate before the complete reduction.

Neural modes never feed generated map bullet text back as source facts.
They collect the byte-verified quotations, retain their original-source lineage,
and lift final citations back to the complete original document.
`--max-synthesis-evidence-segments` and
`--max-summary-evidence-bytes` bound the entire collected evidence set,
including its code-owned separators. Exceeding those limits refuses the
document; hierarchy does not make collection silently discard evidence.

`--summary-max-levels` includes the final single-group level.
`--summary-max-passes` bounds all additional native calls across all
levels, including the final synthesis. Grouping probes share
`--summary-max-tokenizer-calls` and
`--summary-max-tokenizer-bytes`. Every permitted continuation reserves
maximum-context native work and mask capacity before discovery starts.

Hierarchical quotation selection is explicitly lossy. The retained passes show
what each level selected; the output does not claim equivalence to a single
full-context model call. A no-evidence result stays explicit. Context
exhaustion, failed verification, nonprogress, cancellation or a failed pass
cannot become a successful partial document or a silent fallback to another
mode.

## Resident stream

```sh
fnlp candidate summarize-corpus documents.ndjson \
  --model /models/nanbeige.int8.fnlpq \
  --memory-mib 16384 \
  --max-input-bytes 1048576 --max-chunks 64 \
  --max-new-tokens 256 --reduce-summary --summary-bullets 16 \
  --prefill-rows 8 --compute-threads 4
```

To opt into evidence synthesis and bounded hierarchy:

```sh
fnlp candidate summarize-corpus documents.ndjson \
  --model /models/nanbeige.int8.fnlpq \
  --memory-mib 16384 \
  --synthesize-summary --hierarchical-summary \
  --summary-max-levels 6 --summary-max-passes 16 \
  --max-summary-evidence-bytes 65536 \
  --input-encoding safe-bpe-v1 \
  --prefill-rows 8 --compute-threads 4
```

The positional `-` reads stdin. The model path selects an explicit
local candidate artifact. The resident command requires
`asupersync-runtime`; it does not require `metadata-store`.

Results use the existing ordered, framed candidate NDJSON protocol. An exact
`{"flush":true}` control starts a new duplicate-ID epoch after the
prior work drains. It does not replenish work, mask, source verification,
synthesis verification or reducer scan allowances. Earlier complete item
frames remain valid if a later record fails; whole-stream success additionally
requires the terminal `run_complete` frame and exit status zero.
Terminal completion follows physical worker join.

## Native discovery cohorts

Both `summarize-corpus` and `summarize-job start|resume` accept
`--cohort-chunks N`. This executes up to N independent discovery chunks from
one original document together. The supported width is 1 through 64, no larger
than `--max-chunks`. `--compute-threads` independently selects the persistent
projection worker count; adding workers does not change the chunk width.

`--max-selected-rows R` bounds exact legal-token projection during discovery.
It requires `--cohort-chunks` and defaults to the full 166,144-token vocabulary.
An over-cap grammar refuses the document instead of pruning legal choices.
Selected discovery completes before any scalar synthesis or hierarchy pass.
The memory quote covers every simultaneous chunk's KV and scratch, plus the
complete discovery and reduction frontiers. Discovery and continuation share
their sequential native peak, without retaining an unused scalar engine.

Cohorts support all three summary modes and `safe-bpe-v1`. They cannot be
combined with `--prefill-rows`. To choose cohorts in the examples on this page,
replace `--prefill-rows 8` with `--cohort-chunks 4 --max-selected-rows 4096`.
The row cap is a resource choice: a particular grammar may require a larger
cap. Each result still belongs to one complete original document; individual
chunks do not become separate durable results.

## Authenticated durable jobs

The durable command additionally requires `metadata-store` on
Linux x86-64 or AArch64. Use the existing job initialization workflow to obtain
the protected directory, job ID and owner-only key file. Result retention is
explicit:

```sh
fnlp candidate summarize-job start documents.ndjson \
  --model /models/nanbeige.int8.fnlpq \
  --memory-mib 16384 \
  --store-results --job-dir "$JOB_DIR" --job-id "$JOB_ID" \
  --key-file "$JOB_KEY_FILE" --limits summary-job-limits.json \
  --synthesize-summary --hierarchical-summary \
  --input-encoding safe-bpe-v1 \
  --prefill-rows 8 --compute-threads 4 --materialize
```

Resume uses the same complete original encoded population and immutable
semantic policy:

```sh
fnlp candidate summarize-job resume documents.ndjson \
  --model /models/nanbeige.int8.fnlpq \
  --memory-mib 16384 \
  --store-results --job-dir "$JOB_DIR" --job-id "$JOB_ID" \
  --key-file "$JOB_KEY_FILE" --limits summary-job-limits.json \
  --synthesize-summary --hierarchical-summary \
  --input-encoding safe-bpe-v1 \
  --prefill-rows 8 --compute-threads 4 --materialize
```

The complete population is frozen before execution. IDs must be unique across
the population; durable inputs do not accept flush controls. Resume
authenticates the population, model and private recipe before repairing an
uncommitted tail or executing pending items. Committed results are verified
and skipped. A document is one journal item, including every discovery and
continuation pass.

The recipe binds both map and synthesis options, exact aggregation policy,
evidence limits, hierarchy limits, native/mask/verification ceilings, encoding
and prefill schedule. A same-memory-size policy change still rejects resume.
Worker width remains a physical execution choice and may change independently.
For cohort jobs the recipe also binds the declared chunk width, selected-row
cap and cohort execution version. Start and resume must supply the same values,
including when two choices have the same modeled memory requirement. Dense jobs
keep their existing recipe representation and cannot silently resume as cohorts.

The immutable `JobLimits.max_result_bytes` for a cohort job must cover
`--max-map-result-bytes` plus the 4,096-byte cohort result envelope. For example,
the default 16,777,216-byte map result cap needs a durable result limit of at
least 16,781,312 bytes. Spool and materialization limits remain additional
whole-job ceilings. The quote rejects an underfunded result envelope before
key, artifact, population or journal IO.

Add `--spool-input --max-retained-input-mib N` when creating a job to
retain the exact encoded input envelopes. Later resume may omit the input
positional argument and use
`--use-retained-input --max-retained-input-mib N`.
This reuses the existing [authenticated retained-input implementation](retained-inputs.md).
The key, model and immutable policy remain required.

Stdout contains job metadata, not source text or summaries. Successful
document results are retained in the protected result spool.
`--materialize` publishes the fixed `materialized.ndjson`
only after complete job success. `--discard-uncommitted-tail`
opts into the existing authenticated repair procedure; committed corruption
is not treated as a repairable tail.

## Complete work and memory ownership

The complete document shares finite native work and mask ceilings across
all discovery and continuation calls. The resident population also keeps
nonrenewable totals across every item and flush epoch. Three independent
verification/reduction responsibilities remain explicit:

- Native source verification is reserved for every permitted chunk and
  continuation call.
- Neural quote collection and original-source citation lifting share one
  separate synthesis verification allowance across the whole document.
- Exact aggregation has one complete-document reducer scan allowance.

Failed attempts do not refund these reservations. Durable job limits bind the
maximum attempts as well as persistent model/mask counters. For counters that
are not journal columns, checked lifetime admission conservatively covers
every allowed attempt; reopening a process cannot create additional authority.

Byte-preserving control-excluding input encoding remains the default.
`--input-encoding safe-bpe-v1` selects bounded compact encoding.
One operation allowance spans chunk sizing, preparation, exact reconstruction
and every continuation for an original document. Failed probes retain their
consumption in that operation. Composed modes size the per-call encoder for
the entire bounded evidence prompt. A resumed invocation reconstructs pending
documents under the authenticated encoding policy; tokenizer work is not
claimed to be a persisted journal debit.

`--prefill-rows` selects bounded layer-major prompt execution.
`--compute-threads` selects one persistent projection team across
records, discovery and continuations. Both compose with compact input.

Host and CLI use the same checked ownership quotation. Admission includes
the complete original source and plan identities, native KV and scratch,
encoder/prefill/team workspace, reduction frontiers, independent verification
storage and final output. In particular, synthesized summaries retain native
token arrays from discovery as well as continuation:

| Mode | Maximum retained native output-token arrays |
|---|---|
| Exact aggregation | None in the complete result |
| Flat synthesis | `max_chunks + 1` |
| Hierarchy | `max_chunks + max_passes` |

Each array is bounded by the task output-token limit. Temporary discovery
storage is still priced for exact mode. The modeled memory ceiling is an
ownership reservation, not an observed process RSS guarantee; adjust the
example memory value to the chosen artifact and document limits.

## Library entry points and qualification status

`Int8SummaryDocumentBatchPlanner` and
`NativeInt8SummaryDocumentBatch` provide the storage-neutral executor.
`Int8SummaryDocumentBatchConfig` fixes per-document policy and
population ceilings. Set its `synthesis` to
`Some(SummarySynthesisLimits { ... })` for flat synthesis; also set
`hierarchy` for bounded hierarchy. Hierarchy requires synthesis.

Hosted callers use `NlpEngine::batch_int8_summary_documents` and
its layer-major and persistent-team variants. Durable callers use
`Int8SummaryDocumentJobPlanner`,
`Int8SummaryDocumentJobProcessor` and
`NlpEngine::job_int8_summary_documents` or its team variant.
`int8_summary_document_corpus_requirements` and
`int8_summary_document_job_requirements` quote complete ownership
before private input or model access.

For cohort jobs, use `Int8SummaryDocumentCohortJobPlanner`,
`Int8SummaryDocumentCohortJobProcessor`, and
`NlpEngine::job_int8_summary_document_cohorts` or its `_with_threads` variant.
`int8_summary_document_cohort_job_requirements` quotes the complete hosted
payload; `Int8SummaryDocumentJobMemoryLimits::cohort_requirements` provides the
same feature-independent document, cohort and population fields. The document
native fields already contain the cohort/continuation peak and must not be
added to the cohort native fields again. Original input and authenticated
retained replay share the existing journal and result-spool protocol. Every
attempt reserves selected discovery and all permitted dense continuations;
failed attempts and process restarts do not refund any durable work axis.

The new population routes compose the existing native tasks; they do not
replace generic source-document jobs or change their stored recipes.
Regression definitions cover strict input, request ownership, complete
continuation reserves, retained transcripts, independent verification pools,
lifetime bounds, policy drift, compact encoding, cancellation, hosted admission
and CLI publication. Source/API and whitespace review are separate from
executable verification. Compilation, Rust test execution, actual-model replay,
quality/performance measurement and the controller's immutable-SHA production
DSR checkpoint remain unrun. No phase gate or bead closure is claimed.
