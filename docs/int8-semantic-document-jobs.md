# Durable INT8 complete-document generation and semantic review

The library can retain and resume complete-document cited summaries and
synthesized question answers with full-source semantic review. It uses the
same resident document factories as the live corpus routes.

The original document is the durable item. Generation, original citations,
generation receipts and every required review form one complete result.
Failure during generation, review or validation cannot commit a generation-only
result. Previously committed documents remain available after a later failure.

## CLI start and resume

The two owned commands are:

- `fnlp candidate summarize-semantic-map-job start|resume`
- `fnlp candidate answer-semantic-map-job start|resume`

They expose the same complete-document generation modes as the
[live document corpus commands](candidate-semantic-document-corpus.md).
Summary mode defaults to exact final bullet/evidence union. Select
`--synthesize-summary` for flat synthesis, or add `--hierarchical-summary`
for bounded hierarchy. Answers require `--synthesize-answer`; add
`--hierarchical-answer` for hierarchical evidence selection.

Use one complete source per NDJSON record. Summary input:

```json
{"id":"report-1","text":"The complete original report goes here."}
{"id":"report-2","text":"The next complete original report goes here."}
```

Question-answer input:

```json
{"id":"report-1","text":"The complete original report goes here.","task_args":{"question":"What changed during this reporting period?"}}
```

The QA question belongs to the individual record. There is no global
`--question` file. Unknown task arguments, duplicate IDs and live-stream
flush controls are refused.

Prepare an existing protected job directory, a separate protected regular
file containing exactly 32 random raw key bytes, and a fresh random job ID
written as 32 lowercase hexadecimal characters. Use distinct directories
and job IDs for independent jobs. The
[existing storage setup guide](candidate-source-semantic-jobs.md#start-and-explicitly-retain-input)
describes these shared requirements.

The following commands show the declaration shape. Set
`FNLP_MEMORY_MIB` and `FNLP_SUMMARY_JOB_ID`, and provide the named local
artifact, complete review policy and immutable job limits. The declared
source, review, output and work limits must accommodate the chosen documents;
these examples make no model quality or throughput claim.

```sh
fnlp candidate summarize-semantic-map-job start summaries.ndjson \
  --model local-int8.fnlpq --memory-mib "$FNLP_MEMORY_MIB" \
  --semantic-options full-source-review.json --limits summary-job-limits.json \
  --max-input-bytes 65536 --max-chunks 32 --review-max-chunks 32 \
  --synthesize-summary --hierarchical-summary --summary-max-passes 4 \
  --job-dir private/summary-job --key-file private/job-key \
  --job-id "$FNLP_SUMMARY_JOB_ID" --store-results \
  --spool-input --max-retained-input-mib 64 \
  --compute-threads 4 --prefill-rows 8 --materialize
```

After interruption, reconstruct the same fixed semantic settings and resume
from the explicitly retained originals:

```sh
fnlp candidate summarize-semantic-map-job resume \
  --model local-int8.fnlpq --memory-mib "$FNLP_MEMORY_MIB" \
  --semantic-options full-source-review.json --limits summary-job-limits.json \
  --max-input-bytes 65536 --max-chunks 32 --review-max-chunks 32 \
  --synthesize-summary --hierarchical-summary --summary-max-passes 4 \
  --job-dir private/summary-job --key-file private/job-key \
  --job-id "$FNLP_SUMMARY_JOB_ID" --store-results \
  --use-retained-input --max-retained-input-mib 64 \
  --compute-threads 2 --prefill-rows 4 --materialize
```

Retained replay does not open a population file or read stdin. Without input
retention, supply the complete original population on every start and resume.
Only pending documents execute. An interrupted result spool may require
`resume --discard-uncommitted-tail`; authentication always precedes repair
and the default refuses uncommitted tails.

For QA, use `answer-semantic-map-job`, the QA record shape, a separate job
directory/ID, and `--synthesize-answer` in place of the summary mode flags.
Add `--max-question-bytes` to declare the private question ceiling and
`--hierarchical-answer --answer-max-passes 4` when hierarchy is desired.
Repeat these settings on resume.

`--limits` supplies the complete existing `JobLimits` object. Its input
ceiling covers both the raw NDJSON envelope and the declared sum of complete
source and question bytes. Its result ceiling must cover the semantic policy's
combined output. Its five native counters and mask counter must fund the
desired number of complete attempts; increasing item or attempt counts grants
no additional native work. The live corpus's population work flags are absent.

Compact input uses `--input-encoding safe-bpe-v1`. The four
`--max-total-tokenizer-*` flags bound one complete document; the distinct
`--max-invocation-tokenizer-input-bytes`,
`--max-invocation-tokenizer-output-tokens`,
`--max-invocation-tokenizer-pair-checks` and
`--max-invocation-tokenizer-pair-bytes` flags fund complete document
preparation grants across one invocation. Invocation caps default to one
document and must be enlarged explicitly for larger populations. Repeat both
declarations on resume. Byte fallback refuses tokenizer-only flags.

Stdout contains progress and static provenance under
`fnlp-candidate-int8-semantic-source-document-job-v1`, without original
text, questions or result bodies. `--materialize` publishes verified ordered
`materialized.ndjson` only after every document commits. Require a successful
exit and complete metadata delivery for invocation success. Error metadata
warns that durable progress may already exist; it does not promise rollback.

## Library API

Construct an ordinary
`Int8SemanticSourceDocumentBatchPlanner` for one fixed summary or
question-answer policy, then wrap its actual shared owner:

```rust
use franken_nlp::jobs::runner::source::semantic::document::
    Int8SemanticSourceDocumentJobPlanner;

let factory = Int8SemanticSourceDocumentJobPlanner::new(
    semantic_document_planner, // Arc<Int8SemanticSourceDocumentBatchPlanner>
    job_limits,
)?;
```

The source factory must select one of these existing operations:

- Exact final summary bullet/evidence union.
- Flat cited-summary synthesis.
- Bounded hierarchical cited-summary synthesis.
- Synthesized complete-document question answering.
- Bounded hierarchical question-answer synthesis.

Summary records have the form `{id,text,task_args?}`, with absent,
null or empty task arguments. Question-answer records supply
`task_args:{question:"..."}`. The text is always the complete
original source. Records cannot override the fixed source options, review
policy, chunk limits or work limits.

Use `NlpEngine::job_int8_semantic_source_documents` for serial token-major
execution, or `job_int8_semantic_source_documents_scheduled` for bounded
prefill and/or one persistent numerical team. Both accept the actual job
factory, extraction vocabulary, `SourceJobRequest`, `JobHostLimits`,
the document reduction reserve, owned reader and cancellation token.

The scheduled form accepts `Option<Int8PrefillLimits>` and an optional
`(Int8Kernel, usize)` team. Physical prefill and team widths may change
on an explicit authenticated resume after fresh memory admission; they do
not change the private semantic recipe or replenish work.

## Lifetime work

`JobLimits.max_work` remains the sole persisted authority for the five
native counters and generation-mask visits. Every admitted document attempt
reserves its full declared combined generation-and-review work. Failed
reviews, early completion, empty summaries, answer abstention and restart do
not refund that reservation.

The source-only population native ceiling must equal the combined journal
ceiling. The source pipeline retains its separate per-document generation
bound. This prevents a smaller unjournaled source population ceiling from
being renewed by opening another invocation.

Source verification, synthesis quotation verification and exact summary
reducer scans have no separate journal columns. Their authenticated lifetime
bounds must therefore cover the complete per-document declaration for every
permitted attempt. Admission uses checked multiplication by
`JobLimits.max_attempts`; insufficient or overflowing grants refuse.

Compact input keeps a complete-document tokenizer allowance and a separate
invocation allowance. The resident processor reserves each complete-document
grant before preparation, including failed preparation. Both policies
authenticate on resume. The invocation tokenizer allowance may start fresh;
persisted native work, masks and attempts remain spent.

## Authentication and recovery

The private recipe binds the actual source and judge identities, source task
and synthesis/hierarchy settings, compiler limits, chunk and review geometry,
semantic policy, input encoding, invocation work and immutable job limits.
It is derived from the actual resident factory and cannot be installed by
deserializing a caller-supplied recipe.

Resume checks the keyed recipe and original population before tail repair
or pending inference. Original-population and explicitly retained-input modes
share the same contract. A prepared document from another factory is refused
before the journal records an attempt. Committed documents are skipped;
pending documents restart as complete original-document attempts.

Prefixes, native KV and intermediate generations are not durable checkpoints.
Only the complete independently validated generation-plus-review result
enters the result spool. Explicit materialization waits for all items to commit.

## Memory and ownership

`hosted::corpus::jobs::source_semantic::document::int8_source_semantic_document_job_requirements`
provides a pure quote before private population or model I/O. It composes
the existing complete-document summary or QA memory model with original
source/question capacities, both bounded private-recipe buffers, population
ownership, journal and serializer staging, native workspace and optional
team scratch.

The host rederives the quote from the actual factory. Original input owners
and compiler/vocabulary owners survive physical worker join. The complete
output guard survives serialization, spool synchronization and journal
acknowledgement. Cancellation retains its original typed cause.

## Evidence boundary

Full-source review is experimental and same-model-correlated. It preserves
the genuine final generation and original citations, and adds uncalibrated
diagnostics. It does not repair or certify the result, establish citation-only
entailment, or make hierarchical generation equivalent to one-context inference.

Implementation and regression definitions are source-reviewed. Compilation,
executable recovery tests, pinned-model replay, target-host performance and
DSR qualification remain pending. This library requires the existing
metadata-store and hosted-runtime profile on Linux x86-64 or AArch64.
