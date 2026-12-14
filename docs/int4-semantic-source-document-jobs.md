# Retained INT4 complete-document generation and review

These explicit candidate commands retain and resume complete-document
generation followed by review of every final claim against the full original
source:

- `fnlp candidate source-int4 summarize-semantic-map-job start|resume`
- `fnlp candidate source-int4 answer-semantic-map-job start|resume`

The generation modes and semantic options are the same as the
[complete-document summary/QA review commands](int4-semantic-source-document.md).
Summaries support the exact cited-bullet union, flat synthesis or bounded
hierarchies. QA requires `--synthesize-answer` and optionally
`--hierarchical-answer`. Omit `--question` to require an exact private question
on each record, or supply `--question FILE` to share one question across the job.
Generated prose never replaces original evidence for the final review.

## Population and immutable policy

Supply the complete original ordered NDJSON population on every invocation:

```jsonl
{"id":"first","text":"The complete original source."}
{"id":"second","text":"Another complete original source.","task_args":{}}
```

Summaries and shared-question QA require absent, null or empty `task_args`.
Per-record QA instead uses the strict shape below:

```jsonl
{"id":"first","text":"The complete first source.","task_args":{"question":"When does the agreement expire?"}}
{"id":"second","text":"The complete second source.","task_args":{"question":"Who must provide notice?"}}
```

Every question is required and preserved exactly; unknown or duplicate
arguments refuse. Options, review policies and budgets remain fixed for the
job. Durable populations do not accept flush controls. The immutable
`--max-question-bytes` declaration bounds each decoded private question,
defaulting to the smaller of 16,384 and the semantic policy's `max_claim_bytes`.
This flag conflicts with a shared `--question FILE`.

Start requires `--store-results`, an existing protected `--job-dir`, the
expected `--job-id`, a protected `--key-file` containing exactly 32 raw
secret bytes, and an explicit immutable `--limits` JSON file. Retention is
opt-in; ordinary corpus commands do not create a job.

Resume authenticates the original population and keyed private recipe
before repair or inference. The recipe binds the actual source and judge
identities, group width, any shared private question, complete task options,
compiler limits, source and review chunking, synthesis/hierarchy policy,
tokenizer policy, question capacity and immutable lifetime limits. Each
per-record question is authenticated with its original source inside the
keyed population. Changing a question refuses resume even when its record ID
and source text are unchanged. Changing a shared question, question capacity
or review threshold also refuses the original job. Only pending records execute.

Every durable result contains the original generation and the complete
final full-source review. A successful generation followed by failed review
cannot commit a generation-only prefix. Earlier acknowledged results remain
committed when a later attempt fails.

## Work and encoding scopes

| Declaration | Scope and debit |
| --- | --- |
| Generation work flags and semantic-options work | One complete document, including all selected generation passes and final-claim reviews |
| `JobLimits.max_work` | Exact lifetime five-axis native and mask authority, shared by all records and attempts |
| `JobLimits.max_attempts` | Lifetime attempt ceiling; interrupted or failed admitted attempts remain spent |
| Source verification fields, matches and scans | Each full document allowance is funded for every permitted lifetime attempt, using checked arithmetic |
| Per-record QA discovery verification | A separate full discovery allowance is funded for every permitted attempt; final citation verification cannot borrow or renew it |
| Summary reducer scans | Full per-document reducer allowance funded for every permitted lifetime attempt |
| `--max-total-tokenizer-*` | One actual complete-document compact-tokenization ledger, including failed probes, reconstruction, generation and review |
| `--max-corpus-tokenizer-*` | Nonrefundable whole-document reservations across one invocation; default is one document allowance |

The source and combined generation-plus-review native population caps equal
the journal's lifetime native limits. Masks also match the journal exactly.
Resume cannot replace those limits with a new grant.

Compact-tokenizer population reservations are invocation-local. The same
declared allowance is authenticated and repeated on resume; it is not a
durable measured tokenizer counter. Each attempt reserves its complete
document grant before preparation, and failures never refund it. Actual
document tokenizer work stays in the sealed combined result. Byte fallback
rejects tokenizer-only population flags.

For summaries and shared-question QA, `--max-input-bytes` must equal
`JobLimits.max_input_bytes_per_item`. For per-record QA, the immutable item
limit must be at least the checked sum of `--max-input-bytes` and the declared
question capacity. Neither source nor question can borrow the other's
individual allowance. The item limit must also fit each complete encoded
NDJSON envelope, so allow room for IDs, field names, framing and JSON escaping.
The stored-result cap must cover `semantic-options.limits.max_output_bytes`,
which includes the complete generation and every review.

## Start and resume

The following uses an independently pinned candidate snapshot and already
prepared private policy, key and job-limit files. Choose memory and work
ceilings for the actual source/review geometry; these example memory values
are explicit admission ceilings, not measured capacity claims.

```sh
fnlp candidate source-int4 summarize-semantic-map-job start documents.ndjson \
  --snapshot model.int4 --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 --preparation-mib 1024 \
  --max-input-bytes 1048576 \
  --semantic-options review.json \
  --store-results --job-dir reviewed-job \
  --job-id "$JOB_ID" --key-file job.key --limits job-limits.json \
  --compute-threads 4 --materialize
```

Resume with `resume` and the same complete population, policies, question
when applicable, identity pin and immutable limits. An interrupted spool
with uncommitted tail bytes refuses by default. Only an explicit
`--discard-uncommitted-tail` permits repair after authentication.

To avoid supplying the original population again, opt in to retained input
at start with `--spool-input --max-retained-input-mib N`, then use
`resume --use-retained-input --max-retained-input-mib N`. Input retention has separate immutable
storage and memory admission. It does not authorize retaining inputs for
ordinary corpus execution.

For per-record QA, use the question-bearing input above and omit a shared
question file:

```sh
fnlp candidate source-int4 answer-semantic-map-job start questions.ndjson \
  --snapshot model.int4 --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 --preparation-mib 1024 \
  --max-input-bytes 8192 --max-question-bytes 512 \
  --synthesize-answer --hierarchical-answer \
  --semantic-options review.json \
  --store-results --job-dir reviewed-answers \
  --job-id "$JOB_ID" --key-file job.key --limits question-job-limits.json \
  --spool-input --max-retained-input-mib 32 --compute-threads 4 --materialize
```

Here `question-job-limits.json` must reserve at least 8,704 decoded input bytes
per item and enough additional capacity for each full encoded record, plus the
complete result, snapshot, attempt and native-work ceilings. The semantic and
source policies must fund the selected chunk/hierarchy/review geometry. These
are unexecuted command shapes, not measured model-capacity recommendations.

For a shared question, add `--question question.txt` instead of
`--max-question-bytes`, and use empty task arguments. Add
`--hierarchical-answer` only when requested. Summary synthesis is equally
explicit through `--synthesize-summary` and `--hierarchical-summary`.
Repeat all semantic declarations exactly on resume.

## Publication and process lifetime

Stdout contains bounded job progress and provenance metadata under protocol
`fnlp-candidate-int4-semantic-source-document-job-v1`. Private source,
question and result content remains in the explicit protected job store.
`--materialize` publishes verified `materialized.ndjson` after all records
commit, without replacing an existing output.

Failure after durable acknowledgement never implies rollback. Diagnostics
include `durable_progress_may_exist: true`; authenticate the stored job
before deciding whether an explicit resume is necessary.

Serial execution is the default. `--compute-threads 2..64` keeps one
persistent numerical team across every pending document, synthesis pass and
review. Physical team width may change on resume after fresh admission,
without changing the semantic recipe or replenishing native work.

The full source/review, retained-population, recipe, journal, serializer,
output, native context and team memory peak is quoted after bounded fixed
policy/shared-question and job-limit reads, before key, population or model IO.
Per-record QA prices the declared maximum original source and question
allocations, their active prepared copies, the encoded record and all retained
population/input-replay buffers before either private input is acquired.
Source conversion and independently pinned snapshot reload share this path.
The host recomputes the quote from the actual immutable factory. Original
input, population, planners, vocabulary and reservations remain owned through
physical worker join, including cancellation and unwind.

One cooperative deadline covers the invocation. Blocking filesystem calls
are checked between bounded phases, not preempted. This route requires
`metadata-store` and `asupersync-runtime` on Linux x86-64/AArch64. It does not
add selected rows, prompt prefill, native chunk/group cohorts, sampling,
thinking, tools or automatic repair retries.

## Embedding and qualification

Use `Int4SemanticSourceDocumentJobPlanner::new` with the actual
`Arc<Int4SemanticSourceDocumentBatchPlanner>` and immutable `JobLimits`.
The public `int4_semantic_source_document_job_requirements` function quotes
the declared task, review and storage geometry before model or population
IO. Hosted execution uses `NlpEngine::job_int4_semantic_source_documents` or
`job_int4_semantic_source_documents_with_threads` with the existing
`SourceJobRequest` and `JobHostLimits`.

For per-record questions, construct `Int4SemanticQuestionDocumentJobPlanner`
with the actual `Arc<Int4SemanticQuestionDocumentBatchPlanner>` and immutable
`JobLimits`. Use `int4_semantic_question_document_job_requirements` for the pure
quote, then `NlpEngine::job_int4_semantic_question_documents` or
`job_int4_semantic_question_documents_with_threads`. Both input modes share the
same durable host runtime, store, source request and physical ownership path.
Only the genuine sealed generation-plus-review native result is journaled;
the per-record question never becomes a caller-supplied execution callback or
a global recipe default.

The review is an experimental, uncalibrated same-model diagnostic. Full
original-source review does not establish independent truth, atomic-claim
coverage, hierarchy recall or an automatic acceptance policy.

Static implementation review and focused regression definitions are present.
Compilation, executable regressions, authenticated crash/replay qualification,
independently pinned model parity/quality and target-host performance remain
pending under the controller-selected production DSR policy.
