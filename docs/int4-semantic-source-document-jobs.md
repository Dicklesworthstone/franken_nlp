# Retained INT4 complete-document generation and review

These explicit candidate commands retain and resume complete-document
generation followed by review of every final claim against the full original
source:

- `fnlp candidate source-int4 summarize-semantic-map-job start|resume`
- `fnlp candidate source-int4 answer-semantic-map-job start|resume`

The generation modes and semantic options are the same as the
[complete-document summary/QA review commands](int4-semantic-source-document.md).
Summaries support the exact cited-bullet union, flat synthesis or bounded
hierarchies. QA requires one exact private `--question FILE` shared by all
records, `--synthesize-answer`, and optionally `--hierarchical-answer`.
Generated prose never replaces original evidence for the final review.

## Population and immutable policy

Supply the complete original ordered NDJSON population on every invocation:

```jsonl
{"id":"first","text":"The complete original source."}
{"id":"second","text":"Another complete original source.","task_args":{}}
```

`task_args` must be absent, null or empty. Per-record questions, options and
budgets are refused. Durable populations do not accept flush controls.

Start requires `--store-results`, an existing protected `--job-dir`, the
expected `--job-id`, a protected `--key-file` containing exactly 32 raw
secret bytes, and an explicit immutable `--limits` JSON file. Retention is
opt-in; ordinary corpus commands do not create a job.

Resume authenticates the original population and keyed private recipe
before repair or inference. The recipe binds the actual source and judge
identities, group width, fixed private question, complete task options,
compiler limits, source and review chunking, synthesis/hierarchy policy,
tokenizer policy and immutable lifetime limits. Changing the question or
review threshold is a different job. Only pending records execute.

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

`--max-input-bytes` must equal `JobLimits.max_input_bytes_per_item`.
The stored-result cap must cover `semantic-options.limits.max_output_bytes`,
which includes the complete generation and every review. The population's
raw NDJSON record also has to fit the immutable item limit, including JSON
framing and escaping.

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

QA uses `answer-semantic-map-job` with
`--question question.txt --synthesize-answer`, adding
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
policy/question and job-limit reads, before key, population or model IO.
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

The review is an experimental, uncalibrated same-model diagnostic. Full
original-source review does not establish independent truth, atomic-claim
coverage, hierarchy recall or an automatic acceptance policy.

Static implementation review and focused regression definitions are present.
Compilation, executable regressions, authenticated crash/replay qualification,
independently pinned model parity/quality and target-host performance remain
pending under the controller-selected production DSR policy.
