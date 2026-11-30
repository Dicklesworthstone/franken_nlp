# Retained INT8 summaries and answers with complete-source review

`fnlp candidate summarize-semantic-job start|resume` and
`fnlp candidate answer-semantic-job start|resume` retain one complete source
result and its configured semantic reviews per original item. They use the
same native source and review tasks as the live commands documented in
[candidate-source-semantic.md](candidate-source-semantic.md).

Each committed result preserves the original summary or answer, its citations,
and the complete-source correlated review. A generation or review failure
commits no partial result for that item. An empty summary or model-declared
answer abstention remains `not_checked`; it does not become an affirmative
semantic judgment.

The commands require the `metadata-store` and `asupersync-runtime` features on
Linux x86-64 or AArch64. They remain current-candidate functionality. Review is
an explicit, experimental, uncalibrated second read by the same model; it does
not independently prove correctness, repair results, authorize acceptance, or
upgrade structural citation validity into semantic support.

## Input and fixed policy

Summary input uses one exact source per NDJSON record:

```json
{"id":"report-1","text":"Ada delivered the report on Monday. The team approved it."}
{"id":"report-2","text":"Bea delivered the report on Tuesday. The team requested one revision."}
```

Answer input places the question in `text` and every original passage in
`task_args.passages`:

```json
{"id":"question-1","text":"Who delivered the report?","task_args":{"passages":[{"id":"p1","text":"Ada delivered the report on Monday."},{"id":"p2","text":"The team approved the report."}]}}
{"id":"question-2","text":"When was the report delivered?","task_args":{"passages":[{"id":"p1","text":"Bea delivered the report on Tuesday."}]}}
```

Summaries refuse non-null `task_args`. Answers require the strict passages
object; extra fields cannot supply task selectors, source options, budgets,
review policy, token IDs, or execution authority. Questions and passage IDs
are not factual evidence. Reviews cover all original passage text, rather
than only the cited subset. Duplicate item IDs anywhere in the complete
population and live-stream `flush` controls are refused.

`--options` supplies one complete `SummaryOptions` or `AnswerOptions` object
for the entire job. Omission uses the typed task default. `--semantic-options`
is required and supplies the complete `Int8SourceSemanticOptions`, including
`experimental_opt_in: true`. Resume must reconstruct the same fixed settings;
moving a file is allowed, while changing the settings changes the authenticated
recipe. Relevant prompt, layout, compiler, source-validation and judge versions,
both actual compiler identities, task budgets, work ceilings, and encoding
policies are bound into that private recipe.

## Start and explicitly retain input

Supply an existing protected job directory, a separate protected regular file
containing exactly 32 random raw key bytes, and a fresh random 128-bit job ID
written as 32 lowercase hexadecimal characters. The commands do not create
these resources. The following examples assume they already exist; replace
the illustrative paths and job IDs with your own.

Save the summary NDJSON above as `summary.ndjson`, then run:

```bash
fnlp candidate summarize-semantic-job start summary.ndjson \
  --model model.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-new-tokens 128 --max-result-bytes 16384 \
  --max-input-bytes 4096 \
  --options docs/examples/int8-source-semantic/summary-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json \
  --limits docs/examples/int8-source-semantic/job-limits.json \
  --job-dir private/summary-job \
  --job-id 0123456789abcdef0123456789abcdef \
  --key-file private/job-key --store-results \
  --spool-input --max-retained-input-mib 16 \
  --compute-threads 4 --prefill-rows 8 --materialize
```

The example limits fund at most four complete source-plus-review attempts for
at most two input items. Its native work ceilings are four times the existing
example semantic policy's per-attempt ceilings, and its lifetime mask ceiling
is four times the CLI's default per-attempt mask allowance. These are explicit
admission examples, not measured runtime or quality recommendations. Actual
generated statements still have to fit every prompt, work, claim, and result
bound; a refusal remains a failed attempt.

For answers, use the answer NDJSON and fixed answer options with a separate
job directory and job ID:

```bash
fnlp candidate answer-semantic-job start answers.ndjson \
  --model model.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-new-tokens 128 --max-result-bytes 16384 \
  --max-input-bytes 4096 \
  --options docs/examples/int8-source-semantic/answer-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json \
  --limits docs/examples/int8-source-semantic/job-limits.json \
  --job-dir private/answer-job \
  --job-id fedcba9876543210fedcba9876543210 \
  --key-file private/job-key --store-results \
  --spool-input --max-retained-input-mib 16 \
  --compute-threads 4 --prefill-rows 8 --materialize
```

`--store-results` is required consent to retain private outputs. Input
retention has separate consent: `--spool-input` stages exact original
envelopes under the job lock and authenticates the complete typed population
before inference. The explicit retained-input byte ceiling includes framing
and does not enlarge logical item, snapshot, or work limits. Creation retains
one raw envelope at a time alongside the complete bounded descriptor index.

If input retention is omitted, each start or resume instead receives the
complete original NDJSON population. Admission includes that population's
memory. The unchanged originals are required even when most results have
already committed.

## Resume pending records

For a job started with retained input, use `--use-retained-input` and omit the
population positional argument:

```bash
fnlp candidate summarize-semantic-job resume \
  --model model.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-new-tokens 128 --max-result-bytes 16384 \
  --max-input-bytes 4096 \
  --options docs/examples/int8-source-semantic/summary-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json \
  --limits docs/examples/int8-source-semantic/job-limits.json \
  --job-dir private/summary-job \
  --job-id 0123456789abcdef0123456789abcdef \
  --key-file private/job-key --store-results \
  --use-retained-input --max-retained-input-mib 16 \
  --compute-threads 2 --prefill-rows 4 --materialize
```

Retained replay does not open a population file or read stdin. It authenticates
the retained inputs, committed result frames, exact recipe, key, job ID and
lifetime limits under the existing exclusive job lock. Missing, corrupt, or
uncommitted retained input cannot fall back to an external source. Only pending
records run; committed output bytes remain unchanged.

After an interruption, uncommitted result-spool bytes or output stages may
require the explicit `resume --discard-uncommitted-tail` option. Authentication
precedes any repair, and the default refuses uncommitted tails. No automatic
retry occurs. A changed population or task policy requires a different job.

The four physical schedules are supported: serial token-major execution,
bounded layer-major prefill, one persistent worker team, and their composition.
Physical `--compute-threads` and `--prefill-rows` widths may change on resume;
they do not change the semantic recipe or replenish durable work. The example
resume deliberately selects different widths.

## Lifetime and invocation limits

`JobLimits.max_work` is the sole authority for lifetime forwards, projected
logits, attention pairs, projection dot products, multiply-accumulates, and
generation-mask node visits. `max_attempts` bounds durable attempts separately.
Before its first native forward, an admitted item attempt reserves the entire
semantic policy's five-axis `max_model_work` and its per-attempt mask allowance.
Unused work is not refunded after early EOS, an empty review, failure,
cancellation, publication failure, or resume. Increasing the input count,
attempt count or worker count grants no extra native work. The live batch
commands' native `--max-total-*` flags are deliberately absent from jobs.

`JobLimits.max_input_bytes_per_item` bounds the complete raw NDJSON record.
The source planner also uses that exact authenticated byte ceiling for the
complete decoded source input. For QA this includes the question, joined
passages, and canonical passage manifest. Checking the question alone is
insufficient. The outer CLI `--max-input-bytes` must cover the immutable item
ceiling; every original source and each review prompt must also fit context.
The commands perform no retrieval, truncation, or document chunking.

Byte-fallback input is the default. To select compact input, add
`--input-encoding safe-bpe-v1`, the desired per-attempt `--max-tokenizer-*`
limits, and optionally the four `--max-total-tokenizer-*` invocation limits.
Actual work from original source/question/manifest preparation and every
dynamic review uses the same invocation ledger, including failed preparation.
Both sets of declared limits are authenticated and must match on resume.
The tokenizer counter starts fresh for each explicitly admitted invocation;
persisted native work, masks and attempt counts remain spent. Byte-fallback
rejects tokenizer-only flags and omits compact metadata.

## Memory, output and completion

The CLI establishes its caller preparation reservation before reading the
bounded semantic-options and job-limits files. It then admits the complete
source/review geometry, two bounded private recipe buffers, selected input
ownership, strict parser and descriptor storage, journal and serializer
staging, combined output, native context/scratch, optional prefill storage and
persistent worker workspace before key, source-options, population or model IO.
The actual pinned factory is compared against every declared setting and
the same quote before weights load. Equal memory geometry does not authorize
a changed source or review policy.

The blocking host owns the actual compiler pair, recipe, vocabulary, input,
native workspace and result guards through durable acknowledgement and physical
worker join. The original invocation deadline spans parsing, planning, loading,
execution, cleanup, and the final metadata flush. Arbitrary blocking IO remains
cooperative.

Stdout uses protocol `fnlp-candidate-int8-semantic-source-job-v1` and contains
metadata: model provenance, the explicit correlation/calibration/evidence
scope, selected schedules and encoding declarations, and progress counters.
It does not contain source text, questions, passages, generated results or
review bodies. The progress object reports the task, operation, expected job
ID, committed items, attempts, durably reserved work, committed spool bytes
and materialization status. `--materialize` publishes the existing verified,
ordered `materialized.ndjson` only after all results commit.

Require a successful exit and complete metadata delivery for invocation
success. An error may occur after earlier records—or all records—have durably
committed. Error metadata explicitly says durable progress may exist; it does
not promise rollback. Use the existing authenticated job status/verify/output
tools or explicitly resume with the original contract.

## Validation status

The implementation includes model-free parser, fixed-policy, exact-factory,
memory, cancellation, recipe and authenticated replay regression definitions.
Source review and Rust syntax parsing are separate from executable validation.
Controller-owned clean-SHA DSR production compilation/tests, real-artifact
schedule equivalence, interruption/resume campaigns and task-quality
qualification remain required. No test execution, numerical equivalence,
quality or performance result is claimed by these examples.
