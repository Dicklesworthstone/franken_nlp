# Resident complete-document INT8 semantic summaries and answers

Two candidate commands process complete original documents on one resident
INT8 model:

- `fnlp candidate summarize-semantic-map-corpus`
- `fnlp candidate answer-semantic-map-corpus`

Each record runs the existing complete-document generation pipeline, then
reviews the final summary bullets or synthesized answer against the complete
original source. Discovery, synthesis, hierarchy and review can all span
multiple contexts. The model, native workspace, compiler and optional CPU
team are shared for the population.

These commands require `asupersync-runtime` and a compatible local INT8
artifact. Review is an uncalibrated, correlated second read by the same model.
Original generation, citations and transcripts remain alongside diagnostic
review results. Review does not certify, repair or automatically accept them.

## Fixed policy and record shapes

Summaries use one complete UTF-8 source per record:

```json
{"id":"report-1","text":"The complete original report goes here."}
```

`task_args` may be absent, null or an empty object. Other summary arguments
inside a record are refused. Generation settings come from the command's
fixed `--options` file or typed defaults.

```sh
fnlp candidate summarize-semantic-map-corpus summaries.ndjson \
  --model local-candidate.fnlpq \
  --memory-mib "$FNLP_MEMORY_MIB" \
  --semantic-options full-source-review.json \
  --max-input-bytes 65536 \
  --max-chunks 32 \
  --summary-bullets 8 \
  --review-max-chunks 32
```

Answers carry the complete source in `text` and the private question in
`task_args.question`:

```json
{"id":"report-1","text":"The complete original report goes here.","task_args":{"question":"What changed during this reporting period?"}}
```

```sh
fnlp candidate answer-semantic-map-corpus questions.ndjson \
  --model local-candidate.fnlpq \
  --memory-mib "$FNLP_MEMORY_MIB" \
  --semantic-options full-source-review.json \
  --synthesize-answer \
  --max-input-bytes 65536 \
  --max-question-bytes 4096 \
  --max-chunks 32 \
  --review-max-chunks 32
```

There is no fixed `--question` file in the answer corpus command. Every record
must supply its own nonempty question; unknown keys, duplicate keys and
non-string questions are refused. A record cannot select another task, change
the fixed options, enlarge a budget or supply token IDs.

Use `-` or omit the input path to read NDJSON from stdin. `--max-input-bytes`
bounds the decoded original source, `--max-question-bytes` independently bounds
a QA question, and `--max-line-bytes` bounds the complete JSON envelope.
The examples show declaration shapes; the explicit review policy, context,
work and output limits still need to accommodate the chosen documents.

## Generation and review semantics

Summary populations preserve all three existing generation modes:

| Selection | Generation |
| --- | --- |
| Default or `--reduce-summary` | Exact bullet/evidence union with the final bullet cap applied once |
| `--synthesize-summary` | Final cited synthesis from verified original-source quotations |
| `--synthesize-summary --hierarchical-summary` | Bounded quotation-selection levels and final cited synthesis |

Answer populations require `--synthesize-answer`; add
`--hierarchical-answer` for the existing hierarchical evidence-selection path.

Only the final root bullets or final canonical question/answer claim are
reviewed. Review covers every original-source chunk, including potential
counterevidence outside the quotations selected for synthesis. The question
is part of the QA claim and never becomes source evidence. Empty summaries,
abstained answers and generation outcomes without a final answer retain their
existing explicit `not_checked` status.

Chunked review and hierarchical selection do not claim single-context
equivalence. Citation offsets remain structural source checks; correlated
review does not turn those checks into independent entailment proof.

## Population work is explicitly bounded

Per-document generation limits, review limits and
`Int8SourceSemanticOptions.max_model_work` keep their existing meanings.
The corpus adds an independent cumulative allowance. Increasing
`--max-requests` never increases work.

Before each native attempt, the population reserves the complete
`semantic-options.max_model_work` allowance across all five native axes.
Those reservations are not refunded for an admission failure, early completion
or later review failure. Child results retain their original actual counters.
This conservative policy also covers failed executions that cannot return a
complete actual-work receipt.

| Population flags | Cumulative authority |
| --- | --- |
| `--max-total-forward-positions`, `--max-total-projected-logits`, `--max-total-attention-pairs`, `--max-total-dot-products`, `--max-total-multiply-accumulates` | Complete generation-plus-review reservations |
| `--max-total-mask-node-visits` | Generation masks across complete documents |
| `--max-total-source-fields`, `--max-total-source-matches`, `--max-total-source-scan-steps` | Original-source verification |
| `--max-total-synthesis-fields`, `--max-total-synthesis-matches`, `--max-total-synthesis-scan-steps` | Summary quotation collection and lifting |
| `--max-total-summary-scan-steps` | Exact summary reducer scans |

Each omitted population work limit defaults to one complete document's
declaration. Set the cumulative limits explicitly for a larger population.
The summary-specific limits are unavailable on the answer command. Input,
request, line, output and ID-epoch limits remain separate from model work.

## Compact input and failure debt

Byte fallback remains the default. With `--input-encoding safe-bpe-v1`, three
scopes are distinct:

1. `--max-tokenizer-*` bounds each source encoding or complete
   statement-review preparation.
2. `--max-total-tokenizer-*` bounds one complete document, including failed
   partition probes, reconstruction, synthesis, hierarchy and every review.
3. `--max-corpus-tokenizer-input-bytes`,
   `--max-corpus-tokenizer-output-tokens`,
   `--max-corpus-tokenizer-pair-checks` and
   `--max-corpus-tokenizer-pair-bytes` bound population reservations.

Before preparation begins, the corpus debits the full per-document tokenizer
allowance on all four axes. A failed or cancelled constructor retains that
debit. Flush, failure and short completion never refund it. The corpus caps
default to one document's declared allowance and cannot undercut it.

Provenance labels these as conservative reservations, not measured tokenizer
work. The child's actual encoding receipts remain unchanged. Byte-fallback
runs refuse tokenizer-only flags.

## Resident execution and completion

`--prefill-rows` and `--compute-threads` compose in all four existing serial,
layer-major and persistent-team schedules. When a CPU team is selected, one owned team spans
generation and review throughout the population; this is not a new cohort
scheduler or a measured throughput claim.

Bounded fixed-policy reads occur under the preparation reservation. The
complete generation, review, native, tokenizer, transport, output and worker
frontier is quoted before opening the population or model assets. The current
original source and question, including failed preparations, remain owned
through physical worker completion. Completed combined results retain their
output ownership through checked delivery.

An unsuccessful record never publishes a successful generation-only prefix.
Earlier complete records remain valid if a later record fails. A
`{"flush":true}` record drains a duplicate-ID epoch; it resets neither work nor
the invocation deadline. The final `run_complete` frame follows physical
worker join. Require that frame **and exit status 0** for complete-population
success. These live streams do not provide durable resume.

## Library surfaces and qualification

The shared planner is
`batch::source::quantized::semantic::document::Int8SemanticSourceDocumentBatchPlanner`.
Its `summary` and `question` constructors accept the existing complete-document
factories, fixed judge policy, review limits and
`Int8SemanticSourceDocumentBatchLimits`.

The hosted quote is
`hosted::corpus::source_semantic::document::int8_source_semantic_document_corpus_requirements`.
`NlpEngine::corpus_int8_semantic_source_documents` and its `_scheduled` variant
run the owned ordered stream. A planner can authorize one invocation; replay
and concurrent reuse are refused.

Regression definitions cover fixed request shapes, unchanged complete-result
receipts, nonrefundable work, failed preparation ownership, every cancellation
cause, all schedules, memory admission and CLI routing. Compilation,
executable tests, model parity and performance evidence remain pending the
repository's controller-selected clean-SHA DSR qualification. The feature
Bead remains `in_progress`.

See [complete-document summary review](candidate-semantic-summary-map.md),
[complete-document summary generation](native-summary-populations-int8.md)
and [source semantic review policy](candidate-source-semantic.md) for the
underlying task contracts.

For authenticated interruption recovery over these same complete-document
summary and QA pipelines, use the [durable document jobs](int8-semantic-document-jobs.md)
commands. They retain each complete generation-plus-review result, support
original or explicitly retained input, and preserve lifetime native work.
