# Finite INT8 document scoring cohorts

`fnlp candidate score-cohort` runs a bounded, ordered collection of complete classification, sentiment, or judgment requests in one real native INT8 cohort. Every document keeps its original task compiler, score spaces, decision policy, head set, and finalizer. The native engine shares projection work across the simultaneous heads.

The command reads the complete NDJSON population through EOF and publishes one JSON response after all documents finish. It is useful when the whole collection fits a declared simultaneous head and memory envelope. It accepts an explicit local current-candidate INT8 `.fnlpq` artifact and requires the existing `asupersync-runtime` profile.

## A complete classification example

Create `labels.json`:

```json
{
  "labels": [
    {"id": "positive", "description": "A favorable opinion"},
    {"id": "negative", "description": "An unfavorable opinion"}
  ],
  "mode": "exclusive"
}
```

Create `reviews.ndjson`:

```json
{"id":"review-1","text":"The room was quiet and the staff were helpful."}
{"id":"review-2","text":"The package arrived damaged."}
```

Run:

```sh
fnlp candidate score-cohort reviews.ndjson \
  --task classify \
  --defaults labels.json \
  --model /models/current-int8.fnlpq \
  --memory-mib 32768 \
  --max-documents 2 \
  --max-heads 2 \
  --max-total-input-bytes 1048576 \
  --max-total-output-bytes 4194304
```

Exclusive classification uses one native head per document. The result's document array keeps `review-1` before `review-2`, with the full original classification result under each ID.

The memory value is a process ledger allowance, not an RSS measurement or a universal minimum. Admission derives the selected artifact allowance, simultaneous KV, native workspace, retained preparation and results, serialization, and any worker rows. If that complete peak does not fit, the command refuses before reading private input or opening model metadata.

To use a persistent numerical team, add `--compute-threads 4`. The count includes the coordinator. This selects the existing genuine hosted team execution for the whole cohort; the task and native work limits stay the same.

## Document and defaults contract

The wire schema is the same typed document schema used by `candidate score-batch`:

```json
{"id":"stable-id","text":"Exact original document","task_args":null}
```

Each nonblank line is one document. `task_args` may be absent or null to use the invocation's defaults. A non-null value replaces the complete task arguments for that record. It does not patch the default object, affect subsequent records, or supply an execution identity.

| Task | Defaults file | Complete non-null `task_args` |
| --- | --- | --- |
| `classify` | Labels, optional mode and classification policy, using the existing classification defaults schema | `labels`, `mode`, `policy`, `budget` |
| `sentiment` | Optional axis list and invocation-wide sentiment policy; absent defaults select the existing four axes and default policy | `axes`, `budget`; the invocation's decision policy remains fixed |
| `judge` | An explicit `pairwise`, `rubric`, or `faithfulness` object with that mode's task data and policy | The complete matching judge mode object, including `budget` |

A per-record `budget` has the existing `TaskBudget` fields: `max_input_tokens`, `max_output_tokens`, `max_output_bytes`, `max_grammar_states`, and `max_kv_bytes`. Each may only narrow the host ceiling. Each document must fund all of its simultaneous heads within its own KV allowance; another document's spare grant cannot satisfy that check. Shared defaults receive the host budget automatically.

IDs must be unique, nonempty, no more than 128 UTF-8 bytes, and contain no control characters. Original source and argument strings remain exact. The reader rejects duplicate JSON keys, unknown fields, invalid UTF-8, oversized records, extra documents, and `flush` control messages. Blank lines are allowed and count against the total input-byte ceiling. An empty population is refused.

Classification and judge records need either suitable defaults or complete per-record arguments. There is no invented label set, comparison text, rubric, or claim.

## Count every original head

`--max-documents` and `--max-heads` are required. Both are positive; documents cannot exceed heads, and the native head bound is 64. The total includes every internal head of every complete document.

| Task shape | Heads that remain in the cohort |
| --- | --- |
| Exclusive classification | One head per document |
| Independent multi-label classification | One yes/no head per label, per document |
| Sentiment | One independent head per selected axis; all four by default |
| Pairwise judgment | Both original comparison orders |
| Rubric judgment | Every rubric criterion |
| Faithfulness judgment | The original full-source judgment and all required evidence heads |

For example, three default sentiment documents need 12 heads. Two three-label multi-label documents need six heads. A per-record override may change the head count, so admission uses the actual complete plans as well as the declared upper bound.

A complete document is never divided between cohorts. Documents must fit the existing per-head context limit, including task scaffolding and exact candidate completion. Oversized text is refused; this command does not select chunks or truncate sources.

### Multi-label and sentiment

Set classification defaults to `"mode":"multi_label"` to retain the original independent label decisions. For the two-label example above, two documents need `--max-heads 4`.

Sentiment requires no defaults file:

```sh
fnlp candidate score-cohort reviews.ndjson \
  --task sentiment \
  --model /models/current-int8.fnlpq \
  --memory-mib 32768 \
  --max-documents 2 \
  --max-heads 8 \
  --compute-threads 4
```

Each axis keeps its original full-vocabulary scoring and decision policy. Cohort scheduling does not normalize probabilities across axes or turn raw candidate weights into calibrated confidence.

### Judgment modes

A pairwise defaults file can contain:

```json
{
  "mode": "pairwise",
  "criterion": "Which answer states the requested facts more accurately?",
  "b": "The exact comparison answer shared by these records.",
  "policy": {
    "minimum_margin_milli": 0,
    "maximum_order_disagreement_milli": 4294967295
  }
}
```

Each record's `text` is answer A. Both orders remain part of its complete judgment. For two records, select at least four heads:

```sh
fnlp candidate score-cohort answers.ndjson \
  --task judge \
  --defaults pairwise.json \
  --model /models/current-int8.fnlpq \
  --memory-mib 32768 \
  --max-documents 2 \
  --max-heads 4
```

Rubric mode uses the existing versioned rubric definition, including revision, declared origin digest, scale maximum, and weighted criteria. Each record's text is the rubric document.

Faithfulness mode requires a claim and the existing policy fields: minimum candidate weight, minimum margin, evidence-window bytes, maximum evidence windows, and maximum evidence spans. Each record's text is the complete original source. Source judgments and evidence windows stay in the same complete request; they are not separate provisional successes.

Per-record judge arguments may select a different supported mode while keeping the same pinned host identity and shrinking budget rules.

## Finite resource limits

| Flag | Meaning |
| --- | --- |
| `--max-documents` | Maximum retained complete records; required |
| `--max-heads` | Maximum simultaneous heads across every record; required, at most 64 |
| `--max-total-input-bytes` | Every NDJSON transport byte, including blanks and line endings; default 8 MiB, maximum 64 MiB |
| `--max-line-bytes` | One complete wire line including CR/LF; default 1 MiB, maximum 4 MiB |
| `--max-input-bytes` | Existing per-document source/task-data input bound |
| `--max-result-bytes` | Complete original result allowance for each document |
| `--max-total-output-bytes` | The entire final JSON response, IDs, provenance, receipts, and newline; default 16 MiB, maximum 64 MiB |
| `--context-tokens` | Per-head context ceiling; every simultaneous head's KV is admitted |
| `--preparation-mib` | Retained records, defaults, tokenizers, compiled plans, and staging; larger declared wire envelopes may require a larger preparation allowance |
| `--timeout-seconds` | One cooperative deadline across input, planning, model loading, execution, and publication |
| `--max-checkpoints` | The existing finite native checkpoint allowance for the complete cohort |

The five native work flags bound the whole population: forward positions, projected logits, attention pairs, dot products, and multiply-accumulates. Increasing document count, head count, or compute threads never multiplies these allowances.

Before model loading, the command recomputes the exact host quote from the genuine plans: actual vector capacity, every head's context, summed native work, every original document's complete result allowance, aggregate staging, and actual team geometry. A smaller aggregate output limit cannot remove the memory charge for original results that coexist before final serialization.

With stdin, EOF closes the population. A producer that leaves stdin open leaves this finite command waiting for input. Deadline checks are cooperative; blocking operating-system IO is not preempted.

## Compact input

Add `--input-encoding safe-bpe-v1` to use the existing bounded compact encoder. Byte fallback remains the default.

Each complete record receives one tokenizer allowance shared across its untrusted segments and all its heads. A head does not renew that allowance. For judgment, `--max-tokenizer-input-bytes` and `--max-tokenizer-output-tokens` can explicitly bound all segments of the complete record. The exact encoding policy binds the real plans and appears in compact-result provenance.

Compact encoding changes prompt tokens. The command makes no output, quality, or speed equivalence claim between encoding policies.

## Completion and publication

A successful response includes the candidate artifact provenance, `protocol: "fnlp-candidate-int8-score-cohort-v1"`, the selected task, `status: "complete"`, document/head counts, actual input bytes, planned native work, and the original native cohort receipt. `output.documents` contains one `{id,result}` entry per input document in input order. Team execution adds its separate compute receipt; compact input adds its encoding policy.

All heads and original finalizers must succeed. A malformed later record, exceeded allowance, cancelled task, failed native execution, or oversized final response refuses the population. The complete response is staged and bounded before the first external write. The actual hosted output owner and preparation reservation remain alive through writing and flushing.

A broken output pipe can expose a transport prefix and is reported as an error. Consumers must require a complete JSON object and exit status 0; an incomplete object is never a successful cohort.

The command keeps the current candidate evidence grade. Native cohort execution is not a quality, calibration, promotion, or speed certificate. The existing streaming `score-batch`, durable `score-job`, and one-request scoring contracts continue independently.
