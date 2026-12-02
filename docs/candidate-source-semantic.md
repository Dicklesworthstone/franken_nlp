# INT8 cited summaries and answers with complete-source review

`fnlp candidate summarize-semantic` and `fnlp candidate answer-semantic` run a
real cited source task, then review its complete statements with the same
resident INT8 model. The combined result preserves the original generation
and source citations and adds separate statement diagnostics.

These candidate commands require `asupersync-runtime`, an explicit local INT8
artifact, and an options file with `experimental_opt_in: true`. The reviewer
is a correlated second read. Its results are uncalibrated diagnostics and do
not certify truth, repair output, or decide acceptance.

For one document that exceeds a single context, use
[`summarize-semantic-map`](candidate-semantic-summary-map.md). That separate
route composes complete-document aggregation or synthesis with full-source
review of every final bullet.

## Complete examples

The checked-in [source](examples/int8-source-semantic/source.txt),
[question and passages](examples/int8-source-semantic/question.json), and
[review options](examples/int8-source-semantic/options.json) are small input
examples. They do not assert a model output or quality result.

```sh
fnlp candidate summarize-semantic docs/examples/int8-source-semantic/source.txt \
  --model /models/candidate-int8.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-input-bytes 512 --max-new-tokens 256 \
  --max-result-bytes 16384 \
  --options docs/examples/int8-source-semantic/summary-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json

fnlp candidate answer-semantic docs/examples/int8-source-semantic/question.json \
  --model /models/candidate-int8.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-input-bytes 512 --max-new-tokens 256 \
  --max-result-bytes 16384 \
  --options docs/examples/int8-source-semantic/answer-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json
```

Summary input is exact UTF-8 source text. Answer input is a strict JSON object
with `question` and `passages`, where every passage has an `id` and `text`.
The optional `--options` file supplies the ordinary task's complete
`SummaryOptions` or `AnswerOptions`. The required `--semantic-options` file
supplies the separate review contract. Both options paths must be bounded
local files; the source input may be `-` for stdin. Unknown fields and duplicate
JSON keys are refused.

## What the review means

The source task remains at `output.source_task`. Its existing citation
guarantee remains structural source membership, and its original semantic
support field remains unchanged. `output.semantic` carries the additional
review receipt, its policy identity, evidence layout, and statement results.

| Diagnostic | Meaning under the explicitly chosen judge policy |
|---|---|
| `entailed` | The complete statement received an entailment result. |
| `contradicted` | The review found contrary evidence. |
| `unsupported` | The review did not find support. |
| `judge_abstained` | The review did not pass the policy's decision thresholds. |
| `not_checked` | There was no eligible statement to review, with an explicit reason. |

Each summary bullet is one statement. An answer becomes one canonically
escaped question/answer claim, which preserves the question's meaning without
treating question text as factual evidence. Review uses the complete original
summary source or all original answer passages. Passage IDs and synthetic
joining separators do not become factual evidence. The receipt records the
passage layout in original UTF-8 byte and Unicode scalar coordinates.

An empty summary and a model-abstained answer remain explicitly not checked.
A failed or cancelled stage produces no successful combined result; failure
is never converted into `unsupported`. Complete-statement review does not
promise exhaustive atomic-claim coverage, and an entailment result does not
upgrade an individual citation into proof that its quote entails the claim.

## Whole-request bounds

The review options are admitted before source options, private source, or model
metadata are opened. The CLI prices the declared maximum source and all
retained review plans, then checks the quote again against the actual bound
request. The task binds the exact original question, passage IDs, passage
ordering, source bytes, task options, model identity and budgets.

The source task and every reviewer use one native context. For the example's
2,048-position context, `judge_budget.max_kv_bytes` is `369098752`
(`2048 * 180224`), the complete resident KV allocation. Change that field with
`--context-tokens`. Every source prompt and review prompt plus its reserved
continuation must fit this context. The configured evidence windows must cover
the complete original evidence; an uncovered tail is refused.

The following bounds have different scopes:

| Bound | Scope |
|---|---|
| `--max-input-bytes` | Complete source input or complete answer JSON input. |
| `--max-new-tokens` / `--max-result-bytes` | Original source generation. |
| `judge_budget` | Each review's context, continuation and result. |
| `limits.max_statements` | All complete statements in the result. |
| `limits.max_claim_bytes` / `max_total_claim_bytes` | One rendered claim / all rendered claims. |
| `limits.max_total_prompt_tokens` / `max_total_projected_logits` | All review planning and scoring. |
| `limits.max_output_bytes` | The combined source-and-review result. |
| `max_model_work` | Generation and every review together. |

The five native work axes are forward positions, projected logits, attention
pairs, projection dot products, and projection multiply-accumulates. The
source task's original maximum reservation remains charged even when it ends
early. Actual generation determines the review claims, so every resulting
review is compiled and preflighted before the first review forward. Review
never obtains a fresh complete-request allowance.

The deadline spans preparation, model loading, generation, review, serialization,
write and flush. Typed cancellation survives both task layers. Native and
preparation owners remain held through physical worker completion, and the
combined output stays charged through delivery. The memory budget describes
the process resource ledger rather than an operating-system RSS limit.

## Compact input and execution schedules

Byte fallback, sequential prompt execution and one compute thread are the
defaults. The following options compose on either command:

```sh
  --input-encoding safe-bpe-v1 --preparation-mib 1024 \
  --max-tokenizer-input-bytes 65536 --max-tokenizer-output-tokens 8192 \
  --max-tokenizer-pair-checks 1000000 --max-tokenizer-pair-bytes 8000000 \
  --prefill-rows 4 --compute-threads 4
```

The compact tokenizer carries its actual initial source-planning work into
every later review. Input bytes, output tokens, pair checks and pair bytes all
share one nonrenewable allowance. Original source bytes and citation coordinates
remain authoritative; changed prompt tokens have their own model-behavior
qualification requirement. Compact responses record the selected policy and
cumulative work in `output.input_encoding`; byte-default responses omit it.

Prompt morsels and compute widths accept values from 1 through 64. One persistent
team spans generation and every review; statement count does not create new
teams. Width includes the coordinator, while runtime threads are additional.
The memory quote separately admits retained plans, one compact encoder,
coordinator prefill storage and child workspaces. Team responses add the
ordinary top-level `compute` receipt. Both commands retain full-vocabulary
review scoring and reject sampling, thinking and tool flags. Generation can
optionally use exact legal-row projection as described below.

## Exact legal-row generation

The one-request `summarize-semantic` and `answer-semantic` commands accept
`--selected-rows N`, with `N` from 1 through 166144. The native decoder projects
every token row allowed by the current output grammar. The cap is a refusal
boundary: if a step permits more than `N` rows, the command fails without a
successful combined result. It never prunes legal tokens, substitutes top-k
sampling, or retries with a different strategy. A cap of 166144 covers the
complete vocabulary; smaller caps can refuse open text generation.

For example, the summary command above can add:

```sh
  --selected-rows 166144 --prefill-rows 4 --compute-threads 4
```

The same option works with the bounded `safe-bpe-v1` input settings. Only the
original source-generation head changes. Each statement reviewer still scores
its complete candidates with full-vocabulary denominators; the review policy,
original evidence, citation coordinates and same-model diagnostic meaning
remain unchanged.

The row cap becomes part of the generation plan's decision identity before
native admission. Completion must match that exact selected strategy and its
native work accounting. The complete maximum source reservation remains charged
alongside every reviewer, even if generation ends early. The memory quote keeps
the complete KV, scratch, masks, preparation and output reservations; this option
does not promise lower resident memory or a measured speedup.

Selected responses include top-level `max_selected_rows` and identify the
generation strategy in `output.source_task.execution`. The combined semantic
execution label stays unchanged. Without the flag, both dense execution and
the response shape remain unchanged. Resident `*-semantic-batch` and retained
`*-semantic-job` commands continue to refuse this flag; their population work
and durable recipe contracts remain full-head.

## Rust API and validation status

`PreparedInt8SourceSemantic::new` consumes a real `PreparedInt8SourceTask`, the
same original `SourceTaskRequest`, a pinned `JudgePlanner`, judge identity and
limits, and `Int8SourceSemanticOptions`. A changed request, encoding policy or
model identity is refused before execution. Use
`Int8SourceSemanticHostLimits::requirements_with_schedule` to quote the complete
retained request and optional prefill storage.

For selected generation, call `PreparedInt8SourceTask::with_selected_rows`
before constructing `PreparedInt8SourceSemantic`. The prepared semantic task
exposes `source_selected_rows()` and `source_execution_version()` so an adapter
can bind its admitted strategy and result. It still consumes the exact original
source request, and all four one-request hosted schedules accept the sealed
strategy. The invocation-ledger execution API retains its full-head population
contract.

`NlpEngine::execute_int8_semantic_source` provides serial execution.
`execute_int8_semantic_source_layer_major`,
`execute_int8_semantic_source_with_threads`, and
`execute_int8_semantic_source_layer_major_with_threads` expose the other
schedules. Serial entries return a guarded `HostedOutput<Int8SourceSemanticRun>`;
team entries return `HostedInt8TeamResult<Int8SourceSemanticRun>`.

## Resident summary and passage-answer populations

`fnlp candidate summarize-semantic-batch` and
`fnlp candidate answer-semantic-batch` keep the model, source compiler, judge,
vocabulary and native workspace resident across ordered NDJSON records.
They retain the same complete-source review contract as the single-record
commands. The task, generation options, review options and budgets are fixed
for the invocation.

Summary records have this shape:

```json
{"id":"memo-1","text":"The board approved the budget on Tuesday."}
```

Answer records put the question in `text` and the complete evidence population
in `task_args.passages`:

```json
{"id":"question-1","text":"When was the budget approved?","task_args":{"passages":[{"id":"minutes","text":"The board approved the budget on Tuesday."}]}}
```

Summary records reject non-null `task_args`. Answer records require the exact
passage object; per-record task selectors, options, budgets, prompt overrides,
token IDs and execution identities are refused. Duplicate JSON keys and
unknown fields reject. An exact `{"flush":true}` record drains the current ID
epoch without refreshing the invocation's work allowances.

For example, save a summary record as `summaries.ndjson` and use the existing
bounded example policies:

```sh
fnlp candidate summarize-semantic-batch summaries.ndjson \
  --model /models/candidate-int8.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-input-bytes 512 --max-new-tokens 256 \
  --max-result-bytes 16384 \
  --options docs/examples/int8-source-semantic/summary-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json \
  --max-requests 100 --prefill-rows 4 --compute-threads 4
```

Use `answer-semantic-batch`, the answer record shape and
`docs/examples/int8-source-semantic/answer-options.json` for QA. Each generation
and every review must fit the declared context. These commands do not truncate,
retrieve from, or split a document. For QA, `--max-input-bytes` bounds the complete
decoded input including the question, joined passage text and canonical passage
manifest; `--max-line-bytes` separately bounds the NDJSON envelope.

The five fields in `semantic-options.max_model_work` bound one complete record,
including generation and every dynamic review. The invocation has six separate
caps: `--max-total-forward-positions`, `--max-total-projected-logits`,
`--max-total-attention-pairs`, `--max-total-dot-products`,
`--max-total-multiply-accumulates` and `--max-total-mask-node-visits`. Each defaults
to **one record's allowance**. `--max-requests 100` permits that many input
records but does not multiply compute authorization. Set all total-work caps
explicitly to fund a larger population. An admitted attempt retains its complete
conservative debit even after early EOS, rejection, cancellation or failure.

Compact input additionally accepts the four `--max-total-tokenizer-*` switches
for input bytes, output tokens, pair checks and pair bytes. They bound actual
work across the whole invocation, including failed preparation and dynamic
review. The ordinary `--max-tokenizer-*` settings still bound one complete
record. Neither a flush nor the handoff from generation to review resets either
allowance. Byte-fallback rejects tokenizer-only switches.

The output starts with candidate provenance under
`fnlp-candidate-int8-semantic-source-batch-v1`, followed by the ordinary ordered
batch frames. Provenance names the task, correlated review scope, selected
prefill/team schedule and any compact invocation policy. Per-record results
retain the source result and diagnostic receipt. The model and all source/review
owners stay admitted until physical worker join; final completion follows that
join and the original deadline. Earlier complete records remain valid after a
later failure. Whole-run success requires both `run_complete` and exit code 0;
a stream with failed records exits unsuccessfully even if it drained cleanly.

Library callers use `Int8SemanticSourceBatchPlanner` and
`NlpEngine::corpus_int8_semantic_source_scheduled` for the four combinations of
serial/persistent-team execution and sequential/layer-major prompts. The pure
`int8_source_semantic_corpus_requirements` quote prices the entire source and QA
geometry before source-options, population or model IO. It is recomputed against
the actual fixed planner before execution. This population route has no durable
resume or automatic retry.

## Validation status

Regression definitions cover exact request binding, full evidence layout,
claim escaping, diagnostic preservation, all model and tokenizer work axes,
cancellation precedence, complete memory admission and rejection before IO.
The population additions cover fixed summary/QA policy, strict passage envelopes,
whole-invocation debit, all four physical schedules, factory/quote agreement,
typed failures through physical completion and provenance. Source review and
diff hygiene are separate from executable validation. Compilation, executable
regression results, model behavior and measured performance remain pending the
repository's controller-owned production DSR validation.

Selected-generation regression definitions cover summary and answer source
binding, exact statement preservation, full-head reviewer work, token structure,
all native work axes, unchanged memory quotes, original maximum reservations,
early argument refusal, publication receipts and population/job isolation.
These additions have received source review; their executable and real-model
schedule/parity gates remain unrun under the same controller DSR requirement.
