# INT8 cited summaries and answers with complete-source review

`fnlp candidate summarize-semantic` and `fnlp candidate answer-semantic` run a
real cited source task, then review its complete statements with the same
resident INT8 model. The combined result preserves the original generation
and source citations and adds separate statement diagnostics.

These candidate commands require `asupersync-runtime`, an explicit local INT8
artifact, and an options file with `experimental_opt_in: true`. The reviewer
is a correlated second read. Its results are uncalibrated diagnostics and do
not certify truth, repair output, or decide acceptance.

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
projection and reject sampling, selected-row, thinking and tool flags.

## Rust API and validation status

`PreparedInt8SourceSemantic::new` consumes a real `PreparedInt8SourceTask`, the
same original `SourceTaskRequest`, a pinned `JudgePlanner`, judge identity and
limits, and `Int8SourceSemanticOptions`. A changed request, encoding policy or
model identity is refused before execution. Use
`Int8SourceSemanticHostLimits::requirements_with_schedule` to quote the complete
retained request and optional prefill storage.

`NlpEngine::execute_int8_semantic_source` provides serial execution.
`execute_int8_semantic_source_layer_major`,
`execute_int8_semantic_source_with_threads`, and
`execute_int8_semantic_source_layer_major_with_threads` expose the other
schedules. Serial entries return a guarded `HostedOutput<Int8SourceSemanticRun>`;
team entries return `HostedInt8TeamResult<Int8SourceSemanticRun>`.

Regression definitions cover exact request binding, full evidence layout,
claim escaping, diagnostic preservation, all model and tokenizer work axes,
cancellation precedence, complete memory admission and rejection before IO.
They have undergone source review and nonwriting syntax parsing. Compilation,
executable regression results, model behavior and measured performance remain
pending the repository's controller-owned production DSR validation.
