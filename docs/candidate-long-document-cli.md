# Candidate long-document map/merge

`fnlp candidate map` processes one original document that does not fit a single
native context. It uses the existing lossless source partitioner, strict-INT8
source mapper, independent result validators and process-hosted model. It does
not concatenate a truncated prefix or require callers to manufacture chunks.

```sh
fnlp candidate map report.txt --task ner \
  --model ./model.fnlpq --memory-mib 8192

fnlp candidate map report.txt --task keyphrases \
  --model ./model.fnlpq --memory-mib 8192

fnlp candidate map report.txt --task summarize \
  --model ./model.fnlpq --memory-mib 8192
```

The runtime-enabled binary (`asupersync-runtime`) and compatible explicit local
candidate artifact are required. No model download, catalog activation, tool
execution, publisher authentication, quality award or release promotion occurs.
Without the runtime feature, refusal precedes input, options and model IO.

## What the output means

Output is one completed candidate JSON response. Its native result contains
ordered independent chunk results, chunk boundaries, source-local evidence,
original-document byte/scalar coordinates, actual and planned work, and the
existing map/reduce lineage. All output retains `evidence=non_authoritative`.
No partial document success is published after cancellation or a failed chunk.

NER does not claim a global entity census or cross-chunk entity resolution.
By default, keyphrases retain per-chunk rankings and summaries retain independently
cited chunk results. Explicit `--reduce-keyphrases` and `--reduce-summary` combine
existing candidates and verified evidence into document-wide results without an
additional neural pass.
Non-overlapping chunk boundaries can split entities or semantic context; exact
source preservation does not establish recall or single-context equivalence.
Source membership is not semantic entailment. Passage QA and schema extraction
have separate task-specific routes under this command; compact input below is
available for NER, keyphrases, cited-summary maps and independent passage QA.
Exact-schema extraction also accepts compact input through its dedicated
`--task extract --schema FILE` route, including explicit source membership.

## Exact capacity instead of a guessed scaffold reserve

The library method `SourceTaskPlanner::int8_map_capacity_with_control` renders
and tokenizes the same segmented, code-owned schema/template fragments as the
actual source task. It prices the selected typed options, reserves all possible
output tokens, and intersects the prompt and context ceilings. No placeholder
source, model call or assumed general-purpose characters/token ratio is used.
Its `Int8SourceMapCapacity::constrain_chunks` method only tightens caller limits.
All actual source chunks still pass the real source encoder and task compiler.

`--max-chunk-bytes` optionally adds a byte ceiling. In default byte mode it is
chosen from that task's available source-token capacity; in compact mode the
default is `--context-tokens` bytes. The explicit byte ceiling may exceed the
source-token ceiling: the existing partitioner verifies actual encoded token
counts and can shrink chunks geometrically. It preserves every source byte,
Unicode scalar boundaries and CRLF pairs. Boundaries are not promised to be
linguistic sentences or the longest possible fitting chunks.

In the default schedule, before weights are materialized, the CLI makes a bounded partition/counting
pass over the real document, computes all five native work counters, and checks
the complete mask allowance. That temporary metadata plan is dropped. The host
then independently rebuilds the deterministic partition and compiles all actual
source-bound grammars before the first native forward. Full source-grammar
compilation is therefore pre-inference, not pre-weight-loading. Completed work,
chunk counts and whole-source coordinates must agree with the CLI preflight.
No second model, alternate tokenizer or inference retry is introduced.

## Native INT8 chunk cohorts

Add `--cohort-chunks N` for extraction, root-object reconciliation, NER,
keyphrases, cited summaries or independent passage QA.
This explicitly schedules up to N independent chunks through shared native
layers. N must be 1 through 64 and no greater than `--max-chunks`; a ragged
final window uses only its actual rows. Width 1 selects the same explicit
selected-row cohort path with one chunk per window. Omitting the option keeps
the default map behavior.

```sh
fnlp candidate map report.txt --task ner --reduce-entities \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --cohort-chunks 4 --compute-threads 4

fnlp candidate map document.txt --task extract --schema schema.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --cohort-chunks 3 --input-encoding safe-bpe-v1

fnlp candidate map report.txt --task summarize \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" --cohort-chunks 4

fnlp candidate map document.txt --task extract --schema schema.json --reconcile-object \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --cohort-chunks 4 --compute-threads 4

fnlp candidate map report.txt --task answer --question question.txt \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --cohort-chunks 3 --input-encoding safe-bpe-v1
```

Set `MEMORY_MIB` to an explicit allowance that fits the host and the complete
modeled request peak. Multiple simultaneous contexts and their retained
results require more memory than a single serial chunk. The CLI checks the
declared native/window, worker, preparation, reduction and output peak before
opening private source, question, options, schema or model files. Object
reconciliation adds separate caller and hosted original/partial-schema and
reducer ownership. QA prices the actual `--max-qa-citations` and
`--max-qa-evidence-spans` allowances, including independent occurrence scans;
ordinary scalar QA also checks that complete peak before private IO.

The cohort route compiles every actual schema/source/question plan and preflights all
future windows before weight materialization. It applies the exact selected
projection strategy before summing whole-document work. The same retained
planner then reconstructs the plans inside the host under the original
tokenizer ledger. Both plans and the completed result remain bound to the
original document, exact question or schema, task, ceilings and physical schedule.

`--max-selected-rows R` requires `--cohort-chunks`. Its domain is 1 through
166144, with default 166144. It bounds the complete set of legal token rows at
each decoding step. If that set is larger than R, the entire document fails;
the route never prunes a legal candidate. A lower cap can reduce the reserved
head-projection work, but cannot discount causal KV, native scratch, retained
outputs or worker storage. All five complete-document work caps still apply.

`--compute-threads` independently chooses the coordinator plus persistent
workers. The same fixed team spans all windows. `--input-encoding safe-bpe-v1`
and extraction `--source-membership` remain available; all exact schemas,
original UTF-8 source coordinates and independent finalizers are retained.
Compact sizing probes, initial preflight and hosted replanning spend from one
nonrenewable operation ledger.

| Combination | Cohort behavior |
| --- | --- |
| `--task extract --schema FILE` | Ordered independent exact-schema JSON strings |
| `--task extract --schema FILE --reconcile-object` | Complete partial maps followed by exact original-schema object reconciliation |
| `--task ner` | Ordered independent entity results and original evidence |
| `--task ner --reduce-entities` | Existing exact surface/type union after complete cohort verification |
| `--task keyphrases` | Independent per-chunk phrase rankings |
| `--task summarize` | Independent cited chunk summaries |
| `--task answer --question FILE` | Independent question-aware answers or abstentions for every nonblank passage |
| `--prefill-rows` | Rejected as an incompatible schedule |
| `--reduce-keyphrases`, `--reduce-summary`, neural summary/answer synthesis | Rejected before private IO |

The complete candidate response places the original semantic document under
`output.document` and cohort/chunk counts, shared decoder steps, planned work
and actual work under `output.cohorts`. The optional top-level `compute` and
`input_encoding` reports retain their existing meanings. Extraction JSON
remains an exact string, including decimal spellings and escapes. The NER
union is derived only after verification of the original complete map.

Object mode retains the existing top-level `root_object` policy, schema
derivation and limits metadata. Under `output.document`, `partial_map`
preserves every exact native JSON string and `object` contains the reconciled
original-schema object and all origins. Only root required fields become
optional in each chunk; nested objects and arrays remain atomic. Equal exact
decimal values may share an origin group without rewriting the native JSON.
Conflicts or missing final required fields refuse the complete invocation.

For QA, the question file remains private and is repeated with the exact
passage manifest in each actual prompt. `output.document` retains the existing
independent-passage answer contract: differing answers remain visible, with
no voting, ranking or synthesized global answer. Every citation is independently
checked against the original source under one cumulative verification budget.
Whitespace chunks retain their logical coverage without native execution.
`output.cohorts.chunks` counts nonblank native passages, and
`output.cohorts.cohorts` counts only logical windows containing native rows;
the document's logical map-batch count may therefore be larger. An entirely
blank document is refused. Source membership establishes exact byte/scalar
evidence, not semantic truth or calibrated answer confidence.

The host retains source, preparation, native/workspace and reduction owners
until every numerical worker physically joins. Returned output and CLI
preparation guards remain alive through complete bounded serialization,
writing and flushing. Any failed chunk, later-window preflight refusal or
cancellation returns no successful document; earlier typed cancellation is
preserved when a later checkpoint reports another cause.

This option belongs only to standalone `candidate map`. Existing streaming,
corpus and retained-job commands keep their independent contracts. The
[library guide](native-int8-structured-map-cohorts.md) covers core and hosted
entrypoints, the separate memory quotes and private completion verification.
Regression definitions and independent source review are present; no build,
executable test, pinned-model parity, physical-drain or performance result is
claimed without the controller's named `production` DSR gates.

## Bounded compact input

Use `--input-encoding safe-bpe-v1` for `--task ner`, `--task keyphrases`,
`--task summarize`, `--task answer --question FILE`, or
`--task extract --schema FILE`. Exact `--reduce-keyphrases` and `--reduce-summary`
remain available with the same policy:

```sh
fnlp candidate map report.txt --task summarize --reduce-summary \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --max-chunk-bytes 4096
```

The bounded encoder preserves original source bytes and excludes template-control
tokens. Its changed prompt tokens bind execution identity and make no
identical-output, tokenizer-parity, task-quality or speed claim.

One cumulative work ledger survives CLI sizing and hosted compilation. Every
accepted and discarded partition probe and actual chunk plan spends from it.
Passage QA additionally charges question sizing and the repeated question and
passage manifest in every actual prompt. Its per-prompt byte ceiling is
`--max-input-bytes` across all three untrusted segments; actual encoded tokens
determine native context fit. Original passage bytes alone authorize citations.
The CLI retains the same planner through hosted execution and final reporting;
another chunk, rejected candidate or hosted replan cannot renew the budget.

Schema extraction additionally charges the initial exact-schema sizing pass
and every repeated schema/source prompt. The per-call byte allowance covers
the requested source candidate plus the complete 64-KiB schema ceiling, bounded
by the encoder's 1-MiB aggregate maximum. Actual partitioning reserves the exact
schema length and its compact token count separately; original byte ceilings
never substitute for native context fit. For example:

```sh
fnlp candidate map document.txt --task extract \
  --schema extraction.schema.json --source-membership \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --max-chunk-bytes 4096
```

The schema stays an exact declarative string, including decimal constants and
formatting; it is never normalized through a JSON-value round trip. Structural
and source-membership modes keep their independent validators. Successful
chunks retain their exact native JSON strings and original source evidence;
this route does not manufacture one globally merged object. Library callers
configure `Int8ExtractionBatchPlanner::with_map_document_encoding` with a
`SafeBpeWorkLimits` value and retain that planner across preflight and execution.
A record-local encoding policy alone cannot authorize complete-document maps.

| Complete-invocation option | Default |
| --- | --- |
| `--max-total-tokenizer-input-bytes` | Eight times `--max-input-bytes` |
| `--max-total-tokenizer-output-tokens` | Eight times `--max-input-bytes` |
| `--max-total-tokenizer-pair-checks` | 268435456 |
| `--max-total-tokenizer-pair-bytes` | 4294967296 |

These are finite limits for the entire invocation; per-call
`--max-tokenizer-pair-checks` and `--max-tokenizer-pair-bytes` also apply.
Set explicit total limits when the complete document needs more probing work.
Exhaustion fails the whole document without byte fallback, retry or partial
success. The policy and all four total limits participate in execution identity.

Successful compact responses add `input_encoding` with the policy, complete
operation limits and cumulative work used. Default byte responses retain their
existing shape. Encoder workspace is admitted before private input/model IO and
charged beside the full retained-plan preparation reserve.

Compact input also supports `--synthesize-answer` and `--synthesize-summary`,
including `--hierarchical-answer` and `--hierarchical-summary`. For example:

```sh
fnlp candidate map report.txt --task summarize \
  --synthesize-summary --hierarchical-summary --summary-max-passes 8 \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --max-chunk-bytes 4096
```

The final neural pass consumes only verified verbatim evidence collected from
discovery. Hierarchical reduction charges every actual evidence-context
fit probe, including rejected groups, and every compiled node against the same
original tokenizer ledger. Neither a new pass nor an equivalent fresh planner
renews that allowance. An empty evidence set performs no synthesis encoding or
native call. Cancellation retains its original kind across dynamic encoding.

For document QA, combine `--task answer --question question.txt` with
`--synthesize-answer --hierarchical-answer`. Every group includes the original
question and canonical passage manifest in its actual fit calculation. Verified
quotations carry original occurrence sets across levels; generated answer prose
never becomes evidence. `--answer-max-levels` and `--answer-max-passes` bound the
whole hierarchy, with every permitted native pass reserved before discovery.
All intermediate native/lifted answers remain visible in the complete result.
See the [hierarchical answer contract](candidate-question-synthesis.md#hierarchical-answers-for-evidence-exceeding-one-context)
for exact caps, memory admission and distinct completion states.

Summary synthesis reserves `--max-input-bytes` per evidence prompt, independently
of `--max-chunk-bytes` for original discovery chunks. Actual encoded counts
decide native context fit. Every final citation is lifted back to the original
document; generated summaries and answers never become source facts. The
`input_encoding` report includes all phases. Synthesis from collected quotes
does not establish full-document equivalence.

Complete-document extraction corpora and retained extraction jobs keep their
separate byte-mode contracts. Passage QA without `--synthesize-answer` retains
independent passage answers and every verified source occurrence. The default
byte routes retain their existing behavior.

## Limits and ownership

`--max-input-bytes` bounds the whole UTF-8 document (65536 by default, at most
1 MiB, with a minimum configured ceiling of four bytes). Source bytes are never
trimmed or normalized. Input may be a local file or omitted/`-` for stdin.
`--options FILE` supplies the selected task's complete existing options object,
capped at 16 KiB; duplicate keys, unknown fields and partial shapes are refused.

Context and per-chunk limits reuse the source command options: 2048 context
tokens, 512 maximum output tokens including EOS, and 1 MiB per native result.
The default maximum is 64 chunks, hard maximum 256; exceeding it fails rather
than losing the document tail. Larger chunk counts can require a larger explicit
`--preparation-mib`. The modeled preparation floor includes aggregate retained
prompt/grammar storage and complete-result staging, not only one chunk.

The default whole-map result cap is 16 MiB (`--max-map-result-bytes`), the live
serialized-value cap is 32 MiB (`--max-live-value-bytes`), and cumulative accepted
values are capped at 64 MiB (`--max-total-value-bytes`). These three caps have a
64 MiB hard maximum. Candidate provenance adds at most 4096 bytes; the explicit
cohort route reserves 8192 bytes for provenance plus its scheduling envelope. The native
host separately reserves transient result/reduction storage and explicit
`--reduction-reserve-mib` headroom, default 64 MiB. These are modeled process
ledger commitments, not measured or operating-system-enforced RSS ceilings.

The five work options are whole-document totals: `--max-forward-positions`,
`--max-projected-logits`, `--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates`. Defaults are 262144, 10000000000, 1000000000000,
1000000000000 and 10000000000000000 respectively. Raising `--max-chunks` never
multiplies these allowances. `--max-mask-node-visits` applies per chunk, while
`--max-total-mask-node-visits` caps the document, default 64000000000. The entire
partition reserves those per-chunk bounds; early completion does not refund them.

One end-to-end cooperative deadline follows input, sizing, loading and native
execution. Tokenizer calls and chunk counts also have finite preparation bounds;
`--max-checkpoints` is the existing native-run allowance, not a claim of a shared
cross-stage checkpoint counter. Blocking IO and in-progress bounded tokenizer
operations are not forcibly preempted. One model load and one hosted map/merge
call serve the document. Native input/workspace drains before delivery; output
and preparation guards survive complete serialization, writing and flushing.

## Validation scope

Added test sources compare capacity and work preflight against real pinned
planners, including exact and one-over boundaries, UTF-8/CRLF preservation,
changed schemas, cancellations, independent work axes, cardinality refusal,
strict options and feature-disabled no-IO behavior. They do not simulate a
successful full-model inference. Rust compilation, Rust tests, model execution,
performance, task quality and controller DSR were not run in this environment.
