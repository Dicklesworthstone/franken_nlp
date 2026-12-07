# Evidence-only answer synthesis for long documents

`fnlp candidate map --task answer --question FILE --synthesize-answer` adds a
real native answer pass after complete independent passage QA. The final pass
receives the original question and **only independently verified verbatim source
quotes**. Generated passage answers are never promoted into evidence. All passage
answers, differing texts, abstentions and original coordinates remain visible
alongside the final answer.

```sh
fnlp candidate map document.txt \
  --task answer --question question.txt --synthesize-answer \
  --model ./model.fnlpq --memory-mib 12288 \
  --context-tokens 4096 --max-new-tokens 128 --max-chunks 32 \
  --max-synthesis-passages 32 --max-answer-evidence-bytes 16384
```

These are illustrative finite allowances, not measured requirements or assurance
that a particular document fits. The actual evidence set, question, passage
manifest and complete final prompt must fit the existing byte, token and context
limits. A compatible explicitly selected local candidate INT8 artifact and an
`asupersync-runtime` build are required. Nothing downloads or activates a model,
executes tools, or promotes candidate inference to release certification.

## Input and mode selection

Input remains one original UTF-8 document (or `-` for stdin) plus a separate local
UTF-8 question file. The question file cannot be `-`. This is not an NDJSON job or
a retrieval index. The existing `--options` file supplies complete `AnswerOptions`
for both native stages; absent options use the existing defaults. Original text,
question whitespace and Unicode are preserved.

Without `--synthesize-answer`, the original independent-passage QA path is
unchanged. Other map tasks reject synthesis arguments. The evidence
controls require the synthesis switch and cannot silently affect another mode:

| Option | Scope |
| --- | --- |
| `--synthesize-answer` | Explicit additional native answer pass over collected quotes |
| `--max-synthesis-passages` | Complete distinct `(chunk, quote)` passage set; default 32, maximum 1024 |
| `--max-answer-evidence-bytes` | Total verbatim quote bytes; default 16384, intersected with `--max-input-bytes` |

These are refusal thresholds, not top-k selectors. Single-pass synthesis fails
when all collected evidence cannot fit its final context. Explicit hierarchy
selection, described below, permits additional quotation-selection passes.
Exact duplicate quotes in one chunk are deduplicated
only after every proposal's spans and occurrence metadata have been checked.
Equal quotes from different chunks remain distinct evidence passages.

## Hierarchical answers for evidence exceeding one context

Add `--hierarchical-answer` alongside `--synthesize-answer` when collected
evidence needs more than one answer context:

```sh
fnlp candidate map document.txt \
  --task answer --question question.txt \
  --synthesize-answer --hierarchical-answer \
  --model ./model.fnlpq --memory-mib 12288 \
  --context-tokens 4096 --max-new-tokens 128 --max-chunks 32 \
  --max-synthesis-passages 128 --max-answer-evidence-bytes 32768 \
  --answer-max-levels 4 --answer-max-passes 16
```

This explicitly permits lossy selection among verified quotations. At each
level, the planner groups complete quotations using the actual token count for
the **original question, canonical passage manifest and joined evidence**.
Quotes are never split to force a fit. Every group is compiled and admitted
before that level's first native call. The prepared grammars are released after
admission; compact identity/prompt/work witnesses are retained, and one group
is reconstructed and rechecked at a time.

Only verified citations from a group's answer become the next level's evidence.
The generated answer text is retained in the result but is never fed back as
source material. Each retained quote carries all its reachable original-source
occurrences. A nonterminal level must strictly reduce total quote bytes; no
progress, an oversized atomic quote, or exhausted limits fails the whole
operation. A single group at a level supplies the final answer.

| Hierarchy option | Default | Allowed range |
| --- | ---: | ---: |
| `--answer-max-levels` | 8 | 1–16, including the final level |
| `--answer-max-passes` | 16 | 1–256 additional native calls across all levels |
| `--answer-max-tokenizer-calls` | 8192 | 1–65536 grouping attempts |
| `--answer-max-tokenizer-bytes` | 67108864 | 1–1000000000 grouping bytes |

These options require the hierarchy switch. The evidence passage/byte limits
bound the entire initial collection and every subsequent frontier. Raising the
passage limit explicitly expands synthesis planning; ordinary passage QA keeps
its existing limit. Grouping bytes count repeated questions and manifests,
including failed fit probes. Native compilation is additionally bounded to two
preparations per allowed pass, with neither preparation granting new work.

Before discovery, the hierarchy reserves every permitted native pass at the
maximum admitted context and the full per-pass grammar-mask allowance. All five
native work limits, total masks and independent citation-verification limits
remain shared across discovery and every level. Early completion never refunds
that reservation. The CLI checks a simultaneous memory floor for retained
discovery, every allowed native/lifted transcript, evidence frontiers, occurrence
transport, planning witnesses, preparation, native buffers and output staging
before private IO. The resident model is separately charged by the process host.

`--input-encoding safe-bpe-v1` is supported. CLI preflight, hosted discovery
planning, rejected hierarchy probes, admission preparation and execution
reconstruction all spend the original complete-operation SafeBPE ledger. Its
four `--max-total-tokenizer-*` limits are additional to the hierarchy's grouping
limits. A fresh equivalent planner cannot renew the retained operation.

Hierarchy output uses execution
`portable-int8-hierarchical-quote-answer-v1`. It retains `discovery`, ordered
`levels`, and every `passes` entry, including native generated token IDs and the
independently lifted original-source answer. `final_pass` indexes the final
payload without duplicating it. Status is `answered`, `abstained`,
`no_evidence_collected`, or `evidence_exhausted`; the last means that intermediate
selection retained no evidence and no final model pass ran. Reserved work,
actual work, masks, verification usage and grouping work remain visible. Exact
request and nested-result commitments remain private and are checked before
publication. The complete result, including every intermediate receipt, must
fit `--max-map-result-bytes`.

## Bounded prompts and persistent workers

Independent passage QA, single-pass synthesis and hierarchical answers all
accept `--prefill-rows N` (1 through 64) and `--compute-threads N` (2 through 64).
Either option works alone; together they use one admitted projection team for
every prompt morsel, discovery chunk and subsequent evidence pass. Compute
width one remains the serial default. Both byte fallback and explicit
`--input-encoding safe-bpe-v1` retain their existing source contracts.

Add `--compute-threads 4 --prefill-rows 7` to an invocation above after sizing
`--memory-mib` for its full simultaneous quote. Admission includes coordinator
prompt scratch, worker buffers, the original source and question, complete
evidence/reduction state and all retained native transcripts. The CLI checks
this quote before private input or model IO; the host rechecks actual prepared
counts. One owner retains the input and every native reservation through the
physical worker join, including cancellation and failure. The output guard then
keeps the complete result charged through write and flush.

Scheduling leaves every question, source citation, reducer, private completion
binding and nonrenewable work allowance intact. Team responses add a `compute`
receipt beside the existing `output`; the complete semantic QA envelope and its
result-byte cap are unchanged. No measured parity or performance follows from
the presence of these execution routes.

## Native work and completion

Preflight first reserves the work upper bound for a maximum-admitted-context
final answer pass and one final grammar-mask allowance. It subtracts that
reservation from all five whole-invocation native-work axes and from the total
mask allowance before admitting discovery. Every actual nonblank map passage
then preflights against the remainder. The final evidence prompt is unknown until
discovery completes, so its exact task is compiled and admitted afterward. It
must fit the reserved upper bound and the actual resident model/KV capacity.

The five existing map work flags cover both stages together:
`--max-forward-positions`, `--max-projected-logits`, `--max-attention-pairs`,
`--max-dot-products`, and `--max-multiply-accumulates`. Enabling synthesis does not
multiply or reset them. `--max-mask-node-visits` applies to each map pass and the
final pass; `--max-total-mask-node-visits` includes all of them. Early EOS does not
refund reserved work into a later stage.

Only one existing process host, resident model, native engine and cancellation
controller are used. Map grammars drain before the final grammar is built. The
host additionally prices retained map values, copied evidence and origin spans,
final native result/token storage and result staging. These are modeled memory
commitments, not allocator interception or operating-system RSS enforcement.
The complete output guard survives serialization, writing and flushing.

The independent verification flags also remain nonrenewable across the whole
pipeline. `--max-qa-citations`, `--max-qa-evidence-spans` and `--max-qa-scan-steps`
cover discovery verification, evidence rechecks and final citation lifting.
Occurrence fanout is charged before expansion, including duplicates that later
collapse to one original source coordinate. These limits do not replace the
native source task's own bounded validation.

## Original-document citations, not synthetic-join citations

Every collected quote is rescanned inside its original chunk. Its occurrence
indicator and every original byte/scalar span must match. Only then can it become
a final-stage passage. The passage IDs are code-owned local labels, not model
instructions, document fingerprints or persistent entity identifiers.

Final citations must occur wholly inside admitted evidence passages. A quote
that crosses the artificial join between passages is rejected, as are foreign
passage IDs, missing occurrences and malformed local offsets. Every valid local
subquote occurrence is lifted through every corresponding original evidence
occurrence with checked arithmetic and exact source-byte comparison. Overlapping
evidence cannot manufacture multiple original occurrences: lifted coordinates
are sorted and deduplicated before choosing anchored versus ambiguous metadata.

Equal text elsewhere in the document is not newly asserted as support merely
because the final model cited a matching quote. Returned coordinates identify
only occurrences reachable through the collected evidence. UTF-8 byte offsets
and Unicode-scalar offsets remain separate and refer to the unchanged original
source.

## Output and meaning

Successful output is one ordinary candidate provenance envelope whose `output`
has execution `portable-int8-question-verbatim-evidence-synthesis-v1`. It contains
`synthesis`, the final status/answer/original-source citations, and `discovery`,
the complete independent passage-QA result. It also reports evidence counts,
reserved/planned/actual synthesis work, total work, mask accounting and total
independent verification work. Private prompt identities and generated token
transcripts are not published.

The synthesis status is one of:

- `answered`: the final model proposed an answer with checked source citations.
- `abstained`: the final model ran on collected evidence and explicitly abstained.
- `no_evidence_collected`: discovery completed without an answered passage; no
  final model pass ran and no synthetic model-abstention receipt was created.

The final reservation remains visible even in the no-evidence case. Empty or
whitespace-only original inputs retain the existing preflight refusal. A later
failure in discovery, evidence collection, final planning/inference, verification,
cancellation or complete-result sizing publishes no successful partial result.
Transport errors can still leave partial external bytes and are errors, not
successful delivery.

This pipeline compresses the document through model-selected quotes. It does not
prove that every relevant fact was discovered, that chunk boundaries preserved
all context, or that omitted passages contain no contradictory evidence. It is
not full-context-equivalent QA, exhaustive retrieval or a contradiction solver.
Preserving all candidate answers makes disagreement inspectable; it does not
calibrate confidence or decide which candidate is true. Source membership is
structural; semantic support and answer quality remain unassessed. Both model
abstention and no collected evidence are uncalibrated.

## Review the final answer against the complete original document

`fnlp candidate answer-semantic-map` adds complete-original-source semantic
review after the existing answer synthesis. It requires the private question
file, explicit `--synthesize-answer` and an `--semantic-options FILE`
containing complete `Int8SourceSemanticOptions` with
`experimental_opt_in: true`. Add `--hierarchical-answer` to use the
same bounded hierarchy described above.

```sh
fnlp candidate answer-semantic-map document.txt \
  --question question.txt --synthesize-answer \
  --semantic-options review-options.json \
  --model ./model.fnlpq --memory-mib 12288 \
  --context-tokens 4096 --max-new-tokens 128 \
  --max-input-bytes 1048576 --max-question-bytes 16384 \
  --max-result-bytes 16384 --max-map-result-bytes 1048576 \
  --max-chunks 32 --review-max-chunks 64
```

The allowances are illustrative. The fixed semantic policy must cover the
declared source size, the final canonical claim, the combined output and the
complete generation-plus-review work. Its judge KV budget must match the
declared native context. The exact review prompt must also fit that context;
raising a byte allowance alone does not make a claim fit.

Review receives every original-source chunk, including passages omitted from
the quotations used for synthesis. The claim is the versioned prefix
`The proposed answer to this question is supported by the source: `
followed by canonical JSON containing the exact original question and final
answer. The question and generated answer are claim material; neither is
promoted into source evidence. Review retains its original-source byte/scalar
coordinates and conservative contradiction/abstention aggregation.

The combined output uses execution
`portable-int8-complete-question-complete-source-review-v1`.
Its `answer` field preserves the complete original generation result:
discovery answers, final answer, citations and every retained hierarchy pass.
The `semantic` field contains the question-specific claim, review status,
complete-source faithfulness-map result, policy identity and diagnostic
counters. An abstained final answer, no collected evidence or exhausted
hierarchical evidence produces `not_checked` without inventing a review
verdict. A completed diagnostic does not rewrite or automatically accept the
answer.

All five `--max-document-*` native-work axes remain generation limits.
They are intersected with the semantic policy's combined native-work ceiling.
Actual review work must fit the remainder after the original generation
reservation, including every permitted synthesis/hierarchy pass. Early EOS
never refunds generation reservations into review. Discovery, continuation and
citation-verification limits keep their original scope.

| Review control | Scope |
| --- | --- |
| `--review-max-chunks` | Lossless chunks covering the complete original source for the final claim |
| `--review-max-chunk-bytes` | Candidate source chunk bytes; actual claim, manifest and context fit can tighten this |
| `--review-max-tokenizer-calls` | Complete review-map planning attempts |
| `--review-max-retained-result-bytes` | Retained native review results |
| `--review-max-result-bytes` | Complete source-aligned review-map result |
| `--review-minimum-classified-coverage-ppm` | Required classified source coverage; default 1000000 |

The semantic policy's per-claim and total-claim byte limits both cover the whole
canonical question/answer claim, including JSON escaping and its prefix.
Its statement limit must admit at least one statement. Its
`limits.max_output_bytes` caps the complete combined result, independently
of per-pass generation and complete generation-result limits.

Both byte fallback and explicit `--input-encoding safe-bpe-v1` are supported.
Compact input has one nonrenewable `--max-total-tokenizer-*` ledger across
source/question preparation, failed probes, execution reconstruction, every
synthesis pass and final review. The per-call input/token ceiling for each
source encoding and the complete final-claim review preparation is 1 MiB.
Pair-work limits apply over the same existing review-preparation scope.
One equivalent planner cannot renew that allowance or replay a consumed
prepared operation.

Add `--prefill-rows`, `--compute-threads`, or both to use the same four
execution schedules as ordinary complete-document QA. The CLI reads only
bounded fixed-policy files before admitting the complete generation, review,
native, worker and publication memory quote. It then reads the exact source and
question without trimming. The host rechecks the actual prepared policy,
geometry and retained capacities. The original input owner remains alive
through physical worker join; the combined result and output reservation
remain alive through checked serialization, writing and flush. Failures or
cancellation in any stage prevent successful combined publication.

This is an uncalibrated second read using the same model, so its errors can be
correlated with generation. Complete-source coverage does not establish
single-context equivalence, exhaustive fact discovery or independent factual
proof. The existing synthesis-only command retains its original behavior.

Library callers use
`batch::source::quantized::question::semantic::PreparedInt8SemanticQuestionDocument`.
The pure `hosted::int8_semantic_question_document_requirements` quote
precedes private-input/model IO. `NlpEngine::execute_int8_semantic_question_document`
and its `_layer_major`, `_with_threads` and
`_layer_major_with_threads` variants execute the same sealed operation.
The result's private completion checks bind the real answer, original request,
policy and complete review without serializing private request commitments.

Model-free regression definitions cover canonical question/answer claims,
original-source coverage beyond selected quotations, unchanged results,
abstention, request substitution, one-attempt execution, cumulative work,
typed cancellation, memory admission and all four hosted/CLI schedules.
They have been source-reviewed but not executed. The controller-owned DSR
qualification and pinned-model checks remain outstanding.

## Embedding and validation status

Library applications use `SourceQuestionSynthesis` and
`QuestionSynthesisLimits` in
`tasks::source_planning::quantized::long::question::synthesis`. The planner exposes
`preflight_int8_question_synthesis_with_control` and
`plan_int8_question_synthesis_with_control`. The consumed prepared value executes
both stages and does not accept caller-invented inference receipts. The hosted
entry point is `NlpEngine::synthesize_int8_document_answer` with
`SourceMapConfig<SourceQuestionSynthesis>`.

For hierarchical execution, use `hierarchy::QuestionHierarchyLimits`,
`preflight_int8_question_hierarchy_with_control`,
`plan_int8_question_hierarchy_with_control`, and
`NlpEngine::synthesize_int8_document_answer_hierarchical`. The shared pure
`hierarchy::memory::workspace_bytes` quote covers complete retained reduction
state; input/grammar, native workspace and output have separate ownership.

All three hosted base methods (`answer_int8_document`,
`synthesize_int8_document_answer`, and
`synthesize_int8_document_answer_hierarchical`) also expose `_layer_major`,
`_with_threads`, and `_layer_major_with_threads` variants. Hierarchy limits
precede schedule arguments; team calls take the kernel and compute width, then
optional prefill limits, followed by cancellation. Prepared native values expose
`execute_layer_major_with_control` for the same source-bound operation.

Model-free regression definitions cover quote-only inputs, full-stage
reservations, Unicode lifting, overlap/duplicate handling, passage-join refusal,
late corruption, cancellation, no-evidence accounting and mode isolation. Added
hierarchy cases exercise multilevel selection, every group's pre-forward
admission, exact witness replay, strict progress, all six work/mask boundaries,
complete intermediate receipts, compact-ledger continuity, same-geometry request
substitution, all eleven cancellation causes and simultaneous memory quotes.

Source/API, ownership and targeted GitHub diff review were performed. Compilation,
Cargo tests, scripts, Actions, DSR and full-model execution were not run under the
repository's controller-owned validation policy. These are added test definitions,
not passing-test evidence; no build, parity, quality, performance or release claim
is made.
