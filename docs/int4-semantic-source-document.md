# Complete-document INT4 summary and QA review

`fnlp candidate source-int4 summarize-semantic-map` and
`answer-semantic-map` compose the existing complete-document source tasks
with a complete-source faithfulness review of their final claims. Both
commands require `asupersync-runtime` and an explicit
`Int4SourceSemanticOptions` JSON file.

## Supported generation modes

| Command and flags | Original generation | What the second reader checks |
| --- | --- | --- |
| `summarize-semantic-map` | Exact cited-bullet union, with the final bullet cap applied once | Every final bullet |
| `summarize-semantic-map --synthesize-summary` | One synthesis pass over verified original-source quotes | Every final synthesized bullet |
| `summarize-semantic-map --synthesize-summary --hierarchical-summary` | Bounded hierarchical quote selection and final synthesis | Every final synthesized bullet |
| `answer-semantic-map --question question.txt --synthesize-answer` | Complete-document answer synthesis | The exact private question and final answer together |
| `answer-semantic-map --question question.txt --synthesize-answer --hierarchical-answer` | Bounded hierarchical answer synthesis | The exact private question and final answer together |

The input is one complete UTF-8 source document, or `-` for stdin. QA reads
the private question from a separate bounded local file. Generation options
use the original `--options FILE` schemas and synthesis/hierarchy flags.

Every attempted claim reviews **all original-source chunks**, including
uncited and potentially contradictory evidence. Generated prose and the
question do not become factual evidence. The review's chunking is independent
of discovery and synthesis; no selected source window substitutes for the
complete document.

## Commands

This bounded example declares at most eight generation chunks and eight
review chunks per statement. The settings are explicit resource ceilings,
not a measured capacity or quality recommendation.

Create a complete review policy, for example `document-review.json`:

```json
{
  "schema_version": 1,
  "experimental_opt_in": true,
  "judge_policy": {
    "minimum_candidate_weight_ppm": 0,
    "minimum_margin_milli": 0,
    "evidence_window_bytes": 512,
    "max_evidence_windows": 2,
    "max_evidence_spans": 8
  },
  "judge_budget": {
    "max_input_tokens": 1985,
    "max_output_tokens": 64,
    "max_output_bytes": 65536,
    "max_grammar_states": 4096,
    "max_kv_bytes": 369098752
  },
  "limits": {
    "max_statements": 4,
    "max_source_bytes": 8192,
    "max_claim_bytes": 4096,
    "max_total_claim_bytes": 16384,
    "max_total_prompt_tokens": 262144,
    "max_total_projected_logits": 10000000000,
    "max_output_bytes": 16777216
  },
  "max_model_work": {
    "forward_positions": 262144,
    "projected_logits": 10000000000,
    "attention_pairs": 1000000000000,
    "projections": {
      "dot_products": 10000000000000000,
      "multiply_accumulates": 10000000000000000
    }
  }
}
```

An exact final summary with at most four bullets:

```bash
fnlp candidate source-int4 summarize-semantic-map document.txt \
  --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --semantic-options document-review.json \
  --memory-mib 32768 --preparation-mib 1024 --context-tokens 2048 \
  --max-input-bytes 8192 --max-chunks 8 --max-chunk-bytes 1024 \
  --max-summary-bullets 4 \
  --review-max-chunks 8 --review-max-chunk-bytes 1024
```

For neural summary synthesis, replace `--max-summary-bullets 4` with
`--synthesize-summary --synthesis-bullets 4`. Add
`--hierarchical-summary` and the existing `--summary-max-*` controls for
bounded hierarchical synthesis. Exact-union and synthesis flags retain their
original conflict rules.

A synthesized answer using source conversion:

```bash
fnlp candidate source-int4 answer-semantic-map document.txt \
  --source-dir ./pinned-source --source-manifest ./conversion-source.json \
  --question question.txt --synthesize-answer \
  --semantic-options document-review.json \
  --memory-mib 32768 --preparation-mib 1024 --context-tokens 2048 \
  --max-input-bytes 8192 --max-chunks 8 --max-chunk-bytes 1024 \
  --review-max-chunks 8 --review-max-chunk-bytes 1024
```

Add `--hierarchical-answer` and the existing `--answer-max-*` controls to
enable bounded answer hierarchy. All evidence must fit the selected
generation and review policies; insufficient context, chunk, claim, work or
memory allowance returns no complete result.

Both commands support `--compute-threads N` from 1 through 64. One persistent
numerical team spans generation, every hierarchy pass and every review head.
Native chunk cohorts, hierarchy-group cohorts, packed prompt prefill,
selected output rows, sampling and thinking are not supported by this
composition.

Source conversion and independently digest-pinned snapshot reload use the
same native pipeline. Optional `--save-snapshot` follows actual generation
preparation and admission. The prepared document stays charged during the
save; a later review failure can still leave a successfully saved snapshot.

## Work, memory and compact input

The generation flags keep their original whole-document meanings.
`max_model_work` in the semantic options is the **combined invocation
ceiling** across all five native work axes. The effective source ceiling is
the componentwise minimum of the original source declaration and this
combined ceiling. Source reservations are not refunded to review after
early EOS. Every actual review map is prepared and preflighted before the
first review forward.

The review flags are:

- `--review-max-chunks` and `--review-max-chunk-bytes`: complete-original-source
  partitioning for each final claim.
- `--review-max-tokenizer-calls`: finite lossless partitioning probes for each
  review.
- `--review-max-retained-result-bytes` and `--review-max-result-bytes`: retained
  and serialized bounds for one complete-source review.
- `--review-minimum-classified-coverage-ppm`: the existing whole-source
  aggregation policy, defaulting to 1,000,000.

The semantic options additionally bound total statements, individual and
aggregate claim bytes, aggregate review prompt tokens, projected logits and
combined output. `--max-map-result-bytes` continues to bound the original
generation. Every cap must be compatible; a larger combined output allowance
does not enlarge an original source or review cap.

Byte fallback is the default. With `--input-encoding safe-bpe-v1`, one
nonrenewable tokenizer ledger covers source sizing probes, preparation,
execution reconstruction, all synthesis/hierarchy passes, final claims and
every review head. Failed preparation retains its actual debit. The four
`--max-total-tokenizer-*` flags bound this complete document attempt.

A review call may include source bytes plus a claim, so the CLI admits the
encoder's one-MiB input/output per-call envelope. The complete grant must
fund at least one declared call. For the 8-KiB examples above, compact input
therefore needs explicit complete grants, such as:

```text
--input-encoding safe-bpe-v1
--max-total-tokenizer-input-bytes 8388608
--max-total-tokenizer-output-tokens 8388608
--max-total-tokenizer-pair-checks 268435456
--max-total-tokenizer-pair-bytes 4294967296
```

These are finite work allowances and may still be exhausted by repeated
probes or large claims. The reported receipt separates generation, review and
total tokenizer work.

Bounded fixed policy, generation options and the actual private question are
read under a preparation reservation. The subsequent pure execution quote
uses that real immutable task and includes all retained source programs,
reconstruction, review maps, final results, original question capacity,
native KV, encoder workspace and optional worker rows before source/model IO.
Actual preparation is checked against the same quote. The original source,
factory, judge and outputs remain owned through physical worker join and
checked JSON publication.

## Result and failure contract

The outer protocol is `fnlp-candidate-int4-semantic-source-document-v1`.
The complete result preserves the original generation under
`output.generation` and adds the review receipt under `output.semantic`.
It also reports reserved and actual native work, mask charges, review prompt
tokens, head counts and optional complete tokenizer work. Physical worker
metadata stays separate from semantic output.

The receipt reports `entailed`, `contradicted`, `unsupported`,
`judge_abstained`, or `not_checked`. Empty summaries and abstained answers
receive an explicit no-check reason. Generation failure, incomplete review,
resource refusal and cancellation are errors, not abstentions. No
generation-only prefix is returned when a later stage fails. Callers must
require a complete JSON object and successful process exit; an external
writer can fail partway through publication.

The same model generates and reviews. The receipt is explicitly
`same_model_correlated: true`, uncalibrated and non-authoritative. Full-source
review does not prove citation-only entailment, atomic-claim coverage,
hierarchy recall, full-context equivalence or an acceptance decision.

## Embedding APIs and qualification

Use `PreparedInt4SemanticSourceDocument::new` with the actual
`Int4SourceDocumentBatchPlanner`, original source, model-bound
`Int4JudgePlanner`, semantic options and review limits. The prepared owner is
single-attempt and seals the real task, private question and source authority.

The hosted API exposes:

- `int4_semantic_source_document_requirements`
- `Int4SemanticSourceDocumentHostLimits`
- `NlpEngine::execute_int4_semantic_source_document`
- `NlpEngine::execute_int4_semantic_source_document_with_threads`

## Resident complete-document corpora

Use `fnlp candidate source-int4 summarize-semantic-map-corpus` or
`answer-semantic-map-corpus --synthesize-answer` to
run the same complete generation and review on ordered NDJSON with one
resident model, vocabulary, source compiler and judge. All five generation
modes in the table above remain available, including explicit hierarchies.

```jsonl
{"id":"document-1","text":"The complete original source."}
{"id":"document-2","text":"Another complete original source.","task_args":{}}
```

Summaries require absent, null or empty `task_args`. QA without `--question`
requires one exact private question on **each** record:

```jsonl
{"id":"contract-a","text":"The complete first contract.","task_args":{"question":"When does this contract expire?"}}
{"id":"contract-b","text":"The complete second contract.","task_args":{"question":"What notice is required?"}}
```

`task_args` accepts only `question`; absent, null, duplicate, empty, oversized
or additional arguments refuse. The question is retained with that record's
original source and is bound to every generation pass and the final review.
It is never a global default, another record's question or factual evidence.
The source and question are preserved byte for byte, including Unicode and
control-like text; compact encoding retains the existing untrusted-input
contract.

`--max-question-bytes` limits decoded per-record question bytes. Its default is
the smaller of 16,384 and the semantic policy's `max_claim_bytes`. It cannot
exceed either ceiling. A final question/answer claim still has to fit the
semantic claim budget. The memory quote uses the declared question capacity
before reading any records, including original and active source/question
owners through physical worker completion.

To use the same question for the whole corpus, supply `--question question.txt`
instead. This mode requires absent, null or empty `task_args` and rejects
`--max-question-bytes`. Records cannot replace the options, review policy or
budgets in either mode. Every final statement is reviewed against all of
that record's original source, never against a previous record or generated
prose. A failed review publishes no generation-only success prefix.

The one-document `--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates` flags constrain generation. The fixed
`semantic-options.max_model_work` bounds that document's combined generation
and review. The following independent ceilings bound the whole population:

| Population flags | Charged work |
| --- | --- |
| `--max-run-forward-positions`, `--max-run-projected-logits`, `--max-run-attention-pairs`, `--max-run-dot-products`, `--max-run-multiply-accumulates` | Complete generation-plus-review declaration for every native attempt |
| `--max-run-mask-node-visits` | Generation masks across all attempts |
| `--max-run-source-fields`, `--max-run-source-evidence-spans`, `--max-run-source-scan-steps` | Original-source and synthesis verification allowances |
| `--max-run-map-fields`, `--max-run-map-evidence-spans`, `--max-run-map-scan-steps` | Independent discovery verification for per-record QA; refused in fixed-question and summary modes |
| `--max-run-summary-scan-steps` | Exact summary reducer scans |
| `--max-corpus-tokenizer-input-bytes`, `--max-corpus-tokenizer-output-tokens`, `--max-corpus-tokenizer-pair-checks`, `--max-corpus-tokenizer-pair-bytes` | Full compact-tokenizer allowance reserved before each preparation attempt |

Each omitted population ceiling defaults to **one** complete document's
allowance. Increase the necessary axes explicitly to fund more documents.
`--max-requests` is only a transport limit. Failed attempts, early completion
and `{"flush":true}` controls do not refund work. Flush controls only reset
the duplicate-ID epoch. The complete-document tokenizer ledger still reports
actual work separately from conservative population reservations.

The corpus protocol is
`fnlp-candidate-int4-semantic-source-document-corpus-v1`. Earlier completed
records remain usable after a later failure. Require both `run_complete`
and exit zero for complete-population success. The terminal footer is emitted
after physical worker join. Source, private question, prepared plans, IO and
memory owners remain retained throughout native drain and publication.

`--compute-threads 2..64` selects one persistent numerical team across every
document, hierarchy pass and full-source review. Source conversion, pinned
snapshot reload and optional snapshot saving share the same route. Bounded
fixed policies and any explicitly shared question are read under preparation admission;
the complete memory peak is quoted before population or model IO. No selected
rows, prompt prefill, native chunk/group cohorts, per-record policy overrides,
sampling or repair retries are supported on this complete-document path.

Embedding callers construct an
`Int4SemanticSourceDocumentBatchPlanner` from the actual source factory,
judge, semantic policy and `Int4SemanticSourceDocumentBatchLimits`. Use
`int4_source_semantic_document_corpus_requirements` before private input IO,
then `NlpEngine::corpus_int4_semantic_source_documents` or
`corpus_int4_semantic_source_documents_with_threads`. The planner can be
claimed by only one invocation; it retains the current original/prepared
input through physical completion.

For distinct questions, construct an `Int4QuestionDocumentBatchPlanner` from
the actual model, source compiler, execution identity and
`Int4QuestionDocumentBatchConfig`, then wrap it with
`Int4SemanticQuestionDocumentBatchPlanner`. The fixed config must request
answer synthesis, optionally with hierarchy. Use
`int4_semantic_question_document_corpus_requirements` before input IO and
`NlpEngine::corpus_int4_semantic_question_documents` or
`corpus_int4_semantic_question_documents_with_threads`. The outer invocation
owns all combined/source native, mask, discovery-verification,
answer-verification and tokenizer-reservation counters. Compiling another
record's exact private question does not renew any of these allowances.

For authenticated retained populations, use the matching
[`summarize-semantic-map-job` and `answer-semantic-map-job` commands](int4-semantic-source-document-jobs.md).
They preserve the same complete combined result, authenticate every per-record
question or the explicit shared question plus review policy, and retain
lifetime work across explicit resume.

Existing single-context [summary/QA review](source-semantic.md) and
[retained source-review jobs](source-semantic-jobs.md) keep their own evidence
and persistence contracts.

Source/interface review and regression definitions are present.
Compilation, executable regression tests, independently pinned model
replay/quality and target-host performance qualification remain pending
under the repository's controller-selected production DSR policy.
