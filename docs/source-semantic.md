# Experimental INT4 summary and answer review

`fnlp candidate source-int4 summarize-semantic` and `answer-semantic` generate
the existing cited source-task result and then assess its complete statements
with the native faithfulness judge. One resident model and one native engine
perform both stages. These commands require `asupersync-runtime` and explicit
experimental opt-in through a complete `--semantic-options FILE` contract.

## What the result means

The combined result retains the original source task, including generated
tokens, text, citations, byte and Unicode-scalar offsets, work counts, and its
existing `semantic_support: "not_assessed"` field. A separate semantic receipt
reports the second reader's assessment:

| Generated result | Statement sent to the judge | Evidence |
| --- | --- | --- |
| Cited summary | Each complete bullet's exact text, in original order | The complete original document |
| Answered question | A versioned statement containing the exact question and answer as separately escaped canonical JSON fields | All original passages joined in their original order |
| Abstained answer | No claim; explicit `not_checked` with `answer_abstained` | No judge execution |
| Empty summary | No claim; explicit `not_checked` with `empty_summary` | No judge execution |

Each attempted statement reports `entailed`, `contradicted`, `unsupported`, or
`judge_abstained`, with the full faithfulness result. Judge abstention and a
source task that generated no claim remain distinct. An empty summary or
abstained answer never becomes an implicitly supported statement.

The same model supplies generation and review, so the receipt explicitly marks
`same_model_correlated: true` and
`calibration: "experimental_uncalibrated_diagnostic_only"`. These assessments
have no acceptance or repair authority. They do not establish independent
truth, calibrated confidence, atomic-claim coverage, or that a displayed
citation alone entails its associated prose. The evidence scope is the
**complete original source**, including all passages for QA. Original citation
validation continues to establish structural source membership.

For QA, the question is claim data and cannot become evidence. Passage IDs and
their byte/scalar ranges are included in the review's evidence layout; joining
bytes are not attributed to a passage. The exact original request, including
question, passage IDs/order, task options and budget, must match the sealed
source plan. A caller cannot attach different evidence to a prepared task.

## CLI usage

Summarization reads exact UTF-8 document text:

```bash
fnlp candidate source-int4 summarize-semantic document.txt \
  --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 --context-tokens 2048 \
  --semantic-options source-semantic.json
```

QA uses the existing question/passages input format:

```json
{"question":"Where does Alice work?","passages":[{"id":"p1","text":"Alice works in Shanghai."}]}
```

```bash
fnlp candidate source-int4 answer-semantic question.json \
  --source-dir ./pinned-source \
  --source-manifest ./conversion-source.json \
  --memory-mib 8192 --context-tokens 2048 \
  --semantic-options source-semantic.json
```

Both commands accept the existing task-specific `--options FILE`. Input may
come from `-`; configuration files must be bounded local files. The snapshot
and source-conversion routes use the same composition. Full-vocabulary review
supports the serial route and one persistent numerical team selected with
`--compute-threads N` (1 through 64). Byte fallback remains the default input
policy. Add `--input-encoding safe-bpe-v1` to use bounded compact input across
both stages. Ordinary source tasks, batches, maps, synthesis and jobs retain
their own interfaces.

For protected persistence, `summarize-semantic-job start|resume` and
`answer-semantic-job start|resume` retain these complete reviewed results with
exact input and policy authentication. See the
[durable source-review guide](source-semantic-jobs.md) for NDJSON formats,
lifetime budgets, retained-input replay and start/resume examples.

## Exact selected-row generation

Single-request `summarize-semantic` and `answer-semantic` accept
`--max-selected-rows N`, with `N` from 1 through 166,144. The generator
projects **every** currently legal grammar token, including accepted EOS,
and refuses a legal set above the bound before projection. It never prunes
candidates, retries, or switches to a different head strategy. Summary prose
and answer text can admit wide sets, so a small ceiling may refuse a request.
The default remains full-vocabulary generation.

The selected strategy and its exact ceiling are sealed into the source plan
before native admission. The original task finalizer, citations, passage
boundaries and output limits remain active. Every semantic-review head still
uses full-vocabulary sequence scores: the generation ceiling cannot discount
review work or change its probability space. The complete original source
reservation remains spent even if generation ends early.

This option composes with compact input, bounded prompt prefill, persistent
workers and both source conversion and independently pinned snapshots. For
example, add `--max-selected-rows 166144 --prefill-rows 8 --compute-threads 4`
to either single-request command above. The existing full native scratch,
source, reviewer and output storage remain admitted. Actual source projections
are recorded separately from semantic-review work; no speed claim follows
without a real-model measurement.

Library callers apply `PreparedInt4SourceTask::with_selected_rows` before
constructing `PreparedInt4SourceSemantic`. The composed plan exposes
`source_selected_rows` and `source_execution_version`; all four hosted
serial/prefill/team combinations preserve that sealed generation identity.
Population, document-map and retained-job interfaces keep their own declared
projection policy and do not acquire this one-request option.

## Bounded prompt prefill

Single-request `summarize-semantic` and `answer-semantic` accept
`--prefill-rows N` for widths 1 through 64. The selected layer-major prompt
schedule applies to source generation and every complete-statement review.
It combines with `--compute-threads N` and either input encoding; one fixed
team spans both stages. For example, add `--prefill-rows 8 --compute-threads 4`
to either single-request command above.

Coordinator prompt scratch is admitted once at its peak bound, separately
from the persistent workers' batch buffers. Temporary coordinator scratch can
be allocated for each prefill call within that bound. Admission precedes
private source, options and model IO. Prompt width does not renew the source
reservation, review work, tokenizer allowance, or original deadline. The
original evidence, statement order and task identity retain their existing
contracts; complete model-output parity still requires the gated model run.

The same option is available on `summarize-semantic-batch`,
`answer-semantic-batch`, and their `-job start|resume` counterparts. One fixed
worker team serves the complete stream or all pending job records. Coordinator
prompt storage is reserved at its peak across records and reviews; actual
temporary allocations remain bounded by that reservation. A flush or a new
record cannot renew native/mask work. Each complete record or attempt retains
its existing source-plus-review tokenizer allowance.

Retained jobs authenticate the same task recipe regardless of physical prompt
or worker width. Resume can select a different width only after fresh memory
admission, while previously spent attempts and work remain spent. Omitting
the flag preserves sequential prompts.

Library callers use `batch_int4_semantic_source_layer_major` and
`batch_int4_semantic_source_layer_major_with_threads` with a matching
`int4_source_semantic_corpus_requirements_with_prefill` quote. The corresponding
job APIs and resource contract are described in the
[durable source-review guide](source-semantic-jobs.md#prompt-and-worker-scheduling).

Single-request `extract-semantic` also accepts `--prefill-rows N` for widths
1 through 64. Its original constrained extraction and every field-review head
use the same bounded schedule. It composes with `--max-selected-rows`, compact
input, persistent workers and source/snapshot model loading. Selected rows
apply only to extraction; review scores keep their full-vocabulary denominator.
The bounded options file is read before complete memory admission, which
precedes private document, schema and model IO. One peak coordinator workspace
and the separately sized worker workspace cover the complete request without
renewing extraction, review, mask or tokenizer work. Actual private input and
all request charges survive cancellation and panic through physical worker
join. Extraction populations, retained extraction jobs and document-map
workflows retain their existing sequential prompt requirement.

Library callers select `execute_int4_semantic_extract_layer_major` or
`execute_int4_semantic_extract_layer_major_with_threads` and obtain the matching
`Int4SemanticHostLimits::requirements_with_schedule` quote. Direct native
callers use `PreparedInt4SemanticExtraction::execute_layer_major_with_control`
after reserving the declared prompt workspace.

## Compact input across generation and review

`summarize-semantic`, `answer-semantic`, and `extract-semantic` accept the same
explicit compact policy. It preserves exact source bytes and excludes
privileged template-control tokens, including when control-looking strings
appear in ordinary input. Original byte/scalar citation offsets remain tied
to the original evidence. Questions and passage metadata do not become
citation evidence.

One tokenizer allowance covers the entire composition: the original document,
extraction schema, or QA question and passage metadata, followed by every
generated claim, repeated full-source prompt, and evidence window. The
prepared task retains its actual initial work. Reviews continue those same
counters and never receive a fresh allowance per field, statement, or head.

| Flag | Default and maximum | Scope |
| --- | ---: | --- |
| `--max-tokenizer-input-bytes` | 1,048,576 | Cumulative untrusted bytes encoded across both stages |
| `--max-tokenizer-output-tokens` | 1,048,576 | Cumulative untrusted tokens produced across both stages |
| `--max-tokenizer-pair-checks` | 67,108,864 | Cumulative BPE pair comparisons |
| `--max-tokenizer-pair-bytes` | 536,870,912 | Cumulative examined-pair bytes |

These flags require `--input-encoding safe-bpe-v1`. They are distinct from
original input size, per-head context capacity, and native model work. A source
may fit the first generation while its complete set of reviews exceeds the
remaining tokenizer allowance. All review plans must compile and preflight
before any review forward; exhaustion yields no combined success result and
does not trigger truncation, retry, or a different encoding policy.

For example, add compact input and two persistent workers to a pinned-snapshot
summary review:

```bash
fnlp candidate source-int4 summarize-semantic document.txt \
  --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 --context-tokens 2048 \
  --semantic-options source-semantic.json \
  --input-encoding safe-bpe-v1 --compute-threads 2
```

One transient tokenizer workspace is included in the hosted preparation quote,
independently of the number of statements. Worker workspace is additional.
The CLI admits the declared input ceiling before opening private documents,
schemas, task options or model files; actual prepared requirements must fit
that ceiling. `--preparation-mib` defaults to 1,024 for compact semantic input
and retains 512 for byte input. An explicit value is preserved and must cover
the complete declared preparation requirement.

Compact combined results add `output.input_encoding`, containing the exact
`policy` and actual cumulative `work` (`input_bytes`, `output_tokens`,
`pair_checks`, `pair_bytes`). Empty summaries, abstained answers and extractions
with no reviewable fields still report their original preparation work.
Byte-default results omit this field. Source conversion, snapshot loading,
optional snapshot saving and persistent numerical teams use the same policy.

Compact encoding changes the prompt token sequence. It does not establish
identical model output, tokenizer parity, improved task quality, or a measured
speedup. The same-model diagnostic limitations above continue to apply.

## Complete review options

`source-semantic.json` is a complete
`tasks::source_planning::grouped_int4::semantic::Int4SourceSemanticOptions`
object. Duplicate keys, unknown fields, partial options and missing explicit
opt-in are refused. This example accommodates the default eight-bullet summary
ceiling and a 2,048-token resident context:

```json
{
  "schema_version": 1,
  "experimental_opt_in": true,
  "judge_policy": {
    "minimum_candidate_weight_ppm": 0,
    "minimum_margin_milli": 0,
    "evidence_window_bytes": 8192,
    "max_evidence_windows": 8,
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
    "max_statements": 8,
    "max_source_bytes": 1048576,
    "max_claim_bytes": 16384,
    "max_total_claim_bytes": 131072,
    "max_total_prompt_tokens": 16384,
    "max_total_projected_logits": 100000000,
    "max_output_bytes": 4194304
  },
  "max_model_work": {
    "forward_positions": 100000,
    "projected_logits": 200000000,
    "attention_pairs": 1000000000000,
    "projections": {
      "dot_products": 10000000000000,
      "multiply_accumulates": 1000000000000000
    }
  }
}
```

These values are explicit resource ceilings and an uncalibrated example
policy. They are not measured performance or recommended acceptance
thresholds. A byte allowance does not enlarge the model context: the complete
source, claim, trusted prompt and every required evidence window must also fit
their token and work budgets. Oversized evidence is refused without
truncation or selective retrieval.

`--max-result-bytes` bounds the original source-task result.
`limits.max_output_bytes` bounds the complete combined result. A summary's
`max_bullets` must fit `limits.max_statements`; QA's exact rendered question and
answer must fit both claim-byte ceilings. The judge's KV budget covers the
complete configured resident context, not a smaller per-head allocation.

## Execution and resource contract

All statement judges are compiled and preflighted after source generation and
before the first review forward. Complete prompt storage is divided into fixed
shares across attempted statements, and projected-logit limits accumulate
across every review head. The maximum original source-generation reservation
plus all review work must fit the five-axis `max_model_work` ceiling. Early EOS
does not refund that original reservation to the second reader.

The hosted path reserves memory for full resident KV, native workspace, all
retained source/claim copies and judge plans, simultaneous judge results and
the combined output. It runs both stages within one dispatch deadline and
cancellation context. A failed plan, exceeded ceiling, cancellation, incomplete
judge result or invalid final accounting yields no combined success result.
There is no partial-review publication or automatic retry.

Optional source `--save-snapshot NEW_FILE` follows fixed-policy and memory
admission. Claims are available only after generation, so later dynamic review
refusal can leave a valid saved snapshot. Snapshot persistence does not imply
that the subsequent semantic task completed.

Library callers construct a native `PreparedInt4SourceTask` and pass it with
the exact original `SourceTaskRequest`, an `Int4JudgePlanner`, and explicit
options to `PreparedInt4SourceSemantic::new`. They then call
`NlpEngine::execute_int4_semantic_source`, or
`NlpEngine::execute_int4_semantic_source_with_threads` for an admitted persistent
team, with `Int4SourceSemanticHostLimits`. For bounded prompt prefill, use
`NlpEngine::execute_int4_semantic_source_layer_major` or
`NlpEngine::execute_int4_semantic_source_layer_major_with_threads`, passing the
same `Int4PrefillLimits` used for admission. Configure both `SourceTaskPlanner`
and `Int4JudgePlanner` with the same `with_document_encoding` policy before
preparing compact input. The consuming composed constructor rejects any policy
or tokenizer-limit mismatch before native generation.

Use `requirements_with_encoding` to quote the complete memory requirement for
that policy before execution; `requirements` preserves the byte-default quote.
Use `requirements_with_schedule` when selecting prompt prefill; its coordinator
scratch quote is additional to the team's separately admitted fixed buffers.
Prepared plans expose their sealed initial `input_encoding_work`, and completed
results report the independently reconciled original-plus-review total.
Prepared plans are sealed; caller-supplied result JSON cannot authorize the
second stage.

This implementation and its regression sources have undergone source review.
Rust compilation, controller-run tests, real-model behavior, performance and
incremental error-catching value remain unverified until their separate
execution and evaluation gates run.
