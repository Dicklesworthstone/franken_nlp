# Complete-document INT8 summaries with full-source review

`fnlp candidate summarize-semantic-map` summarizes one complete original
document, then reviews every final summary bullet against the complete original
source. Both generation and review can span multiple native contexts. The
command composes the existing cited summary maps and reducers with the existing
complete-source faithfulness judge.

This is an explicit current-candidate route requiring `asupersync-runtime` and
a compatible local INT8 artifact. Review remains an uncalibrated, correlated
second read by the same model. It does not certify the summary, repair its
content, establish independent evidence, or choose acceptance.

## Invocation and fixed options

```sh
fnlp candidate summarize-semantic-map document.txt \
  --model local-candidate.fnlpq \
  --memory-mib "$FNLP_MEMORY_MIB" \
  --options summary-options.json \
  --semantic-options full-source-review.json \
  --max-input-bytes 65536 \
  --max-chunks 32 \
  --summary-bullets 8 \
  --review-max-chunks 32
```

The source is one UTF-8 document, with `-` or an omitted positional path reading
stdin. Its original bytes are preserved. `--options` is an optional complete
`SummaryOptions` file. The required `--semantic-options` file uses the
`Int8SourceSemanticOptions` format documented in
[candidate-source-semantic.md](candidate-source-semantic.md), including
`experimental_opt_in: true`, the judge policy and budget, statement limits and
five native-work ceilings.

Adapt that policy to the complete-document declarations. In particular,
`limits.max_source_bytes` must cover `--max-input-bytes`,
`limits.max_statements` must cover the final bullet cap, and
`limits.max_output_bytes` must cover the complete original summary plus all
reviews. The complete original summary is separately bounded by
`--max-map-result-bytes`. The judge's KV budget must match the declared native
context, and each individual generation or review prompt plus continuation
must fit that context. The example flags are declarations rather than measured
sufficient allowances for every document or policy.

## Three generation modes

| Selection | Complete original summary |
| --- | --- |
| Default, or `--reduce-summary` | Exact bullet/evidence union of all discovery chunks, with final ranking and the `--summary-bullets` cap applied once |
| `--synthesize-summary` | A new cited summary over collected and independently verified original-source quotations |
| `--synthesize-summary --hierarchical-summary` | Bounded quotation-selection levels followed by final cited synthesis |

The existing synthesis flags, including `--synthesis-bullets`, evidence limits
and hierarchy level/pass limits, keep their original meaning. See
[native-summary-populations-int8.md](native-summary-populations-int8.md) for
the generation contracts and their limits. Generated discovery bullets never
become factual source evidence for synthesis. Hierarchical quotation selection
remains explicitly lossy and does not claim single-context equivalence.

Only the **final root bullets** are reviewed. Review does not substitute the
intermediate discovery bullets, concatenate chunk summaries as evidence, or
limit evidence to quotations chosen for synthesis. A reviewer receives each
final bullet's exact text and covers all chunks of the original document,
including potential counterevidence outside the selected citations.

## Combined result and completion

The result preserves the genuine complete summary, original citations,
discovery receipts and any synthesis lineage. Separate diagnostics retain the
complete-source review of each final bullet, with source-aligned coverage and
the existing conservative contradiction and abstention policy. Empty final
summaries remain explicitly unchecked.

The implementation authenticates the original summary request and genuine
native completion before deriving review claims. There is no API that turns
arbitrary caller-provided result JSON into an authenticated native summary.
All actual final-bullet review plans are prepared and preflighted before the
first review forward. A failed generation, source check, review, budget or
cancellation produces no successful combined result. Output is delivered only
after physical workers join, with its reservation retained through writing
and flushing.

These diagnostics do not prove that any individual citation entails its
bullet, that the summary covers every important fact, or that each bullet has
been decomposed into every atomic claim. The original structural citation and
semantic-support fields remain unchanged.

## Work and tokenizer scopes

The existing `--max-document-forward-positions`,
`--max-document-projected-logits`, `--max-document-attention-pairs`,
`--max-document-dot-products` and `--max-document-multiply-accumulates` retain
their complete-generation scope, including all permitted synthesis or
hierarchy continuations. `Int8SourceSemanticOptions.max_model_work` adds an
independent combined generation-and-review ceiling across the same five axes.
Enabling review cannot widen the declared generation allowance.

Generation's complete conservative native reservation stays spent even if
actual generation ends early. Every review must fit the remaining combined
allowance. No chunk, continuation, evidence window or final bullet receives a
fresh operation allowance. Generation masks, native source verification,
synthesis verification and deterministic reducer scans retain their existing
independent ceilings.

`--review-max-chunks`, `--review-max-chunk-bytes` and
`--review-max-tokenizer-calls` bound each bullet's complete-source partition.
`--review-max-retained-result-bytes` and `--review-max-result-bytes` bound its
retained heads and complete review result. Semantic statement/claim limits and
`max_total_prompt_tokens` / `max_total_projected_logits` additionally bound
all reviews together. Uncovered source or exhausted work refuses the operation;
it never silently drops a tail, chunk or bullet.

Byte fallback is the default. Explicit `--input-encoding safe-bpe-v1` uses one
actual cumulative `--max-total-tokenizer-*` ledger across initial preparation,
rejected partition probes, exact reconstruction, all synthesis/hierarchy
passes and every complete-source review. The fixed compact policy applies to
each source-encoding call and, more strictly, to each complete bullet-review
preparation, including all of its probes and heads. Its input-byte and
output-token bounds are finite, and pair-work limits are separately declared.
A larger invocation allowance does not bypass that per-review policy; a very
large compact review can therefore be refused even with invocation work left.
Neither a failed probe nor a transition from generation to review resets the
cumulative invocation ledger.

## Native schedules and memory

Sequential or layer-major prefill (`--prefill-rows`) composes with a serial
engine or one persistent numerical team (`--compute-threads`). The same
resident model, native context and optional team span generation and every
review head. Worker width does not change the semantic recipe.

After bounded fixed-policy reads, the CLI quotes the complete generation and
all-review preparation frontier before original-source or model IO. Admission
includes original source allocations, opaque reconstruction commitments,
compiled reviewers, retained generation receipts and review results, native
KV/scratch, tokenizer/prefill/team workspaces and combined output. It prices
retained capacities rather than treating visible string length as ownership.
These are process-ledger reservations, not operating-system RSS measurements.

## Resident complete-document populations

Use `summarize-semantic-map-corpus` or `answer-semantic-map-corpus` to run
the complete generation-and-review operation over ordered NDJSON on one
resident model. The answer route takes a question in each record. Population
work and tokenizer reservations are independently bounded; see
[candidate-semantic-document-corpus.md](candidate-semantic-document-corpus.md)
for record shapes, fixed policy, cumulative limits and completion semantics.

## Library entry points and verification status

The native composition is
`batch::source::quantized::summary::semantic::PreparedInt8SemanticSummaryDocument`.
Hosted callers use `Int8SemanticSummaryDocumentHostLimits`,
`Int8SemanticSummaryDocumentRequirements` and
`int8_semantic_summary_document_requirements`. `NlpEngine` exposes
`execute_int8_semantic_summary_document` and its layer-major, persistent-team
and combined variants.

Focused regression definitions cover complete generation-mode bindings,
unchanged final bullets, original-source coverage, cumulative work and
tokenizer accounting, cancellation, memory quotation, original ownership and
checked delivery. Source review and whitespace checks do not establish a
passing build or native-model equivalence. Compilation, executable tests,
model replay, quality/performance measurement and the controller-selected DSR
checkpoint remain pending. The corresponding bead remains `in_progress`.
