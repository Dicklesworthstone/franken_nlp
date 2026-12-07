# Native INT8 scoring over finite document cohorts

The INT8 library can execute a finite collection of complete classification,
dimensional sentiment or judgment tasks in one native cohort. It shares
compatible projections across the documents while retaining each document's
exact identity, score space, head order and semantic finalizer. This implements
the document batching described in
[plan §6.7](../COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md).

These methods consume an explicitly prepared collection and return one complete
ordered collection. They are useful when an embedding application already has
a bounded set of compatible documents. The existing streaming corpus and
durable-job APIs retain their own record and recovery contracts.

## Hosted library entry points

Each task family has an owned method on `NlpEngine`:

| Prepared collection | Hosted method |
|---|---|
| `Vec<PreparedInt8Classification>` | `execute_int8_classify_document_cohort` |
| `Vec<PreparedInt8Sentiment>` | `execute_int8_sentiment_document_cohort` |
| `Vec<PreparedInt8Judge>` | `execute_int8_judge_document_cohort` |

Each method accepts:

1. The resident INT8 model.
2. The complete owned vector of prepared tasks.
3. `NativeLimits`, including the per-head context ceiling and run control.
4. `preparation_reserve_bytes` for retained prepared plans and their owners.
5. `max_model_work`, covering the whole collection across all five work axes.
6. `max_output_bytes`, covering the entire returned cohort envelope.
7. The cancellation token.

The corresponding `_with_threads` method adds an explicit `Int8Kernel`
and compute width before the cancellation token. One fixed team serves the
complete collection; no per-document or per-head team is created. Thread
capacity includes the coordinator and is checked against the installed
process resource envelope.

For example, after constructing the exact model-bound sentiment plans and
choosing the application's resource ceilings:

```rust
let completed = engine.execute_int8_sentiment_document_cohort(
    &model,
    prepared_documents,
    native_limits,
    preparation_reserve_bytes,
    whole_cohort_work,
    whole_cohort_output_bytes,
    cancellation,
)?;

for document in &completed.result().output {
    // Each document is its original complete Int8SentimentRun.
    consume(document)?;
}
```

The returned `HostedOutput<Int8ScoredCohort<Vec<OriginalRun>>>` owns the
result's memory reservation. Threaded methods return the corresponding
`HostedInt8TeamResult`, including its physical compute receipt. Keep that
guard alive while reading or serializing the result. The embedding caller
controls its external write/flush and publication deadline.

## Complete heads determine cohort width

At most 64 native heads can be simultaneous. Count every head across every
document:

- Exclusive classification contributes its complete candidate head.
- Multilabel classification contributes every independent label head.
- Dimensional sentiment contributes every requested axis.
- Pairwise judgment contributes both presentation orders.
- Rubric judgment contributes every criterion.
- Faithfulness contributes the whole source and every required evidence
  window, with the existing one-window reuse rule.

A collection cannot discard labels, axes, criteria or evidence to satisfy
the limit. An empty collection, an excessive total head count, a later
incompatible model identity, or an unadmitted context fails before native
execution.

Within a classification collection, exclusive and multilabel tasks keep
their own definitions and policies. Sentiment tasks may retain different
requested axes and the existing full-vocabulary, trie-conditional or sequence
score modes. Their denominators remain independent. Judge tasks retain
their existing complete pairwise, rubric or faithfulness finalizers.

All documents must bind the same admitted model and compatible execution
identity fields. Task-owned prompt/schema differences remain local to each
document. The engine never repairs a foreign identity or silently selects
another model.

## Per-document and whole-collection limits

Each prepared task retains its original limits. Set a task's KV allowance
for the sum of all its simultaneous heads before compiling the task.
A budget that covered one reused serial cache may be insufficient for a
cohort with multiple heads. Unused resident context capacity is still memory.

The host separately admits:

- Every prepared plan and the actual outer vector capacity.
- The sum of independent, all-44-slot KV storage across all heads.
- Shared RoPE and grouped native activation/workspace buffers.
- Flattened prompts, scoring cursors and native/result staging.
- Optional persistent-worker row storage for the complete head count.
- The whole final result and its retained publication guard.

`preparation_reserve_bytes` is the embedding application's modeled charge
for retained prepared-plan ownership. Derived transient/native/worker/output
charges supplement it. The process ledger tracks admitted allocations;
it does not assert an operating-system RSS measurement.

A small final output ceiling does not discount intermediate complete
document results. Those results can coexist until final collection
serialization refuses the output. Admission therefore also prices the sum
of the original per-document result bounds.

The five native work axes are forward positions, projected logits, attention
pairs, projection dot products and multiply-accumulates. Whole-cohort
admission sums the original planned work before execution. Sharing a
physical projection group does not refund logical work or renew an
individual task's authority.

The whole-cohort output cap must be between 1 byte and 64 MiB. Original
per-document caps may sum to more than that, so their simultaneous staging
remains independently charged. The complete cohort envelope and every
original document result must each fit their respective output caps. Completion of an earlier document cannot
turn a later head failure, cancellation or output refusal into partial
success. Stable output order follows input-document order and then each
task's original head order.

## Native prepared-task API

Callers that own their native engine and resource admission can use
`execute_document_cohort_with_control` on
`PreparedInt8Classification`, `PreparedInt8Sentiment` or
`PreparedInt8Judge`. Pass the complete ordered slice of
`(&prepared, &admitted_identity)` pairs, an `Int8CohortEngine` whose
contexts match every head, the whole `Int8ScoringCohortBudget`, and the
original control.

The internal adapter is closed to repository-owned sealed tasks. Public
callers cannot inject scorer results, change head boundaries or substitute
a successful semantic finalizer. Every original finalizer runs inside the
same exclusive native session; a native or finalizer failure clears the
cohort state through the existing failure/RAII boundary.

The finite-scoring schedule groups one position per active head. It does
not claim packed prompt-prefill composition or introduce another numerical
kernel. Each head retains its independent causal context and existing
per-row arithmetic.

## Ownership and validation

Hosted execution reserves before transient contexts, prompts or native
storage are allocated. It checks the complete collection and all head
geometry before native work. With persistent workers, the complete input
vector, native claims and lease remain owned outside the numerical callback
until physical worker join, including cancellation and unwind.

The implementation includes source-reviewed regression definitions for
distinct documents, mixed head counts and score spaces, exact compiled
requests, model binding, per-document and aggregate KV/work/output refusal,
failed final heads, all eleven cancellation causes, and hosted ownership.

Compilation, executable regressions, pinned-model scalar/cohort/team parity
and target-host performance remain pending the controller-selected production
DSR checkpoint and their separate qualification evidence. Grouping counters
are physical execution metadata; they do not establish a measured speedup,
model quality or calibrated confidence.
