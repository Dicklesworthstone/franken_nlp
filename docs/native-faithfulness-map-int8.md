# Native INT8 faithfulness over complete sources

`fnlp candidate faithfulness-map` checks one exact claim against every chunk
of an original source, using the native INT8 candidate. It retains the complete
chunk judgments and reduces their evidence in original-source coordinates.
Explicit chunk cohorts share native projections across those independent
judgments, following [plan §§6.7, 7.6 and 7.10](../COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md).

## Input and invocation

The input is one strict JSON object:

```json
{
  "mode": "faithfulness",
  "source": "The complete original source, including every section.",
  "claim": "The exact claim to assess against that source.",
  "policy": {
    "minimum_candidate_weight_ppm": 700000,
    "minimum_margin_milli": 100,
    "evidence_window_bytes": 256,
    "max_evidence_windows": 8,
    "max_evidence_spans": 4
  }
}
```

The policy is explicit and uncalibrated. The candidate weights and log-score
margin do not establish a probability that the claim is true. A source or
claim cannot be empty. Unknown or duplicate keys, non-faithfulness modes and
caller-supplied execution authority are refused.

For an explicitly supplied local INT8 model and memory allowance:

```sh
fnlp candidate faithfulness-map request.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --context-tokens 2048 --max-chunks 64 \
  --cohort-chunks 2 --compute-threads 4
```

Use `-` or omit the input path to read stdin. `--max-input-bytes` bounds
the complete JSON representation; the mapping contract also bounds the
combined decoded source and claim. The unchanged claim consumes prompt
capacity in every head. `--max-chunk-bytes` may impose a smaller source
partition, and `--max-chunks` refuses sources that need more chunks.

The command preserves the original UTF-8 bytes and disjoint byte/scalar
coordinates. It does not normalize the source, filter its sections or discard
the tail. Every chunk and its evidence windows must be planned before weights
are materialized or any native inference begins.

## Chunk cohorts and CPU teams

Without `--cohort-chunks`, the existing execution path reuses one native
cache across chunks and evidence heads. `--cohort-chunks N` explicitly
selects windows of up to N complete chunk judgments. Each simultaneous head
has independent KV and retains the original complete judgment finalizer.

Faithfulness head counts vary. A chunk contained in one evidence window
reuses its whole-chunk head. A larger chunk requires the whole-chunk head
and every evidence-window head. A cohort must fit at most 64 simultaneous
heads across all its chunks. Every future window is checked before the first
forward, including a later chunk with more evidence windows. An oversized
window fails; execution never drops heads, reduces the requested width or
switches to serial execution to make it fit.

An explicit `--cohort-chunks 1` still selects the cohort path: it groups
one chunk's complete set of judgment heads. Omitting the option retains the
existing sequential schedule. Requested width must be between 1 and 64 and
cannot exceed `--max-chunks`.

`--compute-threads` composes with chunk cohorts. One fixed native CPU team
serves the complete source, including all windows and evidence heads.
Worker storage is sized for the admitted simultaneous heads, and every
child joins before the result becomes available for publication.

The finite-scoring cohort driver advances independent heads through its
existing layer-major schedule. It does not also implement packed prompt
prefill. Combining `--cohort-chunks` with `--prefill-rows` therefore
fails before private input or model IO. Without cohorts, `--prefill-rows`,
`--compute-threads`, and their combination retain their existing behavior.

## Compact input

Add `--input-encoding safe-bpe-v1` to select compact untrusted source and
claim encoding. Both serial and cohort routes use the original exact
claim-aware chunk plans. Source bytes, evidence quotes and original
coordinates remain unchanged, and template-control IDs remain excluded.

The four `--max-tokenizer-*` ceilings cover claim capacity, accepted and
rejected source sizing probes, and every final chunk/evidence-head plan
during a complete preparation. A cohort boundary grants no fresh tokenizer
allowance. The compact result retains the declared policy and actual
preparation work. One admitted transient encoder workspace remains separate
from native KV, prompts and output storage.

Compact input changes prompt tokens and may change judgments. Byte fallback
remains the default; this feature does not qualify their output equivalence.

## Complete evidence and result semantics

Every native head retains full-vocabulary candidate scoring and scored EOS.
Cohorts change the physical execution schedule; they retain the original
per-chunk identity, policy, result, and complete logical work.

The complete semantic result includes all chunk judgments, original
byte/scalar ranges and the existing conflict-aware document aggregate.
Chunk-local evidence remains visible, while aggregate witnesses carry
independently checked original-source coordinates.

The aggregate keeps contrary evidence and local conflicts. A document
decision must meet `--minimum-classified-coverage-ppm` (default 1000000)
and the existing compatible-witness rules. A lower coverage threshold does
not suppress contradictions. Coverage is measured in original Unicode
scalars, so multibyte characters do not receive extra weight.

Independent chunk contexts cannot establish a model inference that combines
facts from separate contexts. `single_context_equivalence` remains false.
Evidence coordinates and quotes establish source membership; they do not
prove entailment or factual correctness.

Cohort output adds separately identified physical grouping metadata.
Complete semantic output retains its existing shape. Those grouping counts
are execution receipts, not measured throughput or task-quality results.
Both the complete document and the physical wrapper have private completion
bindings; editing a completed result or its schedule statistics invalidates
verification.

## Memory, work and publication

Admission prices all simultaneously live head KV, native scratch and task
workspace, original source/claim owners, retained chunk plans, results,
aggregate evidence, optional encoder storage, worker payloads and final
publication buffers. Before the source is available, it uses a conservative
maximum head count. Exact model-bound preflight then validates the actual
ragged windows. The process memory ledger models owned allocations; it is
not an operating-system RSS cap.

All five logical native work counters cover the complete source and every
required head: forward positions, projected logits, attention pairs, dot
products and multiply-accumulates. Sharing a projection group does not
discount this authority or renew the allowance at a window boundary.

The main independent limits are:

- `--max-input-bytes`, `--context-tokens`, `--max-chunk-bytes` and `--max-chunks`;
- `--max-tokenizer-calls` and, for compact input, the four tokenizer-work caps;
- the five native work ceilings;
- `--max-result-bytes` for each complete chunk judgment;
- `--max-retained-result-bytes` for retained chunk results;
- `--max-map-result-bytes` for the complete semantic document.

Native cohort workspace and its wrapper have additional checked bounds.
A failure in a later window cannot publish an earlier window as a successful
document. Cancellation retains its original cause, and the original
cooperative deadline spans input, preparation, model loading, inference,
aggregation, serialization and physical output delivery.

The result and its allocation guards stay owned through CPU-team completion
and the final write/flush deadline check. Serialization finishes before
external writing starts. A physical write or deadline failure can still leave
partial bytes, so consumers must require a complete JSON object and exit 0.

## Library and validation scope

`PreparedInt8FaithfulnessMap::preflight_cohorts_with_control` validates the
actual model, every requested window and the complete budget without creating
a native engine. `execute_cohorts_with_control` repeats that admission and
uses the original chunk finalizers and complete document collector.
`Int8FaithfulnessMapPreflight::verify_completed_cohorts_with_control` checks
both the nested result and its private physical-schedule binding.

Hosted callers use `NlpEngine::map_int8_faithfulness_cohorts`,
`map_int8_faithfulness_cohorts_with_encoding`, or
`map_int8_faithfulness_cohorts_with_threads`.
`Int8FaithfulnessMapHostConfig::cohort_requirements` prices the generic
32-head evidence ceiling. `cohort_requirements_with_max_heads` accepts a
known fixed policy's smaller bound; the hosted execution derives that bound
from the actual validated request. `Int8FaithfulnessMapCohortMemoryRequirement`
exposes the complete quote, maximum simultaneous heads, task workspace and
window output limit. Its `with_input_encoding` method adds the encoder owner.
Persistent-worker memory is admitted separately. The CLI requires the existing
`asupersync-runtime` feature to execute.

The implementation includes source-reviewed regression definitions for
actual head geometry, complete-window preflight, native work and memory
limits, completion tampering, cancellation, parser refusal and CPU-team
admission. Compilation, executable regressions, pinned-model serial/cohort
parity and target-host performance require the controller-selected production
DSR checkpoint and their separate model/host evidence. No speedup, quality,
numerical qualification or release promotion is claimed.
