# Finite INT8 extraction and source cohorts

`fnlp candidate structured-cohort` runs a bounded collection of complete extraction, NER, keyphrase, cited-summary or passage-answer requests through the existing native INT8 cohort engine. Each document retains its own causal context, grammar, original source, task budget and finalizer. Native decoder layers are shared across simultaneous documents.

The command reads ordered NDJSON through EOF and returns one complete JSON response. It requires an explicit local current-candidate INT8 `.fnlpq` artifact and the existing `asupersync-runtime` feature. This candidate path does not establish model quality, native equivalence, release qualification or measured speed.

## NER, keyphrases and cited summaries

Create `documents.ndjson`:

~~~json
{"id":"document-1","text":"Alice arrived in Paris. She met Bob at the station."}
{"id":"document-2","text":"Café 上海 opened a second location."}
~~~

Run:

~~~sh
fnlp candidate structured-cohort documents.ndjson \
  --task ner \
  --model /models/current-int8.fnlpq \
  --memory-mib 32768 \
  --preparation-mib 1024 \
  --context-tokens 4096 \
  --max-new-tokens 128 \
  --max-documents 2 \
  --max-input-bytes 4096 \
  --max-line-bytes 8192 \
  --max-result-bytes 65536 \
  --max-total-input-bytes 1048576 \
  --max-total-output-bytes 4194304
~~~

Use `--task keyphrases` or `--task summarize` for the corresponding built-in task. Their existing default options apply when no defaults file or record override is supplied. A cited summary keeps its existing exact-citation and semantic-support reporting contract; source membership alone does not certify factual entailment.

Add `--compute-threads 4` to use one persistent numerical team across the complete cohort. The width includes the coordinator. Original task and whole-population work limits remain unchanged.

The example memory values are process ledger allowances, not measured RSS or universal minima. Admission prices the complete declared population before private input or model IO. Larger context, result, grammar or wire envelopes can require larger explicit memory/preparation allowances.

## Exact-schema extraction

Create an exact schema file such as:

~~~json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "name": {"type": "string", "x-fnlp-source": "verbatim"}
  },
  "required": ["name"]
}
~~~

Use the same bounded command above with:

~~~sh
--task extract --schema entity-schema.json --source-membership
~~~

The shared schema is compiled separately against each original document. Without source fields, omit `--source-membership` to request structural extraction. A source-dependent schema cannot silently fall back to structural extraction.

Extraction can alternatively use `--defaults FILE`, containing the existing complete `ExtractionBatchArgs` object, or supply complete `task_args` on every record:

~~~json
{
  "schema": "{\"type\":\"number\",\"const\":12345678901234567890123456789012345678}",
  "grounding": "structural",
  "budget": {
    "max_input_tokens": 1024,
    "max_output_tokens": 64,
    "max_output_bytes": 4096,
    "max_grammar_states": 4096,
    "max_kv_bytes": 100000000
  }
}
~~~

This object illustrates the argument shape; a real budget must fit declared host limits and cover the actual compiled context. The schema is an exact string. Its decimal literals never pass through a floating-point JSON value, and each returned extraction JSON string remains exact inside its original typed result.

`--schema` and `--defaults` are mutually exclusive. `--source-membership` requires `--schema`; a complete defaults/record object instead declares its own `grounding`.

## Passage QA and complete record overrides

Every nonblank input line has the existing batch document shape:

~~~json
{"id":"stable-id","text":"Exact original text","task_args":null}
~~~

Absent or null `task_args` selects fixed invocation defaults. A non-null value replaces the complete arguments for that one document; it does not patch or mutate subsequent defaults.

| Task | Default and override shape |
| --- | --- |
| `extract` | Exact `schema` string, `grounding`, complete `budget`; shared `--schema` is also supported |
| `ner` | `task: "ner"`, complete NER `options`, `budget` |
| `keyphrases` | `task: "keyphrases"`, complete keyphrase `options`, `budget` |
| `summarize` | `task: "summarize"`, complete summary `options`, `budget` |
| `answer` | `task: "answer"`, ordered `passages: [{id,text}, ...]`, complete answer `options`, `budget` |

Source defaults files use those same complete tagged argument objects. For `answer`, each record's `text` is its private question. Its passages come from complete per-record arguments or explicit shared defaults. The command never invents passages or reuses an earlier record's override. Original questions, passage IDs, ordering and exact passage text remain bound to their own plan.

The five existing `TaskBudget` fields may only narrow the host ceiling. A shared defaults object's KV grant must equal the fixed host context grant, preserving the existing batch defaults contract. Explicit per-record arguments may lower KV, but each genuine compiled context must fit that document's own grant. Unused memory granted to another document cannot satisfy it.

A command selects one task family. Foreign task tags are refused. All original source-task options and finalizers remain authoritative.

## Finite input and complete admission

IDs must be unique, nonempty, at most 128 UTF-8 bytes and free of control characters. The reader preserves original source strings and rejects duplicate JSON keys, unknown fields, malformed UTF-8, oversized lines, extra documents, empty populations and streaming flush messages. Blank lines and CR/LF count against the complete wire-byte allowance.

| Flag | Scope |
| --- | --- |
| `--max-documents` | Required finite population ceiling, 1 through 64 |
| `--context-tokens` | Complete prompt plus output ceiling for each original document |
| `--max-input-bytes` | Existing original source/task-data bound per record |
| `--max-line-bytes` | Complete wire line including line endings; default 1 MiB, at most 4 MiB |
| `--max-total-input-bytes` | Every wire byte through EOF; default 8 MiB, at most 64 MiB |
| `--max-new-tokens` | Constrained output-token ceiling, including EOS, per document |
| `--max-result-bytes` | Complete original typed result allowance per document |
| `--max-total-output-bytes` | Complete aggregate response including IDs, provenance, receipts and newline; default 16 MiB, at most 64 MiB |
| `--max-selected-rows` | Complete legal-row bound per decode step, 1 through 166144; default 166144 |
| `--preparation-mib` | Retained source/schema/grammar graphs, defaults, transient encoder and publication storage |
| `--max-mask-node-visits` | Mask traversal grant per document; aggregate admission uses checked document-count arithmetic |
| `--max-checkpoints` | Finite native checkpoint allowance for the complete cohort |
| `--timeout-seconds` | One cooperative deadline through input, planning, weight loading, execution and publication |

The five native work ceilings apply once to the complete population:

- `--max-forward-positions`
- `--max-projected-logits`
- `--max-attention-pairs`
- `--max-dot-products`
- `--max-multiply-accumulates`

Document count and worker width never multiply these grants. Every plan is compiled and sealed with its selected-row policy before its native work is counted. The decoder scores every legal row; an excessive legal set is refused, never pruned.

After complete wire acceptance and metadata inspection, the command computes the exact simultaneous quote from genuine plans before materializing weights. It charges every original context against its own KV grant, all original results, actual retained vector capacity, native cursors, token/mask workspace, worker rows and complete output staging. Both this exact quote and the conservative pre-input declaration must fit.

Original documents must fit their context. This finite route has no chunk selection, source truncation, stream flush, packed-prefill, sampling, retry or durable resume controls. With stdin, EOF seals the collection. Operating-system blocking IO remains cooperative and is not forcibly preempted by the deadline.

## Compact input

`--input-encoding safe-bpe-v1` selects the existing bounded compact encoder. Byte fallback remains the default. Every complete record receives one allowance shared across its untrusted segments. For extraction that includes the exact schema and source; for QA it includes the question, passage identifiers/layout and original passage text.

The exact encoding policy binds preparation and appears on compact output. Original source bytes and citation coordinates remain unchanged. Pair-work exhaustion refuses the record; no byte-fallback retry renews its allowance. Encoding changes prompt tokens and carries no model-output, quality or speed equivalence claim.

## One complete result

The response contains candidate provenance and:

- `protocol: "fnlp-candidate-int8-structured-cohort-v1"`, selected task and `status: "complete"`;
- document count, actual input bytes and selected-row bound;
- native cohort execution tag, group steps, planned work and actual model work;
- ordered `output.documents` entries, each containing the original `id` and complete typed `result`;
- an additional compute receipt for persistent teams and encoding policy for compact input.

All original grammar/source/citation finalizers must succeed. A failed later member, work refusal, cancellation or oversized complete response produces no successful cohort. Serialization is staged and bounded before the first external write. The actual hosted output owner and preparation reservation remain alive through writing and flushing.

A broken output pipe can expose a transport prefix and returns an error. Consumers must require a complete JSON object and exit status zero.

Source-reviewed regression definitions cover parser refusal, genuine pinned plans, exact quotes, smaller per-document KV authority, ordered exact publication and typed cancellation. Compilation, executable Rust tests, full-model comparisons, physical-drain qualification and performance measurement remain pending the repository's controller-selected production DSR gates.
