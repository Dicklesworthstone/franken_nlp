# Complete-document INT8 entity and keyphrase streams

`fnlp candidate ner-corpus` and `fnlp candidate keyphrases-corpus` process
complete original documents from ordered NDJSON with one resident INT8 model.
They require `asupersync-runtime` and an explicitly selected local candidate
artifact; they do not require metadata-store or private result retention.

## Input and basic use

Each record carries an opaque ID and complete original UTF-8 text:

```json
{"id":"letter-001","text":"Alice met Bob in Paris.\nThe meeting continued."}
{"id":"letter-002","text":"The research team published its findings."}
```

`task_args` may be absent, `null`, or `{}`. It cannot replace fixed task options,
resource limits, or identity. `--options FILE` accepts the complete typed
`NerOptions` or `KeyphraseOptions` for every record. Unknown fields, duplicate
keys, incomplete options, and options for another task reject.

```bash
fnlp candidate ner-corpus documents.ndjson \
  --model /models/current-int8.fnlpq --memory-mib 16384

fnlp candidate keyphrases-corpus documents.ndjson \
  --model /models/current-int8.fnlpq --memory-mib 16384 \
  --reduce-keyphrases --document-keyphrases 12
```

Omit the input path or use `-` for stdin. Options must use a separate file.
The original bytes are preserved. The pinned task scaffold and actual encoder
determine each document's lossless partition; `--max-chunk-bytes` can tighten
chunk size. Every chunk must succeed before the complete document succeeds.

## Exact document reducers

Default output retains all independent chunk results in original source
coordinates. `ner-corpus --reduce-entities` unions exact proposed surface/type
pairs and all contributing occurrence evidence. It does not resolve aliases or
infer occurrences in chunks that did not propose that entity type.

`keyphrases-corpus --reduce-keyphrases` unions exact phrases and evidence, ranks
the complete document, and applies one final `--document-keyphrases` cap. This
is independent of the native per-chunk `max_phrases` option. No intermediate
frontier is pruned, and there is no stemming or neural reranking.

Reducer cardinality, evidence, scan and result limits are explicit. Exhaustion
fails the document without publishing a partial union or silently shortening
the ranking. Entity and keyphrase reducers are specific to their commands.

## Resources and scheduling

The full modeled memory commitment is checked before private options, input,
or model IO. It includes caller preparation, transferred NDJSON/parser/ID state,
original sources and identities, retained chunk results, reducer frontiers,
native KV and scratch, compact encoder workspace, guarded output, and optional
prompt/team buffers. This is a reservation model, not an observed RSS ceiling.

| Scope | Controls |
| --- | --- |
| Native chunk | `--max-new-tokens`, `--max-result-bytes`, `--max-mask-node-visits` |
| Complete document | `--max-input-bytes`, `--max-chunks`, `--max-map-result-bytes`, `--max-document-*` |
| Entire stream | Five native `--max-*` work flags, masks, source-verification and reducer-scan ceilings |
| Transport | Requests, line bytes, total input bytes and total output bytes |
| Original invocation | Deadline, checkpoints and compact tokenizer work |

Native work covers forward positions, projected logits, attention pairs, dot
products and multiply-accumulates. Records, failures and flush controls never
renew those allowances. Exact `{"flush":true}` controls reset duplicate-ID
tracking only. Native source verification and reducer scans have independent
nonrenewable stream ceilings.

`--prefill-rows N` selects bounded layer-major prompt execution.
`--compute-threads N` selects one persistent projection team across all records
and chunks. They compose on the same native engine, with separately admitted
coordinator and worker buffers.

`--input-encoding safe-bpe-v1` explicitly selects compact untrusted input.
ONE tokenizer ledger covers the entire stream, including sizing probes,
preparation, reconstruction, failed plans and later records. The four
`--max-total-tokenizer-*` ceilings bound cumulative input bytes, output tokens,
pair checks and examined pair bytes. No record resets the ledger or retries
through byte fallback. Original source bytes and coordinates are preserved;
changed prompt tokens can change model output.

## Output and validation status

Events carry `fnlp-candidate-int8-source-corpus-v1` provenance, the source task,
`source_mode: "complete_document"`, and the selected reduction. Compact runs
report `invocation_encoding_work_limits`. Provenance excludes private source
text and content-derived request commitments.

Require `run_complete` and exit 0 for whole-stream success. Earlier completed
records remain valid after later failure. Ordinary stdout is bounded streaming
delivery, not durable materialization; a broken pipe can leave incomplete
transport. Input/compiler/vocabulary/native/output owners survive physical
worker join. Original typed cancellation cannot acknowledge partial success.

Regression definitions cover routing, task-specific reducers, strict options,
Unicode source planning, cumulative compact work, all four schedules, complete
admission, early refusal and all eleven cancellation causes. Compilation,
executable tests, model equivalence, quality evaluation and performance remain
pending the controller-selected clean-SHA DSR and separate model gates. Source
review and text hygiene do not establish those results.
