# INT8 complete-document semantic object extraction

`fnlp candidate extract-semantic-map` extracts one root JSON object from a
document that can span multiple native contexts, then reviews configured field
claims against the complete original document. It combines the existing INT8
root-object map/reconciler with the whole-source faithfulness judge.

This is an explicit current-candidate command. Its field labels are
same-model-correlated, uncalibrated diagnostics. They do not certify an
extraction, provide independent evidence, or change ordinary extraction's
acceptance policy.

## Invocation

Provide a local candidate INT8 artifact, an explicit process memory allowance,
the original finite object schema, and a complete `Int8SemanticOptions` file.
The options format and scalar claim rules are described in
[candidate-semantic-extraction.md](candidate-semantic-extraction.md).

```sh
fnlp candidate extract-semantic-map document.txt \
  --model local-candidate.fnlpq \
  --memory-mib "$FNLP_MEMORY_MIB" \
  --schema object.schema.json \
  --semantic-options review.json \
  --max-chunks 64 \
  --review-max-chunks 64
```

Set `FNLP_MEMORY_MIB` to the process allowance you intend to grant. Admission
prices the declared complete extraction and review frontier before reading the
schema, source, or model. An allowance that cannot cover the chosen limits is
refused. It is a modeled resource commitment rather than an operating-system
RSS guarantee.

Omit the positional source path, or use `-`, to read UTF-8 source from stdin.
The schema and options must be bounded local files. The options file is read
first under the caller's preparation reservation so that the remaining
declarations can be admitted.

Use `--source-membership` exactly when the original schema uses verbatim source
annotations. The declaration is checked against the original schema; a mismatch
is refused.

## What a successful result means

The command first covers the original document with bounded source chunks and
runs real constrained INT8 extraction for each chunk. The root-object
reconciler applies the original schema to the combined object. It refuses
conflicting scalar values, missing required fields, invalid source membership,
and exhausted structural limits.

The reconciled original JSON remains an exact string. Numbers are not
round-tripped through a floating-point JSON value, and field review never
rewrites the object. Required properties are required in the final object;
the intermediate chunk schema allows a chunk to omit properties that occur
elsewhere in the document.

Configured scalar claim rules render the actual returned fields. Every actual
whole-source review is planned, bounded, and checked before the first review
inference. Each reviewer examines the complete original document through its
own bounded chunk map, rather than only the chunk that supplied the field.
The existing aggregation policy preserves contradiction vetoes and explicit
source coverage.

The combined result retains the original extraction and per-field diagnostics:
`entailed`, `contradicted`, `unsupported`, or `not_checked`. Null,
verbatim, unmapped, and empty values remain explicitly unchecked. Absent optional
properties are not invented. No failed stage emits a successful combined result.

## One invocation, one budget

The five native work ceilings in `Int8SemanticOptions.max_model_work` cover
the original extraction reservation plus every field review:

- forward positions;
- projected logits;
- attention pairs;
- projection dot products;
- projection multiply-accumulates.

Early extraction EOS does not refund its maximum reservation for use by
additional reviews. The output separately records reserved and actual work.

`SemanticLimits.max_total_prompt_tokens` and
`SemanticLimits.max_total_projected_logits` additionally cap all reviews
combined. The five native-work ceilings above still include extraction. The
semantic output limit bounds the complete serialized combined result.

Byte fallback is the default. Explicit `--input-encoding safe-bpe-v1` selects
the bounded compact encoder. Its declared tokenizer-work allowance covers
extraction preparation, reconstruction, and every dynamic field review.
Neither a chunk nor a field starts a fresh allowance. Extraction and review
must use the same encoding declaration.

The command also has independent finite limits for source partitioning,
tokenizer calls, retained map values, root-object origins/properties/nodes,
extraction verification, review retention, and final JSON/output sizes.
Use `fnlp candidate extract-semantic-map --help` to inspect the exact flags.
The source-byte cap remains explicit; chunking does not remove it.

## Native execution schedules

The same API and CLI support four schedules:

| Flags | Schedule |
| --- | --- |
| Neither flag | Serial, sequential prompt processing |
| `--prefill-rows ROWS` | Serial with bounded layer-major prompt morsels |
| `--compute-threads N` | One persistent INT8 row team |
| Both flags | One persistent team with layer-major prompt morsels |

The selected team spans extraction and all review heads. Its workspace, the
full native context, the retained source and plans, and the combined output
are admitted together. Worker ownership persists until physical completion;
the output reservation persists through serialization, delivery, and flush.

The same cooperative deadline continues through input, planning, model
loading, native work, publication, and flushing. A cancellation cause is
preserved through hosted joins and scopes. Diagnostic messages report bounded
error categories rather than private source, field, schema, or filesystem
payloads.

## Library and hosted entry points

The core composition is
`tasks::extract::semantic::int8::document::PreparedInt8SemanticObjectDocument`.
It seals the original object-map request and every whole-source reviewer,
verifies their completed bindings, and produces
`Int8SemanticObjectDocumentRun`.

The hosted API exports `Int8SemanticObjectDocumentHostLimits`,
`Int8SemanticObjectDocumentRequirements`, and
`int8_semantic_object_document_requirements`. `NlpEngine` exposes:

- `extract_int8_semantic_object_document`;
- `extract_int8_semantic_object_document_layer_major`;
- `extract_int8_semantic_object_document_with_threads`;
- `extract_int8_semantic_object_document_layer_major_with_threads`.

All entry points use real constrained extraction and real full-vocabulary
faithfulness heads. There is no synthetic success path, hidden retry, automatic
model download, sampling, tool execution, or field repair.

### Resident complete-document processing

`batch::extract::semantic::int8::document::Int8SemanticObjectDocumentBatchPlanner`
binds one original schema, extraction compiler, review policy and judge to a
resident document population. `NativeInt8SemanticObjectDocumentBatch` runs each
complete original document through the same reconciliation and full-source
review task. A prepared document is opaque and bound to its originating factory
and exact source allocation; a different factory or stale prepared source is
refused. Each factory can authorize one processor invocation, preventing a new
processor from resetting its native or tokenizer counters.

`NlpEngine::corpus_int8_semantic_object_documents_scheduled` retains the model,
compilers, vocabulary, native context and optional numerical team across ordered
NDJSON records. `int8_semantic_object_document_corpus_requirements` quotes the
complete retained extraction/review frontier plus transport and output storage
before private input or model IO. Its result is
`Int8SemanticObjectDocumentCorpusRequirements`.

`Int8SemanticObjectDocumentBatchLimits` separately caps the whole invocation's
five native work axes, grammar-mask visits and independent source verification.
Every admitted attempt reserves its complete declared extraction-and-review
ceiling. Failed execution, early EOS, record boundaries and flush controls never
return that authority. Compact encoding uses one actual shared ledger for
initial chunk planning, reconstruction and every later field-review map;
failed encoding work remains spent. Original source ownership survives worker
drain, and a successful stream footer follows physical team completion.

### Resident NDJSON command

`fnlp candidate extract-semantic-map-batch` exposes the resident path. Each
record supplies one complete original document:

```jsonl
{"id":"document-1","text":"The complete original document goes here."}
{"flush":true}
```

```sh
fnlp candidate extract-semantic-map-batch documents.ndjson \
  --model local-candidate.fnlpq \
  --memory-mib "$FNLP_MEMORY_MIB" \
  --schema object.schema.json \
  --semantic-options review.json \
  --max-requests 2 \
  --max-chunks 64 \
  --review-max-chunks 64
```

The original extraction and review flags retain their per-document meaning.
The invocation has separate `--max-run-forward-positions`,
`--max-run-projected-logits`, `--max-run-attention-pairs`,
`--max-run-dot-products` and `--max-run-multiply-accumulates` limits. Each
defaults to the corresponding allowance for **one** document in
`Int8SemanticOptions.max_model_work`. To process a larger population, explicitly
fund every intended attempt with these run limits; increasing `--max-requests`
does not grant native work. Attempts that fail after admission still consume
their full reservation.

Likewise, `--max-total-mask-node-visits` remains a per-document map limit;
`--max-run-mask-node-visits` bounds the complete stream. Independent source
verification has invocation limits `--max-run-extraction-fields`,
`--max-run-extraction-evidence-spans` and `--max-run-extraction-scan-steps`.
These also default to one document's declared allowance. Compact input uses
the separate cumulative `--max-total-tokenizer-*` invocation limits across
preparation, reconstruction, dynamic review and failures.

Each record is processed with the same schema and review options. Non-null
`task_args` cannot override them. A flush control closes the current transport
epoch without refreshing work; duplicate document IDs are scoped to that epoch.
All four native schedules above are supported, including a persistent team
across all documents. Complete records already delivered remain usable after
a later failure. Whole-run success requires the terminal `run_complete` frame
and exit status zero, after physical worker completion.

## Authenticated resumable document jobs

`fnlp candidate extract-semantic-map-job start` retains complete document
results, and `resume` authenticates the job before continuing pending items.
This command requires `metadata-store` and `asupersync-runtime` on Linux
x86-64 or AArch64. It uses the existing protected job journal and spool.

Supply an existing owner-only job directory, a protected key file containing
exactly 32 raw bytes, a random job ID of 32 lowercase hexadecimal characters,
and a complete immutable `JobLimits` JSON file. With those prepared, a start
invocation has this shape:

```sh
fnlp candidate extract-semantic-map-job start documents.ndjson \
  --model local-candidate.fnlpq \
  --memory-mib "$FNLP_MEMORY_MIB" \
  --schema object.schema.json \
  --semantic-options review.json \
  --store-results \
  --job-dir "$FNLP_JOB_DIR" \
  --job-id "$FNLP_JOB_ID" \
  --key-file "$FNLP_KEY_FILE" \
  --limits job-limits.json
```

The input is the complete original `{id,text}` population, without flush
controls or per-record task options. Repeat the command with `resume` and the
same original inputs, key, identity and semantic configuration to continue.
The existing explicit input-retention flags permit retaining the population
and later resuming with `--use-retained-input`; no source retention is implicit.
`--materialize` requests verified `materialized.ndjson` after all complete
items commit. Standard output contains progress metadata; private extraction
and review content stays in the protected spool or requested materialization.

Each durable item combines exact original-schema reconciliation with every
configured full-source field review. A failed extraction, conflicting object,
missing required field or failed review commits no partial combined result.
Resume verifies the exact schema bytes, original population, both compiler
identities, extraction/chunk/reconciliation/review settings and encoding
declarations before repair or inference. Committed documents are skipped.

`JobLimits.max_work` is the persisted authority for all five native-work axes
and mask visits. The journal also retains attempts. A complete conservative
attempt debit is recorded before inference; early EOS, failed review,
interrupted publication and resume never restore it. Source verification is
conservatively funded for every permitted durable attempt. Optional
`--max-job-verification-fields`, `--max-job-verification-matches` and
`--max-job-verification-scan-steps` must cover that complete envelope.

Compact tokenizer accounting has a different explicit scope: one actual
cumulative ledger covers each invocation, including preparation,
reconstruction, failed probes and dynamic reviews. The exact policy and
`--max-total-tokenizer-*` caps authenticate on resume, which receives that
declared fresh tokenizer invocation allowance. Native work, masks and attempts
remain spent across resume. Physical prefill or team widths can change without
changing the authenticated semantic recipe or granting additional native work.

The library exposes `Int8SemanticObjectDocumentJobHostLimits`,
`Int8SemanticObjectDocumentJobRequirements` and
`int8_semantic_object_job_requirements`. `NlpEngine` provides
`job_int8_semantic_object_documents` and its `_scheduled` variant. The host
retains the original population, private recipe, compiler assets and output
reservations through physical worker completion and durable acknowledgement.

## Verification status

The implementation includes model-free regression cases for exact object
preservation, original-schema reconciliation, full-source reviewer binding,
cumulative native/tokenizer budgets, private diagnostics, cancellation,
schedule admission, and hosted memory quotes. These cases do not substitute
for native model qualification.

Static API, ownership, source-binding, and whitespace reviews were performed.
Compilation, test execution, formatting, lint, deterministic-lab validation, and real-model
quality/performance qualification remain pending the repository's required
controller-selected DSR checkpoint. No release or production claim follows
from this candidate route.
