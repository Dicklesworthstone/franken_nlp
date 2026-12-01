# Candidate user-schema extraction

`fnlp candidate extract` connects exact local JSON schemas and source text to
native constrained INT8 extraction. It requires `asupersync-runtime`, an
explicit local current-candidate `.fnlpq` and a process memory ceiling. It does
not download or activate a model, certify an artifact, or award task quality.

```sh
fnlp candidate extract document.txt --schema schema.json \
  --model ./model.fnlpq --memory-mib 8192
```

Omit the document path or use `-` for stdin. The schema must be a separate local
file, capped at 64 KiB. It is not a remote schema URL or a second stdin reader.
Example schema:

```json
{"type":"object","properties":{"company":{"type":"string","minLength":1,"maxLength":128}},"required":["company"],"additionalProperties":false}
```

String fields can set `minLength` and `maxLength` in Unicode scalar values.
The example requires a nonempty company name. A single emoji counts as one
scalar, and a letter followed by a combining accent counts as two. The UTF-8
byte and complete-output ceilings still apply. For a verbatim field, the decoder
keeps only prefixes that can reach the minimum in the original source within
those ceilings. Repeated fields with the same minimum share the source prefix
index. Its construction consumes the request's grammar states, transitions,
and source-index work budget.

The supported language is the existing bounded JSON grammar subset, not all of
JSON Schema. Duplicate keys, unsupported keywords and remote `$ref` constructs
are refused. The schema remains exact text throughout compilation, identity
binding and prompting; it is never converted through floating-point JSON values.
The decoder retains its 38-significant-digit decimal domain. The whole typed
result includes the extracted JSON as a string, preserving its numeric lexemes.

## Reuse one definition in multiple extracted fields

Put shared schemas in the root `$defs` object. For example, both addresses in
an invoice can use the same source-grounded city field and exact postal-code
string.

```json
{
  "$defs": {
    "Address": {
      "type": "object",
      "properties": {
        "city": {"type": "string", "x-fnlp-source": "verbatim"},
        "postal_code": {"type": "string"}
      },
      "required": ["city", "postal_code"],
      "additionalProperties": false
    }
  },
  "type": "object",
  "properties": {
    "billing": {"$ref": "#/$defs/Address"},
    "shipping": {"$ref": "#/$defs/Address"}
  },
  "required": ["billing", "shipping"],
  "additionalProperties": false
}
```

The same file works with `fnlp schema check`, `schema sample`, offline
validation, and candidate extraction. Source evidence records the actual
instance paths, such as `/billing/city` and `/shipping/city`. For the example
above, pass `--source-membership` during extraction and the original document
to offline validation.

A reference supplies the constraints for a complete node and has the form `#/$defs/NAME`.
Names consist of ASCII letters, digits, underscores, dots, or hyphens.
Definitions can reference other definitions. A root reference may sit beside
the root `$defs`. Cycles, missing targets, and assertion keywords beside a reference fail during
schema compilation. Resolution stays inside the supplied document. Compilation
checks unused definitions too. Expanded schema bytes and reference traversal
each have a cumulative ceiling equal to the schema byte cap.

## Require a minimum number of extracted items

Use `minItems` and `maxItems` together for a bounded list. For example, a schema
for exactly two Boolean decisions is:

```json
{"type":"array","minItems":2,"maxItems":2,"items":{"type":"boolean"}}
```

The decoder can close this array only after two items. The schema compiler
checks whether the shortest valid array fits the output budget. For verbatim
items, the decoder also checks whether the original source permits a valid
item. Repeated items count separately. Omitting `minItems` allows an empty
array, as does setting it to zero.

## Represent a missing value explicitly

A required property can use `"type":["string","null"]` when some documents
lack the requested value. With `"x-fnlp-source":"verbatim"`, a string must occur
in the document. A JSON `null` carries no source span. The property itself
still has to appear in every successful result.

```json
{"type":"object","additionalProperties":false,"required":["city"],"properties":{"city":{"type":["string","null"],"enum":["Paris","Lima",null],"x-fnlp-source":"verbatim"}}}
```

For a document containing neither city, the only legal result is
`{"city":null}`. Either order of the two type names is accepted. A nullable
integer, number, boolean, object or array follows the same rule.
With `enum` or `const`, only explicitly listed values are permitted.

Generated schemas can also express this as a disjoint `anyOf` or `oneOf`
with two branches, in either order. One branch must declare `"type":"null"`;
the other declares a single non-null type and can use a local reference.
For example, this field accepts the strings `"ok"` and `"no"`, or JSON
`null`.

```json
{
  "title": "Status",
  "description": "Choose a status when the document states one.",
  "anyOf": [{"type":"string","enum":["ok","no"]},{"type":"null"}],
  "default": null
}
```

The non-null branch keeps its own enum, length, source, numeric, object or
array constraints. When no source-bound enum member occurs in the document,
the null branch remains legal. The parent object's `required` list still
determines whether a field can be omitted. String `title` and `description`
annotations and JSON-valued `default` are accepted on nodes, including
references. A default supplies documentation only and never inserts an
extraction result.

A field with a scalar `const` or `enum` can omit `type`. Its non-null choices
must be strings, booleans, or numbers of one family. For example,
`{"enum":["pending","paid",null]}` accepts either label or a JSON null.
Schemas can also group finite choices into annotated `anyOf` or `oneOf`
branches. With `{"oneOf":[{"enum":["A","B"]},{"enum":["B","C"]}]}`,
the legal values are `"A"` and `"C"`. Changing the operator to `anyOf` also
permits `"B"`. Finite alternatives accept `type`, `const`, `enum`, and
annotations. Exact mathematical equality governs overlapping numeric choices.

## Extract integers within a range

Use `minimum` and `maximum` on an integer field to constrain counts, ratings,
or years. Either endpoint may be omitted. For example, a five-point rating uses
`{"type":"integer","minimum":1,"maximum":5}`. The decoder checks each digit
against the range and the remaining output budget. The independent validator
checks the complete value using exact integer arithmetic.

Decimal endpoints select the integers between them. The interval from `2.1`
through `4.9` permits `3` and `4`. The compiler intersects the range with
the signed/unsigned 64-bit output domain and any declared `enum` or `const`.
Use `exclusiveMinimum` or `exclusiveMaximum` to exclude an endpoint.
For example, `{"type":"integer","exclusiveMinimum":0,"maximum":10}`
admits integers 1 through 10. If both strict and inclusive bounds are present,
the stricter constraint applies. Decimal bounds and values above 2⁵³ retain
their exact meaning. An empty integer interval fails schema compilation unless
the declaration also permits `null`, in which case only `null` is possible.

Use `multipleOf` on an integer field for known increments. For example,
`{"type":"integer","minimum":5,"maximum":20,"multipleOf":5}` admits
`5`, `10`, `15`, and `20`. Positive decimal divisors use exact arithmetic.
With `multipleOf: 2.5`, integer outputs include `-5`, `0`, and `5`. The
decoder intersects these increments with ranges and finite choices before
emitting each digit.

## Verify an extracted JSON value offline

Use the original schema, the extracted JSON value and the exact source document
to recover the evidence for each verbatim field. This command runs without
model weights.

```sh
fnlp schema validate schema.json extracted.json --source document.txt --evidence
```

The optional `source_evidence` array gives the instance path and half-open
byte and Unicode-scalar ranges in the source. A repeated quotation has
`occurrence: "ambiguous"` and lists every exact match, including overlaps.
A single match has `occurrence: "anchored"`. The path for a root string is
`$`. Nested fields use slash-separated JSON Pointer escaping. Unannotated
fields and absent optional fields contribute no entries. The report contains
coordinates without copying field values. A missing quotation, an exhausted
verification budget, or a report exceeding 4 MiB fails the complete check.
Omit `--evidence` for the compact validation result.

## Explicit source membership

Structural mode guarantees only schema validation. To require exact source
quotations, annotate the appropriate string fields with
`"x-fnlp-source":"verbatim"` and pass `--source-membership`:

```json
{"type":"object","properties":{"company":{"type":"string","maxLength":128,"x-fnlp-source":"verbatim"}},"required":["company"],"additionalProperties":false}
```

Source mode requires at least one annotated field. Structural mode refuses
unbound source annotations; neither silently falls back to the other. The
existing source grammar and independent occurrence validator use the exact
original document, not schema names or invented evidence. Unannotated fields
remain ordinary semantic extraction. Membership proves that a quote occurs,
not that a field is semantically correct or that the model found every fact.

## Explicit semantic field review

Use `fnlp candidate extract-semantic` with a separate `--semantic-options FILE`
to review configured scalar claims against the complete original source after
extraction. This route preserves the original JSON and adds explicit correlated,
uncalibrated field diagnostics; it does not repair or automatically accept the
result. See [the complete INT8 semantic extraction example](candidate-semantic-extraction.md)
for the schema, source, options, bounds, and result fields.

## Planning, execution and limits

The actual grammar is checked against the actual source before model metadata
access. The shared extraction planner then compiles and seals exact prompt,
schema, source, policy and model identity before weights are materialized.
Schema property names and source text are separately encoded without privileged
role/thinking/tool controls. There is no flatten-and-retokenize path, sampled
label shortcut, parse-failure retry or second model runtime.

Defaults match the structured source commands: 2048 context tokens, 512 output
tokens including EOS, 65536 document bytes, 1 MiB whole typed result and 512 MiB
modeled preparation. The complete prompt includes schema, document and trusted
scaffold; a large schema can exhaust context even for a short document. Actual
prompt tokens determine admission and native work. Nothing is silently
truncated. Grammar-state, per-mask, aggregate mask, native-work, KV, deadline
and output limits remain enforced by the existing layers.

Preparation accepts the caller's explicit shared cancellation control.
Byte-default preparation checks around its bounded compiler calls; the compact
encoder also polls inside tokenization. Grammar compilation and blocking IO
remain cooperative around calls. The single-request host receives the same owned
sealed executable through `into_extraction_plan`, without copying prompt tokens
or recompiling the grammar. It independently compares admitted model identity
and retains output memory authority through serialization, writing and flushing.
All output retains `scope=real-artifact-current-candidate` and
`evidence=non_authoritative`. A disabled runtime feature refuses before opening
schema/source/model files. Failures use closed diagnostics, never parser
excerpts, schema property names, source snippets or local model paths.

## Compact schema and source input

The single-request command supports an explicit compact input policy:

```sh
fnlp candidate extract document.txt --schema schema.json \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 \
  --max-tokenizer-pair-checks 4194304 \
  --max-tokenizer-pair-bytes 67108864
```

The schema and document share **one complete tokenizer allowance**. Pair
comparisons, examined pair bytes and produced untrusted tokens accumulate
across both segments. If either segment exhausts the remaining allowance,
preparation refuses without a fallback or renewed budget. The schema remains
separate task data and cannot authorize a source quotation. Both encoded
segments preserve their exact original bytes and exclude template-control
tokens, including when property names or source text contain literal markers.

`--max-input-bytes` still caps the original document; the schema retains its
separate 64-KiB cap. The compact policy's aggregate byte ceiling is the sum of
those two caps, limited to 1 MiB. At the default document setting this is
131072 bytes. A 1-MiB document setting therefore leaves room for the schema
only when the actual document is smaller than its maximum. These original-byte
limits are independent of the actual compiled prompt-token limit, which also
includes trusted scaffolding and reserves the requested output space.

Memory admission prices the complete schema-plus-document encoder workspace
beside the retained original schema, source, grammar and result buffers before
opening schema, document or model files. Larger input limits can require
`--preparation-mib 1024` or a higher explicit reserve; compact token counts do
not discount source bytes or grammar storage. The preparation owner survives
output serialization, writing and flushing.

The selected policy and every tokenizer ceiling bind execution identity even
when two policies produce identical tokens. Compact responses add an
`input_encoding` field with that policy. Extracted JSON remains an exact string,
including 38-digit decimal lexemes; source evidence retains original offsets.
`--selected-rows` composes with compact input and both grounding modes.
Byte-fallback remains the default, with its existing plan identity and response
shape. Compact input changes the prompt token sequence; identical model output,
task quality, tokenizer parity and measured speed are not established by this
wiring. INT8 extraction corpora and retained extraction jobs keep their existing
byte-input contracts.

## Persistent compute workers and prompt prefill

Single-request extraction can use one persistent INT8 projection team and
bounded layer-major prompt processing together:

```sh
fnlp candidate extract document.txt --schema schema.json \
  --model ./model.fnlpq --memory-mib 8192 \
  --compute-threads 4 --prefill-rows 4 \
  --input-encoding safe-bpe-v1
```

`--compute-threads` accepts 1 through 64 and counts the coordinator plus its
row workers; runtime threads are additional. The default of 1 keeps serial
execution. A wider team is formed once for the whole extraction request and
serves prompt processing and constrained decoding across both decoder passes.
`--prefill-rows` accepts 1 through 64 tokens from this one prompt per morsel.
It works with either serial execution or a worker team. Omitting it keeps the
existing sequential prompt schedule. Neither option batches source documents.

Both schedules consume the same identity-sealed extraction plan and vocabulary.
They preserve structural or source-membership mode, the exact original schema
and decimal domain, grammar limits, original source evidence and the requested
output budget. They also compose with `--selected-rows`; the complete legal
grammar row set still has to fit its explicit ceiling. Scheduling does not
change the compact-input policy or introduce free-text sampling controls.

Before schema, source or model IO, admission includes the caller's complete
schema/source preparation, the separately charged transferred plan and
vocabulary, native KV and scratch, coordinator prefill scratch, fixed worker
payload and bounded result staging. The two preparation owners coexist; compact
tokens and selected heads do not discount their original-byte storage. Invalid
geometry or an insufficient memory ceiling refuses before any private file is
opened. The installed runtime capacity must match the complete admitted worker
and prompt-row geometry. Shared request cancellation, checkpoint and deadline
authority remains in force through native cleanup and physical worker join.

Successful worker execution adds a separate `compute` receipt describing
completed physical projections. The exact extraction result remains unchanged
in shape, including its JSON string and source occurrences. Serial results
omit this field, retaining the previous default response shape. Output memory
and the caller's preparation remain held through serialization, writing and
flushing. These options also have the complete-document counterpart below;
extraction corpora and retained jobs retain their existing schedules. Numerical equivalence,
extraction quality and measured speed require model-present evidence.

The library offers `execute_int8_extract_layer_major`,
`execute_int8_extract_with_threads` and
`execute_int8_extract_layer_major_with_threads`. Each takes a sealed plan,
resident model, vocabulary and `SourceLimits` covering the transferred
preparation and native/mask bounds. Threaded variants also take the kernel
and compute width; the layer-major variant places `Int8PrefillLimits`
before the cancellation token. The original sequential
`execute_int8_extract` API retains its existing contract.

## Complete-document extraction with one persistent team

`fnlp candidate map --task extract --schema schema.json` accepts the same
`--compute-threads 1..=64` and `--prefill-rows 1..=64` options. One admitted team
and native context span the complete original document, including prompt
prefill and constrained decoding for every source-aligned chunk. The two
options can be selected independently; their defaults retain serial execution.
Other `candidate map` tasks reject these scheduling options before private IO.

Every chunk still uses the exact original schema and the existing independently
validated extraction plan. The output retains independent JSON strings with
their original decimal lexemes. Required fields must be satisfiable within
each chunk; objects are not merged or repaired. Source-membership evidence
uses original document coordinates. The complete source/result binding is
checked again before output. Native work, grammar-mask work and independent
source-verification budgets never renew at a chunk boundary.

Memory admission includes all retained prompts and grammars, both preparation
owners, worker and coordinator storage, the complete chunk-result frontier,
source-evidence buffers and final serialization. The CLI checks that complete
peak before schema, source or model reads. Increase the explicit preparation
and process ceilings when a larger declared chunk/result frontier requires it;
fewer prompt tokens do not discount retained schema or original source bytes.
The host independently reserves the actual prepared operation. Cancellation,
errors and panic retain those claims until physical worker drain, and any
failed chunk prevents successful document publication.

Threaded success adds a separate `compute` receipt after join. Existing compact
input metadata remains separate, and serial responses omit the compute field.
Result ownership and caller preparation survive serialization, writing and
flushing. The hosted APIs are `extract_int8_document_with_threads` and
`extract_int8_document_layer_major_with_threads`; serial prefill uses
`extract_int8_document_layer_major`. They reuse the same complete-document
finalizer and exact schema/source identity as `extract_int8_document`.

Regression definitions cover combined schedules, all admitted widths and
prompt geometry boundaries, complete-frontier memory, one-byte refusal,
unchanged whole-document limits, exact JSON-string transport and original
native cancellation categories. These source-reviewed definitions remain
unexecuted pending the required DSR checkpoint and do not establish model
parity, extraction quality or measured throughput.

## Evidence scope

Regression sources cover command routing, duplicate/unsupported schemas,
exact decimals, explicit grounding, source/control containment, consuming plan
transfer, context limits and shared preparation cancellation. Compact-input
regressions cover complete workspace admission before IO, original and combined
byte limits, cumulative schema/source tokenizer exhaustion, policy-bound
identity, selected-row composition, every cancellation cause and unchanged
byte-default output. Worker/prefill regressions cover independent and combined
schedules, admitted geometry, exact peak refusal before IO, unchanged sealed
identity under both grounding and encoding modes, selected-head composition
and serial receipt omission. They use real pinned planning and grammar code,
not a fake inference-success producer.
Compilation, Rust tests, model-present execution, fidelity, performance and
controller DSR qualification were not run in this implementation session.
