# Evaluate rules-only PII redaction

`fnlp eval redact-rules` measures a selected rule policy against human-annotated text. It runs the production rule detectors, merges their overlapping findings, masks the merged regions and scans the edited text again. It runs locally without model weights.

Supply one UTF-8 JSON object per line in a cases file. Use original byte offsets with an exclusive end. Include every PII mention that should be masked, including categories outside the selected rule policy. Use an empty array for a document with no annotated PII. This synthetic row annotates an email after a two-byte character.

```json
{"id":"example-01","text":"é a@example.org","spans":[{"kind":"email","byte_start":3,"byte_end":16}]}
```

Create a manifest that lists every held-out document ID exactly once and pins the SHA-256 of the complete NDJSON file, including line endings. Supply the 64 lowercase hexadecimal digits in place of the placeholder. Keep the original annotated examples under your own access controls. A corpus with fewer than five documents can exercise the input contract and returns `insufficient_data` without running the detectors.

```json
{
  "schema_version": 1,
  "task": "redact-rules",
  "dataset_version": "support-tickets-v1",
  "rules": {"enabled": ["email", "phone", "url", "ip_address", "credit_card"]},
  "expected_input_sha256": "<exact cases digest>",
  "locked_test_ids": ["example-01"]
}
```

```sh
fnlp eval redact-rules --suite suite.json --cases cases.ndjson \
  --key-file private/commitment.key --key-id eval-1 --namespace local-redaction \
  --minimum-documents 20
```

The key file contains exactly 32 protected bytes. Output includes the caller-declared public dataset version and keyed bindings for the manifest and cases. The scorecard omits document text, IDs, spans and unkeyed private digests. `--schema` describes the inputs without opening files. By default the evaluator requires 20 distinct annotated documents to report metrics. It rejects repeated source text, repeated document IDs, duplicate typed annotations, invalid UTF-8 boundaries and mismatched pins.

- **Byte recall** measures the fraction of annotated bytes the policy masked. **Byte precision** measures the fraction of masked bytes covered by the annotations. Both use the union of intervals, so nested or overlapping annotations count each byte once. `exposed_annotated_bytes` and `masked_unannotated_bytes` give the absolute costs.
- **Full-span recall** counts an annotation as covered only when all its bytes were masked. Per-kind counts distinguish partial coverage from an untouched mention. A URL rule can fully protect an annotated email inside the URL.
- **Per-detector precision and recall** require the correct PII kind and exact byte boundaries before merging. Each enabled detector is evaluated against every annotation of its kind. The IP endpoint detector and the IP literal detector therefore share the same gold denominator. A zero denominator produces JSON `null`.
- **Residual findings** count regions the same rules still detect in the edited text. Compare that number with `documents_with_exposed_gold`. A missed name can remain exposed even when the rules give a clean second scan.

Interpret each measurement for the supplied corpus, selected rules and mask action. Incomplete human annotation can inflate apparent over-redaction. The scorecard grants no activation authority.
