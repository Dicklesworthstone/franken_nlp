# Built-in task recipes

Use one JSON definition for repeated classification, named-entity recognition, keyphrase extraction, cited summaries or passage answers. A definition supplies task options and five resource ceilings. The document, model location and process limits come from the invocation.

Save this example as `triage.json`.

```json
{
  "schema_version": 1,
  "name": "triage",
  "budget": {
    "max_input_tokens": 1536,
    "max_output_tokens": 16,
    "max_output_bytes": 65536,
    "max_grammar_states": 4096,
    "max_kv_bytes": 369098752
  },
  "task": {
    "kind": "classify",
    "mode": "exclusive",
    "policy": {"minimum_candidate_weight_ppm": 0, "minimum_margin_ppm": 0},
    "labels": [
      {"id": "action", "description": "The writer asks someone to do something."},
      {"id": "information", "description": "The writer shares an update."}
    ]
  }
}
```

```sh
fnlp recipe check triage.json
fnlp recipe explain triage.json
fnlp candidate classify --recipe triage.json --model local.fnlpq --memory-mib 8192 document.txt
```

`check` validates the definition without opening weights or documents. `explain` also gives the input format, decode strategy, declared task budget and applicable label count or passage ceiling. Both accept `-` to read the definition from stdin. Reports omit the owner-supplied recipe name, label descriptions and configuration fingerprint.

The same recipe also runs on a grouped INT4 candidate. For example, this classifies a raw document using the labels and decision thresholds in `triage.json`.

```sh
fnlp candidate source-int4 classify document.txt --recipe triage.json \
  --snapshot ./model.snapshot --expected-model-sha256 "$MODEL_SHA256" --memory-mib 8192
```

The INT4 one-shot commands accept all five task kinds below. Pass a regular file to `--recipe`; stdin stays available for the document. The runner checks the task kind and all five budget axes before reading input or loading weights. The definition supplies classification labels or source-task options. Host selection of compact input, CPU workers, prefill, and compatible head-projection modes still applies.

For a NER, keyphrase, summary, or passage-answer recipe, `fnlp recipe schema RECIPE` writes the exact JSON Schema used during constrained decoding. It uses the options in that definition. For example, `fnlp recipe schema phrases.json | fnlp schema validate - response.json --source document.txt` checks an extracted value against the recipe's schema and the original document. The schema describes the decoder's JSON value. Native finalization separately verifies task-specific results such as passage citations. Classification scores a finite label space and has no decoding schema.

For native INT8 execution, use `fnlp candidate TASK --recipe FILE` with the same model and host options as the ordinary one-shot INT8 command. The task name must match the definition. Each task budget axis must fit the host's limits. Lower axes stay in force through planning and execution. The runtime requires the `asupersync-runtime` build and explicitly supplied local candidate weights.

| Task kind | Input with a recipe | Configuration in `task` |
| --- | --- | --- |
| `classify` | Raw UTF-8 document | `labels`, `mode` and `policy` |
| `ner` | Raw UTF-8 document | `options` with `types`, `max_entities` and `max_mention_scalars` |
| `keyphrases` | Raw UTF-8 document | `options` with `max_phrases` and `max_phrase_scalars` |
| `summarize` | Raw UTF-8 document | `options` with the bullet and citation limits from `SummaryOptions` |
| `answer` | JSON object containing a question and an ordered array of passages with unique IDs and exact text | `options` with `max_answer_scalars`, `max_citations` and `max_quote_scalars`, plus `max_passages` |

For example, an answer input can be `{"question":"Where did they meet?","passages":[{"id":"memo","text":"They met in Shanghai."}]}`. Passage IDs and boundaries are preserved. The task's ordinary citation and abstention rules apply. With classification, each input file contains only the document text. The recipe supplies the finite labels and decision policy.

Definitions use named JSON fields and fit within 65,536 UTF-8 bytes. The compiler rejects duplicate or unknown keys. Supported definitions can specialize only these five built-in tasks. Every successful native run uses the existing task's result format and candidate provenance.
