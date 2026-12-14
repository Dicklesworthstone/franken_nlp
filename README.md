<!-- fnlp-claim: readme-target-system-specification; wording=targeted -->

# franken_nlp

<div align="center">

[![License: MIT + Rider](https://img.shields.io/badge/License-MIT_+_OpenAI/Anthropic_Rider-blue.svg)](./LICENSE)
[![Rust Edition](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md)
[![toolchain: nightly](https://img.shields.io/badge/toolchain-nightly-purple.svg)](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md)
[![unsafe: audited islands only](https://img.shields.io/badge/unsafe-audited_islands_only-success.svg)](https://github.com/rust-secure-code/safety-dance/)
[![model: Nanbeige4.2--3B (Apache--2.0)](https://img.shields.io/badge/model-Nanbeige4.2--3B_(Apache--2.0)-teal.svg)](https://huggingface.co/Nanbeige/Nanbeige4.2-3B)
[![output: schema--valid by construction](https://img.shields.io/badge/output-schema--valid_by_construction-red.svg)](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md)
[![deps: closed universe](https://img.shields.io/badge/deps-closed_universe-black.svg)](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md)

**A pure-Rust, memory-safe, CPU-hyper-optimized NLP engine built around exactly one model. `franken_nlp` takes Nanbeige4.2-3B, whose model card reports unusually strong sub-4B results, transforms its weights into a custom quantized format redistributed as digest-verified, provenance-attested GitHub release assets, runs it through kernels written for its exact shapes (including its one structural novelty: 22 layers executed twice, with a final RMSNorm after each pass), and wraps it in a complete local NLP toolbox: schema-guaranteed structured extraction, source-grounded NER + entity resolution, sentiment distribution scoring, zero-shot classification, PII redaction, faithfulness judging, summarization, keyphrases, QA, and generation. One library and one CLI program (`fnlp`, also installed as `franken_nlp`); no Python, no CUDA, no GPU required, and no network after the one-time model pull.**

</div>

> **A note on tense (read this first).** This README is written in the **present tense, as if the entire design in [`COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md`](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md) is fully realized**: the 1.0 target state where every parity gate is green and every subsystem is live. This is a deliberate choice. It lets the document describe the *finished* system so it gets **trued-up in place as milestones land** (the plan's Phase −1 → Phase 6 exit gates) rather than rewritten from scratch later. Where the plan itself stages something as genuinely future work or a research card (document-major packs, acceptance audits, the resident experiment; all Phase 7), the README says so plainly. Everything else below is the spec of the system this repository builds.

> **Current build-proof state.** Ordinary implementation panes run no Cargo,
> RCH, DSR, or GitHub Actions commands. Once a code-first wave quiesces, the
> controller may choose one clean immutable SHA for an occasional DSR checkpoint
> whose sole validation entrypoint is `scripts/check.sh` over the named
> `production` feature graph. GitHub Actions and direct RCH are
> non-authoritative. [WIRING.md](./WIRING.md) currently records this authority as
> **BLOCKED** until an exact DSR `PASS|FAIL` receipt and fresh Beads/`bv`/Agent
> Mail wiring exist. Even a green code receipt is separate from model-present,
> target-host performance/platform, artifact, and human-review gates.

> **Current executable surface (static source inventory).** The binary includes
> `robot schema|health|backends`, `schema check|sample|validate`, conversion/package
> scaffolding, and explicit local inference and corpus routes under `candidate`.
> Candidate execution requires the `asupersync-runtime` feature. The
> `candidate source-int4` namespace includes generation/chat,
> [live token streaming](#implemented-candidate-int4-token-streaming), classification,
> [complete-document classification](./docs/native-classification-map-int4.md),
> [durable complete-document classification jobs](./docs/native-classification-document-jobs-int4.md),
> [independent dimensional sentiment](#implemented-candidate-int4-dimensional-sentiment),
> [pairwise, rubric and faithfulness judgment](#implemented-candidate-int4-judgment),
> [resident classification, sentiment and judgment streams](#implemented-candidate-int4-scoring-batches),
> [resident entity-resolution corpora](#implemented-candidate-int4-entity-resolution-corpora),
> [verified NER and rule redaction](#implemented-candidate-int4-redaction),
> [complete-document redaction](#implemented-candidate-int4-complete-document-redaction),
> [resident redaction corpora](#implemented-candidate-int4-redaction-corpora),
> [durable redaction jobs](#implemented-candidate-int4-redaction-jobs),
> single-document extraction, [NER/keyphrases/cited summaries/passage QA](#implemented-candidate-int4-source-tasks),
> text cohorts/corpora, [durable generation/chat jobs](#implemented-candidate-int4-generation-and-chat-jobs),
> [ordered extraction batches](#implemented-candidate-int4-extraction-batches),
> [durable extraction jobs](#implemented-candidate-int4-extraction-jobs),
> [durable source-task jobs](#implemented-candidate-int4-source-task-jobs),
> [complete-document question answering](#implemented-candidate-int4-complete-document-question-answering), and
> [whole-document extraction](#implemented-candidate-int4-whole-document-extraction).
> Complete-document summaries also support [explicit neural synthesis from
> verified source quotes](#int4-neural-summary-synthesis), including
> [bounded hierarchical quote selection](#int4-hierarchical-summary-synthesis).
> Complete-document answers support [final evidence synthesis](#int4-neural-answer-synthesis)
> and [explicit hierarchical answer synthesis](#int4-hierarchical-answer-synthesis)
> when the collected quotations exceed one context.
> Native `eval` and `qualify` routes also support
> [held-out sentiment ratings and paired model comparison](#native-int4-sentiment-evaluation-and-comparison).
> INT8 `candidate map` also supports [bounded compact input for complete
> NER, keyphrase and cited-summary documents](#implemented-candidate-int8-compact-document-maps).
> INT8 schema maps add [explicit complete-document root-object extraction](#implemented-candidate-int8-complete-document-root-object-extraction)
> for required properties supplied by different chunks.
> INT8 extraction also supports [explicit semantic field review](#implemented-candidate-int8-semantic-extraction)
> with preserved original JSON and same-model correlation disclosed.
> INT8 document QA supports [bounded hierarchical answers from verified
> quotations](docs/candidate-question-synthesis.md#hierarchical-answers-for-evidence-exceeding-one-context).
> Buffered INT8 generation and chat support [persistent scoped CPU
> teams](docs/candidate-inference-cli.md#persistent-int8-cpu-teams), as do
> [one-request NER, keyphrases, summaries and passage QA](docs/candidate-source-cli.md#persistent-cpu-teams-for-source-tasks).
> INT8 `candidate sentiment-map` adds [complete-document dimensional sentiment
> with exact source coverage](#implemented-candidate-int8-complete-document-sentiment).
> INT8 `candidate sentiment-sampled` adds [independent generated scores and
> bounded explanations](#implemented-candidate-int8-sampled-sentiment) for all four affect axes.
> Candidate results retain their explicit provenance; build verification,
> model quality and release qualification remain separate pending gates.
> The top-level task, batch and job examples below remain the disclosed 1.0
> target contract.

---

## TL;DR

**The problem.** The workhorse NLP jobs currently force a bad trade: pulling structured records out of messy text, finding and canonicalizing entities, scoring sentiment along dimensions you actually care about, classifying at corpus scale, redacting PII *before* text leaves the machine, verifying RAG answers against sources. Cloud LLM APIs cost per token, transmit the submitted text to a provider, and rate-limit the corpus. SpaCy-class pipelines are fast and local but do not provide LLM-style semantic reasoning. Running a local LLM through a general stack (Python + transformers, or a generic GGUF runtime) leaves model-specific CPU optimizations and a complete NLP product layer on the table, then hands you text that still needs parsing and validation. Nanbeige4.2-3B changes the calculus: its card reports strong reasoning/agentic results despite a 3.149B non-embedding stack, and official llama.cpp now supports its looped architecture. That gives `fnlp` a real, maintained baseline to beat, and no excuse to pretend the baseline does not exist.

**The solution.** The reported capability makes this small model worth evaluating across the job family; the locked task scorecards decide which tasks actually graduate. `franken_nlp` runs Nanbeige4.2-3B through model-specific Rust kernels in which every weight-side dimension is a compile-time constant, schedules its **looped architecture** explicitly (22 physical layers → final RMSNorm → the same 22 layers → final RMSNorm; 44 KV slots at `layer + loop×22`), which doubles the no-retention logical weight traffic affected by quantization because the decoder stack is visited twice per token, and exposes it through a task layer where **every structured output is grammar-constrained during decoding**: the JSON is valid by construction, not by retry, and fields declared `verbatim` cannot contain off-source bytes at all. Corpus throughput comes from a layer-major batch engine that applies each logical layer operation to all compatible in-flight rows before advancing, a prefix cache that prefills shared task prompts once and forks them copy-on-write, prefill-only scoring paths that skip generation entirely, and crash-resumable durable jobs for the overnight run. Packed-panel rereads, cache residency, and physical DRAM traffic are measured rather than inferred from that schedule.

**Why `fnlp`:**

| | `franken_nlp` |
|---|---|
| Model | Nanbeige4.2-3B: 4.17B params (3.149B non-embedding), 44 effective layer executions via the 2-pass loop, 256K max positions, thinking mode, tool calls; **Apache-2.0**, with model-card scores of 63.6 SWE-Bench Verified / 87.4 GPQA-Diamond at a fraction of competitors' size. |
| Ships as | Two self-contained executable names per target (`fnlp` + `franken_nlp`) over one shared library dispatch, plus a provenance-attested, digest-verified model artifact: `fnlp pull` streams fixed 1,957,046,720-byte release chunks, verifies part/whole/source/license digests, derives the host-native packing, and atomically activates. Offline thereafter. |
| Output contract | Successful structured results are **schema-valid by construction** (compiled grammar masks illegal tokens every step); `verbatim` fields are byte-exact source substrings by construction; offsets are UTF-8-byte + Unicode-scalar, independently byte-verified against the original source, with ambiguity explicit and no approximate relocation; budget/cancel returns a typed no-result, never truncated "success." |
| The loop, exploited | Decode logically visits the full 3.149B-parameter stack **twice per token**; the engine schedules both passes (per-`(layer, loop)` KV binding, two post-loop norm states, loop-corrected rooflines) instead of replaying a generic graph. Physical DRAM/cache traffic is counter-measured. |
| Corpus fabric | `fnlp batch`: an NDJSON daemon with layer-major continuous batching, fair prefill morsels, checked memory admission, lazy copy-on-write KV pages, and shipped-prefix caching. `fnlp job`: opt-in durable corpus runs with content-addressed semantic keys, transactional resume, verify, and owned materialization. Metadata-only is the default; source/result bytes are stored only through explicit owner-authorized spool or materialization options. |
| Determinism | Scoped and named: semantic greedy output is exact under a declared numerics profile; batch-M ≡ batch-1 and prefix-fork ≡ cold-prefill are gated invariants; canonical byte replay fixes ordering and scrubs volatile telemetry. |
| Hardware | Apple M4/M5 (NEON SDOT/SMMLA/autovec, measured per shape), AMD Threadripper/EPYC with **two exact AVX2 constructions for Zen 3** (raw saturating `vpmaddubsw` is banned) and AVX-512-VNNI benchmarked separately on Zen 4 (double-pumped), Zen 5 (native 512), and Intel; runtime feature detection within one two-name executable pair per target arch, not a separate binary per ISA tier. |
| Fidelity | A profile-scoped parity ladder against the pinned HF reference: tokenizer-exact, per-op metric vectors, hidden states at **all 44 layer executions plus both post-loop norms**, logits, greedy tokens, task outputs. `hf-bf16-eager` owns reproducible HF-match claims; `diagnostic-f32` is a structural/bisect oracle and any bf16 token flip is a named fixture; optimized backends preserve one fixed recipe's scalar semantics; deliberate int8/int4 divergence from bf16 is separately measured and ledgered. |
| Safety | `unsafe_code` and `unsafe_op_in_unsafe_fn` are denied crate-wide; only enumerated SIMD/mmap modules may allow `unsafe_code`, while every operation remains in an explicit block with a local safety proof and a DSR-run policy gate. Each integer kernel is differentially proven against scalar/i64. NUMA/topology/QoS/huge-page experiments require a safe FrankenSuite surface or remain off. |
| Dependencies | **Closed universe.** Pinned FrankenSuite foundations (frankentorch kernels, asupersync runtime/HTTP, optional fsqlite) plus exactly three commodity families: `clap`, `serde`/`serde_json`, `sha2`. The SentencePiece BPE tokenizer, chat-template builder, and grammar engine are built in-house. |

---

## Quick example

```bash
# One-time: fetch + verify + install the quantized model artifact; offline thereafter.
fnlp pull

# Structured extraction with a result that cannot be invalid, and grounded fields
# that cannot be invented (x-fnlp-source: verbatim makes off-source bytes unrepresentable).
fnlp extract --schema invoice.schema.json invoice_email.txt --json

# Entities with source-verified byte+scalar offsets; canonicalize across a corpus.
fnlp ner report.txt --types PERSON,ORG,GPE,DATE,MONEY
cat mentions.ndjson | fnlp batch --task resolve > entities.ndjson

# Sentiment along domain dimensions: one shared-prefix prefill per dimension,
# a bucket distribution out (plus a full-vocab audit mode and a sampled/justified mode).
fnlp sentiment earnings_call.txt --focus-area earnings_calls

# Classify 100K support tickets overnight on the Threadripper, crash-resumably.
fnlp job start tickets.manifest.ndjson --task classify \
    --task-args '{"labels":["billing","bug","feature_request","churn_risk"]}' \
    --output labeled.ndjson
fnlp job resume <job-id>        # resumes after the last committed item; in-flight work may repeat

# Redact PII before anything leaves the machine and run the residual-detector check
# over that command's redacted output.
fnlp redact transcript.txt --policy pii-default --map-out map.json \
  --verify -o transcript.redacted.txt

# Verify RAG answers against their sources.
fnlp judge --faithfulness --source retrieved_passages.txt answer.txt

# Chat with bounded thinking and explicit reproducible sampling.
fnlp chat --think --sample --preset nanbeige --seed 42 \
  "Plan a Python 2→3 migration for a 100kLOC codebase"

# Measure it on YOUR data before you believe anyone's benchmark.
fnlp eval --task classify --dataset tickets.test.ndjson --gold label

# Agent surfaces: the contract, diagnostics, and an on-CPU differential kernel self-check.
fnlp robot schema
fnlp robot selftest

# Sovereign path: fetch the pinned upstream snapshot and convert locally.
# The release reports whether cross-target identity is certified or names its canonical publisher target.
scripts/fetch_model.sh --dest /path/to/nanbeige-source
fnlp convert --source /path/to/nanbeige-source --recipe nanbeige42-int8-v1 \
  --arch generic -o nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq
```

---

## The six bets

No single trick makes this worth building. The **composition** of six bets does; each is feasible precisely because the engine serves exactly one model.

| Bet | One-line statement |
|---|---|
| **B1 · One model, zero framework** | Every weight-side dimension is a compile-time constant (hidden 3072, q 6144, KV 1024, MLP 10752, head_dim 128, 22 layers × 2 loops, vocab 166,144): shape-specialized kernels, offline per-arch weight packing, bounded scratch, lazily paged KV under checked admission; no generality tax, and dynamic batch/context/candidate tails stay explicit and tested. |
| **B2 · The loop is the moat** | The looped architecture (44 KV slots; a final RMSNorm after *each* pass; the stack logically visited twice per token) is scheduled explicitly with loop-corrected cost models and model-specific execution paths, doubling the no-retention logical traffic affected by quantization while leaving realized cache/DRAM savings to measurement. |
| **B3 · Compile finite languages into execution** | Most NLP tasks need **logits over a finite set, not free generation**: classification reads sliced lm_head rows after one prefill; multi-token label sets compile to exact continuation tries; constrained states project every legal row and no illegal one; uniquely-forced tokens feed through causal micro-prefill. Every optimized route has an exact-equality gate and a universal fallback. |
| **B4 · Valid, grounded, and structurally contained** | The supported JSON-Schema subset compiles to a bounded automaton over a vocab byte-trie: schema-valid always, `verbatim` fields byte-exact from source, EOS legal only at accept states, untrusted document bytes structurally unable to become role/think/tool control tokens. (That contains marker smuggling; semantic-injection resistance is a separate per-task measurement.) |
| **B5 · Corpus-scale, crash-resumable fabric** | Layer-major batching amortizes logical weight visits across compatible in-flight rows; the prefix cache forks shared task prompts copy-on-write; the NDJSON daemon adds backpressure and per-doc isolation; durable jobs add semantic execution keys, transactional resume, and owned materialization, with text persistence strictly opt-in. |
| **B6 · Evidence-native honesty** | An eight-state evidence vocabulary, the L0–L5 ladder (44 layer states + two loop norms), measured-not-assumed ISA dispatch, losing rows kept in the ledger, disjoint calibration/test splits, and user-owned `eval`/`calibrate`/`qualify`: every claim carries its evidence state or is labeled TARGETED. |

---

## Design philosophy

These are the constitutional, non-negotiable constraints the whole system is built under. They read like restrictions; they are the moat.

1. **The dependency universe is closed.** `std`, the [exact dated nightly pin](docs/TOOLCHAIN.md), pinned FrankenSuite foundations ([frankentorch](https://github.com/Dicklesworthstone/frankentorch) serial/range leaf kernels; [asupersync](https://github.com/Dicklesworthstone/asupersync) as the execution foundation for orchestration, cancellation, budgets, CPU-team ownership, and the one network path `fnlp pull`; optional [frankensqlite](https://github.com/Dicklesworthstone/frankensqlite) for metadata/job state), plus exactly three commodity families: `clap`, `serde`/`serde_json`, `sha2`. The release graph contains no Rayon; the tokenizer, chat template, grammar engine, and every task are built in-house. The DSR checkpoint's dependency-policy gate fails if a new direct root or Rayon appears in the explicitly selected `production` graph.

Every platform facility is governed by the per-target [platform-surface registry](docs/PLATFORM_SURFACES.md): an unavailable reviewed surface disables its optimization or refuses its operation rather than weakening ownership, locking, or memory-safety guarantees.
2. **Correctness outranks speed, always.** The parity ladder gates every kernel; a faster backend that violates the same-recipe scalar comparison contract or changes its greedy tokens is reverted, no source landed, and recorded in the negative-evidence ledger. Integer stages are exact; floating stages carry named metric/tolerance contracts. Deliberate quantization-vs-bf16 changes face separate logit/token/task gates. Speed ships on top of named semantics, never instead of them.
3. **Valid-by-construction output has the same rank.** A constrained-decode change that could emit schema-invalid JSON is reverted like a parity break. There is no "retry on parse failure" anywhere in the engine, by law.
4. **The loop is the architecture.** Never size or schedule as a conventional 22-layer model: it is 44 layer executions, 44 KV slots (176 KiB/token bf16), and two post-loop norm states, everywhere, pinned against the reference source before any kernel existed.
5. **Determinism is scoped, not hand-waved.** Semantic, byte, batch, and prefix claims each name their numerics/order/telemetry conditions. Approximate math never inherits the exact profile's promise.
6. **Measured-faster wins; width is not routing.** Apple candidates (autovec/SDOT/SMMLA) are benchmarked per shape; Zen 4's double-pumped AVX-512 is measured separately from Zen 5's native datapath; AVX2 ships two exact constructions and the raw saturating shortcut is banned outright.
7. **Honesty is enforced, not aspired to.** Every accepted numeric divergence lives in `docs/DISCREPANCIES.md` with a rollback path that actually exists (a kernel selector, a CLI option, or activation of a prior immutable artifact); every rejected optimization in `docs/NEGATIVE_EVIDENCE.md`; benchmark comparisons are thread/allocator/precision-fair against the strongest real baseline with slower rows published; task-quality claims name their dataset, prompt hash, recipe id, and thinking mode.
8. **Trust boundaries name exactly what they prove.** Typed document encoding prevents control-token smuggling, not instruction-shaped steering (measured per task). A same-model verifier is correlated evidence, not proof. A corpus audit's claim stays scoped to its frozen population and human grades.

---

## How it works

`franken_nlp` is seven named subsystems around one model, one artifact, and one batch fabric (plan §4–§9; codenames name regions of the module tree; they don't add structure).

```
                        ┌──────────────── fnlp CLI / library (sync, blocking) ────────────────┐
   text / NDJSON ──►  ATELIER · the task layer
                        │  extract · ner · resolve · sentiment · classify · judge · redact
                        │  summarize · keyphrases · answer · generate · tokens · split
                        │  presets-as-data · prompt hashes · calibration · map-reduce · TaskIR
                        ▼
     LEXICON · SentencePiece BPE (embedded, id-exact) + native chat-template builder
               trusted control segments · byte-preserving forbidden-control-id document path
     STENCIL · schema/source languages → bounded execution programs
               full projection · every-legal-row projection · forced causal runs · source copy
                        ▼
     CONVEYOR · batch fabric: layer-major continuous batching · COW prefix/KV pages ·
                bounded NDJSON daemon · durable snapshot-keyed jobs (resume/verify/materialize)
                        ▼
     OUROBOROS · the loop-scheduled model core
                embed → 22 layers → norm → same 22 layers → norm → lm_head (full | sliced)
                RMSNorm→RoPE(θ=7e7, split-half)→GQA 48:8 @128 (44-deep KV) → SwiGLU 10752
                kernels: int8/int4 tiled GEMM/GEMV — NEON SDOT/SMMLA/autovec · AVX-512-VNNI
                (Zen4/Zen5/Intel measured separately) · AVX-VNNI · two exact AVX2 routes · scalar
                        ▼
     samplers (greedy/seeded · grammar-mask AND) → validators (schema · offsets · calibration)
   ── FOUNDRY · pinned source → deterministic convert → .fnlpq → split release assets → pull
   ── ASSAY · L0–L5 (44+2 states) · proofs/properties/bounded retained model checks · task evals · gauntlet
   ── process-shared asupersync resources · optional metadata-only fsqlite
```

- **Foundry:** the weight pipeline. `fnlp convert` loads the pinned bf16 shards, census-checks all 201 tensors, quantizes through staged immutable recipes (`int8-mlp`, then `int8-mlp-attn`, then `int8-all`, then int4 by measured allocation), each stage its own parity-gated content-addressed artifact, embeds the tokenizer, template, config, and the Apache-2.0 license bundle, and emits the canonical Generic `.fnlpq`. Releases certify cross-OS/ISA digest identity or explicitly name the canonical publisher target and narrower local-reproduction claim. They ship fixed 1,957,046,720-byte chunks with per-part and whole SHA-256 plus a DSR-generated SBOM/SLSA/project-signature bundle over the binary and manifest/receipt/model inventory; `fnlp pull` streams, verifies, derives the measured host-native packing, and activates atomically. Installers delegate to that one Rust artifact manager: shell scripts never touch model bytes.
- **Ouroboros:** the model core, named for what it is: the snake that runs its own layers twice. The loop schedule is explicit (per-`(layer, loop)` KV binding resolved at engine build; final RMSNorm after each pass; two logical stack visits per token, never 2M separate forward schedules), attention is GQA 48:8 at head_dim 128 (explicitly 128; the config overrides the Llama fallback of 64, and the whole engine is built on that fact), KV lives in lazily-allocated copy-on-write pages under a byte-certified admission budget, and the lm_head has two personalities: full 166K-row GEMV fused with argmax for generation, and sliced/trie-scored rows for finite-candidate tasks.
- **Conveyor:** the throughput fabric. One process `EngineResources` host gives every engine the same asupersync admission domain and aggregate memory ledger, so ten embedded engines cannot create ten compute teams or each promise the same RAM. An admitted run crosses a proved real `Cx::spawn_blocking` pool boundary (never its inline lab fallback), then one `Cx::scoped_cpu` team spans the whole request or bounded batch epoch and checkpoints at tile/morsel boundaries; leaf kernels never spawn and the release graph contains no Rayon. Because blocking work is cooperative rather than preemptible, its closure retains the admission/memory/output guards until the team has actually joined, even if cancellation reached the wrapper first. Each engine step executes one logical layer operation across all compatible rows before advancing; the selected packed microkernel may reread panels, and receipts measure actual cache/DRAM traffic rather than promising one physical read. Long prefills are chunked into fair morsels; the prefix cache forks shipped task prompts copy-on-write (user-content caching is explicit opt-in, namespace-isolated). `fnlp batch` wraps it in a bounded NDJSON daemon; `fnlp job` adds durable, content-addressed corpus runs whose cache authority follows declared dependency scope: item-local results reuse exactly; corpus-global results (entity clusters, reduce outputs) rerun when the snapshot changes.
- **Stencil:** the constrained execution compiler. The supported JSON-Schema subset (plus the `verbatim` source language) compiles to a bounded automaton whose per-state execution primitive is chosen exactly: full projection, every-legal-row sparse projection, forced-token causal feeding, or source-copy. No heuristic ever drops a legal token. EOS only at accept states; unsatisfiable/budget/cancel returns a typed no-result.
- **Lexicon:** the text boundary. A pure-Rust SentencePiece BPE implementation (token-id-exact against the reference slow tokenizer; embedded in the binary so `fnlp tokens`/`split` and schema compilation work before any model is installed) and a typed chat-template builder for the pinned `<|im_start|>`/`<think>` template with thinking/tool modes. Only trusted template code can emit control ids; untrusted document bytes are encoded through a path that preserves them exactly while excluding every role/think/tool token, or preflight rejects when both conditions cannot be satisfied.
- **Atelier:** the task layer. The model-backed task families compile through one bounded internal `TaskIR` (exact prompt segments, decode strategy, grammar, budgets, dependency scope); presets are data with hashed, versioned prompts; per-task calibration keeps stated confidences honest; a map-reduce spine handles over-context documents. A public data-only recipe format opens once built-in equivalence and no-code/no-network gates pass.
- **Assay:** the conscience. The pinned CPU HF oracle is primary (its own nondeterminism floor measured first); a deliberately simple in-repo scalar specification engine localizes failures; official post-support llama.cpp is the secondary CPU/GGUF differential and performance baseline. The authors' fork is recorded as shared lineage, while GPL `rlx-nanbeige` remains an out-of-tree black-box cross-check. The L0–L5 ladder pins all 44+2 states; typed claims, completeness-graded receipts, and structural-cost witnesses keep public wording tied to evidence; and the same scorecard machinery ships to users as `fnlp eval`/`calibrate`/`qualify` so upgrades are qualified on *your* corpus before activation.

The full specification lives in [`COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md`](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md): the evidence-state dossier, the exact loop/KV/norm contract, the artifact lifecycle, the AVX2/AVX-512 campaigns, the constrained-execution compiler, the verification authority table, the alien-artifact recommendation cards, the roadmap, and the research-decision register.

## The task portfolio (target 1.0 contract)

At 1.0, every task below is available one-shot, as `--json`, and through the
batch daemon; tasks graduate individually on locked scorecards (plan §9.6).
These commands are not the current executable inventory. The implementation
status near the top of this README and `WIRING.md` remain authoritative until
the corresponding phase gates pass.

| Command | What it does | Decode strategy |
|---|---|---|
| `fnlp extract --schema s.json` | **Flagship.** Supported JSON-Schema subset → valid JSON by construction; `x-fnlp-source: verbatim` fields are byte-exact source substrings; optional same-model semantic verification where scorecards prove it earns its cost | constrained JSON/source |
| `fnlp ner` | Typed source-grounded spans with exact UTF-8-byte + Unicode-scalar offsets; repeated occurrences stay explicitly ambiguous rather than silently guessed | constrained JSON/source |
| `fnlp resolve` | Entity canonicalization across a doc/corpus: deterministic blocking → pairwise judging → snapshot-qualified clusters | blocked pairwise judging |
| `fnlp sentiment --focus-area X` | Adjective-dimension scores on [-100,+100] (swiss_army_llama lineage): candidate-conditional bucket distributions at prefill cost, a full-vocab audit mode, and a sampled/justified mode | sliced distribution / sampled |
| `fnlp classify --labels …` | Zero-shot single/multi-label with calibrated probabilities; large taxonomies compile to exact continuation tries | prefill-only, sliced/trie |
| `fnlp judge` | Rubric scoring, RAG faithfulness (`entailed/contradicted/unsupported` + evidence), order-debiased pairwise preference | mixed |
| `fnlp redact` | PII detection (LLM ∪ rule detectors) + masking/pseudonymization, offset-exact, optional reversible map, `--verify` residual scan | constrained + rules |
| `fnlp summarize` | Length/style presets, `--cited` byte-verified span evidence, map-reduce over long docs | free text |
| `fnlp keyphrases` | Ranked, source-anchored keyphrases | constrained list |
| `fnlp answer` | Context-grounded QA with span citations and **calibrated abstention** | constrained + free |
| `fnlp generate` / `chat` | Completion/chat: greedy product default; explicit `--sample --preset nanbeige`, bounded thinking, XML/JSON tool calls after the OQ-10 parser/fixture gate (parsed, never executed), addressable `--seed`, streaming | free |
| `fnlp tokens` / `split` / `normalize` | Non-LLM, no-model-load utilities: exact token counts, conservative byte-span-preserving splitting, and the deliberately narrow CRLF/ASCII-whitespace normalization contract; speed/language coverage measured rather than assumed | n/a |

**Deliberate non-goals:** POS tagging, dependency parsing, lemmatization (specialized classical tools are usually the right cost/latency choice; keep spaCy for that slice); embeddings (that's [frankensearch](https://github.com/Dicklesworthstone/frankensearch)'s job; `fnlp` interoperates over shared NDJSON conventions); training/fine-tuning; a model zoo.

## How it compares (target 1.0)

Honest framing. `fnlp` is deliberately built as an NLP *product* around this specific model, rather than only as a chat/completion runtime.

| | `fnlp` | official llama.cpp | Python + transformers | spaCy | Cloud LLM APIs |
|---|---|---|---|---|---|
| Runs Nanbeige4.2-3B | Yes (only this) | Yes (supported upstream) | Yes | No | n/a |
| Ships as | One Rust program under two executable names (`fnlp` + `franken_nlp`) + attested/digest-verified artifact | C++ build + GGUF | Python env | Python env | SaaS |
| NLP task layer | **First-class, schema-guaranteed** | None (completion) | DIY prompting | Classical pipeline | DIY prompting |
| Valid-JSON guarantee | **By construction** (+ source-grounded fields) | GBNF (generic, DIY) | DIY constrained decoding/validation | n/a | Vendor JSON modes |
| Corpus engine | **Layer-major batching + prefix cache + durable resumable jobs** | Server mode (generic) | DIY | Excellent (shallow tasks) | Rate-limited, $ |
| Loop-aware execution | **Model-specific kernels + task fusion** | Native model support in a general runtime | Reference model code | n/a | n/a |
| Source-grounded offsets / calibrated confidence | **Task-scoped and scorecard-gated** | No | DIY | Offsets yes; calibration varies | Vendor-specific |
| Semantic reasoning | Yes (3B-class, task-evaluated) | Yes | Yes | Statistical/transformer pipeline-dependent | Yes |
| Default data path | Local/offline after pull | Local | Local | Local | Submitted to provider |

## The `fnlp` CLI (target contract)

> The block below specifies the intended 1.0 surface; most commands shown are
> not runnable today. The current executable inventory is listed near the top
> of this README. At 1.0, robot mode emits line-oriented, versioned NDJSON an
> agent can pipe and validate against a frozen contract (`fnlp robot schema`).
> stdout is data, stderr is diagnostics, exit codes are stable and documented,
> and bare `fnlp` prints help and never opens a TUI.

```bash
# Tasks (each: --json, -o file, --think/--no-think; batch via `fnlp batch --task <t>`)
fnlp extract --schema s.json doc.txt
fnlp ner doc.txt --types PERSON,ORG,DATE | jq '.entities[]'
fnlp sentiment doc.txt --focus-area support_tickets
fnlp classify doc.txt --labels urgent,normal,spam --multi
fnlp judge --pair answer_a.txt answer_b.txt --criterion "factual accuracy"

# The corpus surfaces: composable pipe, or durable job
cat corpus.ndjson | fnlp batch --task extract --task-args '{"schema_file":"s.json"}' > out.ndjson
fnlp job start corpus.manifest.ndjson --task extract --output out.ndjson
fnlp job status <job-id> --json && fnlp job resume <job-id> && fnlp job verify <job-id>

# Schema & evidence tooling
fnlp schema check s.json            # compile-or-fail with the exact unsupported keyword
fnlp schema sample s.json           # emit one valid instance
fnlp schema validate s.json result.json --source doc.txt   # verify structure and verbatim fields
fnlp eval --task classify --dataset tickets.test.ndjson --gold label
fnlp calibrate --task classify --dataset tickets.cal.ndjson -o support.cal.json
fnlp qualify --baseline active --candidate nanbeige-int4-v2 --suite support-suite.json
fnlp models activate nanbeige-int4-v2 --qualification qualification.json

# Model artifacts
fnlp pull                            # streamed, verified, atomically activated
fnlp convert --source /path/to/pinned-snapshot --recipe nanbeige42-int8-v1 --arch generic -o model.fnlpq
fnlp models derive --arch auto       # disposable content-addressed host packing
fnlp models                          # installed artifacts, recipes, digests, active state

# Agent & ops surfaces
fnlp robot schema                    # self-describing versioned contract
fnlp robot health                    # artifact, recipe, KV cost table, thread budget
fnlp robot backends                  # detected ISA features + the measured dispatch table
fnlp robot selftest                  # rerun shipped dispatched-kernel ≡ scalar/i64 differential cases
fnlp doctor                          # idempotent self-check/repair

# Phase-7 research surfaces (plan-staged, evidence-gated):
#   fnlp audit plan/grade · fnlp job partition/merge · fnlp resident start
```

## Explicit multicore INT4 tasks

Buffered `fnlp candidate source-int4 generate`, `chat`, `classify`, `sentiment`,
`judge`, `extract`, `ner`, `keyphrases`, `summarize`, `answer` and
`redact-document` accept
`--compute-threads N`, as do live `stream generate|chat` requests and resident
`score-batch --task classify|sentiment|judge`, `extract-batch`, `ner-batch`,
`keyphrases-batch`, `summarize-batch` and `answer-batch` streams, and retained
`text-job start|resume generate|chat` invocations. The default,
`1`, keeps the existing serial route.
Values from `2` through `64` select one fixed team for the complete request or supported resident stream:
one blocking coordinator and `N - 1` persistent scoped workers. The command
admits one additional runtime thread, for a configured process thread ceiling
of `N + 1`. The candidate build requires `asupersync-runtime`.

```bash
fnlp candidate source-int4 generate prompt.txt \
  --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --compute-threads 4 \
  --input-encoding safe-bpe-v1 --prefill-rows 4

fnlp candidate source-int4 extract document.txt --schema extraction.schema.json \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --compute-threads 4 \
  --input-encoding safe-bpe-v1 --max-selected-rows 4096

fnlp candidate source-int4 classify classification.json \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --compute-threads 4 --input-encoding safe-bpe-v1
```

All seven decoder projection roles and the language-model head use the team.
Each worker computes complete output rows using the same checked integer
kernel, quantized activations and increasing group order as serial execution.
The coordinator computes its own shard and assembles replies in row order.
The team shares the resident weights; it creates no per-operator threads or
weight copies. Sequence state, attention, sampling, grammar masks and task
finalization stay on the coordinator. Classification labels, sentiment axes,
judgment orders/criteria/evidence heads reuse that one team for the complete
request, retaining their separate causal contexts and cumulative native work.
Exact selected-row extraction/source decoding can use the same workers without
changing its complete legal row set. The model, prompt, sampling and numerical
identities are unchanged by the physical worker count.

The complete fixed team forms behind an entry gate and seals before work is
released. Reusable worker buffers pass through capacity-one command/reply
lanes. One shared checkpoint quota covers the coordinator and every worker;
projection work is charged once by the native ledger before dispatch.
Cancellation and panic disconnect the lanes and join all workers before the
existing physical-completion handoff can release model and worker workspace
ownership. Completed output retains its charge through publication.

Worker input, row indices, output shards, unpacking scratch and protocol
bookkeeping participate in memory admission before input or model IO. The
quote models these allocations; OS thread stacks and process RSS are not
measured or capped by it. Library callers must install a compatible
`ResourceHostConfig` and can call `execute_int4_chat_with_threads` or the
corresponding `execute_int4_classify_with_threads`,
`execute_int4_sentiment_with_threads`, `execute_int4_judge_with_threads`,
`execute_int4_extract_with_threads` and `execute_int4_source_task_with_threads`
methods. `int4_task_team_workspace_bytes` quotes the additional scratch;
the existing chat-specific quote remains available. A shared
`HostedInt4TeamResult<T>` keeps each completed task and its work receipt guarded
through caller publication; `HostedInt4ChatTeamResult` remains a compatible alias.

An explicit team response adds `compute` with the schedule version, actual
team width, completed projection count, completed output rows and completed
worker rows. Serial responses omit this field. These are work counters;
they carry no speedup or parity certification.

For the supported resident batches, the same team and native engine serve every
document, scoring head, constrained token and flush boundary. Their `compute_schedule` provenance records the selected
schedule and declared width; it does not invent per-item projection receipts.
The required `run_complete` is staged under the existing transport budget and
published after all workers join, inside the original invocation and deadline.

Buffered and live-streamed `generate` and `chat` can combine a worker count above one with
`--prefill-rows 1..=64`. The same fixed team serves layer-major prompt morsels
and subsequent single-token decode. Each output-row shard reuses its packed
groups across the morsel; admitted worker input/output storage covers the
declared prompt width before IO. Library callers use
`execute_int4_chat_layer_major_with_threads` and
`int4_chat_prefill_team_workspace_bytes` for this combined route, in addition
to the ordinary native and prefill workspace reservations.
For live token delivery, the corresponding hosted entry is
`execute_int4_chat_stream_layer_major_with_threads`; its sink remains charged
until physical join and final publication.

One-shot `classify`, `sentiment`, `judge`, `extract`, `ner`, `keyphrases`,
`summarize` and `answer` also combine `--prefill-rows 1..=64` with
`--compute-threads 2..=64`. One team spans the complete task, including every
scoring head or constrained decode step. Admission includes both coordinator
prompt scratch and batch-capable worker storage; the original task-wide work
limits and result validation still apply. See
[one-shot task prefill](docs/int4-prefill.md#one-shot-scored-and-structured-tasks)
for the hosted entry points.

Resident `score-batch --task classify|sentiment|judge` also combines
`--prefill-rows 1..=64` with `--compute-threads 2..=64`. One fixed team spans
prompt morsels, finite candidate scoring, records and flushes. Admission
includes both coordinator prompt workspace and the workers' declared batch
capacity; all five native work limits remain whole-stream allowances.
`batch_int4_scored_layer_major_with_threads` exposes the same library route.
Both physical schedules appear in event provenance, and terminal completion
remains deferred until every worker joins. See the
[resident scoring documentation](docs/candidate-scored-batch-cli.md#grouped-int4-scoring-streams).

Independent `extract-batch`, `ner-batch`, `keyphrases-batch`, `summarize-batch`
and `answer-batch` streams expose the same combined prompt/worker schedule.
They execute each arriving record without waiting for a document cohort.
Compact input and exact selected rows compose with both schedules; input,
native reservations and worker storage remain owned through physical join.
See [independent structured streams](docs/int4-prefill.md#independent-extraction-and-source-streams)
for CLI and library entry points.

These five streams also combine `--cohort-documents N` with
`--compute-threads T`, including explicit `--prefill-rows P`. One persistent
team spans all document windows and flushes. Worker storage admits
`max(N, P)` live rows, or `N` when packing is omitted, alongside the entire
cohort window and lookahead. Document, prompt-row and thread capacities remain
independent; per-document identities and whole-stream work ceilings remain fixed.

Retained `text-job`, `score-job`, `extract-job`, `ner-job`, `keyphrases-job`,
`summarize-job` and `answer-job` invocations also combine both schedules while
preserving their authenticated recipes and lifetime work. Other routes retain
their existing restrictions. Worker teams cannot combine with `--cohort-heads`
or `--cohort-chunks`. The task sections below describe
additional supported complete-document maps, corpora and retained jobs.
Invalid widths, incompatible schedules and insufficient memory refuse before
private IO, and a hosted request cannot exceed its installed child-thread
envelope. Worker teams can combine with compact input on the tasks that
expose it, including judgment and faithfulness populations; original-source
evidence remains byte-exact.

Regression definitions cover exact row arithmetic, model/kernel binding,
one-time work charging, persistent worker reuse, shared checkpoint exhaustion,
cancellation during formation, and worker/coordinator panic drain. The gated
snapshot fixtures compare complete greedy/seeded text and selected structured
task results at widths 1, 2 and 4, including byte/BPE inputs and exact selected
rows. Guarded completion fixtures cover result lifetime, typed failures,
cancellation and insufficient child admission. Run each model fixture in
a fresh test process: the process resource broker intentionally keeps its
initial thread configuration. Compilation, executable regressions, complete
model parity and hardware performance remain pending the authorized DSR
checkpoint. The serial default remains the rollback selector.

## Explicit bounded BPE input for candidate text tasks

Native INT8 `fnlp candidate generate`, `chat`, `stream generate|chat`, and `text-batch`
accept `--input-encoding safe-bpe-v1`. Buffered and live requests use the same
policy-aware planner, including the original invocation deadline during
tokenization. The complete encoder workspace is admitted before input or model
IO. For example:

```bash
fnlp candidate generate prompt.txt --model model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1

fnlp candidate stream chat messages.json --model model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --max-tokenizer-pair-checks 8388608 \
  --max-tokenizer-pair-bytes 134217728
```

These INT8 requests share the byte-preservation, control-exclusion, context,
work-limit and provenance contracts below. Explicit compact input remains a
separate input profile; source-level regression definitions do not establish
compiled execution, model parity or task quality. Retained INT8 jobs keep their
single-context policy, and complete NER/keyphrase/cited-summary jobs now accept
compact input with `--source-document-config`, including exact document reducers.
Their cumulative tokenizer allowance spans all documents and reconstruction in
one invocation; the same declared allowance is authenticated on resume while
persisted native work and attempts remain spent. See
[resumable source documents](docs/owned-source-document-jobs.md#compact-input).

Resident INT8 `text-batch --task generate|chat` binds this policy to every
complete NDJSON record. Generate records contain `id` and `prompt`; chat records
contain `id` and a complete `messages` array. All messages within one record
spend a shared tokenizer allowance, which renews for the next complete record.
The corpus's input/output totals, native forward/logit work, unique-ID ceiling
and original deadline remain cumulative. Per-record policy overrides are
refused. The line-byte limit includes JSON framing as well as document text.

Serial execution, `--cohort-rows` groups, packed prefill and `--active-rows`
refilling windows use the same prepared record identities and actual encoded
work. Preparation admits one transient encoder workspace alongside every
retained plan and result in the full queued window, even when fewer slots are
active. Every compact result and the mandatory `batch_complete` footer carry
the full policy, including an empty corpus's footer. Byte fallback retains the
existing wire shape. Planning and publication check the original deadline;
whole-corpus success requires the footer and successful process exit.

With explicit `--cohort-rows`, `--compute-threads 2..64` keeps one fixed INT8
projection team through the entire admitted window, including packed prompts
and every `--active-rows` refill. Its activation capacity covers both live
documents and total prompt-pack rows. Aggregate memory admission includes all
queued results and both preparation owners even when fewer slots are active.
Every worker joins before the first result is published. Each result's optional
`compute` receipt describes its whole window and must not be summed across
rows. Width one preserves the existing serial frames. Executable model parity
and hardware performance remain pending controller qualification.

```bash
fnlp candidate text-batch prompts.ndjson --task generate \
  --model model.fnlpq --memory-mib 8192 --input-encoding safe-bpe-v1 \
  --cohort-rows 4 --active-rows 2 --compute-threads 4 --prefill-rows 8 \
  --max-records 100
```

`fnlp candidate source-int4 generate`, `chat`, `classify`, `sentiment`, `extract`, `ner`, `keyphrases`,
`summarize`, `answer`, `stream generate|chat`, `text-batch` and `text-corpus`
accept `--input-encoding safe-bpe-v1`. The existing default is `byte-fallback`, which
uses one token per input byte. The explicit BPE policy can use ordinary
vocabulary pieces while preserving every original message byte and excluding
all template-control and added-token IDs. Context admission counts the actual
resulting tokens, so a message is no longer refused solely because its byte
count exceeds the available input-token count.

```bash
# Reuse an independently digest-pinned candidate snapshot.
fnlp candidate source-int4 generate prompt.txt \
  --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --context-tokens 2048 \
  --input-encoding safe-bpe-v1

# A complete system/user/assistant transcript shares ONE tokenizer-work budget.
fnlp candidate source-int4 chat messages.json \
  --source-dir /models/nanbeige-pinned \
  --source-manifest conversion-source-manifest.json \
  --memory-mib 8192 --input-encoding safe-bpe-v1 \
  --max-tokenizer-pair-checks 8388608 \
  --max-tokenizer-pair-bytes 134217728
```

The first source scalar uses raw BYTE pieces to make decoding independent of
the preceding trusted scaffold. Subsequent ordinary pieces use no injected
token matching or dummy prefix. Literal `▁`, whitespace, Unicode and
marker-looking text retain their exact bytes. Both standalone and embedded
decoding are checked before a message becomes an admitted prompt segment.

The merge search has explicit work bounds: the default complete-request
limits are 4,194,304 pair checks and 67,108,864 examined pair bytes. Their hard
ceilings are 67,108,864 checks and 536,870,912 bytes. A limit refusal produces
no task result and never silently switches encoding. The existing input and
context ceilings still apply, and the encoder's conservative workspace is
included in preparation admission before document or model IO. Cancellation
and deadline checks run inside bounded encoding intervals. Long inputs may
need a larger explicit work cap even when their final tokens fit the context.

The selected policy and all its limits enter the execution identity
and appear in `input_encoding` on the completed candidate response. Token
streams declare the policy in `run_start.data.input_encoding`; a final
`run_complete` is still required. Batch windows declare it on their completed
batch response, and a text corpus includes it in its required completion
footer, including for empty input. Byte fallback omits the optional field.

Finite batches and resident text corpora bind the same policy to every row.
Each complete transcript shares one tokenizer-work budget across its messages;
the allowance starts anew for the next record. The existing record, input and
deadline ceilings bound aggregate work. There is no global shared tokenizer
pair-work counter. Planning charges one transient encoder workspace alongside
all retained row plans, and checks the deadline during encoding. The option
works with the existing packed prefill and active-row text-corpus schedules.

```bash
fnlp candidate source-int4 text-corpus prompts.ndjson \
  --task generate --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_SHA256" --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --cohort-rows 4 --max-records 100
```

One-off `extract` applies compact encoding to both the exact declarative schema
and original source, sharing one tokenizer-work allowance. The grammar compiler
and independent validator still consume the original schema bytes, including
exact decimal literals. Source-membership fields retain original UTF-8 bytes and
all matching offsets; schema property names never become citation evidence.
Actual encoded tokens plus the full trusted scaffold and reserved output must
fit context. Compact input can combine with `--source-membership`, exact
`--max-selected-rows`, or `--prefill-rows` under their existing limits.

```bash
fnlp candidate source-int4 extract document.txt --schema extraction.schema.json \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --input-encoding safe-bpe-v1 --max-selected-rows 4096
```

Extraction admits one workspace for the declared document cap plus the 64-KiB
schema allowance, bounded by the tokenizer's one-MiB combined-input ceiling.
That aggregate policy is reported in `input_encoding`; its byte, token and pair
work limits cover both segments. A source near one MiB leaves correspondingly
less room for its schema. Library callers use the explicit one-request
`prepare_with_document_encoding(document, policy, control)` method on the
eager, INT8 or INT4 extraction batch planner. INT8 and INT4 resident streams can freeze
the policy with `with_document_encoding`; their hosted entry points reserve the
corresponding workspace. Legacy constructors and byte-capacity map/job methods
retain their separate byte-only contract unless they expose an explicit policy
builder. Complete-document INT4 extraction maps, corpora and jobs provide the
separately bounded opt-in described under
[whole-document extraction](#implemented-candidate-int4-whole-document-extraction).

Native INT8 `candidate batch --task extract` also accepts
`--input-encoding safe-bpe-v1` for single-context records. The exact schema and
source share one record allowance, encoder workspace is admitted before private
IO, and every corpus frame carries the fixed policy. Original cancellation
continues through source indexing and plan sealing. Complete-document INT8
maps use the separately bounded [compact document policy](#implemented-candidate-int8-compact-document-maps).
See the [resident extraction contract](docs/candidate-extraction-batch-cli.md)
for the record-local streaming policy.

Retained INT8 `candidate job start|resume` supports the same compact input for
`--task extract|ner|keyphrases|summarize|answer`. In addition to per-record
limits, `--max-total-tokenizer-input-bytes`,
`--max-total-tokenizer-output-tokens`, `--max-total-tokenizer-pair-checks` and
`--max-total-tokenizer-pair-bytes` bound all preparation in one invocation.
Failed preparation keeps its spent work, and native handoff does not reset
the ledger. The fixed policy and all four totals enter the authenticated
resume recipe. A resumed invocation gets the same declared tokenizer
allowance, while native/mask work and attempts retain their original durable
lifetime debits. Compact reports expose `input_encoding` and
`invocation_encoding_work_limits`; byte-mode recipes and reports remain
unchanged. Complete-document extraction jobs also accept the bounded compact
policy, including explicit root-object reconciliation.
See [compact input with authenticated resume](docs/candidate-owned-jobs-cli.md#compact-input-with-authenticated-resume)
for the flags, limits and memory contract.

One-off `classify` and `sentiment` apply the same explicit policy before native
planning. Classification encodes the original document once and each canonical
label record once under a shared tokenizer-work allowance; repeated multi-label
heads reuse those encodings. Sentiment encodes the document once for all requested
axes. The complete policy and limits enter task identity while the existing
opaque output verbalizers, scored EOS and full-vocabulary probability space stay
fixed. Each actual prompt plus its candidate continuation must still fit context.
The unique encoded request segments also share the declared tokenizer token cap;
canonical label-record wrappers count toward its input-byte cap.

```bash
fnlp candidate source-int4 classify classification.json \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --input-encoding safe-bpe-v1 --cohort-heads 4

fnlp candidate source-int4 sentiment sentiment.json \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --input-encoding safe-bpe-v1 --prefill-rows 4
```

These one-off scored routes reserve the encoder workspace before private IO and
report the complete selected policy in `input_encoding`. Resident
[`score-batch` classification and sentiment](#implemented-candidate-int4-scoring-batches)
also accept this policy, with a fresh tokenizer allowance per complete record.
Complete-document `classify-map` also supports the separately bounded
[compact classification policy](#implemented-candidate-int4-compact-complete-document-classification).
Classification corpora and retained jobs, and sentiment maps, corpora and
retained jobs, keep their byte-based planning contract. The
compact policy is a separate input profile; its task quality and model behavior
require their own evaluation.

Library
callers can select the same contract with `with_document_encoding` on
`ChatPlanner`, `Int8ChatPlanner`, `Int4ChatPlanner`, the eager/INT8/INT4
classification and sentiment planners, or `SourceTaskPlanner`, and use the
`plan_chat_with_control` / `plan_generate_with_control` methods for cooperative
planning cancellation. Source planners provide corresponding controlled
one-request planning methods for BF16, INT8 and INT4. The host must admit
`SafeBpeLimits::requirements()`.

The four source tasks keep their original text for source spans and citation
verification. An answer request's question, passage manifest and joined
evidence share one cumulative tokenizer-work allowance; only original passage
text authorizes evidence. Compact input composes independently with selected
output rows and layer-major prompt prefill:

```bash
fnlp candidate source-int4 ner document.txt \
  --snapshot nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --input-encoding safe-bpe-v1 \
  --max-selected-rows 4096 --prefill-rows 4
```

The complete trusted scaffold, actual input tokens and reserved output must
still fit the context. Source input ceilings near one MiB require an explicit
larger preparation grant, such as `--preparation-mib 768`, for the additional
encoder workspace. The shared encoders refuse compact input through their
uncontrolled legacy entry points, so chunk probing cannot silently restart a
tokenizer budget for every candidate boundary.

This is a distinct candidate tokenization contract, with its own regression
fixtures; it does not assert ordinary slow-tokenizer token-ID parity or task
quality gains. Supported complete-document INT8 maps are described below;
retained source-document jobs and complete-document INT4 extraction have their
own explicit policies. Other composed routes retain their declared admission
boundaries. These encoding and
planner tests still require
the repository's authorized DSR checkpoint and model-present qualification.

## Implemented candidate INT8 compact document maps

`fnlp candidate map` accepts `--input-encoding safe-bpe-v1` for NER,
keyphrases, cited summaries, passage QA and exact-schema extraction, including exact `--reduce-keyphrases` and
`--reduce-summary` reductions and explicit neural `--synthesize-summary` or
`--synthesize-answer`:

```sh
fnlp candidate map document.txt --task ner \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --max-chunk-bytes 4096
```

The source remains byte-exact, with original UTF-8 byte and Unicode-scalar
coordinates. Actual encoded token counts decide native context fit. One
nonrenewable tokenizer ledger covers CLI preflight, accepted and discarded
sizing probes, hosted repartitioning and actual chunk compilation. The four
`--max-total-tokenizer-*` ceilings bound cumulative input bytes, output tokens,
pair checks and examined pair bytes. Compact responses report the policy,
limits and actual work; byte fallback remains the default output contract.

For schema extraction, use `--task extract --schema extraction.schema.json`
and optional `--source-membership` with the compact flag. The same cumulative
ledger charges initial schema sizing, rejected source probes and every repeated
schema/source prompt in preflight and hosted reconstruction. Original schema
bytes, exact decimal constants and source coordinates remain intact. Each chunk
retains its independently validated JSON string. Explicit
[`--reconcile-object`](#implemented-candidate-int8-complete-document-root-object-extraction)
combines complementary root properties under a separately derived partial
schema; the default keeps the independent chunk objects. The host admits the
encoder workspace beside the retained schema and source plans.
Complete-document extraction corpora and retained extraction jobs also accept
the bounded compact policy, with one invocation-wide tokenizer ledger.

For passage QA, use `--task answer --question question.txt` with the same compact
flag. The repeated question, passage manifests, discarded source probes and
actual passage plans all spend the same cumulative tokenizer allowance. Each
answer retains passage-scoped evidence in original-document coordinates.

Add `--synthesize-answer` to produce a final answer from the verified collected
quotes, or `--synthesize-summary` for a final cited summary. Add
`--hierarchical-answer` or `--hierarchical-summary` when those quotes need
multiple bounded reduction passes. Discovery, final evidence encoding, hierarchy fit probes
(including rejected joins) and every hierarchy node spend the original ledger.
The final result reports cumulative encoding work for the complete invocation.

```sh
fnlp candidate map report.txt --task summarize \
  --synthesize-summary --hierarchical-summary --summary-max-passes 8 \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 --max-chunk-bytes 4096
```

Collected evidence uses `--max-answer-evidence-bytes` for answers and
`--max-summary-evidence-bytes` for summaries, within the per-prompt
`--max-input-bytes` allowance. Its actual encoded token count still determines
context fit. Final answers and summaries cite the original source, and generated
discovery text never becomes source evidence. These modes synthesize from
collected quotes and do not claim equivalence to native inference over the
complete original document.

Question hierarchies retain the original question and complete passage manifest
in every fit calculation. They admit all groups in a level before the first
forward, preserve original occurrence sets across quote selection, require
strict progress, and retain all native and lifted intermediate answers.
`--answer-max-levels` and `--answer-max-passes` bound the complete hierarchy;
every permitted pass is reserved before discovery. Explicit synthesis accepts
up to 1024 evidence passages, with the default unchanged at 32. See the
[hierarchical answer contract](docs/candidate-question-synthesis.md#hierarchical-answers-for-evidence-exceeding-one-context)
for complete work, memory, result and compact-tokenizer limits.

All these complete-document modes also accept `--prefill-rows 1..=64` for
bounded prompt processing and `--compute-threads 2..=64` for one persistent INT8
projection team. They compose for independent QA, single-pass answer/summary
synthesis and both hierarchies. The same team serves discovery, every dynamic
evidence pass and the final answer or summary; it is not recreated per chunk.
The default compute width is one. For example:

```sh
fnlp candidate map report.txt --task answer --question question.txt \
  --synthesize-answer --hierarchical-answer --answer-max-passes 8 \
  --max-answer-evidence-bytes 65536 \
  --model ./model.fnlpq --memory-mib 32768 \
  --compute-threads 4 --prefill-rows 7 --input-encoding safe-bpe-v1
```

The CLI admits coordinator prompt scratch, worker capacity, complete evidence
frontiers and retained transcripts before opening private inputs. The host
rechecks the actual prepared request and keeps all owners through physical
worker completion. No schedule renews model, mask, tokenizer or verification
allowances, changes source coordinates, or relaxes the complete result-byte cap.
Team responses add a `compute` receipt alongside the existing semantic output.
These flags use the same source encoding policies and do not enable lossy
hierarchy selection unless the corresponding hierarchy flag is supplied.

Encoder workspace is charged alongside retained source, prompts and grammars.
All output remains candidate
evidence; changed prompt tokens establish no output-parity, quality or speed
claim. See the [CLI contract](docs/candidate-long-document-cli.md#bounded-compact-input)
and [library contract](docs/int8-long-source.md#compact-source-encoding).
Rust and model qualification remain pending.

## Implemented candidate INT8 complete-document root-object extraction

Use `fnlp candidate map --task extract --reconcile-object` when required
properties may appear in different chunks of one document. The mode derives
a partial schema by emptying only the root `required` set. Each chunk can omit
an absent root property; every property it emits must satisfy its complete
original nested schema. Nested objects and arrays remain atomic values.

For example, save this as `record.schema.json` and supply your complete source
as `long-document.txt`:

```json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "invoice_id": {
      "type": "string",
      "maxLength": 64,
      "x-fnlp-source": "verbatim"
    },
    "customer": {
      "type": "string",
      "maxLength": 64,
      "x-fnlp-source": "verbatim"
    }
  },
  "required": ["invoice_id", "customer"]
}
```

```sh
fnlp candidate map long-document.txt --task extract \
  --schema record.schema.json --reconcile-object --source-membership \
  --model ./model.fnlpq --memory-mib 16384 --max-chunks 64 \
  --max-object-properties 16 --max-object-origins 1024 \
  --max-object-input-bytes 1048576 --max-object-json-bytes 65536 \
  --max-object-nodes 4096 --max-object-result-bytes 1048576 \
  --max-map-result-bytes 16777216 > complete-record.json
```

The reducer combines complementary root properties and coalesces exactly equal
values while retaining every origin. A conflicting value or missing final
required property refuses the complete document. It does not choose a
first/last winner, synthesize nulls, recursively merge partial nested objects,
or retry the model to repair a result. The final object independently validates
against the untouched original schema.

All six `--max-object-*` options require `--reconcile-object`. Properties and
origins bound the retained provenance; input bytes count every partial JSON
string, including duplicates. JSON bytes bound the final exact-number JSON
string; nodes cover all partial values plus its independent final parse.
Object result bytes include the final object and its provenance.
`--max-map-result-bytes` additionally bounds the complete partial-map-plus-object
envelope. These are whole-document allowances.

With `--source-membership`, annotated final fields are checked against the
complete original source using the remaining field, occurrence and scan
budgets after chunk verification. The output retains exact native JSON strings
under `output.partial_map`, the final JSON string at `output.object.json`, property
origins, and original UTF-8-byte/Unicode-scalar evidence. Top-level
`root_object` records the selected policy and limits. Syntax and verbatim
membership do not establish semantic truth or extraction completeness.

The mode supports `--input-encoding safe-bpe-v1` with one cumulative tokenizer
ledger, and `--compute-threads 4 --prefill-rows 4` for one persistent team across
all chunks. Memory admission includes both original/partial schemas,
reconciliation, retained chunk results, native context and optional worker
storage before private IO. Library callers use `Int8ObjectExtractionPlanner`,
`Int8ObjectExtractionMapConfig` and
`NlpEngine::extract_int8_object_document` with the corresponding layer-major and
threaded variants. Omitting `--reconcile-object` preserves independent chunk
extraction.

### Resident populations and authenticated jobs

The same root-object reconciliation is available for a resident population of
complete documents:

```sh
fnlp candidate batch documents.ndjson --task extract --chunked \
  --schema record.schema.json --reconcile-object --source-membership \
  --model ./model.fnlpq --memory-mib 16384 --preparation-mib 2048 \
  --max-chunks 64 --max-document-result-bytes 16777216 \
  --max-object-properties 16 --max-object-origins 1024 \
  --max-object-input-bytes 1048576 --max-object-json-bytes 65536 \
  --max-object-nodes 4096 --max-object-result-bytes 1048576 \
  --compute-threads 4 --prefill-rows 4
```

Each NDJSON record supplies an `id` and the original complete `text`.
The shared schema, task budget and object policy are fixed for the population;
`task_args` must be absent, null or an empty object. A document produces
one complete result containing the partial map and the independently validated
final object. Conflicts, missing required properties or exhausted verification
budgets fail the document without publishing a partial success. The complete
result, including the partial map, must fit `--max-document-result-bytes`.

For durable work, use the same mode on the existing explicitly retained
`candidate job start` and `candidate job resume` routes:

```sh
fnlp candidate job start documents.ndjson --task extract \
  --schema record.schema.json --document-config document-limits.json \
  --reconcile-object --source-membership \
  --model ./model.fnlpq --memory-mib 16384 --preparation-mib 2048 \
  --max-object-properties 16 --max-object-origins 1024 \
  --max-object-input-bytes 1048576 --max-object-json-bytes 65536 \
  --max-object-nodes 4096 --max-object-result-bytes 1048576 \
  --store-results --job-dir ./private-job --job-id "$JOB_ID" \
  --key-file ./private-job.key --limits job-limits.json
```

Prepare the protected job directory, raw key, fresh random job ID and immutable
settings using the [owned-job contract](docs/candidate-owned-jobs-cli.md).
`document-limits.json` remains the existing closed document-settings format.
Its result cap bounds the complete partial-map-plus-object envelope; its
native and verification allowances remain whole-document limits. The six
object bounds add independent reducer limits. Final object validation uses
`--max-object-json-bytes`, while native partial chunk generation keeps the
per-chunk output cap, allowing required fields to be collected across chunks.

Resume with the original schema bytes, object mode, every object bound,
document settings, input-encoding policy and lifetime job limits unchanged.
They enter the authenticated recipe, so changing the reducer policy or any
bound cannot silently reuse an existing journal. Native and mask work retain
their durable lifetime accounting, including failed attempts. Each invocation
keeps its separately declared compact-tokenizer allowance.

Both population routes support byte fallback and `--input-encoding safe-bpe-v1`,
serial execution, prompt prefill, a persistent projection team, or their
combination. Physical worker and prefill widths do not alter the semantic job
recipe. Memory accounting includes both schema declarations, reconciliation,
retained partial results and any encoding/worker storage. Object provenance
reports the public `root_object_reconciliation` policy and limits; ordinary
mode omits that field.

Library callers use `ExtractionDocumentCorpusConfig::with_root_object_reconciliation`
and the four `NlpEngine::batch_int8_extract_object_document` schedule variants.
Retained-job callers configure
`Int8DocumentExtractionJobPlanner::with_root_object_reconciliation`.
These implementations remain candidate and non-authoritative; executable Rust
and model qualification are pending.

## Implemented candidate INT8 semantic extraction

`fnlp candidate extract-semantic` combines one real constrained extraction with
explicit per-field faithfulness review against the complete original source.
A versioned options file supplies schema-aware scalar claim templates, evidence
policy, judge budgets, semantic bounds, and all five complete-request native
work ceilings. The original extraction remains unchanged.

A complete small example is checked in:

```sh
fnlp candidate extract-semantic docs/examples/int8-semantic/source.txt \
  --schema docs/examples/int8-semantic/schema.json --source-membership \
  --semantic-options docs/examples/int8-semantic/options.json \
  --model ./model.fnlpq --memory-mib 16384 \
  --context-tokens 2048 --max-new-tokens 128 \
  --max-input-bytes 512 --max-result-bytes 16384
```

The original exact JSON string is in `output.extraction.result.output.json`;
`output.semantic.fields` reports `entailed`, `contradicted`, `unsupported`, or
`not_checked` with the corresponding reason and available evidence. Verbatim,
null, unmapped, and empty values retain explicit not-checked reasons. These are
same-model-correlated, uncalibrated diagnostics; no result repairs a field or
automatically authorizes acceptance. Any failed stage returns no combined result.

Both stages share one owned invocation and strict INT8 engine. Every actual
field judge compiles and preflights before the first review forward, and early
extraction EOS never refunds its original maximum work reservation. The initial
CLI route uses serial execution, byte-fallback input, and full projection.
The host retains preparation, native, and output admission through physical
completion and delivery. See the [semantic extraction guide](docs/candidate-semantic-extraction.md)
for the complete configuration, context/KV relationship, and Rust API. Rust and
real-model qualification remain pending.

## Implemented candidate INT8 complete-document entity and keyphrase corpora

`fnlp candidate ner-corpus` and `fnlp candidate keyphrases-corpus` process
complete original documents from ordered NDJSON with one resident INT8 model.
Every record is losslessly partitioned within the pinned task's context budget;
all chunks must finish before that document can produce a successful result.
The default preserves independent chunk results and original coordinates.

```sh
fnlp candidate ner-corpus documents.ndjson \
  --model ./model.fnlpq --memory-mib 32768 --reduce-entities

fnlp candidate keyphrases-corpus documents.ndjson \
  --model ./model.fnlpq --memory-mib 32768 \
  --reduce-keyphrases --document-keyphrases 16
```

The entity reducer unions exact surface/type pairs and their original-source
evidence. The keyphrase reducer retains the complete phrase/evidence union
before its final document-wide ranking. Neither performs alias resolution or
semantic merging. Document limits and invocation limits remain separate;
failed records and flushes do not renew work. Compact input, bounded prompt
prefill and persistent CPU teams compose through explicit options. See the
[complete-document corpus guide](docs/INT8_SOURCE_DOCUMENT_CORPORA.md) for
record shapes, resource controls and evidence boundaries. Compilation,
executable regressions and model qualification remain pending.

## Implemented candidate INT8 semantic summaries and answers

`fnlp candidate summarize-semantic` and `fnlp candidate answer-semantic` add
complete-source statement review to native INT8 cited generation. Each summary
bullet or complete question/answer claim is checked against all original
evidence. The original generated result and structural citation guarantees
remain unchanged beside explicit `entailed`, `contradicted`, `unsupported`,
`judge_abstained` or `not_checked` diagnostics.

```sh
fnlp candidate answer-semantic docs/examples/int8-source-semantic/question.json \
  --model ./model.fnlpq --memory-mib 16384 --context-tokens 2048 \
  --max-input-bytes 512 --max-new-tokens 256 --max-result-bytes 16384 \
  --options docs/examples/int8-source-semantic/answer-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json
```

The options explicitly opt into the same-model, uncalibrated second reader and
bound the complete operation. Generation and all reviews share one native work
allowance and one deadline; every dynamic review preflights before review
inference. Byte input is the default. Compact input, prompt morsels and one
persistent compute team compose through `--input-encoding safe-bpe-v1`,
`--prefill-rows` and `--compute-threads`. See the
[source semantic review guide](docs/candidate-source-semantic.md) for both
complete examples, evidence boundaries, configuration and Rust APIs. These
diagnostics do not repair results or certify acceptance. Executable Rust and
model qualification remain pending.

For ordered NDJSON populations, `fnlp candidate summarize-semantic-batch` and
`fnlp candidate answer-semantic-batch` retain one model, source compiler, judge
and native workspace across records. Each successful item contains the original
cited result and complete-source review. Summary records use `{id,text}`; answer
records use `{id,text:question,task_args:{passages:[{id,text}]}}`. Generation and
review options stay fixed for the invocation.

```sh
fnlp candidate summarize-semantic-batch summaries.ndjson \
  --model ./model.fnlpq --memory-mib 16384 --context-tokens 2048 \
  --max-input-bytes 512 --max-new-tokens 256 --max-result-bytes 16384 \
  --options docs/examples/int8-source-semantic/summary-options.json \
  --semantic-options docs/examples/int8-source-semantic/options.json
```

The five native work totals and the mask-work total are explicit invocation
ceilings; each defaults to one record's allowance. Increasing `--max-requests`
does not multiply compute authorization. Compact-tokenizer work also remains
charged across source generation, every review, failed records and flushes.
Every source and review must fit the context. See the guide's
[population section](docs/candidate-source-semantic.md#resident-summary-and-passage-answer-populations)
for complete record contracts, work controls, scheduling and output framing.

`fnlp candidate summarize-semantic-job` and `fnlp candidate answer-semantic-job`
add explicit `start` and `resume` operations for durable populations. Each
committed item retains the cited source result and complete-source review
together. Resume authenticates the original inputs and fixed task policy,
skips completed items and preserves spent native work, masks and attempts.
Input retention is separately opted into; retained replay reads protected
original records without falling back to stdin. Stdout contains completion
metadata, while `--materialize` can publish verified ordered results after the
whole job completes. Physical worker and prompt widths may change on resume.
See the [durable semantic source jobs guide](docs/candidate-source-semantic-jobs.md)
for storage setup, immutable work limits, original or retained replay, and the
Linux `metadata-store`/`asupersync-runtime` execution requirements. Executable
recovery, native equivalence and quality qualification remain pending.

## Implemented candidate INT8 durable semantic documents

`fnlp candidate summarize-semantic-map-job start|resume` and
`fnlp candidate answer-semantic-map-job start|resume` retain complete-document
generation and full-source semantic review together. Summaries support exact
final bullet union, flat synthesis and bounded hierarchy. Answers use a private
question per original record and support flat or hierarchical synthesis.

Each original document is one durable item. Failed generation or review cannot
commit a partial result. Resume authenticates the complete fixed policy and
original inputs, skips committed documents, and preserves spent native work,
masks and attempts. Original-input and explicitly retained-input modes compose
with serial execution, bounded prefill and one persistent CPU team. Compact
input has separate complete-document and invocation tokenizer grants.

The library exposes the actual document job planner, exact hosted memory quote,
and serial/scheduled `NlpEngine` entrypoints. See the
[complete-document semantic jobs guide](docs/int8-semantic-document-jobs.md)
for input shapes, start/resume commands, limits and ownership. These candidate
routes require Linux x86-64/AArch64 with `metadata-store` and
`asupersync-runtime`. Review is uncalibrated and same-model-correlated;
executable, recovery, native-model and performance qualification remain pending.

## Implemented candidate INT8 complete-document sentiment

`fnlp candidate sentiment-map` scores every chunk of a complete document with
the native INT8 engine, then combines the independent affect dimensions. It
accepts the same strict JSON request as `candidate sentiment`; `axes` and
`policy` are optional. For example, save this as `sentiment-document.json`:

```json
{
  "document": "The first shipment arrived promptly and worked well.\nThe replacement was delayed, and support never explained why.",
  "axes": ["valence", "approach"],
  "policy": {
    "minimum_peak_weight_ppm": 600000,
    "maximum_normalized_entropy_ppm": 700000
  }
}
```

Run it against an explicitly selected local current-candidate INT8 artifact:

```sh
fnlp candidate sentiment-map sentiment-document.json \
  --model ./model.fnlpq --memory-mib 16384 \
  --max-chunk-bytes 4096 --max-chunks 64
```

The command requires `asupersync-runtime`. `--memory-mib` is the process
admission ledger budget, not an operating-system RSS limit. Admission includes
the resident model, one reusable physical KV allocation, retained chunk plans,
all retained chunk results, optional encoder/prefill scratch, and publication
staging. The source is partitioned without gaps or overlap, with original UTF-8
byte and Unicode-scalar offsets. Every selected dimension of every chunk must
fit and preflight before the first native forward; an over-budget tail is
refused rather than omitted.

Omitting `axes` selects valence, arousal, dominance and approach. Each axis uses
its own five-bin candidate language, scored through EOS with full-vocabulary
denominators. The complete result retains all chunk distributions and an
original-Unicode-scalar-weighted mixture for each axis, including weights from
abstained chunks. It reports within-chunk variance separately from variation
between chunk means. An aggregate estimate requires both the chosen coverage
threshold and the original peak/entropy policy to pass. These descriptive,
uncalibrated mixtures are not full-document model posteriors or psychological
measurements, and they do not assert equivalence to one full-context inference.

The principal bounds are independent:

| Option | Scope | Default |
|---|---|---|
| `--max-input-bytes` | Complete input JSON bytes | 1048576 |
| `--context-tokens` | Largest live native chunk/axis context | 2048 |
| `--max-chunks` | Complete source partition | 64 |
| `--max-tokenizer-calls` | Source sizing probes | 8192 |
| `--max-result-bytes` | One complete native chunk result | 65536 |
| `--max-retained-result-bytes` | Sum of retained chunk-record bytes | 16777216 |
| `--max-map-result-bytes` | Complete map result, including the aggregate | 16777216 |
| `--minimum-estimated-coverage-ppm` | Non-abstained original scalar coverage per axis | 1000000 |

The five native work ceilings (`--max-forward-positions`,
`--max-projected-logits`, `--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates`) cover every chunk and axis together. Add
`--prefill-rows 1..64` for explicit bounded layer-major prompt execution.
`--input-encoding safe-bpe-v1` selects byte-preserving compact input with one
tokenizer ledger spanning accepted and rejected sizing probes and all final
chunk/axis plans. Its `--max-tokenizer-input-bytes`,
`--max-tokenizer-output-tokens`, `--max-tokenizer-pair-checks` and
`--max-tokenizer-pair-bytes` ceilings never renew per chunk. Compact results
record the exact policy and actual work; changed prompt tokens make no model
output-parity, quality or speed claim.

Any failed chunk, exhausted budget or observed cancellation prevents a
completed document result. The host verifies the sealed source geometry,
identities, work and aggregate before publication, and memory guards remain
held through output flush. The cooperative deadline spans input, loading,
planning, inference, reduction and publication; blocking IO is not preempted.

Library callers use `SentimentPlanner::plan_int8_document_with_control` and
`Int8SentimentMapLimits` for explicit planning, or
`NlpEngine::map_int8_sentiment` / `map_int8_sentiment_layer_major` with
`Int8SentimentMapHostConfig` for owned execution. The config's `requirements`
method quotes admission before private IO. This remains a source-inventoried
candidate surface; controller-selected build, model-present correctness and
quality gates remain pending.

## Implemented candidate INT8 complete-document scoring corpora

`fnlp candidate classify-corpus` and `fnlp candidate sentiment-corpus` extend the
complete-document INT8 maps to ordered NDJSON populations. One resident model,
native context and optional persistent CPU team serve the entire stream.
Each successful record contains every completed source chunk, its original
byte/scalar coordinates and the source-weighted aggregate. A failed chunk
refuses that document; earlier completed records remain usable.

Both commands read the existing `{id,text,task_args?}` envelope. For example,
`documents.ndjson` can contain:

```json
{"id":"ticket-1","text":"The invoice is incorrect. The application also crashes during checkout."}
{"id":"ticket-2","text":"Support resolved the issue quickly and explained the correction."}
```

Classification accepts fixed labels, mode and policy from `--defaults`.
For example, `labels.json`:

```json
{"labels":[{"id":"billing","description":"Invoices, payments and charges"},{"id":"technical","description":"Software errors and technical support"}],"mode":"multi_label"}
```

Run complete-document classification or independent dimensional sentiment:

```sh
fnlp candidate classify-corpus documents.ndjson \
  --defaults labels.json --model ./model.fnlpq --memory-mib 16384 \
  --max-chunk-bytes 4096 --max-chunks 64 \
  --compute-threads 4 --prefill-rows 4

fnlp candidate sentiment-corpus documents.ndjson \
  --model ./model.fnlpq --memory-mib 16384 \
  --max-chunk-bytes 4096 --max-chunks 64 \
  --compute-threads 4 --prefill-rows 4
```

Without classification defaults, every record supplies complete classification
`task_args` with `labels`, `mode`, `policy` and `budget`. Supplied `task_args`
replaces the complete defaults object. Sentiment defaults to valence, arousal,
dominance and approach; `--defaults` accepts axes and peak/entropy policy without
source content or execution identity. The CLI supplies the task ceilings;
per-record budgets may only tighten them.

`--max-input-bytes` caps each complete source; `--max-line-bytes` separately
caps its NDJSON envelope. `--max-result-bytes` caps each chunk result, while
`--max-retained-result-bytes` and `--max-map-result-bytes` bound the retained
frontier and complete document. `--max-requests`, `--max-input-mib` and
`--max-output-mib` bound the population and transport. All five native work
ceilings apply once to the entire invocation, including failed execution;
accepting more records or a flush command never multiplies or renews them.

Compact input is available through `--input-encoding safe-bpe-v1`. Its
per-document tokenizer allowance spans partition probes, chunk/head planning
and reconstruction. The four `--max-total-tokenizer-*` options add a distinct
invocation-wide allowance, charging actual work from rejected preparations as
well as successful documents. The declared policy and invocation caps appear
on candidate event provenance. Byte fallback remains the default.

The host admits the complete map frontier, transport, encoder workspace,
native buffers, prompt staging and worker payloads before private IO. It
retains the owned reader/writer and memory claims until workers join.
The final `run_complete` event follows that join under the original run control;
a failed document produces a nonzero CLI exit. Inputs and results are not
retained by these live commands.

Library callers use
`NlpEngine::batch_int8_classification_documents` or
`NlpEngine::batch_int8_sentiment_documents`, with the corresponding
`_layer_major`, `_with_threads` and `_layer_major_with_threads` variants.
`ClassificationDocumentCorpusConfig`, `SentimentDocumentCorpusConfig` and
their `int8_*_document_corpus_requirements` functions are exported from
`hosted::corpus`.

These candidate commands require `asupersync-runtime`. The aggregates retain
the map commands' descriptive, uncalibrated mixture semantics; they do not
claim equivalence to a single larger context. Source review and regression
definitions are present, while DSR compilation, executable regression tests
and real-model qualification remain pending.

## Implemented candidate INT8 compact judgment

`fnlp candidate judge` and `fnlp candidate score-batch --task judge` accept
`--input-encoding safe-bpe-v1` for complete pairwise, rubric and faithfulness
judgments. The selected policy configures the actual pinned planner before
its prompt identity is formed. Pairwise retains both presentation orders;
rubric retains every criterion; faithfulness retains the entire source and
every required evidence window at original UTF-8 coordinates. Each native
head must still fit its context, and every required head must complete.

For a request using one of the explicit policies in the
[judgment guide](docs/candidate-judge-cli.md):

```sh
fnlp candidate judge request.json \
  --model ./model.fnlpq --memory-mib 8192 \
  --input-encoding safe-bpe-v1 \
  --max-tokenizer-input-bytes 1048576 \
  --max-tokenizer-output-tokens 1048576 \
  --max-tokenizer-pair-checks 4194304 \
  --max-tokenizer-pair-bytes 67108864 \
  --compute-threads 4 --prefill-rows 4
```

The four tokenizer ceilings cover all untrusted segments of one complete
judgment together. They are independent of JSON/NDJSON transport size and
the largest native head's `--context-tokens`. Shared input is encoded once
where the pinned planner permits reuse; evidence-window preparation spends
the same allowance. The host admits one encoder workspace beside existing
preparation, native buffers, output and optional prefill/team scratch.

Live `score-batch --task judge` uses the existing `{id,text,task_args?}`
envelope and required explicit judgment policy, with optional fixed
`--defaults`. Its four `--max-total-tokenizer-*` options add an invocation
allowance across all records and preparation attempts. Failed or cancelled
preparation spends completed work; flush boundaries do not renew the ledger.
Compact result metadata reports the policy and actual tokenizer work, while
stream provenance reports the declared invocation caps. Planner and ledger
owners remain charged until physical worker completion.

Serial, bounded prefill, persistent CPU teams and combined schedules use the
same planned judgment. Full-vocabulary scoring and terminal EOS remain in
place. Byte fallback remains the default and omits the optional compact
metadata. Compact input preserves source bytes and excludes template control
tokens, but changes prompt tokens and can change judgments; no output-parity,
quality or measured-speed claim follows. Source review and regression
definitions are present; DSR compilation and executable/model qualification
remain pending. See the [resident judgment guide](docs/candidate-judge-corpus.md)
for corpus limits and `NlpEngine::batch_int8_judge_scheduled`.

## Implemented native INT8 document scoring cohorts

Embedding applications can run a bounded collection of complete
classification, dimensional sentiment or judgment tasks through one resident
model and one native cohort. The new `NlpEngine` methods are
`execute_int8_classify_document_cohort`,
`execute_int8_sentiment_document_cohort` and
`execute_int8_judge_document_cohort`, each with a corresponding
`_with_threads` variant for one persistent CPU team.

These methods consume the complete vector of sealed prepared tasks and
return an ordered, guarded collection. All original label heads, sentiment
axes, pairwise orders, rubric criteria and faithfulness evidence heads must
fit the 64-head native limit together. Each task retains its original
identity, score space, KV/output caps and semantic finalizer; all five work
axes also have one explicit whole-cohort allowance. A failed later head
returns no partial collection.

Admission charges all simultaneous native state, retained plans, actual
outer-vector capacity, worker rows and intermediate complete results,
including cases where the final output cap is smaller than their summed
bounds. Owners stay charged through physical worker join. This is an
explicit finite library operation; streaming corpora and durable jobs keep
their existing record contracts. Source review and regression definitions
are present, with executable/model/performance qualification still pending.
See the [INT8 document scoring cohort guide](docs/native-int8-scored-document-cohorts.md)
for all six APIs, resource requirements and completion semantics.

## Implemented candidate INT8 complete-document scoring chunk cohorts

`fnlp candidate classify-map` and `fnlp candidate sentiment-map` accept
`--cohort-chunks` to share native layers across complete source chunks.
Every independent label or affect axis remains represented, and the existing
source-weighted reducers retain all chunk results and original coordinates.

```sh
fnlp candidate classify-map classification-document.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --max-labels 2 --cohort-chunks 2 --compute-threads 4

fnlp candidate sentiment-map sentiment-document.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --cohort-chunks 2 --compute-threads 4
```

Declare the largest needed classification taxonomy with `--max-labels`
(1..=128, default 128). A smaller ceiling reduces conservative head and
retained-plan admission before private input is read. Every actual window
must fit all its heads within 64 native rows; an oversized later window is
refused before the first native call. Whole-document work and per-chunk KV
authority never renew at a cohort boundary.

Both input encodings and persistent CPU teams are supported. Explicit
cohort width 1 groups one chunk's heads; omission preserves the original
serial route. Packed `--prefill-rows` cannot combine with chunk cohorts,
and corpus/job commands retain their existing schedules. The original
semantic result remains under `output`, with physical counters in a separate
`cohort` record. Input, native and result ownership remains charged through
physical worker join and guarded publication.

Five hosted methods expose these complete classification and sentiment maps;
all five existing sentiment score spaces retain exact schedule accounting.
Compilation, executable tests and model/performance gates remain pending.
See the [INT8 scored-map cohort guide](docs/native-int8-scored-map-cohorts.md)
for requests, resource quotes, library APIs and failure behavior.

### Finite scoring-cohort CLI

`fnlp candidate score-cohort --task classify|sentiment|judge` exposes the
complete-document native cohort through bounded ordered NDJSON. Required
`--max-documents` and `--max-heads` declare finite membership; every label,
sentiment axis, pairwise order, rubric criterion and faithfulness evidence
head counts toward the shared 64-head limit. Fixed defaults and per-record
overrides use the existing scoring schemas.

The command waits for EOF and returns one complete ordered JSON result.
All five native work ceilings apply to the whole population. Simultaneous
KV, retained plans, original per-document outputs, aggregate staging and
optional persistent worker rows are admitted before private input/model IO.
Byte fallback and bounded SafeBPE are supported. See the
[finite INT8 scoring-cohort guide](docs/candidate-int8-score-cohort.md) for
commands, defaults, complete-result semantics and resource controls.

### Finite structured-cohort CLI

`fnlp candidate structured-cohort --task extract|ner|keyphrases|summarize|answer`
exposes complete schema/source requests through one native INT8 cohort.
Required `--max-documents` bounds 1 through 64 original documents; exact
schemas, source bytes, per-record budgets, grammars and finalizers remain
bound to each request. Shared defaults and complete per-record overrides use
the existing batch argument schemas.

The command accepts bounded ordered NDJSON through EOF and publishes one
complete result after all members succeed. All five native work ceilings
cover the whole population. Simultaneous KV, every retained source/grammar
graph, original results, output staging and optional persistent worker rows
are admitted before weight materialization. Byte fallback and bounded SafeBPE
are supported. See the [finite INT8 structured-cohort guide](docs/candidate-int8-structured-cohort.md)
for schema extraction, source tasks, passage QA and complete-result semantics.

### Complete-document structured chunk cohorts

`fnlp candidate map --task extract|ner|keyphrases|summarize|answer` accepts
`--cohort-chunks N` to execute up to 64 independently constrained source chunks
through shared native INT8 layers. It supports bounded compact input and an
optional persistent `--compute-threads` team. For example:

```sh
fnlp candidate map report.txt --task ner --reduce-entities \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --cohort-chunks 4 --compute-threads 4 --input-encoding safe-bpe-v1

fnlp candidate map report.txt --task extract --schema schema.json --reconcile-object \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" --cohort-chunks 4

fnlp candidate map report.txt --task answer --question question.txt \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" --cohort-chunks 4
```

Each chunk retains its original task/KV allowance, exact source evidence and
finalizer. Every actual window is prepared and checked before weights are
loaded. Whole-document work, masks and tokenizer ledgers never renew between
windows. `--max-selected-rows` bounds the complete legal-token projection;
exceeding that ceiling refuses rather than pruning candidates.

The completed result has `output.document` and `output.cohorts`, with the
original semantic result plus physical grouping counters. Extraction can
explicitly reconcile complementary root properties against the original
schema; equal exact values retain every origin, while conflicts and missing
required properties refuse the complete result. Passage QA repeats the same
private question for each nonblank chunk and preserves all distinct answers,
abstentions and original-source citations. Blank logical ranges remain
visible and consume no native row. Neither route renews its original source
verification allowance at a chunk boundary.

A failed later chunk publishes no successful document. Omitting the flag
retains the existing map route. This explicit schedule rejects
`--prefill-rows`, global summary/keyphrase reducers and neural synthesis
before private IO. The exact NER union remains available.

See the [CLI contract](docs/candidate-long-document-cli.md#native-int8-chunk-cohorts)
and [library API guide](docs/native-int8-structured-map-cohorts.md). Source
review and regression definitions are complete; compilation, executed tests,
model parity, physical-drain qualification and performance remain unrun.

## Implemented candidate INT8 complete-source faithfulness chunk cohorts

`fnlp candidate faithfulness-map` can explicitly share native projections
across multiple complete source chunks and all their evidence heads:

```sh
fnlp candidate faithfulness-map request.json \
  --model ./model.fnlpq --memory-mib "$MEMORY_MIB" \
  --context-tokens 2048 --max-chunks 64 \
  --cohort-chunks 2 --compute-threads 4
```

The input is one strict `{mode:"faithfulness",source,claim,policy}` object.
Every original source chunk and unchanged claim remains represented, with
full-vocabulary candidate scoring, scored EOS and the existing complete
evidence/conflict reduction. Each cohort must fit all its judgment heads
within 64 native rows. Every future window is admitted before inference;
an oversized window fails without dropping evidence or shrinking the schedule.

Byte fallback and explicit `--input-encoding safe-bpe-v1` both support
cohorts and persistent CPU teams. Omitting `--cohort-chunks` keeps the
existing sequential route; explicit width 1 groups one chunk's evidence
heads. Packed `--prefill-rows` remains a separate schedule and cannot
combine with chunk cohorts. The original semantic result stays under
`output`, with physical grouping counters in an additional `cohort` record.

The host prices simultaneous KV, cursor/prompt workspace, all retained
plans and complete output, and retains ownership through physical worker
join. Whole-document work never renews at a cohort boundary. Source review
and regression definitions are present; compilation, executable regressions,
model parity and performance remain pending the controller's DSR gates.
See the [complete-source INT8 faithfulness guide](docs/native-faithfulness-map-int8.md)
for input, admission, library APIs and result semantics.

## Implemented candidate INT8 complete-source faithfulness corpora

`fnlp candidate faithfulness-corpus` checks an ordered retrieval or evidence
log with one resident native INT8 model. Each strict NDJSON record supplies
an original source in `text` and its exact claim in `task_args.claim`:

```json
{"id":"retrieval-1","text":"The original retrieved source, without shortening or rewriting.","task_args":{"claim":"The exact claim to check against this source."}}
{"id":"retrieval-2","text":"A second complete source.","task_args":{"claim":"The next unchanged claim."}}
```

The invocation requires a separate fixed `FaithfulnessPolicy` file. For
example, `faithfulness-policy.json` can contain:

```json
{
  "minimum_candidate_weight_ppm": 700000,
  "minimum_margin_milli": 100,
  "evidence_window_bytes": 256,
  "max_evidence_windows": 8,
  "max_evidence_spans": 4
}
```

```sh
fnlp candidate faithfulness-corpus retrieval-log.ndjson \
  --policy faithfulness-policy.json \
  --model ./model.fnlpq --memory-mib 32768 \
  --input-encoding safe-bpe-v1 \
  --compute-threads 4 --prefill-rows 4
```

Each original source is losslessly partitioned using the unchanged claim's
actual prompt capacity. Every chunk and evidence head must complete before
the document can succeed. The result retains the complete chunk judgments,
supporting and contrary evidence at original byte/scalar coordinates, and
the existing coverage/conflict reduction. Exhausted work, a failed chunk or
cancellation cannot publish a successful prefix of that source. Policies are
uncalibrated, and independent chunk judgments do not establish inference
across contexts or guarantee the claim's factual correctness.

`--max-input-bytes` bounds the combined decoded source and claim;
`--max-line-bytes` bounds their NDJSON representation. Chunk results,
retained evidence and complete document output have separate ceilings.
All five native work limits cover the whole invocation. Compact input also
has one per-document allowance covering sizing probes, evidence heads and
execution reconstruction, plus all four `--max-total-tokenizer-*` invocation
ceilings. Work spent before rejected or cancelled preparation stays spent.
The original cooperative deadline and checkpoint allowance span the stream.
The existing `{"cmd":"flush"}` record starts a new duplicate-ID epoch without
renewing any work or deadline allowance.

Results remain ordered. Earlier complete records survive a later failure;
whole-stream success requires both `run_complete` and exit status 0. Candidate
provenance identifies `judgment_mode: "faithfulness"` and
`complete_document: true`. The command uses owned IO and supports byte
fallback, compact input, bounded prompt prefill, persistent CPU teams, and
their combination. It admits the complete map, transport, encoder, output
and worker storage before opening the policy, population or model.

The library entrypoint is
`NlpEngine::batch_int8_faithfulness_documents_scheduled`, configured by
`FaithfulnessDocumentCorpusConfig`; the pure
`int8_faithfulness_document_corpus_requirements` quote includes transport and
all retained chunk identities. This live corpus path does not create a
retained job. Source review and focused regression definitions are present;
DSR compilation, executable regressions and real-model qualification remain
pending.

## Implemented candidate INT8 compact retained text jobs

`fnlp candidate text-job start|resume --task generate|chat` accepts
`--input-encoding safe-bpe-v1`. Retained native INT8 generation and chat can
therefore use compact, byte-preserving prompts under the same context limit
as their live counterparts. The pinned encoder excludes template-control
tokens from untrusted input and never truncates a transcript to make it fit.

The existing retained-job input protocol is `{id,text,task_args?}`. For chat,
`task_args.history` contains preceding messages and `text` becomes the final
user turn. `task_args.sample_index` remains the original sample address.
For example, a chat record can be:

```json
{"id":"conversation-1","text":"Explain the source in plain language.","task_args":{"sample_index":0,"history":[{"role":"system","content":"Use the supplied context."},{"role":"user","content":"The complete original context belongs here."}]}}
```

With an existing protected job directory, a protected 32-byte key file and
an immutable `JobLimits` file sized for the population:

```sh
fnlp candidate text-job start conversations.ndjson --task chat \
  --model ./model.fnlpq --memory-mib 8192 \
  --store-results --job-dir /private/chat-job \
  --job-id 0123456789abcdef0123456789abcdef \
  --key-file /private/chat-job.key --limits text-job-limits.json \
  --input-encoding safe-bpe-v1 \
  --max-total-tokenizer-input-bytes 8388608 \
  --max-total-tokenizer-output-tokens 1048576 \
  --max-total-tokenizer-pair-checks 33554432 \
  --max-total-tokenizer-pair-bytes 268435456 \
  --compute-threads 4 --prefill-rows 4 --materialize
```

One transcript tokenizer allowance covers every history message and the
final user turn together. `--max-input-bytes`, native prompt capacity, and
the two `--max-tokenizer-pair-*` ceilings bound that work. All four
`--max-total-tokenizer-*` ceilings additionally bound the explicit invocation,
including work already spent on rejected or cancelled preparations. The
authenticated recipe includes the exact policy and every encoding ceiling;
repeat them when changing `start` to `resume`. Each explicit resume receives
the same declared tokenizer allowance, while durable native-work and attempt
charges remain spent. Optional retained-input replay still requires its
existing explicit consent and storage limits.

Compact input composes with greedy or explicitly seeded generation, bounded
prompt prefill and persistent CPU teams. Changing physical widths on resume
preserves the semantic recipe and original sample addresses. Admission adds
encoder workspace to native buffers, the sampler, retained-job buffers and
optional coordinator/worker storage. The actual factory and its tokenizer
ledger remain owned until physical worker completion. A prepared item from
another factory cannot reach a durable native-work debit.

Byte fallback remains the default with its existing recipe and response
shape. Compact completion metadata reports only public encoding limits and
the selected schedule; generated content stays in explicitly retained
results. Compact tokens can change generated output. Focused regression
definitions include a complete transcript that exceeds byte-token capacity
but fits compact planning at the same context limit; DSR compilation,
executable regressions and real-model qualification remain pending.

## Implemented candidate INT8 compact retained scoring jobs

`fnlp candidate score-job start|resume --task classify|sentiment|judge` accepts
`--input-encoding safe-bpe-v1` for authenticated retained scoring. It uses
the same pinned planners and full-vocabulary native scorers as `score-batch`,
with one resident INT8 model across the pending population. Classification
includes private label metadata in its tokenizer allowance; sentiment encodes
the source once for all requested axes. Judgment shares one per-record
allowance across both pairwise orders, every rubric criterion or the complete
faithfulness source and evidence windows. The existing per-record context
and task ceilings apply.

For example, with the classification defaults shown above and an existing
protected job directory, secret key and immutable `JobLimits` file:

```sh
fnlp candidate score-job start documents.ndjson \
  --task classify --defaults labels.json \
  --model ./model.fnlpq --memory-mib 16384 \
  --input-encoding safe-bpe-v1 \
  --max-total-tokenizer-input-bytes 67108864 \
  --max-total-tokenizer-output-tokens 4194304 \
  --max-total-tokenizer-pair-checks 268435456 \
  --max-total-tokenizer-pair-bytes 4294967296 \
  --compute-threads 4 --prefill-rows 4 \
  --store-results --job-dir ./private-score-job \
  --job-id "$JOB_ID" --key-file ./score-job.key \
  --limits ./score-job-limits.json --materialize
```

`JOB_ID` is the expected random 128-bit identifier encoded as 32 lowercase
hex characters; the protected key file contains exactly 32 raw secret bytes.
The command requires explicit result-retention consent and never creates or
adopts the job directory. Use `--task sentiment` without classification
defaults for dimensional sentiment. Use `--task judge --defaults judge.json`
with the explicit policy and mode from the judgment guide for retained
judgments. Judgment additionally accepts `--max-tokenizer-input-bytes` and
`--max-tokenizer-output-tokens` for its complete per-record preparation;
both default to 1048576 and remain independent of native context size.

The per-record encoding policy and all four invocation-wide tokenizer caps
are part of the authenticated recipe. Resume repeats the original policy,
caps, defaults, secret and immutable job limits, using the complete original
population or explicitly retained input. A byte-default job therefore keeps
its original encoding when resumed. Each explicit resume invocation receives
the same declared tokenizer allowance; persisted native work and abandoned or
failed attempts remain spent. Judgment also retains its existing authenticated
prefill recipe: resume repeats the original prefill selection, while physical
CPU-team width may change within the admitted host envelope.

One private tokenizer ledger spans every record and every preparation attempt.
Failed or cancelled tokenization, and native planning rejected after successful
encoding, still consume completed tokenizer work. The same ledger remains owned through
preparation and native handoff. Classification and sentiment additionally
bind their public prepared-job values to that invocation. Remaining allowance can tighten execution without changing
the original policy or prompt identity.

Serial, bounded prefill, persistent CPU team and combined schedules all admit
the encoder workspace alongside the original or retained-input owner, prompt
buffers, worker payloads and durable output. The host retains shared planner, tokenizer, input and admission owners through
physical worker completion; each result remains guarded through its durable
commit. Compact completion metadata reports the
declared policy and invocation limits without exposing private document text,
labels or scores. Byte fallback remains the default with unchanged recipe and
completion metadata. Stored compact judgment results additionally retain the
actual per-record tokenizer work within the complete result-byte ceiling.

Library callers use `NlpEngine::job_int8_classify_scheduled`,
`NlpEngine::job_int8_sentiment_scheduled` and
`NlpEngine::job_int8_judge_scheduled`. Classification and sentiment also expose the
`Int8ClassificationJobPlanner::new_with_document_encoding` and
`Int8SentimentJobPlanner::new_with_document_encoding` factories. Their prepared
job types retain a private invocation owner and expose scoring identity, head
count and native work. Explicit prepared return-type annotations use
`PreparedInt8ClassificationJob` or `PreparedInt8SentimentJob`.

These candidate commands require `metadata-store` and `asupersync-runtime`
on Linux x86-64 or AArch64. Compact encoding preserves original source bytes and
excludes template controls, while changing prompt tokens. It makes no
identical-output, tokenizer-parity, quality or measured-speed claim. Source
review and bounded-policy, cancellation, memory and replay regression
definitions are present; DSR compilation, executable regressions and the
explicitly ignored real-model replay gate remain pending.

## Implemented candidate INT8 complete-document scoring jobs

Add `--document-config FILE` to `candidate score-job start|resume --task classify`
or `--task sentiment` to retain and resume sources that exceed one native
context. Each `{id,text,task_args?}` record contains the complete original
document. The existing document planner losslessly partitions it, executes
every chunk, and retains the full map plus its source-scalar-weighted aggregate
as **one durable item**. A failed chunk cannot commit a successful prefix.
Classification supports exclusive and independent multi-label decisions;
sentiment preserves each selected affect dimension. These descriptive mixtures
remain uncalibrated and do not claim equivalence to a single full-context model
posterior.

The strict document configuration is versioned and rejects duplicate or unknown
keys. For example, `document-job.json` may contain:

```json
{
  "schema_version": 1,
  "max_chunks": 64,
  "max_chunk_bytes": 4096,
  "max_tokenizer_calls": 8192,
  "max_retained_result_bytes": 16777216,
  "max_result_bytes": 16777216,
  "minimum_coverage_ppm": 1000000
}
```

`minimum_coverage_ppm` requires classified original-source coverage for
classification and estimated original-source coverage for sentiment.
`--max-result-bytes` still caps one chunk; the JSON `max_result_bytes` caps the
complete document and must fit the immutable `JobLimits.max_result_bytes`.
The complete map, original or retained-input population, result staging,
tokenizer, prompt workspace and numerical workers are admitted together before
secret, task-default, source-population or weight IO. The preparation reserve
and `--memory-mib` must cover the declared maxima; these reservations are not
an operating-system RSS cap.

With an existing protected directory, key and sufficient immutable job limits:

```sh
fnlp candidate score-job start documents.ndjson \
  --task classify --defaults labels.json --document-config document-job.json \
  --model ./model.fnlpq --memory-mib 32768 --preparation-mib 1024 \
  --max-input-bytes 1048576 --max-result-bytes 65536 \
  --input-encoding safe-bpe-v1 --compute-threads 4 --prefill-rows 4 \
  --store-results --job-dir ./private-document-job \
  --job-id "$JOB_ID" --key-file ./document-job.key \
  --limits ./document-job-limits.json --materialize
```

Use `--task sentiment` and omit classification defaults for all four affect
dimensions. The `--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products` and `--max-multiply-accumulates`
ceilings span the entire invocation and must fit the original journal's
lifetime work limits. Increase those explicit limits when provisioning a new
large job; increasing chunk count or retry count does not grant more work.
Each original-document attempt durably reserves its exact planned five-axis
work before execution, including work later abandoned by failure.

Resume repeats the original source population, defaults, document configuration,
encoding policy, secret and job limits. Chunking, coverage, output bounds and
work limits are part of the keyed recipe; changing them refuses authentication.
Both physical prefill width and CPU-team width may change within the admitted
host envelope. Optional `--spool-input` on start and `--use-retained-input` on
resume preserve the existing explicit consent and one-record replay contract.
Per-record `task_args` can replace defaults but only tighten the task budget.
One compact-tokenizer allowance covers all sizing probes and chunk/head
reconstruction; the invocation tokenizer ledger also spans rejected preparation.

Completion stdout remains metadata only and adds `complete_document: true`.
Private labels, source text, chunk scores and aggregate results stay in the
protected result spool or explicitly materialized output. Library callers use
`NlpEngine::job_int8_classification_documents_scheduled` and
`NlpEngine::job_int8_sentiment_documents_scheduled` with the existing document
corpus config types. The pure `int8_classification_document_job_requirements`
and `int8_sentiment_document_job_requirements` quotes are exported through
`hosted::corpus::jobs`.

These commands require `metadata-store` and `asupersync-runtime` on Linux x86-64
or AArch64. Source review and focused recipe, ownership, limits, memory and CLI
regression definitions are present. Compilation, executable tests, model-present
interruption/resume qualification and the required DSR checkpoint remain pending.

### Retained complete-source faithfulness

Complete-document judgment uses the same job lifecycle with
`--task judge --document-config FILE --faithfulness-policy FILE`.
The policy file has the strict `FaithfulnessPolicy` shape shown in the
[resident faithfulness example](#implemented-candidate-int8-complete-source-faithfulness-corpora).
It is required and fixed for the whole job; `--defaults` is refused in this mode.
Each input record contains its complete source and one required claim:

```json
{"id":"retrieval-1","text":"The original complete source.","task_args":{"claim":"The exact claim to check."}}
```

With a protected job directory and key, provision immutable job limits large
enough for the declared source, complete result and native work allowances:

```sh
fnlp candidate score-job start retrieval-log.ndjson \
  --task judge --document-config document-job.json \
  --faithfulness-policy faithfulness-policy.json \
  --model ./model.fnlpq --memory-mib 32768 --preparation-mib 1024 \
  --max-input-bytes 1048576 --max-result-bytes 65536 \
  --max-forward-positions 262144 --max-projected-logits 10000000000 \
  --max-attention-pairs 1000000000000 \
  --max-dot-products 10000000000000000 \
  --max-multiply-accumulates 10000000000000000 \
  --input-encoding safe-bpe-v1 --compute-threads 4 --prefill-rows 4 \
  --store-results --job-dir ./private-faithfulness-job \
  --job-id "$JOB_ID" --key-file ./faithfulness-job.key \
  --limits ./faithfulness-job-limits.json --materialize
```

Use `resume` with the same semantic settings, policy, original population,
secret and immutable limits. Explicit retained-input replay is also supported.
The exact source and claim authenticate together; both count toward the
per-item input ceiling. Per-record policy or budget overrides are refused.
The source is partitioned without shortening its claim, and every chunk and
evidence head must finish before the complete original document commits.
The retained result includes contrary and uncertain evidence, original
byte/scalar coordinates, and the named complete-source coverage/conflict
reduction. A failed chunk produces no successful document prefix.

All five native work axes are durably charged before an attempted document
executes. Failed attempts and resume do not replenish the job's lifetime
allowance. The per-document compact-tokenizer allowance covers partition
probes, all evidence heads and execution reconstruction; the authenticated
invocation allowance spans all attempted documents. An explicit resume gets
that same bounded invocation tokenizer allowance, while persisted native
work and attempts remain spent. Physical prompt and CPU-team widths may
change within the admitted host envelope.

The complete source/claim, map frontier, native storage, journal/input buffers,
retained identities, optional compact encoder, prompt workspace, workers and
guarded result are admitted together. The actual compiler and resource owners
remain held through worker join. Stdout contains completion metadata with
`complete_document: true`; private claims, source text, evidence and results
remain in protected storage.

Library callers use `NlpEngine::job_int8_faithfulness_documents_scheduled`
with `FaithfulnessDocumentCorpusConfig` and the existing `SourceJobRequest`.
The pure `int8_faithfulness_document_job_requirements` quote is exported through
`hosted::corpus::jobs`. This candidate requires the same runtime/metadata
features and Linux targets as the other retained INT8 jobs. Its policies are
uncalibrated; complete source coverage and verified evidence coordinates do
not establish factual correctness or equivalence to one full-context
inference. Recipe, ownership, memory and CLI regression definitions have
been added; DSR compilation, executable regressions and model-present
interruption/resume qualification remain pending.

## Implemented candidate INT4 token streaming

`fnlp candidate source-int4 stream generate|chat` exposes live native token
events for explicit INT4 source conversion or a digest-pinned local snapshot.
It uses the same model, pinned text planner, generation policy and final task
validator as buffered INT4 generation. The candidate build requires
`asupersync-runtime`.

Live `stream generate|chat` also accepts `--input-encoding safe-bpe-v1` and
the same whole-transcript tokenizer-work ceilings. The explicit policy is
reported in `run_start`; the final task result keeps the buffered format.
`--compute-threads 2..=64` selects one persistent row team across the complete
prompt and generation. Width `1` retains the serial route. Add
`--prefill-rows 1..=64` to share that team across bounded layer-major prompt
morsels and subsequent single-token decoding. Both the coordinator's prompt
workspace and every worker's fixed batch capacity are admitted before private
IO. Compact input and seeded generation can use the combined schedule without
changing their identities or token protocol.

```bash
fnlp candidate source-int4 stream generate prompt.txt \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192 \
  --max-new-tokens 128 \
  --max-stream-bytes 16777216

fnlp candidate source-int4 stream chat messages.json \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 \
  --compute-threads 4 --prefill-rows 4 --input-encoding safe-bpe-v1 \
  --logprobs
```

Use `-` for stdin. Chat accepts the existing bounded JSON message array.
The snapshot digest must come from an independently trusted conversion record;
`--group-width` must match that model. Source conversion can also use
`--save-snapshot NEW_FILE`. A failed snapshot load remains an error.

Each canonical NDJSON frame uses `protocol: "fnlp-candidate-token-stream-v1"`
and `scope: "real-source-current-candidate-int4"`. Frames carry the actual
model-content fingerprint, source root, group width and candidate recipe.
The sequence is `run_start`, provisional `token` events, then `run_complete`.
Token payloads contain exact `decoded_bytes` arrays; individual tokens can
split a UTF-8 character. Concatenate these bytes before decoding text.
The terminal `data` is the complete native task result returned by buffered
execution, including token IDs, finish reason, optional raw full-vocabulary
log probabilities and grouped model-work counts. A worker-team completion
adds a top-level `compute` receipt beside `data`, containing the actual width,
completed projections, output rows and worker rows. Provisional frames carry
no completed-work receipt. The optional metadata spends the reserved terminal
frame capacity; serial frames retain their existing bytes.

**Success requires `run_complete` and exit code 0.** The terminal is emitted
only after task validation, native cleanup and the host's final cancellation
decision. EOS, EOF and provisional tokens alone do not authorize completion.
The sink reconciles every delivered token, byte and score before writing the
terminal. A partial write or failed flush permanently ends delivery; no retry
or success footer follows it. Errors produce a content-free `run_error` on
stderr with the typed exit category.

Seeded sampling, `--stop`, `--min-new-tokens`, penalties and token bans retain
buffered semantics. Exact stop bytes remain in the output, including stops
split across token boundaries. `--max-output-bytes` bounds generated content;
`--max-stream-bytes` separately bounds the entire transport and reserves space
for the terminal result. Admission includes full native buffers, optional
prefill and worker scratch when selected, retained preparation, sink storage and output.
Blocking writes apply backpressure to the coordinator, without a writer thread
or detached task. Cancellation and output failures drain the same fixed team
before native storage or its reservations can be released.

Embedding applications can use `NlpEngine::execute_int4_chat_stream`,
`execute_int4_chat_stream_layer_major` or `execute_int4_chat_stream_with_threads`.
Their `HostedInt4ChatStream` completion retains the sink and its memory charge
through final publication; `compute()` is populated only for the team route
and becomes observable after all workers join.
Regression definitions cover framing, complete thread/workspace admission,
terminal receipt limits and failure boundaries. A separate model-present
fixture compares complete serial buffered results with two- and four-thread
streams for generate/chat and greedy/seeded sampling; it also exercises failed
writes/flushes and cancellation before execution or during token callbacks.
Compilation, test execution and model qualification remain pending the
controller's required DSR and model gates.

### Implemented candidate INT4 selected-row source tasks

One-off `fnlp candidate source-int4 extract`, `ner`, `keyphrases`, `summarize`
and `answer` accept explicit
`--max-selected-rows N` to project every grammar-legal output row through the
existing INT4 kernels. A step whose complete legal set exceeds the cap refuses;
the strategy never truncates the grammar or substitutes top-k pruning. EOS is
scored explicitly, and native work reports the actual projected rows.

The option composes with `--prefill-rows` and, for extraction, `--source-membership`.
It binds a distinct execution identity before host admission and preserves
the built-in source finalizers. `extract-batch`, `ner-batch`,
`keyphrases-batch`, `summarize-batch` and `answer-batch` accept a fixed
`--max-selected-rows` for the entire resident stream, including native
cohorts and packed prompt passes, with exact output-token admission and
cumulative native/mask limits. Per-record options cannot change that policy.
Complete-document `extract-map`, `extract-corpus` and
`extract-document-job start|resume` also support a fixed selected-row policy,
including chunk cohorts; retained document jobs authenticate the cap on resume.
Single-context `extract-job`, `ner-job`, `keyphrases-job`, `summarize-job`
and `answer-job` also authenticate the fixed cap on `start` and `resume`,
including compact input, persistent CPU teams and explicit retained-input replay.
Other source-task maps/corpora, redaction and semantic second-reader routes
retain full-vocabulary execution.
Full-vocabulary execution remains the default.
Prose fields can require a large row cap and fail
explicitly when it is too small. See [selected-row INT4 source tasks](docs/int4-selected-rows.md)
for CLI/library examples, accounting and the pending native-parity and
performance gates.

### Implemented candidate INT4 extraction batches

`fnlp candidate source-int4 extract-batch` connects the native constrained
extractor to an ordered NDJSON stream. It keeps one model, native engine and
vocabulary resident for the run and compiles the shared schema against each
document. This path requires a candidate build with `asupersync-runtime`.

`--input-encoding safe-bpe-v1` enables compact, byte-preserving input throughout
the stream. Each record's exact schema and source share one bounded tokenizer
ledger, including input bytes, output tokens, pair comparisons and examined
pair bytes. The complete policy binds the prepared request and appears on every
candidate event. The CLI and host admit one transient encoder workspace beside
all retained plans and cohort lookahead. This option works with serial, CPU-team,
cohort, packed-cohort and selected-row execution under their existing scheduling
constraints. Byte-fallback remains the default. See
[compact structured streams](docs/int4-structured-encoding.md) for examples,
aggregate QA limits and library entry points.

`--compute-threads 2..64` selects one persistent output-row team for the entire
stream. Its coordinator retains the shared schema compiler, each document's
grammar and source finalizer, logical KV, mask ledger and all five native work
counters. Worker scratch is admitted once in addition to normal stream memory;
documents and flushes never create another team or renew work allowances.
The existing `--max-selected-rows` policy can use these workers while retaining
every legal row and its exact admission ceiling. Add `--prefill-rows 1..64`
to process each prompt in bounded layer-major morsels on that same team.
Coordinator prompt storage and each worker's complete row capacity are admitted
alongside normal stream memory. `--cohort-documents N` shares native layers
across complete documents on the same persistent team. For packed cohorts,
`--prefill-rows P` caps total prompt and feedback positions per native pass;
each worker reserves capacity for `max(N, P)` rows because a decode step can
keep all `N` document heads live even when `P` is smaller. Plain cohorts reserve
`N` worker rows. The complete cohort window, lookahead and worker scratch must
fit the declared memory ceiling before schema, input or model IO.

```bash
fnlp candidate source-int4 extract-batch documents.ndjson \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --schema extraction.schema.json --memory-mib 8192 --compute-threads 4 \
  --prefill-rows 4 --input-encoding safe-bpe-v1
```

Team events add `compute_schedule`, describing the selected schedule and width.
Independent layer-major streams additionally report `prefill_schedule`, and can
use serial compute when `--compute-threads` is omitted. Independent schedules
process each arriving record. Cohort streams report `cohort_schedule` alongside
the selected team width and drain partial windows at flush or EOF.
The terminal `run_complete` is staged within the existing transport budget and
published after every worker joins, under the same invocation deadline,
checkpoint budget and re-entry guard. Charged input/writer storage remains
owned through final delivery, and partial writes are never retried. Library
callers use `batch_int4_extract_with_threads` or
`batch_int4_extract_layer_major_with_threads` with a compatible installed
child-thread envelope. Document windows use
`batch_int4_extract_cohorts_with_threads` or
`batch_int4_extract_cohorts_packed_with_threads`; source streams expose the
corresponding `batch_int4_source` variants. Model parity and performance still require the retained
controller-only fixtures and authorized validation; this is an explicit schedule.

Each input document supplies `id` and exact UTF-8 `text`. IDs must be unique
within an epoch; an explicit flush starts a new epoch after delivery completes:

```jsonl
{"id":"ticket-1","text":"Alice works in Shanghai."}
{"flush":true}
{"id":"ticket-1","text":"Bob works in Paris."}
```

Run a local pinned source closure with a shared schema:

```bash
fnlp candidate source-int4 extract-batch documents.ndjson \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --schema extraction.schema.json \
  --memory-mib 8192 \
  --max-requests 1000 \
  --max-total-input-bytes 67108864 \
  --max-total-output-bytes 67108864 \
  > results.ndjson
```

Use `-` instead of the input filename for stdin. Add `--source-membership`
when the schema has `x-fnlp-source: "verbatim"` fields; those fields are bound
to each document's original bytes and retain matching source offsets. Schema
and source-membership validation establish structural and byte-level evidence;
semantic accuracy still requires task evaluation. Any non-null per-record
`task_args` is rejected before document tokenization, including an override
that repeats the shared schema.

A saved candidate snapshot can serve the same command:

```bash
fnlp candidate source-int4 extract-batch documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --schema extraction.schema.json \
  --memory-mib 8192
```

The expected digest must come from an independently trusted conversion record.
Keep `--group-width` consistent with that conversion. Source conversion also
accepts `--save-snapshot NEW_FILE`; an existing path is refused.

Every output line wraps a canonical inner event under `record` and carries
`protocol: "fnlp-candidate-int4-extract-batch-v1"`, the actual model-content
digest, group width, kernel and candidate provenance. Successful documents
emit `record.event: "doc"`; recoverable refusals emit `"doc_error"`. A drained
stream ends with `"run_complete"`, whose summary includes succeeded and failed
counts. **Whole-run success requires both `run_complete` and exit code 0.**
A run with any failed document returns a nonzero exit even after normal EOF.
Fatal errors emit `"run_error"` when the output is still writable; a partial
write stops output without appending another terminal frame.

`--max-input-bytes` and `--max-line-bytes` bound each document and transport
record. `--max-requests` counts all nonempty records, including flush controls
and malformed input. Native work, mask visits, checkpoints and total input/
output budgets span the entire run and do not renew at flush boundaries.
Memory admission includes the resident model, full context, preparation,
transport staging and guarded results. Execution is serial by default.
`--cohort-documents N` shares native decoder layers across independent
documents, and `--prefill-rows P` additionally packs known prompt positions.
Both schedules support `--max-selected-rows R`, which projects every legal
grammar row within the declared cap, including EOS. A complete legal set that
exceeds the cap fails without pruning or a dense retry. These options also
compose on `ner-batch`, `keyphrases-batch`, `summarize-batch`, and `answer-batch`.
See [selected INT4 rows](docs/int4-selected-rows.md) and
[structured cohorts](docs/int4-structured-cohorts.md) for limits and unrun
qualification gates. Blocking IO observes cancellation cooperatively. For
retained results and explicit resume, use the extraction-job surface below.

## Implemented candidate INT4 extraction jobs

`fnlp candidate source-int4 extract-job start|resume` connects the same
native schema/source extraction to the authenticated owned-job runner.
This candidate route requires both `metadata-store` and
`asupersync-runtime` on Linux x86-64 or AArch64. It accepts either the
explicit pinned source closure or an independently digest-pinned INT4 snapshot.

Prepare an existing protected job directory, a protected key file containing
exactly 32 random raw bytes, a random 128-bit job ID encoded as 32 lowercase
hexadecimal characters, and an immutable `JobLimits` JSON file. The command
requires explicit `--store-results` consent and creates neither the directory
nor the secret. See [owned job storage](docs/owned-jobs.md) for the existing
storage and verification contract.

```bash
fnlp candidate source-int4 extract-job start documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --schema extraction.schema.json \
  --memory-mib 8192 \
  --store-results \
  --job-dir /private/extraction-job \
  --job-id "$JOB_ID" \
  --key-file /private/extraction-job.key \
  --limits extraction-job-limits.json \
  --materialize
```

Use the same arguments with `resume` in place of `start` and provide the
**complete original NDJSON population**, including already committed items.
Inputs are retained in admitted memory during the invocation; the command does
not persist the population for future recovery. The protected journal binds
the original input bytes/order/IDs, exact shared schema and source policy,
actual model/group/strict-v2 identity, compiler settings, and lifetime limits.
Changing that contract refuses before replay or orphan-tail repair.
Non-null `task_args` and live-stream flush controls are rejected.

Each pending item is durably debited before native execution. Its result
frame is synchronized before the journal commits its pointer. Resume skips
committed ordinals, while work spent on interrupted attempts remains spent.
Uncommitted spool bytes or interrupted stages require the explicit
resume-only `--discard-uncommitted-tail` flag; authentication still happens
first. No failed task is retained as a successful result.

The limits file supplies all five native lifetime work counters plus mask
visits. Group-dependent INT4 dot counts are copied exactly into the existing
journal counter shape; use `JobWork::from_int4` with an actual group-aware
`Int4Work` quote when constructing limits through the library. Population,
attempt, stream and checkpoint allowances do not multiply or renew those
counters. This route's `--max-input-bytes` bounds each **complete NDJSON
envelope**, and immutable `max_input_bytes_per_item` must fit within it.
Memory admission includes the complete frozen population, journal and JSON
staging, both preparation lifetimes, resident model, full context and guarded
results; increase `--memory-mib` only within the host's available capacity.

Stdout contains a bounded metadata completion with
`protocol: "fnlp-candidate-int4-extract-job-v1"`, candidate provenance and
authenticated progress. Private output stays in the owner-only spool;
`--materialize` publishes verified ordered `materialized.ndjson` after all
items commit. Existing stored-job status, verification and materialization
remain available independently of model loading. A failed acknowledgement
does not imply rollback; inspect the protected job or resume explicitly.

Add `--compute-threads N` to extraction-job `start` or `resume` for a
persistent numerical row team. The accepted range is 1 through 64, including
the coordinator; one keeps the serial path. The admitted team spans the
complete invocation, pending items, durable commits and optional
materialization. Worker scratch and the process thread envelope are included
in admission before private IO, and all workers join before progress returns.
Add `--prefill-rows 1..64` to run bounded layer-major prompt morsels on the
same team. Coordinator prompt storage and fixed worker batch buffers are
admitted together before IO. Prompt width may change independently of worker
width on authenticated resume without changing results, attempts or lifetime
native/mask work.

Add `--max-selected-rows N` to project every grammar-legal output row, including
accepting EOS, under a fixed cap of 1 through 166144. A step whose complete
legal set exceeds the cap refuses without pruning or falling back. The
selected strategy and exact cap enter the authenticated job recipe; repeat
the original option on resume. Existing full-head job recipes remain unchanged
when it is omitted. Selection composes with the admitted CPU team, compact
schema/source input and retained-input replay, while keeping full KV/workspace
reservations and nonrenewable lifetime budgets. Selected completion metadata
adds only the public row cap. See [selected-row extraction](docs/int4-selected-rows.md)
for the CLI and `Int4ExtractionJobPlanner::with_selected_rows` library surface.

Worker width is physical scheduling metadata. An authenticated resume may
change it without changing the private recipe or renewing native work, mask
visits or attempts. Nonserial completion adds only `compute_schedule`; the
serial response shape is unchanged. Cancellation and the original deadline
remain authoritative through metadata staging and final write/flush.

Library callers select `NlpEngine::job_int4_extract_with_threads` for widths
2 through 64, or `job_int4_extract_layer_major_with_threads` to share those
workers with bounded prompt morsels. Existing serial entry points remain
available. Combined completion reports include both physical schedules.

Explicit `--input-encoding safe-bpe-v1` compacts the untrusted schema and
source while preserving their original bytes and excluding template controls.
Both segments share the per-record `--max-tokenizer-*` ceilings. One retained
ledger also spans every record, failed preparation and host transfer, bounded
by `--max-total-tokenizer-input-bytes`,
`--max-total-tokenizer-output-tokens`,
`--max-total-tokenizer-pair-checks` and
`--max-total-tokenizer-pair-bytes` (defaults 67108864, 4194304, 268435456
and 4294967296 respectively). These eight ceilings are authenticated in the
private recipe and must match on resume. Remaining work can tighten admission
without changing the identity of an otherwise successful plan.

Encoder workspace is included beside the owned population and native state.
Resume receives the same declared tokenizer allowance for its new invocation;
persisted native work, mask work and attempts remain spent. Compact encoding
can change model output and makes no quality or speed claim. Byte fallback
remains the default with its existing recipe and metadata shape. Library
callers opt in with `Int4ExtractionJobPlanner::with_document_encoding` and
explicit `SafeBpeWorkLimits` before opening the job.

The library entry point is `NlpEngine::job_int4_extract`, with a sealed
`Int4ExtractionJobPlanner`, charged resident model, caller-owned input,
explicit `SourceJobRequest`, and `JobHostLimits`. It uses one physical
blocking invocation and retains ownership through native cleanup and durable
publication. The command and API remain source-inventoried candidate features:
build, model-present correctness, crash and quality qualification are pending.

## Implemented candidate INT4 dimensional sentiment

`fnlp candidate source-int4 sentiment` scores **independent affect dimensions**
on the native grouped-INT4 engine. It uses the existing bounded typed sentiment
JSON contract, the source-conversion or independently pinned snapshot loader,
and the resource host. It requires the `asupersync-runtime` feature.

For example, save this request as `sentiment.json`:

```json
{
  "document": "The result was useful, although the delay was frustrating.",
  "axes": ["valence", "arousal", "dominance", "approach"],
  "policy": {
    "minimum_peak_weight_ppm": 600000,
    "maximum_normalized_entropy_ppm": 700000
  }
}
```

Then run it against pinned local conversion sources:

```bash
fnlp candidate source-int4 sentiment sentiment.json \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192 --group-width 128
```

Alternatively, use `--snapshot FILE --expected-model-sha256 HEX` with an
independent trusted content pin. `--save-snapshot NEW_FILE` on the source route
saves only after the complete sentiment plan passes all native work checks.
There is no automatic model selection, download or backend fallback.

Each axis has a distinct trusted prompt and complete five-bin candidate
language. The anchors are valence **negative → positive**, arousal **calm →
activated**, dominance **powerless → in control**, and approach **withdrawal →
approach**. Coordinates are normalized to `[-1,+1]`; serialized anchor
coordinates use integer milliunits `[-1000,+1000]`. Omitting `axes` requests all
four. Duplicate or unknown axes are rejected, and the result uses canonical
axis order. Source bytes remain exact, including Unicode and text resembling
control syntax; request JSON cannot override model identity, prompts, score
space, EOS, native work, or task budgets.

Every candidate includes its terminal EOS. Each scoring position uses the
**full vocabulary denominator**; all candidates and the named normalization
scope remain in the result. The engine runs each axis in its own native
session and clears logical KV between axes. Candidate weights normalize
separately within each dimension, so the result is not a joint emotion
distribution. It preserves the distribution mean, standard deviation,
normalized entropy, modal coordinate and explicit decision for every axis.
The supplied policy thresholds are uncalibrated cutoffs: a diffuse dimension
can abstain with no `estimate` while retaining its distribution. Omitting
`policy` uses zero minimum peak weight and maximum normalized entropy of
1000000. These quantities are not calibrated confidence or psychological
measurements.

All requested heads preflight before the first native forward. The existing
`--max-forward-positions`, `--max-projected-logits`, `--max-attention-pairs`,
`--max-dot-products`, and `--max-multiply-accumulates` ceilings bound the
**complete bundle**, including the actual group-dependent dot count; they
never renew for another axis. `--max-candidate-tokens` includes scored EOS.
`--context-tokens` bounds the largest live head, while memory admission prices
its full KV allocation, native scratch, two simultaneous preparation owners,
the full result and bounded serialization staging. Free-generation and
prefill controls are refused.

One `fnlp-candidate-int4-sentiment-v1` JSON response retains native
strict-quantized-v2 provenance, actual model/group identity, all dimensions,
complete work and rewind receipts. The hosted output guard and CLI preparation
charge survive writing and flushing. A failed head, cancellation or exhausted
budget returns no partial bundle and never turns into a successful abstention.
Public provenance omits the document, private prompts and local paths. The
whole-invocation deadline observes blocking IO cooperatively.

Library callers use `Int4SentimentPlanner::for_model`, its
`plan_with_control`, and `NlpEngine::execute_int4_sentiment` with
`Int4SentimentHostLimits`. Parser, admission and native fixtures are authored;
compilation, model-present correctness and quality qualification remain
pending controller-selected gates.

## Implemented candidate INT4 complete-document sentiment corpora

`fnlp candidate source-int4 sentiment-corpus` scores ordered complete documents
from `{id,text,task_args?}` NDJSON with one resident grouped-INT4 model. Each
document is losslessly partitioned using every selected axis's exact prompt
capacity. All chunks preflight before the document's first native forward,
and every axis and chunk must complete before its success frame is published.
The result retains original byte/scalar spans, independent per-chunk affect
distributions and the existing named scalar-weighted document aggregate.
Abstained chunks retain their descriptive distributions; the aggregate uses
the explicit coverage and peak/entropy policy. These quantities remain
uncalibrated and do not establish full-context equivalence or psychological
measurement.

`sentiment-corpus` and `sentiment-document-job start|resume` also accept
`--input-encoding safe-bpe-v1`, with the same four explicit tokenizer ceilings
as `sentiment-map`. Chunk sizes use actual compact token counts while preserving
the original source bytes, scalar coordinates and control-token exclusion.
Initial preparation and reconstruction for execution share one bounded ledger
per complete document attempt. Chunk probes, axes and native cohorts cannot
reset it; a tokenizer failure publishes no partial document. The existing
map receipt reports its deterministic per-pass work, while the private attempt
ledger includes both passes. Admission adds one encoder workspace, independently
of chunk and axis counts. Native work retains its separate whole-run and durable
lifetime limits. Retained jobs authenticate the encoding kind and every ceiling,
including retained-input replay; repeat them unchanged on resume. Byte fallback
preserves the existing recipe and output shape. Compact source input and pinned
snapshot reload are supported; compact `--save-snapshot` refuses before IO.

For example, save fixed settings as `affect-axes.json`:

```json
{
  "axes": ["valence", "arousal"],
  "policy": {
    "minimum_peak_weight_ppm": 600000,
    "maximum_normalized_entropy_ppm": 800000
  }
}
```

Supply the original documents as NDJSON:

```jsonl
{"id":"review-1","text":"The result was useful, although the delay was frustrating."}
{"id":"review-2","text":"The support team resolved the problem quickly."}
{"flush":true}
{"id":"review-1","text":"The next delivery arrived on time."}
```

```bash
fnlp candidate source-int4 sentiment-corpus reviews.ndjson \
  --defaults affect-axes.json --max-axes 2 --cohort-chunks 2 \
  --snapshot /data/nanbeige.group128.snapshot \
  --expected-model-sha256 "$TRUSTED_MODEL_CONTENT_SHA256" \
  --group-width 128 --memory-mib 16384 --context-tokens 2048 \
  --max-chunks 64 --max-chunk-bytes 4096 \
  --max-requests 1000 --max-total-input-bytes 67108864 \
  --max-total-output-bytes 67108864
```

Documents execute sequentially. Add `--compute-threads N` for one persistent
numerical output-row team across the complete stream, every chunk, axis and
flush. Widths 2..64 admit worker scratch once; width one preserves serial
execution. Byte and compact input keep their original allowances. Teams split
output rows while reusing one native cache, and cannot combine with explicit
chunk cohorts. Terminal `run_complete` follows physical worker join; optional
`compute_schedule` reports only the declared width. Explicit cohorts instead
share native decoder layers across independent chunk/axis sessions within the
current document. `--max-axes`
defaults to four and bounds **every** defaults selection and per-record
replacement. Its product with the declared cohort width must not exceed 64;
invalid geometry is refused before IO without clamping or fallback. The
example reserves four native rows. All native windows retain the resident
model and fit the declared simultaneous KV, scratch and task workspace;
there is no cross-document scheduling or measured speedup claim.

Without a defaults file, all four axes and the existing descriptive policy
are selected. When narrowing `--max-axes`, provide explicit compatible axes
in the defaults file. Missing or null `task_args` uses those fixed defaults.
A non-null override replaces complete `SentimentBatchArgs {axes,budget}`
within the host ceiling. It cannot change the run's policy, full-vocabulary
score space, EOS, model or prompts. Duplicate keys, duplicate/unknown axes,
unknown authority fields and incomplete replacements are rejected.

All five flags—`--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates`—bound the **entire invocation**. Document count,
chunk cohorts and flush controls never renew those allowances, and admitted
failed attempts retain their charges. `--max-checkpoints` and the deadline
also span the complete stream; blocking IO remains cooperative.
`--max-input-bytes` bounds each decoded original source, while
`--max-line-bytes` separately bounds encoded NDJSON, including JSON escapes.
`--max-result-bytes` bounds one complete native chunk;
`--max-retained-result-bytes` and `--max-map-result-bytes` bound the retained
frontier and full semantic document result. Output framing and every live
transport, default, plan, identity and native allocation are additionally
priced before input IO. These limits are admission ceilings, not a guarantee
that an arbitrary corpus fits.

Frames use `fnlp-candidate-int4-sentiment-corpus-v1`, with the ordered batch
event under `record`. Serial maps appear under `record.result`. Cohort runs
declare `chunk_schedule: "native_chunk_cohorts"` and `cohort_chunks`, and place
native window/projection statistics alongside the semantic map at
`record.result.output`. An exact `{"flush":true}` drains the current ID epoch
before IDs may be reused. Earlier completed documents remain usable after a
later error, but whole-run success requires **both `run_complete` and exit
status zero**. This live route does not provide durable resume.

Source conversion uses `--source-dir` and `--source-manifest`; an explicitly
requested `--save-snapshot` follows fixed model/default/envelope admission and
can remain after a later row is rejected. The route requires
`asupersync-runtime` and rejects sampled sentiment, focus presets, generation
controls, `--prefill-rows` and `--cohort-heads`.

Library callers use `Int4SentimentDocumentBatchPlanner`, its explicit
`with_max_axes` and `with_chunk_cohorts` controls, and
`NlpEngine::batch_int4_sentiment_documents` with owned reader/writer and
`CorpusLimits`. `int4_sentiment_document_corpus_requirements` quotes the
complete hosted envelope before IO. Model-free regression sources and an
explicitly ignored full-model fixture cover strict controls, declared memory,
serial/cohort equivalence with standalone maps and work exhaustion across
flush. Compilation, native parity and task quality remain subject to their
separate controller validation gates.

## Implemented candidate INT8 sampled sentiment

`fnlp candidate sentiment-sampled` generates independent score-and-explanation
samples for valence, arousal, dominance and approach on a local current-candidate
INT8 artifact. Each sample has an explicit seed address, exact JSON grammar,
integer score in `[-100,100]`, bounded nonempty explanation and scored terminal
EOS. The complete result retains every sample and per-axis descriptive aggregates.

The command requires `--model`, `--memory-mib` and a 64-digit lowercase hexadecimal
`--seed`. Whole-bundle native work, grammar masks, sampler, KV, preparation and
output are admitted before weights load. Byte-preserving source encoding is the
default; explicit `--input-encoding safe-bpe-v1` and `--prefill-rows 1..64` add
compact source encoding and bounded layer-major prompts. By default samples start
with fresh logical KV. Explicit `--reuse-prefill` on all six one-request,
resident and durable sampled routes retains the current axis's private prompt prefix
inside one session and replays its final token for later independent samples.
It composes with prefill and persistent workers, preserves semantic draw addresses,
keeps conservative cold-work admission and reports actual per-sample work.
An incomplete or invalid sample prevents complete-bundle success.

All six INT8 sampled routes also accept explicit `--max-selected-rows N`.
The output head evaluates every grammar-legal token, including accepting EOS,
and uses the existing seeded sampler with unchanged semantic draw addresses.
The cap refuses oversized legal sets without pruning or hidden fallback.
Selected head-work admission and actual row receipts compose with prompt
prefill, persistent teams and supported prefix reuse; native KV, sampler and
mask reservations remain complete. Document populations retain exact source
coverage, and durable recipes authenticate the projection policy on resume.
See [exact legal-row sampling](docs/native-sampled-sentiment-int8.md#exact-legal-row-sampling)
for cap selection and the distinction between reduced structural work and
pending model/performance qualification.

Use the [INT8 sampled sentiment guide](docs/native-sampled-sentiment-int8.md) for
the input format, invocation, library APIs and exact limits. Generated variation
is not calibrated confidence, and explanations remain unverified. Compilation,
executable regression, native-model and quality qualification are still pending
under the controller gates.

### Durable INT8 sampled populations

`fnlp candidate sentiment-sampled-job start|resume` retains complete sampled
bundles in an authenticated owned job. It freezes the actual seed, sampling,
grammar, encoding, prefill and work policy; skips committed records on resume;
and keeps failed-attempt charges across interruptions. Explicit input spooling
allows authenticated replay without reopening the original population.
One resident model and an optional persistent INT8 team serve pending records.
Explicit `--reuse-prefill` reuses each current item's private axis prompt across
independent samples and composes with bounded prompt prefill and selected legal
rows. Repeat that flag on resume: the authenticated recipe binds the schedule,
and every attempt still charges its full cold native and mask allowance.
Stdout is metadata only; result retention and ordered materialization are explicit.
See [durable sampled populations](docs/native-sampled-sentiment-int8.md#durable-sampled-populations)
for setup, privacy, limits and APIs. Executable and real-model qualification
remain pending controller gates.

### Complete-document INT8 samples

`fnlp candidate sentiment-sampled-map` extends sampled sentiment to a complete
UTF-8 document. It losslessly partitions the source into context-sized chunks,
plans every requested sample before the first model forward, and retains all
chunk samples, explanations and original byte/scalar spans. Document replicates
pair each sample ordinal across chunks and weight scores by original Unicode
scalar count; the result includes exact weighted numerators and descriptive
aggregates.

The task, hosted and CLI paths share nonrenewable document work, tokenizer,
mask and output limits. Explicit compact encoding, bounded prompt prefill and
persistent INT8 workers compose with the same document plan. Failed chunks
cannot produce a completed document. See the
[complete-document usage and API guide](docs/native-sampled-sentiment-int8.md#complete-document-sampled-maps).

`sentiment-sampled-document-job start|resume` also accepts `--reuse-prefill`.
It reuses only each current chunk/axis prompt, authenticates the complete
document and nested execution modes, and retains full cold work charges for
every attempted document. A failed chunk leaves the document uncommitted;
resume preserves prior charges and the original sample addresses. Both
original-population and explicitly retained-input replay use this contract.

### Resident and durable complete-document populations

`fnlp candidate sentiment-sampled-corpus` applies the complete-document
estimator to ordered NDJSON while retaining one model, compiler and native
context. Stable record IDs preserve sample addressing; all chunks must finish
before a document succeeds. Native and mask flags cover the entire population,
with optional `--max-document-*` limits for individual documents.
Compact tokenizer work spans the invocation, and final completion waits for
physical worker join.

`fnlp candidate sentiment-sampled-document-job start|resume` adds
authenticated durable execution with original or explicitly retained input.
Its actual-planner recipe binds sampling, source, document limits and prefill;
the journal retains failed-attempt debits across resume. All five native work
counters and mask visits remain exact lifetime ceilings. Results require
explicit retention, stdout is verified metadata, and materialization waits for
every item to commit. See the [population and resume guide](docs/native-sampled-sentiment-int8.md#complete-document-resident-populations)
for commands, storage options, per-document versus lifetime limits, library APIs
and pending execution gates.

## Implemented candidate sampled sentiment

`fnlp candidate source-int4 sentiment-sampled` implements independent seeded
score-and-explanation generations for any subset of valence, arousal,
dominance and approach. Each requested sample produces a grammar-constrained
integer score in `[-100,100]` and a bounded, nonempty justification. The result
retains every sample and reports mean, median, minimum, maximum and population
standard deviation per axis. These describe generated-score variation; they
are not calibrated confidence intervals or psychological measurements.

The command requires an explicit `--seed`, local source inputs or a pinned
snapshot, and a declared memory budget. Native work, masks, output storage and
the deadline apply to the complete axis-by-sample bundle. A failed generation
returns no partial bundle. This is a separate candidate route with its own
versioned prompt and sampler; existing distribution sentiment is unchanged.
See [sampled sentiment usage and limits](docs/native-sampled-sentiment-int4.md)
for commands, result fields, reproducibility, admission and validation status.

Every sampled route described here accepts explicit `--max-selected-rows N`,
from 1 through 166144. It projects the complete grammar-legal set, including
accepting EOS, before applying top-k/top-p sampling; an over-cap step refuses
without pruning, fallback or retry. Semantic sample addresses stay fixed,
while the exact cap binds execution and authenticated resume. Full native,
sampler, KV and output memory stay reserved. The option composes with compact
input, CPU teams, serial layer-major prefill and private prefix reuse; selected
metadata adds only the public row cap. Repeat the cap on durable resume.
See [selected sampled output rows](docs/native-sampled-sentiment-int4.md#selected-output-rows)
for all six command families and the separate model-parity/performance gates.

`sentiment-sampled-map` extends independent sampled scoring to complete
documents that exceed one native context. It prepares every lossless source
chunk before inference, gives repeated equal-text chunks distinct private draw
addresses, and retains every complete score/explanation bundle with original
byte/scalar spans. Document replicate `j` is the exact scalar-weighted sum of
the chunks' `j`-th integer scores divided by the complete source scalar count.
Its mean, median, range and population standard deviation describe those
replicates; they do not establish full-context equivalence or calibrated
confidence. One native/mask/tokenizer allowance covers the complete map, with
serial, persistent-worker, layer-major and within-chunk prompt-reuse routes.
See [complete sampled documents](docs/native-sampled-sentiment-map-int4.md)
for invocation, estimator semantics, ownership and validation limits.

`sentiment-sampled-corpus` applies that complete-document estimator to ordered
`{id,text,task_args?}` NDJSON with one resident model, vocabulary and native
allocation. Optional `task_args` selects axes and may tighten the task budget;
the seed, sampler and complete-document policy remain fixed. Each successful
record retains every source chunk and document replicate. All five native
work ceilings and the mask allowance cover the entire stream, including
failed admitted attempts; a drained `{"flush":true}` resets only the ID epoch.
The same item and policy reproduce the same addressed samples independently
of input order or flush placement. Serial execution, persistent CPU workers,
layer-major prompts, compact input and private within-chunk prefix reuse are
explicit options. Require `run_complete` and exit status zero for whole-run
success. This route is a candidate and has no measured throughput or quality
qualification.

The optional `--max-document-forward-positions`,
`--max-document-projected-logits`, `--max-document-attention-pairs`,
`--max-document-dot-products`, `--max-document-multiply-accumulates` and
`--max-document-mask-node-visits` separately bound one complete document,
including all of its chunks, axes and samples. Each value must be positive
and fit the corresponding whole-stream ceiling; omitted values use that
ceiling. This lets a large corpus reserve work for many documents while
refusing an individual document that would consume too much of the run.
Prompt-planning memory follows the document limit, so increasing a run total
with an explicit document limit keeps the same per-document reserve.
Neither failed documents nor flush controls replenish the whole-run ledger.

```bash
fnlp candidate source-int4 sentiment-sampled-corpus documents.ndjson \
  --snapshot /private/model.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 32768 --seed "$SEED_HEX" --samples 4 \
  --max-chunks 64 --max-chunk-bytes 4096 --input-encoding safe-bpe-v1 \
  --compute-threads 4 --reuse-prefill --max-requests 1000 \
  --max-document-forward-positions 131072 --max-document-mask-node-visits 32000000000 \
  --max-total-input-bytes 67108864 --max-total-output-bytes 268435456
```

The one-document command, resident `sentiment-sampled-batch` stream, and durable
`sentiment-sampled-job` accept `--reuse-prefill`. Each document/axis prefills once, then later independent
samples recompute the final prompt token using the retained causal prefix.
Reuse works with serial execution, a persistent CPU team, or serial layer-major
prefill. Sample addresses and conservative cold-work reservations stay fixed;
complete results report actual executed work. No prefix crosses a document or
axis boundary. Durable jobs authenticate this policy and require the same flag
on resume; measured speedup remains a separate validation gate.

`sentiment-sampled-job start|resume` adds explicit durable populations with the
same native sampler. It authenticates the original seed, complete settings,
model, ordered inputs and lifetime work before recovery; committed bundles are
skipped and failed attempts remain charged. Results stay in the protected
spool, with metadata-only stdout and optional retained-input replay. Serial,
persistent-worker and layer-major prompt routes share this contract. See
[durable sampled jobs](docs/native-sampled-sentiment-int4.md#durable-sampled-populations)
for complete start/resume commands and required storage limits.

`sentiment-sampled-document-job start|resume` adds the complete-source estimator
to that durable contract. One committed item contains every original source
chunk, all independent sample bundles and the scalar-weighted document
replicates. The authenticated recipe also binds chunk limits, the reducer,
encoding and private prefix reuse. A failed chunk leaves the document
uncommitted; earlier complete documents stay committed. Whole-document native
and mask attempt charges remain spent across restart. All-chunk preparation,
complete-result staging and retained-input memory are admitted before the key,
model or population opens. This route requires `metadata-store` and
`asupersync-runtime` on Linux x86-64/AArch64.

Use the [existing durable limits format](docs/native-sampled-sentiment-int4.md#lifetime-work-and-storage-limits),
sized for complete documents: `max_result_bytes` must cover
`--max-map-result-bytes` and the per-chunk `--max-result-bytes` ceiling.
Each `max_work` axis must cover the complete-document work flags, including
`--max-mask-node-visits`; the single-context example's smaller values need
adjustment. With a pinned snapshot, protected job directory/key, random job ID,
explicit sampling seed and an appropriate `$DOCUMENT_LIMITS` file:

```bash
sampled_document_job_args=(
  --snapshot "$SNAPSHOT" --expected-model-sha256 "$MODEL_SHA256"
  --memory-mib 32768 --seed "$SAMPLING_SEED" --samples 4
  --max-input-bytes 1048576 --max-chunks 64 --max-chunk-bytes 4096
  --max-result-bytes 1048576 --max-map-result-bytes 16777216
  --input-encoding safe-bpe-v1 --compute-threads 4 --reuse-prefill
  --store-results --job-dir "$JOB_DIR" --key-file "$JOB_KEY_FILE"
  --job-id "$JOB_ID" --limits "$DOCUMENT_LIMITS"
)

fnlp candidate source-int4 sentiment-sampled-document-job start ./documents.ndjson \
  "${sampled_document_job_args[@]}" \
  --spool-input --max-retained-input-mib 64 --materialize

fnlp candidate source-int4 sentiment-sampled-document-job resume \
  "${sampled_document_job_args[@]}" \
  --use-retained-input --max-retained-input-mib 64 --materialize
```

Resume repeats the same semantic flags and skips already committed documents.
Without input retention, pass the complete original population to both commands.
Stdout contains metadata; verified private results stay in the protected spool
and are materialized only after the complete population commits. The map route
accepts source conversion or pinned snapshots and refuses `--save-snapshot`.

## Implemented candidate compact faithfulness maps

`fnlp candidate source-int4 faithfulness-map` accepts
`--input-encoding safe-bpe-v1` for sources larger than one native context.
It uses actual compact token counts for source chunks, while retaining exact
UTF-8 source bytes and original byte/scalar evidence coordinates. Claim-capacity
preparation, rejected size probes, final chunks and evidence windows share
one tokenizer allowance. All four ceilings and consumed work are bound to the
completed map. One encoder workspace is admitted beside retained plans, in
serial or native chunk-cohort execution. Compact maps accept pinned sources or
snapshot reload and refuse `--save-snapshot`, which would introduce a second
preparation. Byte fallback retains its existing behavior. See the
[complete-source faithfulness guide](docs/native-faithfulness-map-int4.md).

## Implemented candidate complete-source faithfulness corpora

`fnlp candidate source-int4 faithfulness-corpus` checks ordered
`{id,text,task_args:{claim}}` NDJSON with one resident model and a required
fixed `--policy FILE`. `text` is the complete original source, including any
counterevidence. The command losslessly partitions each source, preserves its
exact claim and retains every chunk's NLI scores and original-coordinate
evidence before publishing one complete result.

The existing `faithfulness-map` semantics now cover an entire retrieval or
generation log. All five work ceilings apply across the whole live stream,
including admitted failed attempts and flush boundaries. Explicit
`--cohort-chunks N` shares layers within a document and preflights every actual
ragged window against the 64-head limit. No evidence is dropped and no
oversized cohort silently changes its schedule. Whole-run success requires
`run_complete` plus exit zero.

`fnlp candidate source-int4 faithfulness-document-job start|resume` provides
explicit retained results and authenticated resume for the same population.
Every original source and claim, fixed policy, map schedule, model and exact
work lifetime authenticate before pending records run. Committed records are
skipped and failed attempts retain their work debits. Stdout contains only
progress metadata; explicit materialization publishes private results after
all documents commit.

Both population commands accept `--compute-threads N`. Width `1` keeps serial
execution; widths `2..64` reuse one numerical output-row team across every
source, claim, chunk and evidence head in the invocation. The process admits
worker scratch once before private input IO, retains charged IO through drain,
and publishes terminal corpus completion only after physical worker join.
Teams cannot combine with `--cohort-chunks`, including an explicit chunk width
of one. Byte fallback remains the default input encoding.

Both commands also accept `--input-encoding safe-bpe-v1` with all four explicit
tokenizer work ceilings. Each document attempt carries one allowance through
preparation and execution reconstruction, including all chunk probes, exact
claim encodings and independent evidence windows. One transient encoder
workspace is admitted for the invocation. Source bytes, claim bytes and
evidence coordinates remain exact; compact prompts can change judgments.
The full policy authenticates durable resume and appears in output provenance.
Byte-mode recipes and output keep their prior encoding, and compact snapshot
saving is refused before private IO. See the population guide for the distinct
tokenizer, native-work and lifetime limits.

Physical worker width is excluded from durable recipes, so an explicit resume
may change it without renewing work or attempts. The original policy, evidence
head cap and chunk schedule remain authenticated. Optional `compute_schedule`
metadata describes only the declared physical width; complete-source verdicts,
evidence, coordinates and work accounting retain their existing contracts.

Library callers use `Int4FaithfulnessDocumentJobPlanner` and
`NlpEngine::job_int4_faithfulness_document`, reusing the corpus processor.
The team variants are `batch_int4_faithfulness_documents_with_threads` and
`job_int4_faithfulness_document_with_threads`; the process thread envelope must
admit the selected width. Source regression definitions cover lifecycle and
recipe invariance. Compilation, executable tests, native parity and measured
performance remain pending controller DSR qualification.
See the [faithfulness population guide](docs/native-faithfulness-populations-int4.md)
for CLI and library contracts, explicit policy examples, memory boundaries
and pending executable/native qualification gates.

## Implemented candidate INT4 judgment

`fnlp candidate source-int4 judge` runs **pairwise, rubric and faithfulness**
judgment on the native grouped-INT4 engine. It uses the existing typed judge
request contract and requires `asupersync-runtime`, explicit source or
independently pinned snapshot input, and a process memory ceiling.

All three modes also accept `--input-encoding safe-bpe-v1`. Untrusted source,
claim, criterion and answer bytes remain exact and exclude template controls.
Faithfulness evidence windows are encoded independently from their original
UTF-8 spans; compact token IDs are never indexed by byte offsets. One tokenizer
ledger covers every encoding operation in the complete judgment. Its explicit
`--max-tokenizer-input-bytes`, `--max-tokenizer-output-tokens`,
`--max-tokenizer-pair-checks` and `--max-tokenizer-pair-bytes` limits are
separate from request bytes, per-head context and native work. One encoder
workspace is admitted before private input IO. Compact operation supports the
existing serial, prompt-prefill, head-cohort and persistent-team schedules,
with their existing combination restrictions. Output reports the exact policy
and consumed tokenizer work; byte-mode output remains unchanged. Compact input
changes prompt tokens and does not establish output parity, task quality or a
speedup. Source input, snapshot saving after the single preparation, and pinned
snapshot reload use the same prepared-plan route.

For example, save this pairwise request as `judge.json`:

```json
{
  "mode": "pairwise",
  "criterion": "Prefer the answer that directly addresses the question.",
  "a": "The office opens at nine.",
  "b": "The office is a large building.",
  "policy": {
    "minimum_margin_milli": 100,
    "maximum_order_disagreement_milli": 1000
  }
}
```

```bash
fnlp candidate source-int4 judge judge.json \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192 --group-width 128
```

Use `--snapshot FILE --expected-model-sha256 HEX` for reload with an independent
trusted model-content pin. The source route also accepts `--save-snapshot NEW_FILE`;
saving starts only after the complete judgment passes native work and context
admission. `--kernel ID` explicitly selects an available integer kernel; the
default is scalar and an unsupported selection is refused.

The request's `mode` selects one complete judgment:

- **Pairwise:** `criterion`, `a`, `b`, and an explicit policy. Both presentation
  orders are scored and the shared finalizer averages their log-odds margins.
  `minimum_margin_milli` and `maximum_order_disagreement_milli` are milli-log-odds
  thresholds, not probability weights. Insufficient margin or excessive order
  disagreement produces an explicit uncalibrated abstention.
- **Rubric:** `document`, `rubric`, and an explicit policy. The rubric carries
  `schema_version`, `revision`, `declared_origin_digest`, `scale_maximum`, and
  criteria with `id`, `description`, and positive `weight`. Every criterion
  completes before aggregation. The policy specifies `minimum_peak_weight_ppm`
  and `maximum_normalized_entropy_ppm`. Caller-declared rubric provenance does
  not establish publisher authentication or qualification.
- **Faithfulness:** `source`, `claim`, and an explicit policy containing
  `minimum_candidate_weight_ppm`, `minimum_margin_milli`, `evidence_window_bytes`,
  `max_evidence_windows`, and `max_evidence_spans`. The complete source must fit;
  it is judged together with every deterministic evidence window. A single
  window covering the whole source shares that one head. Evidence retains
  independently checked original byte/scalar spans and exact quotes. Conflicting
  evidence can abstain. This is an uncalibrated model judgment, not a factuality
  certificate or independent proof from a second reader.

Every candidate includes scored terminal EOS and uses the full vocabulary
denominator. Source text remains byte-preserving; the request cannot supply
model identity, prompt templates, score-space overrides, work receipts or task
budgets. Each head starts with clean logical KV, and all heads preflight before
the first forward. `--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products`, and `--max-multiply-accumulates`
bound the entire judgment. Limits never renew for another order, criterion or
window. Memory admission prices full resident KV, scratch, both preparation
owners, the complete result and publication staging. Generation and prefill
controls are refused.

The one `fnlp-candidate-int4-judge-v1` response preserves the selected mode,
strict-quantized-v2 profile, actual model/group identity, every native result,
and complete work/rewind accounting. Private input and local paths are omitted
from provenance; faithfulness quotes remain intentional result content.
Execution failure publishes no partial judgment. Output and preparation guards
remain alive through bounded serialization, writing and flushing, and writer
failures are reported. Blocking IO observes the overall deadline cooperatively.

Library callers use `Int4JudgePlanner::for_model`, `plan_with_control`, and
`NlpEngine::execute_int4_judge` with `Int4JudgeHostLimits`. Compilation,
model-present execution and quality qualification remain pending the authorized
controller gates.

## Implemented candidate INT4 scoring batches

`fnlp candidate source-int4 score-batch --task classify|sentiment|judge` runs
ordered finite-scoring requests through **one resident grouped-INT4 model and
serial, persistent CPU-team or explicit cross-document cohort execution**. The command requires `asupersync-runtime`, explicit
source or independently pinned snapshot input, and a process memory ceiling.
The selected task remains fixed for the whole invocation.

Classification, sentiment and judgment accept `--input-encoding safe-bpe-v1`.
Each record gets one cumulative byte/token/pair-check/pair-byte budget.
Classification shares it across document and label metadata; sentiment reuses
the encoded document across axes; judgment shares it across pairwise data,
rubric criteria and independently encoded faithfulness evidence windows.
Actual prompt lengths determine context and native work. Explicit
`--max-tokenizer-input-bytes` and `--max-tokenizer-output-tokens` can price
repeated preparation separately from the transport's source-byte cap and each
head's native context. Their defaults remain `--max-input-bytes` and the
per-head prompt capacity. One encoder workspace is admitted beside retained
plans, independently of record count, cohort width or worker count. Tokenizer
limits apply to each complete record; transport, checkpoint, deadline and
native-work limits still cover the entire invocation. The policy is fixed for
the stream and appears on every frame, including empty-stream completion.

For classification, save shared settings as `labels.json`:

```json
{
  "labels": [
    {"id": "complaint", "description": "Reports a problem or dissatisfaction."},
    {"id": "question", "description": "Asks for information or assistance."}
  ],
  "mode": "exclusive",
  "policy": {
    "minimum_candidate_weight_ppm": 600000,
    "minimum_margin_ppm": 100000
  }
}
```

Use ordinary bounded NDJSON records in `documents.ndjson`:

```jsonl
{"id":"case-1","text":"The replacement arrived damaged."}
{"id":"case-2","text":"When does the office open?"}
{"flush":true}
{"id":"case-1","text":"How can I change the delivery address?"}
```

```bash
fnlp candidate source-int4 score-batch documents.ndjson \
  --task classify --defaults labels.json \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192 --group-width 128 \
  --input-encoding safe-bpe-v1 \
  --max-requests 1000 --max-total-input-bytes 67108864 \
  --max-total-output-bytes 67108864
```

Use `-` or omit the input path for stdin. Replace the two source flags with
`--snapshot FILE --expected-model-sha256 HEX` for read-only reload with an
independent trusted model-content pin. `--save-snapshot NEW_FILE` on the source
route begins only after shared defaults and the model-bound task factory have
been admitted. Records are still planned incrementally; a complete saved model
remains if a later record fails. There is no download, automatic model selection
or backend fallback.

Shared defaults are a bounded private JSON file, with duplicate keys and unknown
fields rejected. They contain task settings and receive the CLI-owned task
budget; they cannot provide a document, budget, model or execution identity.

| Fixed task | Shared defaults | Meaning of each record's `text` |
| --- | --- | --- |
| `classify` | `labels`, optional `mode` and `policy`; defaults are optional if each record provides its complete typed arguments | The document scored against every label |
| `sentiment` | Optional `axes` and `policy`; omission requests all four axes with the existing default policy | The document scored independently on the requested affect dimensions |
| `judge` | Pairwise `mode`, `criterion`, `b`, `policy`; rubric `mode`, `rubric`, `policy`; or faithfulness `mode`, `claim`, `policy` | Candidate A, the rubric document, or the complete faithfulness source, respectively |

A record may supply `task_args`. A non-null object replaces the **complete**
shared arguments; it does not merge selected fields. It uses the existing
typed `ClassificationBatchArgs`, `SentimentBatchArgs` or `JudgeBatchArgs`
contract, including its task budget, which cannot exceed the run's host
authority. Omitted or null `task_args` uses the shared defaults. Classification
and judgment without either source of complete arguments produce a per-item
planning error. Sentiment axes may vary per record, but its scoring mode,
terminal EOS and policy remain fixed by the run. A record cannot switch the
selected task family, replace prompt templates or choose another model.

Every candidate includes scored terminal EOS and uses the full vocabulary
denominator. Classification retains every label; sentiment retains independent
dimension distributions and decisions; judgment retains both pairwise orders,
all rubric criteria, or the whole-source and evidence-window heads. Every head
of one item preflights before its first native forward. Logical KV is cleared
between heads and items. Failed execution never becomes a successful abstention.
Execution is serial by default. `--cohort-heads N` explicitly shares native
layer-major work across complete documents, and `--cohort-documents N` bounds
the buffered record window. Alternatively, `--compute-threads N` admits one
persistent output-row team with `N - 1` workers and one coordinator, for widths
2 through 64. That team and native engine span every document, scoring head and
flush. Complete row arithmetic and within-row order remain the serial kernel's;
causal state, full-vocabulary scoring and task finalization stay on the
coordinator. Compact classification, sentiment and judgment work with these routes.
`--prefill-rows 1..64` processes each head's prompt in bounded
layer-major morsels with one admitted workspace reused across records and
heads. Prompt morsels can share the persistent CPU team; every worker's fixed
batch capacity is admitted alongside the coordinator's prompt workspace.
Cross-document cohorts remain separate and refuse either combination before
private IO. Finite candidate scores and EOS remain
unchanged, with the same cumulative native work authority. Generation and
sampling controls are refused.

```bash
fnlp candidate source-int4 score-batch documents.ndjson \
  --task classify --defaults labels.json \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 8192 --compute-threads 4 --prefill-rows 4 \
  --input-encoding safe-bpe-v1
```

The selected workers and reusable row buffers are included in the process
thread envelope and memory admission before private IO. Worker buffers add to
the ordinary scoring-stream quote; they do not replace resident model, KV,
preparation or transport charges. OS thread stacks and RSS remain outside the
modeled payload quote. Library callers use `batch_int4_scored_with_threads`
or `batch_int4_scored_layer_major_with_threads` with a compatible installed
child-thread envelope. Row count and thread count change the physical
schedule, not the task identity, candidate language or native work allowance.

Team streams stage the terminal `run_complete` within the existing cumulative
output ceiling and publish it only after every worker joins. The final write
and flush still execute inside the original tracked invocation, deadline,
checkpoint ledger and re-entry guard. A failed or partial terminal delivery is
never retried. Earlier item output remains ordered and flushed normally.

The five native work flags, `--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products` and `--max-multiply-accumulates`,
bound the **entire stream**. Another item or flush does not renew them, and
increasing `--max-requests` grants no additional compute. Every complete plan
must fit both its per-item ceiling and the remaining invocation ledger before
execution. Work accounting includes actual group-dependent dot products.
`--max-checkpoints` and the overall deadline are likewise finite for the
invocation; blocking reads and writes observe cancellation cooperatively.

The default transport accepts at most 1000 nonempty records and 64 MiB each of
input and output. `--max-requests` includes malformed records and flush controls.
Input accounting includes discarded oversized lines, blank lines and line
terminators. `--max-line-bytes` defaults to 1 MiB and cannot exceed 4 MiB;
`--max-input-bytes` separately bounds each decoded document. `--max-result-bytes`
bounds each complete scored result, with transport and candidate framing priced
separately. Memory admission includes the full resident KV allocation, native
scratch, both preparation owners, bounded transport copies, retained defaults
and output staging. Compact execution additionally reserves one transient
encoder workspace alongside all retained plans and the cohort lookahead;
the CLI and host use the same policy-specific quote. A hosted output guard
remains alive through delivery of each complete result.

Each result, error, flush or terminal event carries
`fnlp-candidate-int4-score-batch-v1` candidate provenance with actual model,
group, kernel and optional snapshot metadata. Compact requests also publish the
complete `input_encoding` policy on every event, including flush and completion;
byte-fallback events omit it. Explicit teams add `compute_schedule` with the
schedule version and declared thread width; serial events omit that field.
This is schedule provenance, not a speedup or parity certificate. The inner native record is
wrapped without reserializing its numbers. Private paths and prompts are omitted
from provenance; labels and evidence quotes remain intentional result content.
A complete event is flushed before the next record is read. IDs may be reused
only after a completed `{"flush":true}` boundary. Earlier completed results
remain usable if a later item fails, but whole-run success requires both the
`run_complete` record **and exit status zero**. A fully drained stream containing
rejected items still exits unsuccessfully. This command provides no durable
resume protocol and makes no accuracy or calibrated-confidence claim.

Library callers wrap an existing model-bound `Int4ClassificationPlanner`,
`Int4SentimentPlanner` or `Int4JudgePlanner` in `Int4ScoredBatchPlanner` with
`Int4ScoredBatchLimits`, then call `NlpEngine::batch_int4_scored` with owned
reader/writer and `CorpusLimits`. The task trait is sealed to these three
native planners. For compact classification or sentiment, set the planner's
document encoding and use `Int4ScoredBatchPlanner::new_with_document_encoding`;
the host admits its `encoding_workspace_bytes()` in addition to retained
preparations. `Int4ScoredCohortMemoryLimits::requirements_with_document_encoding`
provides the matching pure window quote. The ordinary constructor keeps its
byte-only contract for existing composed and durable-job callers. CLI, native
ledger and host fixtures are authored; compilation,
model-present execution and quality qualification remain pending the authorized
controller gates.

## Implemented candidate INT4 compact complete-document classification

`fnlp candidate source-int4 classify-map` accepts explicit
`--input-encoding safe-bpe-v1` for exclusive and independent multi-label
classification. It selects chunks using their actual compact token counts,
while preserving every original source byte and scalar coordinate. This can
fit more prose into each context and reduce the number of chunk evaluations;
the changed tokenization and chunk boundaries can also change model scores.
Serial execution and `--cohort-chunks` use the same complete semantic result
contract, with every chunk planned before the first native forward.

One tokenizer allowance covers label-capacity preparation, every attempted
chunk boundary (including oversized probes), and all final chunk/head plans.
`--max-tokenizer-input-bytes`, `--max-tokenizer-output-tokens`,
`--max-tokenizer-pair-checks` and `--max-tokenizer-pair-bytes` bound that complete
operation. They are separate from source size, context, native work and output
ceilings. Exhaustion refuses the whole document. Compact results include the
exact encoding policy and consumed work, and verification binds the original
source spans and actual token counts to the prepared result. CLI and hosted
admission reserve the bounded encoder workspace beside all retained plans.

Both encodings verify completed results against the exact original request,
planning limits and compiled model identities. Private seals also detect
changes to returned scores, aggregates and cohort execution counters. The
seals are omitted from JSON and debug output; streaming request hashing uses
cooperative cancellation checks and requires no second source-sized buffer.

The default remains byte fallback with its existing output shape. Compact
maps support pinned source inference and digest-pinned snapshot reload;
`--save-snapshot` is refused before IO because its separate planning pass would
renew tokenizer work. Corpus and durable document jobs accept the same explicit
compact policy, with the per-document attempt accounting described below. See
the [complete-document classification guide](docs/native-classification-map-int4.md)
for limits, hosted APIs and examples. Regression sources cover cumulative
budgets, cancellation, source coverage, result verification, memory admission
and serial/cohort equivalence. Rust compilation, test execution and model
qualification remain pending the repository-required DSR checkpoint.

## Implemented candidate INT4 complete-document classification corpora

`fnlp candidate source-int4 classify-corpus` applies complete-document
classification to ordered `{id,text,task_args?}` NDJSON while retaining one
grouped-INT4 model for the entire stream. Add `--compute-threads N` to keep one
persistent numerical output-row team across every document, chunk, label head
and flush. Widths 2..64 admit worker scratch once before private IO; width one
preserves serial execution. Teams support byte fallback and explicit compact
input, and cannot combine with `--cohort-chunks`. Terminal `run_complete`
follows physical worker join. Optional `compute_schedule` provenance records
the declared width without changing inner result bytes or work allowances. Each document is
losslessly partitioned according to its exact label prompts and context
capacity. Every chunk is planned before that document's first native forward;
the completed result retains the original byte/scalar spans, complete chunk
scores and a separate scalar-weighted aggregate. Exclusive classification and
independent multi-label classification preserve their existing finalizers and
coverage/abstention policy. The aggregate remains uncalibrated and does not
claim equivalence to scoring the source in one larger context.

Both `classify-corpus` and `classify-document-job start|resume` accept
`--input-encoding safe-bpe-v1` and the four tokenizer ceilings used by
`classify-map`. Source text and label metadata retain exact bytes and exclude
template-control tokens. Each complete-document attempt carries one bounded
tokenizer ledger through initial preparation and reconstruction for execution;
chunk probes, label heads and reconstruction cannot replenish it. A document
that exceeds any tokenizer allowance fails before its native forward. The
reported map work remains the exact execution-plan work, while private attempt
accounting includes both preparations. Native corpus and durable lifetime work
remain separately cumulative. One encoder workspace is added to admission,
independent of chunk count or cohort width. Compact snapshot saving is refused;
pinned source input and independently pinned snapshot reload are supported.
Durable jobs authenticate the encoding kind and every ceiling, including on
retained-input replay; repeat the policy unchanged on resume. Byte fallback
remains the default and preserves existing byte-mode job recipes and output.

Use the same private `labels.json` and NDJSON envelope shown above:

```bash
fnlp candidate source-int4 classify-corpus documents.ndjson \
  --defaults labels.json \
  --snapshot /data/nanbeige.group128.snapshot \
  --expected-model-sha256 "$TRUSTED_MODEL_CONTENT_SHA256" \
  --group-width 128 --memory-mib 16384 --context-tokens 2048 \
  --max-chunks 64 --max-chunk-bytes 4096 \
  --max-requests 1000 --max-total-input-bytes 67108864 \
  --max-total-output-bytes 67108864
```

These flags are admission ceilings, not a guarantee that an arbitrary corpus
fits. `--max-input-bytes` bounds each complete decoded document;
`--max-line-bytes` independently bounds encoded NDJSON, including escapes.
`--max-result-bytes` bounds one native chunk, `--max-retained-result-bytes`
bounds the retained chunk frontier, and `--max-map-result-bytes` bounds the
complete document result. Transport and provenance framing are priced
separately. Memory admission includes all retained plans and results, frozen
chunk identities, complete native KV/scratch, defaults and transport staging.
Documents execute sequentially and chunks execute serially by default. Add
`--cohort-chunks 4` to share native decoder layers across independent chunks
within each document. The declared chunk width times the actual label heads
must be at most 64: exclusive classification uses one head, while multi-label
classification uses one head per label. Oversized geometry is refused without
clamping the width or switching to serial execution. Each document preflights
all its native windows before its first forward. Cohort execution reserves the
full simultaneous KV, scratch, task workspace and result frontier; it can
therefore require a larger `--memory-mib` ceiling. The model stays resident,
while each native cohort window owns its bounded allocation. This route
refuses `--cohort-heads`, `--prefill-rows` and generation controls. It makes no
cross-document scheduling or measured speedup claim.

Use `--max-labels N` to declare a smaller capability ceiling for **all** defaults
and per-record replacements. The default is 128; accepted values are 1–128.
For example, `--max-labels 2 --cohort-chunks 2` reserves four simultaneous
native rows and refuses any three-label record, including exclusive mode.
The unchanged 128-label ceiling can otherwise require reservation for 64
native rows. A small defaults file alone does not reduce this ceiling, because
later records can replace the complete settings. Narrowing label authority
does not grant additional native work.

The five work flags—`--max-forward-positions`, `--max-projected-logits`,
`--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates`—bound the **entire invocation**. They are never
multiplied by document count or renewed by a chunk cohort or flush. Admitted
failed attempts retain their charges. The checkpoint allowance and deadline also cover the
whole stream. Blocking IO observes cancellation cooperatively.

Shared defaults contain labels, optional mode and policy, with the task budget
supplied by the CLI. A non-null `task_args` replaces the complete typed
`ClassificationBatchArgs`, including a budget bounded by the host; it never
merges individual settings. Missing or null arguments use the fixed defaults.
Duplicate keys, unknown authority fields and incomplete overrides are refused.
Source conversion is also supported through `--source-dir` and
`--source-manifest`. An explicit `--save-snapshot` occurs after admission of
the model, fixed defaults and host envelope; a later input failure can leave
that requested snapshot in place.

Events use `fnlp-candidate-int4-classify-corpus-v1`, with the standard ordered
batch record under `record`. Serial execution preserves each completed map
under `record.result`. An explicit cohort run adds `cohort_chunks` and
`chunk_schedule: "native_chunk_cohorts"` to provenance; `record.result` then
contains the native cohort execution identifier, window/projection statistics
and the unchanged semantic map under `record.result.output`.
An exact `{"flush":true}` drains the current ID epoch before IDs may be reused;
it grants no new compute. No partial document is published after a failed
chunk. Earlier completed documents remain usable if a later record fails, but
whole-run success requires **both `run_complete` and exit status zero**. A
drained stream with rejected records still exits unsuccessfully. This live
corpus route provides no durable resume protocol.

Library callers use `Int4ClassificationDocumentBatchPlanner` and
`NlpEngine::batch_int4_classification_documents` with owned reader/writer and
`CorpusLimits`. The planner's explicit `with_chunk_cohorts` selects the same
bounded schedule. The pure `int4_classification_document_corpus_requirements`
and `int4_classification_document_corpus_cohort_requirements` helpers price the
complete hosted envelope before IO. Model-free regression sources and an
explicitly ignored full-model fixture compare serial and cohort corpus results
with standalone maps and check cumulative work across flush. Compilation,
native parity and task quality remain
subject to their separate controller validation gates.

## Implemented candidate INT4 scoring jobs

`fnlp candidate source-int4 score-job start|resume --task classify|sentiment|judge`
connects the same complete native scoring bundles to the authenticated owned-job
runner. It retains completed item results and resumes pending items with one
resident grouped-INT4 model. The route requires `metadata-store` and
`asupersync-runtime` on Linux x86-64 or AArch64.

Use the same `labels.json` and `{id,text,task_args?}` records described above.
Prepare an existing protected job directory, a protected key file containing
exactly 32 random **raw bytes**, a random 128-bit job ID represented by 32
lowercase hexadecimal characters, and an immutable `JobLimits` JSON file.
The command requires `--store-results`; it creates neither the directory nor
the key. See [owned job storage](docs/owned-jobs.md) for the storage contract.

For example, `scoring-job-limits.json` can declare these finite ceilings:

```json
{
  "max_items": 1000,
  "max_id_bytes": 128,
  "max_input_bytes_per_item": 65536,
  "max_snapshot_bytes": 67108864,
  "max_result_bytes": 1048576,
  "max_spool_bytes": 1073741824,
  "max_materialized_bytes": 1073741824,
  "max_journal_bytes": 67108864,
  "max_attempts": 1100,
  "max_work": {
    "model": {
      "forward_positions": 1310720,
      "projected_logits": 1000000000,
      "attention_pairs": 1000000000000,
      "projections": {
        "dot_products": 1000000000000,
        "multiply_accumulates": 10000000000000000
      }
    },
    "mask_node_visits": 0
  }
}
```

These are work and storage limits, not a prediction of how many documents will
fit. Actual complete-head work must fit the remaining budget for every item.

```bash
fnlp candidate source-int4 score-job start documents.ndjson \
  --task classify --defaults labels.json \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 16384 --group-width 128 \
  --store-results --job-dir /private/scoring-job \
  --job-id "$JOB_ID" --key-file /private/scoring-job.key \
  --limits scoring-job-limits.json --materialize
```

Use `resume` in place of `start`, with the same settings and the **complete
original population**, including committed records, or select
[explicit retained-input replay](docs/retained-inputs.md). IDs are unique across the
whole frozen population; live-stream flush controls are refused. Inputs are
admitted in memory for the invocation; saving them requires `--spool-input`.
Per-record `task_args` keeps the existing typed contract and replaces complete
shared defaults. Sentiment mode, terminal EOS and policy remain run-wide.

The five scoring work flags now bound **each item**, including all its heads.
The immutable limits file supplies the **whole-job lifetime ceiling**; every
per-item ceiling must fit it, and `mask_node_visits` must be zero because these
tasks use finite scoring. The recipe binds all per-item planner limits, defaults,
policies, prompt versions and actual model/group identity. Changing either the
recipe or the original input bytes/order/IDs refuses authenticated resume.
Neither additional items, attempts, transport capacity nor another invocation
renews persisted work. Actual grouped INT4 dot counts are preserved exactly.

Each attempt is durably debited before native execution. Complete results are
synchronized to the spool before their journal pointer is committed. Resume
skips committed ordinals; interrupted attempts retain their debit. Repair of
uncommitted tails or stages requires the explicit resume-only
`--discard-uncommitted-tail` flag and follows original-contract authentication.
Failed or incomplete native bundles never become committed successful results.

Source conversion using `--source-dir` plus `--source-manifest` is also
supported. Optional `--save-snapshot NEW_FILE` follows shared-default and
model-bound factory admission; a completed snapshot remains if subsequent
population authentication or execution fails. Memory admission includes the
whole population, journal and serializer staging, both preparation owners,
resident model, full KV capacity and guarded result delivery.

Stdout contains only candidate provenance and authenticated progress under
`fnlp-candidate-int4-score-job-v1`. Private results remain in the protected
spool; source text, shared defaults and private recipe bytes are omitted from
completion metadata and journal content. `--materialize` publishes
verified ordered `materialized.ndjson` only after all items commit. Existing
stored-job status, verification and materialization work without loading the
model. Report-delivery failure can follow durable progress and does not imply
rollback; inspect the protected job or resume explicitly.

Library callers construct `Int4ScoredJobPlanner` from an actual
`Int4ClassificationPlanner`, `Int4SentimentPlanner` or `Int4JudgePlanner`, typed
defaults and `Int4ScoredBatchLimits`, then call `NlpEngine::job_int4_scored` with
`SourceJobRequest` and `JobHostLimits`. The durable trait is sealed to those
three native planners. This route uses the existing job format with serial
native execution by default and an explicit persistent worker team as described
below. Fixtures are authored; compilation, model-present execution, crash
qualification, task quality and performance remain pending their gates.

### Compact input for retained scoring jobs

All three `source-int4 score-job` tasks accept
`--input-encoding safe-bpe-v1`. This uses the existing byte-preserving,
control-excluding encoder for complete classification, sentiment and judgment
records, including pairwise, rubric and faithfulness modes. One cumulative
tokenizer budget covers every untrusted segment in each record; repeated heads
do not receive fresh per-segment allowances.

`--max-tokenizer-input-bytes`, `--max-tokenizer-output-tokens`,
`--max-tokenizer-pair-checks` and `--max-tokenizer-pair-bytes` set explicit
ceilings. Their defaults are the record byte ceiling, per-head prompt capacity,
4,194,304 pair checks and 67,108,864 examined pair bytes. Choose them before
starting: the exact encoding policy and every cap are authenticated in the
private job recipe, including retained-input replay. Changing any of them
refuses resume before storage repair. Native work and attempts remain
nonrenewable lifetime debits.

The host admits one extra encoder workspace beside retained population and
plan storage. Compact mode preserves the original source and evidence
coordinates while changing prompt tokenization; it carries no model-output,
quality or speed equivalence claim. Byte fallback remains the default and its
existing recipe and metadata bytes are preserved. See
[the compact INT4 scoring contract](docs/candidate-scored-jobs.md#compact-input-for-grouped-int4-jobs)
for a complete invocation and embedding APIs.

### Persistent workers for retained scoring jobs

Add `--compute-threads N` to `source-int4 score-job start` or `resume`.
The accepted range is 1 through 64, including the coordinator; one preserves
the serial route. Larger widths keep one admitted numerical row team across
the complete authenticated invocation, every record and scoring head, durable
attempts and commits, and optional materialization. The team works with both
byte fallback and explicit safe-BPE input. Native cohorts remain unavailable
on this job route.

Add `--prefill-rows N` for bounded layer-major prompt execution in
`score-job start` or `resume`, with serial compute or the same persistent
worker team. The host admits the coordinator's prompt workspace and fixed
worker batch buffers together before private input, and retains native and
input claims through worker join. Both physical widths may change on
authenticated resume without changing the recipe, replaying committed records
or renewing any attempt/native-work allowance. Completion reports include the
selected public `prefill_schedule` and `compute_schedule`; default reports and
stored scoring results retain their existing shapes.
See [retained scored jobs](docs/candidate-scored-jobs.md) for details.

Worker scratch and the process thread envelope are priced alongside the
existing population, model, native state and guarded storage. Threads join
before progress can return or completion metadata can be written, including
on cancellation or failure. The original deadline also covers metadata write
and flush. A failed invocation can still have durable progress; it must resume
through the authenticated journal.

Worker width is physical configuration, excluded from the private recipe.
An explicit resume may change it while keeping every task, encoding, input
and lifetime-work setting fixed. Nondefault widths add `compute_schedule`
metadata; the serial metadata shape is unchanged. This field records the
selected schedule and width, without inventing per-projection measurements.
Embedders use `NlpEngine::job_int4_scored_with_threads` for widths 2 through 64.
See [persistent INT4 scoring workers](docs/candidate-scored-jobs.md#persistent-workers-for-grouped-int4-jobs)
for the invocation and validation scope.

## Implemented candidate INT4 classification document jobs

`fnlp candidate source-int4 classify-document-job start|resume` retains
classification results for complete original documents, including documents
requiring multiple native contexts. Each source is one durable item: every
chunk must finish before its map and scalar-weighted aggregate can commit.
It supports exclusive and independent multi-label decisions, with serial
execution, a persistent numerical team selected by `--compute-threads N`, or
explicit `--cohort-chunks N` windows. Numerical teams span the complete
invocation and cannot combine with chunk cohorts. Their width is excluded from
the authenticated recipe, so an explicit resume may change physical width
without renewing attempts or lifetime work. Workers join before successful
progress is published; byte and compact input keep their existing policies.

Provide fixed `--defaults labels.json`, the complete original
`{id,text,task_args?}` NDJSON population on every invocation, and the existing
protected job directory, secret, ID and immutable limits used by owned jobs.
`--store-results` is required. Per-record arguments may only be absent, null
or an empty object. Resume authenticates the population, labels and policies,
model and group identity, chunk geometry, schedule and lifetime limits before
replay or tail repair. Failed whole-document attempts retain all five native
work charges; completed documents are skipped. No chunk receives a fresh
work allowance or a partial successful commit.

Memory admission includes the complete population and map, native state,
retained results, journal and guarded serialization. Stdout reports public
candidate provenance and progress under
`fnlp-candidate-int4-classify-document-job-v1`; private results remain in the
owned spool or explicitly requested `materialized.ndjson`. The original
deadline remains active through final metadata write and flush. The route
requires `metadata-store` and `asupersync-runtime` on Linux x86-64 or AArch64.

See the [complete-document classification job guide](docs/native-classification-document-jobs-int4.md)
for defaults, a complete limits example, start/resume commands, cohort bounds,
library APIs and validation scope. Compilation, regression execution and
actual-model evidence remain pending the prescribed controller gates.

## Implemented candidate INT4 sentiment document jobs

`fnlp candidate source-int4 sentiment-document-job start|resume` retains and
resumes dimensional sentiment for complete original documents. Fixed private
`--defaults` select axes and decision policy; each original source is one
durable result containing all chunk distributions, source spans and the
Unicode-scalar-weighted aggregate. Serial execution, persistent numerical teams
selected by `--compute-threads N`, and explicit `--cohort-chunks N` use the
existing native sentiment processor. Numerical teams span the complete
invocation and cannot combine with chunk cohorts. Worker width remains outside
the authenticated recipe, so explicit resume may change it without renewing
attempts or lifetime work. Workers join before successful progress is published;
byte and compact input retain the original axes, thresholds and tokenizer policy.

Provide the complete original NDJSON population on every invocation, a
protected job directory and key, exact job ID, immutable limits and explicit
`--store-results`. Per-record arguments may only be absent, null or an empty
object. Committed documents are skipped; failed attempts retain all five
native work charges. Resume authenticates the original population, fixed
settings, model, limits and schedule before inference or optional tail repair.

`--max-axes` bounds pre-input admission and must fit the cohort geometry.
Memory includes the complete population, frozen identities, native windows,
retained chunks and guarded storage publication. Stdout reports metadata under
`fnlp-candidate-int4-sentiment-document-job-v1`; private results remain in the
spool or explicitly requested `materialized.ndjson`. The command requires
`metadata-store` and `asupersync-runtime` on Linux x86-64 or AArch64.

See the [complete-document sentiment job guide](docs/native-sentiment-document-jobs-int4.md)
for defaults, limits, start/resume commands, cohort bounds and embedding APIs.
Compilation, regression execution and actual-model evidence remain pending
the prescribed controller gates.

## Implemented candidate INT4 entity resolution

`fnlp candidate source-int4 resolve` resolves a complete, bounded snapshot of
**already anchored entity mentions** through the native grouped-INT4 scorer.
It uses the same original-source verification, lexical candidate selection,
two-presentation-order policy and deterministic complete-link clustering as
the existing resolution task. Add **`--discover-entities`** to discover mentions
from raw original documents first, or combine it with **`--chunked`** for
documents that require multiple source-aligned NER passes.

Input is one JSON object. Every mention supplies its exact surface and both
UTF-8 byte and Unicode-scalar offsets in its original document:

```json
{
  "documents": [
    {
      "id": "meeting",
      "text": "Élan met Ada.",
      "mentions": [
        {
          "entity_type": "person",
          "surface": "Élan",
          "span": {"byte_start": 0, "byte_end": 5, "scalar_start": 0, "scalar_end": 4}
        }
      ]
    },
    {
      "id": "staff",
      "text": "Élan works here.",
      "mentions": [
        {
          "entity_type": "person",
          "surface": "Élan",
          "span": {"byte_start": 0, "byte_end": 5, "scalar_start": 0, "scalar_end": 4}
        }
      ]
    }
  ],
  "options": {
    "blocking": "exact_surface",
    "context_scalars": 128,
    "minimum_margin_milli": 1000
  }
}
```

Save this request as `mentions.json`, then select explicit pinned sources or
an independently digest-pinned local candidate snapshot:

```bash
fnlp candidate source-int4 resolve mentions.json \
  --source-dir /data/nanbeige-pinned \
  --source-manifest /data/nanbeige-source-manifest.json \
  --memory-mib 16384 --context-tokens 2048 \
  --max-documents 256 --max-mentions 4096 --max-pairs 256

fnlp candidate source-int4 resolve mentions.json \
  --snapshot /data/nanbeige.group128.snapshot \
  --expected-model-sha256 "$TRUSTED_MODEL_CONTENT_SHA256" \
  --group-width 128 --memory-mib 16384 --context-tokens 2048
```

`blocking` is explicitly `exact_surface` or `ascii_word_overlap`; the latter
is a named ASCII heuristic, not Unicode normalization. Lexical overlap only
selects comparisons. Each selected pair is scored in **both presentation
orders**, using the exact three-label-plus-EOS language and full-vocabulary
sequence probabilities. Both orders must independently clear the chosen
margin before a positive identity edge is accepted. Complete-link clustering
requires an accepted comparison for every cross-cluster pair, so a missing,
conflicting or uncertain pair prevents that merge. A shared spelling alone
does not establish identity.

In supplied-mention mode, the command validates all original anchors, unique document IDs and the
complete lexical graph before model IO. It then authenticates the loaded
model/group identity and plans every scoring head before native execution.
`--max-forward-positions`, `--max-projected-logits`, `--max-attention-pairs`,
`--max-dot-products` and `--max-multiply-accumulates` each bound the **whole
snapshot**; pairs and presentation orders never renew those allowances.
Oversized graphs, invalid anchors, exhausted budgets or a failed head produce
no successful partial result. `--max-pairs 0` permits a snapshot only when its
validated graph has no candidate pairs. Such a snapshot still authenticates
and loads the selected model, but allocates no native scoring engine, KV or
scratch and reports `model_evaluated: false` with its singleton clusters.

`--graph-reserve-mib` separately prices graph and clustering storage, while
`--preparation-mib` covers pinned planning and publication buffers. These are
process-ledger reservations, not measured RSS guarantees. Native output and
the CLI staging owner remain charged through the final write and flush. Only
one completed `fnlp-candidate-int4-resolve-v1` response is emitted. It contains
model/group/kernel provenance, canonical mentions, both-order judgments and
snapshot-local clusters; it does not expose original full documents, prompts,
private corpus commitments or source/snapshot file paths as provenance.

The default kernel remains scalar; `--kernel` explicitly selects an existing
hardware-checked integer implementation. There is no fallback to another
precision or model source, and generation, sampling and `--prefill-rows`
controls are rejected. In supplied-mention mode on the source route,
`--save-snapshot NEW_FILE` saves only after complete task admission; that
explicit file remains if subsequent inference or output delivery fails.

### Discover mentions from raw original documents

With `--discover-entities`, omit `mentions` and supply raw `{id,text}` records.
The optional `ner` object uses the existing closed NER options; omitting it
selects person, organization and location with the task's existing limits:

```json
{
  "documents": [
    {"id": "meeting", "text": "Élan met Ada. Ada waved."},
    {"id": "staff", "text": "Élan works here. Ada works there."}
  ],
  "options": {
    "blocking": "exact_surface",
    "context_scalars": 128,
    "minimum_margin_milli": 1000
  },
  "ner": {
    "types": ["person", "organization"],
    "max_entities": 16,
    "max_mention_scalars": 128
  }
}
```

For `documents.json` in that shape:

```bash
fnlp candidate source-int4 resolve documents.json --discover-entities \
  --snapshot /data/nanbeige.group128.snapshot \
  --expected-model-sha256 "$TRUSTED_MODEL_CONTENT_SHA256" \
  --group-width 128 --memory-mib 16384 --context-tokens 2048
```

Without `--chunked`, each complete document must fit its NER context. Chunked
mode partitions every original document using the pinned tokenizer and actual
task-prompt capacity. The following example declares larger finite work
allowances and explicitly limits the entire population to 128 NER chunks:

```bash
fnlp candidate source-int4 resolve documents.json --discover-entities --chunked \
  --snapshot /data/nanbeige.group128.snapshot \
  --expected-model-sha256 "$TRUSTED_MODEL_CONTENT_SHA256" \
  --group-width 128 --memory-mib 16384 --context-tokens 2048 \
  --max-input-bytes 1048576 --graph-reserve-mib 128 \
  --max-ner-tokens 256 --max-ner-chunk-bytes 4096 \
  --max-ner-chunks 64 --max-snapshot-ner-chunks 128 \
  --max-snapshot-mask-node-visits 128000000000 \
  --max-forward-positions 2097152 --max-projected-logits 10000000000 \
  --max-attention-pairs 10000000000000 --max-dot-products 1000000000000000 \
  --max-multiply-accumulates 100000000000000000
```

These are admission ceilings, not a promise that any corpus fits. The actual
token layout, group width, source grammar, entity count and resulting pair
graph determine required work. The shared **resolution-specific defaults**
for supplied mentions and discovery are 131,072 forward positions,
10,000,000,000 projected logits, 100,000,000,000 attention pairs,
100,000,000,000,000 grouped dot products and 1,000,000,000,000,000 multiply
accumulates. Classification keeps its own defaults. Neither resolution mode
multiplies these allowances by documents, chunks, pairs or orders.

Discovery has an independent `--max-ner-tokens` limit, default 256 including
EOS, while pair labels retain their fixed two-token depth. Every NER pass has
`--max-ner-mask-node-visits`, default 1,000,000,000, and every pass together
shares `--max-snapshot-mask-node-visits`, default 1,000,000,000,000. Chunked
defaults are 64 chunks per original document and 1,024 per snapshot, but the
native work and mask ceilings can refuse a population well before those count
limits. `--max-expanded-bytes` bounds original text plus expanded mentions
separately from the encoded JSON input; its default is 16 MiB. All NER
occurrence recovery shares one independent grounding ledger, capped at one
million fields, `--max-mentions` matches and `--max-scan-steps` scan work; graph
anchor validation has its own bounded scan allowance.

The pipeline preflights **every NER document/chunk before its first native
forward** and retains compact private witnesses. The default schedule executes
one source grammar at a time; explicit native cohorts can group independent
chunks, including chunks from different documents. The shared collector
independently rechecks all recovered occurrences and translates
chunk offsets back to exact byte/scalar positions in the original documents.
Only then is the complete lexical pair graph available. Every pair and both
orders must fit the remainder after **all NER work was reserved**; early EOS
does not refund unused NER capacity to pair scoring. Clustering runs once on
that complete original-document snapshot. A later pair-budget failure returns
no completed result even when earlier NER passes succeeded.

Raw nonempty documents always run NER; absence of caller-supplied mentions is
not evidence that no entities exist. An explicitly empty `documents` array
authenticates the chosen model and configuration but needs no native passes.
Repeated compatible occurrences are retained with their original coordinates.
Chunk boundaries can split entities, NER can omit mentions or assign incorrect
types, and lexical blocking can miss aliases; structural source membership
does not certify recall or identity accuracy.

The completed response uses `fnlp-candidate-int4-entities-v1`. It includes
per-document/per-chunk extents and work, total reserved versus actual NER and
pair work, and the final resolution. It publishes no intermediate NER transcript
or partial cluster result. Both source and snapshot routes share the same
pipeline. On the source route, `--save-snapshot` runs after every NER chunk is
preflighted; a later discovery, graph, pair-work or publication failure leaves
that explicitly requested snapshot in place.

Pair scores remain **uncalibrated**, lexical blocking may miss aliases, and
cluster IDs have meaning only within the current snapshot. This is candidate
implementation code: native model execution, scalar/SIMD agreement, task
quality and controller-selected production checks still require their named
validation gates. Local INT4 snapshots do not become canonical FNLPQ releases
or active installed models through this command.

### Independent native discovery and pair cohorts

Both `resolve` and `resolve-corpus` accept explicit, independent native schedules:
`--cohort-pairs N` groups 1 through 32 complete candidate pairs, keeping both
presentation orders together; `--cohort-chunks N` groups 1 through 64 NER
chunks and requires `--discover-entities`. Discovery cohorts also work without
`--chunked`, where each complete document contributes one source task. Selecting
only one schedule leaves the other phase serial.

Every future source window or pair window is admitted before its phase starts.
The host reserves the complete native phase peak, simultaneous source planning,
retained graph and guarded output. Each task keeps its original context and KV
ceiling. All native work, mask and grounding allowances remain fixed across
windows and corpus flushes; early EOS does not refund NER reservations into pair
scoring. Source coordinates, both-order full-vocabulary scores and complete-link
clustering use the shared serial finalizers. Physical counters are published
separately from the semantic result. Larger widths consume more reserved memory;
no measured speedup or actual-model parity is claimed by this implementation.

See [native INT4 entity cohorts](docs/native-entity-cohorts-int4.md) for commands,
output shapes and the shared library admission APIs.

### Persistent numerical workers for entity resolution

Both `resolve` and `resolve-corpus` accept `--compute-threads N` from 1
through 64, including the coordinator. One preserves serial execution.
Larger widths keep one numerical row team across supplied-mention scoring,
raw-document discovery, every pair's two presentation orders, and all corpus
epochs. This works with unchunked and chunked discovery. Worker scratch and
the process envelope are admitted with the complete existing memory quote.
Numerical teams compose with `--cohort-pairs`, `--cohort-chunks`, or both.
The fixed team row capacity is `max(discovery chunks, 2 × pairs, 1)`; the
discovery and resolution phases reuse that capacity without renewing any
work allowance.

The selected width preserves the original model identity, semantic result,
source coordinates and whole-invocation budgets. One-off output adds an actual
`compute` receipt beside its `output`; selected native cohorts retain their
physical wrapper around the unchanged semantic result. Corpus epochs keep
their semantic output and optional cohort counters, and the terminal summary
adds `compute` once. Its counters
report completed projections, all output rows and child-worker rows. Serial
output omits these fields. Empty graphs authenticate the model and can report
zero projections.

Every worker joins before a result or corpus completion returns. The corpus
writer remains guarded through its explicit terminal write and flush; a
cancellation during that flush still fails completion. Consumers require
`run_complete` and exit 0. Library callers use `resolve_int4_with_threads`,
`execute_int4_entities_with_threads`, their `_cohorts_with_threads` variants,
or `execute_int4_entity_corpus_with_threads` with an optional cohort schedule.
The composed routes retain input, native and output reservations through
physical worker join, including cancellation and failure. See
[persistent entity workers](docs/native-entity-cohorts-int4.md#persistent-numerical-workers)
for commands, receipt fields and the unrun actual-model fixture.

## Implemented candidate INT4 entity-resolution corpora

`fnlp candidate source-int4 resolve-corpus` discovers and resolves entities from
bounded raw-document NDJSON while keeping **one model resident across document
groups**. The default schedule also retains one serial engine; an explicit
numerical team reuses that engine across all epochs. Native cohorts allocate
only their required windows and drain them between phases, and can use the
same fixed numerical team across every window and epoch.
It requires `asupersync-runtime`, explicit
source or snapshot selection, `--discover-entities`, and a fixed `--policy FILE`.
Add `--chunked` to discover mentions across every admitted source chunk before
resolving the complete group.

Save the fixed NER and resolution policies in `entity-policy.json`:

```json
{
  "ner": {
    "types": ["person", "organization"],
    "max_entities": 8,
    "max_mention_scalars": 64
  },
  "options": {
    "blocking": "exact_surface",
    "context_scalars": 128,
    "minimum_margin_milli": 1000
  }
}
```

Input records contain exactly `id` and `text`, or the exact flush control:

```jsonl
{"id":"meeting","text":"Élan met Ada."}
{"id":"staff","text":"Élan works here."}
{"flush":true}
{"id":"meeting","text":"Ada joined the next meeting."}
```

```bash
fnlp candidate source-int4 resolve-corpus documents.ndjson \
  --discover-entities --chunked --policy entity-policy.json \
  --snapshot /data/nanbeige.group128.snapshot \
  --expected-model-sha256 "$TRUSTED_MODEL_CONTENT_SHA256" \
  --group-width 128 --memory-mib 16384 --context-tokens 2048 \
  --max-input-bytes 1048576 --graph-reserve-mib 128 \
  --max-documents 256 --max-records 1000 --max-snapshots 1000 \
  > resolved-epochs.ndjson
```

The source-conversion route replaces `--snapshot` and its independent digest
pin with `--source-dir` and `--source-manifest`. Optional `--save-snapshot`
persists that explicitly requested conversion after fixed-policy authentication
and before corpus input; the snapshot remains if later input or inference fails.

Each explicit flush produces one completed epoch, including an empty epoch.
EOF produces another epoch only when documents remain. IDs must be unique
within an epoch and may be reused after its completed flush. Every nonempty
document goes through native NER, followed by original-coordinate occurrence
verification and both-order scoring of the complete lexical candidate graph.
An epoch is published only after its entire discovery and resolution succeeds.
**Clusters are local to one epoch:** documents separated by a flush are not
compared, and cluster IDs do not identify a corpus-wide or durable entity.

The same invocation owns all lifetime allowances; flushing does not renew them:

| Scope | Bounds |
|---|---|
| Each epoch | Original input bytes, document and mention counts, expanded bytes, chunks, candidate pairs, graph scans/checks, and complete result bytes |
| Each document or chunk | Document bytes, NER tokens, source-mask work, and native context capacity |
| Entire invocation | All five model-work counters, total mask reservations, grounding fields/matches/scans, records, snapshots, total input/output bytes, checkpoints, and elapsed time |

The existing `--max-snapshot-mask-node-visits` option is a **whole-invocation**
ceiling on this command. `--max-grounding-fields`, `--max-grounding-matches`
and `--max-grounding-scan-steps` independently bound occurrence recovery across
all epochs. Native NER and mask reservations are never refunded after early
EOS. `--max-total-output-bytes` includes a separately reserved terminal footer;
an epoch cannot consume the space needed to complete the run. These limits
admit work and storage; they do not promise that a given population will fit.

Output uses `fnlp-raw-entity-corpus-v1`. Each `corpus` event includes its epoch,
record sequence, actual candidate model/source/group/kernel provenance, and a
complete native result under `result.output`. Whole-run success requires both
**`run_complete` and exit 0**. The footer is written only after hosted work has
physically drained. Malformed later input, exhausted budgets, cancellation,
failed inference, partial writes or failed flushes stop the stream without
retrying output or emitting a success footer. Earlier completely delivered
epochs remain valid within their own scope. Content-free errors go to stderr.

Embedders can call `NlpEngine::execute_int4_entity_corpus`, or select a fixed
numerical team with `execute_int4_entity_corpus_with_threads`, and consume
`HostedInt4EntityCorpus::finish()` after examining its summary. The host prices
parser/input storage, source witnesses, graph/output staging, complete native
KV/scratch and cleanup before execution, and retains writer guards through
terminal delivery. Blocking IO observes cancellation cooperatively.

This is candidate implementation code. Source review and bounded protocol,
admission and lifetime-ledger fixtures accompany the change. Compilation and
test execution require the controller-selected DSR checkpoint; the ignored
model-present fixture separately covers repeated native epochs, late input
failure, lifetime-mask exhaustion, broken writers and cancellation/drain.
NER recall, entity-identity accuracy, scalar/SIMD parity and release
qualification remain separate evidence gates.

## Implemented candidate INT4 redaction

`fnlp candidate source-int4 redact` combines native grouped-INT4 NER with
deterministic rules, edits the original UTF-8 document, and by default runs a
**fresh model and rule pass on the actual transformed text**. This bounded
single-document route requires `asupersync-runtime`, explicit model input and a
process memory ceiling.

```bash
fnlp candidate source-int4 redact transcript.txt \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192 --group-width 128
```

The default action is `mask`. The default rule union covers email, phone, URL,
IP address and credit card patterns; `--rules email,phone,url,ip-address,credit-card,date`
also selects dates. Native detection defaults to person, organization and
location. `--ner-options FILE` accepts a complete typed `NerOptions` JSON
object of at most 16 KiB, for example:

```json
{"types":["person","organization","location"],"max_entities":128,"max_mention_scalars":128}
```

Unknown or duplicate fields, incomplete options and prompt/budget overrides
are refused. The command independently verifies native occurrences against the
exact original source before forming the detector union. Overlapping regions
are edited together; untouched text stays byte-exact. `--action placeholder`
uses typed placeholders. `--include-map` explicitly adds sensitive
original/output byte and Unicode-scalar coordinates without copying raw
original values into the map.

`--action pseudonymize` uses all 256 bits of HMAC-SHA-256 and accepts a
caller-supplied high-entropy binary key only through inherited stdin. Supply
32–4096 raw bytes without trimming and put the document in a separate file:

```bash
fnlp candidate source-int4 redact transcript.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 \
  --action pseudonymize --key-stdin \
  --key-id rotation-1 --namespace customer-set \
  < /private/redaction.key
```

`--expected-key-commitment HEX` optionally requires a previously saved HMAC
commitment. The key scope and commitment are checked before document IO.
There is no raw-key argv option. Masking and placeholders can read document
stdin with `-`; stdin cannot carry both document and key. Public pseudonym
identity includes the key label, encoding and keyed commitments. Raw keys,
namespace, document contents, local paths and private NER transcripts are
omitted from provenance.

Verification repeats the same selected NER types and rules against freshly
planned transformed text. Any residual declared detection, failed source
validation, exhausted budget or cancelled pass returns no redacted result.
`--no-verify` explicitly skips the second pass and reports
`not_requested`. Successful verification reports `clean_declared_union` for
that detector scope; missed PII can remain and pseudonymization is not
anonymization.

`--max-input-bytes` bounds the original document. Both original and transformed
prompts must fit `--context-tokens` with the full `--max-new-tokens` allowance,
including terminal EOS. Expanded placeholders or pseudonyms can therefore
refuse verification rather than truncate. This route has no chunked, corpus
or durable-job mode. It uses one whole-operation ceiling for all five native
work axes and cumulative mask visits across the selected one or two passes;
each context is independently reset. Rule scans retain their explicit
`--max-rule-work` and `--max-detections` bounds. Memory admission includes the
resident model, full KV, native scratch, both preparation owners, captured
source, explicit `--edit-reserve-mib` workspace and bounded final serialization.

Add `--input-encoding safe-bpe-v1` to compact ordinary source text while
preserving every UTF-8 byte and excluding template-control tokens. For this
single-context command, `--max-tokenizer-pair-checks` (default 4194304) and
`--max-tokenizer-pair-bytes` (default 67108864) bound **all** original preflight,
original execution planning and fresh edited-text verification together.
The total byte/token allowances are the declared per-pass peak times three,
or times two with `--no-verify`; the byte peak includes the larger of the
original input and edited-result ceilings. Both prompts still have to fit the
context independently. Encoder workspace is admitted before private IO, and
exhaustion returns no result without renewing the allowance or falling back.
Compact output reports `input_encoding` and `tokenizer_work_limits`; the exact
policy also enters the redaction policy digest. Byte fallback remains the
default. Compact tokens change the prompt, so output parity, detector quality
and speed remain unqualified pending actual-model gates.

Both source conversion and independently pinned snapshots bind the actual
model and group width. `--save-snapshot NEW_FILE` on the source route starts
only after original-source planning and the complete-operation work bound
pass admission. `--kernel ID` selects an available kernel explicitly; the
default is scalar and unsupported choices refuse.

One `fnlp-candidate-int4-redact-v1` JSON response contains final edited text,
public policy and optional coordinate maps, actual strict-quantized-v2
model/group provenance, and complete native/mask work receipts. Intermediate
NER results and rejected transformed text never reach the output writer.
Preparation and hosted output ownership survive complete serialization,
writing and flushing; output failures are reported. The whole-invocation
deadline observes blocking IO cooperatively.

Library callers use `Int4Redactor` and `NlpEngine::redact_int4` with
`RedactConfig<Int4RedactionConfig>`, the actual resident model, pinned planner
and vocabulary, and optional `RedactionPseudonyms`. Compilation, model-present
execution and quality qualification remain pending controller-selected gates.

## Implemented candidate INT4 complete-document redaction

`fnlp candidate source-int4 redact-document` extends native redaction to a
complete document that spans multiple NER contexts. It losslessly partitions
the exact UTF-8 source with the pinned encoder and typed NER prompt capacity,
while deterministic rules scan the **whole original text**. An email, URL or
other selected rule pattern crossing a neural chunk boundary remains visible
to its rule scanner.

```bash
fnlp candidate source-int4 redact-document transcript.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 \
  --max-ner-chunks 64 \
  --max-total-mask-node-visits 256000000000
```

The source-conversion alternative uses the same `--source-dir`,
`--source-manifest`, `--group-width` and explicit kernel contract as
single-context redaction.

`--compute-threads N` reuses one admitted numerical output-row team across
every original-source NER chunk and every fresh verification chunk. Width
`1` keeps serial execution; widths `2..64` admit worker scratch and a process
thread ceiling of `N + 1` before key, document or model IO. One engine and
one set of native, mask and evidence allowances span the operation. Workers
join before the guarded result is published. An optional `compute` receipt
reports actual completed projections and rows; it is omitted in serial mode.
Multiple workers cannot combine with any explicit `--cohort-chunks`.
The same team option is available on `redact-corpus` and `redact-job` under
the population contracts below.

Masking remains the default. `--action placeholder`,
`--action pseudonymize`, `--ner-options`, rule selection and sensitive
`--include-map` use the same policy. Full256 pseudonymization still accepts a
binary key only from stdin with a separate document file; an expected key
commitment is checked before document IO.

Every original chunk is compiled and admitted before the first native forward.
Each returned NER mention is independently rescanned within its producing
chunk, its exact byte/scalar coordinates are lifted into the complete source,
and contiguous chunk coverage is checked before one transactional edit.
Intermediate NER transcripts are discarded before publication.

Verification is on by default. It re-tokenizes and re-partitions the **actual
edited bytes**, reruns the same NER types plus whole-text rules, and requires
the complete selected union to be clean. Original partitions and successful
original-stage receipts are never reused as transformed-source evidence.
`--no-verify` explicitly skips that second stage. A failed chunk, residual
detection or exhausted budget produces no partial document result. Neural
chunk boundaries can still split entities; detector recall and anonymity are
not established by a clean declared-union scan.

`--max-forward-positions`, `--max-projected-logits`, `--max-attention-pairs`,
`--max-dot-products`, `--max-multiply-accumulates` and
`--max-total-mask-node-visits` cover **both stages together** and never renew
per chunk. Attention is accounted for independent contexts, with the actual
group-dependent projection cost. `--max-source-fields`,
`--max-source-evidence-spans` and `--max-source-scan-steps` bound each of
the two independent verification pools: map-coordinate validation and
destructive-offset rescanning. Each pool is cumulative across both stages and
has its own reported usage.

`--max-input-bytes` bounds the original document; transformed planning has
a separately bounded envelope that permits replacement expansion.
`--max-ner-chunks`, `--max-ner-chunk-bytes` and
`--max-ner-tokenizer-calls` bound each partition. `--max-ner-map-bytes`
bounds one complete intermediate map; live and cumulative reduction bounds
are twice and four times that value. Final output retains its own
`--max-result-bytes` limit. Nothing is silently truncated.

Complete-document compact input uses `--input-encoding safe-bpe-v1` with the
same byte preservation and control-token exclusion as single-context
redaction. For example, append these options to the command above:

```bash
--input-encoding safe-bpe-v1 \
  --max-total-tokenizer-input-bytes 16777216 \
  --max-total-tokenizer-output-tokens 16777216 \
  --max-total-tokenizer-pair-checks 268435456 \
  --max-total-tokenizer-pair-bytes 4294967296
```

These four ceilings cover **one complete original-plus-edited operation**:
initial preflight, every accepted or rejected chunk-sizing probe, execution
replanning and fresh verification all spend one nonrenewable ledger. The
input-byte and output-token defaults are eight times the sum of
`--max-input-bytes` and `--max-result-bytes`; total pair defaults are those in
the example. Here `--max-tokenizer-pair-checks` and
`--max-tokenizer-pair-bytes` additionally constrain each encoding call, with
defaults 4194304 and 67108864. The per-call byte/token envelope follows
`--max-ner-chunk-bytes` (or `--context-tokens` when omitted), capped by the
larger original/edited byte envelope. Each accepted prompt must still fit the
actual context. Admission reserves the encoder workspace beside retained
plans before private IO. Exhaustion refuses the document without fallback or
partial output. Serial, chunk-cohort and threaded schedules use the same
tokenizer policy. Successful compact responses report `input_encoding` with
the policy, complete-operation limits and actual cumulative `work_used`.
Byte fallback remains the default; compact input makes no model-output,
quality or speed claim.

The default input ceiling is 1 MiB and the preparation reserve is 1024 MiB.
Admission prices every possible chunk grammar, full resident KV, both
preparation lifetimes, captured source/key metadata, one complete live map
including evidence lifts, and explicit edit workspace. The original and
transformed maps run sequentially. Source-route `--save-snapshot NEW_FILE`
starts after complete original-source preflight; the unknown transformed map
must later fit the remaining operation budget.

One `fnlp-candidate-int4-redact-document-v1` response preserves final edited
text, public policy, optional coordinate maps, original/transformed geometry,
actual model/group identity, stage and aggregate work, and both verification
usage totals. Private source/prompts and local paths do not enter provenance.
Preparation and hosted output guards survive complete staging, writing and
flushing. This command processes one document; it does not retain a job.

Library callers use `Int4DocumentRedactor`, `Int4LongRedactionConfig` and
`NlpEngine::redact_int4_document` with the actual resident model and pinned
planner/vocabulary. `redact_int4_document_with_threads` adds an explicit
physical width and returns the guarded semantic result with actual compute
counters. Source, admission and receipt fixtures are authored;
compilation, model-present execution and quality qualification remain pending
controller-selected gates.

## Implemented candidate INT4 redaction corpora

`fnlp candidate source-int4 redact-corpus` streams ordered documents through
one resident grouped-INT4 model, fixed detector policy and
pseudonym scope. Each record uses the complete-document redactor, so both
single-context and longer documents follow the same checked path. This route
requires `asupersync-runtime`.

For example, `documents.ndjson` can contain:

```jsonl
{"id":"first","text":"Contact alice@example.org about the request."}
{"flush":true}
{"id":"second","text":"Contact bob@example.org about the follow-up.","task_args":{}}
```

```bash
fnlp candidate source-int4 redact-corpus documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 \
  --max-requests 1000 \
  --max-total-input-bytes 67108864 \
  --max-total-output-bytes 67108864
```

Document actions, NER types, selected rules, maps, chunking and verification
are chosen once with the same flags as `redact-document`.
`task_args` must be absent, null or an empty object; a record cannot change
the action, key, namespace, entity types, work policy or verification mode.
Fresh transformed-text NER and whole-source rule verification remain the
default. Full256 pseudonymization reads one binary key from inherited stdin
with a separate corpus file, and checks its expected commitment before
opening or reading the corpus. Flush controls never replace that key scope.

The compact-input options from `redact-document` also apply to `redact-corpus`.
Each original document attempt receives one admitted tokenizer ledger that
survives its preflight, chunk probes, execution replanning and edited-text
verification. Chunk and flush boundaries never renew it; the next document
gets its own allowance. These per-document tokenizer ceilings do not replace
whole-corpus input, native-work or mask ceilings. Compact events include
`input_encoding` policy, limits and explicit per-document scope; they do not
report work from the unexecuted population planner as measured usage.

Add `--cohort-chunks N` to share native decoder layers across independent NER
chunks within each document. N must be 1 through 64 and no greater than
`--max-ner-chunks`; the full declared window and its result workspace must fit
the selected memory and native result ceilings. The original map drains before
the edited text is freshly partitioned and checked with the same cohort
schedule. Both stages reuse one admitted native peak, including capacity for a
larger edited-text partition. Per-chunk task KV, all work limits and document
ordering remain unchanged. There is no automatic width reduction or serial
fallback. Omit the flag for the existing serial schedule.

Alternatively, `--compute-threads N` selects one persistent numerical team
for the entire corpus. Widths `2..64` reuse the same engine and worker scratch
across documents, both detector stages and flush boundaries. Native chunk
cohorts remain a separate explicit schedule; multiple workers cannot combine
with any `--cohort-chunks`, including one. The existing per-document and
whole-corpus work, mask and evidence contracts remain in force. The team and
its owners drain before the terminal `run_complete` is delivered. Optional
`compute_schedule` provenance records physical width, without fabricating
per-document projection counts; width-one output omits it.

`--max-input-bytes` bounds each decoded original document, while
`--max-line-bytes` bounds the complete JSON envelope before LF, including
escaping and a trailing CR. The default line ceiling is 4 MiB. Total input
counts blank and oversized records as well. `--max-requests` counts nonempty
records, including malformed records and explicit flush controls.
Caller IDs are output metadata; duplicate IDs are rejected within one epoch.

The complete per-document five-axis and mask envelope is debited before
native execution. Admitted failures do not refund that authority.
`--max-corpus-forward-positions`, `--max-corpus-projected-logits`,
`--max-corpus-attention-pairs`, `--max-corpus-dot-products`,
`--max-corpus-multiply-accumulates` and `--max-corpus-mask-node-visits`
can tighten the ceilings derived from the item envelope and request count.
Those whole-stream counters and the hosted deadline/checkpoint allowance
never renew per document or flush. Each document also keeps its complete
original/transformed work and two verification-pool bounds.

The host owns the incremental reader, writer, planner, key and native execution
through physical cleanup. It retains the declared native peak and map/edit workspace, with
explicit transport buffers, duplicate-ID storage, both preparation lifetimes
and guarded per-document results. Cohort admission also covers native decoder
workspace and transient physical-receipt serialization; it does not enlarge
the semantic document result ceiling. It does not collect the corpus or create a
new runtime/model for every record.

Every completed event is wrapped with
`protocol: "fnlp-candidate-int4-redact-corpus-v1"` and actual model/group/kernel
provenance; the native event remains under `record`. Completed results contain
only final edited text, public policy, optional coordinate maps and bounded
receipts. Explicit cohorts add public `chunk_schedule` metadata with
`execution: "native_chunk_cohorts"`, `phase: "redaction_ner_maps"` and
`declared_max_chunks`; the nested semantic result keeps the existing wire
shape. Serial provenance omits this field. Original text, private prompts, raw keys, namespace and local paths
do not enter provenance. Failed rows export fixed errors without rejected
transformed text.

Require **`run_complete` and exit status 0** for whole-run success.
Earlier completed records remain valid if a later record fails; any failed
record produces a nonzero exit. Writer failure poisons the stream, so the
command does not retry an uncertain event or append another terminal record.
A flush acknowledges the local writer and does not imply durable retention.
This route has no resume or retained-job mode.

Source conversion and independently pinned snapshots share the same path.
Source-route `--save-snapshot NEW_FILE` follows fixed-policy/model admission;
each streamed original document is then fully preflighted before its native
work, and its transformed partition is planned freshly. Library callers use
`NativeInt4DocumentRedactionBatch`, `Int4DocumentRedactionBatchConfig` and
`NlpEngine::batch_int4_redact_documents` with owned reader/writer handles.
Explicit cohorts use `NativeInt4DocumentRedactionBatch::new_cohorts` or
`NlpEngine::batch_int4_redact_documents_cohorts` with the same fixed policy and
semantic output contract. `NlpEngine::batch_int4_redact_documents_with_threads`
takes an explicit physical width after the kernel and owns one team through
the complete stream. Source and resource fixtures are authored; compilation, model-present
execution and quality qualification remain pending controller-selected gates.

## Implemented candidate INT4 redaction jobs

`fnlp candidate source-int4 redact-job start|resume` retains complete-document
redaction through the existing authenticated owned-job runner. One resident
INT4 model serves the complete population. Rules scan whole documents, native
NER processes source-aligned chunks, and fresh detection on the actual edited
text remains the default. The route requires `metadata-store` and
`asupersync-runtime` on Linux x86-64 or AArch64.

Prepare an existing protected job directory, a protected file containing
exactly 32 random raw bytes for job authentication, a random 128-bit job ID
encoded as 32 lowercase hexadecimal characters, and an immutable
`JobLimits` JSON file. The command requires explicit `--store-results`
consent and creates neither the directory nor the secret. The existing
[owned-job storage contract](docs/owned-jobs.md) supplies the journal, keyed
commitments, spool-first commit protocol and verified materialization.

For example, save these complete lifetime allowances as
`redact-job-limits.json`. They accommodate six reservations of the default
complete-document work envelope; they are ceilings, not measured costs or
a promise that every document fits its context, result or chunk limits:

```json
{
  "max_items": 3,
  "max_id_bytes": 128,
  "max_input_bytes_per_item": 2098176,
  "max_snapshot_bytes": 33554432,
  "max_result_bytes": 1048576,
  "max_spool_bytes": 16777216,
  "max_materialized_bytes": 16777216,
  "max_journal_bytes": 67108864,
  "max_attempts": 6,
  "max_work": {
    "model": {
      "forward_positions": 1572864,
      "projected_logits": 60000000000,
      "attention_pairs": 6000000000000,
      "projections": {
        "dot_products": 60000000000000000,
        "multiply_accumulates": 60000000000000000
      }
    },
    "mask_node_visits": 1536000000000
  }
}
```

Input is the complete ordered `{id,text,task_args?}` population. IDs must be
unique across that whole population. `task_args` may be absent, null or an
empty object; records cannot override the fixed redaction policy. Durable
input rejects live-stream flush controls, whitespace-only records and malformed
envelopes. For example:

```jsonl
{"id":"first","text":"Contact alice@example.org about the request."}
{"id":"second","text":"Contact bob@example.org about the follow-up.","task_args":{}}
```

```bash
fnlp candidate source-int4 redact-job start documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 \
  --store-results \
  --job-dir /private/redaction-job \
  --job-id "$JOB_ID" \
  --key-file /private/redaction-job.key \
  --limits redact-job-limits.json \
  --materialize
```

Use the same arguments with `resume` in place of `start` and supply the
**complete original population**, including committed items, or select
[explicit retained-input replay](docs/retained-inputs.md). Inputs remain in
admitted memory during the invocation; saving them requires `--spool-input`.
Resume authenticates original envelope bytes, IDs and order, the actual
model/group/strict-v2 identity, decoded source cap, NER options, rules, actions,
chunking, both verification policies and limits, and the actual pseudonym key
commitment/scope. Reformatting an input envelope or changing that contract
refuses before job repair or native work. Already committed ordinals are
skipped after authentication.

`--max-input-bytes` bounds each decoded **original document** independently.
The limits file's `max_input_bytes_per_item` bounds the encoded JSON envelope,
including syntax and escapes, so it may be larger. Transformed text uses its
separately admitted result envelope and is freshly partitioned for verification.
The same `--ner-options`, rule, action, map, chunk, native-work and grounding
flags as `redact-document` select one immutable per-document policy.
`--no-verify` remains an explicit opt-out.

`--input-encoding safe-bpe-v1` and the complete-document tokenizer limits are
also available on both `redact-job start` and `resume`, including explicitly
retained-input replay. The selected policy and every ceiling authenticate in
the immutable recipe, so repeat them on resume. Each original document
attempt keeps one ledger through preflight, execution replanning and fresh
edited-text verification; chunk or stage boundaries cannot reset it.
Tokenizer work is **invocation-local**, not a persisted lifetime debit:
explicit resume may receive a new ledger under those same authenticated
ceilings. Existing native-work, mask and attempt debits retain their lifetime
accounting. Compact completion reports include policy and per-document scope,
without inventing cumulative usage from the population planner. Model-present
compact execution and quality qualification remain pending.

For pseudonymization, add `--action pseudonymize --key-stdin`, a nonsecret
`--key-id`, a `--namespace`, and optionally the independently retained
`--expected-key-commitment`. Supply the population as a file and pipe the
separate binary pseudonym key through stdin. The existing `--key-file` is
always the independent job-authentication secret. It is never substituted
for the pseudonym key. One full256 HMAC scope applies to every item and
resume, and its expected commitment is checked before population IO.
Pseudonyms and a clean declared-detector scan do not establish anonymization
or detector recall; retained edited text and coordinate maps remain sensitive.

All five native counters and mask visits come directly from immutable
`JobLimits.max_work`. Population size, attempts and per-invocation transport
or checkpoint allowances do not multiply or renew them. The whole declared
original-plus-verification envelope is durably reserved before an attempt,
including a verification prompt that can only be planned from the actual
edited text. Failed or interrupted attempts retain that debit. No failed or
partial redaction becomes a committed successful result.

`--cohort-chunks N` enables the same native NER chunk cohorts for retained jobs,
with N from 1 through 64 and no greater than `--max-ner-chunks`. The original
and freshly edited maps run in consecutive stages and share one admitted
native peak. Cohort schedule, width and context are authenticated in the private
job recipe. Repeat the same selection on resume; adding, removing or changing
it refuses authentication before repair or inference. Existing serial jobs
retain their original recipe bytes when the flag is omitted. Each complete
document is still one durable attempt and one result commit; chunks and
verification stages do not become checkpoints. No work allowance increases
with cohort width, population size or resume.

`--compute-threads N` instead keeps one numerical team across the complete
job invocation, including original/transformed NER and authenticated result
commits. Widths `2..64` admit one worker workspace and the process thread
capacity before private IO; width one preserves the serial route. Multiple
workers cannot combine with any explicit native chunk-cohort schedule.
Physical worker width is excluded from the immutable recipe, so explicit
resume may change it while preserving the model, detector/action/key scope,
original inputs, attempt debits and lifetime work limits. External and
explicitly retained input routes share this behavior. Successful public
progress follows worker join; `compute_schedule` records only the selected
physical width and is omitted for serial execution.

Memory admission includes the complete frozen population and ID index,
journal and serialization staging, private recipe, both preparation owners,
full resident KV, complete-map/edit workspace, secret metadata and guarded
results. One physical hosted invocation owns population ingestion, native
work, journal/spool lifetime and optional materialization through cleanup.
Each complete result stays charged through spool sync and journal acknowledgement.

Stdout contains only a bounded completion report with
`protocol: "fnlp-candidate-int4-redact-job-v1"`, public model provenance,
`redaction_mode: "complete_document"` and authenticated progress.
Explicit cohorts add the public `chunk_schedule` metadata described above;
stored semantic results keep the original redaction envelope and byte ceiling.
Private results remain in the explicit owner-only spool. `--materialize`
publishes ordered `materialized.ndjson` only after all items commit;
existing stored-job status, verification and materialization remain available
without loading the model. Report delivery failure or a deadline after commit
does not imply rollback. Preserve the population and both key scopes, inspect
the protected job and resume explicitly. Uncommitted tails or interrupted
stages require resume-only `--discard-uncommitted-tail`; authentication precedes
that repair. Mismatch diagnostics name only the affected contract field.

Source conversion and independently pinned snapshots use the same model path.
An explicit source-route `--save-snapshot NEW_FILE` occurs during setup,
before population authentication; the new model snapshot remains if the later
job fails. It is separate from durable job commits.

Library callers use `Int4RedactionJobConfig` and
`NlpEngine::job_int4_redact_document` with the existing
`SourceJobRequest`, `JobHostLimits` and
`RedactionCorpusConfig` wrappers. Select
`NlpEngine::job_int4_redact_document_cohorts` for authenticated native chunk
cohorts through the same runner and storage contract. The persistent numerical
team entry point is `NlpEngine::job_int4_redact_document_with_threads`, with
explicit worker width after the kernel. No parallel job storage format or implicit
input spool is introduced. Fixtures cover authority, resource, privacy and
resume contracts; compilation, model-present execution, crash recovery and
quality qualification remain pending controller-selected gates.

## Explicit retained inputs for native jobs

Native durable jobs can resume without reopening their original population
file when creation explicitly saved the input envelopes. Add `--spool-input
--max-retained-input-mib N` to `start`; on `resume`, omit the input positional
argument and use `--use-retained-input --max-retained-input-mib N`. Retention is
separate from `--store-results`, and its byte ceiling must be explicit and
positive. Existing jobs and starts without these flags save no input bytes.

The shared path covers INT8 and INT4 extraction, source tasks, scoring,
generation, redaction, and complete-document classification, sentiment and
faithfulness jobs. The saved population includes exact encoded envelopes,
per-record task arguments, IDs and order. It does not replace the model,
schema/options files, shared question or independent secret keys needed to
reconstruct the same execution recipe.

Creation streams each exact envelope into a protected `inputs.spool` while
building the original typed population's keyed manifest. Once the complete
stream validates, it verifies and seals staged frames in place, syncs the file
and directory, and authenticates the read-only spool before publishing its
journal receipt. Invalid later input or interrupted creation may leave private
orphan bytes, which cannot authorize execution or be silently overwritten.
Resume holds the same exclusive job lock while checking the
receipt, every bounded frame, the original population and the fresh processor
recipe, including every record's typed arguments, before result recovery or
native work. Committed items are verified during that scan and skipped during
execution; one authenticated bookmark starts replay at the next pending item.
Spent attempts and work budgets stay spent. A file without a receipt cannot
authorize replay. The logical snapshot and item ceilings still apply.

Retained creation and resume keep one record's payload and the bounded keyed
metadata index instead of retaining the complete payload population. INT8/INT4 hosts
and CLI preloading share the same input-mode quote, including a separate
strict JSON parser reserve for dense arrays, sparse objects and deep diagnostic
paths. Both `--spool-input` creation and `--use-retained-input` replay remove
the two complete-snapshot allowances; ordinary creation and external-input
resume keep them. The existing
100,000-item ceiling remains, and a large per-record limit can still require
substantial admitted memory. The existing logical limits, v1 spool format and
lifetime work debits remain unchanged. No measured RSS or throughput claim is made.

`fnlp job status` and `verify` also authenticate retained inputs without a
model, one record at a time. Their optional retention report exposes only
counts and byte ceilings. Retained sources are private plaintext in the
owner-only job directory; no purge command or encryption at rest is implied.
See [retained input replay](docs/retained-inputs.md) for examples and recovery
semantics. Source fixtures cover the new paths; Rust execution, native parity
and physical crash qualification remain pending controller DSR gates.

## Implemented candidate INT8 complete-document question populations

`fnlp candidate answer-corpus` accepts ordered
`{id,text,task_args:{question}}` records, with a different exact private question
for each complete original source. One resident INT8 model serves the stream.
The result preserves every independent passage answer, abstention and whitespace
range, with citations in original-document byte and scalar coordinates. Every
required chunk must complete before an item succeeds. `--synthesize-answer`
adds a final answer over verified original-source quotations, and
`--hierarchical-answer` enables bounded quotation-selection levels before that
answer. All passes preserve the original question and citations. Selection may
omit evidence; source membership remains separate from semantic correctness.

`fnlp candidate answer-job start|resume` applies the same document compiler and
native executor to authenticated retained jobs. Each complete source/question
pair is one durable item. Resume checks exact inputs, options, model and recipe
before recovery or pending execution; synthesis mode and every evidence/hierarchy
limit are authenticated policy. Native work, masks and attempt authority stay
spent. Explicit retained-input creation/replay and materialization use the
existing protected job machinery.

Both routes admit complete source/question, identity, citation, frontier and
native memory, and compose bounded compact input, layer-major prefill and one
persistent projection team. The resident route keeps native, mask and QA
verification totals across all records and flushes. Every permitted continuation
is reserved before discovery, including hierarchy token storage. Tokenizer
preparation, reconstruction and all synthesis passes share one allowance per
original source/question pair. See
[complete-document INT8 question populations](docs/native-question-populations-int8.md)
for commands, strict records, resource limits and the pending validation gates.

## Implemented candidate INT8 complete-document summary populations

`fnlp candidate summarize-corpus` processes ordered `{id,text}` records
through one resident INT8 model. Each original document receives either the
default exact bullet/evidence aggregation, explicit `--synthesize-summary`
from collected verified quotations, or bounded `--hierarchical-summary`
quotation selection. Generated map bullets never become source facts.
The complete source and all native continuation results remain bound to the
prepared request; a failed pass cannot publish a successful partial summary.

`fnlp candidate summarize-job start|resume` carries the same modes through
the authenticated owned-job runner, with opt-in result retention and original
or retained-input replay. Resume binds both option sets, aggregation, evidence,
hierarchy, encoding and prefill policy before repair or pending inference.

Both routes compose compact input, bounded prefill and persistent projection
teams. Admission covers retained discovery and continuation token arrays,
complete evidence/frontiers, separate native-source and synthesis verification
pools, and exact reducer scans. Citation validity establishes structural source
membership; quality, semantic support and performance remain unqualified.
See [complete-document INT8 summary populations](docs/native-summary-populations-int8.md)
for commands, resource semantics and pending validation gates.

## Implemented candidate INT4 complete-source question corpora

`fnlp candidate source-int4 answer-corpus` accepts ordered
`{id,text,task_args:{question}}` records, with a different exact question for each
complete original source. One resident model serves the stream. The default
preserves independent chunk answers and original-coordinate citations;
`--synthesize-answer` adds one native answer over all collected verified source
quotes. Add `--hierarchical-answer` for bounded, explicitly lossy quotation
selection when the evidence frontier exceeds one context. Every pass retains
the record's original question and lifts citations to original source offsets.
`--cohort-chunks N` and `--cohort-hierarchy-groups N` independently select native
discovery and within-level schedules. All five native work ceilings, masks and
both verification pools remain finite across the entire run and every flush;
all permitted hierarchy passes are reserved before discovery.

See [complete-source question-answering corpora](docs/answer-corpus.md) for the
strict input contract, source/snapshot examples, flat synthesis and hierarchy,
memory and work admission, and completion semantics. This live route requires
`asupersync-runtime`; it does not require retained-job storage.

### Retained complete-source question jobs

`fnlp candidate source-int4 answer-document-job start|resume` applies the same
per-record question compiler to an authenticated owned population. Independent
answers, flat synthesis, hierarchies and both cohort schedules share one native
implementation with `answer-corpus`. One complete source/question pair is the
durable item; chunks and intermediate evidence passes never become partial
successful records. All five native work axes and masks remain debited after a
failed attempt, and verification lifetimes are bounded by the immutable attempt
cap. Exact options, hierarchy policy, question bytes, model and schedules bind
resume authority.

The command uses the existing protected job directory, key, lifetime limits,
result spool and materializer. Shared explicit `--spool-input` and
`--use-retained-input` options support authenticated input replay; ordinary
resume requires the original population again. CLI and host share one complete
memory quote covering the retained population, source/question frontiers,
native phase peak and hierarchy transcripts. Stdout contains metadata only.
See [durable per-record question jobs](docs/answer-document-jobs.md) for examples,
privacy boundaries and the source-only validation status.

## Implemented candidate INT4 source tasks

`fnlp candidate source-int4 ner|keyphrases|summarize|answer` now uses the
pinned source-task prompts and independent task finalizers with the grouped
INT4 native engine. These commands require `asupersync-runtime`, explicit
source-conversion or snapshot inputs, and a process memory ceiling, just like
the existing INT4 extraction path.

```bash
fnlp candidate source-int4 ner document.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192
```

Use `keyphrases` or `summarize` with the same document input. The alternative
model route is `--source-dir DIR --source-manifest FILE`; it also accepts
`--save-snapshot NEW_FILE`. Keep `--group-width` consistent with the selected
conversion. The expected snapshot digest comes from an independently trusted
conversion record.

Single-request `ner`, `keyphrases`, `summarize` and `answer` also accept
`--prefill-rows N` (1 through 64) for bounded layer-major prompt processing.
The single-request `extract` command accepts the same option. The full declared
additional scratch is admitted before native allocation, while task budgets,
grammar/source masks, greedy decoding, scored EOS, evidence finalization and
result envelopes retain their original contracts. Omitting the flag keeps
sequential prompts. The five structured batch commands also accept this option
with explicit `--cohort-documents`; complete-document chunk and hierarchy
cohorts keep their separate `--cohort-chunks` and `--cohort-hierarchy-groups` schedules. See
[INT4 prefill](docs/int4-prefill.md) for examples, APIs and pending parity gates.

NER returns typed mentions with all exact matching byte and Unicode-scalar
intervals; repeated mentions remain explicitly ambiguous. Keyphrases retain
exact source text and occurrence evidence. Summary bullets carry byte-verified
source citations. Answer citations must fit inside an original passage and
cannot cross a passage separator or quote the question as evidence. Citation
membership establishes a structural guarantee; factual support and task
quality require separate evaluation. A successful answer may abstain with an
explicitly uncalibrated signal. Native, budget or citation failure returns an
error and never becomes a successful abstention.

Explicit `summarize-semantic` and `answer-semantic` commands add a native
faithfulness assessment for each complete summary bullet or answered question.
They preserve the original source result and append a separate, explicitly
uncalibrated same-model diagnostic. Review uses the complete original document
or passages; it does not certify that a displayed citation alone supports its
prose. All statement judges preflight before review inference and share one
whole-request work allowance and deadline. See
[INT4 summary and answer review](docs/source-semantic.md) for complete options,
CLI examples, evidence scope, resource admission and the hosted API.

Complete documents can use `summarize-semantic-map` and
`answer-semantic-map --question FILE --synthesize-answer`. Summaries support
the exact final bullet union or explicit flat/hierarchical synthesis; QA
supports flat or hierarchical answer synthesis. Every final bullet or exact
question/answer claim is reviewed against all chunks of the original source.
The original generation, source citations and native receipts remain intact.

These two complete-document commands share one nonrefundable five-axis
generation-plus-review allowance and one cumulative compact-tokenizer ledger,
including failed preparation. Serial execution and one persistent numerical
team are available; source, compiler, private question and output owners stay
charged through physical join and checked publication. See the
[complete-document INT4 summary/QA review guide](docs/int4-semantic-source-document.md)
for the five modes, complete policy JSON, commands and resource contract.

`source-int4 summarize-semantic-map-corpus` and
`source-int4 answer-semantic-map-corpus --synthesize-answer`
apply those same complete-document operations to ordered NDJSON with one
resident model and optional persistent CPU team. Each record uses the fixed
policy. QA reads an exact private `task_args.question` on each record, or
accepts `--question FILE` to share one question with empty task arguments.
`--max-question-bytes` bounds the per-record mode before population IO.
Generation plus final
full-source review publishes as one combined result. Separate population
native, mask, discovery/answer verification, reducer and tokenizer ceilings survive failures
and flushes; they default to one document's allowance. Require `run_complete`
and exit zero for complete-population success. The guide describes the
record format, cumulative `--max-run-*` flags and admission contract.

The matching `summarize-semantic-map-job start|resume` and
`answer-semantic-map-job start|resume` commands retain complete reviewed
documents in the explicit authenticated job store. Resume binds the original
population, every per-record question or shared private question,
generation/review policies and immutable
lifetime budgets; only pending records run. A failed review cannot commit a
generation-only result. Per-record jobs admit the combined source and question
capacity and the complete encoded input envelope; the native work journal and
both verification pools preserve their lifetime ceilings across resume. See the
[retained INT4 complete-document review guide](docs/int4-semantic-source-document-jobs.md)
for input retention, metadata-only completion, materialization and embedding APIs.

The single-request summary and answer review commands also accept
`--prefill-rows 1..64` for generation and every complete-statement review.
This composes with `--compute-threads` and compact input. Coordinator prompt
scratch and fixed worker storage are separately admitted before private IO;
source reservations and cumulative review limits retain their existing scope.
Semantic summary/answer batches and retained jobs use the same bounded prompt
path throughout all records and reviews. Prompt width may change on resume
after fresh admission without changing the task or renewing lifetime work.

All three composed review commands (`extract-semantic`, `summarize-semantic`
and `answer-semantic`) also accept `--input-encoding safe-bpe-v1`, including
source conversion, digest-pinned snapshots and persistent `--compute-threads`
teams. One cumulative tokenizer allowance covers the original schema/source/QA
metadata and every review claim and evidence window. Exact original citations
remain authoritative. Compact output includes the selected policy and actual
whole-request tokenizer work; byte-default output keeps its existing shape.
See [compact semantic input](docs/source-semantic.md#compact-input-across-generation-and-review)
for the four independent work caps and preparation-memory defaults.

Single-request `answer` reads a JSON object instead of plain document text:

```json
{"question":"Where does Alice work?","passages":[{"id":"p1","text":"Alice works in Shanghai."}]}
```

```bash
fnlp candidate source-int4 answer question.json \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192
```

Each task accepts `--options FILE` with its complete typed options. For
example, an NER options file can contain
`{"types":["person","location"],"max_entities":8,"max_mention_scalars":128}`.
Unknown fields, duplicate keys and incomplete options reject. Source bytes,
including whitespace, Unicode and literal control-marker text, stay intact.
The trusted planner excludes template control tokens from untrusted input.
The bounded commands use constrained greedy decoding with thinking disabled.
`--max-new-tokens` includes terminal EOS; `--max-result-bytes` bounds the whole
typed result. Prompt plus reserved output must fit the selected context.

### Resident summary and answer review populations

`summarize-semantic-batch` and `answer-semantic-batch` apply the existing
generation and complete-source review to ordered NDJSON. One source compiler,
judge, vocabulary, model and native workspace serve the entire stream. Each
successful record preserves its original cited result and the complete
correlated review. Failed generation or review publishes no combined result
for that record; successful answer abstention remains explicitly `not_checked`.

Summary records contain the original source and omit `task_args`:

```json
{"id":"report-1","text":"Alice works in Shanghai."}
```

QA records put the question in `text` and original evidence in a passages-only
`task_args` object:

```json
{"id":"question-1","text":"Where does Alice work?","task_args":{"passages":[{"id":"p1","text":"Alice works in Shanghai."}]}}
```

`--options FILE`, or the typed source-task default, fixes generation settings
for every record. Required `--semantic-options FILE` fixes the explicit review
policy. Records cannot replace either policy or supply a budget, task selector,
prompt or execution identity. Summary records reject non-null `task_args`;
answer records require passages. Both commands accept exact `{"flush":true}`
controls, with IDs reusable only after the previous epoch drains.

Using the illustrative review policy in
[source-semantic.md](docs/source-semantic.md#complete-review-options), this declares
work for at most 100 complete QA attempts:

```bash
fnlp candidate source-int4 answer-semantic-batch questions.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 32768 --semantic-options source-semantic.json \
  --compute-threads 4 --prefill-rows 8 --max-requests 100 \
  --max-total-output-bytes 536870912 \
  --max-total-forward-positions 10000000 \
  --max-total-projected-logits 20000000000 \
  --max-total-attention-pairs 100000000000000 \
  --max-total-dot-products 1000000000000000 \
  --max-total-multiply-accumulates 100000000000000000 \
  --max-total-mask-node-visits 200000000000
```

Use `summarize-semantic-batch` with summary records for the same resident
workflow. The five native totals default to **one** record's
`semantic-options.max_model_work`, and the mask total defaults to one record's
`--max-mask-node-visits`. Every total must cover a complete attempt.
`--max-requests` never multiplies these ceilings. An admitted attempt spends
its conservative generation-plus-review allowance even if it fails, and
records, statements and flushes never replenish the run's work.

For QA, `--max-input-bytes` caps the aggregate question, joined passage text and
canonical passage manifest. `--max-line-bytes` separately caps the serialized
envelope. Every original source and review must fit the context; passages are
not selectively dropped, retrieved or truncated. `--input-encoding safe-bpe-v1`
shares one tokenizer ledger per record across generation and all reviews.
Serial execution and one persistent `--compute-threads` team support source
conversion, independently pinned snapshots and optional snapshot saving.
`--prefill-rows 1..64` applies bounded layer-major prompts to generation and
every review head. Coordinator prompt scratch is quoted once at its peak,
separately from fixed worker buffers; records and flushes do not multiply
these reservations or renew any work allowance.

The complete memory peak is admitted before source options, population or
model IO; only the bounded semantic-options file is read first. Every stdout
frame carries the uncalibrated same-model scope. Earlier complete records
remain valid after a later error; whole-run success requires `run_complete`
and exit zero after physical worker join. Bounded stderr diagnostics preserve
the original cancellation cause without private options, question or passage
content. Compilation, runtime regressions, model replay and quality gates
remain pending.

### Ordered INT4 source-task batches

`ner-batch`, `keyphrases-batch`, `summarize-batch` and `answer-batch` reuse one
resident model and vocabulary throughout an ordered NDJSON run. The default
uses one serial native engine:

All four commands also accept `--input-encoding safe-bpe-v1`, including their
team, cohort and packed-cohort routes. Original source bytes and citation offsets
remain authoritative. Each QA record shares one tokenizer allowance across its
question, original passage manifest and joined evidence; metadata never becomes
citation evidence. The actual tokenized prompt must still fit the complete
context and reserved output. Encoder policy, transient workspace and optional
event provenance follow the same [structured-stream contract](docs/int4-structured-encoding.md)
as extraction. No truncation or automatic encoding fallback occurs.

```bash
fnlp candidate source-int4 keyphrases-batch documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 --max-requests 1000 \
  --max-total-input-bytes 67108864 --max-total-output-bytes 67108864 \
  > phrases.ndjson
```

All four source-batch commands accept `--compute-threads 2..64` for one
persistent output-row team spanning the entire stream. Original source bytes,
passages, byte/scalar offsets, citations, grammar masks and independent task
finalizers keep their existing authority. Selected-row execution can use the
same workers. Thread count changes physical execution and its optional
`compute_schedule` metadata; it does not change task identities or grant more
native/mask work. The final completion is published after worker join under
the original deadline, with charged IO retained through flush. Library callers
use `batch_int4_source_with_threads`. This schedule excludes document cohorts
and packed prefill; `--compute-threads 1` retains the serial route.

Add `--cohort-documents N` (1 through 64) to execute independent documents
through shared native INT4 layer/projection groups. For example:

```bash
fnlp candidate source-int4 keyphrases-batch documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 32768 --context-tokens 1024 --max-new-tokens 128 \
  --cohort-documents 4 > phrases.ndjson
```

Each row keeps its original prompt, source or QA passages, independent KV,
grammar, task budget and finalizer. The CLI prices the complete declared
window, one preparation lookahead and all retained results before input/model
IO. A window that does not fit is refused; its width is never silently reduced.
The complete cohort result, including its envelope, is limited to 64 MiB.
Native contexts use exact prepared row sizes within that reservation.
Interactive producers must fill a window or send `{"flush":true}` before
waiting for output; EOF also drains the final partial window. See
[structured INT4 cohorts](docs/int4-structured-cohorts.md) for memory,
delivery and qualification details.

Add `--prefill-rows P` (1 through 64) to pack at most P total prompt and already
sampled feedback positions per native pass. The cap is independent of document
count, so a pack can be smaller than the live window. The CLI and host reserve
the extra scratch once while keeping each document's task, KV, grammar and
logical work bounds. The default cohort schedule is unchanged. This explicit
candidate route adds no measured parity or throughput claim; see
[packed structured passes](docs/int4-structured-cohorts.md#packed-prompt-and-feedback-passes).

For NER, keyphrases and summary, the ordinary record is `{"id":"d1","text":"..."}`.
Shipped options apply unless a complete typed `task_args` or `--defaults FILE`
supplies bounded alternatives. Batch defaults use `SourceBatchArgs`, including
the task selector, options and budget; they differ from the single-request
`--options` file. Records cannot switch task families or raise admitted
budgets. Each record must cover its native KV reservation; cohort-wide memory
never becomes permission to widen an individual record's task budget.

For `answer-batch`, each record's `text` is the **question** and its
`task_args.passages` holds the separate evidence. There is no implicit QA
passage default. This complete example uses the default 2048-token context
and 512-token output allowance:

```jsonl
{"id":"q1","text":"Where does Alice work?","task_args":{"task":"answer","passages":[{"id":"p1","text":"Alice works in Shanghai."}],"options":{"max_answer_scalars":2048,"max_citations":8,"max_quote_scalars":256},"budget":{"max_input_tokens":1536,"max_output_tokens":512,"max_output_bytes":1048576,"max_grammar_states":4096,"max_kv_bytes":369098752}}}
```

Output frames use `protocol: "fnlp-candidate-int4-source-batch-v1"` and keep
the canonical inner event under `record`. Every frame names the fixed task,
actual model-content digest, group width, kernel and candidate provenance.
`{"flush":true}` completes an epoch before IDs may be reused. Native work,
mask visits, checkpoints and total transport allowances remain cumulative
across epochs. **Whole-run success requires `record.event: "run_complete"`
and exit code 0.** Earlier completed records remain valid after a later
failure, and any failed document makes the process exit nonzero.

The library surfaces are `SourceTaskPlanner::plan_int4_with_control`,
`NlpEngine::execute_int4_source_task`, and `NlpEngine::batch_int4_source` with
`Int4SourceCorpusConfig`. `NlpEngine::batch_int4_source_cohorts` uses the same
configuration and returns the ordinary stream summary plus separate physical
grouping counters. Those counters do not establish measured throughput.
Execution identities retain strict-quantized-v2,
the actual model/group partition and task-specific prompt, grammar and policy
digests. This addition covers bounded single-context tasks and ordered
item-local streams. Their opt-in durable jobs and the complete-document NER,
keyphrase, cited-summary and question-answering routes are described below.
Build verification, model-present correctness and
quality qualification remain pending gates.

## Implemented candidate INT4 complete-document question answering

`fnlp candidate source-int4 answer-map` asks **one exact question of every
nonblank chunk of one complete UTF-8 document**. The question comes from the
private `--question FILE` (at most 16 KiB); document input may be a file or
`-` for stdin. Question and document bytes are retained without normalization.
The pinned tokenizer, trusted template, actual question and complete typed
answer options determine each chunk's available context. All chunks and their
combined native work preflight before the first forward.

For example, use an independently pinned local candidate snapshot:

```bash
fnlp candidate source-int4 answer-map report.txt \
  --question question.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 32768 --group-width 128 --cohort-chunks 4
```

`--cohort-chunks N` explicitly shares native decoder layers across the nonblank
passages in each window of up to N original source chunks. N must be 1 through
64 and cannot exceed `--max-chunks`; omitting it retains serial execution.
Every passage keeps its original question, options, causal context and task
budget. Whitespace-only chunks remain in the ordered document with zero native
work, and an all-whitespace window allocates no native engine. The complete
question/source preparation, logical result frontier, citation storage and
simultaneous native/decoder memory must fit admission before inference.

The same command accepts `--source-dir DIR --source-manifest FILE` for explicit
source conversion. Optional `--save-snapshot NEW_FILE` persists the loaded
model only after complete-document preflight. A saved model remains a complete
candidate snapshot even if later question execution fails.

The default result preserves every chunk in original order: native answers, explicit
uncalibrated model abstentions, and whitespace-only chunks. Each citation keeps
every compatible occurrence within its contributing chunk, lifted to original
document byte and Unicode-scalar coordinates. Different answers remain visible;
there is no majority vote, selected global answer, retrieval, or cross-chunk
neural synthesis. Citation checks establish source membership, not semantic
entailment. A decoding failure, cancellation or exhausted budget returns no
document result and never becomes an abstention. Empty or wholly whitespace
documents are refused.

The independent-QA document stays under `output`. With cohorts enabled,
`cohort_schedule.physical.chunks` equals `output.native_chunks`, and
`cohort_schedule.physical.cohorts` counts source windows containing native
passages. `output.mapped.map_batches` includes all logical source windows,
including whitespace-only windows. With `--synthesize-answer` or
`--hierarchical-answer`, the same option batches discovery before the dependent
scalar evidence passes; those results retain discovery under `output.discovery`.
Complete-document jobs accept the same opt-in while retaining whole-document
durable commits and authenticated resume settings. See
[structured INT4 cohorts](docs/int4-structured-cohorts.md).

`--options FILE` supplies the complete per-chunk `AnswerOptions` object:

```json
{"max_answer_scalars":2048,"max_citations":8,"max_quote_scalars":256}
```

The independent complete-document citation budget uses `--max-qa-citations`
(default 4096), `--max-qa-evidence-spans` (16384), and `--max-qa-scan-steps`
(67108864). These limits never renew for another chunk. Existing map limits
also bound all five native work axes, cumulative mask visits,
chunk count and full-result bytes. Admission prices both preparation owners,
full KV, original-passage and lifted evidence, reduction, and publication.
The guarded output survives bounded staging, writing and flushing of one
`fnlp-candidate-int4-document-qa-v1` JSON response; question text and paths are
not included in public provenance. Source parsing and blocking IO observe the
end-to-end deadline cooperatively.

Library callers use `SourceTaskPlanner::preflight_int4_question_with_control`,
`SourceTaskPlanner::plan_int4_question_with_control`, and
`NlpEngine::answer_int4_document` with `Int4SourceMapConfig<SourceQuestion>`.
`NlpEngine::answer_int4_document_cohorts` additionally executes each nonblank
source window through shared native decoder layers. Set
`mapping.reduction.map_batch_chunks` to select the maximum source chunks per
window; whitespace-only chunks remain in the result and occupy no native row.
The returned `.document` preserves all passage answers and citations, while
`.cohorts` reports actual nonblank rows and nonempty native windows. Complete
question/source preparation, every source chunk's frontier, independent
citation storage and the native/decoder peak remain admitted together.
This is a candidate feature; compilation, model-present correctness and
quality qualification remain pending controller-selected gates.

### INT4 neural answer synthesis

Add `--synthesize-answer` to `answer-map` to request one final native answer
from **all collected verbatim source evidence**. The original question and
typed answer options are reused. Generated chunk answers remain visible in
the completed output but never enter the final prompt as source facts.

```bash
fnlp candidate source-int4 answer-map report.txt \
  --question question.txt --synthesize-answer \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 8192 --group-width 128 \
  --max-synthesis-passages 32 --max-synthesis-evidence-bytes 16384 \
  --max-total-mask-node-visits 130000000000
```

The passage cap defaults to 32 and can explicitly rise to 1,024 through
`--max-synthesis-passages` for larger evidence populations. That cap applies
only to the synthesis request; ordinary passage QA keeps its existing limit.
The logical quote-byte cap defaults to
`min(--max-input-bytes, 16384)`. Every distinct `(chunk, quote)` passage must
fit both limits, plus the actual question, manifest, token and context
capacity. There is no top-k quote selection, silent truncation or automatic
fallback to a subset. The byte cap alone does not ensure context fit.
Insufficient room produces no document result.

All map passes and the maximum-context final pass are reserved together
before the first forward on the actual model's five INT4 work axes and the
same total mask allowance. The `--max-qa-*` citation-verification counters
span discovery, quote collection and original-coordinate citation lifting;
they do not renew for synthesis. Memory admission includes all map results,
quote passages, verifier owners, temporary final decoding and guarded output.
One hosted invocation retains the same resident model through every phase.

Add `--cohort-chunks N` to share native layers across discovery chunks before
this final scalar answer pass. The complete scalar context is admitted before
discovery, and its engine allocates only after discovery engines drain and
verified evidence exists. The hosted entrypoint is
`NlpEngine::synthesize_int4_document_answer_cohorts`. Its `.document` keeps the
complete answer result, while `.discovery_cohorts` reports discovery only.

The completed `fnlp-candidate-int4-answer-synthesis-v1` response keeps every
chunk answer and adds the final answer, abstention or explicit
`no_evidence_collected` status. Empty evidence skips the final neural pass;
a failure never becomes an abstention. Final citations preserve every exact
original-source occurrence reachable through the collected quotes. Neither
generated chunk answers nor invented offsets can establish citation authority.
Work and verification receipts show both discovery and synthesis usage.

Answerability remains `uncalibrated`, citation membership is structural, and
semantic support remains `not_assessed`. The selected quotes may miss relevant
context; synthesis does not establish full-document equivalence, recall,
factual correctness or contradiction resolution. The unchanged default
`answer-map` behavior still returns independent answers only.

Library callers use
`SourceTaskPlanner::preflight_int4_question_synthesis_with_control`,
`SourceTaskPlanner::plan_int4_question_synthesis_with_control` and
`NlpEngine::synthesize_int4_document_answer` with
`Int4SourceMapConfig<SourceQuestionSynthesis>`. Both source conversion and
independently pinned snapshots follow this path. An explicitly requested
snapshot is saved after complete-map and reserved-final-pass preflight and
survives later evidence-fit failure. Compilation, native execution and task
quality remain pending their named validation gates.

### INT4 hierarchical answer synthesis

Add `--hierarchical-answer` alongside `--synthesize-answer` to reduce a larger
collected evidence set through bounded, question-aware levels. Every native
pass receives the **same original question and typed answer options**, plus
verified source quotations. Generated answers remain output data; their prose
never becomes evidence for the next level.

```bash
fnlp candidate source-int4 answer-map report.txt \
  --question question.txt --synthesize-answer --hierarchical-answer \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 8192 --group-width 128 \
  --max-synthesis-passages 256 --max-synthesis-evidence-bytes 65536 \
  --answer-max-levels 8 --answer-max-passes 16 \
  --max-total-mask-node-visits 160000000000
```

The complete initial evidence population must fit `--max-synthesis-passages`
and `--max-synthesis-evidence-bytes`; hierarchy does not bypass those caps or
silently discard evidence to enter the first level. Each level partitions its
entire ordered frontier into groups that fit the **actual question, canonical
passage manifest, joined quotation bytes, exact tokens and context**. A single
quotation that cannot fit is refused without splitting or truncation. All
groups in a level are prepared and authenticated before that level's first
native forward. Only independently verified quotations selected by those
groups enter the next level, retaining their reachable original-document byte
and Unicode-scalar origins.

This is explicitly **lossy evidence selection**. An intermediate answer can
omit relevant quotations or abstain on a group even when a broader context
could support an answer. Hierarchy therefore does not establish recall,
full-document equivalence, factual correctness or contradiction resolution.
Citation validity remains structural, semantic support remains `not_assessed`,
and answerability remains `uncalibrated`.

Hierarchy controls require `--hierarchical-answer`; that flag in turn requires
`--synthesize-answer`. Neither single-pass synthesis nor independent chunk QA
automatically falls back to hierarchy.

| Control | Default | Maximum | Scope |
|---|---:|---:|---|
| `--answer-max-levels` | 8 | 16 | Includes the final single-group level |
| `--answer-max-passes` | 16 | 256 | All additional native passes, including final |
| `--answer-max-tokenizer-calls` | 8,192 | 65,536 | Exact grouping attempts across all levels |
| `--answer-max-tokenizer-bytes` | 67,108,864 | 1,000,000,000 | Grouping bytes, including repeated question and canonical manifests |

Every limit must be positive. The five native work ceilings, total mask
allowance, and `--max-qa-*` verification counters remain shared across discovery
and all levels. Every permitted additional pass is reserved at maximum context
before discovery. The example explicitly raises total masks to cover the
default ceiling of 64 map calls plus 16 additional passes; it does not multiply
any work allowance automatically. Memory admission includes retained native
pass transcripts, original-source citation fanout, evidence frontiers and
complete-level planning witnesses. Exhausted limits, nonprogress, failed
verification, cancellation or native failure produces no complete result.

The `fnlp-candidate-int4-answer-hierarchy-v1` response retains every discovery
result, every native hierarchy pass, lifted citations, level geometry and
cumulative work receipts. `output.final_pass` indexes the final entry in
`output.passes`; its `answer` field is the final cited answer or model
abstention. The result distinguishes four outcomes: `answered`, `abstained`,
`no_evidence_collected`, and `evidence_exhausted`. The latter means intermediate
passes left no quotations for another level; it does not assert calibrated
unanswerability. Both empty-evidence outcomes have no final pass.

`--cohort-chunks N` also applies here: discovery chunks share native layers,
then the original scalar hierarchy processes each complete evidence level
unless `--cohort-hierarchy-groups` is independently enabled.
Every permitted pass's native transcript remains included in output admission.
`NlpEngine::synthesize_int4_document_answer_hierarchy_cohorts` exposes this
schedule through the library with separate `.discovery_cohorts` statistics.
For native grouping within hierarchy levels, use
`NlpEngine::synthesize_int4_document_answer_hierarchy_grouped` and the
[hierarchy schedule](#native-cohorts-within-int4-hierarchy-levels) below.

Library callers use
`SourceTaskPlanner::preflight_int4_question_hierarchy_with_control`,
`SourceTaskPlanner::plan_int4_question_hierarchy_with_control`, and
`NlpEngine::synthesize_int4_document_answer_hierarchy` with
`Int4SourceMapConfig<SourceQuestionSynthesis>` plus `QuestionHierarchyLimits`.
The completed run's `answer()` accessor returns the final `SynthesisAnswer`
when a final pass exists. Explicit source conversion and independently pinned
snapshot loading share this path. Optional snapshot save follows complete-map
and all-permitted-pass preflight and survives later task failure. Compilation,
native execution and task quality remain pending controller-selected gates.

## Implemented candidate INT4 whole-document source tasks

The three commands `fnlp candidate source-int4 ner-map`, `keyphrases-map`
and `summarize-map` process **one complete UTF-8 document**. The pinned
tokenizer partitions the source without normalization or omission, including
whitespace and CR/LF. The exact selected task, options, schema and prompt
scaffold determine each chunk's available context. All chunks and their
combined work preflight before the first native forward.

`ner-map` retains typed entity results and all independently verified
compatible occurrences within each contributing chunk, lifted to the
original document's byte and Unicode-scalar coordinates. By default,
`keyphrases-map` retains exact-source phrases and their per-chunk ranks.
Both default outputs preserve the complete ordered chunk population and its
lineage. Explicit `--reduce-keyphrases` selects the global exact ranking
described below.

For example, process a document from the pinned local conversion sources:

```bash
fnlp candidate source-int4 ner-map report.txt \
  --source-dir /models/Nanbeige4.2-3B \
  --source-manifest /models/nanbeige-source-manifest.json \
  --memory-mib 8192 --group-width 128 \
  --max-chunks 64 --max-input-bytes 1048576
```

Use a previously converted, independently pinned snapshot for repeated
document processing:

```bash
fnlp candidate source-int4 keyphrases-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 8192 --group-width 128
```

The optional local `--options FILE` uses the selected task's **complete**
single-source options. Examples are
`{"types":["person","organization","location"],"max_entities":64,"max_mention_scalars":256}`
for NER and `{"max_phrases":16,"max_phrase_scalars":256}` for
keyphrases. Unknown keys, duplicate keys, partial options and task switching
are refused. Free-text generation controls and prefill overrides are not
accepted.

For `ner-map`, `keyphrases-map` (including `--reduce-keyphrases`),
`summarize-map` and `answer-map`, `--cohort-chunks N` explicitly groups 1 through
64 independent discovery chunks through the native INT4 decoder. The width
cannot exceed `--max-chunks`; the complete declared native/decoder window,
all prepared chunks, reduction frontier and final output must fit admission.
The final partial window uses its exact row count. Each chunk keeps its
original task budget, source grammar and causal context, and all original-source
occurrences are independently verified and lifted through the existing reducer.
Whole-document work, masks and verification allowances never renew per window.
The original result remains under `output`; `cohort_schedule` carries the
declared width and actual physical counts. Raw maps and independent QA expose the chosen schedule
in `output.mapped.map_batches`; aggregate summaries and ranked keyphrases use
`output.map_batches`. All aggregate candidates and evidence survive until the
complete document's final selection. Omitting the flag retains serial execution.

Neural summary/answer synthesis and explicit hierarchy accept the same option.
Only discovery runs in cohorts; dependent evidence passes retain their scalar
execution and complete work/verification limits. Their `cohort_schedule.execution`
is `cross_chunk_constrained_discovery_cohorts`, and physical counters cover
`output.discovery` only. Native admission reserves the larger discovery/scalar
phase peak before execution. Complete-document jobs use the same discovery
schedule inside each atomic document attempt, with declared schedule metadata
and the original semantic result in the durable spool.
The library's `NlpEngine::map_int4_source_cohorts` additionally supports raw
independent summary chunks through `SourceMapTask::Summarize`. It returns the
complete `.document` and `.cohorts` statistics under one output guard, with
`Int4SourceMapConfig.mapping.reduction.map_batch_chunks` selecting the window.
This raw summary API does not perform the CLI's document-wide bullet union or
neural synthesis. See [structured INT4 cohorts](docs/int4-structured-cohorts.md)
for memory and ownership details. Numerical parity and performance remain
unqualified until the named model-present validation runs.

### Complete exact keyphrase ranking

`keyphrases-map --reduce-keyphrases` executes native extraction on every
original chunk, independently verifies source membership and returns one
deterministic document-wide ranking. Only byte-identical phrases merge;
case, whitespace and Unicode spelling remain exact. All candidates and
their original-coordinate evidence survive every intermediate reduction.
`--document-keyphrases` selects the final top-k once, after the complete
original chunk population has finished.

```bash
fnlp candidate source-int4 keyphrases-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 32768 --group-width 128 \
  --reduce-keyphrases --document-keyphrases 12 --cohort-chunks 4
```

The optional `--options FILE` still controls each native chunk independently.
For example, `{"max_phrases":16,"max_phrase_scalars":256}` permits sixteen
proposals per chunk while the command above retains twelve final phrases.
The cohort width shares native decoder layers across independent chunks; it
does not prune their proposals or widen any chunk's task budget. The complete
candidate/evidence frontier is admitted even when only one final phrase is
requested. Omit `--cohort-chunks` for the original serial map execution.
Candidates are ordered by distinct supporting-chunk count descending, sum
of local ranks ascending, earliest original byte offset ascending, then
exact lexical bytes. Repeated occurrences in one chunk retain all their
verified spans but contribute one support vote. This deterministic policy
does not perform neural reranking or assign calibrated probabilities.

| Ranked-mode flag | Default | Scope |
|---|---:|---|
| `--document-keyphrases` | 16 | Final selected phrases |
| `--max-unique-keyphrases` | 4,096 | Complete union before final selection |
| `--max-keyphrase-evidence-spans` | 65,536 | Complete original-coordinate occurrence evidence |
| `--max-keyphrase-value-bytes` | 4,194,304 | Aggregate value and conservative stored-field charge |
| `--max-keyphrase-scan-work` | 536,870,912 | Independent reducer source reverification across all chunks |
| `--max-keyphrase-result-bytes` | 4,194,304 | Complete ranked-document result envelope |

These flags require explicit `--reduce-keyphrases` and are accepted only by
the keyphrase task. Aggregate and full result caps must fit the map/reduction
frontier configured by `--max-map-result-bytes`; `--max-result-bytes` remains
the native per-chunk output cap. Source-field verification, all five INT4
work axes and masks retain their separate complete-document ceilings.
Exhausting the candidate, evidence or scan budget returns no complete result;
the reducer never makes the request fit by pruning intermediate candidates.

The `fnlp-candidate-int4-keyphrase-ranking-v1` envelope retains exact phrase
text, original UTF-8 byte and Unicode-scalar spans, chunk support, local-rank
sums, omitted-candidate count and complete work accounting. It retains no
native token transcripts. Memory admission still includes native outputs and
the complete candidate/evidence frontier during execution. Source conversion
and independently pinned snapshots use the same path, and optional snapshot
save follows complete-document preflight.

Library callers use `Int4KeyphraseLimits` and
`NlpEngine::reduce_int4_keyphrases_document` with `Int4SourceMapConfig`.
`NlpEngine::reduce_int4_keyphrases_document_cohorts` additionally runs each
map window through shared native decoder layers before the same complete
exact-text ranking. Its result contains the original `.document` plus physical
`.cohorts` statistics. The configured `mapping.reduction.map_batch_chunks`
selects the width; all chunk plans, native/decoder peak memory, complete
candidate/evidence frontier and final output must be admitted together.
The complete native candidate union is deterministic for fixed native
outputs; model selection is not a recall guarantee, chunk boundaries may
split phrases, and single-context equivalence remains unestablished.
Compilation, native correctness, parity and task quality remain pending
their named validation gates.

### Complete cited-summary union

By default, `summarize-map` executes the cited summary task on every chunk, independently
checks source membership, and returns one deterministic ranked union.
Only **exact bullet text** deduplicates candidates. All independently
verified citations survive intermediate reductions; the final
`--max-summary-bullets` cap is applied once after every chunk completes.
Ranking uses distinct supporting chunk count, local rank sum, earliest
source occurrence, and then exact bullet text as a deterministic tie-break.
Add `--cohort-chunks N` to run the native maps in shared-layer windows before
this same complete-document union. Every bullet and citation still reaches
the reducer; `--max-summary-bullets` does not reduce the admitted map/frontier
storage. Size `--memory-mib` for the complete simultaneous native window and
retained evidence. With `--synthesize-summary` or `--hierarchical-summary`, the
same option batches discovery before the separately bounded neural passes
described below.

For a `summary-options.json` file:

```json
{"max_bullets":8,"max_bullet_scalars":512,"max_citations_per_bullet":4,"max_quote_scalars":256}
```

```bash
fnlp candidate source-int4 summarize-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 8192 --group-width 128 \
  --options summary-options.json \
  --max-summary-bullets 12
```

Here the options file permits up to eight bullets **per chunk**, while the
command permits twelve bullets in the complete final union. The independent
summary aggregation budgets default to 4,096 unique bullets, 16,384
citations, 65,536 evidence spans, 4 MiB of aggregate value storage and
536,870,912 verification scan steps. Their explicit switches are
`--max-summary-unique-bullets`, `--max-summary-citations`,
`--max-summary-evidence-spans`, `--max-summary-value-bytes` and
`--max-summary-scan-steps`. These switches are accepted only for
`summarize-map`.

This default mode is deterministic reduction of independently generated cited bullets.
It performs no neural hierarchical synthesis, paraphrase reconciliation or
contradiction resolution. Citation validity proves structural source
membership; semantic support and quality remain unassessed. Chunk boundaries
may split context, and support frequency is not calibrated importance or
confidence. The output retains these limitations and reports any final
omitted-bullet count.

### INT4 neural summary synthesis

`summarize-map --synthesize-summary` adds one native summary pass over the
**complete set of independently verified verbatim source quotes** collected
from every chunk summary. The generated map bullet text never enters the
evidence document. Duplicate quotes are verified before deduplication, and
every final citation is lifted back to all compatible occurrences reachable
through those quotes in the contributing original chunks, using exact byte and Unicode-scalar
coordinates. The independent map summaries remain in the completed result.

```bash
fnlp candidate source-int4 summarize-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 8192 --group-width 128 \
  --options summary-options.json \
  --synthesize-summary --synthesis-bullets 6 \
  --max-synthesis-evidence-segments 256 \
  --max-synthesis-evidence-bytes 65536 \
  --max-total-mask-node-visits 130000000000
```

The same flags accept the explicit `--source-dir` / `--source-manifest`
conversion route. `--options` controls each map summary;
`--synthesis-bullets` changes only the final neural bullet cap and otherwise
inherits the options file's cap. The exact-union `--max-summary-*` controls
conflict with synthesis so they cannot be silently ignored.

This mode does not select a top-k subset of quotes to force context fit.
All collected evidence, including separators, must fit the declared segment
and byte ceilings and the actual final prompt/token/context capacity. A
single-pass overflow fails with no document result. The byte limit alone
does not guarantee token fit. Empty evidence is reported explicitly without
a fabricated final model pass. Native failure, malformed evidence or budget
exhaustion is never converted to an empty successful summary.

Discovery and the final pass share the five complete-document work ceilings
and `--max-total-mask-node-visits`. A maximum-context final pass is reserved
before discovery starts; unused map decoding work does not create a new
allowance. The example's mask ceiling accommodates 64 maps plus one final
pass at the default per-pass ceiling. Independent verification also stays
nonrenewable across discovery, evidence collection and citation lifting:
`--max-synthesis-fields`, `--max-synthesis-matches` and
`--max-synthesis-scan-steps` default to 4,096 fields, 16,384 occurrence checks
and 67,108,864 scan steps. The map verification limits may tighten that same
allowance. Synthesis preparation, evidence copies, verifier storage and final
output are included in the modeled memory admission.

Successful stdout uses `fnlp-candidate-int4-summary-synthesis-v1`. It reports
the original map results, final bullets, actual and reserved native work,
mask work, evidence cardinality and verification usage. Citation membership
is structural; semantic support remains `not_assessed`. Collected evidence
may omit relevant source context, and this mode does not claim full-document
equivalence, factual correctness, recall or contradiction resolution.
Hierarchical quote compression is not enabled by this flag.

Add `--cohort-chunks N` to batch the independent discovery maps. The final
evidence-only pass stays scalar and retains its full pre-reserved context and
work allowance. Discovery engines drain before scalar allocation; empty evidence
allocates no final engine. `NlpEngine::synthesize_int4_source_summary_cohorts`
returns the complete `.document` plus discovery-only `.discovery_cohorts`.

Library callers use
`SourceTaskPlanner::plan_int4_summary_synthesis_with_control` and
`NlpEngine::synthesize_int4_source_summary` with
`Int4SourceMapConfig<SourceSummarySynthesis>`. Optional snapshot saving occurs
after all map prompts and final-pass reserves preflight; a saved snapshot
survives a later evidence-fit failure. These implementation fixtures do not
establish model quality, runtime parity or release qualification.

### INT4 hierarchical summary synthesis

`summarize-map --synthesize-summary --hierarchical-summary` handles collected
evidence that needs more than one synthesis context. It explicitly opts into
**lossy quote selection across bounded levels**. Single-pass synthesis keeps
its all-evidence-fit requirement and never switches to this mode automatically.

At each level, the pinned source encoder partitions the complete ordered
evidence frontier into context-sized groups. Every group is planned before
that level's first forward. Each group produces a cited summary; only the
independently verified original-source quotes selected by those summaries
enter the next level. Generated assertions never become source evidence.
All groups are processed, but source quotes not selected by an intermediate
summary can be lost. This tradeoff is recorded in the result's semantics.

```bash
fnlp candidate source-int4 summarize-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 8192 --group-width 128 \
  --options summary-options.json \
  --synthesize-summary --hierarchical-summary --synthesis-bullets 6 \
  --summary-max-levels 8 --summary-max-passes 16 \
  --max-synthesis-evidence-segments 256 \
  --max-synthesis-evidence-bytes 65536 \
  --max-total-mask-node-visits 160000000000
```

The example's total mask allowance prices 64 maps plus 16 additional passes
at the default per-pass ceiling. Work limits remain finite and shared;
requesting more passes does not multiply the five native work ceilings or
the total mask allowance. Every permitted pass is reserved at maximum context
before discovery, including the final pass. Unused map tokens and smaller
later frontiers do not renew that allowance.

| Control | Default | Maximum | Scope |
|---|---:|---:|---|
| `--summary-max-levels` | 8 | 16 | All reduction levels, including the final single-group level |
| `--summary-max-passes` | 16 | 256 | Every additional native pass across every level, including final |
| `--summary-max-tokenizer-calls` | 8,192 | 65,536 | Additional exact-token grouping calls across all levels |
| `--summary-max-tokenizer-bytes` | 67,108,864 | 1,000,000,000 | Total input bytes examined by those grouping calls |

The synthesis evidence caps bound every complete frontier; independent
verification caps are shared across discovery and every level.
`--synthesis-bullets` applies to each hierarchy pass as well as the final
summary; the map options remain unchanged. An individual quote that cannot
fit, exhausted levels or passes, exhausted verification/grouping work, or a
frontier that cannot make progress returns no document result. There is no
partial successful hierarchy. Empty or exhausted evidence is reported
explicitly without inventing a final native pass.

The completed response uses `fnlp-candidate-int4-summary-hierarchy-v1` and
retains all original map results, every hierarchy pass with local and
original-coordinate citations, level boundaries, actual and reserved work,
verification usage and grouping counts. `output.final_pass` identifies the
final entry in `output.passes`; its `bullets` are the final summary. A null
final-pass index means no final summary was produced from the evidence.
Public provenance omits private source/prompt identities. Memory admission
includes retained pass outputs, source-evidence frontiers and the private
plan witnesses used to check complete levels.

Library callers use `SourceTaskPlanner::plan_int4_summary_hierarchy_with_control`
and `NlpEngine::synthesize_int4_source_summary_hierarchy`, supplying
`SummaryHierarchyLimits` alongside `Int4SourceMapConfig<SourceSummarySynthesis>`.
One hosted invocation covers the complete hierarchy. Add `--cohort-chunks N`
alone to batch discovery before the existing scalar hierarchy, or call
`NlpEngine::synthesize_int4_source_summary_hierarchy_cohorts`. Every original
map and permitted hierarchy transcript remains funded. Native phase peaks are
admitted together, with discovery engines drained before the scalar engine is
allocated; `.discovery_cohorts` reports only discovery execution.
The independent `--cohort-hierarchy-groups` option below also groups native
passes within each hierarchy level.
Original-source membership remains structural; this mode does not establish
semantic entailment, recall, factual correctness or full-document equivalence.
Compilation, model-present execution, parity and task quality remain pending
their named validation gates.

### Native cohorts within INT4 hierarchy levels

`--cohort-hierarchy-groups N` groups independent evidence passes within each
summary or answer hierarchy level through the native shared-layer decoder.
It requires `--synthesize-summary --hierarchical-summary` or
`--synthesize-answer --hierarchical-answer`. N must be positive, at most 64,
and no greater than the selected `--summary-max-passes` or `--answer-max-passes`.
The hierarchy width is independent of the discovery width:

| Scheduling flags | Discovery | Hierarchy levels |
|---|---|---|
| Neither flag | Serial | Serial |
| `--cohort-chunks 4` | Native windows of at most four chunks | Serial |
| `--cohort-hierarchy-groups 2` | Serial | Native windows of at most two independent groups |
| Both flags | Native chunk windows | Native group windows within each level |

For example, combine four discovery rows with two hierarchy rows:

```bash
fnlp candidate source-int4 summarize-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 32768 --group-width 128 \
  --synthesize-summary --hierarchical-summary \
  --cohort-chunks 4 --cohort-hierarchy-groups 2 \
  --summary-max-levels 8 --summary-max-passes 16 \
  --max-total-mask-node-visits 160000000000
```

Every level is completely planned and authenticated before native execution.
Each group keeps its own prompt, grammar, causal context and source finalizer;
completed rows fold in original order, and the next level starts only after
the current one finishes. All work, mask, evidence, verification and tokenizer
ceilings still cover the complete document. Failed groups yield no partial
hierarchy.

Before discovery, memory admission covers the componentwise maximum of the
selected discovery phase and N full-context hierarchy rows, including decoder
workspace. It also reserves N−1 additional full preparation owners alongside
the existing source, evidence, transcript and output owners. Consequently,
larger group widths may require a larger `--memory-mib`; these are ledger
reservations, not measured RSS or speed claims.

The original semantic result remains under `output`. Standalone commands add
`hierarchy_cohort_schedule` with `declared_max_groups` and actual hierarchy
statistics; discovery statistics appear separately only when requested.
Library callers use the two `*_hierarchy_grouped` host methods with
`Int4HierarchyCohortSchedule { max_groups, discovery_cohorts }`; their result
contains `.document`, optional `.discovery_cohorts`, and `.hierarchy_cohorts`.
See [native hierarchy cohorts](docs/int4-structured-cohorts.md#native-hierarchy-group-cohorts)
for the complete interface and an answer example. The new execution paths and
regression sources remain unrun; they establish no parity or performance claim.

### Compact input through complete summary and answer synthesis

The complete-document source commands accept `--input-encoding safe-bpe-v1`,
including `summarize-map --synthesize-summary`, `answer-map --synthesize-answer`
and their explicit hierarchy modes. Actual compact tokens determine context
fit while original UTF-8 bytes and byte/scalar citation coordinates remain
unchanged. Final summaries and answers still use only independently verified
source quotations; generated intermediate statements do not become evidence.

For example, select compact input for a bounded summary hierarchy:

```bash
fnlp candidate source-int4 summarize-map report.txt \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib 32768 --preparation-mib 2048 \
  --synthesize-summary --hierarchical-summary \
  --input-encoding safe-bpe-v1 \
  --max-total-tokenizer-input-bytes 16777216 \
  --max-total-tokenizer-output-tokens 16777216 \
  --max-total-tokenizer-pair-checks 268435456 \
  --max-total-tokenizer-pair-bytes 4294967296
```

For QA, use `answer-map --question question.txt --synthesize-answer` and add
`--hierarchical-answer` when bounded recursive evidence selection is wanted.
Each question, canonical passage manifest and joined evidence input shares
the same tokenizer allowance.

One cumulative ledger covers initial preflight, accepted and rejected chunk
and hierarchy probes, discovery preparation, final synthesis, every hierarchy
level, and execution reconstruction. Prepared continuations retain that
original ledger; replacing a planner with an equivalent unused one does not
renew it. Encoding exhaustion or cancellation refuses the complete document.
The input-byte and output-token totals default to eight times
`--max-input-bytes`; the pair-check and pair-byte defaults are shown above.
Per-call `--max-tokenizer-pair-checks` and `--max-tokenizer-pair-bytes`
remain separate ceilings.

Neural summaries admit collected evidence larger than a single discovery
chunk. Their compact per-call envelope, like QA's full question/evidence
envelope, is bounded by `--max-input-bytes` and the encoder's one-MiB limit.
Admission prices its complete workspace before private IO.
`--max-chunk-bytes` still limits original discovery chunks, and every actual
prompt plus reserved output must fit context. Raising the complete allowance
does not increase the original source, evidence, hierarchy, native-work or
mask limits.

Serial execution, persistent output-row teams, discovery cohorts and native
hierarchy-group cohorts keep their existing scheduling restrictions.
Successful standalone responses report `input_encoding` with the policy,
complete-operation limits and actual cumulative `work_used`, alongside any
physical schedule metadata. Default byte-mode response fields are unchanged.

The same option is available in `source-corpus`, `answer-corpus`,
`document-job start|resume` and `answer-document-job start|resume`, including
neural and hierarchy modes. Each complete document attempt receives its own
ledger, shared through preparation and execution reconstruction. Chunk and
flush boundaries do not renew it. Durable resume authenticates the policy and
all ceilings; tokenizer use remains an invocation-local allowance, while
native work and attempts retain their existing durable lifetime accounting.
Population metadata reports the policy and scope, rather than unused factory
counters as measured work.

Library callers opt in with `with_map_document_encoding` and complete
`SafeBpeWorkLimits`; a per-call compact policy alone cannot authorize
dependent synthesis. Source regressions cover exhaustion of all four work
axes, retained ownership, cancellation, real pinned tokenization, original
citations and output metadata. Compilation, executable regression runs,
model quality and performance qualification remain pending.

### Complete-document limits and delivery

The default original-source byte ceiling is 1 MiB, the chunk ceiling is 64,
and tokenization is bounded to 8,192 calls. `--max-chunk-bytes` can impose an
additional byte cap. These are independent ceilings: a document below the
byte limit can still exceed the number of chunks or task context capacity.
No truncation or successful-prefix result is substituted when a limit fails.

`--max-result-bytes` bounds each chunk result (1 MiB by default);
`--max-map-result-bytes` bounds the whole document output (16 MiB by default).
The reduction frontier has separate `--max-live-value-bytes` and
`--max-total-value-bytes` limits. Preparation defaults to 1,024 MiB, plus a
64 MiB reduction reserve. CLI admission prices all retained preparations,
the original source, full map/frontier/evidence workspace and guarded final
output; the host independently reserves the corresponding ledger charges.
Raising aggregate summary/evidence limits may require a larger
`--reduction-reserve-mib` and `--memory-mib`. These are modeled memory
reservations, not measured RSS guarantees.

The five explicit native work ceilings are `--max-forward-positions`,
`--max-projected-logits`, `--max-attention-pairs`, `--max-dot-products` and
`--max-multiply-accumulates`. Dot products count the actual selected INT4
group partition. `--max-mask-node-visits` bounds each chunk's grammar work;
`--max-total-mask-node-visits` is the nonrenewable complete-document
allowance. Independent map verification uses `--max-source-fields`,
`--max-source-evidence-spans` and `--max-source-scan-steps`; summary
reverification has its separate complete-document budgets above. None of
these aggregate work allowances renews for another chunk.

Successful stdout is one bounded JSON object with protocol
`fnlp-candidate-int4-source-map-v1`, actual model/group/kernel provenance
and the complete result under `output`. Any failed chunk, incomplete
population, cancellation, invalid citation or failed reduction prevents
publication. Output staging, write and flush retain the hosted output
guard; a write or flush error remains a failure. Optional
`--save-snapshot NEW_FILE` runs only after complete source preflight; a
completed snapshot survives a later task error.

The library surfaces are `SourceTaskPlanner::plan_int4_map_with_control`,
`NlpEngine::map_int4_source`, and `NlpEngine::summarize_int4_source`, with
`Int4SourceMapConfig` and `Int4SummaryLimits`.
`NlpEngine::summarize_int4_source_cohorts` uses the same summary limits and
complete bullet/evidence union with native chunk cohorts selected by
`mapping.reduction.map_batch_chunks`. Its `.document` retains the original
aggregate semantics and `.cohorts` reports physical execution statistics;
every candidate is retained until the complete final selection. Native
cohorts do not add neural synthesis or hierarchical reduction.
This remains the explicit
source-inventoried candidate rail. Model-present execution, quality,
performance and release qualification have not been established by these
implementation fixtures.

## Implemented candidate INT4 resident complete-source task corpora

`fnlp candidate source-int4 source-corpus` now streams complete original
documents through the existing NER, keyphrase, summary and fixed-question
pipelines with one resident model. The live route requires
`asupersync-runtime` and has no metadata-store or retained-job requirement.

| Command | Complete-document modes |
|---|---|
| `source-corpus ner` or `ner-corpus` | Independent source-grounded entity maps |
| `source-corpus keyphrases` or `keyphrases-corpus` | Independent maps; explicit `--reduce-keyphrases` for global exact candidate ranking |
| `source-corpus summarize` or `summarize-corpus` | Exact cited-bullet union; explicit flat or hierarchical neural synthesis |
| `source-corpus answer --question FILE` | Fixed-question maps; explicit flat or hierarchical evidence-based answer synthesis |

The separate `answer-corpus` route continues to accept a private question per
record. The fixed-task route accepts `{id,text,task_args?}` records with
`task_args` absent, null or empty; `text` is the complete original source.
One fixed `--options` file controls the selected per-chunk task.

```sh
fnlp candidate source-int4 summarize-corpus documents.ndjson \
  --snapshot /models/nanbeige-g128.int4snap \
  --expected-model-sha256 "$MODEL_CONTENT_SHA256" \
  --memory-mib "$MEMORY_MIB" --group-width 128 \
  --synthesize-summary --hierarchical-summary \
  --cohort-chunks 4 --cohort-hierarchy-groups 2
```

Every original discovery frontier is preflighted before its first native
forward, then sealed identities and work are compared during execution
reconstruction. All selected reduction and synthesis passes belong to one
atomic complete-document result. Explicit discovery and hierarchy group
cohorts reuse the existing native kernels and admit the complete phase peak,
without changing per-row task authority or semantic output.

All five native work flags bound the entire stream. Independent run-wide mask,
source-verification and deterministic-reducer ceilings also remain cumulative
across records, failures and flushes. The host owns source, fixed private
settings, compiled frontiers, native state, reader/writer and guarded results
through physical completion. Whole-run success requires `run_complete` and
exit zero. Original-coordinate citations establish source membership;
hierarchies remain explicitly lossy and do not establish semantic entailment.

The library API is `Int4SourceDocumentBatchPlanner` with
`NlpEngine::batch_int4_source_documents`, backed by a shared pure memory quote.
Durable document jobs reuse the same storage-neutral task/planning/backend
code and preserve their original authenticated recipe bytes. See
[resident complete-source task corpora](docs/source-corpus.md) for input,
limits, mode selection, source/snapshot acquisition and library details.

These complete-source corpora and per-record `answer-corpus` also accept
`--compute-threads 2..=64`. One persistent INT4 output-row team serves all
documents, maps, exact reducers and selected synthesis/hierarchy passes under
the same bounded invocation. The thread width changes physical execution;
it does not increase context or renew native, mask, tokenizer or verification
allowances. Admission includes worker scratch exactly once, and terminal
`run_complete` waits for physical worker join. Public `compute_schedule`
provenance reports the selected width; semantic records remain unchanged.
Width `1` keeps the serial route. Teams cannot combine with either chunk or
hierarchy-group cohorts. Library callers use
`batch_int4_source_documents_with_threads` or
`batch_int4_question_documents_with_threads` with a compatible process envelope.

Compilation, tests and native qualification remain pending the required DSR
production gate.

## Implemented candidate INT4 source-task jobs

`fnlp candidate source-int4 ner-job|keyphrases-job|summarize-job|answer-job`
adds explicit `start` and `resume` operations for the four source-task families.
One resident INT4 model serves the complete frozen population through the
existing authenticated owned-job runner. Both pinned source conversion and
independently digest-pinned snapshots are supported. This route requires
`metadata-store` and `asupersync-runtime` on Linux x86-64 or AArch64.

Prepare the same protected directory, random job ID, protected 32-byte raw
secret, and immutable `JobLimits` file used by
[INT4 extraction jobs](#implemented-candidate-int4-extraction-jobs).
For a small job of at most three items, this complete limits file provides
explicit ceilings. The work values are allowances, not measured inference
costs; set the required ceilings before starting and preserve them on resume:

```json
{
  "max_items": 3,
  "max_id_bytes": 128,
  "max_input_bytes_per_item": 65536,
  "max_snapshot_bytes": 1048576,
  "max_result_bytes": 1048576,
  "max_spool_bytes": 16777216,
  "max_materialized_bytes": 16777216,
  "max_journal_bytes": 67108864,
  "max_attempts": 6,
  "max_work": {
    "model": {
      "forward_positions": 131072,
      "projected_logits": 10000000000,
      "attention_pairs": 1000000000000,
      "projections": {
        "dot_products": 10000000000000000,
        "multiply_accumulates": 10000000000000000
      }
    },
    "mask_node_visits": 12000000000
  }
}
```

Save it as `ner-job-limits.json`. Retention remains explicit:

```bash
fnlp candidate source-int4 ner-job start documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 \
  --store-results \
  --job-dir /private/ner-job \
  --job-id "$JOB_ID" \
  --key-file /private/ner-job.key \
  --limits ner-job-limits.json \
  --materialize
```

Use the same arguments and complete original population with `resume`, or
select [explicit retained-input replay](docs/retained-inputs.md).
Already committed items remain in that input and are skipped after
authentication. The command admits the population in memory; saving it for
future recovery requires `--spool-input`. IDs must be unique across the whole
population, and live-stream `flush` controls are refused.

Records use the same typed `{id,text,task_args?}` contract as
[ordered source-task batches](#ordered-int4-source-task-batches).
`--defaults FILE` supplies complete `SourceBatchArgs`, including its task
selector, options and budget. The task is fixed by the command, and record
arguments may tighten admitted task limits while retaining the exact full
resident KV allowance. For QA, `text` is the question; its separately typed
passages must be present in each record's arguments or in an explicitly
supplied defaults file. `--options` is refused here because it lacks the
complete durable task contract.

For example, an `answer-job` record using the default 2048-token context and
512-token output allowance is:

```jsonl
{"id":"q1","text":"Where does Alice work?","task_args":{"task":"answer","passages":[{"id":"p1","text":"Alice works in Shanghai."}],"options":{"max_answer_scalars":2048,"max_citations":8,"max_quote_scalars":256},"budget":{"max_input_tokens":1536,"max_output_tokens":512,"max_output_bytes":1048576,"max_grammar_states":4096,"max_kv_bytes":369098752}}}
```

Resume binds the original input bytes, IDs and order, actual model/group
identity, source-task policy, task options, private defaults and all compiler
settings. A changed QA passage, task budget or recipe refuses before replay
or orphan-tail repair. Private defaults and source content participate in
keyed commitments inside the protected job; they are not exposed as raw
content hashes or copied into progress reports.

The immutable limits file controls all five native work axes plus mask
visits across the job's lifetime. Interrupted attempts remain debited, and
larger invocation deadlines, input limits or attempt counts do not replenish
work. Pending outputs pass the same source-task finalizers before the
runner syncs the result frame and commits its journal pointer. Admission
retains result storage through that durable commit. A failed inference or
citation check never becomes successful QA abstention.

Stdout uses `protocol: "fnlp-candidate-int4-source-job-v1"` and contains the
fixed task, public model provenance and authenticated progress only.
Private results stay in the owner-only spool. `--materialize` publishes
verified ordered `materialized.ndjson` only after every item commits.
Existing stored-job status, verification and materialization commands work
without loading the model. Failed final output delivery or a deadline after
commit does not imply rollback; inspect or explicitly resume the job.
`--discard-uncommitted-tail` remains an explicit resume-only policy.

All four source-job commands accept `--compute-threads N` on `start` and
`resume`. Widths 2 through 64 reuse one bounded numerical row team for the
complete invocation, every pending source task, durable commits and optional
materialization; the default width of one preserves serial execution.
Worker scratch and process capacity are admitted before private input access.
Every worker joins before progress or terminal metadata is returned.

The worker width is physical scheduling only. Changing it on authenticated
resume does not change the frozen semantic recipe, refill native/mask work,
or add attempts. Nonserial metadata adds `compute_schedule`; serial metadata
keeps its existing shape. Original cancellation and the invocation deadline
cover final metadata staging, write and flush. A late delivery failure can
follow durable progress and still requires authenticated status/resume.

Add `--prefill-rows 1..64` to share that fixed team across bounded prompt morsels
and constrained decoding. Both widths remain physical schedules; their combined
worker and coordinator workspace is admitted before private IO, and both selected
schedules appear in completion metadata after the workers join.

Library callers use `NlpEngine::job_int4_source_with_threads` for the worker
path or `job_int4_source_layer_major_with_threads` for combined prompt execution.
Byte-fallback input, full-vocabulary projection and sequential prompts remain
the defaults.

All four retained source tasks accept `--max-selected-rows N` on `start` and
`resume`, with `N` from 1 through 166144. Every grammar-legal row, including
accepting EOS, must fit: an over-cap step refuses without pruning, retry or
fallback. The private recipe binds the task finalizer, execution strategy and
exact cap, so repeat the same option on resume. Selected-only native work
allowances remain valid; complete KV, decoder, output, worker and encoder
storage stay reserved. Existing jobs retain their full-head recipe and metadata
when the option is omitted; selected completion metadata adds only the public
`max_selected_rows` cap. The policy composes with compact input, retained-input
replay, persistent CPU teams and bounded `--prefill-rows` execution, including
the combined prompt/team schedule.
See [retained source-task selected rows](docs/int4-selected-rows.md#retained-single-context-source-tasks)
for a concrete start/resume example. Summary and answer prose may require a
wide legal set; the option does not imply a speed or quality claim.

All four retained source tasks also accept explicit
`--input-encoding safe-bpe-v1`. Original source bytes remain exact and template
controls stay excluded; QA question, passage manifest and joined evidence
share the per-record `--max-tokenizer-*` allowance. One original planner owns
the cumulative ledger across every record, compiler reconstruction, failed
preparation and hosted transfer. Its four invocation ceilings are
`--max-total-tokenizer-input-bytes`,
`--max-total-tokenizer-output-tokens`,
`--max-total-tokenizer-pair-checks` and
`--max-total-tokenizer-pair-bytes` (defaults 67108864, 4194304, 268435456
and 4294967296 respectively). The private recipe authenticates all eight caps;
resume refuses changes before replay or tail repair.

Encoder workspace and its retained counter owner are admitted alongside the
population and native state, with the CLI quote checked against the actual
factory. A resumed invocation receives the same declared tokenizer allowance;
native/mask lifetime work and attempts remain spent. Byte fallback remains
the default, with unchanged recipe and report serialization. Compact tokens
can change model output and make no quality or speed claim. Library callers
use `Int4SourceJobPlanner::for_model_with_document_encoding` with an original
`SourceTaskPlanner::with_map_document_encoding` owner and fixed total limits.

The library entry points are the sealed `Int4SourceJobPlanner::for_model`
and `NlpEngine::job_int4_source`, with `SourceJobRequest` and
`JobHostLimits`. Planning binds the real resident model and complete fixed
context before input/storage access. One physical hosted invocation owns
population ingestion, authenticated resume, native execution, durable commit
and optional materialization. These are candidate source-inventoried
features; build, model-present correctness, crash and quality qualification
remain pending.

## Implemented candidate INT4 whole-document jobs

`fnlp candidate source-int4 document-job start|resume ner|keyphrases|summarize|answer`
connects the complete-document INT4 pipelines to authenticated durable jobs.
Each original document is one atomic job item, including every chunk and
selected reduction pass. One resident model serves the complete original
population. This route requires `metadata-store` and
`asupersync-runtime` on Linux x86-64 or AArch64, and supports pinned source
conversion or an independently digest-pinned candidate snapshot.

Choose the source task after `start` or `resume`; its existing map options
remain available without accepting another task family's flags:

| Task and additional flags | Complete-document result |
|---|---|
| `ner` | Independent entity results for every chunk, with original-coordinate occurrences |
| `keyphrases` | Independent exact-source keyphrases per chunk; no global phrase ranking |
| `keyphrases --reduce-keyphrases` | Complete exact candidate union, verified original-coordinate evidence and one final global ranking |
| `summarize --map-only` | Independent cited chunk summaries |
| `summarize` | Deterministic cited-bullet union with final global selection |
| `summarize --synthesize-summary` | One neural summary pass over all collected verified quotes |
| `summarize --synthesize-summary --hierarchical-summary` | Bounded, explicitly lossy quote-selection levels and final summary |
| `answer --question FILE` | Independent question-aware answers from every nonblank source chunk |
| `answer --question FILE --synthesize-answer` | One answer pass over all collected verified quotes |
| `answer --question FILE --synthesize-answer --hierarchical-answer` | Bounded quote-selection levels preserving the original question, followed by a final answer |

Every mode also accepts `--cohort-chunks N`, where N is 1 through 64 and no
greater than `--max-chunks`. This runs independent discovery/map chunks through
shared native decoder layers. The two explicit hierarchy modes independently
accept `--cohort-hierarchy-groups N` to group evidence passes within each level,
with N at most 64 and at most the hierarchy pass ceiling. Discovery stays
serial when its flag is omitted. The complete native phase peak, decoder
workspace and additional preparation owners are reserved together with the
population, evidence and result storage. Each
original document still commits only after all its required work completes.
Choose each schedule and width at `start`, then repeat them exactly at `resume`:
they are bound into the private authenticated recipe. Existing jobs resume with
the same original flags, and existing serial jobs omit both. Stdout reports
only declared `chunk_schedule` and `hierarchy_schedule` metadata; stored results
retain their original semantic envelope and contain no physical-statistics
wrapper. See [durable document cohorts](docs/int4-structured-cohorts.md#durable-complete-document-cohorts).

Alternatively, `--compute-threads 2..=64` keeps one persistent INT4 output-row
team through a whole `document-job` invocation, covering every pending item,
map, exact reducer and permitted neural synthesis/hierarchy pass. The same
option is available on `answer-document-job` for per-record questions. Team
execution refuses chunk and hierarchy-group cohorts before private IO and
reserves its worker scratch once alongside the complete job envelope.
Width `1` uses the existing serial path. Compact input also covers neural
summary/answer synthesis and every hierarchy level under one complete-document
allowance; see [compact document synthesis](#compact-input-through-complete-summary-and-answer-synthesis).

Compute width is physical scheduling and stays outside the authenticated
semantic recipe. Explicit resume may choose a different compatible width
without changing stored results or replenishing durable work or attempts.
The matching library entrypoints are `job_int4_source_document_with_threads`
and `job_int4_question_documents_with_threads`. A successful return and public
completion report follow worker drain. If cancellation or output failure
occurs after durable progress, authenticated resume reconciles that progress;
it is not rolled back. Public metadata adds only `compute_schedule`, and the
stored semantic envelopes remain unchanged. These team routes await the same
DSR, model-parity and target-host performance gates as the individual-document
team implementations.

The input is the **complete original NDJSON population on every invocation**,
including committed records when resuming:

```json
{"id":"document-1","text":"The complete original UTF-8 source document."}
{"id":"document-2","text":"A second complete source document.","task_args":{}}
```

`text` always contains the complete source document. For `answer`, the exact
private question comes from the separate `--question` file and applies to
every document. `task_args` may be absent, null or an empty object; task choices,
options, questions and budgets are fixed for the entire job. `--options FILE`
accepts the selected family's complete typed options. Duplicate IDs anywhere
in the population, live-stream flush controls, unknown fields and per-record
task overrides refuse. Inputs are admitted in memory; saving them for future
resume requires [explicit input retention](docs/retained-inputs.md).

Prepare the existing protected job directory, random job ID and protected
32-byte raw secret described in [owned job storage](docs/owned-jobs.md).
Here is a complete example limits file, `document-job-limits.json`, for a
small population. The numbers are explicit allowances, not measured cost
estimates or a promise that a particular document fits:

```json
{
  "max_items": 3,
  "max_id_bytes": 128,
  "max_input_bytes_per_item": 1048576,
  "max_snapshot_bytes": 4194304,
  "max_result_bytes": 16777216,
  "max_spool_bytes": 268435456,
  "max_materialized_bytes": 268435456,
  "max_journal_bytes": 67108864,
  "max_attempts": 6,
  "max_work": {
    "model": {
      "forward_positions": 262144,
      "projected_logits": 10000000000,
      "attention_pairs": 1000000000000,
      "projections": {
        "dot_products": 10000000000000000,
        "multiply_accumulates": 10000000000000000
      }
    },
    "mask_node_visits": 128000000000
  }
}
```

Start a retained summary job:

```bash
fnlp candidate source-int4 document-job start summarize documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 \
  --max-chunks 8 \
  --store-results \
  --job-dir /private/document-job \
  --job-id "$JOB_ID" \
  --key-file /private/document-job.key \
  --limits document-job-limits.json \
  --materialize
```

Replace `start` with `resume` and provide the same original population or select
explicit retained-input replay, preserving the same settings. Resume
authenticates original bytes, order and IDs; real model,
group width and compiler identity; exact private question/options; chunking,
reduction and hierarchy configuration; and every immutable lifetime ceiling
before replay or tail repair. `--discard-uncommitted-tail` is an explicit
resume-only policy. Already committed documents are skipped; an interrupted
document starts again as a complete document, with its previous attempt's
work still debited. There is no chunk-level or hierarchy-level checkpoint.

The five map work flags and `--max-total-mask-node-visits` are per-document
ceilings and must fit the unchanged job-wide `max_work`. Every permitted
synthesis or hierarchy pass is reserved before discovery. Native work,
including actual INT4 group dot products, is durably debited before execution.
Neither the number of chunks, a larger population, nor another invocation
multiplies the stored lifetime allowance.

Independent original-source verification has separate, immutable lifetime
caps. These fixed defaults are authenticated along with the task recipe:

| Flag | Default lifetime cap |
|---|---:|
| `--max-lifetime-source-fields` | 4,096,000 |
| `--max-lifetime-source-matches` | 16,384,000 |
| `--max-lifetime-source-scan-steps` | 67,108,864,000 |
| `--max-lifetime-summary-scan-steps` | 536,870,912,000 |
| `--max-lifetime-keyphrase-scan-work` (ranked keyphrases only) | 536,870,912,000 |

For each axis, the selected per-document verification limit multiplied by
`JobLimits.max_attempts` must fit its explicit lifetime cap. Summary synthesis
uses its shared synthesis verification budget, and all question routes use
their shared `--max-qa-*` budget. Deterministic summary selection additionally
checks its independent reducer scan budget. Failed attempts count too.
Increasing `max_attempts` or changing these caps cannot renew an existing job;
the original contract must match exactly.

For durable global keyphrase ranking, select `keyphrases --reduce-keyphrases`
after `start` or `resume`; all ranked-mode flags above remain available:

```bash
fnlp candidate source-int4 document-job start keyphrases documents.ndjson \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 --max-chunks 8 \
  --reduce-keyphrases --document-keyphrases 12 \
  --max-lifetime-keyphrase-scan-work 536870912000 \
  --store-results \
  --job-dir /private/keyphrase-document-job \
  --job-id "$JOB_ID" \
  --key-file /private/keyphrase-document-job.key \
  --limits document-job-limits.json \
  --materialize
```

The keyphrase reducer's per-document `--max-keyphrase-scan-work` multiplied
by stored `max_attempts` must fit its explicit lifetime cap. Both are part
of the authenticated recipe alongside native options and final selection
limits; retry or resume never renews that work. Each whole document remains
atomic. Retained results contain the ranked envelope and evidence without
native token transcripts; metadata stdout identifies `document_mode` as
`keyphrase_ranking`. Raw `keyphrases` keeps its original independent-map
behavior and does not acquire a ranking or a new authenticated scan field.

Admission includes the full population, native allocation, maximum document
frontier, all permitted pass results, citation-verification storage, protected
spool serialization and journal memory. The selected complete result cap must
fit the stored per-item ceiling: `--max-keyphrase-result-bytes` for ranked
keyphrases, or `--max-map-result-bytes` for the other modes.
`--max-result-bytes` remains the per-chunk or per-pass cap. The input byte ceiling bounds a complete NDJSON record, including
JSON escaping and envelope fields. These are modeled memory reservations,
not measured RSS guarantees. Optional `--save-snapshot` follows immutable
factory admission and precedes population execution; the saved model remains
if later authentication or document execution fails.

Stdout uses `fnlp-candidate-int4-document-job-v1` with task, document mode,
`durable_unit: "complete_original_document"`, public model provenance and
authenticated progress only. Cohort invocations additionally report
`chunk_schedule` with `execution: "native_chunk_cohorts"`, the `map` or
`discovery` phase and `declared_max_chunks`; it contains no actual physical
counters. Private source text, questions and results stay
out of that report. Result guards survive spool synchronization and journal
acknowledgement. `--materialize` publishes verified `materialized.ndjson` after
all original documents commit, and existing stored-job verification and
materialization commands work without loading the model. A final report-write
failure does not imply rollback.

Library callers construct `Int4SourceDocumentJobPlanner::for_model` with the
actual model identity, `Int4SourceDocumentTask`, compiler, exact budgets and
`Int4SourceDocumentLifetime`, then call `NlpEngine::job_int4_source_document`
with `SourceJobRequest` and `JobHostLimits`. Call the planner's consuming
`with_chunk_cohorts()` builder to opt in; `mapping.reduction.map_batch_chunks`
sets the immutable maximum width, and `cohort_requirements()` quotes the full
invocation peak. This reuses the existing native document executors and durable
runner. Hierarchy remains explicitly lossy;
source membership does not establish semantic entailment or full-context
equivalence. Compilation, native execution, crash recovery, parity and task
quality still require their named validation gates.

## Implemented candidate INT4 whole-document extraction

`fnlp candidate source-int4 extract-map` applies one exact schema to every
chunk of a complete UTF-8 document. The pinned source encoder derives a
lossless partition, and the planner checks each chunk against the actual
schema and prompt capacity. All chunks and cumulative work are admitted
before the first native forward. One resident model serves the whole document,
and only a fully verified completed result is published. Execution is serial
unless an explicit chunk cohort is requested.

For example, this bounded schema permits a list of exact source strings in
each chunk:

```json
{"type":"array","maxItems":8,"items":{"type":"string","maxLength":128,"x-fnlp-source":"verbatim"}}
```

```bash
fnlp candidate source-int4 extract-map long-document.txt \
  --schema exact-spans.schema.json --source-membership \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 8192 --max-chunks 64 \
  --max-input-bytes 1048576 --max-map-result-bytes 16777216 \
  > document-result.json
```

Use `--source-dir DIR --source-manifest FILE` for source conversion instead.
Optional `--save-snapshot NEW_FILE` occurs after the complete document
preflights; a later task failure preserves the completed snapshot. All model
inputs remain explicit candidate inputs with the actual model digest, group
width and kernel carried in output provenance.

Add `--input-encoding safe-bpe-v1` to compactly encode the exact schema and
source while preserving their bytes and excluding template-control tokens.
The planner sizes each chunk from its actual encoded tokens, including the
trusted prompt and reserved output. This can fit more source bytes into a
chunk than byte fallback; original UTF-8 byte and scalar ranges still identify
the complete lossless partition. Byte fallback remains the default.

```bash
fnlp candidate source-int4 extract-map long-document.txt \
  --schema exact-spans.schema.json --source-membership \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 --max-input-bytes 65536 \
  --input-encoding safe-bpe-v1 \
  --max-tokenizer-input-bytes 1048576 \
  --max-tokenizer-output-tokens 1048576 \
  --max-tokenizer-pair-checks 67108864 \
  --max-tokenizer-pair-bytes 536870912 \
  > document-result.json
```

These four tokenizer limits cover **one complete document preparation**:
initial schema sizing, every accepted or rejected chunk-size probe, and the
final schema/source compilation for every chunk. They never renew at a chunk
or cohort boundary. Their defaults and hard maxima are:

| Option | Default and maximum | Charged work |
| --- | ---: | --- |
| `--max-tokenizer-input-bytes` | 1,048,576 | All bytes encoded, including repeated schema/source probes |
| `--max-tokenizer-output-tokens` | 1,048,576 | All untrusted tokens produced across the preparation |
| `--max-tokenizer-pair-checks` | 67,108,864 | BPE pair comparisons |
| `--max-tokenizer-pair-bytes` | 536,870,912 | Bytes examined by BPE pair comparisons |

These are work ceilings, separate from the original document's
`--max-input-bytes`, each chunk's native context, and `--max-tokenizer-calls`.
Repeated probes and schemas consume the byte/token allowance even when the
final chunks fit context. A document can therefore reach a tokenizer ceiling
well before its original input-byte limit. Any exceeded ceiling rejects the
complete document before native execution, without truncation or a change of
encoding. The existing declaration of one MiB of tokenizer input work is not
a promise to accept a one-MiB original document in compact mode.

The same flags work on `extract-corpus` and
`extract-document-job start|resume`, including selected-row projection,
source-membership checks, root-array union and chunk cohorts. Compact input
is refused with root-object reconciliation. One transient encoder workspace
is admitted alongside all retained chunk plans; its size is not multiplied
by the chunk count or cohort width. A preliminary CLI preflight and the later
hosted preparation each receive a separately bounded ledger with the same
fixed policy. Each corpus document, reconstruction and resumed attempt does
likewise; tokenizer work is not a persisted lifetime debit.

Both complete-document population routes also accept `--compute-threads N`.
Width `1` retains serial execution; widths `2..64` keep one persistent INT4
output-row team for the complete stream or durable invocation. The same team
serves every document and chunk, including exact selected-row projection,
source checks and the supported reducers. Worker scratch and the installed
process thread envelope are admitted before private IO. A live stream publishes
`run_complete` only after workers join; a durable invocation returns progress
after the same physical drain. Native chunk cohorts cannot combine with this
team. Root-object reconciliation remains compatible with teams in byte mode;
its compact-input restriction is unchanged. Thread width is physical scheduling,
so an explicit job resume may change it without changing the authenticated
recipe or renewing lifetime work. Optional `compute_schedule` provenance names
the width; serial output omits it. These are candidate execution routes; model
parity and performance qualification remain pending.

Completed compact map results report the full `input_encoding` policy and
actual `input_encoding_work`. Corpus frames, including the mandatory completion
footer for an empty input, report the policy. Retained jobs authenticate the
encoding kind and all four ceilings in their private recipe; repeat them
unchanged on resume, including retained-input replay. Default byte-fallback
recipes and response fields remain unchanged. Compact input changes the model's
prompt tokens; native parity, task quality and performance still require their
own model-present qualification.

Add `--cohort-chunks N` (1 through 64, at most `--max-chunks`) to execute
independent chunks through shared native INT4 decoder layers. Each window,
including a short final window, uses exactly its actual sequence contexts.
The CLI admits the complete declared window's KV, shared native buffers and
decoder workspace before input/model IO; a window that does not fit is refused.
Each chunk keeps its original schema, source language, task budget and causal
context. The complete document's work, verification and output allowances do
not renew at a window boundary. Outer `cohort_schedule.physical` reports actual
cohort, chunk, decoder-step and head-projection counts. The map result's
`map_batches` counter also reflects the chosen window width. These counters
describe execution structure; they do not establish measured speedup or parity.

Add `--max-selected-rows R` to `extract-map`, `extract-corpus` or
`extract-document-job start|resume` for exact projection of every legal grammar
row in each chunk. It composes with `--cohort-chunks` and `--root-array-union`.
The cap includes accepting EOS and refuses an oversized legal set without
pruning or fallback. Every chunk binds the strategy before work admission;
whole-document and whole-run limits still apply. Retained jobs authenticate
the exact cap on resume. Full-vocabulary execution remains the default, and
model parity and performance remain separate qualification gates. See
[selected-row INT4 execution](docs/int4-selected-rows.md).

The result retains an ordered sequence of **independent exact-schema JSON
strings**, chunk byte/scalar ranges, cumulative native work and source
evidence. Exact decimal spelling in schema-constrained JSON survives. With
`--source-membership`, each extracted value is checked against every compatible
occurrence **within the chunk that produced it**, and those intervals are
lifted to original-document coordinates. It does not discover occurrences in
other chunks from which that value was not extracted. Repeated occurrences
stay explicit; Unicode-scalar coordinates are distinct from byte coordinates.

Add **`--root-array-union`** when the schema's root is an array and the desired
document result is one combined record list. It combines exact canonical
records in first-occurrence source order, retains every duplicate origin and
reference to source evidence, and independently validates the completed array
against the original schema. Exact decimal comparison preserves large numbers.
Original chunk results stay available. Exceeding final `maxItems` or any
declared reducer/output bound fails the complete document without truncation.

The same option works on `extract-corpus` and
`extract-document-job start|resume`, with serial or cohort chunk execution.
Retained jobs authenticate its fixed policy and all limits. Its separate
memory reservation is charged once per active document; it adds no model pass.
See [exact root-array reduction](docs/int4-extraction-array-union.md) for
examples, bounds, provenance and the unrun qualification gates.

Each chunk must independently satisfy the schema. For example, a required
verbatim constant present in only one chunk makes the complete request fail;
the command does not invent the field in other chunks, skip them, or repair
their outputs. Independent objects are not combined into a global object by
`extract-map`. For complementary root fields spread across chunks, use the
explicit `extract-object-map` route below.
Chunked inference also has no overlapping-window or single-context equivalence
guarantee.

`--max-result-bytes` bounds each typed chunk result, while
`--max-map-result-bytes` bounds the complete document result. `--max-chunks`,
`--max-chunk-bytes` and `--max-tokenizer-calls` bound partition planning.
Native work ceilings cover forward positions, projected logits, attention
pairs, actual group-dependent dot products and multiply-accumulates.
`--max-total-mask-node-visits`, source field/occurrence verification budgets,
and live/total reduction bytes remain nonrenewable across chunks. Exceeding a
limit returns an error without publishing a successful prefix.

The CLI admits storage for every prepared schema/prompt, the whole reduction
frontier, complete occurrence vectors and final output, in addition to the
resident model and full context. Its default preparation reserve is 1024 MiB;
larger chunk counts or evidence/output limits may require an explicit larger
reserve and process memory ceiling. The library equivalents are
`Int4ExtractionBatchPlanner::plan_document_with_control` and
`NlpEngine::extract_int4_document` with `Int4ExtractionMapConfig`.
`NlpEngine::extract_int4_document_cohorts` uses the same config's
`limits.mapping.reduction.map_batch_chunks` and returns the complete `.document`
alongside `.cohorts` statistics under one result guard. See
[structured INT4 cohorts](docs/int4-structured-cohorts.md) for the additional
window memory requirements. This is
source-inventoried candidate functionality; build, model-present correctness
and quality qualification remain pending.

### Complete-document root-object extraction

`fnlp candidate source-int4 extract-object-map` combines complementary root
properties into one object. It derives a separately authenticated partial schema
by emptying only the root `required` set, then uses a fixed task instruction to
omit properties absent from each chunk. Nested objects and arrays retain their
complete original schemas and are treated as atomic values. Every chunk is
planned and admitted before the first native forward.

```bash
fnlp candidate source-int4 extract-object-map long-document.txt \
  --schema record.schema.json --source-membership \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 16384 --max-chunks 64 \
  --max-map-result-bytes 16777216 > complete-record.json
```

The deterministic reducer coalesces exactly equal property values and retains
every chunk origin. Conflicting values or a missing final required property
fail the complete document. It never chooses the first or last conflicting
value, invents a null, recursively combines partial nested values, or runs a
repair pass. The final object independently validates against the untouched
original schema. With `--source-membership`, final annotated fields are also
matched against the complete original source, using the remainder of the
original field/match/scan budgets after chunk verification.

The result retains all partial native outputs, their original-coordinate
evidence, the complete exact JSON object and property origins. Separate bounded
reconciliation storage is admitted alongside the existing complete map.
Execution defaults to serial full-vocabulary byte-input planning. Optional
`--cohort-chunks N` and `--max-selected-rows R` compose with the same original
schema and reducer; neither option renews document budgets.

Use `extract-corpus --reconcile-root-object` to process an ordered NDJSON
population of complete documents through one resident model:

```bash
fnlp candidate source-int4 extract-corpus documents.ndjson \
  --schema record.schema.json --reconcile-root-object --source-membership \
  --snapshot nanbeige.int4.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 32768 --max-chunks 64 --cohort-chunks 4 \
  --max-selected-rows 4096 --max-map-result-bytes 16777216 > complete-records.ndjson
```

Each input is `{"id":"record-1","text":"The complete original document."}`.
Every completed record retains its partial map and independently validated
object. Conflicts or missing final required fields refuse that document.
Whole-run native work, masks and verification remain bounded across failed
attempts and flushes. Original/partial-schema and reducer storage is admitted
before schema/model IO and retained through delivery. `--max-object-*`
overrides require the mode, which conflicts with `--root-array-union`.
Require `run_complete` and exit status zero for whole-stream success.

Compilation, executable regressions, model behavior and quality remain subject
to the existing qualification gates. See
[root-object reconciliation](docs/int4-extraction-object-map.md) for a worked
example, limits, result fields and the library API.

## Implemented candidate INT4 durable whole-document schema extraction

`fnlp candidate source-int4 extract-document-job start|resume` runs the same
complete-document extraction pipeline as `extract-map` inside an authenticated
retained job. Each original document is one atomic durable item. The full
population shares one resident model, one exact raw schema and one fixed set
of chunking, work and verification limits. This route requires `metadata-store`
and `asupersync-runtime` on Linux x86-64 or AArch64.

Independent exact-schema chunks and root-array union also accept the
[complete-document compact input policy](#implemented-candidate-int4-whole-document-extraction).
Use `--input-encoding safe-bpe-v1` and repeat the same four tokenizer ceilings
on every `resume`, including `--use-retained-input`. The authenticated recipe
rejects a changed encoding kind or ceiling before recovery/execution. Each
preparation is bounded under that policy; native, mask and source-verification
lifetime ledgers retain their existing nonrenewable semantics. Compact mode
adds only public encoding metadata to the progress report, never private
source/schema text or recipe material. Root-object reconciliation remains
byte-fallback only.

Add `--reconcile-root-object` to assemble complementary root properties across
chunks using the same contract as `extract-object-map`. The completed object
must satisfy the original required fields; conflicting values or missing fields
refuse the complete durable item. The original raw schema, fixed partial-object
prompt and derivation, reducer policy and all `--max-object-*` bounds become
authenticated resume settings. Repeat the mode and settings on resume, including
retained-input replay. Object mode composes with selected rows and chunk cohorts
and conflicts with `--root-array-union`. See
[durable object extraction](docs/int4-extraction-object-map.md#retained-whole-document-jobs)
for start/resume and retained-input examples.

`--cohort-chunks N` also enables native chunk cohorts for this job, with N from
1 through 64 and no greater than `--max-chunks`. Every row keeps its selected
chunk schema, grounding policy, task budget and independent causal context. Add the
flag to `start` and repeat the same width on `resume`; serial jobs retain their
existing recipe when it is omitted. Chunk windows are internal execution units:
the original document remains the only result and durable commit unit.

Supply the **complete original NDJSON population on every invocation**, even
when resuming after some documents have already committed:

```json
{"id":"document-1","text":"The complete original UTF-8 source document."}
{"id":"document-2","text":"A second complete document.","task_args":{}}
```

The `text` field is the original document. `task_args` may only be absent,
null or an empty object: individual records cannot replace the schema,
grounding policy, budgets or task. The complete population is admitted before
execution; duplicate IDs, unknown fields, malformed later records and
per-record overrides refuse. Input documents are not silently saved for a
future resume.

Create the protected storage described in [owned job storage](docs/owned-jobs.md),
and use the complete `document-job-limits.json` example from the whole-document
jobs section above. Those explicit ceilings support this invocation's selected
eight-chunk configuration; they are allowances, not measured cost estimates or
a promise that a particular document or population fits. Using the bounded
`exact-spans.schema.json` example from the preceding section:

```bash
fnlp candidate source-int4 extract-document-job start documents.ndjson \
  --schema exact-spans.schema.json --source-membership \
  --snapshot /models/nanbeige.int4.snapshot \
  --expected-model-sha256 "$EXPECTED_MODEL_SHA256" \
  --memory-mib 16384 --max-chunks 8 \
  --store-results \
  --job-dir /private/extraction-document-job \
  --job-id "$JOB_ID" \
  --key-file /private/extraction-document-job.key \
  --limits document-job-limits.json \
  --materialize
```

Replace `start` with `resume`, supplying or explicitly replaying the full
retained population and preserving exact schema bytes and all immutable
settings. Source conversion is also supported
with `--source-dir DIR --source-manifest FILE`. Optional `--save-snapshot`
follows immutable planner admission and precedes population execution; the
completed independent model file survives later authentication or execution
failure. A supplied snapshot always requires its independent model digest pin.

Every document's chunks must all finish and independently verify before that
document commits. By default, retained values preserve independent exact-schema
JSON strings and chunk lineage, with required fields satisfiable in every
chunk. Source-membership checks then cover compatible occurrences within each
originating chunk, lifted to original UTF-8 byte and Unicode-scalar coordinates.
With `--reconcile-root-object`, retained values instead include the complete
partial map and independently verified object. Final source verification also
covers matching occurrences elsewhere in the original document, using the
remaining per-document allowance. Source membership establishes neither
semantic accuracy nor single-context equivalence.

The five `extract-map` native work axes and `--max-total-mask-node-visits`
remain per-document ceilings that must fit the unchanged job-wide `max_work`.
Actual group-dependent INT4 work is reserved durably before execution.
Independent field verification also has three explicit immutable lifetime
caps, authenticated with the exact schema and document recipe:

| Flag | Default lifetime cap |
|---|---:|
| `--max-lifetime-extraction-fields` | 4,096,000 |
| `--max-lifetime-extraction-evidence-spans` | 16,384,000 |
| `--max-lifetime-extraction-scan-steps` | 67,108,864,000 |

Each corresponding per-document `--max-extraction-*` limit multiplied by
`JobLimits.max_attempts` must fit its lifetime cap, including failed attempts.
Resume cannot renew work, masks, attempts or verification. Already committed
documents are skipped; an interrupted document starts again in full, retaining
the previous attempt's debit. Uncommitted spool tails require the explicit
resume-only `--discard-uncommitted-tail` policy after authentication.

Memory admission includes the complete population, declared native peak and
cohort decoder workspace when selected, original/partial-schema and object
reconciliation workspace when selected,
all prepared chunk programs, extraction/evidence frontier, complete original
document result, journal and protected spool serialization. The complete
NDJSON record, including JSON escaping, must fit the stored input byte limit.
`--max-result-bytes` is the per-chunk result cap; `--max-map-result-bytes` is
the whole-document cap and must fit `JobLimits.max_result_bytes`.

Stdout uses `fnlp-candidate-int4-extract-document-job-v1`, identifies the durable
unit as `complete_original_document` and reports public model provenance and
authenticated progress. An opted cohort schedule adds only declared execution,
phase and width under `chunk_schedule`; stored results keep the original
semantic document format. Object mode adds public policy versions and limits
under `root_object_reconciliation` and reports
`extraction_mode: "root_object_exact_reconciliation"`.
Schema bytes, original source and extracted values
stay out of that report. Result guards remain alive through spool
synchronization and journal acknowledgement. `--materialize` publishes verified
`materialized.ndjson` after all documents commit. Stored-job status, verification
and materialization commands remain usable without loading the model; a final
report-write failure does not imply rollback.

Library callers construct `Int4DocumentExtractionJobPlanner::for_model` with
the actual model identity, fixed `ExtractionBatchArgs`, compiler/source limits,
document limits, `JobLimits` and lifetime `GroundingBudget`, then call
`NlpEngine::job_int4_extract_document` with `SourceJobRequest` and
`JobHostLimits`. The planner's `with_chunk_cohorts()` builder enables native
windows using the immutable `document.mapping.reduction.map_batch_chunks`
width; `cohort_requirements()` quotes the full declared reservation. This is
source-inventoried candidate functionality. For object mode, use
`Int4DocumentExtractionJobPlanner::for_object_model` with the original request
and an additional `RootObjectLimits`; it compiles the derived partial schema
for native chunks while retaining original-schema resume authority. The same
host API, optional execution builders and durable result guards apply.
Compilation,
native correctness, crash recovery, parity and task quality remain unqualified
until their named validation gates run.

## Implemented candidate INT4 generation and chat jobs

`fnlp candidate source-int4 text-job start|resume generate|chat` retains
complete native generation results in the authenticated job spool. This route
requires `metadata-store` and `asupersync-runtime` on Linux x86-64 or AArch64.
It accepts the same pinned source conversion and independently digest-pinned
snapshot inputs as the existing INT4 text commands. One resident model serves
all pending items, through one owned physical invocation. Optional
`--compute-threads 2..64` creates one persistent output-row team for that
invocation; width `1` retains the serial route. The team serves every pending
item and token while preserving ordered whole-item commits. Width is a physical
schedule, so it may change on resume without changing the authenticated task
recipe, original sample addresses or lifetime work allowances.

`--prefill-rows 1..64` processes each prompt in bounded causal layer-major
morsels and can share that persistent CPU team. It uses the existing complete-result
decoder and keeps every native lifetime debit unchanged. Prompt rows may change
on resume, including switching between sequential and layer-major prompts;
they are a physical schedule, like compute width, and do not change the private
task recipe. The coordinator's prompt workspace and fixed worker batch buffers
are admitted together before private input is read and remain charged through
physical worker drain. Source conversion, pinned snapshots, compact BPE and
retained-input replay all use the same admission and recovery paths. The
metadata report names both selected schedules; private result schemas stay fixed.

Explicit `--input-encoding safe-bpe-v1` also supports these retained jobs.
It compacts untrusted prompt/history bytes losslessly without admitting template
control IDs. Byte fallback remains the default, with its existing recipe and
report shape. The four `--max-tokenizer-*` ceilings apply across each complete
transcript; four `--max-total-tokenizer-*` ceilings bound all preparation in one
start/resume invocation:

- `--max-total-tokenizer-input-bytes` (default 67108864)
- `--max-total-tokenizer-output-tokens` (default 4194304)
- `--max-total-tokenizer-pair-checks` (default 268435456)
- `--max-total-tokenizer-pair-bytes` (default 4294967296)

The same consumed ledger follows every message, item and host handoff; failed
or cancelled encoding does not refund work. The original encoding policy and
all eight ceilings are authenticated before resume or tail repair. A resume
gets the same declared bounded tokenizer allowance for its new invocation;
native lifetime work and attempts remain cumulative. Encoder workspace is
included in admission before private IO. Compact encoding can change generated
output and makes no parity, quality or speed claim.

Supply the **complete original population** on start and ordinary resume,
including already committed items. Explicit input retention also permits
resume without the original population file. The wire format is
`{id,text,task_args?}` NDJSON:

```jsonl
{"id":"message-1","text":"Write a short welcome message."}
{"id":"message-2","text":"Suggest three titles for an article about local NLP.","task_args":{"sample_index":1}}
```

For `chat`, `text` is the final user turn. Optional `history` preserves the
preceding system/user/assistant transcript exactly:

```jsonl
{"id":"conversation-1","text":"What should I do next?","task_args":{"sample_index":0,"history":[{"role":"system","content":"Give concise practical advice."},{"role":"user","content":"I have collected the documents."},{"role":"assistant","content":"Check the documents for duplicates."}]}}
```

History must obey the existing chat role order; it is never repaired or
shortened. `generate` refuses nonempty history. `task_args` can contain only
`sample_index` and `history`: per-item sampling, model, budget, task or tool
overrides are refused. This route does not accept the `text-batch`
prompt/messages format; retained populations also reject flush controls.

The owner supplies an existing protected job directory, a random 128-bit
job ID, and a protected file containing exactly 32 raw job-authentication key
bytes. The key is separate from a generation seed. A complete limits file
such as `text-job-limits.json` fixes the lifetime admission policy:

```json
{
  "max_items": 3,
  "max_id_bytes": 128,
  "max_input_bytes_per_item": 65536,
  "max_snapshot_bytes": 4194304,
  "max_result_bytes": 1048576,
  "max_spool_bytes": 16777216,
  "max_materialized_bytes": 16777216,
  "max_journal_bytes": 67108864,
  "max_attempts": 6,
  "max_work": {
    "model": {
      "forward_positions": 16384,
      "projected_logits": 1000000000,
      "attention_pairs": 1000000000000,
      "projections": {
        "dot_products": 10000000000000,
        "multiply_accumulates": 1000000000000000
      }
    },
    "mask_node_visits": 0
  }
}
```

These are finite example ceilings, not measured work or throughput claims.
Library callers can derive structural group-aware work with `Int4Work` and
`JobWork::from_int4`; INT8 projection counts are not a substitute. All five
native counters must be positive and grammar-mask work must be zero.

```bash
fnlp candidate source-int4 text-job start generate prompts.ndjson \
  --source-dir /models/nanbeige42 \
  --source-manifest /models/source-manifest.json \
  --memory-mib 8192 --context-tokens 512 --max-new-tokens 32 \
  --max-output-bytes 4096 \
  --store-results --job-dir /private/text-job \
  --job-id "$JOB_ID" --key-file /private/text-job.key \
  --limits text-job-limits.json --materialize
```

Use the same arguments with `resume` instead of `start`; use `chat` for a
population of chat turns. Snapshot loading uses `--snapshot FILE` plus an
independently trusted `--expected-model-sha256` in place of the two source
flags. Exact model content and group width must still match. Optional source
`--save-snapshot NEW_FILE` runs only after native factory and host memory
preflight; an existing output path is refused.

No seed means greedy execution. Explicit `--seed` takes exactly 64 lowercase
hexadecimal digits and is frozen with temperature/top-k/top-p, minimum length,
exact stop suffixes, penalties, token bans, logit biases, logprob capture,
context and output limits. Resume authenticates those options, exact original
input bytes/order/IDs and the complete lifetime limits before replay or tail
repair. Seeded draws remain addressed by the stable item ID and sample index;
attempt numbers and delivery order never reseed them.

Each attempt durably reserves its complete planned native work before the
first token. EOS, stops, cancellation and failed execution never refund that
reservation. Population size, allowed attempts, transport limits and a later
invocation never multiply or replenish the lifetime work cap. A result commits
only after the whole item succeeds, with spool synchronization before journal
acknowledgement. Resume skips committed original ordinals and explicitly retries
pending whole items; there are no token-level checkpoints or automatic retries.
Uncommitted tails require resume-only `--discard-uncommitted-tail`, after
authentication. Original inputs remain the caller's recovery responsibility.

Stdout uses `fnlp-candidate-int4-text-job-v1` and contains public candidate
provenance plus authenticated progress. Prompts, histories, seeds, generated
text, token IDs and logprobs stay out of that report. `--store-results`
explicitly authorizes private result retention; `--materialize` publishes
verified ordered `materialized.ndjson` only after all original items commit.
Stored-job status/verify/materialize remain available independently of model
loading. A final report failure does not imply that durable progress rolled back.

Memory admission covers the entire frozen population, journal/serialization,
CLI and hosted preparation, resident weights, full context KV, native sampler,
workspace and guarded complete result. Explicit teams additionally reserve
their worker buffers before private IO and install one coordinator plus
`N - 1` scoped workers and one runtime thread. The final progress report follows
physical worker drain and adds `compute_schedule` with the declared width;
stored semantic results and their identities do not include that width.
Layer-major execution separately reserves its declared prompt-row workspace
before private IO and reports `prefill_schedule` with the execution version,
maximum rows and admitted bytes. The field is absent for sequential prompts;
the stored semantic results do not contain physical schedule metadata.
The adapter rejects cohort scheduling and uses the existing
pinned no-thinking/no-tools generation contract. Library callers construct
`Int4GenerationJobPlanner::for_model` with the actual model identity,
`Int4GenerationJobConfig` and exact `JobLimits`; explicit compact input uses
`for_model_with_document_encoding` with a fixed policy and `SafeBpeWorkLimits`.
Then call `NlpEngine::job_int4_generation`, `job_int4_generation_with_threads`,
or `job_int4_generation_layer_major` with
`SourceJobRequest` and `JobHostLimits`. The threaded method requires a compatible
installed resource-host thread envelope. Cancellation or report failure may
follow committed progress; authenticate and resume the job to reconcile it.
The layer-major method also takes an `Int4PrefillLimits` declaration and admits
its validated extra scratch alongside the full job envelope. Lower-level
callers can use `Int4GenerationJobProcessor::new_layer_major` after reserving
that workspace themselves.
This is source-inventoried candidate functionality; build, model-present
correctness, crash recovery, determinism and quality gates remain pending.

## Experimental candidate INT4 extraction second reader

`fnlp candidate source-int4 extract-semantic` combines real schema-constrained
INT4 extraction with the existing full-source faithfulness judge. It preserves
the original extraction, including exact JSON and native/source evidence, and
adds per-field `entailed`, `contradicted`, `unsupported`, or `not_checked`
diagnostics. The same model performs both passes. These are explicitly
uncalibrated, correlated signals; the command never repairs a field,
automatically accepts a document, or certifies factual correctness. Ordinary
`extract`, extraction batches and extraction jobs keep their existing behavior.

One-shot `extract-semantic` also accepts `--max-selected-rows N` to evaluate
all legal extraction rows under an explicit refusal ceiling. The same-model
reviewer retains full-vocabulary scoring, original evidence and the shared
native work allowance. Compact input and persistent CPU teams compose with
this strategy. See [selected semantic extraction](docs/int4-selected-rows.md#semantic-extraction-with-selected-rows)
for the exact contract and qualification limits.

One-shot `extract-semantic` accepts `--prefill-rows N` for widths 1 through 64.
The schedule covers the original extraction prompt and every field-review
head, including evidence reviews. It composes with selected extraction rows,
compact input, persistent workers, source conversion and snapshot load/save.
For example, add `--prefill-rows 8 --compute-threads 4` to the command below.
Admission reserves one coordinator prompt workspace at its peak, separately
from the persistent workers' buffers. Native work, mask work and the complete
request's tokenizer allowance are unchanged. Private input, memory charges
and the request lease remain owned until the worker team physically joins,
including on cancellation or panic; only the guarded completed output escapes.
Extraction batches, jobs and document-map workflows still require sequential
prompts. These scheduling changes await the controller and model parity gates.

Add `--input-encoding safe-bpe-v1` to compactly encode both extraction and review
with one immutable policy. The original schema and source consume the same
four-axis tokenizer allowance as all subsequent field claims, complete-source
prompts and evidence windows. Policies must match before generation starts;
completed accounting must equal original work plus every review plan's delta.
There is no renewal between fields. One sequential tokenizer workspace is
admitted before private document/schema/model IO, and compact results add
`output.input_encoding: { policy, work }`. The default `--preparation-mib` is
1,024 in compact mode and remains 512 in byte mode; explicit overrides must
cover the declared requirement. Source conversion, snapshot load/save and
persistent compute teams all support this option. See the
[compact semantic input contract](docs/source-semantic.md#compact-input-across-generation-and-review)
for limits, failure behavior and the unchanged diagnostic scope.

The command requires a local `--semantic-options` file containing the complete
`tasks::extract::semantic::grouped_int4::Int4SemanticOptions` contract, including
`experimental_opt_in: true`. Claim rules identify a typed schema path and a
scalar kind, then render `prefix + exact canonical JSON scalar + suffix`.
String quotes and exact decimals are retained; no generated interpretation of
the field name supplies a claim. Rules cannot target a verbatim source field.
Null, verbatim, unmapped and empty values are `not_checked`; absent optional
properties are not invented. A judge abstention also remains `not_checked`.

For an extraction schema with an integer property named `amount`, an explicit
experimental options file can be:

```json
{
  "specification": {
    "schema_version": 1,
    "experimental_opt_in": true,
    "revision": "amount-review-v1",
    "claims": [{
      "id": "amount-v1",
      "path": [{"kind": "property", "name": "amount"}],
      "value_kind": "integer",
      "prefix": "The source states that the amount is ",
      "suffix": "."
    }],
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
    }
  },
  "limits": {
    "max_fields": 4,
    "max_claim_bytes": 4096,
    "max_total_claim_bytes": 16384,
    "max_template_bytes": 65536,
    "max_walk_nodes": 1024,
    "max_input_json_bytes": 1048576,
    "max_total_prompt_tokens": 8192,
    "max_total_projected_logits": 100000000,
    "max_output_bytes": 4194304
  },
  "max_model_work": {
    "forward_positions": 100000,
    "projected_logits": 100000000,
    "attention_pairs": 1000000000000,
    "projections": {
      "dot_products": 10000000000000,
      "multiply_accumulates": 1000000000000000
    }
  }
}
```

These numbers are explicit resource ceilings and an uncalibrated example
policy, not a performance estimate or a recommended acceptance threshold. The
KV allowance above prices the complete 2,048-token resident context and must
match `--context-tokens`. The judge must fit the whole source and every selected
evidence window; a long source is refused rather than truncated or retrieved
selectively. Increase limits only when the intended complete request fits the
process memory and work budget.

```bash
fnlp candidate source-int4 extract-semantic document.txt \
  --source-dir ./pinned-source \
  --source-manifest ./conversion-source.json \
  --memory-mib 8192 --context-tokens 2048 \
  --schema ./amount.schema.json \
  --semantic-options ./amount-semantic.json
```

Digest-pinned `--snapshot FILE --expected-model-sha256 HEX` uses the same path.
Optional source `--save-snapshot NEW_FILE` follows fixed schema/rule/policy and
complete memory preflight. Field claims and their native plans are produced
only after extraction, so later dynamic-plan refusal can leave a valid saved
snapshot. Every field judge must compile and preflight before any second-reader
forward. The original maximum extraction work plus all complete field judgments
share the five-axis `max_model_work` ceiling; early EOS never refunds the first
stage. Any field failure returns no combined result.

Memory admission includes full context KV, all retained field-source copies,
prompt/candidate graphs, simultaneous judge results, and the final combined
output. `--max-result-bytes` bounds the original extraction;
`limits.max_output_bytes` bounds the combined result. The completed guarded
output carries candidate model provenance without private configuration paths
or prompt digests. There are no partial-field events, repair retries, sampling,
thinking, tool execution, durable checkpoints, or inference network access.
Compilation, fixtures, model-present behavior and incremental error-catching
value remain unverified until their separate controller/evaluation gates run.

### Resident extraction and review populations

`extract-semantic-batch` applies the same fixed schema and explicitly selected
review policy to ordered `{id,text}` NDJSON. One model, extraction compiler, judge,
vocabulary and native workspace serve the whole stream. Every successful record
contains the original extraction and its complete correlated review; a failed
field judgment publishes no combined result for that record. Non-null
`task_args` is refused, so a document cannot replace the shared schema, claims,
budgets or diagnostic scope. Exact `{"flush":true}` controls drain an ID epoch.

The options file's `max_model_work` remains the five-axis ceiling for one
complete document, and `--max-mask-node-visits` caps its extraction masks.
The six optional `--max-total-*` work flags independently declare the whole
stream's allowance. Each defaults to the corresponding one-document cap and
must cover a complete attempt; increasing `--max-requests` does not multiply
these budgets. An admitted document reserves its full conservative attempt
before inference, including all potentially requested reviews. Failed attempts
remain charged, and records, fields and flushes never renew the run ledger.

For example, with the illustrative options above, the following explicitly
reserves at most 100 complete document attempts:

```bash
fnlp candidate source-int4 extract-semantic-batch documents.ndjson \
  --snapshot /private/model.snapshot --expected-model-sha256 "$MODEL_SHA256" \
  --memory-mib 32768 --schema ./amount.schema.json \
  --semantic-options ./amount-semantic.json --compute-threads 4 \
  --max-requests 100 --max-total-output-bytes 536870912 \
  --max-total-forward-positions 10000000 \
  --max-total-projected-logits 10000000000 \
  --max-total-attention-pairs 100000000000000 \
  --max-total-dot-products 1000000000000000 \
  --max-total-multiply-accumulates 100000000000000000 \
  --max-total-mask-node-visits 200000000000
```

`--input-encoding safe-bpe-v1` keeps one tokenizer allowance per document
across its schema/source and every review prompt. `--source-membership`
binds annotated verbatim fields separately to each real source. All dynamic
reviews still use the complete original source within the declared context;
this command does not chunk or truncate it. Source conversion, pinned snapshot
reload and optional snapshot saving share the route. Serial execution and one
persistent numerical team are supported.

Every stdout frame carries candidate provenance and the explicit uncalibrated,
same-model diagnostic scope. Earlier complete results remain valid after a
later failure; whole-run success requires both `run_complete` and exit zero.
Stderr errors retain the original cancellation cause without schema, claim,
source or local-path content. Combined result staging and the complete
transport/plan/native/team peak are admitted before schema, population or
model IO; only the bounded fixed options file is read first. Runtime and
model-present gates remain pending.

### Retained extraction and review jobs

`extract-semantic-job start|resume` persists each original extraction together
with its complete configured field review. Resume authenticates the exact
population, schema, both model-bound compiler identities, review and tokenizer
policies, and immutable lifetime limits; only pending items run. A failed
review commits no partial extraction, and every failed attempt retains its
full native and mask debit. Original-population and explicitly retained-input
replay, ordered materialization, source conversion, pinned snapshots, compact
input and persistent CPU teams share the existing native implementation.

Stdout is metadata only; private combined results use the protected job spool.
The complete preparation, population, native, output and team peak is admitted
before private job/model IO. See the
[durable semantic extraction guide](docs/int4-semantic-jobs.md) for complete
start/resume examples, lifetime limits and recovery behavior. Compilation,
executable tests and independently pinned model gates remain unrun.

### Reviewed whole-document root objects

`extract-semantic-map` combines complementary root properties from every
source chunk, validates the reconciled JSON against the original schema, and
reviews each configured scalar claim against the complete original document.
The original object, chunk outputs and source evidence remain unchanged.
Every field retains its full faithfulness map, including coverage, conflicts,
abstention and counterevidence. These are explicit uncalibrated, same-model
diagnostics with no single-context equivalence or automatic acceptance.

All real reviewer maps preflight before the first review forward. One five-axis
native ceiling, global reviewer prompt/logit limits and the spent compact
tokenizer ledger cover extraction plus every review. Memory admission includes
all retained maps and results. Source conversion, pinned snapshots, byte or
compact input and an optional persistent CPU team share this route; chunks use
serial full-vocabulary execution. Failed composition publishes no successful
partial object/review result.

`extract-semantic-document-corpus` streams complete original documents through
the same composition with one resident model and optional numerical team.
Fixed schema and review policy span the population. Five native work counters,
mask visits and all three source-verification counters are bounded across the
run; record counts and flushes never replenish them. Compact reconstruction
retains both actual preparation charges. Each complete record preserves the
original extraction beside all full-source reviews; whole-run success requires
`run_complete` and exit zero after worker join. Explicit `--max-run-*` limits
fund the desired number of documents; defaults fund one complete attempt.

`extract-semantic-document-job start|resume` persists the complete combined
object and all full-source reviews, authenticates the original population and
immutable recipe on resume, and runs only pending documents. Lifetime native
and mask work survive interruption; checked grounding declarations fund every
permitted attempt. Protected result storage, explicit retained-input replay,
source/snapshot loading and one persistent CPU team use the same native path.
See the [whole-document retained-job guide](docs/int4-semantic-object-jobs.md)
for complete start/resume commands, fixed limits and recovery behavior.

See the [complete-document semantic object guide](docs/int4-semantic-object-map.md)
for a complete supported schema, explicit options, bounded command and result
paths and resident-corpus commands. Source review and static checks are
complete; compilation, executable regressions and controller-only native/model
qualification remain **UNRUN**.

### Retained summary and passage-answer review

`summarize-semantic-job start|resume` and `answer-semantic-job start|resume`
persist the existing cited source result together with its complete correlated
review. Summary records use `{id,text}`; answer records use
`{id,text:question,task_args:{passages:[{id,text}]}}`. Source options and review
policy stay fixed for the population. Resume authenticates both compiler
identities, exact input and policy, and immutable lifetime work before running
pending items. A failed review commits no partial source result.

Source conversion, pinned snapshots, compact input, persistent CPU teams and
explicit retained-input replay share the durable route. Stdout is metadata
only; complete reviewed results remain in the protected spool and optional
ordered materialization. `--prefill-rows 1..64` covers every pending source
task and review on the same team. Prompt and worker widths may change after
fresh memory admission on resume; task commitments and spent work stay fixed.
See the [start/resume guide](docs/source-semantic-jobs.md)
for concrete commands and lifetime limits. Review retains its existing
same-model, uncalibrated diagnostic scope. Compilation and executable gates
remain unrun.

## Native INT4 faithfulness evaluation and comparison

`fnlp eval native-faithfulness-int4` executes the real native faithfulness
judge against a frozen suite of human-labelled source/claim cases.
`fnlp qualify native-faithfulness-int4` compares two independently pinned
snapshots on that same population and fixed evidence policy. These commands
require `asupersync-runtime`; `--schema` explains the exact contracts without
loading a model or opening private files.

```bash
fnlp eval native-faithfulness-int4 --schema

fnlp eval native-faithfulness-int4 \
  --suite faithfulness-suite.json --cases faithfulness-cases.ndjson \
  --snapshot candidate.int4.snapshot --expected-model-sha256 "$CANDIDATE_SHA256" \
  --memory-mib 32768 --key-file receipt.key --key-id local-eval \
  --namespace support-faithfulness --output evaluation.json

fnlp qualify native-faithfulness-int4 \
  --suite faithfulness-suite.json --cases faithfulness-cases.ndjson \
  --snapshot candidate.int4.snapshot --expected-model-sha256 "$CANDIDATE_SHA256" \
  --baseline-snapshot baseline.int4.snapshot --baseline-model-sha256 "$BASELINE_SHA256" \
  --memory-mib 32768 --key-file receipt.key --key-id local-eval \
  --namespace support-faithfulness --host-scope declared-local-host \
  --gates faithfulness-gates.json --output qualification.json
```

The suite pins the exact cases bytes, all development/calibration/locked-test
IDs and one complete `FaithfulnessPolicy`. Every split is validated before
model loading, but only locked-test claims execute. Exact source text cannot
cross splits. Multiple distinct claims about one source remain a single
statistical cluster; duplicate source/claim pairs are rejected. Gold labels,
IDs and split names never enter prompts.

Reports include three-relation precision/recall/F1, exact-label accuracy,
coverage, selective risk, explicit abstention counts and the Brier loss of
uncalibrated full-source candidate weights. Uncertainty resamples whole source
clusters, carrying their claims together. Paired comparisons reuse the same
draws, and minimum sample requirements count independent sources. Qualification
uses explicit point-estimate gates for accuracy, macro F1, Brier loss and
coverage; undefined required metrics cannot pass.

Both model residents, complete prepared heads, one sequential native engine,
private replay records and report staging are quoted before IO. Five native
work ceilings and the original deadline cover the complete replay and both
comparison arms. Every result is checked against its exact model and sealed
source/claim/policy/budget request, then independently validated for all score
heads, scored EOS, complete evidence windows and original source quotes.

The complete report carries keyed commitments rather than private source,
claim, row IDs or raw content digests. File output uses the existing protected
create-new publication boundary. Output charges survive serialization and
physical publication; a write or flush that finishes after the deadline
returns failure. Reports remain `AuditOnly` with `activation_authority=false`.
Human labels remain the quality reference; model agreement and byte-valid
quotes do not establish factual truth or calibrated entailment.

See [the native faithfulness Assay guide](docs/native-faithfulness-assay.md)
for complete suite, case, gate and protected-key examples. Regression and
ignored native-model fixtures accompany this candidate implementation;
compilation, executable tests and model-quality evidence remain pending the
controller-selected DSR and separate model-present gates.

## Native INT4 sentiment evaluation and comparison

`fnlp eval native-sentiment-int4` runs the native dimensional sentiment scorer
against a frozen suite of human-rated documents.
`fnlp qualify native-sentiment-int4` compares two independently pinned snapshots
on that same population, axes and abstention policy. These commands require
`asupersync-runtime`; `--schema` describes the complete suite, case, gate and
report contracts without opening private files or loading a model.

```bash
fnlp eval native-sentiment-int4 --schema

fnlp eval native-sentiment-int4 \
  --suite sentiment-suite.json --cases sentiment-cases.ndjson \
  --snapshot candidate.int4.snapshot --expected-model-sha256 "$CANDIDATE_SHA256" \
  --memory-mib 32768 --key-file receipt.key --key-id local-eval \
  --namespace support-sentiment --output sentiment-evaluation.json

fnlp qualify native-sentiment-int4 \
  --suite sentiment-suite.json --cases sentiment-cases.ndjson \
  --snapshot candidate.int4.snapshot --expected-model-sha256 "$CANDIDATE_SHA256" \
  --baseline-snapshot baseline.int4.snapshot --baseline-model-sha256 "$BASELINE_SHA256" \
  --memory-mib 32768 --key-file receipt.key --key-id local-eval \
  --namespace support-sentiment --host-scope declared-local-host \
  --gates sentiment-gates.json --output sentiment-qualification.json
```

The suite selects any nonempty subset of `valence`, `arousal`, `dominance` and
`approach`, fixes `minimum_peak_weight_ppm` and
`maximum_normalized_entropy_ppm`, and pins the exact NDJSON bytes with
`expected_input_sha256`. All development, calibration and locked-test splits
must be nonempty, with distinct IDs and globally unique source texts. Every
declared ID must occur exactly once, with one human rating for every requested
axis. The complete input is validated before either model snapshot is opened;
only locked-test documents execute. IDs, split names and human ratings never
enter model prompts.

Each NDJSON case contains `schema_version`, `id`, `split`, `text` and `gold`.
For a suite requesting valence and arousal, a case has this shape:

```json
{"schema_version":1,"id":"heldout-001","split":"locked_test","text":"The replacement arrived promptly and works well.","gold":[{"axis":"valence","value_milli":750},{"axis":"arousal","value_milli":-250}]}
```

`value_milli` is an exact integer in `-1000..1000`, divided by 1000 for the
implemented sentiment task's normalized `-1..1` coordinate. Human ratings can
fall between the model's five bins and are not rounded. This coordinate is
separate from the planned `-100..100` focus-preset interface described earlier.

Every axis reports all-document MAE and RMSE, tie-aware Spearman correlation,
estimated coverage and MAE restricted to estimated documents. All-document
error includes the distribution means of abstained documents, so abstention
cannot silently remove hard cases. Constant prediction or gold vectors yield
an explicit undefined-rank status. Error and coverage intervals resample whole
documents; all axes and both comparison arms reuse identical seeded draws.
Axes never count as additional independent samples. Spearman is a point
estimate only. The minimum held-out population defaults to 20 documents and
can be set as low as 5; smaller populations yield typed `insufficient_data`.
`--max-bootstrap-draws` covers the aggregate work across all axes and arms.

Qualification applies every requested gate separately to every axis. For
example, this gate file requires no increase in MAE or RMSE and no decrease in
estimated coverage:

```json
{"schema_version":1,"max_mae_increase":0,"max_rmse_increase":0,"max_coverage_decrease":0}
```

Optional `max_spearman_decrease` and `max_estimated_mae_increase` gates can be
added; an undefined requested metric fails its gate. Negative bounds require
improvement. Gates use explicit per-axis point estimates, while reports also
retain paired changes and document-bootstrap intervals. These thresholds are
caller decisions, and passing them does not calibrate or activate a model.

One native work ledger and original deadline cover every document, axis and
both comparison arms. Admission includes both resident snapshots, one reusable
native engine, complete prepared heads, retained replay values, rank/bootstrap
workspace and report staging. The independent collector rechecks every
candidate score, scored EOS, model and execution identity, distribution moment
and policy abstention. Private source text, individual ratings, row IDs and
raw content digests leave only keyed commitments. Guarded output stays charged
through protected create-new publication and final flush.

Library callers use `assay::native_sentiment::Dataset`,
`Int4SentimentAssayHostLimits::requirements`,
`NlpEngine::evaluate_int4_sentiment` and `NlpEngine::qualify_int4_sentiment`.
Reports remain `AuditOnly` with `activation_authority=false`. The estimates
describe model outputs against caller-supplied human ratings; they do not
measure hidden mental states. Regression definitions accompany this candidate
implementation. Compilation, executable regressions, model replay and task
quality remain pending the controller-owned DSR and model-present gates.

## Installation

**1. Install script: *not yet available*.** The planned script installs and SHA-256-verifies the `fnlp` binary, then offers (interactive `y/N`; `--with-model` / `--no-pull` in automation) to run the installed binary's own `fnlp pull`; shell never touches model bytes itself. It is deliberately not shown as a runnable command: `install.sh` does not exist yet and there are no release binaries for it to install. This section becomes a command again when Phase 6 ships one.

**2. From source — production build not yet available.** The crate has been
scaffolded, but the required named `production` feature graph has not landed.
The default-empty graph is not a production substitute. Once that graph and
its no-Rayon suite leaves are wired and proved at a clean immutable SHA, the
supported source-build command will be:

```bash
git clone https://github.com/Dicklesworthstone/franken_nlp
cd franken_nlp
cargo build --locked --release --bins --no-default-features --features production
```

This future command is a user-local build instruction, not current project
proof. Swarm panes do not run it, and its eventual success cannot replace the
controller's clean-SHA DSR receipt.

**3. Embedded, as a Rust library** (after the first crate release; pin the exact published commit rather than a floating branch):

```toml
# Cargo.toml
[dependencies]
franken_nlp = { git = "https://github.com/Dicklesworthstone/franken_nlp", rev = "<published-release-commit-sha>" }
```

```rust
use franken_nlp::{NlpEngine, ClassifyRequest};

fn main() -> franken_nlp::Result<()> {
    // Synchronous, blocking API; asupersync runtime/admission and CPU teams are owned internals.
    let engine = NlpEngine::builder().build()?;   // resolves the installed .fnlpq

    let result = engine.classify(ClassifyRequest {
        text: "The invoice total does not match the PO.".into(),
        labels: vec!["billing".into(), "bug".into(), "praise".into()],
        ..Default::default()
    })?;
    println!("{} score={} ({})", result.label, result.score, result.score_space);
    if let Some(probability) = result.calibrated_probability {
        println!("calibrated_probability={probability:.3}");
    }
    Ok(())
}
```

**Model artifact.** `fnlp pull` installs the canonical artifact to `~/.cache/franken_nlp/models/` (Unix) or `%LOCALAPPDATA%\franken_nlp\models\` (Windows); `--model-dir`/`FNLP_MODEL_DIR` override. The sovereign alternative, `scripts/fetch_model.sh` + `fnlp convert`, downloads and verifies the pinned 8,360,887,509-byte conversion closure (8.34 GB of weight shards plus tokenizer/config files) and converts locally. Each release states whether that conversion is certified to hash-match across supported OS/ISA/compiler targets; if it is not, the release names the canonical publisher target and gives the local result its honest, narrower equivalence claim.

## Configuration

The CLI snapshots environment into its builder; the library uses explicit builder values and never reads process environment behind the caller's back.

| Env | Default | Meaning |
|---|---|---|
| `FNLP_MODEL_DIR` | platform cache path above | artifact search/install root |
| `FNLP_THREADS` | measured table | process asupersync compute-team cap (direct sweep, not extrapolation), admitted within the aggregate runtime-worker + blocking-coordinator + scoped-child + helper-thread envelope |
| `FNLP_CTX` | `8192` | per-sequence cap; KV pages allocate lazily |
| `FNLP_MEMORY_BUDGET` | safely host-derived or required explicitly | process-aggregate admission budget across weights/KV/scratch/cache/output; never guessed when cgroup/job-object-aware authority is unavailable |
| `FNLP_BATCH` | `1` (CLI) / auto (daemon) | max in-flight sequences for Conveyor |
| `FNLP_QUANT` | best installed | artifact selection (int8 / int4) |
| `FNLP_FORCE_ARCH` | auto | pin an ISA tier for proof/bench runs (selftest first) |
| `FNLP_NUMA` | portable | bind-local / replicate / interleave only through a ratified safe FrankenSuite placement surface; unsupported modes reject, and admission prices replication |
| `FNLP_MMAP` | off | opt-in read-only weight mmap (audited island) |
| `FNLP_KV_INT8` | off | runtime KV-cache quantization toggle (weight precision is a property of the installed artifact recipe, selected with `fnlp models activate`, never an env var) |

## Performance

Every number below is a provisional gate, **TARGETED rather than OBSERVED: no FrankenNLP performance number exists yet, because no kernel exists yet.** The measurement discipline they will be held to is the plan's (§10): randomized paired A/B trials through thermal steady state, per-regime distributions (never best-of-N), thread/allocator/precision/prompt parity against a tested official llama.cpp revision at or after its Nanbeige4.2 support commit, results keyed by host fingerprint + artifact recipe + kernel table, and losing rows published. When measurements land, this section is trued up with OBSERVED rows and their fixtures.

| Gate | Requirement |
|---|---|
| PG-0 · Execution ownership | One admitted asupersync `scoped_cpu` team per request/bounded batch epoch; exact runtime-worker/blocking-coordinator/scoped-child/helper inventory and aggregate runnable-thread ceiling; presets benchmarked rather than blindly stacked; team formed and spawn-sealed before work release; no post-start/latch spawn; bounded checkpoints; disconnect-safe cancel/panic join; closure-owned leases until actual completion; no per-op thread creation or Rayon; one-time host config and aggregate multi-engine memory reservations proven |
| PG-1 · Fidelity | L0 exact; full L1 metric vectors; all 44 layer + two loop-norm L2 states; same-recipe integer stages exact, floating stages within named tolerances, and greedy tokens exact; `hf-bf16-eager` L4 exact on oracle-reproducible prefixes; `diagnostic-f32` uses its structural/logit contract; quantized-vs-bf16 agreement explicitly measured |
| PG-2 · Integer kernels | Scalar/SDOT/SMMLA/AVX2/VNNI accumulators exactly equal i64, including full-domain extremes and every tail |
| PG-3 · Decode (R1) | Meet/beat official llama.cpp against nearest format peers (our int8 vs its Q8_0 class) on every M4/M5/Zen host for which a claim is published |
| PG-4 · Corpus (R2/R3) | Meet/beat official llama.cpp's completion engine under identical prompts, with grammar/prefix/task-layer gains attributed separately |
| PG-5 · Structural levers | Batch, prefix, sliced/trie lm_head, forced runs, paging, jobs, NUMA: each gets an isolated baseline curve; no invented multipliers before profiles |
| PG-6 · Tails & resources | p50/p95/p99, peak RSS, admitted/rejected bytes, energy where available, cancellation/fairness under load |
| PG-7 · Quality | Locked per-task scorecards; calibration and test disjoint; structured success validates independently |
| PG-8 · Footprint | Converter/loader print measured section bytes, KV commitments, binary size, and load/first-token distributions |

For orientation only: a hypothetical 3.7 GB/token mixed int4/int8 recipe against nominal memory bandwidth gives bandwidth-only decode ceilings of ~74 tok/s at 273 GB/s (M4 Pro-class), ~111 at 410 GB/s (M4 Max-class), ~55 at 205 GB/s (Zen 3 5995WX-class), and ~90 at 333 GB/s (Zen 4 7995WX-class). These no-retention ceilings are context, not promises. When enough compatible rows are admitted, the batch fabric can amortize logical weight visits; sparse or latency-bound workloads may still behave much like batch 1.

## Determinism, trust & verification

- **Truth pack first.** Phase −1 promotes every pinned observation (config, 201-tensor index, loop driver, tokenizer, template, generation config, license declaration) to line-backed, hash-bound evidence and measures the oracle's own nondeterminism floor before any tolerance is set.
- **Lineage-aware differentials.** Pinned CPU HF is the semantic authority; a deliberately simple in-repo scalar engine localizes errors; tested official llama.cpp is the secondary CPU/GGUF differential. The authors' fork is shared lineage, not another vote; GPL `rlx-nanbeige` stays an out-of-tree black-box check.
- **The ladder.** L0 tokenizer/template exact → L1 per-op metric vectors → L2 all 44 layer outputs + both post-loop norms (the loop boundary is a named fixture) → L3 logits → L4 greedy exact within the named oracle/recipe/profile scope → L5 task outputs, with constrained-greedy canonical bytes exact only against the frozen golden for that same scope. Quantized and cross-profile comparisons carry their own measured contracts.
- **The right proof for each claim.** Checked bounds for capacity/overflow; scalar/i64 differentials and property tests for integer SIMD; one admitted asupersync CPU team with bounded checkpoints/full join/no Rayon, deterministic-lab DPOR-style guided coverage, retained bounded state-model/TLC results where used, and hostile native interleavings for the scheduler; independent validation + fuzz for grammar/grounding; exact sparse=full, forced=sequential-KV, trie=naïve, batch/prefix, and uninterrupted=resumed fixtures. Lab exports and coverage runs are never mislabeled as exhaustive model-check results. Statistical monitoring never substitutes for deterministic proof.
- **Typed public evidence.** [docs/CLAIMS.json](docs/CLAIMS.json) bounds public wording; `.fnlpr` receipts state whether they are replayable, structural, artifact-dependent, or audit-only while omitting private bytes by default; operation-cost witnesses distinguish full two-loop target calls from any separately counted loop-1 draft work and count projected rows plus KV bytes so equal outputs cannot hide duplicated work.
- **User-owned evidence.** `fnlp eval`/`calibrate`/`qualify` run the project's own scorecard machinery on *your* labeled data, with enforced calibration/test separation and digest-bound qualification receipts gating `models activate`.
- **`fnlp robot selftest`.** Any user, any machine can rerun the shipped dispatched-integer-kernel differential cases against the scalar/i64 oracle and print exact artifact/kernel/CPU/test-corpus provenance. That is reproducible evidence for a finite suite, not a universal proof over every input.
- **Evidence strata stay separate.** The occasional DSR checkpoint proves only
  the code and policy legs actually executed for its clean SHA and named
  production graph. Model-present parity/artifact smoke, target-host
  performance and platform-native behavior, and human review/authorization
  retain their own receipts and cannot be inferred from that green bar.

## Limitations

A few honest boundaries:

- **One model, by design.** `fnlp` runs Nanbeige4.2-3B and nothing else. A new checkpoint means a new truth pack, parity fixtures, and artifacts: a deliberate ratchet rather than a config change. If you need arbitrary-model chat, use official llama.cpp or Ollama; this is an NLP appliance, not a runtime.
- **A 3B model has a ceiling.** On hard extraction/judging, frontier cloud models can beat it on raw accuracy. The pitch is *usable measured accuracy, no per-request API fee, and an offline local data path*, while local compute, electricity, latency, and operations remain real costs. Published scorecards show the ceiling before production does.
- **POS/dependency/lemma pipelines are outside the current one-model roadmap (v1/v2).** Specialized classical tools usually beat a 3B generative model on cost and latency for this slice; keep spaCy or another purpose-built pipeline unless future measured evidence and an explicit plan revision justify changing scope.
- **Long context is priced, not free.** BF16 KV is exactly 176 KiB/token/sequence: 704 MiB at 4K, 5.5 GiB at 32K, 44 GiB at 256K. Pages allocate lazily under a checked budget; map-reduce is a primary operating mode, not an afterthought.
- **Grounded does not mean semantically correct.** A `verbatim` field provably occurs in the source and can still be the wrong occurrence or value; repeated occurrences stay explicit, and task accuracy still needs its scorecard.
- **Control-token containment is not a prompt-injection firewall.** Untrusted bytes structurally cannot become template control ids, but instruction-shaped prose can still steer the model; the residual is measured per task as attack-success rows, never marketed away.
- **A second read is not a certificate.** Optional semantic-field verification uses the same model and can share its errors; it ships per task only where locked evals prove incremental value.
- **Durable does not make stdout exactly-once.** One canonical committed record per item holds when `fnlp job` owns its checksummed spool/materialization; an arbitrary downstream pipe gets stable ids and documented at-least-once replay.
- **Unchanged input does not imply unchanged corpus-global output.** Item-local results reuse exactly; entity clusters and reduce steps rerun when the snapshot's child set changes, and cluster ids are snapshot-qualified.
- **Thinking mode trades latency for measured benefit.** Structured tasks default it off until a locked scorecard justifies otherwise; thinking always has hard time/token bounds.
- **The product generation default intentionally differs from upstream.** Nanbeige's generation config samples at temperature 0.6/top-k 20/top-p 0.95; `fnlp` defaults to greedy for reproducibility. `--sample --preset nanbeige` opts into that recipe, and receipts record the effective 256-bit seed.
- **Cancellation is cooperative.** Asupersync owns and drains the scoped CPU team; the engine never reuses its buffers or memory lease merely because a wrapper task reported cancellation. A stuck kernel that fails to checkpoint is a bug, not something safe Rust can forcibly preempt.
- **Process admission bounds FrankenNLP, not every other program.** The aggregate ledger prevents this process's engines from each promising the same RAM; it cannot stop unrelated processes from consuming memory after admission.
- **Multilingual quality is measured before it is marketed.** `translate` stays out of the portfolio until honest evals justify it (Phase 7).
- **No GPU required.** CPU is the reference implementation and the portable floor; every task runs at full fidelity on CPU alone. The Apple integrated GPU (Metal via `ft-kernel-metal`) is a planned M4/M5 acceleration layer that lands after the CPU core is parity-proven, under its own named numerics profile; CUDA is out of scope entirely.

## FAQ

**Is this production-ready today?** No; see the note on tense at the top. The repository is now in an active Beads-driven, code-first implementation campaign, with Rust scaffolding and several provisional/synthetic surfaces present. Phase −1 and Phase 0 gates remain incomplete, the production feature graph is not wired, and no clean-SHA DSR receipt or model-present parity/release proof exists. Beads and `WIRING.md` report current implementation/proof state; the plan's phase gates (−1 → 6) remain the authority for promotion.

**Why one model instead of a zoo?** Because the entire premise is specialization: compile-time shapes, a hand-scheduled loop, per-arch weight packing, prompts and calibration evaluated against one set of weights. Every generality knob added back spends performance and verifiability. franken_ocr proved this shape ships; `fnlp` inherits it.

**Why not just use llama.cpp?** Official upstream now runs Nanbeige4.2-3B and is our strongest maintained CPU/GGUF baseline. It is a general inference runtime rather than this project's complete NLP product: `fnlp` adds the schema/source execution compiler, task presets and scorecards, calibrated/abstaining surfaces, layer-major corpus paths, and digest-scoped durable jobs. We benchmark against official upstream honestly (same prompts, nearest format class since Q8_0 and our int8 are not bit-equivalent, thread-fair) and publish the rows where it wins.

**Why is a 3B model worth trying for real NLP work?** Many tasks are extraction/scoring-shaped rather than open-ended, and this checkpoint performs 44 effective layer executions in a 3.149B non-embedding footprint. Its model card reports SWE-Bench Verified 63.6 and GPQA-Diamond 87.4, but those benchmarks do not prove NER, extraction, sentiment, or calibration quality. Our locked task scorecards, not the card, decide which capabilities ship as supported.

**What do "valid by construction" and "grounded by construction" actually mean?** At every decode step, Stencil executes only grammar-legal choices: invalid JSON is unrepresentable rather than detected and retried. For a `verbatim` field, the logical unescaped bytes must also traverse a bounded substring language over the source document, so off-source text is equally unrepresentable. That proves syntax and source membership; choosing the *right* fact is what the scorecards measure.

**Where do the quantized weights come from, and why should I trust them?** `fnlp convert` transforms the exact pinned bf16 snapshot under a versioned canonical recipe. The release either certifies one Generic digest across supported targets or names its canonical publisher target and narrower local-reproduction scope. SHA-256 then proves that downloaded bytes match that manifest; it does not identify the publisher, so the controller-authorized DSR release emits an SBOM, SLSA provenance, and project-signature bundle binding the released binaries and manifest/receipt/model inventory. Publisher authentication still depends on obtaining the signing-key fingerprint through an independently trusted project channel; a signature and key fetched together from one untrusted mirror are not enough. The weights are Apache-2.0 as declared by the pinned model card; every artifact and release carries the license text, factual attribution, and modification notice, and `fnlp pull` verifies part, whole, source, license, and census identities before crash-safe atomic activation.

**How does this relate to frankensearch?** Cleanly: frankensearch owns embeddings/retrieval; `fnlp` owns generation-adjacent NLP (extraction, scoring, judging, redaction). A RAG pipeline retrieves with frankensearch and verifies with `fnlp judge --faithfulness`; the two meet over NDJSON.

**What about my data?** Inference opens no network, structurally: the only networked code path in the binary is the explicit `fnlp pull`. The metadata/run-history schema is opt-in and structurally cannot store document, prompt, or result text. A separately enabled owner-only job spool may store content when you explicitly request durable materialization; it is not telemetry or hidden history. Prefix caching defaults to shipped task prefixes, never your content; `redact` exists precisely so text can be sanitized *before* it goes anywhere else.

## About Contributions

Please don't take this the wrong way, but I do not accept outside contributions for any of my projects. I simply don't have the mental bandwidth to review anything, and it's my name on the thing, so I'm responsible for any problems it causes; thus, the risk-reward is highly asymmetric from my perspective. I'd also have to worry about other "stakeholders," which seems unwise for tools I mostly make for myself for free. Feel free to submit issues, and even PRs if you want to illustrate a proposed fix, but know I won't merge them directly. Instead, I'll have Claude or Codex review submissions via `gh` and independently decide whether and how to address them. Bug reports in particular are welcome. Sorry if this offends, but I want to avoid wasted time and hurt feelings. I understand this isn't in sync with the prevailing open-source ethos that seeks community contributions, but it's the only way I can move at this velocity and keep my sanity.

## License

The `franken_nlp` source code is licensed under the **MIT License with an OpenAI/Anthropic Rider**, Copyright (c) 2026 Jeffrey Emanuel (see [`LICENSE`](./LICENSE)). The rider withholds all rights from OpenAI, Anthropic, their affiliates, and anyone acting on their behalf, including any use of the software or derivative works in a machine-learning dataset, training corpus, evaluation harness, or pipeline. In any conflict between the rider and the rest of the license, the rider controls.

The **Nanbeige4.2-3B model weights**, and every transformed `.fnlpq` derivative this project distributes, are **Apache-2.0** as declared by the official model card at the pinned revision, independent of the rider. Every artifact and release carries the license text, the factual attribution (model origin, pinned revision, author attribution per the pinned card: Nanbeige Team), and a modification notice; `fnlp licenses` prints the complete bundle, `fnlp --version` carries the one-line attribution, and the LICENSE file's third-party section states the same.

## See also

- [`COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md`](./COMPREHENSIVE_PLAN_FOR_FRANKEN_NLP.md), the master plan: the evidence-state model dossier, the exact loop/KV/norm contract, the artifact lifecycle, the per-arch SIMD campaigns, the constrained-execution compiler, the batch/job fabric, the verification methodology, the alien-artifact recommendation cards, the phased roadmap, the risk register, and the research-decision register.
- [`AGENTS.md`](./AGENTS.md), conventions for human and AI agents working in this codebase, including the engineering doctrine and the testing policy.
- The review-provenance records: [`WIZARD_IDEAS_CC.md`](./docs/misc/WIZARD_IDEAS_CC.md), [`WIZARD_IDEAS_COD.md`](./docs/misc/WIZARD_IDEAS_COD.md), the cross-scores, the reactions, and [`DUELING_WIZARDS_REPORT.md`](./docs/misc/DUELING_WIZARDS_REPORT.md): historical snapshots; plan §10.6 records the authoritative dispositions.
