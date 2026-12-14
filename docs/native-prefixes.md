# Explicit private native prefixes

The strict INT4 and INT8 engines can prepare an immutable prompt prefix once
and reuse its completed BF16 key/value pages and final hidden state for
independent continuations. Each continuation allocates its own suffix KV and
counts only the decoder positions and head projections it actually executes.
Attention still sees the complete prefix in absolute position order.

This is an explicit library facility. It does not add a global cache, cache
lookup policy, shared-cache eligibility, persistence, or automatic reuse by
existing generation, scoring, extraction, corpus, or durable-job drivers. It
also does not establish model parity, task quality, or a measured speedup.

## Choose the owning API

| Operation | INT4 | INT8 |
| --- | --- | --- |
| Native preparation | `prepare_int4_prefix` | `prepare_int8_prefix` |
| Native immutable handle | `Int4Prefix` | `Int8Prefix` |
| Native continuation construction | `StrictInt4Engine::from_prefix` | `StrictInt8Engine::from_prefix` |
| Explicit imported session | `StrictInt4Engine::prefix_session` | `StrictInt8Engine::prefix_session` |
| Process-admitted preparation | `NlpEngine::prepare_int4_prefix` | `NlpEngine::prepare_int8_prefix` |
| Process-retained handle | `ResidentInt4Prefix` | `ResidentInt8Prefix` |
| Hosted selected next-token logits | `NlpEngine::execute_int4_prefix_logits` | `NlpEngine::execute_int8_prefix_logits` |
| Explicit native generation | `Int4GenerationPlan::execute_from_prefix` and `execute_from_prefix_with_sink` | `Int8GenerationPlan::execute_from_prefix` and `execute_from_prefix_with_sink` |
| Hosted buffered generation | `NlpEngine::execute_int4_prefix_generation` | `NlpEngine::execute_int8_prefix_generation` |

Native types live under `native_engine::strict_int4` or
`native_engine::strict_int8`; the hosted types live under `hosted::prefix`.
The process-admitted route retains the exact request, model, immutable state,
and resource charges in one opaque shared owner. Cloning a resident handle
shares that owner. The last handle or in-flight continuation keeps the model
and its ledger charges alive; releasing the original model variable does not
release live prefix storage.

The native route is for an embedding owner that already controls model,
input, memory and execution lifetimes. A raw native prefix is not a process
resource receipt. Native handles cannot be constructed by attaching an
identity to caller-provided KV; their preparation function executes the keyed
tokens through the actual loaded model before publishing the handle.

## Exact input and reuse authority

Preparation requires an `ExecutionIdentity`, an explicit `PrefixNamespace`,
the exact token IDs, one `PrefixTokenRole` per token, and `PrefixMask::Causal`.
Roles represent the caller's already established prompt segments: global
policy, task instruction, document, answer scaffold, or generated content.
Adding a role label does not authenticate an untrusted token as template
control or replace the task compiler's input checks.

The private key combines the central `ExecutionIdentity` prefix projection,
the actual tokens and roles, caller namespace, attention-mask authority,
backend profile, integer kernel, and INT4 group width where applicable.
Native import rechecks the original input and actual model binding before
allocating continuation storage. Changed tokens, roles or namespace refuse;
a sliding-window mask is representable but unsupported and refuses. There
is no substitution of a nearby prefix, truncation, or backend fallback.

Equal namespace bytes intentionally select the same caller-owned isolation
domain. The namespace is not an authenticator or a shared-cache permission.
The hosted handle retains the original request privately and supplies it to
every continuation, so callers cannot replace that authority with a suffix
argument. Private key material and token-derived digests are not exposed by
serialization or debugging interfaces.

## Hosted INT4 example

The model must already be loaded and the identity bound to that actual model
and the caller's authentic tokenizer/template/task facts. The following
function accepts those prepared inputs; it does not manufacture an execution
identity or choose a namespace for the caller.

```rust
use franken_nlp::{NlpEngine, execution_identity::ExecutionIdentity};
use franken_nlp::hosted::{CancellationToken, ResidentInt4};
use franken_nlp::hosted::prefix::{
    HostedPrefixError, Int4PrefixContinuationLimits, Int4PrefixLogits,
    Int4PrefixPreparationLimits, PrefixHostLimits, PrefixRequest,
};
use franken_nlp::native_engine::{
    int4::PackedInt4Kernel,
    kv::KvPrefixBudget,
    prefix::{PrefixMask, PrefixNamespace, PrefixTokenRole},
    strict_int4::{Int4MemoryBudget, Int4Prefix, Int4PrefixBudget, Int4PrefixError,
        Int4RunBudget, Int4Work},
};

fn prefix_logits(
    engine: &NlpEngine,
    model: &ResidentInt4,
    identity: ExecutionIdentity,
    namespace: PrefixNamespace,
    tokens: Vec<u32>,
    roles: Vec<PrefixTokenRole>,
    suffix: Vec<u32>,
    projected_token_ids: Vec<u32>,
    kernel: PackedInt4Kernel,
    host: PrefixHostLimits,
    cancellation: CancellationToken,
) -> Result<franken_nlp::hosted::HostedOutput<Int4PrefixLogits>, HostedPrefixError> {
    let positions = tokens.len();
    let width = model.model_identity().group_width();
    let quote = Int4Prefix::requirements(positions, 16, width)?;
    let work = Int4Work::for_sequence(width, 0, positions, 0)
        .map_err(Int4PrefixError::from)?;
    let request = PrefixRequest::new(identity, namespace, tokens, roles, PrefixMask::Causal);
    let prefix = engine.prepare_int4_prefix(model, request, kernel,
        Int4PrefixPreparationLimits {
            page_tokens: 16,
            native: Int4PrefixBudget {
                native: Int4RunBudget::exact(work),
                memory: Int4MemoryBudget {
                    max_kv_bytes: quote.preparation.kv_bytes,
                    max_rope_bytes: quote.preparation.rope_bytes,
                    max_scratch_payload_bytes: quote.preparation.scratch_payload_bound,
                },
                prefix: KvPrefixBudget {
                    max_payload_bytes: quote.retained_kv.payload_bytes,
                    max_metadata_bytes: quote.retained_kv.metadata_bytes,
                },
                max_retained_bytes: quote.total_retained_bytes(),
            },
            host,
        }, cancellation.clone())?;

    // Retain or clone this handle to execute additional independent suffixes.
    let suffix_capacity = suffix.len();
    let private = prefix.continuation_requirements(suffix_capacity)?;
    let work = prefix.continuation_work(suffix.len(), projected_token_ids.len())?;
    engine.execute_int4_prefix_logits(&prefix, suffix, projected_token_ids,
        Int4PrefixContinuationLimits {
            suffix_capacity,
            memory: Int4MemoryBudget {
                max_kv_bytes: private.kv_bytes,
                max_rope_bytes: private.rope_bytes,
                max_scratch_payload_bytes: private.scratch_payload_bound,
            },
            native: Int4RunBudget::exact(work),
            host,
        }, cancellation)
}
```

`PrefixHostLimits` supplies finite `RunLimits` plus explicit allocator reserve;
those and the model's process envelope must already be admitted. Selected
output token IDs must form a nonempty, strictly increasing list of valid
vocabulary IDs. The response preserves that requested order. Its guarded output owns
its result reservation through the caller's use or serialization.

An empty suffix is valid. It projects the retained final hidden state,
without running the decoder again. A zero suffix capacity therefore needs
zero private KV bytes, while head work, RoPE, scratch, output and host overhead
still have their respective allowances. This endpoint returns selected
next-token logits; it is not a generation loop or a complete task driver.

The analogous INT8 APIs use `Int8PrefixBudget`, `Int8MemoryBudget`,
`Int8RunBudget` and `Int8Kernel`. They bind the checked INT8 artifact identity
rather than the INT4 source-candidate recipe.

## INT8 generation from a retained prompt

Compile the **complete prompt** with `Int8GenerationPlan::compile` first.
Prepare its leading token IDs and exact roles with a `PrefixRequest` whose
identity is `plan.execution_identity().clone()`. The prepared prefix may cover
part or all of the prompt. Keep the same opaque `ResidentInt8Prefix` to generate
additional independent samples; each invocation owns a private continuation.

The canonical prefix identity includes the full prompt digest. Repeating the
same prompt with a different item, sample index or sampling policy can reuse
its prepared prefix when the existing identity projection permits it. Changing
the complete prompt requires fresh preparation even if its leading tokens are
unchanged. Callers must not rewrite the identity to force a match.

The following function consumes an already compiled plan and a matching
resident prefix. It quotes the complete additional invocation reservation
before execution, including the transferred plan's allocated capacities.

```rust
use franken_nlp::{NlpEngine, hosted::{CancellationToken, HostedOutput}};
use franken_nlp::hosted::prefix::{
    HostedPrefixError, Int8PrefixGenerationLimits, PrefixHostLimits,
    ResidentInt8Prefix, int8_prefix_generation_requirements,
};
use franken_nlp::native_engine::{
    generation::quantized::{Int8GenerationPlan, Int8GenerationRun},
    strict_int8::{Int8MemoryBudget, Int8RunBudget},
};

fn generate_from_prefix(
    engine: &NlpEngine,
    prefix: &ResidentInt8Prefix,
    plan: Int8GenerationPlan,
    request_seq: u64,
    host: PrefixHostLimits,
    cancellation: CancellationToken,
) -> Result<HostedOutput<Int8GenerationRun>, HostedPrefixError> {
    let work = plan.prefix_work(prefix.positions())?;
    let suffix_capacity = usize::try_from(work.forward_positions)
        .map_err(|_| HostedPrefixError::Memory)?;
    let memory = prefix.continuation_requirements(suffix_capacity)?;
    let limits = Int8PrefixGenerationLimits {
        suffix_capacity,
        memory: Int8MemoryBudget {
            max_kv_bytes: memory.kv_bytes,
            max_rope_bytes: memory.rope_bytes,
            max_scratch_payload_bytes: memory.scratch_payload_bound,
        },
        native: Int8RunBudget::exact(work),
        max_sampler_bytes: plan.sampler_bytes(),
        host,
    };
    let _additional_process_bytes =
        int8_prefix_generation_requirements(&plan, prefix.positions(), limits)?
            .total_bytes()?;
    // The hosted call reserves this same quote in its installed resource domain.
    engine.execute_int8_prefix_generation(prefix, plan, request_seq, limits, cancellation)
}
```

`request_seq` is nonzero. `suffix_capacity` includes every remaining prompt
position plus at most `max_new_tokens - 1` generated feedback positions. A
fully retained prompt with `max_new_tokens = 1` therefore admits **zero private
KV and zero decoder forwards**, while still paying for one complete head
projection, the sampler, output and full-context scratch. No placeholder token
is fed back to obtain that first decision.

Generation uses the existing cursor and resident model's pinned byte decoder.
The complete prompt remains in repetition/presence/frequency history. Seeded
draw addresses, greedy tie handling, stop suffixes, EOS, byte limits and optional
full-vocabulary raw logprobs retain their cold-generation semantics. The result
is an `Int8GenerationRun` with raw generated content bytes and the distinct
`INT8_PREFIX_GENERATION_VERSION`; it does not apply chat-specific finalization.
Its native work reports only this continuation's physical work. Preparation
work remains available separately on the prefix handle.

Direct native users import with `StrictInt8Engine::from_prefix`, then call
`preflight_from_prefix`, `execute_from_prefix` or
`execute_from_prefix_with_sink` with the original `PrefixInput`, full plan
identity and an `Int8PrefixGenerationBudget`. The last method uses the existing
two-phase token sink. A failed decoder, sink, native operation or cancellation
aborts the private engine and never retries a token. Existing cold generation
entry points continue to reject imported engines.

The hosted route retains its shared prefix/model owner and private reservations
inside the owned blocking invocation. Native state retires before its scratch
claims; the caller receives a guarded result only after physical completion.
Cancellation preserves the typed native or hosted stop and cannot publish a
successful terminal result while work is still active. The prefix's resident
charges are separate from the additional quote and remain live until its last
owner retires. These modeled commitments include caller-supplied allocator
headroom and do not claim a measured RSS bound.

## Generate from a retained INT4 prompt

INT4 generation now accepts the same explicit retained-prompt schedule through
`Int4GenerationPlan::execute_from_prefix` and
`execute_from_prefix_with_sink`, under
`native_engine::generation::grouped_int4`. The current plan must still match
the actual candidate model, exact group width and complete prompt identity.
Its imported engine rechecks the canonical prefix key with the original
tokens, roles and namespace and the engine's current integer kernel.

For hosted buffered use, pass a complete plan to
`NlpEngine::execute_int4_prefix_generation`. The resident INT4 model owns
weights, while this invocation constructs and retains the binary-pinned
tokenizer under its own admitted preparation reserve. The plan must carry the
pinned tokenizer digest. There is no caller-supplied decoder callback, and a
different decoder identity refuses before native execution.

```rust
use franken_nlp::{NlpEngine, hosted::{CancellationToken, HostedOutput}};
use franken_nlp::hosted::prefix::{
    HostedPrefixError, Int4PrefixGenerationLimits, PrefixHostLimits,
    ResidentInt4Prefix, int4_prefix_generation_requirements,
    INT4_PREFIX_TOKENIZER_PREPARATION_BYTES,
};
use franken_nlp::native_engine::{
    generation::grouped_int4::{Int4GenerationPlan, Int4GenerationRun},
    strict_int4::{Int4MemoryBudget, Int4RunBudget},
};

fn generate_int4_from_prefix(
    engine: &NlpEngine,
    prefix: &ResidentInt4Prefix,
    plan: Int4GenerationPlan,
    request_seq: u64,
    host: PrefixHostLimits,
    cancellation: CancellationToken,
) -> Result<HostedOutput<Int4GenerationRun>, HostedPrefixError> {
    let work = plan.prefix_work(prefix.positions())?;
    let suffix_capacity = usize::try_from(work.forward_positions)
        .map_err(|_| HostedPrefixError::Memory)?;
    let memory = prefix.continuation_requirements(suffix_capacity)?;
    let limits = Int4PrefixGenerationLimits {
        suffix_capacity,
        memory: Int4MemoryBudget {
            max_kv_bytes: memory.kv_bytes,
            max_rope_bytes: memory.rope_bytes,
            max_scratch_payload_bytes: memory.scratch_payload_bound,
        },
        native: Int4RunBudget::exact(work),
        max_sampler_bytes: plan.sampler_bytes(),
        tokenizer_preparation_bytes: INT4_PREFIX_TOKENIZER_PREPARATION_BYTES,
        host,
    };
    let _additional_process_bytes =
        int4_prefix_generation_requirements(&plan, prefix.positions(), limits)?
            .total_bytes()?;
    engine.execute_int4_prefix_generation(prefix, plan, request_seq, limits, cancellation)
}
```

`INT4_PREFIX_TOKENIZER_PREPARATION_BYTES` is a conservative 128 MiB minimum
modeled envelope for pinned tokenizer preparation and resident tables. A host
may declare more; allocator headroom remains a separate explicit reserve.
The quote also includes the complete transferred plan's allocated capacities,
sampler history, private KV, full-context RoPE and native scratch including
group unpacking, output staging and cleanup. Shared prefix and weight charges
remain with the existing resident owner. The tokenizer and plan retire before
their private claims; the aggregate owner remains captured through physical
completion or cancellation.

Native work is `Int4Work::for_sequence(group_width, P, remaining_positions,
projected_logits)`. It skips only the retained forwards and continues to
charge attention against all preceding positions, exact group dots and
unpadded multiply-accumulates. Full-prompt reuse with one generated decision
needs zero private KV positions and zero decoder forwards, and executes one
complete vocabulary head from the retained final hidden state.

The same full-prompt repetition/presence/frequency history, addressed sampling,
raw logprobs, EOS, byte limit, stop suffix and token delivery rules apply.
The result is an `Int4GenerationRun` labeled
`INT4_PREFIX_GENERATION_VERSION`, with raw generated bytes and actual
continuation work. This entry point does not apply chat-specific finalization.
Distinct item/sample addresses and sampling policies may share a prefix when
the canonical projection permits them; a changed complete prompt digest
requires fresh preparation even if the retained leading tokens still match.

## Native session lifecycle

For direct native use, call `prepare_int4_prefix` or `prepare_int8_prefix` with
the caller's existing mutable `DecodeStepControl`. Seal preparation with an
exact no-head work allowance from `Int4Work::for_sequence(width, 0, P, 0)` or
`Int8Work::for_sequence(0, P, 0)`. Import the handle with `from_prefix`, passing
the original identity and `PrefixInput`, the same kernel, an explicit private
suffix capacity, its memory budget, and the original control.

Open an imported engine with **`prefix_session`**. Its initial logical
position is `P` and its work counters start at zero. Append only the private
suffix and then call `logits`; for an empty suffix, call `logits` immediately.
The ordinary `session` method retains its cold-only contract and rejects an
imported engine. Existing prepared task drivers therefore cannot silently
prefill the original prompt again on top of a saved prefix.

Dropping a successful prefix session resets the private suffix to its retained
baseline. A later prefix session restores the sealed final hidden state, so
both a different suffix and an empty suffix start from the same completed
prefix. Preflight refusal leaves valid state reusable. A native execution
failure or unwinding poisons the engine according to its existing contract;
the immutable prefix can remain owned independently.

The supplied controller is used during authority validation, preparation,
capture, import and execution. Native helpers do not invent a replacement
controller or replenish its checkpoint/time allowance. Hosted calls carry
their original cancellation and deadline through the physical invocation.
Separate public continuation calls have explicit caller-supplied limits; a
larger task or corpus must continue to enforce its own parent allowance across
those calls.

## Memory and work accounting

For `P` retained positions and private suffix capacity `S`:

| Component | Ownership and quote |
| --- | --- |
| Immutable KV payload | `P × KV_BYTES_PER_TOKEN`, retained once by the shared owner |
| Immutable metadata | Page table, vector descriptors, shared owner and counters |
| Final hidden state | One retained 3,072-element BF16 vector plus its owner metadata |
| Preparation peak | Cold preparation KV/RoPE/scratch coexist with the retained pages while sealing |
| Private continuation KV | `S × KV_BYTES_PER_TOKEN`, separately owned by each continuation |
| Continuation RoPE and attention scratch | Sized for the complete `P + S` logical context |
| Model, original input, output, allocator and process overhead | Separate modeled commitments; the hosted owner retains the applicable charges |

The last immutable page may be partial. It stores actual prefix positions,
without rounding its payload to a full page; a continuation does not copy that
page to append a suffix. Every physical KV slot remains represented, including
all 44 loop slots. Forks share the prefix and retain independent private tails.

`Int4Prefix::requirements` and `Int8Prefix::requirements` provide preparation,
retained and simultaneous-peak quotes before native allocation. Native handles
report their retained requirement and actual recorded allocation. Resident
handles expose `charged_bytes`, `continuation_requirements` and
`continuation_work`; the resident charge additionally covers the owned request
and hosted retention. These are accounting contracts, not measured process RSS.

Continuation work uses the absolute prefix start:
`Int4Work::for_sequence(width, P, suffix_length, selected_rows)` or the INT8
counterpart. Reused positions are not charged as new decoder forwards, but
attention against them remains in the suffix work bound. Projecting the final
hidden state also consumes head projection work when the suffix is empty.
The handle's `preparation_work` reports the real preparation separately; it is
not fabricated saved work or a performance receipt.

## Validation definitions and current limits

`tests/native_prefix.rs` defines model-free INT4/INT8 checks for sealing peaks,
unpadded retention, invalid geometry, saturating public quote arithmetic,
absolute-position attention work, and final-head work. The separate
`tests/kv_prefix.rs` suite covers page addressing and eager-attention readers.

The private `generation/quantized/tests/prefix.rs` and
`generation/grouped_int4/tests/prefix.rs` definitions compare cold and
retained-prefix cursor behavior for empty/nonempty prompt suffixes, full prompt
history, addressed sampling, raw logprobs, stops, every cancellation cause,
native failure and exact absolute-position work. The INT4 definitions also
exercise group-scaled work, group substitution and original role/namespace
authority. Hosted generation definitions check zero-private-KV admission,
every work/memory/sampler axis, spare allocated capacities, output retention
and arithmetic refusal. The INT4 hosted definitions additionally require
pinned tokenizer identity and separately charged preparation. These synthetic
and pure quote definitions do not compare actual full-model generation output.

The ignored `real_int4_prefix_matches_complete_prefill_and_resets_each_divergent_suffix`
fixture loads one existing digest-pinned INT4 snapshot and compares real
selected-logit bit patterns from complete prefill with saved-prefix execution.
It covers a partial final page, shared tail addresses, divergent suffixes,
zero-capacity empty suffixes, session baseline and final-hidden restoration,
ordinary-session refusal, constrained work/memory, changed tokens/roles/mask/
namespace, and cancellation. It uses one finite controller throughout loading
and numerical comparisons and never writes or deletes a snapshot.

The controller must supply these existing or explicit fixture inputs:

| Environment variable | Meaning |
| --- | --- |
| `FNLP_INT4_ENTITY_CORPUS_SNAPSHOT` | Existing local INT4 snapshot path |
| `FNLP_INT4_ENTITY_CORPUS_MODEL_SHA256` | Independently retained lowercase model-content SHA-256 |
| `FNLP_INT4_PREFIX_GROUP_WIDTH` | Exact group width of that snapshot |
| `FNLP_INT4_TEST_KERNEL` | Explicit kernel available on the controller's actual host |
| `FNLP_INT4_TEST_MEMORY_MIB` | Declared memory ceiling, checked against the fixture's conservative simultaneous payload peak |
| `FNLP_INT4_PREFIX_TIMEOUT_SECONDS` | One finite deadline, 1 through 86,400 seconds |

All newly added definitions are **UNRUN**. Compilation, real-model equality,
quality and speed remain pending the repository's controller-owned immutable-SHA
validation. A corresponding real-model INT8 prefix fixture remains pending;
the INT8 arithmetic definitions do not establish native INT8 reuse parity.
The new INT4 prefix generation loop also awaits a cold-versus-retained
full-model generation comparison; its existing real selected-logit fixture
does not by itself qualify that complete generation path.

