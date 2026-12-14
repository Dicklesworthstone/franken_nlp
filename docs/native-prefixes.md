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

