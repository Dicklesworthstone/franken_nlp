//! Public typed-prefix admission and opt-in real-model regression definitions.
//! Model-free quotes are arithmetic contracts. Only the ignored snapshot
//! fixture executes a model; none of these definitions is runtime evidence.
use franken_nlp::{
    execution_identity::{ExecutionIdentity, NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    native_engine::{
        decode::{DecodeCancellationKind, DecodeStepControl},
        generation::grouped_int4::bind_candidate_model,
        int4::PackedInt4Kernel,
        kv::{KV_BYTES_PER_TOKEN, KvPrefix, KvPrefixBudget},
        lmhead::NANBEIGE_VOCAB_SIZE,
        portable_int8::LinearRows,
        prefix::{PrefixError, PrefixInput, PrefixMask, PrefixNamespace, PrefixTokenRole},
        rope::DEFAULT_ADMITTED_CONTEXT_CAP,
        simd::Int8KernelKind,
        strict_int4::{
            Int4MemoryBudget, Int4MemoryRequirement, Int4ModelWeights, Int4Prefix, Int4PrefixBudget,
            Int4PrefixError, Int4RunBudget, Int4Work, StrictInt4Engine, StrictInt4Error,
            STRICT_INT4_EXECUTION, prepare_int4_prefix,
            weights::snapshot::{Int4SnapshotBudget, Int4SnapshotPin, Int4SnapshotRequirements},
        },
        strict_int8::{Int8Prefix, Int8Work},
    },
};
use std::{fs::File, time::{Duration, Instant}};

#[test]
fn typed_prefix_quotes_include_sealing_peak_hidden_state_and_unpadded_pages() {
    for positions in [1, 16, 17, 65] {
        for page_tokens in [1, 3, 16, 64] {
            let pages = KvPrefix::requirements(positions, page_tokens).unwrap();
            let int8 = Int8Prefix::requirements(positions, page_tokens).unwrap();
            assert_eq!(int8.retained_kv, pages);
            assert_eq!(pages.payload_bytes, positions as u64 * KV_BYTES_PER_TOKEN as u64);
            assert_eq!(int8.retained_hidden_bytes, 3072 * 2);
            assert!(int8.retained_metadata_bytes > 0);
            assert_eq!(int8.total_retained_bytes(),
                pages.total_bytes() + int8.retained_hidden_bytes + int8.retained_metadata_bytes);
            assert_eq!(int8.peak_bytes(), int8.total_retained_bytes() + int8.preparation.kv_bytes
                + int8.preparation.rope_bytes + int8.preparation.scratch_payload_bound);
            for width in [3, 32, 128] {
                let int4 = Int4Prefix::requirements(positions, page_tokens, width).unwrap();
                assert_eq!(int4.retained_kv, int8.retained_kv);
                assert_eq!(int4.retained_hidden_bytes, int8.retained_hidden_bytes);
                assert_eq!(int4.preparation, Int4MemoryRequirement::for_context(positions, width).unwrap());
                assert_eq!(int4.preparation.kv_bytes, pages.payload_bytes);
                assert_eq!(int4.total_retained_bytes(),
                    pages.total_bytes() + int4.retained_hidden_bytes + int4.retained_metadata_bytes);
                assert_eq!(int4.peak_bytes(), int4.total_retained_bytes() + int4.preparation.kv_bytes
                    + int4.preparation.rope_bytes + int4.preparation.scratch_payload_bound);
            }
        }
    }
}

#[test]
fn invalid_native_prefix_shapes_refuse_and_modified_quotes_cannot_wrap() {
    for positions in [0, DEFAULT_ADMITTED_CONTEXT_CAP + 1, usize::MAX] {
        assert!(Int8Prefix::requirements(positions, 16).is_err());
        assert!(Int4Prefix::requirements(positions, 16, 32).is_err());
    }
    assert!(Int8Prefix::requirements(17, 0).is_err());
    assert!(Int4Prefix::requirements(17, 0, 32).is_err());
    assert!(Int4Prefix::requirements(17, 16, 0).is_err());
    assert!(Int4Prefix::requirements(17, 16, usize::MAX).is_err());
    let mut int8 = Int8Prefix::requirements(17, 16).unwrap();
    int8.retained_hidden_bytes = u64::MAX;
    assert_eq!(int8.total_retained_bytes(), u64::MAX);
    assert_eq!(int8.peak_bytes(), u64::MAX);
    let mut int4 = Int4Prefix::requirements(17, 16, 32).unwrap();
    int4.retained_metadata_bytes = u64::MAX;
    assert_eq!(int4.total_retained_bytes(), u64::MAX);
    assert_eq!(int4.peak_bytes(), u64::MAX);
}

#[test]
fn continuation_work_keeps_absolute_attention_and_charges_the_final_projection() {
    for prefix in [1, 5, 17, 64] {
        for suffix in [0, 1, 3] {
            let rows = 7;
            let cold8 = Int8Work::for_sequence(0, prefix + suffix, rows).unwrap();
            let saved8 = Int8Work::for_sequence(0, prefix, 0).unwrap();
            let tail8 = Int8Work::for_sequence(prefix, suffix, rows).unwrap();
            assert_eq!(saved8.forward_positions + tail8.forward_positions, cold8.forward_positions);
            assert_eq!(saved8.attention_pairs + tail8.attention_pairs, cold8.attention_pairs);
            assert_eq!(saved8.projections.checked_add(tail8.projections).unwrap(), cold8.projections);
            assert_eq!(tail8.projected_logits, rows as u64);
            assert!(tail8.projections.dot_products > 0);
            if suffix == 0 {
                assert_eq!(tail8.forward_positions, 0);
                assert_eq!(tail8.attention_pairs, 0);
            } else {
                assert!(tail8.attention_pairs > Int8Work::for_sequence(0, suffix, rows).unwrap().attention_pairs);
            }
            for width in [3, 32, 128] {
                let cold = Int4Work::for_sequence(width, 0, prefix + suffix, rows).unwrap();
                let saved = Int4Work::for_sequence(width, 0, prefix, 0).unwrap();
                let tail = Int4Work::for_sequence(width, prefix, suffix, rows).unwrap();
                assert_eq!(saved.forward_positions + tail.forward_positions, cold.forward_positions);
                assert_eq!(saved.attention_pairs + tail.attention_pairs, cold.attention_pairs);
                assert_eq!(saved.projections.checked_add(tail.projections).unwrap(), cold.projections);
                assert_eq!(tail.forward_positions, suffix as u64);
                assert_eq!(tail.projected_logits, rows as u64);
                assert_eq!(tail.attention_pairs, tail8.attention_pairs);
                assert!(tail.projections.dot_products > 0);
            }
        }
    }
    assert!(Int8Work::for_sequence(usize::MAX, 1, 0).is_err());
    assert!(Int4Work::for_sequence(32, usize::MAX, 1, 0).is_err());
}

struct Deadline { until: Instant }
impl DecodeStepControl for Deadline {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        (Instant::now() >= self.until).then_some(DecodeCancellationKind::Deadline)
    }
}
struct Cancelled;
impl DecodeStepControl for Cancelled {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        Some(DecodeCancellationKind::User)
    }
}
fn memory(quote: Int4MemoryRequirement) -> Int4MemoryBudget {
    Int4MemoryBudget { max_kv_bytes: quote.kv_bytes, max_rope_bytes: quote.rope_bytes,
        max_scratch_payload_bytes: quote.scratch_payload_bound }
}
fn identity(weights: &Int4ModelWeights) -> ExecutionIdentity {
    // This is a numerical token fixture, not a tokenizer/template quality
    // claim. Model-owned fields are bound from the verified real snapshot.
    let d = Sha256Digest::of_bytes(b"native-prefix-model-fixture-v1");
    bind_candidate_model(ExecutionIdentity {
        schema_version: 1, source_revision: "unbound".into(), logical_model_digest: d,
        artifact_format: "unbound".into(), quant_recipe: "unbound".into(), packing_set_digest: d,
        tokenizer_digest: d, template_digest: d, task_spec: "native-prefix-model-fixture-v1".into(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: "none".into(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 2 }, kv_dtype: "bf16".into(),
        sampler_version: "none".into(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT4_EXECUTION.into(),
        host_class: None, compiler_identity: None,
    }, weights.identity()).unwrap()
}
fn cold_logits(weights: &Int4ModelWeights, kernel: PackedInt4Kernel,
    tokens: &[u32], rows: &[u32], control: &mut Deadline) -> Vec<u32> {
    let quote = Int4MemoryRequirement::for_context(tokens.len(), weights.group_width()).unwrap();
    let mut engine = StrictInt4Engine::new(weights, tokens.len(), memory(quote)).unwrap().with_kernel(kernel);
    let expected = Int4Work::for_sequence(weights.group_width(), 0, tokens.len(), rows.len()).unwrap();
    let mut session = engine.session(Int4RunBudget::exact(expected), control).unwrap();
    let output = session.prefill(tokens, LinearRows::Selected(rows)).unwrap();
    assert_eq!(session.work(), expected);
    assert_eq!(session.position().unwrap(), tokens.len());
    output.into_iter().map(f32::to_bits).collect()
}

#[test]
#[ignore = "requires controller-admitted INT4 snapshot, independent pin, explicit kernel, memory and deadline"]
fn real_int4_prefix_matches_complete_prefill_and_resets_each_divergent_suffix() {
    let path = std::env::var("FNLP_INT4_ENTITY_CORPUS_SNAPSHOT").expect("explicit existing snapshot required");
    let pin = std::env::var("FNLP_INT4_ENTITY_CORPUS_MODEL_SHA256").expect("independent model-content pin required");
    assert!(pin.len() == 64 && pin.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let digest = std::array::from_fn(|i| u8::from_str_radix(&pin[i * 2..i * 2 + 2], 16).unwrap());
    let width: usize = std::env::var("FNLP_INT4_PREFIX_GROUP_WIDTH").expect("explicit snapshot group width required")
        .parse().unwrap();
    let memory_mib: u64 = std::env::var("FNLP_INT4_TEST_MEMORY_MIB").expect("explicit memory ceiling required")
        .parse().unwrap();
    let seconds: u64 = std::env::var("FNLP_INT4_PREFIX_TIMEOUT_SECONDS").expect("explicit finite deadline required")
        .parse().unwrap();
    assert!((1..=86_400).contains(&seconds));
    let kind: Int8KernelKind = std::env::var("FNLP_INT4_TEST_KERNEL").expect("explicit native kernel required")
        .parse().unwrap();
    let kernel = PackedInt4Kernel::detect(kind).expect("requested kernel must exist on this host");
    let mut control = Deadline { until: Instant::now().checked_add(Duration::from_secs(seconds)).unwrap() };

    let tokens = [11, 29, 47, 64, 101];
    let roles = [PrefixTokenRole::Document; 5];
    let namespace = PrefixNamespace::new([7; 32]);
    let input = PrefixInput { namespace: &namespace, tokens: &tokens, roles: &roles, mask: PrefixMask::Causal };
    let page_tokens = 3; // Five positions deliberately leave a partial final page.
    let retained = Int4Prefix::requirements(tokens.len(), page_tokens, width).unwrap();
    let load = Int4SnapshotRequirements::for_group_width(width).unwrap();
    let context = Int4MemoryRequirement::for_context(tokens.len() + 3, width).unwrap();
    let engine_bytes = context.kv_bytes + context.rope_bytes + context.scratch_payload_bound;
    let peak = load.weight_payload_bytes.checked_add(load.scratch_bytes).unwrap()
        .checked_add(retained.peak_bytes()).unwrap().checked_add(engine_bytes.checked_mul(3).unwrap()).unwrap()
        .checked_add(64 << 20).unwrap();
    assert!(memory_mib.checked_mul(1 << 20).unwrap() >= peak, "controller memory declaration is below the fixture peak");
    let mut file = File::open(path).unwrap();
    let weights = Int4ModelWeights::read_snapshot(&mut file,
        Int4SnapshotPin { group_width: width, model_content_sha256: digest },
        Int4SnapshotBudget { max_weight_bytes: load.weight_payload_bytes, max_scratch_bytes: load.scratch_bytes,
            max_io_bytes: load.read_io_bytes().unwrap() }, &mut control).unwrap();
    drop(file);
    let identity = identity(&weights);
    let saved_work = Int4Work::for_sequence(width, 0, tokens.len(), 0).unwrap();
    let budget = Int4PrefixBudget { native: Int4RunBudget::exact(saved_work), memory: memory(retained.preparation),
        prefix: KvPrefixBudget { max_payload_bytes: retained.retained_kv.payload_bytes,
            max_metadata_bytes: retained.retained_kv.metadata_bytes }, max_retained_bytes: retained.total_retained_bytes() };
    for axis in 0..3 {
        let mut short = budget;
        match axis {
            0 => short.max_retained_bytes -= 1,
            1 => short.prefix.max_payload_bytes -= 1,
            _ => short.prefix.max_metadata_bytes -= 1,
        }
        assert!(matches!(prepare_int4_prefix(&weights, &identity, input, kernel, page_tokens, short, &mut control),
            Err(Int4PrefixError::Memory)));
    }
    let prefix = prepare_int4_prefix(&weights, &identity, input, kernel, page_tokens, budget, &mut control).unwrap();
    assert_eq!(prefix.positions(), tokens.len());
    assert_eq!(prefix.preparation_work(), saved_work);
    assert_eq!(prefix.memory_requirements(), retained);
    assert!(prefix.allocated_bytes() <= retained.total_retained_bytes());
    let rows = [0, 1, 2, 17, 42, 1024, NANBEIGE_VOCAB_SIZE as u32 - 1];
    let prefix_logits = cold_logits(&weights, kernel, &tokens, &rows, &mut control);
    let tail = prefix.continuation_requirements(3).unwrap();
    assert_eq!(tail.kv_bytes, 3 * KV_BYTES_PER_TOKEN as u64);
    assert_eq!(tail.rope_bytes, context.rope_bytes);
    assert_eq!(tail.scratch_payload_bound, context.scratch_payload_bound);
    let mut engine = StrictInt4Engine::from_prefix(&weights, &prefix, &identity, input, kernel, 3,
        memory(tail), &mut control).unwrap();
    assert!(matches!(engine.session(Int4RunBudget::exact(Int4Work::default()), &mut control),
        Err(StrictInt4Error::Prefix)));
    assert!(engine.kv_cache().all_slots_have_len(tokens.len()));
    assert!(!engine.is_poisoned());

    let empty_quote = prefix.continuation_requirements(0).unwrap();
    assert_eq!(empty_quote.kv_bytes, 0);
    let mut empty = StrictInt4Engine::from_prefix(&weights, &prefix, &identity, input, kernel, 0,
        memory(empty_quote), &mut control).unwrap();
    assert_eq!(empty.kv_cache().allocation().unwrap().private_payload_bytes, 0);
    for slot in 0..44 {
        assert!(std::ptr::eq(engine.kv_cache().key_at(slot, 4).unwrap(), empty.kv_cache().key_at(slot, 4).unwrap()));
        assert!(std::ptr::eq(engine.kv_cache().value_at(slot, 4).unwrap(), empty.kv_cache().value_at(slot, 4).unwrap()));
    }
    let head = Int4Work::for_sequence(width, tokens.len(), 0, rows.len()).unwrap();
    {
        let mut session = empty.prefix_session(Int4RunBudget::exact(head), &mut control).unwrap();
        assert_eq!(session.position().unwrap(), tokens.len());
        let actual = session.logits(LinearRows::Selected(&rows)).unwrap();
        assert_eq!(actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(), prefix_logits);
        assert_eq!(session.work(), head);
    }
    drop(empty);
    for suffix in [&[173, 211][..], &[173, 223, 17][..]] {
        let mut complete = tokens.to_vec(); complete.extend_from_slice(suffix);
        let expected = cold_logits(&weights, kernel, &complete, &rows, &mut control);
        let work = Int4Work::for_sequence(width, tokens.len(), suffix.len(), rows.len()).unwrap();
        {
            let mut session = engine.prefix_session(Int4RunBudget::exact(work), &mut control).unwrap();
            assert_eq!(session.work(), Int4Work::default());
            assert_eq!(session.preflight(suffix.len(), rows.len()).unwrap(), work);
            for &token in suffix { session.append(token).unwrap(); }
            let actual = session.logits(LinearRows::Selected(&rows)).unwrap();
            assert_eq!(actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(), expected);
            assert_eq!(session.position().unwrap(), complete.len());
            assert_eq!(session.work(), work);
        }
        assert!(engine.kv_cache().all_slots_have_len(tokens.len()));
        assert!(!engine.is_poisoned());
        let mut session = engine.prefix_session(Int4RunBudget::exact(head), &mut control).unwrap();
        let restored = session.logits(LinearRows::Selected(&rows)).unwrap();
        assert_eq!(restored.into_iter().map(f32::to_bits).collect::<Vec<_>>(), prefix_logits);
        assert_eq!(session.work(), head);
    }
    {
        let mut session = engine.prefix_session(Int4RunBudget::exact(Int4Work::default()), &mut control).unwrap();
        assert!(matches!(session.preflight(1, rows.len()), Err(StrictInt4Error::Work)));
        assert_eq!(session.position().unwrap(), tokens.len());
        assert_eq!(session.work(), Int4Work::default());
    }
    let changed_tokens = [11, 29, 47, 64, 102];
    let mut changed_roles = roles; changed_roles[0] = PrefixTokenRole::GlobalPolicy;
    let other_namespace = PrefixNamespace::new([8; 32]);
    for changed in [
        PrefixInput { tokens: &changed_tokens, ..input },
        PrefixInput { roles: &changed_roles, ..input },
        PrefixInput { namespace: &other_namespace, ..input },
    ] {
        assert!(matches!(StrictInt4Engine::from_prefix(&weights, &prefix, &identity, changed, kernel, 3,
            memory(tail), &mut control), Err(Int4PrefixError::Authority(PrefixError::Mismatch))));
    }
    assert!(matches!(StrictInt4Engine::from_prefix(&weights, &prefix, &identity,
        PrefixInput { mask: PrefixMask::SlidingWindow { window_tokens: 3 }, ..input }, kernel, 3,
        memory(tail), &mut control), Err(Int4PrefixError::Authority(PrefixError::Mask))));
    let mut short = memory(tail); short.max_kv_bytes -= 1;
    assert!(matches!(StrictInt4Engine::from_prefix(&weights, &prefix, &identity, input, kernel, 3,
        short, &mut control), Err(Int4PrefixError::Native(StrictInt4Error::Memory))));
    assert!(matches!(StrictInt4Engine::from_prefix(&weights, &prefix, &identity, input, kernel, 3,
        memory(tail), &mut Cancelled), Err(Int4PrefixError::Cancelled(DecodeCancellationKind::User))));
    assert!(matches!(prepare_int4_prefix(&weights, &identity, input, kernel, page_tokens, budget, &mut Cancelled),
        Err(Int4PrefixError::Cancelled(DecodeCancellationKind::User))));
    assert!(engine.kv_cache().all_slots_have_len(tokens.len()));
    assert!(!engine.is_poisoned());
}

