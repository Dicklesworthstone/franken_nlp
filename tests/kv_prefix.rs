//! Immutable prefix storage is exercised through the real eager attention
//! readers. Synthetic vectors prove addressing/reduction invariance;
//! model-present numerics and host performance need separate qualification.

use franken_nlp::native_engine::{
    attention::{
        AttentionError, QUERY_HEAD_COUNT, eager_gqa_attention_from_cache_prefix,
        eager_gqa_attention_from_cache_prefix_with_control, eager_gqa_prefill_from_cache,
    },
    decode::{DecodeCancellationKind, DecodeStepControl},
    kv::{
        KV_BYTES_PER_TOKEN, KV_ELEMENTS_PER_POSITION, KV_SLOT_COUNT,
        KV_SLAB_VECTOR_ALIGNMENT_BYTES, KvCache, KvCacheError, KvPrefix, KvPrefixBudget,
        KvPrefixError, KvRewindError,
    },
    rope::NANBEIGE_HEAD_DIM,
    tensor::Bf16,
};

#[derive(Default)]
struct Control {
    calls: usize,
    cancel_at: Option<usize>,
    cause: Option<DecodeCancellationKind>,
}
impl DecodeStepControl for Control {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        let index = self.calls;
        self.calls += 1;
        (self.cancel_at == Some(index)).then_some(self.cause).flatten()
    }
}

fn row(slot: usize, position: usize, branch: usize) -> ([u16; KV_ELEMENTS_PER_POSITION], [u16; KV_ELEMENTS_PER_POSITION]) {
    let key = std::array::from_fn(|i| {
        Bf16::from_f32(((i * 17 + slot * 3 + position * 5 + branch * 7) % 59) as f32 / 32.0 - 1.0).to_bits()
    });
    let value = std::array::from_fn(|i| {
        Bf16::from_f32(((i * 11 + slot * 13 + position * 19 + branch * 31) % 127) as f32 / 16.0 - 4.0).to_bits()
    });
    (key, value)
}

fn append_position(cache: &mut KvCache, position: usize, branch: usize) {
    for slot in 0..KV_SLOT_COUNT {
        let (key, value) = row(slot, position, branch);
        cache.append(slot, position, &key, &value).unwrap();
    }
}

fn populated(positions: usize, capacity: usize) -> KvCache {
    let mut cache = KvCache::try_with_capacity(capacity).unwrap();
    for position in 0..positions {
        append_position(&mut cache, position, 0);
    }
    cache
}

fn budget(positions: usize, page_tokens: usize) -> KvPrefixBudget {
    let quote = KvPrefix::requirements(positions, page_tokens).unwrap();
    KvPrefixBudget {
        max_payload_bytes: quote.payload_bytes,
        max_metadata_bytes: quote.metadata_bytes,
    }
}

fn capture(cache: &KvCache, page_tokens: usize) -> KvPrefix {
    KvPrefix::capture(
        cache, page_tokens, budget(cache.len_for_slot(0).unwrap(), page_tokens),
        &mut Control::default(),
    ).unwrap()
}

fn bits(values: &[Bf16]) -> Vec<u16> {
    values.iter().copied().map(Bf16::to_bits).collect()
}

fn query() -> Vec<Bf16> {
    (0..QUERY_HEAD_COUNT * NANBEIGE_HEAD_DIM)
        .map(|i| Bf16::from_f32((i % 29) as f32 / 16.0 - 0.5))
        .collect()
}

#[test]
fn immutable_pages_preserve_every_slot_and_short_tail_without_padding_payload() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<KvPrefix>();
    assert_send_sync::<KvCache>();
    let source = populated(17, 17);
    for width in [1, 2, 7, 16, 32] {
        let prefix = capture(&source, width);
        assert_eq!(prefix.positions(), 17);
        assert_eq!(prefix.page_tokens(), width);
        assert_eq!(prefix.page_count(), 17_usize.div_ceil(width));
        assert_eq!(prefix.memory_requirements().payload_bytes, (17 * KV_BYTES_PER_TOKEN) as u64);
        assert_eq!(prefix.memory_requirements(), KvPrefix::requirements(17, width).unwrap());
        assert!(prefix.shares_storage_with(&prefix.clone()));
        let fork = KvCache::try_with_prefix(&prefix, 3).unwrap();
        assert_eq!(fork.capacity_positions(), 20);
        assert_eq!(fork.private_suffix_capacity(), 3);
        assert_eq!(fork.occupied_slot_positions(), 17 * KV_SLOT_COUNT);
        assert!(fork.all_slots_have_len(17));
        assert!(!fork.all_slots_have_len(0));
        for slot in 0..KV_SLOT_COUNT {
            for position in 0..17 {
                assert_eq!(fork.key_at(slot, position).unwrap(), source.key_at(slot, position).unwrap());
                assert_eq!(fork.value_at(slot, position).unwrap(), source.value_at(slot, position).unwrap());
                assert_eq!(fork.key_at(slot, position).unwrap().as_ptr() as usize % KV_SLAB_VECTOR_ALIGNMENT_BYTES, 0);
                assert_eq!(fork.value_at(slot, position).unwrap().as_ptr() as usize % KV_SLAB_VECTOR_ALIGNMENT_BYTES, 0);
            }
            assert!(fork.key_at(slot, 17).is_err());
        }
    }
}

#[test]
fn signed_zero_and_nan_payloads_are_copied_as_bits_without_numeric_conversion() {
    let key = std::array::from_fn::<_, KV_ELEMENTS_PER_POSITION, _>(|i| {
        [0x0000, 0x8000, 0x7f81, 0xffc1, 0x3f80][i % 5]
    });
    let value = key.map(|bits| bits ^ 0x8000);
    let mut source = KvCache::try_with_capacity(1).unwrap();
    for slot in 0..KV_SLOT_COUNT {
        source.append(slot, 0, &key, &value).unwrap();
    }
    let prefix = capture(&source, 16);
    let fork = KvCache::try_with_prefix(&prefix, 0).unwrap();
    for slot in 0..KV_SLOT_COUNT {
        assert_eq!(fork.key_at(slot, 0).unwrap(), &key);
        assert_eq!(fork.value_at(slot, 0).unwrap(), &value);
    }
}

#[test]
fn forks_share_prefix_addresses_and_keep_every_divergent_suffix_private() {
    let source = populated(17, 17);
    let prefix = capture(&source, 16);
    let mut left = KvCache::try_with_prefix(&prefix, 2).unwrap();
    let mut right = KvCache::try_with_prefix(&prefix, 2).unwrap();
    let allocation = left.allocation().unwrap();
    assert_eq!(allocation.shared_payload_bytes, (17 * KV_BYTES_PER_TOKEN) as u64);
    assert_eq!(allocation.shared_metadata_bytes, prefix.memory_requirements().metadata_bytes);
    assert_eq!(allocation.private_payload_bytes, (2 * KV_BYTES_PER_TOKEN) as u64);
    let short_prefix = capture(&populated(1, 1), 16);
    let short_fork = KvCache::try_with_prefix(&short_prefix, 2).unwrap();
    assert_eq!(allocation.private_payload_bytes, short_fork.allocation().unwrap().private_payload_bytes);
    assert_eq!(allocation.private_metadata_bytes, short_fork.allocation().unwrap().private_metadata_bytes);
    for slot in 0..KV_SLOT_COUNT {
        for position in 0..17 {
            assert!(std::ptr::eq(left.key_at(slot, position).unwrap(), right.key_at(slot, position).unwrap()));
            assert!(std::ptr::eq(left.value_at(slot, position).unwrap(), right.value_at(slot, position).unwrap()));
        }
    }
    append_position(&mut left, 17, 1);
    append_position(&mut right, 17, 2);
    append_position(&mut left, 18, 3);
    assert_eq!(left.allocation().unwrap(), allocation);
    for slot in 0..KV_SLOT_COUNT {
        assert_ne!(left.key_at(slot, 17).unwrap(), right.key_at(slot, 17).unwrap());
        assert!(!std::ptr::eq(left.key_at(slot, 17).unwrap(), right.key_at(slot, 17).unwrap()));
        assert!(right.key_at(slot, 18).is_err());
        assert_eq!(left.key_at(slot, 16).unwrap(), source.key_at(slot, 16).unwrap());
        let (key, value) = row(slot, 19, 0);
        assert!(matches!(left.append(slot, 19, &key, &value), Err(KvCacheError::CapacityExceeded { .. })));
    }
    drop(source);
    drop(prefix);
    drop(left);
    for slot in 0..KV_SLOT_COUNT {
        assert_eq!(right.value_at(slot, 16).unwrap(), &row(slot, 16, 0).1);
        assert_eq!(right.value_at(slot, 17).unwrap(), &row(slot, 17, 2).1);
    }
}

#[test]
fn real_eager_attention_is_bit_exact_across_page_sizes_and_private_continuations() {
    let baseline = populated(17, 17);
    let cold = populated(19, 19);
    let query = query();
    for width in [1, 7, 16, 32] {
        let prefix = capture(&baseline, width);
        let mut fork = KvCache::try_with_prefix(&prefix, 2).unwrap();
        append_position(&mut fork, 17, 0);
        append_position(&mut fork, 18, 0);
        for slot in [0, 21, 22, 43] {
            for visible in [1, 7, 16, 17, 18, 19] {
                let expected = eager_gqa_attention_from_cache_prefix(&query, &cold, slot, visible).unwrap();
                let paged = eager_gqa_attention_from_cache_prefix(&query, &fork, slot, visible).unwrap();
                let controlled = eager_gqa_attention_from_cache_prefix_with_control(
                    &query, &fork, slot, visible, &mut Control::default(),
                ).unwrap();
                assert_eq!(bits(&paged), bits(&expected), "width={width} slot={slot} visible={visible}");
                assert_eq!(bits(&controlled), bits(&expected));
            }
        }
        assert!(matches!(
            eager_gqa_attention_from_cache_prefix(&query, &fork, 0, 20),
            Err(AttentionError::CausalPrefixUnavailable { .. }),
        ));
    }
}

#[test]
fn causal_prefill_batch_reads_match_scalar_order_and_exclude_future_suffix() {
    let baseline = populated(3, 3);
    let prefix = capture(&baseline, 2);
    let mut fork = KvCache::try_with_prefix(&prefix, 2).unwrap();
    append_position(&mut fork, 3, 7);
    append_position(&mut fork, 4, 9);
    let mut cold = populated(3, 5);
    append_position(&mut cold, 3, 7);
    append_position(&mut cold, 4, 9);
    let query = query();
    let queries = query.repeat(5);
    let expected = eager_gqa_prefill_from_cache(&queries, &cold, 43).unwrap();
    let paged = eager_gqa_prefill_from_cache(&queries, &fork, 43).unwrap();
    assert_eq!(bits(&paged), bits(&expected));
    let before_suffix = eager_gqa_attention_from_cache_prefix(&query, &baseline, 43, 3).unwrap();
    let with_unseen_future = eager_gqa_attention_from_cache_prefix(&query, &fork, 43, 3).unwrap();
    assert_eq!(bits(&before_suffix), bits(&with_unseen_future));
}

#[test]
fn retirement_clears_partial_private_work_and_preserves_the_baseline_until_explicit_clear() {
    let prefix = capture(&populated(3, 3), 2);
    let mut fork = KvCache::try_with_prefix(&prefix, 2).unwrap();
    let peer = KvCache::try_with_prefix(&prefix, 0).unwrap();
    let allocation = fork.allocation().unwrap();
    let (key, value) = row(0, 3, 1);
    fork.append(0, 3, &key, &value).unwrap();
    fork.append(1, 3, &key, &value).unwrap();
    fork.append(1, 4, &key, &value).unwrap();
    assert!(matches!(fork.rewind_completed(3), Err(KvRewindError::IncompletePosition { .. })));
    fork.reset_to_prefix();
    assert!(fork.all_slots_have_len(3));
    assert_eq!(fork.capacity_positions(), 5);
    assert_eq!(fork.allocation().unwrap(), allocation);
    append_position(&mut fork, 3, 2);
    append_position(&mut fork, 4, 3);
    let before = fork.clone();
    assert_eq!(
        fork.rewind_completed(2),
        Err(KvRewindError::BeforePrefix { requested: 2, prefix_positions: 3 }),
    );
    assert_eq!(fork, before);
    fork.rewind_completed(3).unwrap();
    assert!(fork.all_slots_have_len(3));
    assert!(fork.key_at(0, 3).is_err());
    append_position(&mut fork, 3, 4);
    fork.clear();
    assert_eq!(fork.prefix_positions(), 0);
    assert_eq!(fork.capacity_positions(), 2);
    assert!(fork.all_slots_have_len(0));
    assert_eq!(fork.allocation().unwrap().shared_payload_bytes, 0);
    assert_eq!(fork.allocation().unwrap().private_payload_bytes, allocation.private_payload_bytes);
    append_position(&mut fork, 0, 5);
    assert_eq!(peer.key_at(0, 2).unwrap(), &row(0, 2, 0).0);
}

#[test]
fn recapture_reads_shared_and_private_rows_without_mutating_either_source() {
    let prefix = capture(&populated(3, 3), 2);
    let mut source = KvCache::try_with_prefix(&prefix, 2).unwrap();
    append_position(&mut source, 3, 1);
    append_position(&mut source, 4, 2);
    let combined = capture(&source, 4);
    let fork = KvCache::try_with_prefix(&combined, 0).unwrap();
    assert!(!prefix.shares_storage_with(&combined));
    for slot in 0..KV_SLOT_COUNT {
        for position in 0..5 {
            assert_eq!(fork.key_at(slot, position).unwrap(), source.key_at(slot, position).unwrap());
            assert_eq!(fork.value_at(slot, position).unwrap(), source.value_at(slot, position).unwrap());
        }
    }
    assert!(source.all_slots_have_len(5));
}

#[test]
fn capture_refuses_incomplete_sequences_and_unadmitted_payload_or_metadata() {
    let mut source = populated(2, 3);
    let original = source.clone();
    let exact = budget(2, 16);
    assert!(matches!(
        KvPrefix::capture(&source, 16, KvPrefixBudget { max_payload_bytes: exact.max_payload_bytes - 1, ..exact }, &mut Control::default()),
        Err(KvPrefixError::PayloadBudgetExceeded { .. }),
    ));
    assert!(matches!(
        KvPrefix::capture(&source, 16, KvPrefixBudget { max_metadata_bytes: exact.max_metadata_bytes - 1, ..exact }, &mut Control::default()),
        Err(KvPrefixError::MetadataBudgetExceeded { .. }),
    ));
    assert_eq!(source, original);
    let (key, value) = row(0, 2, 0);
    source.append(0, 2, &key, &value).unwrap();
    let incomplete = source.clone();
    assert!(matches!(
        KvPrefix::capture(&source, 16, budget(3, 16), &mut Control::default()),
        Err(KvPrefixError::IncompletePosition { .. }),
    ));
    assert_eq!(source, incomplete);
    assert_eq!(KvPrefix::requirements(1, 0), Err(KvPrefixError::InvalidPageTokens));
    assert_eq!(KvPrefix::requirements(usize::MAX, 1), Err(KvPrefixError::ArithmeticOverflow));
    let prefix = capture(&original, 16);
    assert!(matches!(KvCache::try_with_prefix(&prefix, usize::MAX), Err(KvCacheError::CapacityOverflow { .. })));
}

#[test]
fn every_capture_checkpoint_can_cancel_without_publishing_or_changing_the_source() {
    let source = populated(1, 1);
    let original = source.clone();
    let mut counter = Control::default();
    let prefix = KvPrefix::capture(&source, 16, budget(1, 16), &mut counter).unwrap();
    let calls = counter.calls;
    assert!(calls >= 2 * KV_SLOT_COUNT + 2);
    drop(prefix);
    for cancel_at in 0..calls {
        let mut control = Control {
            cancel_at: Some(cancel_at), cause: Some(DecodeCancellationKind::Deadline), ..Control::default()
        };
        assert_eq!(
            KvPrefix::capture(&source, 16, budget(1, 16), &mut control),
            Err(KvPrefixError::Cancelled(DecodeCancellationKind::Deadline)),
            "capture checkpoint {cancel_at}",
        );
        assert_eq!(source, original);
    }
    for cause in [
        DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit,
    ] {
        let mut control = Control { cancel_at: Some(0), cause: Some(cause), ..Control::default() };
        assert_eq!(
            KvPrefix::capture(&source, 16, budget(1, 16), &mut control),
            Err(KvPrefixError::Cancelled(cause)),
        );
    }
}
