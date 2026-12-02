//! UNRUN shared admission fixtures; no native quality or inference evidence.
use super::*;

fn fixture() -> (Int4SemanticHostLimits, TaskBudget, TaskBudget, SemanticLimits, JudgeLimits) {
    let kv = Int4MemoryRequirement::for_context(256, 32).unwrap().kv_bytes;
    let extraction = TaskBudget { max_input_tokens: 224, max_output_tokens: 32,
        max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: kv };
    let judge = TaskBudget { max_input_tokens: 240, max_output_tokens: 8,
        max_output_bytes: 16_384, max_grammar_states: 1, max_kv_bytes: kv };
    let semantic = SemanticLimits { max_fields: 3, max_claim_bytes: 128,
        max_total_claim_bytes: 1024, max_template_bytes: 1024, max_walk_nodes: 128,
        max_input_json_bytes: 8192, max_total_prompt_tokens: 2048,
        max_total_projected_logits: 1_000_000, max_output_bytes: 131_072 };
    let planning = JudgeLimits { max_total_prompt_tokens: 2048, max_total_candidate_tokens: 256,
        max_total_projected_logits: 1_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() };
    let host = Int4SemanticHostLimits {
        native: NativeLimits { context_tokens: 256, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: 1000,
                cleanup_reserve_bytes: 65_536 } },
        masks: MaskWorkLimits { max_trie_node_visits: 1000, checkpoint_interval_nodes: 16 },
        max_mask_node_visits: 32_000, preparation_reserve_bytes: 256 << 20,
    };
    (host, extraction, judge, semantic, planning)
}

#[test]
fn both_stages_need_the_whole_resident_context_even_when_each_prompt_is_short() {
    let (host, extraction, judge, semantic, planning) = fixture();
    let required = host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap();
    assert_eq!(required.native.kv_bytes, extraction.max_kv_bytes);
    for stage in 0..2 {
        let (mut extraction, mut judge) = (extraction, judge);
        if stage == 0 { extraction.max_kv_bytes -= 1; } else { judge.max_kv_bytes -= 1; }
        assert!(host.requirements(32, extraction, judge, semantic, planning, 1024).is_err());
    }
    let mut wrong = host; wrong.native.context_tokens += 1;
    assert!(wrong.requirements(32, extraction, judge, semantic, planning, 1024).is_err());
    assert!(host.requirements(0, extraction, judge, semantic, planning, 1024).is_err());
}

#[test]
fn more_field_plans_increase_memory_even_with_one_fixed_aggregate_prompt_budget() {
    let (host, extraction, judge, mut semantic, planning) = fixture();
    semantic.max_fields = 1;
    let one = host.requirements(32, extraction, judge, semantic, planning, 16_384).unwrap();
    semantic.max_fields = 4;
    let four = host.requirements(32, extraction, judge, semantic, planning, 16_384).unwrap();
    assert_eq!(one.native, four.native);
    assert_eq!(one.native_workspace_bytes, four.native_workspace_bytes);
    assert_eq!(one.output_bytes, four.output_bytes);
    // The common prompt ceiling cannot hide separately retained source copies,
    // scorer graphs and complete per-field outputs that all coexist.
    assert!(four.preparation_bytes - one.preparation_bytes >= 3 * (16_384 + 4 * judge.max_output_bytes));
    assert!(four.total_bytes().unwrap() > one.total_bytes().unwrap());
}

#[test]
fn final_result_capacity_does_not_substitute_for_retained_sources_and_judge_results() {
    let (host, extraction, judge, semantic, planning) = fixture();
    let small = host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap();
    let large_source = host.requirements(32, extraction, judge, semantic, planning, 32_768).unwrap();
    assert_eq!(small.output_bytes, large_source.output_bytes);
    assert!(large_source.preparation_bytes - small.preparation_bytes >=
        semantic.max_fields as u64 * (32_768 - 1024));
    let mut wider = judge; wider.max_output_bytes *= 2;
    let mut plans = planning; plans.max_output_bytes *= 2;
    let large_results = host.requirements(32, extraction, wider, semantic, plans, 1024).unwrap();
    assert_eq!(small.output_bytes, large_results.output_bytes);
    assert!(large_results.preparation_bytes > small.preparation_bytes);
}

#[test]
fn native_intermediates_and_final_output_remain_independent_simultaneous_claims() {
    let (host, extraction, judge, semantic, planning) = fixture();
    let required = host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap();
    assert!(required.preparation_bytes > host.preparation_reserve_bytes);
    assert!(required.output_bytes >= 4 * semantic.max_output_bytes);
    assert!(required.native_workspace_bytes > required.native.scratch_payload_bound);
    let total = required.total_bytes().unwrap();
    for part in [required.native.kv_bytes, required.native_workspace_bytes,
        required.preparation_bytes, required.output_bytes] { assert!(total > part); }
    let impossible = Int4SemanticHostRequirements { preparation_bytes: u64::MAX, ..required };
    assert!(impossible.total_bytes().is_err());
}

#[test]
fn zero_controls_missing_reserves_and_variable_memory_overflow_refuse_before_execution() {
    for axis in 0..10 {
        let (mut host, extraction, judge, mut semantic, mut planning) = fixture();
        match axis { 0 => host.preparation_reserve_bytes = 0, 1 => host.native.allocator_reserve_bytes = 0,
            2 => host.max_mask_node_visits = 0, 3 => host.masks.max_trie_node_visits = 0,
            4 => host.masks.checkpoint_interval_nodes = 0, 5 => semantic.max_fields = 0,
            6 => planning.max_total_candidate_tokens = 0, 7 => semantic.max_output_bytes = u64::MAX,
            8 => host.preparation_reserve_bytes = u64::MAX, _ => planning.max_output_bytes = 0 }
        assert!(host.requirements(32, extraction, judge, semantic, planning, 1024).is_err(), "axis {axis}");
    }
    let (host, extraction, judge, semantic, planning) = fixture();
    assert!(host.requirements(32, extraction, judge, semantic, planning, 0).is_err());
    if usize::BITS >= 64 {
        assert!(host.requirements(32, extraction, judge, semantic, planning, usize::MAX).is_err());
    }
}

#[test]
fn typed_cancellation_stays_available_without_exposing_private_claim_diagnostics() {
    let cause = crate::native_engine::decode::DecodeCancellationKind::Deadline;
    let error = Int4HostError::SemanticExtraction(Int4SemanticError::Cancelled(cause));
    assert_eq!(error.to_string(), format!("{error:?}"));
    assert_eq!(error.to_string(), "INT4 extraction second-reader execution or finalization refused");
    assert!(error.source().is_some());
    let Int4HostError::SemanticExtraction(inner) = error else { panic!("wrong cause"); };
    assert_eq!(inner.cancellation(), Some(cause));
}

#[test]
fn source_planners_vocabulary_and_real_combined_output_cross_one_owned_boundary() {
    fn send<T: Send + 'static>() {}
    send::<SemanticInput>();
    send::<PreparedInt4SemanticExtraction>();
    send::<Int4SemanticExtractionRun>();
    send::<Arc<ExtractionVocabulary>>();
    send::<HostedInt4TeamResult<Int4SemanticExtractionRun>>();
    send::<Arc<SemanticTeamOwners<SemanticInput>>>();
    let _entry = NlpEngine::execute_int4_semantic_extract;
    let _team_entry = NlpEngine::execute_int4_semantic_extract_with_threads;
    let _prompt_entry = NlpEngine::execute_int4_semantic_extract_layer_major;
    let _prompt_team_entry = NlpEngine::execute_int4_semantic_extract_layer_major_with_threads;
}


#[test]
fn compact_review_admits_one_sequential_encoder_workspace_for_every_field_count() {
    let encoding = UntrustedEncoding::SafeBpeV1(crate::tokenizer::untrusted::SafeBpeLimits {
        max_input_bytes: 8192, max_output_tokens: 4096, max_pair_checks: 1_000_000, max_pair_bytes: 4_000_000,
    });
    let UntrustedEncoding::SafeBpeV1(limits) = &encoding else { unreachable!() };
    let workspace = limits.requirements().unwrap().workspace_bytes;
    for fields in [1, 3, 64] {
        let (host, extraction, judge, mut semantic, planning) = fixture();
        semantic.max_fields = fields;
        let legacy = host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap();
        let bytes = host.requirements_with_encoding(32, extraction, judge, semantic, planning, 1024,
            &UntrustedEncoding::ByteFallback).unwrap();
        let compact = host.requirements_with_encoding(32, extraction, judge, semantic, planning, 1024, &encoding).unwrap();
        assert_eq!(legacy, bytes);
        assert_eq!(compact.preparation_bytes - bytes.preparation_bytes, workspace);
        assert_eq!(compact.native, bytes.native);
        assert_eq!(compact.native_workspace_bytes, bytes.native_workspace_bytes);
        assert_eq!(compact.output_bytes, bytes.output_bytes);
        assert_eq!(compact.total_bytes().unwrap() - bytes.total_bytes().unwrap(), workspace);
    }
}

#[test]
fn compact_host_rejects_every_invalid_encoding_axis_and_workspace_overflow() {
    let limits = crate::tokenizer::untrusted::SafeBpeLimits {
        max_input_bytes: 8192, max_output_tokens: 4096, max_pair_checks: 1_000_000, max_pair_bytes: 4_000_000,
    };
    for axis in 0..4 {
        let (host, extraction, judge, semantic, planning) = fixture();
        let mut invalid = limits;
        match axis { 0 => invalid.max_input_bytes = 0, 1 => invalid.max_output_tokens = 0,
            2 => invalid.max_pair_checks = 0, _ => invalid.max_pair_bytes = 0 }
        assert!(host.requirements_with_encoding(32, extraction, judge, semantic, planning, 1024,
            &UntrustedEncoding::SafeBpeV1(invalid)).is_err(), "axis {axis}");
    }
    let (mut host, extraction, judge, semantic, planning) = fixture();
    let total = host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap().total_bytes().unwrap();
    host.preparation_reserve_bytes = u64::MAX - (total - host.preparation_reserve_bytes);
    assert_eq!(host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap().total_bytes().unwrap(), u64::MAX);
    assert!(host.requirements_with_encoding(32, extraction, judge, semantic, planning, 1024,
        &UntrustedEncoding::SafeBpeV1(limits)).is_err());
}

#[test]
fn extraction_and_every_field_review_share_one_bounded_prompt_workspace() {
    for encoding in [UntrustedEncoding::ByteFallback,
        UntrustedEncoding::SafeBpeV1(crate::tokenizer::untrusted::SafeBpeLimits {
            max_input_bytes: 8192, max_output_tokens: 4096, max_pair_checks: 1_000_000, max_pair_bytes: 4_000_000,
        })] {
        for fields in [1, 3, 64] {
            let (host, extraction, judge, mut semantic, planning) = fixture();
            semantic.max_fields = fields;
            let sequential = host.requirements_with_encoding(32, extraction, judge, semantic,
                planning, 1024, &encoding).unwrap();
            assert_eq!(host.requirements_with_schedule(32, extraction, judge, semantic, planning,
                1024, &encoding, None).unwrap(), sequential);
            for rows in [1, 3, 64] {
                let bytes = Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
                let prefill = Int4PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: bytes + 4096 };
                let grouped = host.requirements_with_schedule(32, extraction, judge, semantic,
                    planning, 1024, &encoding, Some(prefill)).unwrap();
                assert_eq!(grouped.native, sequential.native);
                assert_eq!(grouped.preparation_bytes, sequential.preparation_bytes);
                assert_eq!(grouped.output_bytes, sequential.output_bytes);
                assert_eq!(grouped.native_workspace_bytes - sequential.native_workspace_bytes, bytes);
                assert_eq!(grouped.total_bytes().unwrap() - sequential.total_bytes().unwrap(), bytes);
            }
        }
    }
}

#[test]
fn prompt_bounds_and_complete_peak_overflow_refuse_before_dispatch() {
    let (mut host, extraction, judge, semantic, planning) = fixture();
    let bytes = Int4PrefillLimits::required_extra_scratch_bytes(3).unwrap();
    for prefill in [Int4PrefillLimits { max_batch_rows: 0, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_batch_rows: 65, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_batch_rows: 3, max_extra_scratch_bytes: bytes - 1 }] {
        assert!(host.requirements_with_schedule(32, extraction, judge, semantic, planning,
            1024, &UntrustedEncoding::ByteFallback, Some(prefill)).is_err());
    }
    let sequential = host.requirements(32, extraction, judge, semantic, planning, 1024).unwrap();
    host.native.allocator_reserve_bytes = u64::MAX
        - (sequential.total_bytes().unwrap() - host.native.allocator_reserve_bytes);
    assert_eq!(host.requirements(32, extraction, judge, semantic, planning, 1024)
        .unwrap().total_bytes().unwrap(), u64::MAX);
    assert!(host.requirements_with_schedule(32, extraction, judge, semantic, planning, 1024,
        &UntrustedEncoding::ByteFallback, Some(Int4PrefillLimits {
            max_batch_rows: 3, max_extra_scratch_bytes: bytes,
        })).is_err());
}

#[test]
#[ignore = "controller-only fresh process resource host; pure request ownership fixture, no inference"]
fn semantic_team_input_and_all_charges_survive_callback_discard_and_panic_until_handoff() {
    use std::{panic::{catch_unwind, AssertUnwindSafe}, sync::atomic::{AtomicU64, AtomicUsize, Ordering}};
    struct InputProbe {
        resources: Arc<EngineResources>,
        drops: Arc<AtomicUsize>,
        charged_at_drop: Arc<AtomicU64>,
    }
    impl Drop for InputProbe {
        fn drop(&mut self) {
            self.charged_at_drop.store(self.resources.memory_snapshot().committed_bytes, Ordering::SeqCst);
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    let host = NlpEngine::builder().build().unwrap();
    let baseline = host.resources().memory_snapshot().committed_bytes;
    for mode in 0..3 {
        let drops = Arc::new(AtomicUsize::new(0));
        let charged_at_drop = Arc::new(AtomicU64::new(0));
        let lease = host.resources().acquire_lease();
        let preparation = Pending::reserve(&lease, MemoryClass::JobBuffers, 4096).unwrap().commit().unwrap();
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, 1024).unwrap().commit().unwrap();
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, 2048).unwrap().commit().unwrap();
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, 8192).unwrap().commit().unwrap();
        let owners = Arc::new(SemanticTeamOwners {
            input: Mutex::new(InputProbe { resources: Arc::clone(host.resources()),
                drops: Arc::clone(&drops), charged_at_drop: Arc::clone(&charged_at_drop) }),
            output: Mutex::new(Some(output)), _preparation: preparation, _kv: kv,
            _scratch: scratch, _lease: lease,
        });
        let running = Arc::clone(&owners);
        let callback = move || {
            let _input = running.input.lock().unwrap();
            if mode == 1 { panic!("injected semantic callback panic before drain"); }
        };
        if mode == 0 { drop(callback); }
        else { assert_eq!(catch_unwind(AssertUnwindSafe(callback)).is_err(), mode == 1); }
        // Model callback completion/discard before the dispatcher's physical
        // handoff. The independent owner must still retain data and all four
        // charges even if the input mutex was poisoned by native unwinding.
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(host.resources().memory_snapshot().committed_bytes, baseline + 15_360);
        let output = if mode == 2 {
            let output = owners.finish(7_u32).unwrap();
            assert!(matches!(owners.finish(8_u32), Err(HostedError::CompletionMissing)));
            Some(output)
        } else { None };
        // Represents the post-join handoff: input drops under its preparation
        // charge, and only successful output retains the publication guard.
        drop(owners);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(charged_at_drop.load(Ordering::SeqCst), baseline + 15_360);
        assert_eq!(host.resources().memory_snapshot().committed_bytes,
            baseline + if mode == 2 { 1024 } else { 0 });
        if let Some(output) = &output { assert_eq!(*output.result(), 7); }
        drop(output);
        let drained = host.resources().memory_snapshot();
        assert_eq!(drained.committed_bytes, baseline);
        assert_eq!(drained.reserved_bytes, 0);
        assert_eq!(drained.recorded_leaks, 0);
    }
}
