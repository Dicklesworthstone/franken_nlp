//! Admission and ownership contracts only; these fixtures perform no inference.
use super::*;
use crate::{tasks::extract::SourceDocumentEncoder,
    tokenizer::{pinned_controls, untrusted::SafeBpeLimits}};

fn fixture() -> (Int4SourceSemanticHostLimits, TaskBudget, TaskBudget, SourceSemanticLimits,
    JudgeLimits, SourceSemanticInputFacts) {
    let kv = Int4MemoryRequirement::for_context(256, 32).unwrap().kv_bytes;
    let source = TaskBudget { max_input_tokens: 224, max_output_tokens: 32,
        max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: kv };
    let judge = TaskBudget { max_input_tokens: 240, max_output_tokens: 8,
        max_output_bytes: 16_384, max_grammar_states: 4096, max_kv_bytes: kv };
    let semantic = SourceSemanticLimits { max_statements: 3, max_source_bytes: 32_768,
        max_claim_bytes: 128, max_total_claim_bytes: 1024, max_total_prompt_tokens: 2048,
        max_total_projected_logits: 1_000_000, max_output_bytes: 131_072 };
    let planning = JudgeLimits { max_total_prompt_tokens: 2048, max_total_candidate_tokens: 256,
        max_total_projected_logits: 1_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() };
    let host = Int4SourceSemanticHostLimits {
        native: NativeLimits { context_tokens: 256, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: 1000,
                cleanup_reserve_bytes: 65_536 } },
        masks: MaskWorkLimits { max_trie_node_visits: 1000, checkpoint_interval_nodes: 16 },
        max_mask_node_visits: 32_000, preparation_reserve_bytes: 256 << 20,
    };
    let input = SourceSemanticInputFacts { source_bytes: 1024, question_bytes: 0, passage_count: 0 };
    (host, source, judge, semantic, planning, input)
}

#[test]
fn both_stages_require_the_complete_physical_context_and_one_native_workspace() {
    let (host, source, judge, semantic, planning, input) = fixture();
    let required = host.requirements(32, source, judge, semantic, planning, input).unwrap();
    assert_eq!(required.native, Int4MemoryRequirement::for_context(256, 32).unwrap());
    assert_eq!(required.native.kv_bytes, source.max_kv_bytes);
    assert_eq!(required.native_workspace_bytes,
        required.native.rope_bytes + required.native.scratch_payload_bound + host.native.allocator_reserve_bytes);
    for stage in 0..2 {
        let (mut source, mut judge) = (source, judge);
        if stage == 0 { source.max_kv_bytes -= 1; } else { judge.max_kv_bytes -= 1; }
        assert!(host.requirements(32, source, judge, semantic, planning, input).is_err());
    }
    let mut wider = host; wider.native.context_tokens += 1;
    assert!(wider.requirements(32, source, judge, semantic, planning, input).is_err());
    for width in [0, usize::MAX] {
        assert!(host.requirements(width, source, judge, semantic, planning, input).is_err());
    }
}

#[test]
fn peak_prompt_storage_is_charged_once_across_complete_statement_reviews_before_execution() {
    let (host, source, judge, mut semantic, planning, input) = fixture();
    let encoding = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 65_536,
        max_output_tokens: 65_536, max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 });
    for statements in [1, 4] {
        semantic.max_statements = statements;
        let serial = host.requirements_with_encoding(32, source, judge, semantic, planning,
            input, &encoding).unwrap();
        assert_eq!(serial, host.requirements_with_schedule(32, source, judge, semantic, planning,
            input, &encoding, None).unwrap());
        for rows in [1, 3, 64] {
            let bytes = Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
            let prefill = Int4PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: bytes };
            let scheduled = host.requirements_with_schedule(32, source, judge, semantic, planning,
                input, &encoding, Some(prefill)).unwrap();
            assert_eq!(scheduled.native, serial.native);
            assert_eq!(scheduled.preparation_bytes, serial.preparation_bytes);
            assert_eq!(scheduled.output_bytes, serial.output_bytes);
            assert_eq!(scheduled.native_workspace_bytes - serial.native_workspace_bytes, bytes);
            assert_eq!(scheduled.total_bytes().unwrap() - serial.total_bytes().unwrap(), bytes);
            assert!(host.requirements_with_schedule(32, source, judge, semantic, planning, input,
                &encoding, Some(Int4PrefillLimits { max_extra_scratch_bytes: bytes - 1, ..prefill })).is_err());
        }
    }
    for rows in [0, 65, usize::MAX] {
        assert!(host.requirements_with_schedule(32, source, judge, semantic, planning, input, &encoding,
            Some(Int4PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: u64::MAX })).is_err());
    }
}

#[test]
fn all_statement_plans_and_results_coexist_even_with_a_fixed_aggregate_prompt_budget() {
    let (host, source, judge, mut semantic, planning, input) = fixture();
    semantic.max_statements = 1;
    let one = host.requirements(32, source, judge, semantic, planning, input).unwrap();
    semantic.max_statements = 4;
    let four = host.requirements(32, source, judge, semantic, planning, input).unwrap();
    assert_eq!(one.native, four.native);
    assert_eq!(one.native_workspace_bytes, four.native_workspace_bytes);
    assert_eq!(one.output_bytes, four.output_bytes);
    assert!(four.preparation_bytes - one.preparation_bytes >=
        3 * (input.source_bytes as u64 + 4 * judge.max_output_bytes));
    assert!(four.total_bytes().unwrap() > one.total_bytes().unwrap());
}

#[test]
fn compact_source_and_all_statement_reviews_admit_exactly_one_encoder_workspace() {
    let (host, source, judge, mut semantic, planning, input) = fixture();
    let limits = SafeBpeLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 };
    let encoding = UntrustedEncoding::SafeBpeV1(limits);
    for count in [1, 4] {
        semantic.max_statements = count;
        let byte = host.requirements(32, source, judge, semantic, planning, input).unwrap();
        assert_eq!(byte, host.requirements_with_encoding(32, source, judge, semantic, planning,
            input, &UntrustedEncoding::ByteFallback).unwrap());
        let compact = host.requirements_with_encoding(32, source, judge, semantic, planning, input, &encoding).unwrap();
        assert_eq!(compact.native, byte.native); assert_eq!(compact.native_workspace_bytes, byte.native_workspace_bytes);
        assert_eq!(compact.output_bytes, byte.output_bytes);
        assert_eq!(compact.preparation_bytes - byte.preparation_bytes, limits.requirements().unwrap().workspace_bytes);
        assert_eq!(compact.total_bytes().unwrap() - byte.total_bytes().unwrap(), limits.requirements().unwrap().workspace_bytes);
    }
    for axis in 0..4 {
        for oversized in [false, true] {
            let mut invalid = limits;
            match axis {
                0 => invalid.max_input_bytes = if oversized { SafeBpeLimits::MAX_INPUT_BYTES + 1 } else { 0 },
                1 => invalid.max_output_tokens = if oversized { SafeBpeLimits::MAX_OUTPUT_TOKENS + 1 } else { 0 },
                2 => invalid.max_pair_checks = if oversized { SafeBpeLimits::MAX_PAIR_CHECKS + 1 } else { 0 },
                _ => invalid.max_pair_bytes = if oversized { SafeBpeLimits::MAX_PAIR_BYTES + 1 } else { 0 },
            }
            assert!(host.requirements_with_encoding(32, source, judge, semantic, planning, input,
                &UntrustedEncoding::SafeBpeV1(invalid)).is_err(), "axis {axis}, oversized {oversized}");
        }
    }
}

#[test]
fn compact_completion_keeps_the_original_policy_and_never_drops_source_work() {
    let limits = SafeBpeLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 };
    let policy = UntrustedEncoding::SafeBpeV1(limits);
    let encoder = SourceDocumentEncoder::pinned(pinned_controls::pinned().unwrap().template_controls()).unwrap()
        .with_document_encoding(policy.clone()).unwrap();
    let original = encoder.encode_with_context_and_control("Alice stayed in 上海.", &["Where?", "passage-id"], 4096, 4096,
        &mut || None)
        .unwrap().input_encoding_work().unwrap();
    let later = encoder.encode_with_control("Alice stayed in 上海.", 4096, 4096, &mut || None)
        .unwrap().input_encoding_work().unwrap();
    let report = Int4SemanticEncoding { policy: policy.clone(), work: original.checked_add(later).unwrap() };
    check_encoding_completion(Some(&report), &policy, Some(original)).unwrap();
    let no_check = Int4SemanticEncoding { policy: policy.clone(), work: original };
    check_encoding_completion(Some(&no_check), &policy, Some(original)).unwrap();
    check_encoding_completion(None, &UntrustedEncoding::ByteFallback, None).unwrap();
    assert!(check_encoding_completion(None, &policy, Some(original)).is_err());
    assert!(check_encoding_completion(Some(&report), &policy, None).is_err());
    assert!(check_encoding_completion(Some(&report), &UntrustedEncoding::ByteFallback, None).is_err());
    let dropped = Int4SemanticEncoding { policy: policy.clone(), work: later };
    assert!(check_encoding_completion(Some(&dropped), &policy, Some(original)).is_err());
    for axis in 0..4 {
        let mut changed = limits;
        match axis { 0 => changed.max_input_bytes -= 1, 1 => changed.max_output_tokens -= 1,
            2 => changed.max_pair_checks -= 1, _ => changed.max_pair_bytes -= 1 }
        let changed = Int4SemanticEncoding { policy: UntrustedEncoding::SafeBpeV1(changed), work: report.work };
        assert!(check_encoding_completion(Some(&changed), &policy, Some(original)).is_err(), "policy axis {axis}");
        let mut exceeded = limits;
        match axis { 0 => exceeded.max_input_bytes = report.work.input_bytes() - 1,
            1 => exceeded.max_output_tokens = report.work.output_tokens() - 1,
            2 => exceeded.max_pair_checks = report.work.pair_checks() - 1,
            _ => exceeded.max_pair_bytes = report.work.pair_bytes() - 1 }
        let exceeded_policy = UntrustedEncoding::SafeBpeV1(exceeded);
        let exceeded = Int4SemanticEncoding { policy: exceeded_policy.clone(), work: report.work };
        assert!(check_encoding_completion(Some(&exceeded), &exceeded_policy, Some(original)).is_err(), "budget axis {axis}");
    }
}

#[test]
fn complete_evidence_question_and_passage_layout_are_priced_independently_of_output() {
    let (host, source, judge, semantic, planning, input) = fixture();
    let document = host.requirements(32, source, judge, semantic, planning, input).unwrap();
    let passages = SourceSemanticInputFacts { question_bytes: 32, passage_count: 2, ..input };
    let answer = host.requirements(32, source, judge, semantic, planning, passages).unwrap();
    assert_eq!(document.native, answer.native);
    assert_eq!(document.output_bytes, answer.output_bytes);
    assert!(answer.preparation_bytes > document.preparation_bytes);
    let more_evidence = host.requirements(32, source, judge, semantic, planning,
        SourceSemanticInputFacts { source_bytes: 16_384, ..passages }).unwrap();
    assert_eq!(answer.output_bytes, more_evidence.output_bytes);
    assert!(more_evidence.preparation_bytes - answer.preparation_bytes >=
        semantic.max_statements as u64 * (16_384 - 1024));
    let mut wider_judge = judge; wider_judge.max_output_bytes *= 2;
    let mut wider_plans = planning; wider_plans.max_output_bytes *= 2;
    let more_results = host.requirements(32, source, wider_judge, semantic, wider_plans, passages).unwrap();
    assert_eq!(answer.output_bytes, more_results.output_bytes);
    assert!(more_results.preparation_bytes > answer.preparation_bytes);
}

#[test]
fn original_source_and_combined_output_limits_are_independent_simultaneous_charges() {
    let (host, source, judge, semantic, planning, input) = fixture();
    let required = host.requirements(32, source, judge, semantic, planning, input).unwrap();
    assert!(required.preparation_bytes > host.preparation_reserve_bytes);
    assert!(required.output_bytes >= 4 * semantic.max_output_bytes);
    let total = required.total_bytes().unwrap();
    for part in [required.native.kv_bytes, required.native_workspace_bytes,
        required.preparation_bytes, required.output_bytes] { assert!(total > part); }
    for stage in 0..2 {
        let (mut source, mut judge) = (source, judge);
        if stage == 0 { source.max_output_bytes = semantic.max_output_bytes + 1; }
        else { judge.max_output_bytes = semantic.max_output_bytes + 1; }
        assert!(host.requirements(32, source, judge, semantic, planning, input).is_err());
    }
    assert!(Int4SourceSemanticHostRequirements { preparation_bytes: u64::MAX, ..required }.total_bytes().is_err());
}

#[test]
fn malformed_evidence_size_facts_and_each_missing_control_refuse_before_execution() {
    for axis in 0..23 {
        let (mut host, source, judge, mut semantic, mut planning, mut input) = fixture();
        match axis {
            0 => host.preparation_reserve_bytes = 0,
            1 => host.native.allocator_reserve_bytes = 0,
            2 => host.max_mask_node_visits = 0,
            3 => host.masks.max_trie_node_visits = 0,
            4 => host.masks.checkpoint_interval_nodes = 0,
            5 => semantic.max_statements = 0,
            6 => semantic.max_total_prompt_tokens = 0,
            7 => planning.max_total_prompt_tokens = 0,
            8 => planning.max_total_candidate_tokens = 0,
            9 => planning.max_total_projected_logits = 0,
            10 => planning.max_output_bytes = 0,
            11 => planning.per_head.max_candidates = 0,
            12 => planning.per_head.max_total_tokens = 0,
            13 => planning.per_head.max_nodes = 0,
            14 => planning.per_head.max_depth = 0,
            15 => planning.per_head.max_candidate_id_bytes = 0,
            16 => planning.per_head.max_projected_logits = 0,
            17 => input.source_bytes = 0,
            18 => input.source_bytes = semantic.max_source_bytes + 1,
            19 => { input.question_bytes = semantic.max_claim_bytes + 1; input.passage_count = 1; },
            20 => input.passage_count = 1,
            21 => input.question_bytes = 1,
            _ => { input.question_bytes = 1; input.passage_count = 1025; },
        }
        assert!(host.requirements(32, source, judge, semantic, planning, input).is_err(), "axis {axis}");
    }
}

#[test]
fn retained_plan_arithmetic_and_reservation_addition_cannot_wrap() {
    let (host, source, judge, semantic, planning, input) = fixture();
    let mut impossible = host; impossible.preparation_reserve_bytes = u64::MAX;
    assert!(impossible.requirements(32, source, judge, semantic, planning, input).is_err());
    let mut impossible = host; impossible.native.allocator_reserve_bytes = u64::MAX;
    assert!(impossible.requirements(32, source, judge, semantic, planning, input).is_err());
    if usize::BITS >= 64 {
        let mut oversized = planning; oversized.max_total_candidate_tokens = usize::MAX;
        assert!(host.requirements(32, source, judge, semantic, oversized, input).is_err());
        let mut oversized = planning; oversized.per_head.max_candidate_id_bytes = usize::MAX;
        assert!(host.requirements(32, source, judge, semantic, oversized, input).is_err());
    }
}

#[test]
fn cancellation_is_typed_and_private_cause_details_are_not_displayed() {
    let cause = crate::native_engine::decode::DecodeCancellationKind::Deadline;
    let error = Int4HostError::SourceSemantic(Int4SourceSemanticError::Cancelled(cause));
    assert_eq!(error.to_string(), format!("{error:?}"));
    assert_eq!(error.to_string(), "INT4 summary or answer second-reader execution or finalization refused");
    assert!(error.source().is_some());
    let Int4HostError::SourceSemantic(inner) = error else { panic!("wrong cause"); };
    assert_eq!(inner.cancellation(), Some(cause));
}

#[test]
fn sealed_preparation_vocabulary_and_combined_output_can_cross_one_owned_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Input>(); send::<PreparedInt4SourceSemantic>(); send::<Int4SourceSemanticRun>();
    send::<Arc<SourceTeamOwners<Input>>>();
    send::<Arc<ExtractionVocabulary>>();
    send::<HostedInt4TeamResult<Int4SourceSemanticRun>>();
    let _entry = NlpEngine::execute_int4_semantic_source;
    let _team_entry = NlpEngine::execute_int4_semantic_source_with_threads;
    let _prefill_entry = NlpEngine::execute_int4_semantic_source_layer_major;
    let _prefill_team_entry = NlpEngine::execute_int4_semantic_source_layer_major_with_threads;
}

#[test]
#[ignore = "controller-only fresh process resource host; pure request ownership fixture, no inference"]
fn source_team_retains_input_and_all_charges_across_callback_outcomes_until_handoff() {
    use std::{panic::{catch_unwind, AssertUnwindSafe}, sync::atomic::{AtomicU64, AtomicUsize, Ordering}};
    use crate::native_engine::decode::DecodeCancellationKind;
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
    for mode in 0..4 {
        let drops = Arc::new(AtomicUsize::new(0));
        let charged_at_drop = Arc::new(AtomicU64::new(0));
        let lease = host.resources().acquire_lease();
        let preparation = Pending::reserve(&lease, MemoryClass::JobBuffers, 4096).unwrap().commit().unwrap();
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, 1024).unwrap().commit().unwrap();
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, 2048).unwrap().commit().unwrap();
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, 8192).unwrap().commit().unwrap();
        let owners = Arc::new(SourceTeamOwners {
            input: Mutex::new(InputProbe { resources: Arc::clone(host.resources()),
                drops: Arc::clone(&drops), charged_at_drop: Arc::clone(&charged_at_drop) }),
            output: Mutex::new(Some(output)), _preparation: preparation, _kv: kv,
            _scratch: scratch, _lease: lease,
        });
        let running = Arc::clone(&owners);
        let callback = move || -> Result<(), HostedError> {
            let _input = running.input.lock().unwrap();
            if mode == 1 { return Err(task_error(Int4SourceSemanticError::Cancelled(DecodeCancellationKind::Deadline))); }
            if mode == 2 { panic!("injected source callback panic before drain"); }
            Ok(())
        };
        if mode == 0 { drop(callback); }
        else {
            let outcome = catch_unwind(AssertUnwindSafe(callback));
            if mode == 1 { assert!(matches!(outcome, Ok(Err(HostedError::Int4(Int4HostError::SourceSemantic(
                Int4SourceSemanticError::Cancelled(DecodeCancellationKind::Deadline))))))); }
            else { assert_eq!(outcome.is_err(), mode == 2); }
        }
        // Model dispatch callback discard, cancellation, panic and success
        // before physical handoff. The outer owner keeps actual input plus
        // preparation, native KV/scratch and output reservations live.
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(host.resources().memory_snapshot().committed_bytes, baseline + 15_360);
        let output = if mode == 3 {
            let output = owners.finish(7_u32).unwrap();
            assert!(matches!(owners.finish(8_u32), Err(HostedError::CompletionMissing)));
            Some(output)
        } else { None };
        // Input dies under its preparation charge after the modeled join;
        // only successful publication keeps its output guard beyond return.
        drop(owners);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(charged_at_drop.load(Ordering::SeqCst), baseline + 15_360);
        assert_eq!(host.resources().memory_snapshot().committed_bytes,
            baseline + if mode == 3 { 1024 } else { 0 });
        if let Some(output) = &output { assert_eq!(*output.result(), 7); }
        drop(output);
        let drained = host.resources().memory_snapshot();
        assert_eq!(drained.committed_bytes, baseline);
        assert_eq!(drained.reserved_bytes, 0);
        assert_eq!(drained.recorded_leaks, 0);
    }
}
