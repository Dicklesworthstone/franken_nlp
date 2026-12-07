//! Model-free admission arithmetic, not runtime or neural-model evidence.
use super::*;
use crate::grammar::mask::MaskWorkLimits;
fn limits() -> SourceLimits {
    SourceLimits { native: NativeLimits { context_tokens: 64, allocator_reserve_bytes: 4096,
        run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 1000, cleanup_reserve_bytes: 4096 } },
        preparation_reserve_bytes: 4096, mask_limits: MaskWorkLimits::default(), max_mask_node_visits: 10000 }
}
fn quote(context: usize, output: u64) -> Quote {
    Quote { work: Int8Work::for_sequence(0, context, 6).unwrap(), output_bytes: output,
        output_tokens: 3, max_kv_bytes: Int8MemoryRequirement::for_context(context).unwrap().kv_bytes }
}
#[test]
fn every_admission_axis_is_required_before_native_allocation() {
    validate(limits(), 4096, 2).unwrap();
    for axis in 0..8 {
        let mut l = limits(); let mut cap = 4096; let mut count = 2;
        match axis { 0 => count = 0, 1 => count = MAX_BATCH_ROWS + 1, 2 => cap = 0,
            3 => l.preparation_reserve_bytes = 0, 4 => l.native.allocator_reserve_bytes = 0,
            5 => l.mask_limits.max_trie_node_visits = 0, 6 => l.mask_limits.checkpoint_interval_nodes = 0,
            _ => l.max_mask_node_visits = 0 }
        assert!(validate(l, cap, count).is_err());
    }
    assert!(require_selected(false).is_err()); require_selected(true).unwrap();
}
#[test]
fn aggregate_work_sums_independent_attention_triangles_and_retains_all_results() {
    let expected = quote(17, 8000).work.checked_add(quote(8, 10000).work).unwrap();
    let cap = 4096 + 2 + 8000 + 10000;
    let priced = price([Ok(quote(17, 8000)), Ok(quote(8, 10000))].into_iter(), 2, limits(), cap).unwrap();
    assert_eq!(priced.contexts, [17,8]); assert_eq!(priced.work, expected); assert_eq!(priced.output_tokens, 6);
    assert_ne!(priced.work.attention_pairs, Int8Work::for_sequence(0, 25, 12).unwrap().attention_pairs);
    assert!(price([Ok(quote(17, 8000)), Ok(quote(8, 10000))].into_iter(), 2, limits(), cap - 1).is_err());
}
#[test]
fn missing_extra_and_overflowing_row_prices_cannot_change_cohort_membership() {
    assert!(price([Ok(quote(4, 10))].into_iter(), 2, limits(), 10000).is_err());
    assert!(price([Ok(quote(4, 10)), Ok(quote(4, 10))].into_iter(), 1, limits(), 10000).is_err());
    assert!(price([Ok(quote(4, u64::MAX))].into_iter(), 1, limits(), u64::MAX).is_err());
}
#[test]
fn mask_limits_and_each_row_budget_are_not_aggregate_allowances_in_disguise() {
    assert_eq!(aggregate_masks(11, 3).unwrap(), 33);
    assert!(aggregate_masks(u64::MAX, 2).is_err()); assert!(aggregate_masks(0, 2).is_err());
    let q = quote(17, 1024); let b = row_budget(q.work, 17, limits()).unwrap();
    assert_eq!(b.native.max_forward_positions, 17);
    assert_eq!(b.native.max_projection_work, q.work.projections);
    assert_eq!(b.json.max_kv_bytes, q.max_kv_bytes);
    assert_eq!(b.json.max_projected_logits, 6);
    assert_eq!(b.json.max_total_mask_node_visits, limits().max_mask_node_visits);
}
#[test]
fn complete_resident_kv_capacity_must_fit_each_tasks_exact_authority() {
    let mut q = quote(17, 1024); q.max_kv_bytes -= 1;
    assert!(price([Ok(q)].into_iter(), 1, limits(), 10000).is_err());
    let mut l = limits(); l.native.context_tokens = 16;
    assert!(price([Ok(quote(17, 1024))].into_iter(), 1, l, 10000).is_err());
}
#[test]
fn both_closed_input_and_result_families_cross_the_owned_runtime_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Input<Int8ExtractPlan>>(); send::<Input<PreparedInt8SourceTask>>();
    send::<Int8ExtractCohortRun>(); send::<Int8SourceCohortRun>();
}

#[test]
fn actual_transferred_vector_capacity_is_charged_in_addition_to_opaque_preparation() {
    let mut plans = Vec::<[u64; 4]>::with_capacity(73);
    plans.resize(3, [0; 4]);
    let compact = input_bytes::<[u64; 4]>(4096, plans.len(), plans.len()).unwrap();
    let owned = input_bytes::<[u64; 4]>(4096, plans.capacity(), plans.len()).unwrap();
    assert_eq!(owned - compact, ((plans.capacity() - plans.len()) * std::mem::size_of::<[u64; 4]>()) as u64);
    assert!(compact > 4096 + 3 * std::mem::size_of::<[u64; 4]>() as u64);
    for (preparation, capacity, count) in [(0, 3, 3), (4096, 0, 0), (4096, 2, 3),
        (4096, 65, 65), (u64::MAX, 3, 3), (4096, usize::MAX, 3)] {
        assert!(input_bytes::<[u64; 4]>(preparation, capacity, count).is_err());
    }
}

#[test]
fn structured_cursor_results_and_masks_add_to_native_and_worker_storage() {
    let required = Int8MemoryRequirement::for_cohort(&[17, 8]).unwrap();
    let cap = 4096 + 2 + 8000 + 10000;
    let allocator = limits().native.allocator_reserve_bytes;
    let native = required.rope_bytes + required.scratch_payload_bound + allocator;
    let cursors = 6 * 64 + cap * 8 + 2 * 65536
        + crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE.div_ceil(8) as u64;
    let workspace = workspace_bytes(required, allocator, 2, 6, cap).unwrap();
    assert_eq!(workspace, native + cursors);
    for width in [2, 3, 7, 64] {
        let workers = dispatch::int8_prefill_team_workspace_bytes(width, 2).unwrap();
        let output = cap * 4 + 6 * 8 + 4096;
        let input = input_bytes::<u64>(4096, 9, 2).unwrap();
        assert_eq!(sum(&[input, required.kv_bytes, workspace, workers, output]).unwrap(),
            input + required.kv_bytes + native + cursors + workers + output);
        assert!(workers > 0);
    }
}

#[test]
fn structured_workspace_refuses_invalid_or_overflowing_whole_invocation_bounds() {
    let required = Int8MemoryRequirement::for_cohort(&[17, 8]).unwrap();
    let max_tokens = 2 * crate::native_engine::rope::DEFAULT_ADMITTED_CONTEXT_CAP as u64;
    workspace_bytes(required, 4096, 2, max_tokens, 1).unwrap();
    for (allocator, count, tokens, cap) in [(0, 2, 6, 1), (4096, 0, 6, 1),
        (4096, 65, 6, 1), (4096, 2, 0, 1), (4096, 2, max_tokens + 1, 1),
        (4096, 2, 6, 0), (4096, 2, 6, u64::MAX), (u64::MAX, 2, 6, 1)] {
        assert!(workspace_bytes(required, allocator, count, tokens, cap).is_err());
    }
}

#[test]
fn worker_row_capacity_tracks_the_whole_cohort_independently_of_team_width() {
    for width in [2, 3, 7, 64] {
        let one = dispatch::int8_prefill_team_workspace_bytes(width, 1).unwrap();
        let three = dispatch::int8_prefill_team_workspace_bytes(width, 3).unwrap();
        let full = dispatch::int8_prefill_team_workspace_bytes(width, MAX_BATCH_ROWS).unwrap();
        assert!(full > three && three > one);
        assert_eq!(three, crate::hosted::int8_chat_prefill_team_workspace_bytes(width, 3).unwrap());
        for rows in [0, MAX_BATCH_ROWS + 1, usize::MAX] {
            assert!(dispatch::int8_prefill_team_workspace_bytes(width, rows).is_err());
        }
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(dispatch::int8_prefill_team_workspace_bytes(width, 3).is_err());
    }
}

#[test]
fn a_later_rows_invalid_output_or_kv_authority_rejects_the_complete_admission() {
    for axis in 0..5 {
        let first = quote(17, 8000);
        let mut last = quote(8, 10000);
        match axis {
            0 => last.output_tokens = 0,
            1 => last.output_tokens = 9,
            2 => last.output_bytes = 0,
            3 => last.max_kv_bytes -= 1,
            _ => last.output_bytes = u64::MAX,
        }
        assert!(price([Ok(first), Ok(last)].into_iter(), 2, limits(), u64::MAX).is_err());
    }
    assert!(price([Ok(quote(17, 8000)), Err(HostedError::ModelIdentity)].into_iter(),
        2, limits(), 30000).is_err());
}

#[test]
fn every_original_cancellation_cause_survives_structured_admission_checkpoints() {
    use crate::native_engine::decode::DecodeCancellationKind;
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert!(matches!(checkpoint(&mut Stop(cause)),
            Err(HostedError::Native(StrictInt8Error::Cancelled(original))) if original == cause));
    }
}

#[test]
fn both_complete_admission_owners_and_guarded_team_results_have_owned_lifetimes() {
    fn send<T: Send + 'static>() {}
    send::<Admission<Int8ExtractPlan>>();
    send::<Admission<PreparedInt8SourceTask>>();
    send::<HostedOutput<Int8ExtractCohortRun>>();
    send::<HostedOutput<Int8SourceCohortRun>>();
    send::<HostedInt8TeamResult<Int8ExtractCohortRun>>();
    send::<HostedInt8TeamResult<Int8SourceCohortRun>>();
    assert!(std::mem::needs_drop::<Admission<Int8ExtractPlan>>());
    assert!(std::mem::needs_drop::<Admission<PreparedInt8SourceTask>>());
    let _extract = NlpEngine::execute_int8_extract_cohort;
    let _source = NlpEngine::execute_int8_source_cohort;
    let _extract_team = NlpEngine::execute_int8_extract_cohort_with_threads;
    let _source_team = NlpEngine::execute_int8_source_cohort_with_threads;
}
