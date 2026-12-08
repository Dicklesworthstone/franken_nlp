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

fn declared_bounds() -> Int8StructuredCohortBounds {
    let row = Int8Work::for_sequence(0, limits().native.context_tokens, 30).unwrap();
    Int8StructuredCohortBounds { max_documents: 3, context_tokens: limits().native.context_tokens,
        preparation_reserve_bytes: limits().preparation_reserve_bytes,
        max_model_work: row.checked_add(row).unwrap().checked_add(row).unwrap(),
        max_output_tokens_per_document: 16, max_output_bytes: 40000,
        allocator_reserve_bytes: limits().native.allocator_reserve_bytes }
}

#[test]
fn declared_complete_quote_keeps_one_work_allowance_and_separate_worker_storage() {
    let bounds = declared_bounds();
    let coordinator = bounds.requirements(None).unwrap();
    assert_eq!(coordinator.documents, 3);
    assert_eq!(coordinator.work, bounds.max_model_work);
    assert_eq!(coordinator.output_tokens, 48);
    assert_eq!(coordinator.native.kv_bytes,
        3 * Int8MemoryRequirement::for_context(bounds.context_tokens).unwrap().kv_bytes);
    assert_eq!(coordinator.output_bytes, 4 * bounds.max_output_bytes + 48 * 8 + 4096);
    assert_eq!(coordinator.team_workspace_bytes, 0);
    for width in [2, 4, 64] {
        let team = bounds.requirements(Some(width)).unwrap();
        assert_eq!(team.native, coordinator.native);
        assert_eq!(team.work, coordinator.work);
        assert_eq!(team.input_bytes, coordinator.input_bytes);
        assert_eq!(team.native_workspace_bytes, coordinator.native_workspace_bytes);
        assert_eq!(team.output_bytes, coordinator.output_bytes);
        assert_eq!(team.team_workspace_bytes,
            dispatch::int8_prefill_team_workspace_bytes(width, 3).unwrap());
        assert_eq!(team.total_bytes().unwrap(),
            coordinator.total_bytes().unwrap() + team.team_workspace_bytes);
    }
}

#[test]
fn invalid_declared_bounds_and_each_zero_work_axis_refuse_without_native_storage() {
    for axis in 0..14 {
        let mut bounds = declared_bounds();
        match axis {
            0 => bounds.max_documents = 0,
            1 => bounds.max_documents = MAX_BATCH_ROWS + 1,
            2 => bounds.context_tokens = 0,
            3 => bounds.context_tokens = crate::native_engine::rope::DEFAULT_ADMITTED_CONTEXT_CAP + 1,
            4 => bounds.preparation_reserve_bytes = 0,
            5 => bounds.max_output_tokens_per_document = 0,
            6 => bounds.max_output_tokens_per_document = bounds.context_tokens as u64 + 1,
            7 => bounds.max_output_bytes = 0,
            8 => bounds.allocator_reserve_bytes = 0,
            9 => bounds.max_model_work.forward_positions = 0,
            10 => bounds.max_model_work.projected_logits = 0,
            11 => bounds.max_model_work.attention_pairs = 0,
            12 => bounds.max_model_work.projections.dot_products = 0,
            _ => bounds.max_model_work.projections.multiply_accumulates = 0,
        }
        assert!(bounds.requirements(None).is_err());
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(declared_bounds().requirements(Some(width)).is_err());
    }
}

#[test]
fn declared_quote_dominates_ragged_actual_geometry_and_both_retained_plan_types() {
    let bounds = declared_bounds();
    let pricing = price([Ok(quote(17, 8000)), Ok(quote(8, 10000))].into_iter(),
        2, limits(), bounds.max_output_bytes).unwrap();
    let native = Int8MemoryRequirement::for_cohort(&pricing.contexts).unwrap();
    // The prepared vector retains its declared capacity even when EOF arrives
    // with fewer documents. Both closed plan families use this same assembly.
    let inputs = [
        input_bytes::<Int8ExtractPlan>(bounds.preparation_reserve_bytes, bounds.max_documents, 2).unwrap(),
        input_bytes::<PreparedInt8SourceTask>(bounds.preparation_reserve_bytes, bounds.max_documents, 2).unwrap(),
    ];
    for width in [None, Some(2), Some(7)] {
        let declared = bounds.requirements(width).unwrap();
        for input in inputs {
            let actual = cohort_requirements(pricing.facts(), native, input,
                bounds.allocator_reserve_bytes, bounds.max_output_bytes, bounds.max_model_work, width).unwrap();
            assert_eq!(actual.documents, 2);
            assert_eq!(actual.work, pricing.work);
            assert_eq!(actual.output_tokens, 6);
            assert!(actual.input_bytes <= declared.input_bytes);
            assert!(actual.native.kv_bytes < declared.native.kv_bytes);
            assert!(actual.native.rope_bytes <= declared.native.rope_bytes);
            assert!(actual.native.scratch_payload_bound <= declared.native.scratch_payload_bound);
            assert!(actual.native_workspace_bytes < declared.native_workspace_bytes);
            assert!(actual.team_workspace_bytes <= declared.team_workspace_bytes);
            assert!(actual.output_bytes < declared.output_bytes);
            assert_eq!(declared.output_bytes - actual.output_bytes, (48 - 6) * 8);
            assert!(actual.total_bytes().unwrap() < declared.total_bytes().unwrap());
        }
    }
}

#[test]
fn each_actual_work_axis_is_bounded_once_for_the_entire_population() {
    let bounds = declared_bounds();
    let pricing = price([Ok(quote(17, 8000)), Ok(quote(8, 10000))].into_iter(),
        2, limits(), bounds.max_output_bytes).unwrap();
    let native = Int8MemoryRequirement::for_cohort(&pricing.contexts).unwrap();
    let input = input_bytes::<Int8ExtractPlan>(4096, 2, 2).unwrap();
    for axis in 0..5 {
        let mut short = pricing.work;
        match axis {
            0 => short.forward_positions -= 1,
            1 => short.projected_logits -= 1,
            2 => short.attention_pairs -= 1,
            3 => short.projections.dot_products -= 1,
            _ => short.projections.multiply_accumulates -= 1,
        }
        assert!(cohort_requirements(pricing.facts(), native, input,
            bounds.allocator_reserve_bytes, bounds.max_output_bytes, short, None).is_err());
    }
    assert!(cohort_requirements(pricing.facts(), native, input,
        bounds.allocator_reserve_bytes, bounds.max_output_bytes, quote(17, 8000).work, None).is_err());
    let exact = cohort_requirements(pricing.facts(), native, input,
        bounds.allocator_reserve_bytes, bounds.max_output_bytes, pricing.work, None).unwrap();
    assert_eq!(exact.work, pricing.work);
}

#[test]
fn output_tokens_charge_cursor_and_guarded_result_storage_without_changing_work() {
    let small = declared_bounds();
    let mut large = small;
    large.max_output_tokens_per_document += 1;
    let a = small.requirements(None).unwrap();
    let b = large.requirements(None).unwrap();
    assert_eq!(a.native, b.native);
    assert_eq!(a.work, b.work);
    assert_eq!(a.input_bytes, b.input_bytes);
    assert_eq!(b.output_tokens - a.output_tokens, small.max_documents as u64);
    assert_eq!(b.native_workspace_bytes - a.native_workspace_bytes, 64 * small.max_documents as u64);
    assert_eq!(b.output_bytes - a.output_bytes, 8 * small.max_documents as u64);
}

#[test]
fn public_complete_quote_and_aggregate_totals_never_wrap() {
    for axis in 0..3 {
        let mut bounds = declared_bounds();
        match axis {
            0 => bounds.preparation_reserve_bytes = u64::MAX,
            1 => bounds.max_output_bytes = u64::MAX,
            _ => bounds.allocator_reserve_bytes = u64::MAX,
        }
        assert!(bounds.requirements(None).is_err());
    }
    let valid = declared_bounds().requirements(None).unwrap();
    for axis in 0..5 {
        let mut changed = valid;
        match axis {
            0 => changed.native.kv_bytes = u64::MAX,
            1 => changed.input_bytes = u64::MAX,
            2 => changed.native_workspace_bytes = u64::MAX,
            3 => changed.team_workspace_bytes = u64::MAX,
            _ => changed.output_bytes = u64::MAX,
        }
        assert!(changed.total_bytes().is_err());
    }
}

#[test]
fn both_prepared_quote_entrypoints_and_declared_types_are_reexported() {
    fn send<T: Send + Sync + 'static>() {}
    send::<crate::hosted::Int8StructuredCohortBounds>();
    send::<crate::hosted::Int8StructuredCohortRequirements>();
    let _extract = crate::hosted::int8_extract_cohort_requirements;
    let _source = crate::hosted::int8_source_cohort_requirements;
    let _declared = crate::hosted::Int8StructuredCohortBounds::requirements;
}
