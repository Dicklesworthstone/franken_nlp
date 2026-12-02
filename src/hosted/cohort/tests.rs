use super::*;
use crate::tasks::chat::quantized::tests::{fixture, request};
fn limits() -> ChatCohortLimits {
    ChatCohortLimits { native: NativeLimits { context_tokens: crate::native_engine::rope::DEFAULT_ADMITTED_CONTEXT_CAP,
        allocator_reserve_bytes: 64 << 20, run: RunLimits { max_elapsed: Duration::from_secs(1),
            max_checkpoints: 10_000, cleanup_reserve_bytes: 4096 } }, max_sampler_bytes: 256 << 20,
        preparation_reserve_bytes: 256 << 20, max_result_bytes: 1 << 20 }
}
#[test]
fn admission_rejects_invalid_cohorts_and_delivery_overflow() {
    validate_limits(limits(), 1, u64::MAX).unwrap();
    validate_limits(limits(), 64, 1).unwrap();
    for (count, first) in [(0, 1), (65, 1), (1, 0), (2, u64::MAX)] {
        assert!(validate_limits(limits(), count, first).is_err());
    }
    for axis in 0..6 { let mut bad = limits();
        match axis { 0 => bad.max_sampler_bytes = 0, 1 => bad.preparation_reserve_bytes = 0,
            2 => bad.max_result_bytes = 0, 3 => bad.native.allocator_reserve_bytes = 0,
            4 => bad.native.context_tokens = 0, _ => bad.native.run.max_elapsed = Duration::ZERO }
        assert!(validate_limits(bad, 2, 1).is_err());
    }
}
#[test]
fn per_row_context_and_simultaneous_storage_are_derived_from_real_plans() {
    let (planner, eos) = fixture();
    let a = planner.plan_generate(&request(eos)).unwrap();
    let mut long = request(eos); long.item_id = "other".into(); long.prompt.push_str(&" longer".repeat(30));
    let b = planner.plan_generate(&long).unwrap();
    let expected = a.planned_work().checked_add(b.planned_work()).unwrap();
    let sampler = a.native_plan().sampler_bytes() + b.native_plan().sampler_bytes();
    let input = build_input(vec![a, b], limits()).unwrap();
    assert!(input.contexts[0] < input.contexts[1]); assert_eq!(input.work, expected); assert_eq!(input.sampler_bytes, sampler);
    assert_eq!(Int8MemoryRequirement::for_cohort(&input.contexts).unwrap().kv_bytes,
        expected.forward_positions * crate::native_engine::kv::KV_BYTES_PER_TOKEN as u64);
}
#[test]
fn one_rows_budget_cannot_cover_two_samplers_or_two_outputs() {
    let (planner, eos) = fixture();
    for axis in 0..3 {
        let a = planner.plan_generate(&request(eos)).unwrap(); let b = planner.plan_generate(&request(eos)).unwrap();
        let mut short = limits();
        match axis { 0 => short.max_sampler_bytes = a.native_plan().sampler_bytes(),
            1 => short.max_result_bytes = a.task_plan().ir().budget().max_output_bytes + 4096,
            _ => short.native.context_tokens = a.native_plan().prompt_tokens() - 1 }
        assert!(build_input(vec![a, b], short).is_err());
    }
}
#[test]
fn owned_cohort_types_can_cross_the_existing_runtime_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Input>(); send::<HostedOutput<Int8ChatCohortResult>>();
}
#[test]
fn packed_workspace_is_additional_and_cannot_borrow_another_reservation() {
    assert_eq!(packed_scratch(None).unwrap(), 0);
    for rows in [1, 3, 8, 64] {
        let bytes = Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
        let admitted = Int8PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: bytes };
        assert_eq!(packed_scratch(Some(admitted)).unwrap(), bytes);
        let short = Int8PrefillLimits { max_extra_scratch_bytes: bytes - 1, ..admitted };
        assert!(packed_scratch(Some(short)).is_err());
    }
}
#[test]
fn full_workspace_sum_prices_both_resident_and_packed_rails_with_checked_arithmetic() {
    let required = Int8MemoryRequirement::for_cohort(&[2, 7, 3]).unwrap();
    let extra = Int8PrefillLimits::required_extra_scratch_bytes(16).unwrap();
    let serial = workspace_bytes(required, 8192, 4096, 0).unwrap();
    assert_eq!(workspace_bytes(required, 8192, 4096, extra).unwrap(), serial + extra);
    assert!(workspace_bytes(required, 8192, 4096, u64::MAX).is_err());
    assert!(workspace_bytes(required, u64::MAX, 4096, extra).is_err());
}

#[test]
fn persistent_team_capacity_covers_both_live_documents_and_total_prompt_rows() {
    let packed = |rows| Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() };
    assert_eq!(team_rows(3, None).unwrap(), 3);
    assert_eq!(team_rows(8, Some(packed(3))).unwrap(), 8);
    assert_eq!(team_rows(3, Some(packed(8))).unwrap(), 8);
    assert_eq!(team_rows(64, Some(packed(64))).unwrap(), 64);
    for rows in [0, 65, usize::MAX] { assert!(team_rows(rows, None).is_err()); }
    let mut short = packed(8); short.max_extra_scratch_bytes -= 1;
    assert!(team_rows(3, Some(short)).is_err());
}

#[test]
fn worker_quote_adds_to_all_cohort_payloads_and_keeps_single_row_head_storage() {
    let required = Int8MemoryRequirement::for_cohort(&[2, 7, 3]).unwrap();
    let prefill = Int8PrefillLimits { max_batch_rows: 8,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(8).unwrap() };
    let extra = packed_scratch(Some(prefill)).unwrap();
    let rows = team_rows(3, Some(prefill)).unwrap();
    for width in [2, 3, 7, 64] {
        let child = dispatch::int8_prefill_team_workspace_bytes(width, rows).unwrap();
        let native = workspace_bytes(required, 8192, 4096, extra).unwrap();
        assert!(child > 0); assert_eq!(sum(&[native, child]).unwrap(), native + child);
        // Heads are executed one sequence at a time by this same team. The
        // established prompt-team quote is sufficient; it does not multiply
        // the full-vocabulary f32 child stripe by the document count.
        assert_eq!(child, crate::hosted::int8_chat_prefill_team_workspace_bytes(width, 8).unwrap());
    }
}

#[test]
fn cohort_engine_and_team_output_keep_the_existing_transport_auto_traits() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send + 'static>() {}
    send_sync::<Int8CohortEngine<'static>>();
    send::<TeamAdmission<Input>>();
    send::<HostedInt8TeamResult<Int8ChatCohortResult>>();
}
