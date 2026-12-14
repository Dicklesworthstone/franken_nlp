//! Pure phase-peak arithmetic; no model execution or performance evidence.
use super::*;

fn requirement(contexts: &[usize]) -> Int8SourceMapCohortRequirement {
    Int8SourceMapCohortRequirement { native: Int8MemoryRequirement::for_cohort(contexts).unwrap(),
        workspace_bytes: 13_000, max_result_bytes: 8192 }
}
fn budget(required: Int8SourceMapCohortRequirement) -> Int8SourceMapCohortBudget {
    Int8SourceMapCohortBudget { context_limit: 8192, native_memory: Int8MemoryBudget {
        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
        max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}

#[test]
fn sequential_phases_admit_componentwise_maxima_without_summing_or_refunding() {
    let scalar = Int8MemoryRequirement::for_context(8192).unwrap();
    for contexts in [vec![64, 96], vec![8192; 4]] {
        let discovery = requirement(&contexts);
        let peak = discovery.with_synthesis_context(8192, scalar.kv_bytes).unwrap();
        assert_eq!(peak.native.kv_bytes, discovery.native.kv_bytes.max(scalar.kv_bytes));
        assert_eq!(peak.native.rope_bytes, discovery.native.rope_bytes.max(scalar.rope_bytes));
        assert_eq!(peak.native.scratch_payload_bound, discovery.native.scratch_payload_bound.max(scalar.scratch_payload_bound));
        assert_eq!(peak.workspace_bytes, discovery.workspace_bytes);
        assert_eq!(peak.max_result_bytes, discovery.max_result_bytes);
        peak.check(budget(peak)).unwrap();
        for axis in 0..5 {
            let mut denied = budget(peak);
            match axis { 0 => denied.native_memory.max_kv_bytes -= 1, 1 => denied.native_memory.max_rope_bytes -= 1,
                2 => denied.native_memory.max_scratch_payload_bytes -= 1, 3 => denied.max_workspace_bytes -= 1,
                _ => denied.max_result_bytes -= 1 }
            assert!(peak.check(denied).is_err(), "{axis}");
        }
    }
}

#[test]
fn scalar_context_must_fit_original_task_authority_before_any_discovery() {
    let discovery = requirement(&[64, 96]);
    let scalar = Int8MemoryRequirement::for_context(8192).unwrap();
    assert!(discovery.native.kv_bytes < scalar.kv_bytes);
    assert!(discovery.with_synthesis_context(8192, scalar.kv_bytes - 1).is_err());
    assert!(discovery.with_synthesis_context(0, u64::MAX).is_err());
    assert!(discovery.with_synthesis_context(usize::MAX, u64::MAX).is_err());
    let peak = discovery.with_synthesis_context(8192, scalar.kv_bytes).unwrap();
    assert!(peak.check(budget(discovery)).is_err());
}
