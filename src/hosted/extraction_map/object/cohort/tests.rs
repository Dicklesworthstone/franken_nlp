//! Pure simultaneous-admission definitions; no native model or runtime is used.
use super::*;
use super::super::tests::config;

#[test]
fn native_cohort_quote_stays_additive_to_complete_map_both_schemas_and_exact_reconciliation() {
    let mut config = config();
    let compiler = CompileLimits::default();
    let schema = RootObjectSchema::workspace_bytes(compiler).unwrap();
    let reconcile = config.reconciliation.workspace_bytes().unwrap();
    let work = config.mapping.limits.mapping.max_model_work;
    let task = config.mapping.request.budget;
    let verification = config.mapping.limits.verification;
    for width in [1, 2, 7, 16] {
        config.mapping.limits.mapping.reduction.map_batch_chunks = width;
        let required = config.cohort_requirements().unwrap();
        assert_eq!(required, config.mapping.cohort_requirements().unwrap());
        for chunks in [width, 16] {
            assert_eq!(config.workspace_bytes(chunks, compiler).unwrap(),
                reduction_bytes(&config.mapping, chunks).unwrap() + schema + reconcile);
        }
        let output = config.mapping.limits.mapping.reduction.max_result_bytes as u64 + COHORT_ENVELOPE_BYTES;
        for workers in [2, 7, 64] {
            let team = dispatch::int8_prefill_team_workspace_bytes(workers, width).unwrap();
            let all = sum(&[required.native.kv_bytes, required.native.rope_bytes,
                required.native.scratch_payload_bound, required.workspace_bytes,
                config.workspace_bytes(16, compiler).unwrap(), output, team]).unwrap();
            assert!(all > required.native.kv_bytes + required.workspace_bytes + output);
        }
        assert_eq!(config.mapping.request.budget, task);
        assert_eq!(config.limits().mapping.mapping.max_model_work, work);
        assert_eq!(config.limits().mapping.verification, verification);
    }
}

#[test]
fn small_reconciled_json_does_not_discount_schema_or_native_cohort_storage() {
    let mut config = config();
    config.mapping.limits.mapping.reduction.map_batch_chunks = 2;
    let native = config.cohort_requirements().unwrap();
    config.reconciliation.max_input_bytes = 2;
    config.reconciliation.max_json_bytes = 2;
    config.reconciliation.max_result_bytes = 2;
    assert_eq!(config.cohort_requirements().unwrap(), native);
    let compiler = CompileLimits::default();
    let wider = CompileLimits { max_schema_bytes: compiler.max_schema_bytes * 2, ..compiler };
    let base = reduction_bytes(&config.mapping, 16).unwrap() + config.reconciliation.workspace_bytes().unwrap();
    assert_eq!(config.workspace_bytes(16, compiler).unwrap() - base,
        RootObjectSchema::workspace_bytes(compiler).unwrap());
    assert_eq!(config.workspace_bytes(16, wider).unwrap() - base,
        RootObjectSchema::workspace_bytes(wider).unwrap());
    assert!(config.workspace_bytes(16, wider).unwrap() > config.workspace_bytes(16, compiler).unwrap());
}

#[test]
fn object_native_declaration_rejects_every_underfunded_peak_axis_and_invalid_width() {
    let mut config = config(); config.mapping.limits.mapping.reduction.map_batch_chunks = 2;
    let required = config.cohort_requirements().unwrap();
    check_peak(required, required).unwrap();
    for axis in 0..5 {
        let mut ceiling = required;
        match axis { 0 => ceiling.native.kv_bytes -= 1, 1 => ceiling.native.rope_bytes -= 1,
            2 => ceiling.native.scratch_payload_bound -= 1, 3 => ceiling.workspace_bytes -= 1,
            _ => ceiling.max_result_bytes -= 1 }
        assert!(check_peak(required, ceiling).is_err(), "axis {axis}");
    }
    for width in [0, 17, 65, usize::MAX] {
        config.mapping.limits.mapping.reduction.map_batch_chunks = width;
        assert!(config.cohort_requirements().is_err());
    }
    config.mapping.limits.mapping.reduction.map_batch_chunks = 2;
    config.reconciliation.max_nodes = 0;
    assert!(config.cohort_requirements().is_err());
}

#[test]
fn source_schema_and_all_native_claim_owners_can_outlive_the_scoped_callback() {
    fn retained<T: Send + 'static>() {}
    retained::<ObjectCohortAdmission>();
    retained::<ObjectCohortClaims>();
    retained::<HostedOutput<Int8ObjectExtractionMapCohortRun>>();
}
