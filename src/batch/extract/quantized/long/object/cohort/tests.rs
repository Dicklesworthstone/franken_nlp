//! Real sealed selected plans and map/reconciliation with scripted native rows.
//! These are controller-run regression definitions, not model or parity evidence.
use super::*;
use super::super::tests::{args, source_args, planner, complementary, grounded_values,
    Continue, SOURCE, STRUCTURAL};
use crate::native_engine::{decode::DecodeCancellationKind, strict_int8::Int8MemoryBudget};
use crate::batch::extract::quantized::long::cohort::tests::scripted_map;

fn selected() -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: 32 } }
fn limits(width: usize) -> Int8ObjectExtractionMapLimits {
    let mut limits = super::super::tests::limits();
    limits.mapping.mapping.reduction.map_batch_chunks = width;
    limits.mapping.mapping.mask_visits_per_chunk = 1 << 32;
    limits.mapping.mapping.max_mask_visits = 1 << 40;
    limits
}
fn prepare<'s>(planner: &Int8ObjectExtractionPlanner, source: &'s str, request: &ExtractionBatchArgs,
    limits: Int8ObjectExtractionMapLimits) -> PreparedInt8ObjectExtractionMap<'s> {
    planner.plan_document_selected_with_control(source, request, limits, selected(), &mut Continue).unwrap()
}
fn budget(need: Int8ExtractionMapCohortRequirement) -> Int8ExtractionMapCohortBudget {
    Int8ExtractionMapCohortBudget { context_limit: 8192,
        native_memory: Int8MemoryBudget { max_kv_bytes: need.native.kv_bytes,
            max_rope_bytes: need.native.rope_bytes, max_scratch_payload_bytes: need.native.scratch_payload_bound },
        max_workspace_bytes: need.workspace_bytes, max_result_bytes: need.max_result_bytes }
}
fn run<C: DecodeStepControl>(prepared: PreparedInt8ObjectExtractionMap<'_>, request: &ExtractionBatchArgs,
    values: &[String], memory: Option<Int8ExtractionMapCohortBudget>, windows: &mut Vec<usize>, control: &mut C)
    -> Result<Int8ObjectExtractionMapCohortRun, Int8ObjectExtractionMapError> {
    let PreparedInt8ObjectExtractionMap { source, schema, mapped, limits, expected, .. } = prepared;
    let mut partial_request = request.clone();
    partial_request.schema = schema.partial_schema().to_owned();
    let partial = scripted_map(mapped, &partial_request, values, memory, windows, control)?;
    finish_cohorts(source, schema, limits, expected, partial, control)
}

#[test]
fn selected_object_planning_precedes_whole_document_full_head_refusal() {
    let planner = planner(); let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    let full = planner.plan_document_with_control(SOURCE, &request, limits(2), &mut Continue).unwrap();
    let selected = prepare(&planner, SOURCE, &request, limits(2));
    let expected = selected.preflight_metadata();
    assert_eq!(expected.selected_rows(), Some(self::selected()));
    assert!(expected.planned_work().projected_logits < full.preflight_metadata().planned_work().projected_logits);
    for (full, selected) in full.execution_identities().zip(selected.execution_identities()) {
        assert_eq!(full.prompt_digest, selected.prompt_digest);
        assert_eq!(full.schema_digest, selected.schema_digest);
        assert_ne!(full.decision_policy_digest, selected.decision_policy_digest);
    }
    assert!(full.cohort_requirements(8192).is_err());
    let mut exact = limits(2); exact.mapping.mapping.max_model_work = expected.planned_work();
    prepare(&planner, SOURCE, &request, exact);
    assert!(planner.plan_document_with_control(SOURCE, &request, exact, &mut Continue).is_err());
    assert!(planner.plan_document_selected_with_control(SOURCE, &request, limits(2),
        Int8JsonSparseLimits { max_rows_per_step: 0 }, &mut Continue).is_err());
    for axis in 0..6 {
        let mut short = exact;
        short.mapping.mapping.max_mask_visits = expected.reserved_mask_visits();
        match axis {
            0 => short.mapping.mapping.max_model_work.forward_positions -= 1,
            1 => short.mapping.mapping.max_model_work.projected_logits -= 1,
            2 => short.mapping.mapping.max_model_work.attention_pairs -= 1,
            3 => short.mapping.mapping.max_model_work.projections.dot_products -= 1,
            4 => short.mapping.mapping.max_model_work.projections.multiply_accumulates -= 1,
            _ => short.mapping.mapping.max_mask_visits -= 1,
        }
        assert!(planner.plan_document_selected_with_control(SOURCE, &request, short,
            self::selected(), &mut Continue).is_err(), "axis {axis}");
    }
}

#[test]
fn ragged_native_cohorts_reconcile_complementary_properties_and_exact_equal_decimals() {
    let planner = planner(); let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    let number = "12345678901234567890123456789012345678";
    for width in [1, 2, 4, 64] {
        let prepared = prepare(&planner, SOURCE, &request, limits(width));
        let expected = prepared.preflight_metadata(); let count = expected.chunk_count();
        assert_eq!(count, 3);
        let mut values = complementary(&prepared, number, "last");
        values[1] = r#"{"a":1.2345678901234567890123456789012345678e37}"#.to_owned();
        let mut windows = Vec::new();
        let result = run(prepared, &request, &values, None, &mut windows, &mut Continue).unwrap();
        expected.verify_completed_cohorts(&result).unwrap();
        assert_eq!(windows, (0..count).step_by(width).map(|start| width.min(count - start)).collect::<Vec<_>>());
        assert_eq!(result.cohorts.cohorts, count.div_ceil(width) as u64);
        assert_eq!(result.cohorts.chunks, count as u64);
        assert_eq!(result.document.object.json(), r#"{"a":1.2345678901234567890123456789012345678e37,"b":"last"}"#);
        assert_eq!(result.document.object.properties()[0].origins.iter().map(|o| o.chunk_id)
            .collect::<Vec<_>>(), [0, 1]);
        assert_eq!(result.document.object.properties()[1].origins[0].chunk_id, count - 1);
        assert_eq!(result.document.partial_map.mapped.root().value().chunks().map(|chunk|
            &chunk.native.result.output.json).collect::<Vec<_>>(), values.iter().collect::<Vec<_>>());
        assert_eq!(result.document.verification_used, result.document.partial_map.verification_used);
        let wire = serde_json::to_string(&result).unwrap();
        assert!(wire.contains(number));
        for hidden in ["completion_binding", "request_binding", "result_binding"] {
            assert!(!wire.contains(hidden));
        }
    }
}

#[test]
fn nested_objects_and_arrays_stay_atomic_and_late_conflicts_refuse_complete_documents() {
    let planner = planner();
    let request = args(r#"{"type":"object","additionalProperties":false,"required":["a","b"],"properties":{"a":{"type":"object","additionalProperties":false,"required":["x","y"],"properties":{"x":{"type":"integer"},"y":{"type":"integer"}}},"b":{"type":"array","items":{"type":"integer"},"maxItems":4}}}"#,
        ExtractionBatchGrounding::Structural);
    for conflict in [false, true] {
        let prepared = prepare(&planner, SOURCE, &request, limits(2));
        let count = prepared.preflight_metadata().chunk_count();
        let mut values = vec!["{}".to_owned(); count];
        values[0] = r#"{"a":{"x":1,"y":2},"b":[1,2]}"#.to_owned();
        values[count - 1] = if conflict { r#"{"b":[2,1]}"# } else { r#"{"b":[1,2]}"# }.to_owned();
        let mut windows = Vec::new();
        let result = run(prepared, &request, &values, None, &mut windows, &mut Continue);
        assert_eq!(windows.iter().sum::<usize>(), count);
        if conflict {
            assert!(matches!(result, Err(Int8ObjectExtractionMapError::Reconciliation(RootObjectError::Conflict))));
        } else {
            assert_eq!(result.unwrap().document.object.json(), r#"{"a":{"x":1,"y":2},"b":[1,2]}"#);
        }
    }
    let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    for conflict in [false, true] {
        let prepared = prepare(&planner, SOURCE, &request, limits(2));
        let count = prepared.preflight_metadata().chunk_count();
        let mut values = vec![r#"{"a":1}"#.to_owned(); count];
        if conflict { values[count - 1] = r#"{"a":2,"b":"last"}"#.to_owned(); }
        let mut windows = Vec::new();
        let error = run(prepared, &request, &values, None, &mut windows, &mut Continue).err().unwrap();
        assert_eq!(windows, [2, 1]);
        match error {
            Int8ObjectExtractionMapError::Reconciliation(actual) => assert_eq!(actual,
                if conflict { RootObjectError::Conflict } else { RootObjectError::MissingRequired }),
            _ => panic!("complete original-object reconciliation must own this refusal"),
        }
    }
}

#[test]
fn final_source_evidence_uses_original_unicode_coordinates_and_remaining_global_allowance() {
    let planner = planner(); let request = source_args();
    let prepared = prepare(&planner, SOURCE, &request, limits(2));
    let values = grounded_values(&prepared);
    let result = run(prepared, &request, &values, None, &mut Vec::new(), &mut Continue).unwrap();
    let fields = result.document.object.original_source_fields();
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].occurrence, SourceOccurrence::Ambiguous);
    assert_eq!(fields[0].spans.iter().map(|span|
        (span.byte_start, span.byte_end, span.scalar_start, span.scalar_end)).collect::<Vec<_>>(),
        [(0, 3, 0, 2), (3, 6, 2, 4), (12, 15, 10, 12), (15, 18, 12, 14)]);
    let used = result.document.verification_used;
    let mapped = result.document.partial_map.verification_used;
    let global = result.document.object.verification_used();
    assert_eq!(used.fields, mapped.fields + global.fields);
    assert_eq!(used.matches, mapped.matches + global.matches);
    assert_eq!(used.scan_steps, mapped.scan_steps + global.scan_steps);
    let mut exact = limits(2);
    exact.mapping.verification = GroundingBudget {
        max_fields: used.fields, max_matches: used.matches, max_scan_steps: used.scan_steps };
    let prepared = prepare(&planner, SOURCE, &request, exact); let values = grounded_values(&prepared);
    assert_eq!(run(prepared, &request, &values, None, &mut Vec::new(), &mut Continue).unwrap()
        .document.verification_used, used);
    for axis in 0..3 {
        let mut short = exact;
        match axis { 0 => short.mapping.verification.max_fields -= 1,
            1 => short.mapping.verification.max_matches -= 1,
            _ => short.mapping.verification.max_scan_steps -= 1 }
        let prepared = prepare(&planner, SOURCE, &request, short); let values = grounded_values(&prepared);
        let mut windows = Vec::new();
        let error = run(prepared, &request, &values, None, &mut windows, &mut Continue).err().unwrap();
        assert_eq!(windows, [2, 1]);
        assert!(matches!(error, Int8ObjectExtractionMapError::Reconciliation(RootObjectError::Limit | RootObjectError::Source)));
    }
}

#[test]
fn original_schema_source_selection_width_and_completed_object_remain_privately_bound() {
    let planner = planner(); let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    let prepared = prepare(&planner, SOURCE, &request, limits(2));
    let expected = prepared.preflight_metadata();
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    let values = complementary(&prepared, "1", "first");
    let mut first = run(prepared, &request, &values, None, &mut Vec::new(), &mut Continue).unwrap();
    let prepared = prepare(&planner, SOURCE, &request, limits(2));
    let values = complementary(&prepared, "2", "second");
    let mut second = run(prepared, &request, &values, None, &mut Vec::new(), &mut Continue).unwrap();
    std::mem::swap(&mut first.document, &mut second.document);
    assert!(expected.verify_completed_cohorts(&first).is_err());
    assert!(expected.verify_completed_cohorts(&second).is_err());
    std::mem::swap(&mut first.document, &mut second.document);
    expected.verify_completed_cohorts(&first).unwrap();
    let mut other_request = request.clone();
    other_request.schema = STRUCTURAL.replace(r#""required":["a","b"]"#, r#""required":["a"]"#);
    let other = prepare(&planner, SOURCE, &other_request, limits(2));
    assert_eq!(other.execution_identities().cloned().collect::<Vec<_>>(), ids);
    assert!(other.preflight_metadata().verify_completed_cohorts(&first).is_err());
    for (source, width) in [("éBéB      éBéB", 2), (SOURCE, 1), (SOURCE, 3)] {
        assert!(prepare(&planner, source, &request, limits(width)).preflight_metadata()
            .verify_completed_cohorts(&first).is_err());
    }
    let other = planner.plan_document_selected_with_control(SOURCE, &request, limits(2),
        Int8JsonSparseLimits { max_rows_per_step: 33 }, &mut Continue).unwrap();
    assert!(other.preflight_metadata().verify_completed_cohorts(&first).is_err());
    // Re-sealing edited public counters cannot make them disagree with the
    // original map's independently recomputed work and ordered row grouping.
    let original = first.cohorts;
    for axis in 0..5 {
        first.cohorts = original;
        match axis { 0 => first.cohorts.cohorts += 1, 1 => first.cohorts.chunks += 1,
            2 => first.cohorts.group_steps += 1, 3 => first.cohorts.planned_work.attention_pairs += 1,
            _ => first.cohorts.model_work.projections.multiply_accumulates += 1 }
        first.completion_binding = cohort_binding(&first,
            expected.max_result_bytes + COHORT_ENVELOPE_BYTES, &mut Continue).unwrap();
        assert!(expected.verify_completed_cohorts(&first).is_err(), "axis {axis}");
    }
}

#[test]
fn every_native_peak_axis_refuses_before_any_partial_object_window() {
    let planner = planner(); let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    for axis in 0..6 {
        let prepared = prepare(&planner, SOURCE, &request, limits(2));
        let values = complementary(&prepared, "1", "last");
        let mut memory = budget(prepared.cohort_requirements(8192).unwrap());
        match axis { 0 => memory.native_memory.max_kv_bytes -= 1,
            1 => memory.native_memory.max_rope_bytes -= 1,
            2 => memory.native_memory.max_scratch_payload_bytes -= 1,
            3 => memory.max_workspace_bytes -= 1, 4 => memory.max_result_bytes -= 1,
            _ => memory.context_limit = 1 }
        let mut windows = Vec::new();
        assert!(run(prepared, &request, &values, Some(memory), &mut windows, &mut Continue).is_err());
        assert!(windows.is_empty(), "axis {axis}");
    }
}

#[test]
fn compact_selected_object_reconstruction_and_cohorts_share_one_encoder_ledger() {
    use crate::tokenizer::untrusted::SafeBpeLimits;
    let planner = planner().with_map_document_encoding(UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
        max_input_bytes: 8192, max_output_tokens: 8192, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28,
    }), SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 30, max_pair_bytes: 1 << 34 }).unwrap();
    let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    let prepared = prepare(&planner, SOURCE, &request, limits(2));
    let expected = prepared.preflight_metadata();
    let first = planner.map_document_encoding_work().unwrap().unwrap();
    assert_eq!(prepared.input_encoding_work(), Some(first));
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    drop(prepared);
    let prepared = prepare(&planner, SOURCE, &request, limits(2));
    assert_eq!(expected, prepared.preflight_metadata());
    assert_eq!(ids, prepared.execution_identities().cloned().collect::<Vec<_>>());
    let doubled = planner.map_document_encoding_work().unwrap().unwrap();
    assert_eq!(doubled, first.checked_add(first).unwrap());
    let values = complementary(&prepared, "1", "last");
    let result = run(prepared, &request, &values, None, &mut Vec::new(), &mut Continue).unwrap();
    expected.verify_completed_cohorts(&result).unwrap();
    assert_eq!(planner.map_document_encoding_work().unwrap().unwrap(), doubled);
}

struct Control { calls: usize, stop: usize, cause: DecodeCancellationKind }
impl DecodeStepControl for Control {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.calls += 1; (self.calls == self.stop).then_some(self.cause)
    }
}
#[test]
fn all_terminal_causes_survive_complete_object_and_cohort_seal_verification() {
    let planner = planner(); let request = args(STRUCTURAL, ExtractionBatchGrounding::Structural);
    let prepared = prepare(&planner, SOURCE, &request, limits(2));
    let expected = prepared.preflight_metadata(); let values = complementary(&prepared, "1", "last");
    let result = run(prepared, &request, &values, None, &mut Vec::new(), &mut Continue).unwrap();
    let mut probe = Control { calls: 0, stop: usize::MAX, cause: DecodeCancellationKind::User };
    expected.verify_completed_cohorts_with_control(&result, &mut probe).unwrap();
    assert!(probe.calls > 4);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for stop in [1, probe.calls / 2, probe.calls] {
            let mut control = Control { calls: 0, stop, cause };
            let error = expected.verify_completed_cohorts_with_control(&result, &mut control).unwrap_err();
            assert_eq!(error.cancellation(), Some(cause));
        }
    }
}
