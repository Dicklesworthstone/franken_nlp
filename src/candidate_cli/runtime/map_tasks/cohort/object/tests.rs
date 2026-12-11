//! Actual pinned schema/window admission and wire contracts; no native model runs.
use super::*;
use super::super::tests::{facts, continuing, Control};
use crate::candidate_cli::map::tests::command;

const SOURCE: &str = "é\r\n上海 source <tool_call> and another complete paragraph\r\n";
struct Fixture {
    planner: Int8ObjectExtractionPlanner, request: ExtractionBatchArgs,
    mapping: Int8ObjectExtractionMapLimits, selected: Int8JsonSparseLimits,
    facts: ArtifactIdentity, vocabulary: Arc<ExtractionVocabulary>,
    native: Int8ExtractionMapCohortBudget,
}
fn fixture(compact: bool) -> Fixture {
    let mut flags = vec!["--schema", "s", "--reconcile-object", "--cohort-chunks", "3",
        "--max-selected-rows", "256", "--max-chunk-bytes", "16", "--max-new-tokens", "16"];
    if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
    let mut command = command("extract", &flags);
    command.host.memory_mib = 32768;
    let (_, limits) = command.validate().unwrap();
    let facts = facts();
    let mut base = compiler::planner(&facts, &command.host, limits, None).unwrap();
    if let Some(encoding) = command.encoding.limits(&command).unwrap() {
        base = base.with_map_document_encoding(encoding.policy(), encoding.complete).unwrap();
    }
    let request = schema::arguments(
        r#"{"type":"object","additionalProperties":false,"properties":{"a":{"type":"number"},"b":{"type":"integer"}},"required":["a","b"]}"#.to_owned(),
        false, command.host.task_budget(limits)).unwrap();
    let mapping = Int8ObjectExtractionMapLimits { mapping: command.extraction_mapping().unwrap(),
        reconciliation: command.extraction.object_limits(&command).unwrap().unwrap() };
    Fixture { planner: Int8ObjectExtractionPlanner::new(base).unwrap(), request, mapping,
        selected: command.cohort_selection().unwrap().unwrap(), facts, vocabulary: compiler::vocabulary().unwrap(),
        native: extraction_budget(command.host.context_tokens, command.cohort_requirements(limits).unwrap().unwrap()) }
}
impl Fixture {
    fn preflight(&self, control: &mut impl DecodeStepControl) -> Result<Int8ObjectExtractionMapPreflight, CandidateError> {
        preflight_object(SOURCE, &self.request, &self.planner, self.mapping, self.selected,
            &self.facts, &self.vocabulary, self.native, control)
    }
}

#[test]
fn object_cli_compiles_every_selected_window_before_complete_work_admission() {
    let mut fixture = fixture(false);
    let original = fixture.request.schema.clone();
    let expected = fixture.preflight(&mut continuing()).unwrap();
    assert!(expected.chunk_count() > 3);
    assert_eq!(expected.source_span().byte_end, SOURCE.len());
    assert_eq!(expected.source_span().scalar_end, SOURCE.chars().count());
    fixture.mapping.mapping.mapping.max_model_work = expected.planned_work();
    fixture.mapping.mapping.mapping.max_mask_visits = expected.reserved_mask_visits();
    let tight = fixture.preflight(&mut continuing()).unwrap();
    assert_eq!(tight.planned_work(), expected.planned_work());
    assert_eq!(tight.reserved_mask_visits(), expected.reserved_mask_visits());
    assert_eq!(tight.source_span(), expected.source_span());
    assert_eq!(tight.chunk_count(), expected.chunk_count());
    // Original ceilings are bound independently from the work actually used.
    assert_ne!(tight, expected);
    assert!(fixture.planner.plan_document_with_control(SOURCE, &fixture.request, fixture.mapping,
        &mut continuing()).is_err());
    for axis in 0..6 {
        let mut mapping = fixture.mapping;
        let work = &mut mapping.mapping.mapping.max_model_work;
        match axis {
            0 => work.forward_positions -= 1, 1 => work.projected_logits -= 1,
            2 => work.attention_pairs -= 1, 3 => work.projections.dot_products -= 1,
            4 => work.projections.multiply_accumulates -= 1,
            _ => mapping.mapping.mapping.max_mask_visits -= 1,
        }
        assert!(preflight_object(SOURCE, &fixture.request, &fixture.planner, mapping,
            fixture.selected, &fixture.facts, &fixture.vocabulary, fixture.native,
            &mut continuing()).is_err(), "{axis}");
    }
    assert_eq!(fixture.request.schema, original);
}

#[test]
fn object_cli_refuses_underfunded_native_windows_before_weight_materialization() {
    let fixture = fixture(false);
    let prepared = fixture.planner.plan_document_selected_with_control(SOURCE, &fixture.request,
        fixture.mapping, fixture.selected, &mut continuing()).unwrap();
    let required = prepared.cohort_requirements(fixture.native.context_limit).unwrap();
    let exact = extraction_budget(fixture.native.context_limit, required);
    for axis in 0..5 {
        let mut budget = exact;
        match axis {
            0 => budget.native_memory.max_kv_bytes -= 1,
            1 => budget.native_memory.max_rope_bytes -= 1,
            2 => budget.native_memory.max_scratch_payload_bytes -= 1,
            3 => budget.max_workspace_bytes -= 1,
            _ => budget.max_result_bytes -= 1,
        }
        assert!(preflight_object(SOURCE, &fixture.request, &fixture.planner, fixture.mapping,
            fixture.selected, &fixture.facts, &fixture.vocabulary, budget, &mut continuing()).is_err(), "{axis}");
    }
}

#[test]
fn original_required_properties_and_compact_ledger_survive_cohort_preflight() {
    let mut fixture = fixture(true);
    let first = fixture.preflight(&mut continuing()).unwrap();
    let spent = fixture.planner.map_document_encoding_work().unwrap().unwrap();
    let rebuilt = fixture.planner.plan_document_selected_with_control(SOURCE, &fixture.request,
        fixture.mapping, fixture.selected, &mut continuing()).unwrap();
    assert_eq!(rebuilt.preflight_metadata(), first);
    assert_eq!(fixture.planner.map_document_encoding_work().unwrap().unwrap(), spent.checked_add(spent).unwrap());
    drop(rebuilt);
    fixture.request.schema = fixture.request.schema.replace(r#"["a","b"]"#, r#"["a"]"#);
    let changed = fixture.preflight(&mut continuing()).unwrap();
    assert_eq!(changed.planned_work(), first.planned_work());
    assert_ne!(changed, first);
}

#[test]
fn object_cli_keeps_original_cancellation_at_first_and_last_window_checks() {
    let fixture = fixture(false);
    let mut complete = continuing();
    fixture.preflight(&mut complete).unwrap();
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for stop_at in [1, complete.calls] {
            let mut stop = Control { calls: 0, stop_at, cause };
            assert_eq!(fixture.preflight(&mut stop).unwrap_err().cancellation(), Some(cause));
        }
        let error = || Int8ObjectExtractionMapError::Reconciliation(
            crate::tasks::extract::object_reconcile::RootObjectError::Cancelled(cause));
        assert_eq!(object_completion_error(error()).cancellation(), Some(cause));
        assert_eq!(CandidateError::from(HostedError::Int8ObjectExtractionMap(error())).cancellation(), Some(cause));
    }
}

#[test]
fn object_cohort_wire_keeps_exact_json_and_explicit_reconciliation_policy() {
    let fixture = fixture(false);
    let native = r#" {"a":0.12345678901234567890123456789012345678} "#;
    let final_json = r#"{"a":0.12345678901234567890123456789012345678,"b":42}"#;
    // Wire-only fixture; it is never passed to native completion verification.
    let response = serde_json::json!({"output":{"document":{
        "partial_map":{"json":native},"object":{"json":final_json}},"cohorts":{"chunks":4}}});
    let response = super::super::super::extraction::object::wrap_response(response, fixture.mapping.reconciliation);
    let mut wire = Vec::new();
    publish_checked(&response, 65536, &mut wire, &|| Ok(())).unwrap();
    let decoded: serde_json::Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(decoded["output"]["document"]["partial_map"]["json"].as_str().unwrap().as_bytes(), native.as_bytes());
    assert_eq!(decoded["output"]["document"]["object"]["json"].as_str().unwrap().as_bytes(), final_json.as_bytes());
    assert_eq!(decoded["root_object"]["policy"], crate::tasks::extract::object_reconcile::ROOT_OBJECT_RECONCILIATION);
    assert_eq!(decoded["root_object"]["schema_derivation"], crate::tasks::extract::object_reconcile::ROOT_OBJECT_DERIVATION);
    assert_eq!(decoded["root_object"]["map_prompt"], crate::batch::extract::quantized::long::object::ROOT_OBJECT_MAP_PROMPT);
}
