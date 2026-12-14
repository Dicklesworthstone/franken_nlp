//! Pinned plans and private scripted phase completions. These fixtures define
//! admission and evidence contracts, not native inference, quality or speed.
use super::*;
use super::super::tests as fixtures;
use crate::native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
    strict_int8::{Int8MemoryBudget, Int8MemoryRequirement}};
use crate::tasks::source_planning::quantized::long::cohort::tests::complete_summary;
use sha2::{Digest, Sha256};

fn mapping(width: usize) -> Int8SourceMapLimits {
    let mut mapping = fixtures::mapping(); mapping.reduction.map_batch_chunks = width;
    mapping.mask_visits_per_chunk = 1_000_000_000;
    mapping.max_mask_visits = mapping.mask_visits_per_chunk * (mapping.chunks.max_chunks as u64 + 1);
    mapping
}
fn prepare<'s>(planner: &SourceTaskPlanner, source: &'s str, mapping: Int8SourceMapLimits, rows: usize)
    -> Result<PreparedInt8SummarySynthesis<'s>, Int8SourceMapError> {
    let identity = fixtures::identity(planner);
    planner.plan_int8_summary_synthesis_selected_with_control(source, fixtures::request(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(), mapping,
        Int8JsonSparseLimits { max_rows_per_step: rows }, &mut binding::Continue)
}
fn native_budget(prepared: &PreparedInt8SummarySynthesis<'_>) -> Int8SourceMapCohortBudget {
    let required = prepared.cohort_requirements(8192).unwrap();
    Int8SourceMapCohortBudget { context_limit: 8192, native_memory: Int8MemoryBudget {
        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
        max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}
fn no_evidence(planner: &SourceTaskPlanner, source: &str, width: usize)
    -> (Int8SummarySynthesisPreflight, Int8SummarySynthesisCohortRun) {
    let prepared = prepare(planner, source, mapping(width), 8).unwrap();
    let expected = prepared.preflight_metadata();
    let mapped = complete_summary(&prepared.map, fixtures::request().map_options, planner.eos, true);
    let (_, tail) = prepared.into_parts();
    let run = tail.finish_cohorts(mapped, |_, _| panic!("empty evidence cannot allocate a continuation"),
        &mut binding::Continue).unwrap();
    (expected, run)
}

#[test]
fn selected_discovery_is_admitted_before_aggregate_work_and_preserves_dense_final_reserve() {
    let planner = fixtures::planner(); let source = "éAéAéAéAéAéA";
    let selected = prepare(&planner, source, mapping(2), 8).unwrap();
    assert!(selected.map.plans.iter().all(|plan| plan.selected_rows().is_some()));
    let expected = selected.preflight_metadata();
    let identity = fixtures::identity(&planner);
    let dense = planner.plan_int8_summary_synthesis_with_control(source, fixtures::request(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        mapping(2), &mut binding::Continue).unwrap();
    assert_eq!(expected.synthesis_reserved_work(), dense.preflight_metadata().synthesis_reserved_work());
    assert!(expected.discovery_work.projected_logits < dense.expected.discovery_work.projected_logits);
    let mut exact = mapping(2); exact.max_model_work = expected.reserved_model_work().unwrap();
    exact.max_mask_visits = expected.reserved_mask_visits().unwrap();
    prepare(&planner, source, exact, 8).unwrap();
    assert!(matches!(planner.plan_int8_summary_synthesis_with_control(source, fixtures::request(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        exact, &mut binding::Continue), Err(Int8SourceMapError::WorkLimit)));
    for axis in 0..6 {
        let mut denied = exact;
        match axis { 0 => denied.max_model_work.forward_positions -= 1, 1 => denied.max_model_work.projected_logits -= 1,
            2 => denied.max_model_work.attention_pairs -= 1, 3 => denied.max_model_work.projections.dot_products -= 1,
            4 => denied.max_model_work.projections.multiply_accumulates -= 1, _ => denied.max_mask_visits -= 1 }
        assert!(prepare(&planner, source, denied, 8).is_err(), "{axis}");
    }
}

#[test]
fn all_future_discovery_identities_and_full_scalar_memory_are_checked_before_weights() {
    let planner = fixtures::planner();
    let prepared = prepare(&planner, "éAéAéAéAéAéA", mapping(2), 8).unwrap();
    let mut admitted: Vec<_> = prepared.execution_identities().cloned().collect();
    let vocabulary = ExtractionVocabulary::pinned(&planner.controls).unwrap();
    let artifact = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "int8-fixture".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: format!("{:x}", Sha256::digest(b"summary-synthesis-pinned-planning-fixture")) };
    let budget = native_budget(&prepared);
    prepared.preflight_cohorts_with_control(&admitted, &planner, &artifact, &vocabulary, budget, &mut binding::Continue).unwrap();
    assert!(prepared.cohort_requirements(8191).is_err());
    let scalar = Int8MemoryRequirement::for_context(8192).unwrap();
    assert!(budget.native_memory.max_kv_bytes >= scalar.kv_bytes);
    for axis in 0..5 {
        let mut denied = budget;
        match axis { 0 => denied.native_memory.max_kv_bytes -= 1, 1 => denied.native_memory.max_rope_bytes -= 1,
            2 => denied.native_memory.max_scratch_payload_bytes -= 1, 3 => denied.max_workspace_bytes -= 1,
            _ => denied.max_result_bytes -= 1 }
        assert!(prepared.preflight_cohorts_with_control(&admitted, &planner, &artifact, &vocabulary,
            denied, &mut binding::Continue).is_err(), "{axis}");
    }
    admitted.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign final discovery");
    assert!(prepared.preflight_cohorts_with_control(&admitted, &planner, &artifact, &vocabulary,
        budget, &mut binding::Continue).is_err());
    let mut limited = prepare(&planner, "Alice", mapping(2), 8).unwrap();
    limited.budget.max_kv_bytes = scalar.kv_bytes - 1;
    assert!(limited.cohort_requirements(8192).is_err());
}

#[test]
fn no_evidence_retains_original_completion_and_discovery_only_receipt_without_a_second_engine() {
    let planner = fixtures::planner();
    let (expected, run) = no_evidence(&planner, "éAéAéAéAéAéA", 2);
    expected.verify_completed_cohorts(&run).unwrap();
    expected.verify_completed(&run.document).unwrap();
    assert_eq!(run.document.status, SummarySynthesisStatus::NoEvidenceCollected);
    assert!(run.document.synthesis_native.is_none());
    assert_eq!(run.document.synthesis_model_work, Int8Work::default());
    assert!(run.document.synthesis_reserved_work.forward_positions > 0);
    assert_eq!(run.discovery_cohorts.model_work, run.document.discovery.model_work);
    assert_eq!(run.discovery_cohorts.chunks, expected.chunk_count() as u64);
    assert_eq!(run.discovery_cohorts.cohorts, expected.chunk_count().div_ceil(2) as u64);
    let json = serde_json::to_string(&run).unwrap();
    for private in ["request_binding", "result_binding", "cohort_chunks"] { assert!(!json.contains(private)); }
}

#[test]
fn completed_wrapper_binds_original_selected_policy_source_width_and_every_visible_counter() {
    let planner = fixtures::planner(); let source = "éAéAéAéAéAéA";
    let (expected, _) = no_evidence(&planner, source, 2);
    for axis in 0..8 {
        let (_, mut run) = no_evidence(&planner, source, 2);
        match axis { 0 => run.discovery_cohorts.cohorts += 1, 1 => run.discovery_cohorts.chunks += 1,
            2 => run.discovery_cohorts.group_steps += 1, 3 => run.discovery_cohorts.planned_work.projected_logits += 1,
            4 => run.discovery_cohorts.model_work.forward_positions += 1, 5 => run.cohort_chunks += 1,
            6 => run.schema_version += 1, _ => run.document.verification_used.fields += 1 }
        assert!(expected.verify_completed_cohorts(&run).is_err(), "{axis}");
    }
    let (_, run) = no_evidence(&planner, source, 2);
    for (source, width, rows) in [("àAàAàAàAàAàA", 2, 8), (source, 3, 8), (source, 2, 9)] {
        assert!(prepare(&planner, source, mapping(width), rows).unwrap().preflight_metadata()
            .verify_completed_cohorts(&run).is_err());
    }
}

#[test]
fn every_continuation_cancellation_preserves_its_cause_over_a_later_deadline() {
    struct Stop(bool);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.0.then_some(DecodeCancellationKind::Deadline)
        }
    }
    let planner = fixtures::planner();
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let prepared = prepare(&planner, "éAéAéAéA", mapping(2), 8).unwrap();
        let mapped = complete_summary(&prepared.map, fixtures::request().map_options, planner.eos, false);
        let reserve = prepared.preflight_metadata().synthesis_reserved_work();
        let (_, tail) = prepared.into_parts();
        let error = tail.finish_cohorts(mapped, |plan, control: &mut Stop| {
            assert!(plan.selected_rows().is_none());
            assert!(within(plan.planned_work(), reserve));
            control.0 = true;
            Err(Int8SourceError::Cancelled(cause).into())
        }, &mut Stop(false)).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}

#[test]
fn collected_quotes_reach_one_dense_final_pass_while_its_work_stays_out_of_discovery_stats() {
    let planner = fixtures::planner();
    let prepared = prepare(&planner, "éAéAéAéA", mapping(2), 8).unwrap();
    let expected = prepared.preflight_metadata();
    let mapped = complete_summary(&prepared.map, fixtures::request().map_options, planner.eos, false);
    let discovery_work = mapped.cohorts.model_work;
    let (_, tail) = prepared.into_parts();
    let mut calls = 0;
    let run = tail.finish_cohorts(mapped, |plan, _| {
        calls += 1;
        assert!(plan.selected_rows().is_none());
        let work = constrained_int8::planned_work(plan.prompt_tokens(), 2).unwrap();
        let raw = SummaryResult { schema_version: 1, task_spec_version: SUMMARIZE_TASK_VERSION.to_owned(),
            numerics_profile: STRICT_INT8_PROFILE.to_owned(), citation_guarantee: CitationGuarantee::StructuralSourceMembership,
            semantic_support: SummarySemanticSupport::NotAssessed, score_space: ScoreSpace::NotComputed,
            bullets: Vec::new(), generated_token_ids: vec![1, planner.eos],
            forward_positions: work.forward_positions, projected_logits: work.projected_logits, mask_node_visit_charge: 20 };
        Ok(Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
            result: SourceTaskResult::Summarize(raw), model_work: work })
    }, &mut binding::Continue).unwrap();
    assert_eq!(calls, 1);
    assert!(run.document.evidence_segments > 0);
    assert_eq!(run.document.status, SummarySynthesisStatus::NoBulletsProduced);
    assert!(run.document.synthesis_model_work.forward_positions > 0);
    assert_eq!(run.discovery_cohorts.model_work, discovery_work);
    assert_eq!(run.document.model_work, add_work(discovery_work, run.document.synthesis_model_work).unwrap());
    expected.verify_completed_cohorts(&run).unwrap();
}
