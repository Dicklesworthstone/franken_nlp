//! Pinned preparation and private scripted native boundaries. These assertions
//! concern authority, geometry and phase semantics, not neural quality or speed.
use super::*;
use super::super::tests as fixtures;
use crate::native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
    strict_int8::{Int8MemoryBudget, Int8MemoryRequirement}};
use crate::tasks::source_planning::quantized::long::question::cohort::tests::complete_synthesis;
use sha2::{Digest, Sha256};

fn mapping(width: usize) -> Int8SourceMapLimits {
    let mut mapping = fixtures::limits(); mapping.reduction.map_batch_chunks = width;
    mapping.chunks.max_chunk_bytes = 6; mapping.chunks.max_chunk_tokens = 6;
    mapping.mask_visits_per_chunk = 1_000_000_000;
    mapping.max_mask_visits = mapping.mask_visits_per_chunk * (mapping.chunks.max_chunks as u64 + 1);
    mapping
}
fn prepare<'s>(planner: &SourceTaskPlanner, source: &'s str, request: &SourceQuestionSynthesis,
    mapping: Int8SourceMapLimits, rows: usize) -> Result<PreparedInt8QuestionSynthesis<'s>, Int8SourceMapError> {
    let identity = fixtures::identity(planner);
    planner.plan_int8_question_synthesis_selected_with_control(source, request, fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(), mapping,
        Int8JsonSparseLimits { max_rows_per_step: rows }, &mut binding::Continue)
}
fn native_budget(prepared: &PreparedInt8QuestionSynthesis<'_>) -> Int8SourceMapCohortBudget {
    let required = prepared.cohort_requirements(8192).unwrap();
    Int8SourceMapCohortBudget { context_limit: 8192, native_memory: Int8MemoryBudget {
        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
        max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}
fn no_evidence(planner: &SourceTaskPlanner, source: &str, width: usize)
    -> (Int8QuestionSynthesisPreflight, Int8QuestionSynthesisCohortRun) {
    let prepared = prepare(planner, source, &fixtures::request(), mapping(width), 8).unwrap();
    let expected = prepared.preflight_metadata();
    let mapped = complete_synthesis(&prepared.map, true);
    let (_, continuation) = prepared.into_phases();
    let run = continuation.finish_cohorts(mapped, &mut binding::Continue,
        |_, _| panic!("all abstentions cannot allocate a continuation")).unwrap();
    (expected, run)
}

#[test]
fn selected_discovery_keeps_dense_final_authority_and_all_six_exact_work_boundaries() {
    let planner = fixtures::planner(); let source = "éAéA                  éAéA"; let request = fixtures::request();
    let selected = prepare(&planner, source, &request, mapping(2), 8).unwrap();
    let expected = selected.preflight_metadata();
    assert_eq!(expected.discovery().chunk_count(), 5); assert_eq!(expected.discovery().native_chunks(), 2);
    assert!(selected.map.plans.iter().all(|plan| plan.selected_rows().is_some()));
    let identity = fixtures::identity(&planner);
    let dense = planner.plan_int8_question_synthesis_with_control(source, &request, fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        mapping(2), &mut binding::Continue).unwrap();
    assert_eq!(expected.synthesis_reserved_work(), dense.preflight_metadata().synthesis_reserved_work());
    assert!(expected.discovery().planned_work().projected_logits < dense.expected.discovery().planned_work().projected_logits);
    let mut exact = mapping(2); exact.max_model_work = expected.reserved_model_work().unwrap();
    exact.max_mask_visits = expected.reserved_mask_visits().unwrap();
    prepare(&planner, source, &request, exact, 8).unwrap();
    assert!(matches!(planner.plan_int8_question_synthesis_with_control(source, &request, fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        exact, &mut binding::Continue), Err(Int8SourceMapError::WorkLimit)));
    for axis in 0..6 {
        let mut denied = exact;
        match axis { 0 => denied.max_model_work.forward_positions -= 1, 1 => denied.max_model_work.projected_logits -= 1,
            2 => denied.max_model_work.attention_pairs -= 1, 3 => denied.max_model_work.projections.dot_products -= 1,
            4 => denied.max_model_work.projections.multiply_accumulates -= 1, _ => denied.max_mask_visits -= 1 }
        assert!(prepare(&planner, source, &request, denied, 8).is_err(), "{axis}");
    }
}

#[test]
fn actual_final_window_and_scalar_peak_are_admitted_before_weights_or_continuation() {
    let planner = fixtures::planner();
    let prepared = prepare(&planner, "éAéA                  éAéA", &fixtures::request(), mapping(2), 8).unwrap();
    let mut admitted: Vec<_> = prepared.execution_identities().cloned().collect();
    let vocabulary = ExtractionVocabulary::pinned(&planner.controls).unwrap();
    let artifact = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "int8-fixture".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: format!("{:x}", Sha256::digest(b"private synthesis test fixture")) };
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
    admitted.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign final answer");
    assert!(prepared.preflight_cohorts_with_control(&admitted, &planner, &artifact, &vocabulary,
        budget, &mut binding::Continue).is_err());
    assert!(prepare(&planner, "                  ", &fixtures::request(), mapping(2), 8).is_err());
}

#[test]
fn blank_logical_windows_are_retained_but_not_counted_as_native_discovery_or_scalar_work() {
    let planner = fixtures::planner();
    let (expected, run) = no_evidence(&planner, "éAéA                  éAéA", 2);
    expected.verify_completed_cohorts(&run).unwrap();
    expected.verify_completed(&run.document).unwrap();
    assert_eq!(run.document.synthesis.status, SynthesisStatus::NoEvidenceCollected);
    assert_eq!(run.document.discovery.whitespace_chunks, 3);
    assert_eq!(run.document.discovery.abstained_chunks, 2);
    assert_eq!(run.document.discovery.mapped.map_batches(), 3);
    assert_eq!(run.discovery_cohorts.chunks, 2); assert_eq!(run.discovery_cohorts.cohorts, 2);
    assert_ne!(run.discovery_cohorts.cohorts, run.discovery_cohorts.chunks.div_ceil(2));
    assert_eq!(run.discovery_cohorts.model_work, run.document.discovery.model_work);
    assert_eq!(run.document.synthesis_model_work, Int8Work::default());
    assert!(run.document.synthesis_reserved_work.forward_positions > 0);
    let json = serde_json::to_string(&run).unwrap();
    for private in ["request_binding", "result_binding", "cohort_chunks", "Who is named?"] { assert!(!json.contains(private)); }
}

#[test]
fn private_wrapper_refuses_foreign_question_policy_schedule_and_mutated_receipts() {
    let planner = fixtures::planner(); let source = "éAéA                  éAéA";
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
    for (source, width, rows) in [("àAàA                  àAàA", 2, 8), (source, 3, 8), (source, 2, 9)] {
        assert!(prepare(&planner, source, &fixtures::request(), mapping(width), rows).unwrap().preflight_metadata()
            .verify_completed_cohorts(&run).is_err());
    }
    let mut foreign = fixtures::request(); foreign.question.question = "Who is known?".to_owned();
    assert!(prepare(&planner, source, &foreign, mapping(2), 8).unwrap().preflight_metadata()
        .verify_completed_cohorts(&run).is_err());
}

#[test]
fn cancellation_at_the_dense_evidence_phase_keeps_all_original_typed_causes() {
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
        let prepared = prepare(&planner, "éAéA                  éAéA", &fixtures::request(), mapping(2), 8).unwrap();
        let mapped = complete_synthesis(&prepared.map, false);
        let reserve = prepared.preflight_metadata().synthesis_reserved_work();
        let (_, continuation) = prepared.into_phases();
        let error = continuation.finish_cohorts(mapped, &mut Stop(false), |plan, control| {
            assert!(plan.selected_rows().is_none());
            assert!(within(plan.planned_work(), reserve));
            control.0 = true;
            Err(Int8SourceError::Cancelled(cause).into())
        }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}

#[test]
fn final_abstention_retains_all_discovered_alternatives_and_separate_dense_phase_accounting() {
    let planner = fixtures::planner();
    let prepared = prepare(&planner, "éAéA                  éAéA", &fixtures::request(), mapping(2), 8).unwrap();
    let expected = prepared.preflight_metadata();
    let mapped = complete_synthesis(&prepared.map, false);
    let discovery_work = mapped.cohorts.model_work;
    let (_, continuation) = prepared.into_phases();
    let mut calls = 0;
    let run = continuation.finish_cohorts(mapped, &mut binding::Continue, |plan, _| {
        calls += 1;
        assert!(plan.selected_rows().is_none());
        let work = constrained_int8::planned_work(plan.prompt_tokens(), 2).unwrap();
        let raw = AnswerResult { schema_version: 1, task_spec_version: ANSWER_TASK_VERSION.to_owned(),
            numerics_profile: STRICT_INT8_PROFILE.to_owned(), status: AnswerStatus::Abstained,
            answerable: false, answer: None, citations: Vec::new(), calibration: AnswerCalibration::Uncalibrated,
            citation_guarantee: CitationGuarantee::StructuralSourceMembership, semantic_support: SummarySemanticSupport::NotAssessed,
            score_space: ScoreSpace::NotComputed, untrusted_fields: ["answer".to_owned(), "citations".to_owned()],
            generated_token_ids: vec![1, planner.eos], forward_positions: work.forward_positions,
            projected_logits: work.projected_logits, mask_node_visit_charge: 20 };
        Ok(Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
            result: SourceTaskResult::Answer(raw), model_work: work })
    }).unwrap();
    assert_eq!(calls, 1);
    assert_eq!(run.document.synthesis.status, SynthesisStatus::Abstained);
    assert_eq!(run.document.discovery.answered_chunks, 2);
    assert!(run.document.evidence_passages > 0);
    assert!(run.document.synthesis_model_work.forward_positions > 0);
    assert_eq!(run.discovery_cohorts.model_work, discovery_work);
    assert_eq!(run.document.model_work, add_work(discovery_work, run.document.synthesis_model_work).unwrap());
    expected.verify_completed_cohorts(&run).unwrap();
}
