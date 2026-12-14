//! Model-free phase fixtures exercise exact schedules and retained question authority.
use super::*;
use super::super::super::tests as fixtures;
use crate::native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, strict_int8::Int8MemoryBudget};
use crate::tasks::source_planning::quantized::long::question::cohort::tests::complete_synthesis;
use sha2::{Digest, Sha256};

const SOURCE: &str = "éAéA                  éAéA";
fn hierarchy() -> QuestionHierarchyLimits {
    QuestionHierarchyLimits { max_levels: 3, max_passes: 4, ..QuestionHierarchyLimits::default() }
}
fn mapping(width: usize) -> Int8SourceMapLimits {
    let mut mapping = fixtures::limits(); mapping.reduction.map_batch_chunks = width;
    mapping.chunks.max_chunk_bytes = 6; mapping.chunks.max_chunk_tokens = 6;
    mapping.mask_visits_per_chunk = 1_000_000_000;
    mapping.max_mask_visits = mapping.mask_visits_per_chunk * (mapping.chunks.max_chunks as u64 + 4);
    mapping
}
fn prepare<'s>(planner: &SourceTaskPlanner, source: &'s str, request: &SourceQuestionSynthesis,
    mapping: Int8SourceMapLimits, rows: usize) -> Result<PreparedInt8QuestionHierarchy<'s>, Int8SourceMapError> {
    let identity = fixtures::identity(planner);
    planner.plan_int8_question_hierarchy_selected_with_control(source, request, hierarchy(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(), mapping,
        Int8JsonSparseLimits { max_rows_per_step: rows }, &mut binding::Continue)
}
fn no_evidence(planner: &SourceTaskPlanner) -> (Int8QuestionHierarchyPreflight, Int8QuestionHierarchyCohortRun) {
    let prepared = prepare(planner, SOURCE, &fixtures::request(), mapping(2), 8).unwrap();
    let expected = prepared.preflight_metadata();
    let mapped = complete_synthesis(&prepared.base.map, true);
    let (_, tail) = prepared.into_phases();
    let run = tail.finish_cohorts(mapped, &mut binding::Continue,
        |_, _, _, _| panic!("all abstentions cannot allocate a hierarchy engine")).unwrap();
    (expected, run)
}

#[test]
fn selected_native_rows_preserve_all_dense_pass_reserves_and_six_work_boundaries() {
    let planner = fixtures::planner(); let request = fixtures::request();
    let prepared = prepare(&planner, SOURCE, &request, mapping(2), 8).unwrap();
    let expected = prepared.preflight_metadata();
    assert_eq!(expected.discovery().chunk_count(), 5); assert_eq!(expected.discovery().native_chunks(), 2);
    assert!(prepared.base.map.plans.iter().all(|plan| plan.selected_rows().is_some()));
    let mut whole = expected.discovery().planned_work();
    for _ in 0..hierarchy().max_passes { whole = add_work(whole, expected.base.synthesis_reserve).unwrap(); }
    assert_eq!(expected.reserved_model_work(), whole);
    let identity = fixtures::identity(&planner);
    let dense = planner.plan_int8_question_hierarchy_with_control(SOURCE, &request, hierarchy(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        mapping(2), &mut binding::Continue).unwrap();
    assert_eq!(expected.base.synthesis_reserve, dense.expected.base.synthesis_reserve);
    assert!(expected.reserved_work.projected_logits < dense.expected.reserved_work.projected_logits);
    let mut exact = mapping(2); exact.max_model_work = whole; exact.max_mask_visits = expected.reserved_mask_visits();
    prepare(&planner, SOURCE, &request, exact, 8).unwrap();
    for axis in 0..6 {
        let mut denied = exact;
        match axis { 0 => denied.max_model_work.forward_positions -= 1, 1 => denied.max_model_work.projected_logits -= 1,
            2 => denied.max_model_work.attention_pairs -= 1, 3 => denied.max_model_work.projections.dot_products -= 1,
            4 => denied.max_model_work.projections.multiply_accumulates -= 1, _ => denied.max_mask_visits -= 1 }
        assert!(prepare(&planner, SOURCE, &request, denied, 8).is_err(), "{axis}");
    }
}

#[test]
fn final_window_identity_and_phase_memory_are_checked_before_weights() {
    let planner = fixtures::planner();
    let prepared = prepare(&planner, SOURCE, &fixtures::request(), mapping(2), 8).unwrap();
    let mut admitted: Vec<_> = prepared.execution_identities().cloned().collect();
    let vocabulary = ExtractionVocabulary::pinned(&planner.controls).unwrap();
    let artifact = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "int8-fixture".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: format!("{:x}", Sha256::digest(b"private synthesis test fixture")) };
    let required = prepared.cohort_requirements(8192).unwrap();
    let budget = Int8SourceMapCohortBudget { context_limit: 8192, native_memory: Int8MemoryBudget {
        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
        max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes };
    prepared.preflight_cohorts_with_control(&admitted, &planner, &artifact, &vocabulary, budget, &mut binding::Continue).unwrap();
    assert!(prepared.cohort_requirements(8191).is_err());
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
}

#[test]
fn blank_windows_and_original_question_survive_an_empty_hierarchy_and_bind_every_counter() {
    let planner = fixtures::planner(); let (expected, run) = no_evidence(&planner);
    expected.verify_completed(&run.document).unwrap(); expected.verify_completed_cohorts(&run).unwrap();
    assert_eq!(run.document.status, QuestionHierarchyStatus::NoEvidenceCollected);
    assert_eq!(run.document.discovery.whitespace_chunks, 3); assert_eq!(run.document.discovery.abstained_chunks, 2);
    assert_eq!(run.document.discovery.mapped.map_batches(), 3);
    assert_eq!(run.discovery_cohorts.chunks, 2); assert_eq!(run.discovery_cohorts.cohorts, 2);
    assert_ne!(run.discovery_cohorts.cohorts, run.discovery_cohorts.chunks.div_ceil(2));
    assert!(run.document.passes.is_empty()); assert!(run.document.answer().is_none());
    assert_eq!(run.document.model_work, run.document.discovery.model_work);
    let mut request = fixtures::request(); request.question.question = "Who is known?".to_owned();
    assert!(prepare(&planner, SOURCE, &request, mapping(2), 8).unwrap().preflight_metadata()
        .verify_completed_cohorts(&run).is_err());
    for (source, width, rows) in [("àAàA                  àAàA", 2, 8), (SOURCE, 3, 8), (SOURCE, 2, 9)] {
        assert!(prepare(&planner, source, &fixtures::request(), mapping(width), rows).unwrap().preflight_metadata()
            .verify_completed_cohorts(&run).is_err());
    }
    for axis in 0..7 {
        let (_, mut altered) = no_evidence(&planner);
        match axis { 0 => altered.discovery_cohorts.cohorts += 1, 1 => altered.discovery_cohorts.chunks += 1,
            2 => altered.document.tokenizer_work.calls += 1, 3 => altered.document.limits.max_passes += 1,
            4 => altered.cohort_chunks += 1, 5 => altered.schema_version += 1,
            _ => altered.document.verification_used.fields += 1 }
        assert!(expected.verify_completed_cohorts(&altered).is_err(), "{axis}");
    }
}

#[test]
fn question_hierarchy_continuation_keeps_all_typed_cancellations() {
    struct Stop(bool);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.0.then_some(DecodeCancellationKind::Deadline)
        }
    }
    let planner = fixtures::planner(); use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let request = fixtures::request();
        let prepared = prepare(&planner, SOURCE, &request, mapping(2), 8).unwrap();
        let mapped = complete_synthesis(&prepared.base.map, false);
        let (_, continuation) = prepared.into_phases();
        let error = continuation.finish_cohorts(mapped, &mut Stop(false), |tail, collection, _, control| {
            assert_eq!(tail.base.source, SOURCE); assert_eq!(tail.base.question, request.question.question);
            assert!(!collection.passages.is_empty()); assert_eq!(tail.expected.limits, hierarchy());
            control.0 = true;
            Err(Int8SourceError::Cancelled(cause).into())
        }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}

#[test]
fn hierarchy_retains_discovered_answers_and_the_complete_dense_final_receipt() {
    struct Script { expected: Int8QuestionHierarchyPreflight, inputs: Vec<Vec<AnswerPassage>> }
    impl execution::Driver for Script {
        type Witness = usize;
        fn count<C: DecodeStepControl>(&mut self, _: &[AnswerPassage], bytes: usize, _: &mut C)
            -> Result<Option<usize>, Int8SourceMapError> {
            let prompt = self.expected.capacity.scaffold + bytes;
            Ok((prompt <= self.expected.capacity.prompt).then_some(prompt))
        }
        fn prepare<C: DecodeStepControl>(&mut self, _: &[AnswerPassage], prompt: usize, _: &mut C)
            -> Result<Self::Witness, Int8SourceMapError> { Ok(prompt) }
        fn run<C: DecodeStepControl>(&mut self, passages: &[AnswerPassage], prompt: &usize, _: &mut C)
            -> Result<(Int8SourceTaskRun, Int8Work), Int8SourceMapError> {
            self.inputs.push(passages.to_vec());
            let work = constrained_int8::planned_work(*prompt, 2).unwrap();
            let raw = AnswerResult { schema_version: 1, task_spec_version: ANSWER_TASK_VERSION.to_owned(),
                numerics_profile: STRICT_INT8_PROFILE.to_owned(), status: AnswerStatus::Abstained,
                answerable: false, answer: None, citations: Vec::new(), calibration: AnswerCalibration::Uncalibrated,
                citation_guarantee: CitationGuarantee::StructuralSourceMembership, semantic_support: SummarySemanticSupport::NotAssessed,
                score_space: ScoreSpace::NotComputed, untrusted_fields: ["answer".to_owned(), "citations".to_owned()],
                generated_token_ids: vec![1, self.expected.capacity.eos], forward_positions: work.forward_positions,
                projected_logits: work.projected_logits, mask_node_visit_charge: 20 };
            Ok((Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
                result: SourceTaskResult::Answer(raw), model_work: work },
                constrained_int8::planned_work(*prompt, self.expected.output_tokens).unwrap()))
        }
    }
    let planner = fixtures::planner();
    let prepared = prepare(&planner, SOURCE, &fixtures::request(), mapping(2), 8).unwrap();
    let expected = prepared.preflight_metadata(); let mapped = complete_synthesis(&prepared.base.map, false);
    let discovery_work = mapped.cohorts.model_work;
    let (_, tail) = prepared.into_phases(); let mut driver = Script { expected, inputs: Vec::new() };
    let run = tail.finish_cohorts(mapped, &mut binding::Continue, |tail, collection, remaining, control| {
        execution::reduce(tail.base.source, collection, tail.expected, tail.expected.max_result_bytes,
            remaining, &mut driver, control)
    }).unwrap();
    assert_eq!(driver.inputs.len(), 1); assert!(!driver.inputs[0].is_empty());
    assert_eq!(run.document.discovery.answered_chunks, 2); assert_eq!(run.document.passes.len(), 1);
    assert_eq!(run.document.status, QuestionHierarchyStatus::Abstained);
    assert_eq!(run.discovery_cohorts.model_work, discovery_work);
    assert_eq!(run.document.model_work, add_work(discovery_work, run.document.passes[0].native.model_work).unwrap());
    expected.verify_completed_cohorts(&run).unwrap();
}
