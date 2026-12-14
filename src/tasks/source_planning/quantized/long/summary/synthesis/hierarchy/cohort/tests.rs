//! Scripted native boundaries test authority and admission, not inference quality.
use super::*;
use super::super::super::tests as fixtures;
use crate::native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
    strict_int8::{Int8MemoryBudget, Int8MemoryRequirement}};
use crate::tasks::source_planning::quantized::long::cohort::tests::complete_summary;
use sha2::{Digest, Sha256};

fn hierarchy() -> SummaryHierarchyLimits {
    SummaryHierarchyLimits { max_levels: 3, max_passes: 4, ..SummaryHierarchyLimits::default() }
}
fn mapping(width: usize) -> Int8SourceMapLimits {
    let mut mapping = fixtures::mapping(); mapping.reduction.map_batch_chunks = width;
    mapping.mask_visits_per_chunk = 1_000_000_000;
    mapping.max_mask_visits = mapping.mask_visits_per_chunk * (mapping.chunks.max_chunks as u64 + 4);
    mapping
}
fn prepare<'s>(planner: &SourceTaskPlanner, source: &'s str, mapping: Int8SourceMapLimits, rows: usize)
    -> Result<PreparedInt8SummaryHierarchy<'s>, Int8SourceMapError> {
    let identity = fixtures::identity(planner);
    planner.plan_int8_summary_hierarchy_selected_with_control(source, fixtures::request(), hierarchy(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(), mapping,
        Int8JsonSparseLimits { max_rows_per_step: rows }, &mut binding::Continue)
}
fn no_evidence(planner: &SourceTaskPlanner, source: &str)
    -> (Int8SummaryHierarchyPreflight, Int8SummaryHierarchyCohortRun) {
    let prepared = prepare(planner, source, mapping(2), 8).unwrap();
    let expected = prepared.preflight_metadata();
    let mapped = complete_summary(&prepared.base.map, fixtures::request().map_options, planner.eos, true);
    let (_, tail) = prepared.into_phases();
    let run = tail.finish_cohorts(mapped, &mut binding::Continue,
        |_, _, _, _| panic!("empty evidence cannot allocate a hierarchy engine")).unwrap();
    (expected, run)
}

#[test]
fn selected_discovery_funds_every_dense_hierarchy_pass_once_before_admission() {
    let planner = fixtures::planner(); let source = "éAéAéAéAéAéA";
    let selected = prepare(&planner, source, mapping(2), 8).unwrap();
    assert!(selected.base.map.plans.iter().all(|plan| plan.selected_rows().is_some()));
    let expected = selected.preflight_metadata();
    let mut whole = expected.discovery.discovery_work;
    for _ in 0..hierarchy().max_passes {
        whole = add_work(whole, expected.discovery.synthesis_reserve).unwrap();
    }
    assert_eq!(expected.reserved_model_work(), whole);
    let identity = fixtures::identity(&planner);
    let dense = planner.plan_int8_summary_hierarchy_with_control(source, fixtures::request(), hierarchy(), fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        mapping(2), &mut binding::Continue).unwrap();
    assert_eq!(expected.discovery.synthesis_reserve, dense.expected.discovery.synthesis_reserve);
    assert!(expected.reserved_work.projected_logits < dense.expected.reserved_work.projected_logits);
    let mut exact = mapping(2); exact.max_model_work = whole; exact.max_mask_visits = expected.reserved_mask_visits();
    prepare(&planner, source, exact, 8).unwrap();
    for axis in 0..6 {
        let mut denied = exact;
        match axis { 0 => denied.max_model_work.forward_positions -= 1, 1 => denied.max_model_work.projected_logits -= 1,
            2 => denied.max_model_work.attention_pairs -= 1, 3 => denied.max_model_work.projections.dot_products -= 1,
            4 => denied.max_model_work.projections.multiply_accumulates -= 1, _ => denied.max_mask_visits -= 1 }
        assert!(prepare(&planner, source, denied, 8).is_err(), "{axis}");
    }
}

#[test]
fn every_discovery_identity_and_native_peak_is_admitted_before_hierarchy() {
    let planner = fixtures::planner();
    let prepared = prepare(&planner, "éAéAéAéAéAéA", mapping(2), 8).unwrap();
    let mut admitted: Vec<_> = prepared.execution_identities().cloned().collect();
    let vocabulary = ExtractionVocabulary::pinned(&planner.controls).unwrap();
    let artifact = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "int8-fixture".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: format!("{:x}", Sha256::digest(b"summary-synthesis-pinned-planning-fixture")) };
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
    let mut limited = prepare(&planner, "Alice", mapping(2), 8).unwrap();
    limited.base.budget.max_kv_bytes = Int8MemoryRequirement::for_context(8192).unwrap().kv_bytes - 1;
    assert!(limited.cohort_requirements(8192).is_err());
}

#[test]
fn empty_hierarchy_retains_discovery_and_private_authority_without_allocating_an_engine() {
    let planner = fixtures::planner(); let source = "éAéAéAéAéAéA";
    let (expected, run) = no_evidence(&planner, source);
    expected.verify_completed(&run.document).unwrap(); expected.verify_completed_cohorts(&run).unwrap();
    assert_eq!(run.document.status, SummarySynthesisStatus::NoEvidenceCollected);
    assert!(run.document.passes.is_empty()); assert!(run.document.levels.is_empty());
    assert_eq!(run.document.model_work, run.document.discovery.model_work);
    assert_eq!(run.discovery_cohorts.model_work, run.document.discovery.model_work);
    assert_eq!(run.discovery_cohorts.cohorts, expected.chunk_count().div_ceil(2) as u64);
    assert!(run.document.reserved_model_work.forward_positions > run.document.model_work.forward_positions);
    for (other, width, rows) in [("àAàAàAàAàAàA", 2, 8), (source, 3, 8), (source, 2, 9)] {
        assert!(prepare(&planner, other, mapping(width), rows).unwrap().preflight_metadata()
            .verify_completed_cohorts(&run).is_err());
    }
    for axis in 0..7 {
        let (_, mut altered) = no_evidence(&planner, source);
        match axis { 0 => altered.discovery_cohorts.cohorts += 1, 1 => altered.discovery_cohorts.chunks += 1,
            2 => altered.document.tokenizer_work.calls += 1, 3 => altered.document.limits.max_passes += 1,
            4 => altered.cohort_chunks += 1, 5 => altered.schema_version += 1,
            _ => altered.document.verification_used.fields += 1 }
        assert!(expected.verify_completed_cohorts(&altered).is_err(), "{axis}");
    }
}

#[test]
fn every_hierarchy_cancellation_keeps_its_original_cause_after_discovery() {
    struct Stop(bool);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.0.then_some(DecodeCancellationKind::Deadline)
        }
    }
    let planner = fixtures::planner(); let source = "éAéAéAéA";
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let prepared = prepare(&planner, source, mapping(2), 8).unwrap();
        let mapped = complete_summary(&prepared.base.map, fixtures::request().map_options, planner.eos, false);
        let (_, continuation) = prepared.into_phases();
        let error = continuation.finish_cohorts(mapped, &mut Stop(false), |tail, collection, _, control| {
            assert_eq!(tail.base.source, source); assert!(collection.segment_count() > 0);
            assert_eq!(tail.expected.limits, hierarchy());
            control.0 = true;
            Err(Int8SourceError::Cancelled(cause).into())
        }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}

#[test]
fn discovered_quotes_reach_the_hierarchy_and_its_dense_work_stays_out_of_cohort_statistics() {
    struct Script { expected: Int8SummaryHierarchyPreflight, eos: u32, inputs: Vec<String> }
    impl execution::Driver for Script {
        fn count<C: DecodeStepControl>(&mut self, text: &str, _: &mut C) -> Result<usize, Int8SourceMapError> {
            Ok(text.len())
        }
        fn run<C: DecodeStepControl>(&mut self, text: &str, _: &mut C)
            -> Result<(Int8SourceTaskRun, Int8Work), Int8SourceMapError> {
            self.inputs.push(text.to_owned());
            let prompt = self.expected.capacity.scaffold_tokens() + text.len();
            let work = constrained_int8::planned_work(prompt, 2).unwrap();
            let raw = SummaryResult { schema_version: 1, task_spec_version: SUMMARIZE_TASK_VERSION.to_owned(),
                numerics_profile: STRICT_INT8_PROFILE.to_owned(), citation_guarantee: CitationGuarantee::StructuralSourceMembership,
                semantic_support: SummarySemanticSupport::NotAssessed, score_space: ScoreSpace::NotComputed,
                bullets: Vec::new(), generated_token_ids: vec![1, self.eos],
                forward_positions: work.forward_positions, projected_logits: work.projected_logits, mask_node_visit_charge: 20 };
            Ok((Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
                result: SourceTaskResult::Summarize(raw), model_work: work },
                constrained_int8::planned_work(prompt, self.expected.output_tokens).unwrap()))
        }
    }
    let planner = fixtures::planner(); let source = "éAéAéAéA";
    let prepared = prepare(&planner, source, mapping(2), 8).unwrap(); let expected = prepared.preflight_metadata();
    let mapped = complete_summary(&prepared.base.map, fixtures::request().map_options, planner.eos, false);
    let discovery_work = mapped.cohorts.model_work;
    let (_, tail) = prepared.into_phases(); let mut driver = Script { expected, eos: planner.eos, inputs: Vec::new() };
    let run = tail.finish_cohorts(mapped, &mut binding::Continue, |tail, collection, remaining, control| {
        execution::reduce(tail.base.source, collection, tail.base.request, tail.expected, tail.expected.max_result_bytes,
            remaining, &mut driver, control)
    }).unwrap();
    assert_eq!(driver.inputs.len(), 1); assert!(!driver.inputs[0].is_empty());
    assert_eq!(run.document.passes.len(), 1); assert_eq!(run.document.levels.len(), 1);
    assert_eq!(run.document.status, SummarySynthesisStatus::NoBulletsProduced);
    assert_eq!(run.discovery_cohorts.model_work, discovery_work);
    assert_eq!(run.document.model_work, add_work(discovery_work, run.document.passes[0].native.model_work).unwrap());
    expected.verify_completed_cohorts(&run).unwrap();
}
