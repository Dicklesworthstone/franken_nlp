//! Real planning and semantic finalizers with private synthetic native scores.
//! No test here establishes model parity, task accuracy or throughput.
use super::*;
use std::sync::OnceLock;
use crate::{
    native_engine::{lmhead::scoring::{CandidateLogits, ProjectionRows}, portable_int8::ProjectionWork,
        strict_int8::scoring::cohort::{self as native_cohort, task::fixtures as native_fixtures}},
    tasks::classify::{ClassificationLabel, ClassificationAggregateResult},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls},
};

fn fixture() -> (&'static ClassificationPlanner, &'static ExecutionIdentity) {
    static FIXTURE: OnceLock<(ClassificationPlanner, ExecutionIdentity)> = OnceLock::new();
    let (planner, identity) = FIXTURE.get_or_init(|| {
        let controls = pinned_controls::pinned().unwrap();
        let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
        let planner = ClassificationPlanner::pinned(controls.template_controls(), eos).unwrap();
        let identity = native_fixtures::identity("classify-v1", planner.tokenizer_digest(), *planner.template_digest());
        (planner, identity)
    });
    (planner, identity)
}
fn request(mode: ClassificationMode) -> ClassificationRequest {
    ClassificationRequest {
        document: "é\r\n𐐀 one <think> literal data and tail".to_owned(),
        labels: ["a", "b", "c"].map(|id| ClassificationLabel {
            id: id.to_owned(), description: format!("Definition of {id}, \"quotes\" and é"),
        }).to_vec(),
        mode, policy: ClassificationPolicy::default(), budget: native_fixtures::budget(),
    }
}
fn mapping() -> Int8ClassificationMapLimits {
    Int8ClassificationMapLimits {
        chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 8, max_chunk_tokens: 1024,
            context_tokens: 1024, reserved_tokens: 1, max_chunks: 64, max_tokenizer_calls: 4096 },
        max_model_work: Int8Work { forward_positions: u64::MAX, projected_logits: u64::MAX,
            attention_pairs: u64::MAX,
            projections: ProjectionWork { dot_products: u64::MAX, multiply_accumulates: u64::MAX } },
        max_retained_result_bytes: 4 * 1024 * 1024, max_result_bytes: 8 * 1024 * 1024,
        aggregation: ClassificationAggregationPolicy::default(),
    }
}
fn prepare<'a>(request: &'a ClassificationRequest, limits: Int8ClassificationMapLimits)
    -> Result<PreparedInt8ClassificationMap<'a>, Int8ClassificationMapError> {
    let (planner, identity) = fixture();
    planner.plan_int8_document_with_control(request, &PlanContext::new(identity, request.budget).unwrap(),
        ClassificationLimits::default(), limits, &mut Continue)
}
fn budget(plan: &PreparedInt8ClassificationMap<'_>) -> Int8ClassificationMapCohortBudget {
    Int8ClassificationMapCohortBudget { native: Int8RunBudget::exact(plan.planned_work()),
        memory: Int8MemoryBudget { max_kv_bytes: u64::MAX, max_rope_bytes: u64::MAX,
            max_scratch_payload_bytes: u64::MAX }, max_task_workspace_bytes: u64::MAX,
        max_output_bytes: 8 * 1024 * 1024 }
}
struct Model(Option<u32>);
impl CandidateLogits for Model {
    type Error = &'static str;
    fn project(&mut self, prefix: &[u32], rows: ProjectionRows<'_>) -> Result<Vec<f32>, Self::Error> {
        let ProjectionRows::FullVocabulary { vocabulary_size } = rows else { panic!("full denominator required") };
        let mut logits = vec![0.0; vocabulary_size];
        if prefix.is_empty() {
            if let Some(token) = self.0 { logits[token as usize] = 8.0; }
        }
        Ok(logits)
    }
}
fn native_heads<'a>(plans: impl IntoIterator<Item = &'a PreparedInt8Classification>, favorite: Option<u32>)
    -> native_cohort::Int8CandidateCohortRun {
    native_fixtures::run(plans.into_iter().flat_map(|plan|
        plan.inner.heads.iter().zip(&plan.schedules).map(move |(head, &schedule)| {
            (head.classifier.scorer.score(&mut Model(favorite), ScoringMode::FullVocabulary).unwrap(), schedule)
        })))
}
fn serial(plan: &PreparedInt8ClassificationMap<'_>, favorite: Option<u32>) -> Int8ClassificationMapRun {
    plan.collect_with_control(&mut Continue, |_, row, control| {
        let mut heads = native_heads([row], favorite).heads.into_iter();
        Ok(row.execute_heads(control, |_, _, _, _| heads.next().ok_or(Int8ClassificationError::Accounting))?)
    }).unwrap()
}
fn finish_window(plan: &PreparedInt8ClassificationMap<'_>, admitted: &[ExecutionIdentity],
    window: &Window, favorite: Option<u32>, control: &mut impl DecodeStepControl)
    -> Result<Int8ScoredCohort<Vec<Int8ClassificationRun>>, Int8ClassificationMapError> {
    let documents: Vec<_> = (window.start..window.end).map(|index| (&plan.plans[index], &admitted[index])).collect();
    let allowance = Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
        max_kv_bytes: u64::MAX, max_output_bytes: 8 * 1024 * 1024 };
    let (schedules, work) = document_layout(&documents, &window.contexts, allowance)
        .map_err(Int8ClassificationError::from)?;
    let native = native_heads(documents.iter().map(|&(plan, _)| plan), favorite);
    Ok(native_cohort::task::finish_documents(&documents, native, &schedules, work,
        allowance.max_output_bytes, control)?)
}
fn complete(plan: &PreparedInt8ClassificationMap<'_>, chunks: usize, favorite: Option<u32>)
    -> Int8ClassificationMapCohortRun {
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, chunks, budget(plan), &mut Continue).unwrap();
    plan.collect_cohorts_with_control(&windows, &mut Continue,
        |window, control| finish_window(plan, &admitted, window, favorite, control)).unwrap()
}

#[test]
fn ragged_cohorts_preserve_every_chunk_head_source_coordinate_and_original_reduction() {
    for mode in [ClassificationMode::Exclusive, ClassificationMode::MultiLabel] {
        let request = request(mode); let plan = prepare(&request, mapping()).unwrap();
        let admitted = plan.identities().unwrap(); let expected = serial(&plan, None);
        assert!(plan.chunk_count() > 2);
        for chunks in [1, 2, plan.chunk_count(), 64] {
            let windows = plan.cohort_windows(&admitted, chunks, budget(&plan), &mut Continue).unwrap();
            for window in &windows {
                assert_eq!(window.contexts.len(), (window.end - window.start) * plan.head_count());
                assert_eq!(window.contexts, plan.plans[window.start..window.end]
                    .iter().flat_map(|row| row.cohort_contexts().unwrap()).collect::<Vec<_>>());
            }
            let actual = complete(&plan, chunks, None);
            assert_eq!(actual.output, expected);
            assert_eq!(actual.chunk_cohorts, plan.chunk_count().div_ceil(chunks));
            plan.preflight_metadata().verify_completed_cohorts(&actual, chunks).unwrap();
            assert_eq!(actual.output.source_span.byte_end, request.document.len());
            assert_eq!(actual.output.source_span.scalar_end, request.document.chars().count());
            assert!(!actual.output.single_context_equivalence);
        }
    }
}

#[test]
fn multilabel_chunks_keep_independent_positive_scores_instead_of_cross_label_softmax() {
    let request = request(ClassificationMode::MultiLabel); let plan = prepare(&request, mapping()).unwrap();
    let yes = EmbeddedTokenizer::pinned().unwrap().tokenizer().encode_byte_fallback_only(b"Y").unwrap()[0];
    let actual = complete(&plan, 2, Some(yes));
    assert_eq!(actual.output, serial(&plan, Some(yes)));
    plan.preflight_metadata().verify_completed_cohorts(&actual, 2).unwrap();
    let ClassificationAggregateResult::MultiLabel(aggregate) = &actual.output.aggregate.result else { panic!("multi-label mode") };
    assert_eq!(aggregate.selected_ids, ["a", "b", "c"]);
    assert!(aggregate.labels.iter().map(|label| label.positive_candidate_weight).sum::<f64>() > 2.9);
}

#[test]
fn compact_chunk_cohorts_preserve_one_tokenizer_debt_and_exact_source_geometry() {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let planner = ClassificationPlanner::pinned(controls.template_controls(), eos).unwrap()
        .with_document_encoding(UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
            max_input_bytes: 262_144, max_output_tokens: 262_144,
            max_pair_checks: 1 << 25, max_pair_bytes: 1 << 28 })).unwrap();
    let mut identity = fixture().1.clone(); identity.template_digest = *planner.template_digest();
    let request = request(ClassificationMode::MultiLabel);
    let plan = planner.plan_int8_document_with_control(&request, &PlanContext::new(&identity, request.budget).unwrap(),
        ClassificationLimits::default(), mapping(), &mut Continue).unwrap();
    let actual = complete(&plan, 2, None);
    assert_eq!(actual.output, serial(&plan, None));
    assert!(actual.output.input_encoding.is_some());
    plan.preflight_metadata().verify_completed_cohorts(&actual, 2).unwrap();
}

#[test]
fn all_future_identities_models_and_five_work_axes_are_checked_without_renewal() {
    let request = request(ClassificationMode::MultiLabel); let mut plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let mut wrong = admitted.clone(); wrong.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign-last-window");
    assert!(plan.cohort_windows(&wrong, 2, budget(&plan), &mut Continue).is_err());
    let windows = plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).unwrap();
    assert!(windows.len() > 1);
    let mut short = budget(&plan); short.native = Int8RunBudget::exact(windows[0].work);
    assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err());
    for axis in 0..4 {
        let mut short = budget(&plan);
        match axis { 0 => short.native.max_forward_positions -= 1,
            1 => short.native.max_attention_pairs -= 1,
            2 => short.native.max_projection_work.dot_products -= 1,
            _ => short.native.max_projection_work.multiply_accumulates -= 1 }
        assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err(), "native axis {axis}");
    }
    for axis in 0..5 {
        let mut work = plan.planned_work();
        match axis { 0 => work.forward_positions -= 1, 1 => work.projected_logits -= 1,
            2 => work.attention_pairs -= 1, 3 => work.projections.dot_products -= 1,
            _ => work.projections.multiply_accumulates -= 1 }
        plan.limits.max_model_work = work;
        assert!(plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).is_err(), "document axis {axis}");
    }
    plan.limits.max_model_work = plan.planned_work();
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(), revision: admitted[0].source_revision.clone(),
        recipe_id: admitted[0].quant_recipe.clone(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: admitted[0].logical_model_digest.to_hex() };
    plan.preflight_cohorts_with_control(&admitted, &model, 2, budget(&plan), &mut Continue).unwrap();
    let mut foreign = model; foreign.logical_model_sha256 = "f".repeat(64);
    assert!(plan.preflight_cohorts_with_control(&admitted, &foreign, 2, budget(&plan), &mut Continue).is_err());
}

#[test]
fn the_native_row_limit_counts_every_label_head_without_pruning_or_serial_fallback() {
    let mut request = request(ClassificationMode::MultiLabel);
    request.document = "x".repeat(200);
    let plan = prepare(&request, mapping()).unwrap();
    assert_eq!(plan.chunk_count(), 25); assert_eq!(plan.head_count(), 3);
    assert!(plan.validate_cohort_chunks(21).is_ok());
    assert!(matches!(plan.validate_cohort_chunks(22), Err(Int8ClassificationMapError::Limits)));
    for chunks in [0, 65, usize::MAX] { assert!(plan.validate_cohort_chunks(chunks).is_err()); }
    let mut limits = mapping(); limits.chunks.max_chunks = 25;
    let plan = prepare(&request, limits).unwrap();
    assert!(plan.validate_cohort_chunks(26).is_err());
}

#[test]
fn a_larger_later_window_refuses_before_the_first_native_handoff() {
    let mut request = request(ClassificationMode::Exclusive);
    request.document = "𐐀𐐀abcdefghijk".to_owned();
    let mut limits = mapping(); limits.chunks.max_chunk_bytes = 7;
    let plan = prepare(&request, limits).unwrap(); let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 1, budget(&plan), &mut Continue).unwrap();
    assert!(windows.len() > 1);
    let first = Int8MemoryRequirement::for_cohort(&windows[0].contexts).unwrap();
    let maximum = windows.iter().map(|window| Int8MemoryRequirement::for_cohort(&window.contexts).unwrap().kv_bytes)
        .max().unwrap();
    assert!(maximum > first.kv_bytes);
    let mut short = budget(&plan); short.memory.max_kv_bytes = first.kv_bytes;
    let mut calls = 0;
    let result = plan.cohort_windows(&admitted, 1, short, &mut Continue).and_then(|windows|
        plan.collect_cohorts_with_control(&windows, &mut Continue, |window, control| {
            calls += 1; finish_window(&plan, &admitted, window, None, control)
        }));
    assert!(result.is_err()); assert_eq!(calls, 0);
}

#[test]
fn simultaneous_storage_checks_all_resources_and_does_not_discount_retained_chunk_outputs() {
    let request = request(ClassificationMode::MultiLabel); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap(); let mut allowance = budget(&plan);
    let windows = plan.cohort_windows(&admitted, 2, allowance, &mut Continue).unwrap();
    let required: Vec<_> = windows.iter().map(|window| Int8MemoryRequirement::for_cohort(&window.contexts).unwrap()).collect();
    allowance.memory.max_kv_bytes = required.iter().map(|need| need.kv_bytes).max().unwrap();
    allowance.memory.max_rope_bytes = required.iter().map(|need| need.rope_bytes).max().unwrap();
    allowance.memory.max_scratch_payload_bytes = required.iter().map(|need| need.scratch_payload_bound).max().unwrap();
    allowance.max_task_workspace_bytes = windows.iter().map(|window| task_workspace(
        window.work, window.contexts.len(), allowance.max_output_bytes,
        (window.end - window.start) as u64 * request.budget.max_output_bytes).unwrap()).max().unwrap();
    plan.cohort_windows(&admitted, 2, allowance, &mut Continue).unwrap();
    for axis in 0..4 {
        let mut short = allowance;
        match axis { 0 => short.memory.max_kv_bytes -= 1, 1 => short.memory.max_rope_bytes -= 1,
            2 => short.memory.max_scratch_payload_bytes -= 1, _ => short.max_task_workspace_bytes -= 1 }
        assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err(), "axis {axis}");
    }
    let window = &windows[0]; let retained = (window.end - window.start) as u64 * request.budget.max_output_bytes;
    let transient = required_task_workspace_bytes(window.work, window.contexts.len(), 1).unwrap();
    assert_eq!(task_workspace(window.work, window.contexts.len(), 1, retained).unwrap(), transient + 8 * retained);
    for cap in [0, 64 * 1024 * 1024 + 1, u64::MAX] {
        let mut invalid = allowance; invalid.max_output_bytes = cap;
        assert!(plan.cohort_windows(&admitted, 2, invalid, &mut Continue).is_err());
    }
}

#[test]
fn each_chunk_retains_its_own_simultaneous_kv_authority() {
    let mut request = request(ClassificationMode::MultiLabel);
    let original = prepare(&request, mapping()).unwrap();
    let single = original.plans.iter().flat_map(|row| &row.schedules).map(|schedule|
        Int8MemoryRequirement::for_context(schedule.context).unwrap().kv_bytes).max().unwrap();
    drop(original);
    request.budget.max_kv_bytes = single;
    let plan = prepare(&request, mapping()).unwrap(); let admitted = plan.identities().unwrap();
    // This authority is sufficient for the serial maximum, but not for all
    // three independently resident label heads of a complete chunk.
    assert!(plan.plans.iter().all(|row| row.required_context() as u64
        * crate::native_engine::kv::KV_BYTES_PER_TOKEN as u64 <= single));
    assert!(plan.cohort_windows(&admitted, 1, budget(&plan), &mut Continue).is_err());
}

#[test]
fn a_malformed_final_window_cannot_publish_a_successful_document_prefix() {
    let request = request(ClassificationMode::MultiLabel); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).unwrap();
    assert!(windows.len() > 1);
    for fault in 0..8 {
        let mut calls = 0;
        let result = plan.collect_cohorts_with_control(&windows, &mut Continue, |window, control| {
            calls += 1; let mut run = finish_window(&plan, &admitted, window, None, control)?;
            if window.end == plan.chunk_count() {
                match fault { 0 => { run.output.pop(); }, 1 => run.schema_version += 1,
                    2 => run.execution.push('x'), 3 => run.group_steps = 0, 4 => run.projection_groups = 0,
                    5 => run.group_steps = window.work.forward_positions + 1,
                    6 => run.projection_groups = window.projection_steps + 1,
                    _ => run.output.last_mut().unwrap().model_work.projected_logits += 1 }
            }
            Ok(run)
        });
        assert!(result.is_err(), "fault {fault}"); assert_eq!(calls, windows.len());
    }
}

#[test]
fn schedule_counters_and_nested_private_owners_are_bound_even_when_public_outputs_match() {
    let mut request = request(ClassificationMode::Exclusive); request.document = "x".repeat(32);
    let plan = prepare(&request, mapping()).unwrap(); assert_eq!(plan.chunk_count(), 4);
    let actual = complete(&plan, 2, None); let expected = plan.preflight_metadata();
    assert_eq!(plan.chunk_count().div_ceil(2), plan.chunk_count().div_ceil(3));
    assert!(expected.verify_completed_cohorts(&actual, 3).is_err());
    for field in 0..6 {
        let mut changed = actual.clone();
        match field { 0 => changed.schema_version += 1, 1 => changed.execution.push('x'),
            2 => changed.chunk_cohorts += 1, 3 => changed.group_steps -= 1,
            4 => changed.projection_groups -= 1,
            _ => changed.output.chunks[0].run.rewound_positions += 1 }
        assert!(expected.verify_completed_cohorts(&changed, 2).is_err(), "field {field}");
    }
    let mut limits = mapping(); limits.max_model_work.projected_logits -= 1;
    let foreign = prepare(&request, limits).unwrap(); let foreign_run = complete(&foreign, 2, None);
    assert_eq!(canonjson::canonical_bytes(&actual.output).unwrap(), canonjson::canonical_bytes(&foreign_run.output).unwrap());
    foreign.preflight_metadata().verify_completed_cohorts(&foreign_run, 2).unwrap();
    let mut transplanted = actual.clone(); transplanted.output = foreign_run.output;
    assert!(expected.verify_completed_cohorts(&transplanted, 2).is_err());
    assert!(foreign.preflight_metadata().verify_completed_cohorts(&transplanted, 2).is_err());
    let wire = canonjson::canonical_string(&actual).unwrap(); let debug = format!("{actual:?}");
    for hidden in ["request_binding", "result_binding", "effective_cohort_chunks"] {
        assert!(!wire.contains(hidden)); assert!(!debug.contains(hidden));
    }
}

#[test]
fn all_cancellation_causes_survive_preflight_handoff_and_complete_result_verification() {
    struct Stop { stopped: bool, cause: DecodeCancellationKind }
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.stopped.then_some(self.cause) }
    }
    let request = request(ClassificationMode::Exclusive); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).unwrap();
    let complete = complete(&plan, 2, None);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let mut control = Stop { stopped: true, cause };
        assert_eq!(plan.cohort_windows(&admitted, 2, budget(&plan), &mut control).err().unwrap().cancellation(), Some(cause));
        assert_eq!(plan.preflight_metadata().verify_completed_cohorts_with_control(&complete, 2, &mut control)
            .unwrap_err().cancellation(), Some(cause));
        let mut control = Stop { stopped: false, cause }; let mut calls = 0;
        let error = plan.collect_cohorts_with_control(&windows, &mut control, |window, control| {
            calls += 1; let run = finish_window(&plan, &admitted, window, None, control)?;
            control.stopped = true; Ok(run)
        }).unwrap_err();
        assert_eq!(error.cancellation(), Some(cause)); assert_eq!(calls, 1);
    }
}

#[test]
fn nested_results_and_the_complete_cohort_wrapper_keep_independent_byte_caps() {
    let request = request(ClassificationMode::Exclusive); let mut plan = prepare(&request, mapping()).unwrap();
    let actual = complete(&plan, 2, None);
    let nested = canonjson::canonical_bytes(&actual.output).unwrap().len() as u64;
    let outer = canonjson::canonical_bytes(&actual).unwrap().len() as u64;
    assert!(outer > nested); assert!(outer <= nested + COHORT_WRAPPER_BYTES);
    assert!(cohort_binding(&actual, outer, &mut Continue).is_ok());
    assert!(matches!(cohort_binding(&actual, outer - 1, &mut Continue), Err(Int8ClassificationMapError::Output)));
    plan.limits.max_result_bytes = nested - 1;
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).unwrap();
    assert!(matches!(plan.collect_cohorts_with_control(&windows, &mut Continue,
        |window, control| finish_window(&plan, &admitted, window, None, control)),
        Err(Int8ClassificationMapError::Output)));
}
