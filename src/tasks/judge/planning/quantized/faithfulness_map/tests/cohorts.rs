//! Synthetic native handoffs test the real sealed plans and semantic reducers.
//! They do not establish numerical equivalence or model-quality qualification.
use super::*;
use crate::native_engine::{
    lmhead::NANBEIGE_VOCAB_SIZE,
    strict_int8::{Int8MemoryBudget, Int8MemoryRequirement,
        scoring::cohort::{self as native_cohort, task::fixtures as native_fixtures}},
};

fn budget(plan: &PreparedInt8FaithfulnessMap<'_>) -> Int8FaithfulnessMapCohortBudget {
    Int8FaithfulnessMapCohortBudget { native: Int8RunBudget::exact(plan.planned_work()),
        memory: Int8MemoryBudget { max_kv_bytes: u64::MAX, max_rope_bytes: u64::MAX,
            max_scratch_payload_bytes: u64::MAX }, max_task_workspace_bytes: u64::MAX,
        max_output_bytes: 8 * 1024 * 1024 }
}
fn native_heads<'a>(plans: impl IntoIterator<Item = &'a PreparedInt8Judge>, favorite: Option<&str>)
    -> native_cohort::Int8CandidateCohortRun {
    native_fixtures::run(plans.into_iter().flat_map(|plan|
        plan.inner.executable.bundle().heads.iter().zip(&plan.schedules).map(move |(head, &schedule)| {
            let token = favorite.map(|favorite| {
                let DecodeStrategy::PrefillOnly { candidates } = head.ir.decode_strategy() else { panic!("finite language"); };
                candidates.iter().find(|candidate| candidate.id() == favorite).unwrap().continuation().token_ids()[0]
            });
            (head.scorer.score(&mut Model(token), ScoringMode::FullVocabulary).unwrap(), schedule)
        })))
}
fn serial(plan: &PreparedInt8FaithfulnessMap<'_>, favorite: Option<&str>)
    -> Int8FaithfulnessMapRun {
    plan.collect_with_control(&mut Continue, |_, row, control| {
        let mut heads = native_heads([row], favorite).heads.into_iter();
        Ok(row.evaluate_heads(control, |_, _, _, _| heads.next().ok_or(Int8JudgeError::Accounting))?)
    }).unwrap()
}
fn finish_window(plan: &PreparedInt8FaithfulnessMap<'_>, admitted: &[ExecutionIdentity],
    window: &cohort::Window, favorite: Option<&str>, control: &mut impl DecodeStepControl)
    -> Result<native_cohort::Int8ScoredCohort<Vec<Int8JudgeRun>>, Int8FaithfulnessMapError> {
    let documents: Vec<_> = (window.start..window.end).map(|index| (&plan.plans[index], &admitted[index])).collect();
    let allowance = native_cohort::Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
        max_kv_bytes: u64::MAX, max_output_bytes: 8 * 1024 * 1024 };
    let (schedules, work) = native_cohort::task::document_layout(&documents, &window.contexts, allowance)?;
    let native = native_heads(documents.iter().map(|&(plan, _)| plan), favorite);
    Ok(native_cohort::task::finish_documents(&documents, native, &schedules, work,
        allowance.max_output_bytes, control)?)
}
fn complete(plan: &PreparedInt8FaithfulnessMap<'_>, chunks: usize, favorite: Option<&str>)
    -> Int8FaithfulnessMapCohortRun {
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, chunks, budget(plan), &mut Continue).unwrap();
    plan.collect_cohorts_with_control(&windows, &mut Continue,
        |window, control| finish_window(plan, &admitted, window, favorite, control)).unwrap()
}

#[test]
fn ragged_chunk_cohorts_preserve_every_original_head_evidence_and_document_result() {
    let request = request(); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    for favorite in [None, Some("entailed"), Some("contradicted"), Some("unsupported")] {
        let expected = serial(&plan, favorite);
        for chunks in [1, 2, plan.chunk_count(), 64] {
            let windows = plan.cohort_windows(&admitted, chunks, budget(&plan), &mut Continue).unwrap();
            for window in &windows {
                assert_eq!(window.contexts.len(), plan.plans[window.start..window.end]
                    .iter().map(PreparedInt8Judge::head_count).sum::<usize>());
                assert_eq!(window.contexts, plan.plans[window.start..window.end]
                    .iter().flat_map(|row| row.cohort_contexts().unwrap()).collect::<Vec<_>>());
            }
            let actual = complete(&plan, chunks, favorite);
            assert_eq!(actual.output, expected);
            assert_eq!(actual.chunk_cohorts, plan.chunk_count().div_ceil(chunks));
            plan.preflight_metadata().verify_completed_cohorts(&actual, chunks).unwrap();
            assert!(!actual.output.single_context_equivalence);
        }
    }
}

#[test]
fn compact_chunks_keep_the_original_tokenizer_work_source_geometry_and_result_binding() {
    let request = request();
    let (planner, identity) = compact(compact_limits());
    let plan = planner.plan_int8_faithfulness_document_with_control(&request,
        &PlanContext::new(&identity, request.budget()).unwrap(), JudgeLimits::default(),
        mapping(), &mut Continue).unwrap();
    let actual = complete(&plan, 2, Some("entailed"));
    assert_eq!(actual.output, serial(&plan, Some("entailed")));
    assert!(actual.output.input_encoding.is_some());
    plan.preflight_metadata().verify_completed_cohorts(&actual, 2).unwrap();
}

#[test]
fn every_future_window_checks_identity_model_and_the_nonrenewable_document_allowance() {
    let request = request(); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let mut foreign = admitted.clone();
    foreign.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign-final-window");
    assert!(plan.cohort_windows(&foreign, 2, budget(&plan), &mut Continue).is_err());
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
        assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err());
    }
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(), revision: admitted[0].source_revision.clone(),
        recipe_id: admitted[0].quant_recipe.clone(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: admitted[0].logical_model_digest.to_hex() };
    plan.preflight_cohorts_with_control(&admitted, &model, 2, budget(&plan), &mut Continue).unwrap();
    let mut wrong = model.clone(); wrong.logical_model_sha256 = "f".repeat(64);
    assert!(plan.preflight_cohorts_with_control(&admitted, &wrong, 2, budget(&plan), &mut Continue).is_err());
}

#[test]
fn actual_complete_head_count_refuses_overwide_windows_without_dropping_or_serializing_heads() {
    let mut request = request();
    let JudgeRequest::Faithfulness { source, policy, .. } = &mut request else { unreachable!() };
    *source = "x".repeat(128); policy.evidence_window_bytes = 1;
    let plan = prepare(&request, mapping()).unwrap();
    assert_eq!(plan.max_head_count(), 17);
    assert!(plan.validate_cohort_chunks(3).is_ok());
    assert!(matches!(plan.validate_cohort_chunks(4), Err(Int8FaithfulnessMapError::Limits)));
    for chunks in [0, 65, usize::MAX] { assert!(plan.validate_cohort_chunks(chunks).is_err()); }
}

#[test]
fn simultaneous_kv_rope_scratch_and_task_workspace_are_all_checked_before_execution() {
    let request = request(); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let mut allowance = budget(&plan);
    let windows = plan.cohort_windows(&admitted, 2, allowance, &mut Continue).unwrap();
    let required: Vec<_> = windows.iter().map(|window| Int8MemoryRequirement::for_cohort(&window.contexts).unwrap()).collect();
    allowance.memory.max_kv_bytes = required.iter().map(|need| need.kv_bytes).max().unwrap();
    allowance.memory.max_rope_bytes = required.iter().map(|need| need.rope_bytes).max().unwrap();
    allowance.memory.max_scratch_payload_bytes = required.iter().map(|need| need.scratch_payload_bound).max().unwrap();
    allowance.max_task_workspace_bytes = windows.iter().map(|window| native_cohort::required_task_workspace_bytes(
        window.work, window.contexts.len(), allowance.max_output_bytes).unwrap()).max().unwrap();
    plan.cohort_windows(&admitted, 2, allowance, &mut Continue).unwrap();
    for axis in 0..4 {
        let mut short = allowance;
        match axis { 0 => short.memory.max_kv_bytes -= 1,
            1 => short.memory.max_rope_bytes -= 1,
            2 => short.memory.max_scratch_payload_bytes -= 1,
            _ => short.max_task_workspace_bytes -= 1 }
        assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err(), "axis {axis}");
    }
    for bytes in [0, 64 * 1024 * 1024 + 1, u64::MAX] {
        let mut invalid = allowance; invalid.max_output_bytes = bytes;
        assert!(plan.cohort_windows(&admitted, 2, invalid, &mut Continue).is_err());
    }
}

#[test]
fn malformed_final_window_never_becomes_a_partial_document_or_unsupported_relation() {
    let request = request(); let plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).unwrap();
    assert!(windows.len() > 1);
    for fault in 0..8 {
        let mut calls = 0;
        let result = plan.collect_cohorts_with_control(&windows, &mut Continue, |window, control| {
            calls += 1;
            let mut run = finish_window(&plan, &admitted, window, Some("entailed"), control)?;
            if window.end == plan.chunk_count() {
                match fault { 0 => { run.output.pop(); },
                    1 => run.schema_version = 2, 2 => run.execution.push('x'),
                    3 => run.group_steps = 0, 4 => run.projection_groups = 0,
                    5 => run.group_steps = window.work.forward_positions + 1,
                    6 => run.projection_groups = window.work.projected_logits / NANBEIGE_VOCAB_SIZE as u64 + 1,
                    _ => run.output.last_mut().unwrap().model_work.projected_logits += 1 }
            }
            Ok(run)
        });
        assert!(result.is_err(), "fault {fault}"); assert_eq!(calls, windows.len());
    }
}

#[test]
fn physical_schedule_and_nested_private_owner_cannot_be_replaced_by_valid_foreign_output() {
    let mut request = request();
    let JudgeRequest::Faithfulness { source, .. } = &mut request else { unreachable!() };
    *source = "x".repeat(64);
    let plan = prepare(&request, mapping()).unwrap();
    assert_eq!(plan.chunk_count(), 4);
    let actual = complete(&plan, 2, None); let expected = plan.preflight_metadata();
    // Both widths need two windows here. The private effective width still
    // distinguishes the real schedule when public counts alone cannot.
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
    let foreign = prepare(&request, limits).unwrap();
    let foreign_run = complete(&foreign, 2, None);
    assert_eq!(canonjson::canonical_bytes(&actual.output).unwrap(), canonjson::canonical_bytes(&foreign_run.output).unwrap());
    foreign.preflight_metadata().verify_completed_cohorts(&foreign_run, 2).unwrap();
    let mut transplanted = actual.clone(); transplanted.output = foreign_run.output;
    assert!(expected.verify_completed_cohorts(&transplanted, 2).is_err());
    assert!(foreign.preflight_metadata().verify_completed_cohorts(&transplanted, 2).is_err());
    let wire = canonjson::canonical_string(&actual).unwrap();
    let debug = format!("{actual:?}");
    for hidden in ["request_binding", "result_binding", "effective_cohort_chunks"] {
        assert!(!wire.contains(hidden)); assert!(!debug.contains(hidden));
    }
}

#[test]
fn cancellation_at_preflight_native_handoff_and_final_verification_preserves_all_causes() {
    struct Stop { stopped: bool, cause: DecodeCancellationKind }
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.stopped.then_some(self.cause) }
    }
    let request = request(); let plan = prepare(&request, mapping()).unwrap();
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
            calls += 1;
            let run = finish_window(&plan, &admitted, window, None, control)?;
            control.stopped = true;
            Ok(run)
        }).unwrap_err();
        assert_eq!(error.cancellation(), Some(cause)); assert_eq!(calls, 1);
    }
}

#[test]
fn cohort_collection_retains_exact_nested_and_outer_output_limits() {
    let request = request(); let mut plan = prepare(&request, mapping()).unwrap();
    let actual = complete(&plan, 2, Some("entailed"));
    let nested = canonjson::canonical_bytes(&actual.output).unwrap().len() as u64;
    let outer = canonjson::canonical_bytes(&actual).unwrap().len() as u64;
    assert!(outer > nested); assert!(outer <= nested + cohort::COHORT_WRAPPER_BYTES);
    assert!(binding::cohort_with_control(&actual, outer, &mut Continue).is_ok());
    assert!(matches!(binding::cohort_with_control(&actual, outer - 1, &mut Continue), Err(Int8FaithfulnessMapError::Output)));
    plan.limits.max_result_bytes = nested - 1;
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, budget(&plan), &mut Continue).unwrap();
    assert!(matches!(plan.collect_cohorts_with_control(&windows, &mut Continue,
        |window, control| finish_window(&plan, &admitted, window, Some("entailed"), control)),
        Err(Int8FaithfulnessMapError::Output)));
}
