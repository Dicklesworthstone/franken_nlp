//! Pinned pairwise/rubric/evidence finalizers; synthetic logits are not truth evidence.
use super::*;
use crate::{native_engine::strict_int8::scoring::cohort::task::fixtures::{self, Constant},
    tasks::judge::{PairwisePolicy, RubricPolicy, RubricDefinition, RubricCriterion, FaithfulnessPolicy},
    tokenizer::pinned_controls};
fn requests() -> Vec<JudgeRequest> {
    vec![JudgeRequest::Pairwise { criterion: "Accuracy".into(), a: "café <think>".into(), b: "other".into(),
        policy: PairwisePolicy { minimum_margin_milli: 100, maximum_order_disagreement_milli: 20000 }, budget: fixtures::budget() },
        JudgeRequest::Rubric { document: "Example text".into(), rubric: RubricDefinition { schema_version: 1,
            revision: "local-v1".into(), declared_origin_digest: Sha256Digest::of_bytes(b"declared"), scale_maximum: 5,
            criteria: vec![RubricCriterion { id: "style".into(), description: "Clear prose".into(), weight: 1 },
                RubricCriterion { id: "accuracy".into(), description: "Accurate claims".into(), weight: 3 }] },
            policy: RubricPolicy { minimum_peak_weight_ppm: 0, maximum_normalized_entropy_ppm: 900000 }, budget: fixtures::budget() },
        JudgeRequest::Faithfulness { source: "Alice left. Bob stayed. café closed.".into(), claim: "Alice left.".into(),
            policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 600000, minimum_margin_milli: 100,
                evidence_window_bytes: 16, max_evidence_windows: 8, max_evidence_spans: 8 }, budget: fixtures::budget() }]
}
fn prepare(request: &JudgeRequest) -> PreparedInt8Judge {
    let registry = pinned_controls::pinned().unwrap();
    let planner = JudgePlanner::pinned(registry.template_controls(), 166_101).unwrap();
    let identity = fixtures::identity("judge-v1", planner.tokenizer_digest(), *planner.template_digest());
    planner.plan_int8_with_control(request, &PlanContext::new(&identity, request.budget()).unwrap(),
        JudgeLimits::default(), &mut fixtures::Continue).unwrap()
}
fn fixture(plan: &PreparedInt8Judge) -> Int8CandidateCohortRun {
    fixtures::run(plan.inner.executable.bundle().heads.iter().zip(&plan.schedules).map(|(head, &schedule)|
        (head.scorer.score(&mut Constant, ScoringMode::FullVocabulary).unwrap(), schedule)))
}
#[test]
fn both_orders_all_rubric_criteria_and_all_evidence_heads_use_the_original_finalizer() {
    for request in requests() {
        let plan = prepare(&request); let run = fixture(&plan);
        let expected = plan.evaluate_heads(&mut fixtures::Continue, |index, _, _, _| Ok(run.heads[index].clone())).unwrap();
        let result = plan.finish_cohort(run, plan.max_result_bytes(), &mut fixtures::Continue).unwrap();
        assert_eq!(result.output, expected); assert!(result.output.head_count >= 2);
        if let JudgeResult::Faithfulness(result) = result.output.result {
            assert!(result.windows.len() > 1); assert_eq!(result.heads.len(), result.windows.len() + 1);
        }
    }
}
#[test]
fn raw_evidence_and_canonical_head_order_are_not_changed_by_cohort_geometry() {
    for request in requests() {
        let plan = prepare(&request); let identity = plan.execution_identity().clone();
        let prompts = plan.cohort_prompts(&mut fixtures::Continue).unwrap(); let contexts = plan.cohort_contexts().unwrap();
        assert_eq!(contexts.len(), plan.head_count());
        for (prompt, head) in prompts.iter().zip(&plan.inner.executable.bundle().heads) {
            assert_eq!(prompt.len(), head.prompt_len);
            assert_eq!(*prompt, head.ir.prompt_segments().iter().flat_map(|s| s.token_ids().iter().copied()).collect::<Vec<_>>());
        }
        assert_eq!(plan.execution_identity(), &identity);
        assert!(contexts.iter().sum::<usize>() > plan.required_context());
    }
}
#[test]
fn missing_or_corrupt_later_judgment_head_never_becomes_partial_success() {
    for request in requests() {
        let plan = prepare(&request);
        for fault in 0..5 {
            let mut run = fixture(&plan);
            match fault { 0 => { run.heads.pop(); }, 1 => run.heads.last_mut().unwrap().rewound_positions += 1,
                2 => run.heads.last_mut().unwrap().scores.candidates[0].id = "foreign".into(),
                3 => run.heads.last_mut().unwrap().scores.candidates[0].candidate_weight = f64::NAN,
                _ => run.model_work.projections.multiply_accumulates += 1 }
            assert!(plan.finish_cohort(run, plan.max_result_bytes(), &mut fixtures::Continue).is_err());
        }
    }
}
#[test]
fn complete_judgment_outer_bytes_and_finalizer_cancellation_remain_enforced() {
    let request = requests().remove(0); let plan = prepare(&request); let run = fixture(&plan);
    let result = plan.finish_cohort(run.clone(), plan.max_result_bytes(), &mut fixtures::Continue).unwrap();
    let bytes = crate::canonjson::canonical_bytes(&result).unwrap().len() as u64;
    assert!(plan.finish_cohort(run.clone(), bytes, &mut fixtures::Continue).is_ok());
    assert!(matches!(plan.finish_cohort(run.clone(), bytes - 1, &mut fixtures::Continue),
        Err(Int8JudgeError::Scoring(Int8ScoringError::OutputBudget))));
    struct Stop;
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(DecodeCancellationKind::Deadline) }
    }
    assert_eq!(plan.finish_cohort(run, bytes, &mut Stop).unwrap_err().cancellation(), Some(DecodeCancellationKind::Deadline));
}

fn document_fixture(plans: &[PreparedInt8Judge]) -> Int8CandidateCohortRun {
    fixtures::run(plans.iter().flat_map(|plan| plan.inner.executable.bundle().heads.iter()
        .zip(&plan.schedules).map(|(head, &schedule)|
            (head.scorer.score(&mut Constant, ScoringMode::FullVocabulary).unwrap(), schedule))))
}
fn document_budget(plans: &[PreparedInt8Judge]) -> Int8ScoringCohortBudget {
    let work = plans.iter().try_fold(Int8Work::default(), |sum, plan| sum.checked_add(plan.planned_work())).unwrap();
    Int8ScoringCohortBudget { native: Int8RunBudget::exact(work), max_kv_bytes: u64::MAX, max_output_bytes: 4 * 1024 * 1024 }
}

#[test]
fn independent_complete_judgments_share_one_native_handoff_and_keep_original_finalizers() {
    let plans: Vec<_> = requests().iter().map(prepare).collect();
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    let actual = native::task::finish_documents(&documents, document_fixture(&plans),
        &schedules, work, budget.max_output_bytes, &mut fixtures::Continue).unwrap();
    let expected: Vec<_> = plans.iter().map(|plan| {
        let run = fixture(plan);
        plan.evaluate_heads(&mut fixtures::Continue, |index, _, _, _| Ok(run.heads[index].clone())).unwrap()
    }).collect();
    assert_eq!(actual.output, expected);
    assert_eq!(schedules.len(), plans.iter().map(PreparedInt8Judge::head_count).sum::<usize>());
    assert_eq!(actual.output.iter().map(|run| run.model_work.forward_positions).sum::<u64>(), work.forward_positions);
}

#[test]
fn complete_document_layout_charges_simultaneous_heads_resident_capacity_and_every_native_axis() {
    use crate::native_engine::kv::KV_BYTES_PER_TOKEN;
    let requests = requests();
    let mut plans: Vec<_> = requests[..2].iter().map(prepare).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let document_kv = contexts[..plans[0].head_count()].iter().sum::<usize>() as u64 * KV_BYTES_PER_TOKEN as u64;
    assert!(contexts[..plans[0].head_count()].iter().all(|&n| (n as u64) * KV_BYTES_PER_TOKEN as u64 < document_kv));
    plans[0].budget.max_kv_bytes = document_kv - 1;
    let budget = document_budget(&plans);
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    assert!(matches!(native::task::document_layout(&documents, &contexts, budget),
        Err(Int8ScoringError::Native(StrictInt8Error::Memory))));
    drop(documents);
    plans[0].budget.max_kv_bytes = document_kv;
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    native::task::document_layout(&documents, &contexts, budget).unwrap();
    let mut resident = contexts.clone(); resident[0] += 1;
    assert!(matches!(native::task::document_layout(&documents, &resident, budget),
        Err(Int8ScoringError::Native(StrictInt8Error::Memory))));
    let mut short = budget;
    short.max_kv_bytes = contexts.iter().sum::<usize>() as u64 * KV_BYTES_PER_TOKEN as u64 - 1;
    assert!(native::task::document_layout(&documents, &contexts, short).is_err());
    for axis in 0..4 {
        let mut short = budget;
        match axis { 0 => short.native.max_forward_positions -= 1,
            1 => short.native.max_attention_pairs -= 1,
            2 => short.native.max_projection_work.dot_products -= 1,
            _ => short.native.max_projection_work.multiply_accumulates -= 1 }
        assert!(matches!(native::task::document_layout(&documents, &contexts, short),
            Err(Int8ScoringError::Native(StrictInt8Error::Work))), "axis {axis}");
    }
    assert!(native::task::document_layout(&documents, &contexts[..contexts.len() - 1], budget).is_err());
    let mut invalid = contexts.clone(); invalid[0] = usize::MAX;
    assert!(native::task::document_layout(&documents, &invalid, budget).is_err());
    let mut foreign = plans[1].execution_identity().clone();
    foreign.packing_set_digest = Sha256Digest::of_bytes(b"different-model-packing");
    let foreign = [(documents[0].0, documents[0].1), (documents[1].0, &foreign)];
    assert!(matches!(native::task::document_layout(&foreign, &contexts, budget), Err(Int8ScoringError::Identity)));
}

#[test]
fn corrupt_later_document_heads_are_atomic_failures() {
    let plans: Vec<_> = requests().iter().map(prepare).collect();
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    for fault in 0..7 {
        let mut run = document_fixture(&plans);
        match fault {
            0 => { run.heads.pop(); },
            1 => run.heads.push(run.heads[0].clone()),
            2 => run.heads.last_mut().unwrap().rewound_positions += 1,
            3 => run.heads.last_mut().unwrap().scores.candidates[0].id = "foreign".into(),
            4 => run.heads.last_mut().unwrap().scores.candidates[0].candidate_weight = f64::NAN,
            5 => run.heads.last_mut().unwrap().model_work.projected_logits += 1,
            _ => run.projection_groups = 0,
        }
        assert!(native::task::finish_documents(&documents, run, &schedules, work,
            budget.max_output_bytes, &mut fixtures::Continue).is_err(), "fault {fault}");
    }
}

#[test]
fn complete_documents_keep_exact_output_caps_and_every_cancellation_cause() {
    let plans: Vec<_> = requests().iter().map(prepare).collect();
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    let run = document_fixture(&plans);
    let output = native::task::finish_documents(&documents, run.clone(), &schedules, work,
        budget.max_output_bytes, &mut fixtures::Continue).unwrap();
    let bytes = crate::canonjson::canonical_bytes(&output).unwrap().len() as u64;
    assert!(native::task::finish_documents(&documents, run.clone(), &schedules, work,
        bytes, &mut fixtures::Continue).is_ok());
    assert!(matches!(native::task::finish_documents(&documents, run.clone(), &schedules, work,
        bytes - 1, &mut fixtures::Continue), Err(Int8JudgeError::Scoring(Int8ScoringError::OutputBudget))));
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert_eq!(native::task::finish_documents(&documents, run.clone(), &schedules, work,
            bytes, &mut Stop(cause)).unwrap_err().cancellation(), Some(cause));
    }
}

#[test]
fn simultaneous_task_workspace_refuses_invalid_width_bytes_and_overflow() {
    let mut work = Int8Work::default(); work.forward_positions = 17;
    assert_eq!(native::required_task_workspace_bytes(work, 3, 1000).unwrap(), 17 * 64 + 1000 * 8 + 3 * 65536);
    for heads in [0, 65, usize::MAX] { assert!(native::required_task_workspace_bytes(work, heads, 1000).is_err()); }
    for bytes in [0, 64 * 1024 * 1024 + 1, u64::MAX] {
        assert!(native::required_task_workspace_bytes(work, 3, bytes).is_err());
    }
    work.forward_positions = u64::MAX;
    assert!(native::required_task_workspace_bytes(work, 3, 1000).is_err());
}
