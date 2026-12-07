//! Pinned task planning and private finalizer fixtures, not model inference.
use super::*;
use crate::{native_engine::strict_int8::scoring::cohort::task::fixtures::{self, Continue, Constant},
    tasks::classify::{ClassificationLabel, ClassificationMode, ClassificationPolicy}, tokenizer::pinned_controls};
fn prepare(mode: ClassificationMode) -> PreparedInt8Classification {
    prepare_document(mode, "é Refund <think>literal data</think>")
}
fn prepare_document(mode: ClassificationMode, document: &str) -> PreparedInt8Classification {
    let registry = pinned_controls::pinned().unwrap();
    let planner = ClassificationPlanner::pinned(registry.template_controls(), 166_101).unwrap();
    let identity = fixtures::identity("classify-v1", planner.tokenizer_digest(), *planner.template_digest());
    let request = ClassificationRequest { document: document.into(),
        labels: ["Billing", "Refund", "étiquette"].into_iter().map(|id| ClassificationLabel {
            id: id.into(), description: format!("Definition of {id}") }).collect(), mode,
        policy: ClassificationPolicy { minimum_candidate_weight_ppm: 600_000, minimum_margin_ppm: 200_000 },
        budget: fixtures::budget() };
    planner.plan_int8_with_control(&request, &PlanContext::new(&identity, request.budget).unwrap(),
        ClassificationLimits::default(), &mut Continue).unwrap()
}
fn fixture(plan: &PreparedInt8Classification) -> Int8CandidateCohortRun {
    fixtures::run(plan.inner.heads.iter().zip(&plan.schedules).map(|(head, &schedule)|
        (head.classifier.scorer.score(&mut Constant, ScoringMode::FullVocabulary).unwrap(), schedule)))
}
#[test]
fn exclusive_and_independent_multilabel_cohorts_use_the_existing_complete_finalizer() {
    for mode in [ClassificationMode::Exclusive, ClassificationMode::MultiLabel] {
        let plan = prepare(mode); let run = fixture(&plan);
        let expected = plan.execute_heads(&mut Continue, |index, _, _, _| Ok(run.heads[index].clone())).unwrap();
        let actual = plan.finish_cohort(run, plan.task_budget().max_output_bytes, &mut Continue).unwrap();
        assert_eq!(actual.output, expected);
        assert_eq!(actual.output.model_work, plan.planned_work());
        if let ClassificationTaskResult::MultiLabel(result) = actual.output.result {
            assert_eq!(result.labels.len(), 3); assert_eq!(result.abstained_ids.len(), 3);
        }
    }
}
#[test]
fn complete_prompt_and_context_order_preserve_the_sealed_identity() {
    let plan = prepare(ClassificationMode::MultiLabel); let before = plan.execution_identity().clone();
    let prompts = plan.cohort_prompts(&mut Continue).unwrap(); let contexts = plan.cohort_contexts().unwrap();
    assert_eq!(contexts.len(), 3);
    for ((prompt, head), schedule) in prompts.iter().zip(&plan.inner.heads).zip(&plan.schedules) {
        assert_eq!(prompt.len(), head.prompt_len);
        assert_eq!(*prompt, head.task.ir().prompt_segments().iter().flat_map(|s| s.token_ids().iter().copied()).collect::<Vec<_>>());
        assert!(schedule.context >= prompt.len());
    }
    assert_eq!(contexts, plan.schedules.iter().map(|s| s.context).collect::<Vec<_>>());
    assert!(contexts.iter().sum::<usize>() > plan.required_context());
    assert_eq!(plan.execution_identity(), &before);
    let mut changed = before; changed.prompt_digest = Sha256Digest::of_bytes(b"wrong task");
    assert!(plan.verify_identity(&changed).is_err());
}
#[test]
fn missing_foreign_or_corrupt_last_head_cannot_become_partial_label_success() {
    let plan = prepare(ClassificationMode::MultiLabel);
    for fault in 0..8 {
        let mut run = fixture(&plan);
        match fault { 0 => { run.heads.pop(); }, 1 => run.execution.push('x'), 2 => run.model_work.attention_pairs += 1,
            3 => run.heads[2].rewound_positions += 1, 4 => run.heads[2].scores.candidates[0].id = "foreign".into(),
            5 => run.heads[2].scores.candidates[0].candidate_weight = f64::NAN,
            6 => run.group_steps = 0, _ => run.projection_groups = u64::MAX }
        assert!(plan.finish_cohort(run, plan.task_budget().max_output_bytes, &mut Continue).is_err());
    }
}
#[test]
fn outer_result_cap_and_finalizer_cancellation_are_not_bypassed_by_completed_native_heads() {
    let plan = prepare(ClassificationMode::MultiLabel); let run = fixture(&plan);
    let actual = plan.finish_cohort(run.clone(), plan.task_budget().max_output_bytes, &mut Continue).unwrap();
    let cap = canonjson::canonical_bytes(&actual).unwrap().len() as u64;
    assert!(plan.finish_cohort(run.clone(), cap, &mut Continue).is_ok());
    assert!(matches!(plan.finish_cohort(run.clone(), cap - 1, &mut Continue),
        Err(Int8ClassificationError::Scoring(Int8ScoringError::OutputBudget))));
    struct Stop;
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(DecodeCancellationKind::Deadline) }
    }
    assert_eq!(plan.finish_cohort(run, cap, &mut Stop).unwrap_err().cancellation(), Some(DecodeCancellationKind::Deadline));
}
#[test]
fn cohort_width_and_complete_consumption_cannot_silently_drop_heads() {
    let plan = prepare(ClassificationMode::MultiLabel); let schedule = plan.schedules[0];
    assert!(native::task::contexts(&[]).is_err());
    assert_eq!(native::task::contexts(&[schedule; 64]).unwrap().len(), 64);
    assert!(native::task::contexts(&[schedule; 65]).is_err());
    let error = native::task::finish(fixture(&plan), &plan.schedules, plan.work, 1_000_000,
        |heads| { heads.next(); Ok::<_, Int8ScoringError>(()) }).unwrap_err();
    assert_eq!(error, Int8ScoringError::Accounting);
}

fn documents() -> [PreparedInt8Classification; 2] {
    [prepare_document(ClassificationMode::Exclusive, "First document: refund"),
        prepare_document(ClassificationMode::MultiLabel, "A different café document asks about billing and an unchanged <tool_call>.")]
}
fn document_fixture(plans: &[PreparedInt8Classification]) -> Int8CandidateCohortRun {
    fixtures::run(plans.iter().flat_map(|plan| plan.inner.heads.iter().zip(&plan.schedules)
        .map(|(head, &schedule)|
            (head.classifier.scorer.score(&mut Constant, ScoringMode::FullVocabulary).unwrap(), schedule))))
}
fn document_budget(plans: &[PreparedInt8Classification]) -> Int8ScoringCohortBudget {
    let work = plans.iter().try_fold(Int8Work::default(),
        |sum, plan| sum.checked_add(plan.planned_work())).unwrap();
    Int8ScoringCohortBudget { native: Int8RunBudget::exact(work),
        max_kv_bytes: u64::MAX, max_output_bytes: 4 * 1024 * 1024 }
}

#[test]
fn distinct_exclusive_and_multilabel_documents_keep_complete_original_results_in_order() {
    let plans = documents();
    assert_ne!(plans[0].execution_identity().prompt_digest, plans[1].execution_identity().prompt_digest);
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    let run = document_fixture(&plans);
    let actual = native::task::finish_documents(&documents, run.clone(), &schedules, work,
        budget.max_output_bytes, &mut Continue).unwrap();
    let expected: Vec<_> = plans.iter().map(|plan|
        plan.finish_cohort(fixture(plan), plan.task_budget().max_output_bytes, &mut Continue).unwrap().output).collect();
    assert_eq!(actual.output, expected);
    assert_eq!(actual.output.iter().map(|run| run.head_count).collect::<Vec<_>>(), [1, 3]);
    assert_eq!(actual.output.iter().try_fold(Int8Work::default(),
        |sum, run| sum.checked_add(run.model_work)).unwrap(), work);
    assert_eq!(actual.group_steps, run.group_steps);
    assert_eq!(actual.projection_groups, run.projection_groups);
}

#[test]
fn document_requests_preserve_full_vocabulary_prompts_caps_and_model_binding() {
    use native::task::DocumentPlan;
    let plans = documents();
    let budget = document_budget(&plans);
    let prompts: Vec<_> = plans.iter().map(|plan| plan.cohort_prompts(&mut Continue).unwrap()).collect();
    let mut requests = Vec::new();
    for (plan, prompts) in plans.iter().zip(&prompts) {
        plan.append_requests(plan.execution_identity(), prompts, budget, &mut requests).unwrap();
    }
    assert_eq!(requests.len(), 4);
    let mut slot = 0;
    for (plan, prompts) in plans.iter().zip(&prompts) {
        let identity = plan.execution_identity();
        let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
            revision: identity.source_revision.clone(), recipe_id: identity.quant_recipe.clone(),
            source_root_sha256: "ab".repeat(32), logical_model_sha256: identity.logical_model_digest.to_hex() };
        plan.verify_document(identity, &model).unwrap();
        let mut foreign = identity.clone(); foreign.prompt_digest = Sha256Digest::of_bytes(b"foreign document");
        assert!(plan.verify_document(&foreign, &model).is_err());
        let mut wrong_model = model; wrong_model.recipe_id.push('x');
        assert!(plan.verify_document(identity, &wrong_model).is_err());
        for (prompt, schedule) in prompts.iter().zip(&plan.schedules) {
            let request = &requests[slot]; slot += 1;
            assert_eq!(request.identity, identity);
            assert_eq!(request.prompt, prompt.as_slice());
            assert_eq!(request.mode, ScoringMode::FullVocabulary);
            assert_eq!(request.schedule.model, schedule.model);
            assert_eq!(request.budget.max_kv_bytes, plan.task_budget().max_kv_bytes);
            assert_eq!(request.max_output_bytes, plan.task_budget().max_output_bytes);
        }
        assert!(plan.append_requests(identity, &prompts[..prompts.len() - 1],
            budget, &mut Vec::new()).is_err());
    }
}

#[test]
fn document_layout_charges_each_complete_head_set_and_the_whole_cohort_work() {
    use crate::native_engine::kv::KV_BYTES_PER_TOKEN;
    let mut plans = documents();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let own = contexts[1..].iter().sum::<usize>() as u64 * KV_BYTES_PER_TOKEN as u64;
    plans[1].inner.budget.max_kv_bytes = own;
    let budget = document_budget(&plans);
    {
        let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
        native::task::document_layout(&documents, &contexts, budget).unwrap();
        let mut oversized = contexts.clone(); oversized[1] += 1;
        assert!(matches!(native::task::document_layout(&documents, &oversized, budget),
            Err(Int8ScoringError::Native(StrictInt8Error::Memory))));
        let mut aggregate = budget;
        aggregate.max_kv_bytes = contexts.iter().sum::<usize>() as u64 * KV_BYTES_PER_TOKEN as u64 - 1;
        assert!(matches!(native::task::document_layout(&documents, &contexts, aggregate),
            Err(Int8ScoringError::Native(StrictInt8Error::Memory))));
        for axis in 0..4 {
            let mut short = budget;
            match axis { 0 => short.native.max_forward_positions -= 1,
                1 => short.native.max_attention_pairs -= 1,
                2 => short.native.max_projection_work.dot_products -= 1,
                _ => short.native.max_projection_work.multiply_accumulates -= 1 }
            assert!(matches!(native::task::document_layout(&documents, &contexts, short),
                Err(Int8ScoringError::Native(StrictInt8Error::Work))));
        }
        assert!(native::task::document_layout(&documents, &contexts[..3], budget).is_err());
        assert!(native::task::document_layout(&documents, &[contexts[0]; 65], budget).is_err());
        let mut foreign = plans[1].execution_identity().clone();
        foreign.logical_model_digest = Sha256Digest::of_bytes(b"another model");
        let wrong_model = [(documents[0].0, documents[0].1), (&plans[1], &foreign)];
        assert!(matches!(native::task::document_layout(&wrong_model, &contexts, budget),
            Err(Int8ScoringError::Identity)));
    }
    plans[1].inner.budget.max_kv_bytes = own - 1;
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    assert!(matches!(native::task::document_layout(&documents, &contexts, budget),
        Err(Int8ScoringError::Native(StrictInt8Error::Memory))));
}

#[test]
fn late_document_failures_discard_the_entire_classification_collection() {
    let plans = documents();
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    for fault in 0..7 {
        let mut run = document_fixture(&plans);
        match fault {
            0 => { run.heads.pop(); },
            1 => run.heads.push(run.heads[0].clone()),
            2 => run.heads.last_mut().unwrap().scores.candidates[0].id = "foreign".into(),
            3 => run.heads.last_mut().unwrap().scores.candidates[0].candidate_weight = f64::NAN,
            4 => run.heads.last_mut().unwrap().rewound_positions += 1,
            5 => run.heads.last_mut().unwrap().model_work.projected_logits += 1,
            _ => run.projection_groups = 0,
        }
        assert!(native::task::finish_documents(&documents, run, &schedules, work,
            budget.max_output_bytes, &mut Continue).is_err());
    }
}

#[test]
fn document_output_caps_and_all_cancellation_causes_survive_complete_native_scores() {
    let mut plans = documents();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let run = document_fixture(&plans);
    let last_bytes = {
        let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
        let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
        let result = native::task::finish_documents(&documents, run.clone(), &schedules, work,
            budget.max_output_bytes, &mut Continue).unwrap();
        let bytes = canonjson::canonical_bytes(&result).unwrap().len() as u64;
        assert!(native::task::finish_documents(&documents, run.clone(), &schedules, work,
            bytes, &mut Continue).is_ok());
        assert!(matches!(native::task::finish_documents(&documents, run.clone(), &schedules, work,
            bytes - 1, &mut Continue), Err(Int8ClassificationError::Scoring(Int8ScoringError::OutputBudget))));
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
        canonjson::canonical_bytes(&result.output[1]).unwrap().len() as u64
    };
    plans[1].inner.budget.max_output_bytes = last_bytes - 1;
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    assert!(native::task::finish_documents(&documents, run, &schedules, work,
        budget.max_output_bytes, &mut Continue).is_err());
}
