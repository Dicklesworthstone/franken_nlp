//! Synthetic score handoff through the pinned complete sentiment finalizer.
use super::*;
use crate::{native_engine::{lmhead::scoring::SequenceScoreRule,
    strict_int8::scoring::cohort::task::fixtures::{self, Continue, Constant}},
    tasks::sentiment::{SentimentAxis, SentimentOptions, SentimentPolicy}, tokenizer::pinned_controls};
fn prepare(mode: ScoringMode) -> PreparedInt8Sentiment {
    prepare_document(mode, "é private <tool_call> 上海", &SentimentAxis::ALL)
}
fn prepare_document(mode: ScoringMode, document: &str, axes: &[SentimentAxis]) -> PreparedInt8Sentiment {
    let registry = pinned_controls::pinned().unwrap();
    let planner = SentimentPlanner::pinned(registry.template_controls(), SentimentOptions { mode,
        eos_token_id: 166_101, policy: SentimentPolicy { minimum_peak_weight_ppm: 0, maximum_normalized_entropy_ppm: 1_000_000 } }).unwrap();
    let identity = fixtures::identity("sentiment-v1", planner.tokenizer_digest(), *planner.template_digest());
    let request = SentimentRequest { document: document.into(), axes: axes.to_vec(), budget: fixtures::budget() };
    planner.plan_int8_with_control(&request, &PlanContext::new(&identity, request.budget).unwrap(),
        SentimentLimits::default(), &mut Continue).unwrap()
}
fn fixture(plan: &PreparedInt8Sentiment) -> Int8CandidateCohortRun {
    fixtures::run(plan.inner.heads.iter().zip(&plan.schedules).map(|(head, &schedule)|
        (head.scorer.score(&mut Constant, plan.inner.options.mode).unwrap(), schedule)))
}
#[test]
fn all_five_score_spaces_keep_each_axis_complete_and_independently_normalized() {
    for mode in [ScoringMode::FullVocabulary, ScoringMode::TrieConditional,
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::SumLogits },
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::MeanLogits },
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::TerminalLogit }] {
        let plan = prepare(mode); let run = fixture(&plan); let mut heads = run.heads.clone().into_iter();
        let expected = plan.execute_heads(&mut Continue, |_, _, _, _| Ok(heads.next().unwrap())).unwrap();
        let result = plan.finish_cohort(run, plan.max_result_bytes(), &mut Continue).unwrap();
        assert_eq!(result.output, expected); assert_eq!(result.output.result.dimensions.len(), 4);
        for dimension in &result.output.result.dimensions {
            assert_eq!(dimension.scores.candidates.len(), 5);
            assert!((dimension.scores.candidates.iter().map(|c| c.candidate_weight).sum::<f64>() - 1.0).abs() < 1e-10);
            assert_eq!(dimension.scores.full_vocab_denominators_computed, mode == ScoringMode::FullVocabulary);
        }
    }
}
#[test]
fn cohort_geometry_and_flat_prompts_are_exact_without_identity_rewrites() {
    let plan = prepare(ScoringMode::FullVocabulary); let identity = plan.execution_identity().clone();
    let prompts = plan.cohort_prompts(&mut Continue).unwrap(); let contexts = plan.cohort_contexts().unwrap();
    assert_eq!(contexts.len(), 4);
    for ((prompt, head), context) in prompts.iter().zip(&plan.inner.heads).zip(contexts) {
        assert_eq!(prompt.len(), head.prompt_len); assert!(context >= prompt.len());
        assert_eq!(*prompt, head.ir.prompt_segments().iter().flat_map(|s| s.token_ids().iter().copied()).collect::<Vec<_>>());
    }
    assert_eq!(plan.execution_identity(), &identity);
}
#[test]
fn failed_or_foreign_final_axis_is_not_an_abstention_or_partial_response() {
    let plan = prepare(ScoringMode::TrieConditional);
    for fault in 0..5 {
        let mut run = fixture(&plan);
        match fault { 0 => { run.heads.pop(); }, 1 => run.heads[3].model_work.projected_logits += 1,
            2 => run.heads[3].scores.candidates[0].id = "foreign-axis".into(),
            3 => run.heads[3].scores.candidates[0].sequence_score = f64::INFINITY, _ => run.heads[3].rewound_positions += 1 }
        assert!(plan.finish_cohort(run, plan.max_result_bytes(), &mut Continue).is_err());
    }
}
#[test]
fn sentiment_final_envelope_retains_exact_output_budget_and_cancellation() {
    let plan = prepare(ScoringMode::TrieConditional); let run = fixture(&plan);
    let result = plan.finish_cohort(run.clone(), plan.max_result_bytes(), &mut Continue).unwrap();
    let bytes = canonjson::canonical_bytes(&result).unwrap().len() as u64;
    assert!(plan.finish_cohort(run.clone(), bytes, &mut Continue).is_ok());
    assert!(matches!(plan.finish_cohort(run.clone(), bytes - 1, &mut Continue),
        Err(Int8SentimentError::Scoring(Int8ScoringError::OutputBudget))));
    struct Stop;
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(DecodeCancellationKind::User) }
    }
    assert_eq!(plan.finish_cohort(run, bytes, &mut Stop).unwrap_err().cancellation(), Some(DecodeCancellationKind::User));
}

fn documents() -> Vec<PreparedInt8Sentiment> {
    [ScoringMode::FullVocabulary, ScoringMode::TrieConditional,
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::SumLogits },
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::MeanLogits },
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::TerminalLogit }]
        .into_iter().enumerate().map(|(index, mode)|
            prepare_document(mode, &format!("Original document {index}: café <think>{}", "more text ".repeat(index)),
                &SentimentAxis::ALL[..index % 4 + 1])).collect()
}
fn document_fixture(plans: &[PreparedInt8Sentiment]) -> Int8CandidateCohortRun {
    fixtures::run(plans.iter().flat_map(|plan| plan.inner.heads.iter().zip(&plan.schedules)
        .map(move |(head, &schedule)|
            (head.scorer.score(&mut Constant, plan.inner.options.mode).unwrap(), schedule))))
}
fn document_budget(plans: &[PreparedInt8Sentiment]) -> Int8ScoringCohortBudget {
    let work = plans.iter().try_fold(Int8Work::default(),
        |sum, plan| sum.checked_add(plan.planned_work())).unwrap();
    Int8ScoringCohortBudget { native: Int8RunBudget::exact(work),
        max_kv_bytes: u64::MAX, max_output_bytes: 4 * 1024 * 1024 }
}

#[test]
fn distinct_documents_keep_all_five_score_spaces_and_ragged_axis_boundaries() {
    let plans = documents();
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let budget = document_budget(&plans);
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    let run = document_fixture(&plans);
    let actual = native::task::finish_documents(&documents, run.clone(), &schedules, work,
        budget.max_output_bytes, &mut Continue).unwrap();
    let expected: Vec<_> = plans.iter().map(|plan|
        plan.finish_cohort(fixture(plan), plan.max_result_bytes(), &mut Continue).unwrap().output).collect();
    assert_eq!(actual.output, expected);
    assert_eq!(actual.output.iter().map(|run| run.head_count).collect::<Vec<_>>(), [1, 2, 3, 4, 1]);
    assert_eq!(actual.group_steps, run.group_steps);
    assert_eq!(actual.projection_groups, run.projection_groups);
    assert_eq!(actual.output.iter().try_fold(Int8Work::default(),
        |sum, run| sum.checked_add(run.model_work)).unwrap(), work);
    for (plan, output) in plans.iter().zip(&actual.output) {
        for dimension in &output.result.dimensions {
            assert_eq!(dimension.scores.candidates.len(), 5);
            assert!((dimension.scores.candidates.iter().map(|candidate| candidate.candidate_weight).sum::<f64>() - 1.0).abs() < 1e-10);
            assert_eq!(dimension.scores.full_vocab_denominators_computed,
                plan.inner.options.mode == ScoringMode::FullVocabulary);
        }
    }
    assert!(plans.windows(2).all(|pair|
        pair[0].execution_identity().prompt_digest != pair[1].execution_identity().prompt_digest));
}

#[test]
fn compiled_document_requests_bind_each_original_mode_prompt_model_and_limit() {
    use native::task::DocumentPlan;
    let plans = documents();
    let budget = document_budget(&plans);
    let prompts: Vec<_> = plans.iter().map(|plan| plan.cohort_prompts(&mut Continue).unwrap()).collect();
    let mut requests = Vec::new();
    for (plan, prompts) in plans.iter().zip(&prompts) {
        plan.append_requests(plan.execution_identity(), prompts, budget, &mut requests).unwrap();
    }
    assert_eq!(requests.len(), 11);
    let mut slot = 0;
    for (plan, prompts) in plans.iter().zip(&prompts) {
        let identity = plan.execution_identity();
        let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
            revision: identity.source_revision.clone(), recipe_id: identity.quant_recipe.clone(),
            source_root_sha256: "ab".repeat(32), logical_model_sha256: identity.logical_model_digest.to_hex() };
        plan.verify_document(identity, &model).unwrap();
        let mut foreign = identity.clone(); foreign.prompt_digest = Sha256Digest::of_bytes(b"other document");
        assert!(plan.verify_document(&foreign, &model).is_err());
        let mut wrong_model = model; wrong_model.logical_model_sha256 = "cd".repeat(32);
        assert!(plan.verify_document(identity, &wrong_model).is_err());
        for (prompt, schedule) in prompts.iter().zip(&plan.schedules) {
            let request = &requests[slot]; slot += 1;
            assert_eq!(request.identity, identity);
            assert_eq!(request.prompt, prompt.as_slice());
            assert_eq!(request.mode, plan.inner.options.mode);
            assert_eq!(request.schedule.model, schedule.model);
            assert_eq!(request.budget.max_kv_bytes, plan.task_budget().max_kv_bytes);
            assert_eq!(request.max_output_bytes, plan.max_result_bytes());
        }
        assert!(plan.append_requests(identity, &prompts[..prompts.len() - 1],
            budget, &mut Vec::new()).is_err());
    }
}

#[test]
fn document_axis_admission_keeps_original_kv_caps_and_every_aggregate_work_axis() {
    use crate::native_engine::kv::KV_BYTES_PER_TOKEN;
    let mut plans = documents();
    let contexts: Vec<_> = plans.iter().flat_map(|plan| plan.cohort_contexts().unwrap()).collect();
    let start = plans[..3].iter().map(PreparedInt8Sentiment::head_count).sum::<usize>();
    let end = start + plans[3].head_count();
    let own = contexts[start..end].iter().sum::<usize>() as u64 * KV_BYTES_PER_TOKEN as u64;
    plans[3].budget.max_kv_bytes = own;
    let budget = document_budget(&plans);
    {
        let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
        native::task::document_layout(&documents, &contexts, budget).unwrap();
        let mut oversized = contexts.clone(); oversized[start] += 1;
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
        assert!(native::task::document_layout(&documents, &contexts[..contexts.len() - 1], budget).is_err());
        assert!(native::task::document_layout(&documents, &[contexts[0]; 65], budget).is_err());
    }
    plans[3].budget.max_kv_bytes = own - 1;
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    assert!(matches!(native::task::document_layout(&documents, &contexts, budget),
        Err(Int8ScoringError::Native(StrictInt8Error::Memory))));
}

#[test]
fn corrupt_final_document_axis_never_becomes_partial_collection_or_abstention() {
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
            2 => run.heads.last_mut().unwrap().scores.candidates[0].id = "foreign-axis".into(),
            3 => run.heads.last_mut().unwrap().scores.candidates[0].sequence_score = f64::INFINITY,
            4 => run.heads.last_mut().unwrap().model_work.projected_logits += 1,
            5 => run.heads.last_mut().unwrap().rewound_positions += 1,
            _ => run.group_steps = 0,
        }
        assert!(native::task::finish_documents(&documents, run, &schedules, work,
            budget.max_output_bytes, &mut Continue).is_err());
    }
}

#[test]
fn complete_document_and_collection_output_caps_and_all_stops_remain_authoritative() {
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
            bytes - 1, &mut Continue), Err(Int8SentimentError::Scoring(Int8ScoringError::OutputBudget))));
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
        canonjson::canonical_bytes(result.output.last().unwrap()).unwrap().len() as u64
    };
    plans.last_mut().unwrap().inner.max_output_bytes = last_bytes - 1;
    let documents: Vec<_> = plans.iter().map(|plan| (plan, plan.execution_identity())).collect();
    let (schedules, work) = native::task::document_layout(&documents, &contexts, budget).unwrap();
    assert!(native::task::finish_documents(&documents, run, &schedules, work,
        budget.max_output_bytes, &mut Continue).is_err());
}
