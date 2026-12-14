//! Model-free complete-question/evidence ownership and memory contracts.
use super::*;
use crate::{
    native_engine::lmhead::NANBEIGE_VOCAB_SIZE,
    tokenizer::untrusted::{SafeBpeLimits, SafeBpeWorkLimits},
    validation::grounded_fields::{SourceFieldEvidence, VerifiedSourceSpan},
};

fn config() -> SourceMapConfig<SourceQuestionSynthesis> { super::super::tests::config() }
fn planner() -> SourceTaskPlanner {
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    SourceTaskPlanner::pinned(controls.template_controls(), 166_101).unwrap()
}

#[test]
fn custom_discovery_verification_is_additional_to_complete_synthesis_evidence() {
    let mut c = config();
    c.task.question.verification = GroundingBudget {
        max_fields: 512, max_matches: 8192, max_scan_steps: 1 << 25 };
    let chunks = 3;
    let v = c.task.question.verification;
    let verification = v.max_fields as u64 * std::mem::size_of::<SourceFieldEvidence>() as u64
        + 2 * v.max_matches as u64 * std::mem::size_of::<VerifiedSourceSpan>() as u64;
    let evidence = synthesis_bytes(c.task.limits, v, c.budget.max_output_bytes,
        u64::from(c.budget.max_output_tokens)).unwrap();
    assert_eq!(Question.workspace_bytes(&c, chunks).unwrap(),
        reduction_bytes(&c, chunks).unwrap() + verification + evidence);
    let original = Question.workspace_bytes(&c, chunks).unwrap();
    c.task.question.verification.max_fields += 17;
    assert_eq!(Question.workspace_bytes(&c, chunks).unwrap() - original,
        17 * std::mem::size_of::<SourceFieldEvidence>() as u64);
    let original = Question.workspace_bytes(&c, chunks).unwrap();
    c.task.question.verification.max_matches += 23;
    assert_eq!(Question.workspace_bytes(&c, chunks).unwrap() - original,
        23 * (2 * std::mem::size_of::<VerifiedSourceSpan>() as u64 + 64));
}

#[test]
fn final_answer_is_tokenless_but_all_logical_discovery_chunks_stay_funded() {
    let c = config();
    assert_eq!(Question.output_tokens(&c, 3).unwrap(), 0);
    assert!(Question.workspace_bytes(&c, 3).unwrap() > Question.workspace_bytes(&c, 1).unwrap());
    assert!(Question.workspace_bytes(&c, 0).is_err());
    assert!(Question.workspace_bytes(&c, c.mapping.chunks.max_chunks + 1).is_err());
    let mut bad = config();
    bad.budget.max_output_bytes = u64::MAX;
    assert!(Question.workspace_bytes(&bad, 3).is_err());
}

#[test]
fn question_capacity_and_one_cumulative_encoder_coexist_with_evidence() {
    let mut c = config();
    let mut question = String::with_capacity(8192);
    question.push_str("Who?");
    c.task.question.question = question;
    let byte = planner();
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096,
        max_output_tokens: 4096, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    let work = SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 30 };
    let compact = planner().with_map_document_encoding(policy.clone(), work).unwrap();
    let capacity = 65_536;
    assert_eq!(Question.input_bytes(&c, capacity, &byte).unwrap(),
        capacity as u64 + c.preparation_reserve_bytes + c.task.question.question.capacity() as u64);
    assert_eq!(Question.input_bytes(&c, capacity, &compact).unwrap()
            - Question.input_bytes(&c, capacity, &byte).unwrap(),
        compact.map_document_encoding_workspace_bytes().unwrap());
    let unbudgeted = planner().with_document_encoding(policy).unwrap();
    assert!(Question.input_bytes(&c, capacity, &unbudgeted).is_err());
    c.preparation_reserve_bytes = u64::MAX;
    assert!(Question.input_bytes(&c, capacity, &compact).is_err());
}

#[test]
fn selected_discovery_never_renews_question_work_or_full_continuation_authority() {
    let mut c = config();
    let planner = planner();
    c.mapping.max_model_work.projected_logits = NANBEIGE_VOCAB_SIZE as u64 - 1;
    assert!(matches!(Question.validate(&c, 10, 1024, &planner),
        Err(HostedError::Limits("source map full-vocabulary work"))));
    c.mapping.max_model_work.projected_logits = NANBEIGE_VOCAB_SIZE as u64;
    Question.validate(&c, 10, 1024, &planner).unwrap();
    let row = requirements(c.native).unwrap();
    c.budget.max_kv_bytes = row.kv_bytes;
    c.mapping.reduction.map_batch_chunks = 2;
    let original = c.budget;
    assert_eq!(c.synthesis_cohort_requirements().unwrap().native.kv_bytes, 2 * row.kv_bytes);
    assert_eq!(c.budget, original);
    c.budget.max_kv_bytes -= 1;
    assert!(c.synthesis_cohort_requirements().is_err());
}

#[test]
fn public_question_cohort_results_cross_the_physical_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Int8QuestionSynthesisCohortRun>();
    send::<HostedOutput<Int8QuestionSynthesisCohortRun>>();
    send::<HostedInt8TeamResult<Int8QuestionSynthesisCohortRun>>();
    let _ = NlpEngine::synthesize_int8_document_answer_cohorts;
    let _ = NlpEngine::synthesize_int8_document_answer_cohorts_with_threads;
}
