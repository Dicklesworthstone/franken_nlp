//! Complete question/source and hierarchy receipts stay owned through the join.
use super::*;
use crate::tokenizer::untrusted::{SafeBpeLimits, SafeBpeWorkLimits};

fn config() -> SourceMapConfig<SourceQuestionSynthesis> { super::super::super::tests::config() }
fn planner() -> SourceTaskPlanner {
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    SourceTaskPlanner::pinned(controls.template_controls(), 166_101).unwrap()
}

#[test]
fn hierarchy_funds_every_retained_native_transcript_and_complete_verifier() {
    let mut c = config();
    let one = Hierarchy(QuestionHierarchyLimits { max_passes: 1, max_levels: 1, ..QuestionHierarchyLimits::default() });
    let many = Hierarchy(QuestionHierarchyLimits { max_passes: 4, max_levels: 3, ..QuestionHierarchyLimits::default() });
    assert_eq!(many.output_tokens(&c, 2).unwrap(), 6 * u64::from(c.budget.max_output_tokens));
    assert!(many.workspace_bytes(&c, 5).unwrap() > one.workspace_bytes(&c, 5).unwrap());
    assert!(many.workspace_bytes(&c, 5).unwrap() > many.workspace_bytes(&c, 2).unwrap());
    let before = many.workspace_bytes(&c, 5).unwrap();
    c.task.question.verification.max_matches += 23;
    assert!(many.workspace_bytes(&c, 5).unwrap() > before);
    let invalid = Hierarchy(QuestionHierarchyLimits { max_passes: 0, ..QuestionHierarchyLimits::default() });
    assert!(invalid.output_tokens(&c, 2).is_err()); assert!(invalid.workspace_bytes(&c, 5).is_err());
    c.budget.max_output_bytes = u64::MAX;
    assert!(many.workspace_bytes(&c, 5).is_err());
}

#[test]
fn complete_question_capacity_and_original_shared_encoder_coexist_with_hierarchy() {
    let mut c = config(); let mode = Hierarchy(QuestionHierarchyLimits::default());
    let mut question = String::with_capacity(8192); question.push_str("Who?");
    c.task.question.question = question;
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096,
        max_output_tokens: 4096, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    let work = SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 30 };
    let compact = planner().with_map_document_encoding(policy.clone(), work).unwrap();
    assert_eq!(mode.input_bytes(&c, 65_536, &compact).unwrap(), 65_536 + c.preparation_reserve_bytes
        + c.task.question.question.capacity() as u64 + compact.map_document_encoding_workspace_bytes().unwrap());
    assert!(mode.input_bytes(&c, 65_536, &planner().with_document_encoding(policy).unwrap()).is_err());
    let row = requirements(c.native).unwrap(); c.budget.max_kv_bytes = row.kv_bytes;
    c.mapping.reduction.map_batch_chunks = 2; let original = c.budget;
    assert_eq!(c.synthesis_cohort_requirements().unwrap().native.kv_bytes, 2 * row.kv_bytes);
    assert_eq!(c.budget, original);
    c.budget.max_kv_bytes -= 1; assert!(c.synthesis_cohort_requirements().is_err());
}

#[test]
fn question_hierarchy_results_cross_the_physical_team_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Int8QuestionHierarchyCohortRun>();
    send::<HostedOutput<Int8QuestionHierarchyCohortRun>>();
    send::<HostedInt8TeamResult<Int8QuestionHierarchyCohortRun>>();
    let _ = NlpEngine::synthesize_int8_document_answer_hierarchical_cohorts;
    let _ = NlpEngine::synthesize_int8_document_answer_hierarchical_cohorts_with_threads;
}
