//! Real model-bound preparation, retained private inputs and population
//! authority. These definitions do not fabricate native output or quality.
use super::*;
use crate::{
    batch::source::grouped_int4::document::semantic::{tests as document_fixture,
        corpus::tests as fixed_fixture},
    native_engine::{decode::DecodeCancellationKind, portable_int8::ProjectionWork},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls},
};

pub(crate) const SOURCE: &str = "Alice met βob.\r\nCarol met Dave. Café 上海 😀 <think> stays literal.";
pub(crate) const FIRST: &str = "Who met Alice? PRIVATE_FIRST";
pub(crate) const SECOND: &str = "Where did Carol meet Dave? PRIVATE_SECOND";
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct StopAfterFirst { cause: DecodeCancellationKind, count: usize }
impl DecodeStepControl for StopAfterFirst {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.count += 1;
        (self.count > 1).then_some(self.cause)
    }
}

/// Reuse the genuine source/judge fixture and convert only the population
/// input policy. No forward is executed and no model identity is invented.
pub(crate) fn planner(hierarchy: bool, compact: bool, attempts: u64)
    -> Arc<Int4SemanticQuestionDocumentBatchPlanner> {
    let fixed = fixed_fixture::planner(if hierarchy { 4 } else { 3 }, compact, attempts);
    let base = fixed.factory();
    let request = match base.task() {
        Int4SourceDocumentTask::QuestionSynthesis(request)
            | Int4SourceDocumentTask::QuestionHierarchy { request, .. } => request,
        _ => unreachable!(),
    };
    let hierarchy = match base.task() {
        Int4SourceDocumentTask::QuestionHierarchy { limits, .. } => Some(*limits), _ => None,
    };
    let controls = pinned_controls::pinned().unwrap();
    let compiler = Arc::new(SourceTaskPlanner::pinned(controls.template_controls(),
        EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap()).unwrap());
    let mut identity = base.execution_identity().clone();
    identity.template_digest = *compiler.template_digest();
    let mut map_verification = base.document_limits().verification;
    map_verification.max_fields *= attempts as usize;
    map_verification.max_matches *= attempts as usize;
    map_verification.max_scan_steps *= attempts;
    let config = Int4QuestionDocumentBatchConfig {
        options: request.question.options, budget: base.task_budget(), planning: base.planning_limits(),
        mapping: base.document_limits(), verification: request.question.verification,
        synthesis: Some(request.limits), hierarchy, max_question_bytes: 1024,
        max_model_work: base.run_limits().max_model_work, max_mask_visits: base.run_limits().max_mask_visits,
        max_map_verification: map_verification, max_verification: base.run_limits().max_verification,
    };
    let factory = Int4QuestionDocumentBatchPlanner::for_model(document_fixture::model(), compiler, identity, config).unwrap();
    let factory = match fixed.encoding_work_limits() {
        Some(complete) => factory.with_map_document_encoding(fixed.document_encoding().clone(), complete).unwrap(),
        None => factory,
    };
    let judge = Int4JudgePlanner::for_model(document_fixture::model(), fixed.options().judge_budget,
        fixed.judge_planning_limits()).unwrap().with_document_encoding(factory.document_encoding().clone()).unwrap();
    Arc::new(Int4SemanticQuestionDocumentBatchPlanner::new(Arc::new(factory), Arc::new(judge),
        fixed.options().clone(), fixed.review_limits(), fixed.limits()).unwrap())
}
fn document(question: &str) -> BatchDocument<QuestionDocumentArgs> {
    BatchDocument { id: "item".to_owned(), text: SOURCE.to_owned(),
        task_args: Some(QuestionDocumentArgs { question: question.to_owned() }) }
}
pub(crate) fn prepare(planner: &Int4SemanticQuestionDocumentBatchPlanner, question: &str)
    -> Arc<PreparedInt4SemanticSourceDocument> {
    planner.prepare(document(question), &mut Continue).unwrap()
}
fn work(n: u64) -> Int4Work {
    Int4Work { forward_positions: n, projected_logits: n, attention_pairs: n,
        projections: ProjectionWork { dot_products: n, multiply_accumulates: n } }
}
fn axis(work: &mut Int4Work, axis: usize) -> &mut u64 {
    match axis { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}
fn verification(n: usize) -> GroundingBudget {
    GroundingBudget { max_fields: n, max_matches: n, max_scan_steps: n as u64 }
}
fn context(seq: u64, epoch: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: seq, epoch, input_line: seq, byte_offset: seq * 128 }
}

#[test]
fn two_private_questions_prepare_distinct_actual_native_programs_in_both_modes() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Int4SemanticQuestionDocumentBatchPlanner>();
    for hierarchy in [false, true] { for compact in [false, true] {
        let p = planner(hierarchy, compact, 2);
        let first = prepare(&p, FIRST);
        p.verify_prepared(&first).unwrap();
        let second = prepare(&p, SECOND);
        p.verify_prepared(&second).unwrap();
        assert!(p.verify_prepared(&first).is_err());
        assert_ne!(first.execution_identities(), second.execution_identities());
        assert_eq!(first.source_bytes(), SOURCE.len());
        assert_eq!(second.source_bytes(), SOURCE.len());
        assert_eq!(first.question_bytes(), FIRST.len());
        assert_eq!(second.question_bytes(), SECOND.len());
        assert!(second.preflight_metadata().chunk_count() > 1);
        assert_eq!(second.input_encoding_work().unwrap().is_some(), compact);
        assert_eq!(second.base_execution_identity(), p.base_execution_identity());
        assert_eq!(second.judge_identity(), p.judge_identity());
    } }
}

#[test]
fn exact_original_allocations_and_prepared_copies_survive_until_outer_owner_drops() {
    let p = planner(true, true, 2);
    let input = document(FIRST);
    let source_ptr = input.text.as_ptr();
    let question_ptr = input.task_args.as_ref().unwrap().question.as_ptr();
    let prepared = p.prepare(input, &mut Continue).unwrap();
    let weak = Arc::downgrade(&prepared);
    drop(prepared);
    let retained = p.current.lock().unwrap();
    let Some(Retained::Prepared { original, prepared }) = &*retained else { panic!("complete input owner missing"); };
    assert_eq!(original.source.as_ptr(), source_ptr);
    assert_eq!(original.question.as_ptr(), question_ptr);
    assert_eq!(original.source, SOURCE);
    assert_eq!(original.question, FIRST);
    assert_eq!(prepared.question_bytes(), FIRST.len());
    drop(retained);
    assert!(weak.upgrade().is_some());
    assert!(p.retained_input_capacity_bytes().unwrap() >= 2 * (SOURCE.len() + FIRST.len()) as u64);
    drop(p);
    assert!(weak.upgrade().is_none());
}

#[test]
fn consuming_preparation_cancellation_preserves_both_original_inputs_and_exact_cause() {
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Deadline] {
        let p = planner(false, true, 1);
        let input = document(FIRST);
        let source_ptr = input.text.as_ptr();
        let question_ptr = input.task_args.as_ref().unwrap().question.as_ptr();
        let failure = p.prepare(input, &mut StopAfterFirst { cause, count: 0 }).err().unwrap();
        assert_eq!(failure.fault.cancellation, Some(cause));
        let retained = p.current.lock().unwrap();
        let Some(Retained::Original(original)) = &*retained else { panic!("originals were released"); };
        assert_eq!(original.source.as_ptr(), source_ptr);
        assert_eq!(original.question.as_ptr(), question_ptr);
        assert_eq!(original.source, SOURCE);
        assert_eq!(original.question, FIRST);
    }
}

#[test]
fn missing_blank_overlong_or_overallocated_questions_are_typed_record_failures() {
    let p = planner(false, false, 1);
    let mut input = document(FIRST); input.task_args = None;
    assert_eq!(p.prepare(input, &mut Continue).err().unwrap().fault.code, BatchCode::Planning);
    for question in ["".to_owned(), " \r\n\t".to_owned(), "q".repeat(p.config().max_question_bytes + 1)] {
        assert_eq!(p.prepare(document(&question), &mut Continue).err().unwrap().fault.code, BatchCode::DocumentLimit);
    }
    let mut oversized = String::with_capacity(original_capacity_bound(p.config().max_question_bytes).unwrap() + 1);
    oversized.push('q');
    let mut input = document(FIRST); input.task_args = Some(QuestionDocumentArgs { question: oversized });
    assert_eq!(p.prepare(input, &mut Continue).err().unwrap().fault.code, BatchCode::DocumentLimit);
    for raw in [r#"{"question":"first","question":"second"}"#, r#"{"question":"first","options":{}}"#, "[]", "{}"] {
        assert!(serde_json::from_str::<QuestionDocumentArgs>(raw).is_err());
    }
}

#[test]
fn foreign_populations_and_repeated_invocation_cannot_reuse_prepared_authority() {
    let p = planner(false, false, 1);
    let prepared = prepare(&p, FIRST);
    let foreign = planner(false, false, 1);
    assert!(foreign.verify_prepared(&prepared).is_err());
    p.claim_invocation().unwrap();
    assert_eq!(p.claim_invocation().unwrap_err().code, BatchCode::Admission);
    assert!(foreign.claim_invocation().is_ok());
}

#[test]
fn final_answer_and_complete_review_policy_are_required_before_any_private_input() {
    let p = planner(false, false, 1);
    let mut c = *p.config(); c.synthesis = None;
    assert!(check_configuration(c, p.group_width(), p.options(), p.judge_planning_limits(), p.review_limits(),
        p.document_encoding(), p.encoding_work_limits(), p.limits()).is_err());
    let mut c = *p.config(); c.max_question_bytes = p.options().limits.max_claim_bytes + 1;
    assert!(check_configuration(c, p.group_width(), p.options(), p.judge_planning_limits(), p.review_limits(),
        p.document_encoding(), p.encoding_work_limits(), p.limits()).is_err());
}

#[test]
fn all_five_combined_and_source_work_axes_are_atomic_and_nonrenewable() {
    let p = planner(false, false, 2);
    for source_cap in [false, true] { for index in 0..5 {
        let mut c = *p.config(); c.max_model_work = work(100);
        let mut cap = work(100);
        if source_cap { *axis(&mut c.max_model_work, index) = 10; }
        else { *axis(&mut cap, index) = 10; }
        let mut ledger = Ledger::default();
        ledger.begin(c, cap, work(6), work(6), 1, context(1, 1)).unwrap();
        ledger.failed = false;
        let before = (ledger.work, ledger.source, ledger.masks, ledger.map_verification, ledger.verification);
        assert_eq!(ledger.begin(c, cap, work(6), work(6), 1, context(2, 2)).unwrap_err().fault.code, BatchCode::WorkLimit);
        assert_eq!(before, (ledger.work, ledger.source, ledger.masks, ledger.map_verification, ledger.verification));
        assert!(ledger.failed);
    } }
}

#[test]
fn both_verification_pools_and_mask_authority_remain_separate_across_flush() {
    let p = planner(false, false, 2);
    for limiting in 0..7 {
        let mut c = *p.config(); c.max_model_work = work(100); c.max_mask_visits = 100;
        c.mapping.verification = verification(6); c.verification = verification(6);
        c.max_map_verification = verification(100); c.max_verification = verification(100);
        match limiting {
            0 => c.max_mask_visits = 1,
            1 => c.max_map_verification.max_fields = 10,
            2 => c.max_map_verification.max_matches = 10,
            3 => c.max_map_verification.max_scan_steps = 10,
            4 => c.max_verification.max_fields = 10,
            5 => c.max_verification.max_matches = 10,
            _ => c.max_verification.max_scan_steps = 10,
        }
        let mut ledger = Ledger::default();
        ledger.begin(c, work(100), work(1), work(1), 1, context(1, 1)).unwrap();
        ledger.failed = false;
        let before = (ledger.work, ledger.masks, ledger.map_verification, ledger.verification);
        assert!(ledger.begin(c, work(100), work(1), work(1), 1, context(2, 9)).is_err());
        assert_eq!(before, (ledger.work, ledger.masks, ledger.map_verification, ledger.verification));
    }
}

#[test]
fn complete_encoding_reservations_are_spent_even_without_native_execution() {
    let p = planner(false, true, 2);
    let document = p.encoding_work_limits();
    let population = p.limits().max_encoding_work;
    let mut ledger = Ledger::default();
    ledger.reserve_encoding(document, population).unwrap();
    ledger.reserve_encoding(document, population).unwrap();
    let spent = ledger.encoding;
    assert_eq!(ledger.reserve_encoding(document, population).unwrap_err().fault.code, BatchCode::WorkLimit);
    assert_eq!(ledger.encoding, spent);
    assert!(ledger.reserve_encoding(None, population).is_err());
}

#[test]
fn private_questions_stay_out_of_public_preflight_debug_metadata() {
    let p = planner(true, false, 2);
    for question in [FIRST, SECOND] {
        let prepared = prepare(&p, question);
        let metadata = format!("{:?}", prepared.preflight_metadata());
        assert!(!metadata.contains(question));
        assert!(!metadata.contains(SOURCE));
        assert!(!metadata.contains("binding"));
    }
}
