//! Genuine pinned source/judge planning with the tiny projection fixture's
//! sealed model identity. No native forward or model-quality claim. The review
//! collector below uses its existing explicitly synthetic logits boundary.
use super::*;
use std::sync::OnceLock;
use crate::{
    corpus::summarize::CorpusSummaryLimits,
    native_engine::{portable_int8::ProjectionWork,
        strict_int4::{Int4ModelIdentity, weights::projection_fixture}},
    tasks::{judge::{FaithfulnessAggregationPolicy,
            grouped_int4::faithfulness_map::tests::semantic_composition_fixture as review_fixture},
        mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::grouped_int4::long::{summary::synthesis::SummarySynthesisLimits,
            question::synthesis::QuestionSynthesisLimits}},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls, untrusted::SafeBpeLimits},
};

const WIDTH: usize = 32;
const SOURCE: &str = "Alice met βob.\r\nCarol met Dave. Café 上海 😀 <think> stays literal.";
const QUESTION: &str = "Who met Alice? PRIVATE_QUESTION";
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
pub(crate) fn model() -> &'static Int4ModelIdentity {
    static MODEL: OnceLock<Int4ModelIdentity> = OnceLock::new();
    MODEL.get_or_init(|| projection_fixture(WIDTH).0.identity().clone())
}
fn maximum() -> Int4Work {
    let n = u64::MAX / 4;
    Int4Work { forward_positions: n, projected_logits: n, attention_pairs: n,
        projections: ProjectionWork { dot_products: n, multiply_accumulates: n } }
}
fn budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
        max_grammar_states: 8192, max_kv_bytes: Int4MemoryRequirement::for_context(8192, WIDTH).unwrap().kv_bytes }
}
fn policy() -> UntrustedEncoding {
    UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 29 })
}
fn total() -> SafeBpeWorkLimits {
    SafeBpeWorkLimits { max_input_bytes: 1 << 26, max_output_tokens: 1 << 24,
        max_pair_checks: 1 << 32, max_pair_bytes: 1 << 35 }
}
fn mapping() -> Int4SourceMapLimits {
    Int4SourceMapLimits { chunks: ChunkLimits {
        max_input_bytes: 4096, max_chunk_bytes: 16, max_chunk_tokens: 8192,
        context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 4096 },
        reduction: ExecutionLimits { map_batch_chunks: 1, reduce_fan_in: 2,
            max_value_bytes: 4 << 20, max_result_bytes: 8 << 20, ..ExecutionLimits::default() },
        max_model_work: maximum(), mask_limits: MaskWorkLimits::default(),
        mask_visits_per_chunk: 1000, max_mask_visits: 64_000, verification: GroundingBudget::default() }
}
fn task(mode: usize) -> Int4SourceDocumentTask {
    let summary = SourceSummarySynthesis {
        map_options: SummaryOptions { max_bullets: 4, ..SummaryOptions::default() },
        synthesis_options: SummaryOptions { max_bullets: 4, ..SummaryOptions::default() },
        limits: SummarySynthesisLimits { max_evidence_segments: 64, max_evidence_bytes: 4096,
            verification: GroundingBudget::default() } };
    let question = || SourceQuestionSynthesis {
        question: SourceQuestion { question: QUESTION.to_owned(), options: AnswerOptions::default(),
            verification: GroundingBudget::default() },
        limits: QuestionSynthesisLimits { max_evidence_passages: 4, max_evidence_bytes: 4096 } };
    match mode {
        0 => Int4SourceDocumentTask::Summary { options: summary.map_options,
            limits: Int4SummaryLimits { aggregation: CorpusSummaryLimits { max_value_bytes: 1 << 20,
                ..CorpusSummaryLimits::default() }, max_bullets: 4, max_result_bytes: 8 << 20 } },
        1 => Int4SourceDocumentTask::SummarySynthesis(summary),
        2 => Int4SourceDocumentTask::SummaryHierarchy { request: summary,
            limits: SummaryHierarchyLimits { max_passes: 3, ..SummaryHierarchyLimits::default() } },
        3 => Int4SourceDocumentTask::QuestionSynthesis(question()),
        4 => Int4SourceDocumentTask::QuestionHierarchy { request: question(),
            limits: QuestionHierarchyLimits { max_passes: 3, ..QuestionHierarchyLimits::default() } },
        _ => unreachable!(),
    }
}
fn factory(mode: usize, compact: bool) -> Int4SourceDocumentBatchPlanner {
    let registry = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let planner = Arc::new(SourceTaskPlanner::pinned(registry.template_controls(), eos).unwrap());
    let task = task(mode);
    let run = Int4SourceDocumentBatchLimits { max_model_work: maximum(), max_mask_visits: 64_000,
        max_verification: task.verification(mapping()), max_summary_scan_steps: task.summary_scan_steps(),
        max_keyphrase_scan_work: 0 };
    let p = Int4SourceDocumentBatchPlanner::for_model(model(), planner, task, budget(),
        SourcePlanningLimits::default(), mapping(), run).unwrap();
    if compact { p.with_map_document_encoding(policy(), total()).unwrap() } else { p }
}
fn options() -> Int4SourceSemanticOptions {
    Int4SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 600_000, minimum_margin_milli: 100,
            evidence_window_bytes: 16, max_evidence_windows: 8, max_evidence_spans: 8 },
        judge_budget: budget(), limits: SourceSemanticLimits {
            max_statements: 8, max_source_bytes: 4096, max_claim_bytes: 4096, max_total_claim_bytes: 1 << 20,
            max_total_prompt_tokens: 1_000_000, max_total_projected_logits: u64::MAX / 4,
            max_output_bytes: 64 << 20 }, max_model_work: maximum() }
}
fn review() -> Int4FaithfulnessMapLimits {
    Int4FaithfulnessMapLimits { chunks: ChunkLimits { max_input_bytes: 8192, max_chunk_bytes: 16,
        max_chunk_tokens: 8192, context_tokens: 8192, reserved_tokens: 1,
        max_chunks: 64, max_tokenizer_calls: 4096 }, max_model_work: maximum(),
        max_retained_result_bytes: 4 << 20, max_result_bytes: 8 << 20,
        aggregation: FaithfulnessAggregationPolicy::default() }
}
fn prepare(factory: Int4SourceDocumentBatchPlanner, source: String, options: Int4SourceSemanticOptions)
    -> Result<PreparedInt4SemanticSourceDocument, Int4SemanticSourceDocumentError> {
    let judge = Int4JudgePlanner::for_model(model(), options.judge_budget, JudgeLimits::default()).unwrap()
        .with_document_encoding(factory.document_encoding().clone()).unwrap();
    PreparedInt4SemanticSourceDocument::new(Arc::new(factory), source, Arc::new(judge), options, review(), &mut Continue)
}
/// Shared host fixture: actual source factory and actual model-bound judge,
/// all five supported generation modes, and explicit complete compact budget.
pub(crate) fn fixture(mode: usize, compact: bool) -> PreparedInt4SemanticSourceDocument {
    prepare(factory(mode, compact), SOURCE.to_owned(), options()).unwrap()
}
fn requests(p: &PreparedInt4SemanticSourceDocument) -> Vec<JudgeRequest> {
    p.review_requests(&[
        Statement { target: SourceSemanticTarget::SummaryBullet { index: 0 },
            claim: Some("Alice met Bob.".to_owned()), not_checked: None },
        Statement { target: SourceSemanticTarget::SummaryBullet { index: 1 },
            claim: Some("Carol met Dave.".to_owned()), not_checked: None },
    ], &mut Continue).unwrap()
}
fn work_axis(work: &mut Int4Work, axis: usize) -> &mut u64 {
    match axis { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn every_generation_mode_uses_real_complete_model_bound_preparations() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<PreparedInt4SemanticSourceDocument>();
    for mode in 0..5 { for compact in [false, true] {
        let p = fixture(mode, compact);
        assert!(p.source.chunk_count() > 1);
        assert_eq!(p.execution_identities().len(), p.source.chunk_count());
        assert_eq!(p.source_bytes(), SOURCE.len());
        assert_eq!(p.question_bytes(), if mode >= 3 { QUESTION.len() } else { 0 });
        assert_eq!(p.preflight_metadata().source_span(), VerifiedSourceSpan {
            byte_start: 0, byte_end: SOURCE.len(), scalar_start: 0, scalar_end: SOURCE.chars().count() });
        assert_eq!(p.source_reserved_work(), p.source.expected().work().unwrap().model);
        assert_eq!(p.reserved_mask_visits(), p.source.expected().work().unwrap().mask_node_visits);
        assert_eq!(p.input_encoding_work().unwrap().is_some(), compact);
        assert_eq!(p.group_width(), WIDTH);
        same_model(p.base_execution_identity(), p.judge_identity()).unwrap();
        let debug = format!("{:?}", p.preflight_metadata());
        assert!(!debug.contains(QUESTION) && !debug.contains(SOURCE) && !debug.contains("binding"));
    } }
}

#[test]
fn actual_source_question_and_compilers_remain_owned_after_attempt_failure() {
    let mut source = String::with_capacity(8192); source.push_str(SOURCE);
    let p = prepare(factory(4, true), source, options()).unwrap();
    let source_ptr = p.source.original_source().as_ptr();
    let question_ptr = question(p.factory.task()).unwrap().as_ptr();
    let weak = Arc::downgrade(&p.factory);
    let expected = p.preflight_metadata();
    assert!(p.source_capacity_bytes() >= 8192);
    assert!(p.factory.retained_defaults_bytes().unwrap() >= QUESTION.len() as u64);
    p.claim_attempt().unwrap();
    assert!(matches!(p.claim_attempt(), Err(Int4SemanticSourceDocumentError::AlreadyExecuted)));
    assert_eq!(p.source.original_source().as_ptr(), source_ptr);
    assert_eq!(question(p.factory.task()).unwrap().as_ptr(), question_ptr);
    drop(p);
    assert!(weak.upgrade().is_some()); // the exact completion authority owns the factory
    assert_eq!(question(expected.factory.task()).unwrap().as_ptr(), question_ptr);
    drop(expected);
    assert!(weak.upgrade().is_none());
}

#[test]
fn unsupported_schedules_and_independent_answers_refuse_before_source_preparation() {
    for mode in 0..5 {
        let p = factory(mode, false).with_chunk_cohorts().unwrap();
        assert!(matches!(prepare(p, SOURCE.to_owned(), options()), Err(Int4SemanticSourceDocumentError::Contract)));
    }
    for mode in [2, 4] {
        let p = factory(mode, false).with_hierarchy_cohorts(2).unwrap();
        assert!(matches!(prepare(p, SOURCE.to_owned(), options()), Err(Int4SemanticSourceDocumentError::Contract)));
    }
    let p = fixture(3, false);
    let unsupported = Int4SourceDocumentTask::Question(SourceQuestion {
        question: QUESTION.to_owned(), options: AnswerOptions::default(), verification: GroundingBudget::default() });
    assert!(check_configuration(&unsupported, budget(), SourcePlanningLimits::default(), mapping(), WIDTH,
        p.options(), p.judge_planning_limits(), review(), &UntrustedEncoding::ByteFallback, None).is_err());
    let map_only = Int4SourceDocumentTask::Map(SourceMapTask::Summarize(SummaryOptions::default()));
    assert!(check_configuration(&map_only, budget(), SourcePlanningLimits::default(), mapping(), WIDTH,
        p.options(), p.judge_planning_limits(), review(), &UntrustedEncoding::ByteFallback, None).is_err());
}

#[test]
fn original_generation_reservations_cannot_borrow_combined_review_headroom() {
    let p = fixture(2, false);
    for axis in 0..5 {
        let mut tightened = options();
        *work_axis(&mut tightened.max_model_work, axis) -= 1;
        assert!(prepare(factory(2, false), SOURCE.to_owned(), tightened).is_err(), "declared axis {axis}");
        let mut cap = p.source_reserved_work(); *work_axis(&mut cap, axis) -= 1;
        assert!(reserve_combined(p.source_reserved_work(), Int4Work::default(), cap).is_err(), "reserved axis {axis}");
    }
    let mut wrong = factory(2, false);
    wrong.run_limits.max_mask_visits = p.reserved_mask_visits() - 1;
    assert!(prepare(wrong, SOURCE.to_owned(), options()).is_err());
    let mut wrong = factory(2, false);
    wrong.run_limits.max_verification.max_scan_steps = 0;
    assert!(prepare(wrong, SOURCE.to_owned(), options()).is_err());
}

#[test]
fn all_review_maps_use_full_original_source_and_private_result_authority() {
    let p = fixture(0, false); let requests = requests(&p);
    for request in &requests {
        let JudgeRequest::Faithfulness { source, .. } = request else { unreachable!() };
        assert_eq!(source, SOURCE);
    }
    let plans = p.prepare_reviews(&requests, &mut Continue).unwrap();
    assert_eq!(plans.maps.len(), 2);
    let mut total = Int4Work::default();
    for plan in &plans.maps {
        assert!(plan.chunk_count() > 1);
        assert_eq!(plan.preflight_metadata().source_span(), p.expected.span);
        let mut run = review_fixture(plan, &vec![None; plan.chunk_count()], &mut Continue).unwrap();
        plan.preflight_metadata().verify_completed_with_control(&run, &mut Continue).unwrap();
        assert_eq!(review_status(&run), SourceSemanticStatus::JudgeAbstained);
        total = add(total, plan.planned_work()).unwrap();
        run.chunks[0].source_span.byte_start += 1;
        assert!(plan.preflight_metadata().verify_completed_with_control(&run, &mut Continue).is_err());
    }
    reserve_combined(p.source_reserved_work(), total, p.options.max_model_work).unwrap();
    let foreign = review_fixture(&plans.maps[1], &vec![None; plans.maps[1].chunk_count()], &mut Continue).unwrap();
    assert!(plans.maps[0].preflight_metadata().verify_completed_with_control(&foreign, &mut Continue).is_err());
}

#[test]
fn compact_prepare_reconstruct_and_failed_reviews_keep_actual_debits() {
    let mut settings = options(); settings.limits.max_total_prompt_tokens = 1;
    let p = prepare(factory(4, true), SOURCE.to_owned(), settings).unwrap();
    let initial = p.input_encoding_work().unwrap().unwrap();
    let mut config = p.factory.configuration(); config.planner = p.source.operation();
    let plan = config.plan(p.source.original_source(), &mut Continue).unwrap();
    plan.compare_receipt(p.source.expected(), DocumentWork { model: p.source_reserved_work(),
        mask_node_visits: p.reserved_mask_visits() }, p.execution_identities(), &mut Continue).unwrap();
    drop(plan);
    let reconstructed = p.input_encoding_work().unwrap().unwrap();
    assert!(encoding_at_least(reconstructed, initial)); assert_ne!(reconstructed, initial);
    let requests = requests(&p);
    assert!(matches!(p.prepare_reviews(&requests, &mut Continue), Err(Int4SemanticSourceDocumentError::WorkBudget)));
    let failed = p.input_encoding_work().unwrap().unwrap();
    assert!(encoding_at_least(failed, reconstructed)); assert_ne!(failed, reconstructed);
    assert!(matches!(p.prepare_reviews(&requests, &mut Continue), Err(Int4SemanticSourceDocumentError::WorkBudget)));
    let failed_again = p.input_encoding_work().unwrap().unwrap();
    assert!(encoding_at_least(failed_again, failed)); assert_ne!(failed_again, failed);
    p.claim_attempt().unwrap();
    assert!(matches!(p.claim_attempt(), Err(Int4SemanticSourceDocumentError::AlreadyExecuted)));
}

#[test]
fn restricted_review_allowances_preserve_policy_identity_and_refuse_each_exhausted_axis() {
    let p = fixture(1, true); let requests = requests(&p); let request = &requests[0];
    let mut original_work = SafeBpeWork::default();
    let original = p.judge.plan_faithfulness_document_with_encoding_work(
        request, p.review, &mut Continue, &mut original_work).unwrap();
    let UntrustedEncoding::SafeBpeV1(call) = p.input_encoding() else { unreachable!() };
    let mut effective = *call; effective.max_input_bytes -= 1;
    let mut limited_work = SafeBpeWork::default();
    let limited = p.judge.plan_faithfulness_document_with_encoding_budget(request, p.review,
        &mut Continue, &UntrustedEncoding::SafeBpeV1(effective), &mut limited_work).unwrap();
    assert_eq!(original_work, limited_work);
    assert_eq!(original.preflight_metadata(), limited.preflight_metadata());
    assert_eq!(original.identities().unwrap(), limited.identities().unwrap());
    for axis in 0..4 {
        let mut effective = *call;
        match axis {
            0 => effective.max_input_bytes = original_work.input_bytes() - 1,
            1 => effective.max_output_tokens = original_work.output_tokens() - 1,
            2 => effective.max_pair_checks = original_work.pair_checks() - 1,
            _ => effective.max_pair_bytes = original_work.pair_bytes() - 1,
        }
        let mut failed_work = SafeBpeWork::default();
        assert!(p.judge.plan_faithfulness_document_with_encoding_budget(request, p.review,
            &mut Continue, &UntrustedEncoding::SafeBpeV1(effective), &mut failed_work).is_err(), "axis {axis}");
        assert_ne!(failed_work, SafeBpeWork::default(), "failed probes must remain charged, axis {axis}");
        assert!(failed_work.input_bytes() <= effective.max_input_bytes);
        assert!(failed_work.output_tokens() <= effective.max_output_tokens);
        assert!(failed_work.pair_checks() <= effective.max_pair_checks);
        assert!(failed_work.pair_bytes() <= effective.max_pair_bytes);
    }
    let mut widened = *call; widened.max_pair_checks += 1;
    let mut work = SafeBpeWork::default();
    assert!(p.judge.plan_faithfulness_document_with_encoding_budget(request, p.review, &mut Continue,
        &UntrustedEncoding::SafeBpeV1(widened), &mut work).is_err());
    assert_eq!(work, SafeBpeWork::default());
}

#[test]
fn complete_document_remaining_grant_tightens_before_the_next_review() {
    let p = fixture(0, true); let requests = requests(&p);
    let plans = p.prepare_reviews(&requests[..1], &mut Continue).unwrap();
    drop(plans);
    let exact = p.input_encoding_work().unwrap().unwrap();
    let cap = SafeBpeWorkLimits { max_input_bytes: exact.input_bytes() as u64,
        max_output_tokens: exact.output_tokens() as u64,
        max_pair_checks: exact.pair_checks(), max_pair_bytes: exact.pair_bytes() };
    let f = factory(0, true).with_map_document_encoding(policy(), cap).unwrap();
    let p = prepare(f, SOURCE.to_owned(), options()).unwrap(); let requests = requests(&p);
    p.prepare_reviews(&requests[..1], &mut Continue).unwrap();
    assert_eq!(p.input_encoding_work().unwrap(), Some(exact));
    assert!(p.prepare_reviews(&requests[1..], &mut Continue).is_err());
    assert_eq!(p.input_encoding_work().unwrap(), Some(exact));
}

#[test]
fn policy_and_original_request_bindings_include_equal_geometry_changes() {
    for mode in 0..5 {
        let original = fixture(mode, false);
        let mut settings = options(); settings.judge_policy.minimum_margin_milli += 1;
        let changed = prepare(factory(mode, false), SOURCE.to_owned(), settings).unwrap();
        assert_ne!(original.expected.policy_digest, changed.expected.policy_digest);
        assert_ne!(original.expected.request_binding, changed.expected.request_binding);
        assert_eq!(original.source_reserved_work(), changed.source_reserved_work());
        let changed = prepare(factory(mode, false), SOURCE.replacen("Alice", "Clara", 1), options()).unwrap();
        assert_ne!(original.expected.request_binding, changed.expected.request_binding);
        assert!(original.factory.owns(&changed.source).is_err());
    }
    let original = fixture(3, false); let mut other = factory(3, false);
    let Int4SourceDocumentTask::QuestionSynthesis(request) = &mut other.task else { unreachable!() };
    request.question.question = QUESTION.replace("Alice", "Clara");
    let changed = prepare(other, SOURCE.to_owned(), options()).unwrap();
    assert_ne!(original.expected.request_binding, changed.expected.request_binding);
}

#[test]
fn canonical_private_question_answer_claim_has_exact_escape_and_byte_bounds() {
    let question = "Who said \"café\"?\nPRIVATE_QUESTION";
    let answer = "上海 \\ Alice";
    let claim = answer_claim(question, answer, 4096, &mut Continue).unwrap();
    assert_eq!(answer_claim(question, answer, claim.len(), &mut Continue).unwrap(), claim);
    assert!(matches!(answer_claim(question, answer, claim.len() - 1, &mut Continue),
        Err(Int4SemanticSourceDocumentError::ClaimBudget)));
    assert_ne!(answer_claim("different question", answer, 4096, &mut Continue).unwrap(), claim);
    assert_ne!(answer_claim(question, "different answer", 4096, &mut Continue).unwrap(), claim);
    assert!(claim.contains("PRIVATE_QUESTION") && claim.contains("上海"));
}

#[test]
fn all_typed_cancellation_causes_survive_review_and_bounded_private_hashing() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let p = fixture(4, true); let requests = requests(&p);
        let error = p.prepare_reviews(&requests, &mut Stop(cause)).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
        let before = p.input_encoding_work().unwrap();
        let error = request_binding(&p.factory, &p.source, p.expected.policy_digest, &mut Stop(cause)).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
        assert_eq!(p.input_encoding_work().unwrap(), before);
        let error = terminal::<()>(Err(Int4SemanticSourceDocumentError::Cancelled(cause)), &mut Stop(User)).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}
