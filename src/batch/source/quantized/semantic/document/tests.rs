//! Model-free population boundaries with real pinned document preparation and
//! genuine test-only generation/review seals. No native parity claim is made.
use super::*;
use crate::native_engine::{decode::DecodeCancellationKind, portable_int8::ProjectionWork};

pub(crate) struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct StopAfter { count: usize, at: usize, cause: DecodeCancellationKind }
impl DecodeStepControl for StopAfter {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.count += 1;
        (self.count >= self.at).then_some(self.cause)
    }
}
pub(crate) fn fixture(question: bool, mode: usize, compact: bool)
    -> Int8SemanticSourceDocumentBatchPlanner {
    if question { question::tests::population_factory(mode > 0, compact) }
    else { summary::tests::population_factory(mode, compact) }
}
pub(crate) fn record(question: bool) -> BatchDocument<SemanticSourceDocumentArgs> {
    BatchDocument { id: "private-id".to_owned(),
        text: if question { question::tests::SOURCE } else { summary::tests::SOURCE }.to_owned(),
        task_args: question.then(|| SemanticSourceDocumentArgs {
            question: Some(question::tests::QUESTION.to_owned()) }) }
}
pub(crate) fn prepared(planner: &Int8SemanticSourceDocumentBatchPlanner)
    -> Arc<PreparedInt8SemanticSourceDocument> {
    planner.prepare(record(matches!(planner.config(), Int8SemanticSourceDocumentConfig::Question(_))),
        &mut Continue).unwrap()
}
fn context(n: u64, epoch: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: n, epoch, input_line: n, byte_offset: n * 100 }
}
fn unit_work() -> Int8Work {
    Int8Work { forward_positions: 1, projected_logits: 1, attention_pairs: 1,
        projections: ProjectionWork { dot_products: 1, multiply_accumulates: 1 } }
}
fn encoding_axis(v: &mut SafeBpeWorkLimits, axis: usize) -> &mut u64 {
    match axis { 0 => &mut v.max_input_bytes, 1 => &mut v.max_output_tokens,
        2 => &mut v.max_pair_checks, _ => &mut v.max_pair_bytes }
}
fn work_axis(v: &mut Int8Work, axis: usize) -> &mut u64 {
    match axis { 0 => &mut v.forward_positions, 1 => &mut v.projected_logits,
        2 => &mut v.attention_pairs, 3 => &mut v.projections.dot_products,
        _ => &mut v.projections.multiply_accumulates }
}

#[test]
fn strict_per_record_question_cannot_override_the_frozen_task() {
    for input in [r#"[]"#, r#"["question"]"#, r#"{"question":null}"#,
        r#"{"question":"a","question":"b"}"#, r#"{"budget":1}"#, r#"{"source":"replacement"}"#] {
        assert!(serde_json::from_str::<SemanticSourceDocumentArgs>(input).is_err(), "{input}");
    }
    assert!(serde_json::from_str::<SemanticSourceDocumentArgs>("{}").unwrap().question.is_none());
    assert_eq!(serde_json::from_str::<SemanticSourceDocumentArgs>(r#"{"question":"PRIVATE?"}"#)
        .unwrap().question.as_deref(), Some("PRIVATE?"));
    let summary = fixture(false, 0, false);
    let mut unexpected = record(false);
    unexpected.task_args = Some(SemanticSourceDocumentArgs { question: Some("override".to_owned()) });
    assert!(!summary.prepare(unexpected, &mut Continue).err().unwrap().stop);
    let question = fixture(true, 0, false);
    let mut missing = record(true); missing.task_args = None;
    assert_eq!(question.prepare(missing, &mut Continue).err().unwrap().fault.code, BatchCode::Planning);
}

#[test]
fn all_generation_modes_keep_the_exact_sealed_native_frontier() {
    fn send_sync<T: Send + Sync + 'static>() {}
    send_sync::<Int8SemanticSourceDocumentBatchPlanner>();
    send_sync::<PreparedInt8SemanticSourceDocument>();
    for (question, mode) in [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1)] {
        for compact in [false, true] {
            let planner = fixture(question, mode, compact);
            let p = prepared(&planner);
            planner.verify_prepared(&p).unwrap();
            assert!(p.execution_identities().len() > 1);
            assert!(fits(p.source_reserved_work(), p.model_work()));
            assert_eq!(p.model_work(), planner.options().max_model_work);
            assert_eq!(p.max_result_bytes(), planner.max_result_bytes());
            assert_eq!(p.input_encoding_work().unwrap().is_some(), compact);
            assert_eq!(p.question_bytes() > 0, question);
            assert_eq!(planner.retained_input_capacity_bytes().unwrap(),
                (p.source_capacity_bytes() + p.question_capacity_bytes()) as u64);
        }
    }
}

#[test]
fn one_invocation_and_one_current_owner_refuse_replay_and_transplant() {
    let planner = fixture(false, 0, false);
    planner.claim_invocation().unwrap();
    assert_eq!(planner.claim_invocation().err().unwrap().code, BatchCode::Admission);
    let first = prepared(&planner);
    let weak = Arc::downgrade(&first);
    drop(first);
    assert!(weak.upgrade().is_some());
    let second = prepared(&planner);
    assert!(weak.upgrade().is_none());
    let other = fixture(false, 0, false);
    assert_eq!(other.verify_prepared(&second).err().unwrap().fault.code, BatchCode::Admission);
    planner.verify_prepared(&second).unwrap();
}

#[test]
fn compact_allowances_are_reserved_before_rejected_and_cancelled_preparation() {
    for question in [false, true] {
        let planner = fixture(question, 0, true);
        let mut ledger = Ledger::default();
        let document = planner.encoding_work_limits();
        let population = planner.limits().max_encoding_work;
        ledger.reserve_encoding(document, population).unwrap();
        let mut bad = record(question); bad.text.clear();
        assert_eq!(planner.prepare(bad, &mut Continue).err().unwrap().fault.code, BatchCode::DocumentLimit);
        let first = ledger.encoding;
        ledger.reserve_encoding(document, population).unwrap();
        let mut stop = StopAfter { count: 0, at: 2, cause: DecodeCancellationKind::PollQuota };
        let failure = planner.prepare(record(question), &mut stop).err().unwrap();
        assert_eq!(failure.fault.cancellation, Some(DecodeCancellationKind::PollQuota));
        assert!(ledger.encoding.input_bytes > first.input_bytes);
        assert!(planner.retained_input_capacity_bytes().unwrap() > 0);
        let retained = ledger.encoding;
        assert_eq!(ledger.reserve_encoding(document, population).err().unwrap().fault.code, BatchCode::WorkLimit);
        assert_eq!(ledger.encoding, retained);
    }
}

#[test]
fn all_four_population_encoding_axes_and_overflow_fail_without_refund() {
    let document = SafeBpeWorkLimits { max_input_bytes: 7, max_output_tokens: 11,
        max_pair_checks: 13, max_pair_bytes: 17 };
    let twice = SafeBpeWorkLimits { max_input_bytes: 14, max_output_tokens: 22,
        max_pair_checks: 26, max_pair_bytes: 34 };
    for axis in 0..4 {
        let mut cap = twice; *encoding_axis(&mut cap, axis) -= 1;
        let mut ledger = Ledger::default();
        ledger.reserve_encoding(Some(document), Some(cap)).unwrap();
        let before = ledger.encoding;
        assert!(ledger.reserve_encoding(Some(document), Some(cap)).is_err());
        assert_eq!(ledger.encoding, before);
    }
    let mut used = SemanticDocumentEncodingReservation::default();
    used.pair_bytes = u64::MAX;
    assert!(used.add(document, SafeBpeWorkLimits { max_pair_bytes: u64::MAX, ..twice }).is_none());
}

#[test]
fn byte_and_compact_scopes_cannot_silently_exchange_population_authority() {
    let compact = fixture(false, 0, true);
    let mut limits = compact.limits(); limits.max_encoding_work = None;
    assert!(limits.validate_document(compact.config(), compact.options(),
        compact.document_encoding(), compact.encoding_work_limits()).is_err());
    let byte = fixture(true, 0, false);
    limits = byte.limits(); limits.max_encoding_work = compact.limits().max_encoding_work;
    assert!(limits.validate_document(byte.config(), byte.options(),
        byte.document_encoding(), byte.encoding_work_limits()).is_err());
    let document = compact.encoding_work_limits().unwrap();
    for axis in 0..4 {
        limits = compact.limits();
        let mut cap = document; *encoding_axis(&mut cap, axis) -= 1;
        limits.max_encoding_work = Some(cap);
        assert!(limits.validate_document(compact.config(), compact.options(),
            compact.document_encoding(), compact.encoding_work_limits()).is_err());
    }
}

#[test]
fn combined_native_debits_preserve_every_axis_across_flush_epochs() {
    let planner = fixture(true, 0, false);
    let mut config = planner.config();
    if let Int8SemanticSourceDocumentConfig::Question(ref mut c) = config {
        c.max_verification = add_verification(c.verification, c.verification).unwrap();
    }
    let one = unit_work();
    for axis in 0..5 {
        let mut cap = one.checked_add(one).unwrap(); *work_axis(&mut cap, axis) -= 1;
        let limits = Int8SemanticSourceDocumentBatchLimits { max_model_work: cap, max_encoding_work: None };
        let mut ledger = Ledger::default();
        ledger.begin(config, limits, one, one, 1, context(1, 1)).unwrap();
        assert_eq!(ledger.work, one);
        // Only the success boundary clears poison; it never returns work.
        ledger.failed = false;
        assert_eq!(ledger.begin(config, limits, one, one, 1, context(2, 2))
            .err().unwrap().fault.code, BatchCode::WorkLimit);
        assert_eq!(ledger.work, one);
        assert!(ledger.failed);
    }
}

#[test]
fn original_generation_mask_verification_synthesis_and_scan_caps_remain_cumulative() {
    for (question, mode) in [(true, 0), (false, 0), (false, 1)] {
        let planner = fixture(question, mode, false);
        let config = planner.config();
        let one = unit_work();
        let mut ledger = Ledger::default();
        ledger.begin(config, planner.limits(), one, one, config.max_mask_visits(), context(1, 1)).unwrap();
        ledger.failed = false;
        assert_eq!(ledger.begin(config, planner.limits(), one, one, 1, context(2, 2))
            .err().unwrap().fault.code, BatchCode::WorkLimit);
        assert_eq!(ledger.masks, config.max_mask_visits());
        let mut ledger = Ledger::default();
        ledger.begin(config, planner.limits(), one, one, 1, context(1, 1)).unwrap();
        assert_eq!(ledger.verification.max_scan_steps, config.verification().unwrap().max_scan_steps);
        assert_eq!(ledger.synthesis_verification.max_scan_steps, config.synthesis_verification().max_scan_steps);
        assert_eq!(ledger.summary_scan_steps, config.summary_scan_steps());
        ledger.failed = false;
        let second = ledger.begin(config, planner.limits(), one, one, 1, context(2, 2));
        assert_eq!(second.err().unwrap().fault.code, BatchCode::WorkLimit);
        if !question && mode == 0 {
            assert_eq!(ledger.summary_scan_steps, config.max_summary_scan_steps());
        }
    }
}

#[test]
fn delivery_coordinates_never_reauthorize_an_attempt() {
    let planner = fixture(true, 0, false);
    let one = unit_work();
    for invalid in [context(1, 2), context(2, 0),
        BatchRequestContext { input_line: 1, ..context(2, 2) }] {
        let mut ledger = Ledger::default();
        ledger.begin(planner.config(), planner.limits(), one, one, 1, context(1, 1)).unwrap();
        ledger.failed = false;
        assert_eq!(ledger.begin(planner.config(), planner.limits(), one, one, 1, invalid)
            .err().unwrap().fault.code, BatchCode::InvalidExecution);
        assert!(ledger.failed);
    }
}

#[test]
fn original_source_and_question_capacities_are_bounded_before_retained_copy() {
    for question in [false, true] {
        let planner = fixture(question, 0, false);
        let mut input = record(question);
        input.text.reserve(planner.config().source_bytes() * 3);
        assert_eq!(planner.prepare(input, &mut Continue).err().unwrap().fault.code, BatchCode::DocumentLimit);
        assert_eq!(planner.retained_input_capacity_bytes().unwrap(), 0);
        if question {
            let mut input = record(true);
            input.task_args.as_mut().unwrap().question.as_mut().unwrap()
                .reserve(planner.config().question_bytes() * 3);
            assert_eq!(planner.prepare(input, &mut Continue).err().unwrap().fault.code, BatchCode::Planning);
            assert_eq!(planner.retained_input_capacity_bytes().unwrap(), 0);
        }
    }
}

#[test]
fn combined_publication_preserves_genuine_receipts_and_refuses_tampering() {
    for question in [false, true] {
        let planner = fixture(question, 0, false);
        let p = prepared(&planner);
        let (mut run, original) = match &p.inner {
            Prepared::Summary(p) => {
                let run = summary::tests::population_completion(p);
                let original = serde_json::to_value(&run).unwrap();
                (Int8SemanticSourceDocumentRun::Summary(run), original)
            }
            Prepared::Question(p) => {
                let run = question::tests::population_completion(p);
                let original = serde_json::to_value(&run).unwrap();
                (Int8SemanticSourceDocumentRun::Question(run), original)
            }
        };
        p.verify_completed(&run, &mut Continue).unwrap();
        assert_eq!(serde_json::to_value(&run).unwrap(), original);
        match &mut run {
            Int8SemanticSourceDocumentRun::Summary(run) => run.model_work.forward_positions += 1,
            Int8SemanticSourceDocumentRun::Question(run) => run.model_work.forward_positions += 1,
        }
        assert_eq!(p.verify_completed(&run, &mut Continue).err().unwrap().fault.code, BatchCode::InvalidExecution);
    }
}

#[test]
fn every_cancellation_cause_survives_population_error_mapping() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let summary = summary_failure(Int8SemanticSummaryDocumentError::Source(BatchFault::cancelled(cause)), false);
        let question = question_failure(Int8SemanticQuestionDocumentError::Source(BatchFault::cancelled(cause)), false);
        assert!(summary.stop && question.stop);
        assert_eq!(summary.fault.cancellation, Some(cause));
        assert_eq!(question.fault.cancellation, Some(cause));
    }
}

#[test]
fn tiny_original_strings_keep_their_real_growth_capacity_inside_the_bound() {
    let mut source = String::new(); source.push('a');
    let mut question = String::new(); question.push('?');
    for input in [&source, &question] {
        assert!(input.capacity() <= original_capacity_bound(input.len()).unwrap());
        assert_eq!(original_capacity_bound(input.len()).unwrap(), 8);
    }
    assert_eq!(original_capacity_bound(0).unwrap(), 0);
    assert!(original_capacity_bound(usize::MAX).is_err());
}
