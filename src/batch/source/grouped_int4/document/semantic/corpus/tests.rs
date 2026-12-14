//! Real model-bound source/judge preparation and pure population accounting.
//! These tests do not execute a native forward or assert semantic quality.
use super::*;
use crate::native_engine::portable_int8::ProjectionWork;

const SOURCE: &str = "Alice met βob.\r\nCarol met Dave. Café 上海 😀 <think> stays literal.";
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct StopAfterFirst { cause: DecodeCancellationKind, checks: usize }
impl DecodeStepControl for StopAfterFirst {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.checks += 1;
        (self.checks > 1).then_some(self.cause)
    }
}

/// Shared corpus/host/job fixture built from the existing genuine sealed
/// complete-document preparation. Only population allowances are enlarged.
pub(crate) fn planner(mode: usize, compact: bool, attempts: u64)
    -> Arc<Int4SemanticSourceDocumentBatchPlanner> {
    assert!((1..=4).contains(&attempts));
    let PreparedInt4SemanticSourceDocument {
        factory, source, judge, options, review, expected, attempted, review_encoding_work,
    } = super::super::tests::fixture(mode, compact);
    drop((source, expected, attempted, review_encoding_work));
    let mut factory = Arc::try_unwrap(factory).unwrap_or_else(|_| panic!("fixture retained a foreign factory owner"));
    let mut combined = Int4Work::default();
    for _ in 0..attempts { combined = combined.checked_add(options.max_model_work).unwrap(); }
    factory.run_limits.max_model_work = combined;
    factory.run_limits.max_mask_visits *= attempts;
    factory.run_limits.max_verification.max_fields *= attempts as usize;
    factory.run_limits.max_verification.max_matches *= attempts as usize;
    factory.run_limits.max_verification.max_scan_steps *= attempts;
    factory.run_limits.max_summary_scan_steps *= attempts;
    let max_encoding_work = factory.map_document_encoding_limits().map(|per| SafeBpeWorkLimits {
        max_input_bytes: per.max_input_bytes * attempts,
        max_output_tokens: per.max_output_tokens * attempts,
        max_pair_checks: per.max_pair_checks * attempts,
        max_pair_bytes: per.max_pair_bytes * attempts,
    });
    Arc::new(Int4SemanticSourceDocumentBatchPlanner::new(Arc::new(factory), judge, options, review,
        Int4SemanticSourceDocumentBatchLimits { max_model_work: combined, max_encoding_work }).unwrap())
}
fn document() -> BatchDocument<SourceDocumentArgs> {
    BatchDocument { id: "first".to_owned(), text: SOURCE.to_owned(), task_args: None }
}
pub(crate) fn prepare(factory: &Int4SemanticSourceDocumentBatchPlanner, source: &str)
    -> Arc<PreparedInt4SemanticSourceDocument> {
    factory.prepare(BatchDocument { id: "item".to_owned(), text: source.to_owned(), task_args: None },
        &mut Continue).unwrap()
}
fn work(n: u64) -> Int4Work {
    Int4Work { forward_positions: n, projected_logits: n, attention_pairs: n,
        projections: ProjectionWork { dot_products: n, multiply_accumulates: n } }
}
fn axis(work: &mut Int4Work, index: usize) -> &mut u64 {
    match index { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}
fn verification(n: usize) -> GroundingBudget {
    GroundingBudget { max_fields: n, max_matches: n, max_scan_steps: n as u64 }
}
fn source_limits(n: u64) -> Int4SourceDocumentBatchLimits {
    Int4SourceDocumentBatchLimits { max_model_work: work(n), max_mask_visits: n,
        max_verification: verification(n as usize), max_summary_scan_steps: n, max_keyphrase_scan_work: 0 }
}
fn context(sequence: u64, epoch: u64, line: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: sequence, epoch, input_line: line, byte_offset: line * 64 }
}

#[test]
fn all_five_modes_prepare_real_complete_documents_under_one_fixed_source_and_judge() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Int4SemanticSourceDocumentBatchPlanner>();
    for mode in 0..5 { for compact in [false, true] {
        let factory = planner(mode, compact, 2);
        let prepared = factory.prepare(document(), &mut Continue).unwrap();
        factory.verify_prepared(&prepared).unwrap();
        assert!(prepared.preflight_metadata().chunk_count() > 1);
        assert_eq!(prepared.source_bytes(), SOURCE.len());
        assert_eq!(prepared.execution_identities().len(), prepared.preflight_metadata().chunk_count());
        assert!(std::ptr::eq(prepared.factory(), factory.factory()));
        assert_eq!(prepared.judge_identity(), factory.judge_identity());
        assert_eq!(prepared.options().max_model_work, factory.options().max_model_work);
        assert_eq!(prepared.input_encoding_work().unwrap().is_some(), compact);
        assert!(factory.retained_input_capacity_bytes().unwrap() >= SOURCE.len() as u64);
        assert_eq!(prepared.question_bytes() > 0, mode >= 3);
    } }
}

#[test]
fn current_preparation_is_sealed_to_its_population_and_retained_by_the_outer_owner() {
    let factory = planner(4, true, 2);
    let prepared = factory.prepare(document(), &mut Continue).unwrap();
    let weak = Arc::downgrade(&prepared);
    let foreign = planner(4, true, 2);
    assert!(foreign.verify_prepared(&prepared).is_err());
    drop(prepared);
    assert!(weak.upgrade().is_some());
    factory.claim_invocation().unwrap();
    assert!(factory.claim_invocation().is_err());
    let previous = weak.upgrade().unwrap();
    let next = factory.prepare(document(), &mut Continue).unwrap();
    assert!(factory.verify_prepared(&previous).is_err());
    factory.verify_prepared(&next).unwrap();
    drop(previous);
    assert!(weak.upgrade().is_none());
}

#[test]
fn failed_consuming_preparation_keeps_original_source_and_private_shared_question() {
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Deadline] {
        let factory = planner(4, true, 2);
        let result = factory.prepare(document(), &mut StopAfterFirst { cause, checks: 0 });
        assert_eq!(result.err().unwrap().fault.cancellation, Some(cause));
        let current = factory.current.lock().unwrap();
        let Some(Retained::Original(original)) = &*current else { panic!("original input was released"); };
        assert_eq!(original.as_str(), SOURCE);
        drop(current);
        assert!(factory.retained_input_capacity_bytes().unwrap() > SOURCE.len() as u64);
    }
}

#[test]
fn record_arguments_cannot_override_the_private_question_or_review_policy() {
    for raw in [r#"{}"#, r#"{"id":"a","text":"Alice"}"#] {
        if raw == "{}" { assert!(serde_json::from_str::<SourceDocumentArgs>(raw).is_ok()); }
        else { assert!(serde_json::from_str::<BatchDocument<SourceDocumentArgs>>(raw).is_ok()); }
    }
    for raw in [r#"{"question":"other"}"#, r#"{"semantic_options":{}}"#, r#"[]"#, r#"{"max_model_work":1}"#] {
        assert!(serde_json::from_str::<SourceDocumentArgs>(raw).is_err());
    }
    let factory = planner(0, false, 1);
    let mut input = document();
    input.text = String::with_capacity(original_capacity_bound(factory.factory.document_limits().chunks.max_input_bytes).unwrap() + 1);
    input.text.push_str("x");
    assert_eq!(factory.prepare(input, &mut Continue).err().unwrap().fault.code, BatchCode::DocumentLimit);
}

#[test]
fn combined_and_source_work_each_check_all_five_axes_before_any_debit_commits() {
    for source in [false, true] { for selected in 0..5 {
        let mut ledger = Ledger::default();
        let mut source_cap = source_limits(10);
        let mut combined_cap = work(10);
        *axis(if source { &mut source_cap.max_model_work } else { &mut combined_cap }, selected) = 1;
        let result = ledger.begin(source_cap, verification(1), 1, combined_cap, work(2), work(2), 1, context(1, 1, 1));
        assert_eq!(result.err().unwrap().fault.code, BatchCode::WorkLimit);
        assert!(ledger.failed);
        assert_eq!(ledger.work, Int4Work::default());
        assert_eq!(ledger.source, Int4Work::default());
        assert_eq!(ledger.masks, 0);
        assert_eq!(ledger.verification, verification(0));
        assert_eq!(ledger.summary_scan_steps, 0);
    } }
}

#[test]
fn flush_epochs_cannot_restore_native_masks_verification_or_reducer_allowances() {
    let mut ledger = Ledger::default();
    for (sequence, epoch, line) in [(1, 1, 1), (2, 2, 3)] {
        ledger.begin(source_limits(2), verification(1), 1, work(2), work(1), work(1), 1,
            context(sequence, epoch, line)).unwrap();
        ledger.failed = false; // successful physical task completion
    }
    assert_eq!(ledger.work, work(2));
    assert_eq!(ledger.source, work(2));
    assert_eq!(ledger.masks, 2);
    assert_eq!(ledger.verification, verification(2));
    assert_eq!(ledger.summary_scan_steps, 2);
    assert_eq!(ledger.begin(source_limits(2), verification(1), 1, work(2), work(1), work(1), 1,
        context(3, 3, 5)).err().unwrap().fault.code, BatchCode::WorkLimit);
    assert_eq!(ledger.work, work(2));
}

#[test]
fn request_identity_must_advance_monotonically_across_flushes() {
    for next in [context(1, 2, 3), context(2, 1, 3), context(2, 3, 2), context(2, 0, 3)] {
        let mut ledger = Ledger::default();
        ledger.begin(source_limits(10), verification(1), 1, work(10), work(1), work(1), 1,
            context(1, 2, 2)).unwrap();
        ledger.failed = false;
        assert_eq!(ledger.begin(source_limits(10), verification(1), 1, work(10), work(1), work(1), 1,
            next).err().unwrap().fault.code, BatchCode::InvalidExecution);
        assert_eq!(ledger.work, work(1));
    }
}

#[test]
fn complete_tokenizer_reservations_survive_failed_preparations_and_check_every_axis() {
    let per = SafeBpeWorkLimits { max_input_bytes: 2, max_output_tokens: 3, max_pair_checks: 5, max_pair_bytes: 7 };
    let cap = SafeBpeWorkLimits { max_input_bytes: 4, max_output_tokens: 6, max_pair_checks: 10, max_pair_bytes: 14 };
    let mut ledger = Ledger::default();
    ledger.reserve_encoding(Some(per), Some(cap)).unwrap();
    ledger.failed = false; // a rejected preparation never resets encoding
    ledger.reserve_encoding(Some(per), Some(cap)).unwrap();
    let spent = ledger.encoding;
    assert_eq!(spent, Int4SemanticDocumentEncodingReservation { input_bytes: 4, output_tokens: 6,
        pair_checks: 10, pair_bytes: 14 });
    assert!(ledger.reserve_encoding(Some(per), Some(cap)).is_err());
    assert_eq!(ledger.encoding, spent);
    for axis in 0..4 {
        let mut cap = per;
        match axis { 0 => cap.max_input_bytes -= 1, 1 => cap.max_output_tokens -= 1,
            2 => cap.max_pair_checks -= 1, _ => cap.max_pair_bytes -= 1 }
        assert!(Ledger::default().reserve_encoding(Some(per), Some(cap)).is_err());
    }
    assert!(Ledger::default().reserve_encoding(None, Some(cap)).is_err());
    assert!(Ledger::default().reserve_encoding(Some(per), None).is_err());
}
