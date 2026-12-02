//! Real pinned compiler and cumulative-invocation contract regressions.
use super::*;
use crate::{native_engine::portable_int8::ProjectionWork,
    tasks::extract::semantic::int8::document::tests::population_fixture,
    tokenizer::untrusted::SafeBpeLimits};
const SOURCE: &str = "The amount is 7. The name is Alice. Café 上海 😀 <think> stays literal.";
fn maximum() -> Int8Work { Int8Work { forward_positions: u64::MAX, projected_logits: u64::MAX,
    attention_pairs: u64::MAX, projections: ProjectionWork { dot_products: u64::MAX, multiply_accumulates: u64::MAX } } }
fn compact() -> UntrustedEncoding { UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
    max_input_bytes: 1 << 20, max_output_tokens: 1 << 20, max_pair_checks: 1 << 26, max_pair_bytes: 1 << 29 }) }
fn factory(encoding: UntrustedEncoding) -> Int8SemanticObjectDocumentBatchPlanner {
    let (object, request, judge, identity, planning, options, extraction, review) = population_fixture(encoding);
    let v = extraction.mapping.verification;
    let limits = Int8SemanticObjectDocumentBatchLimits { max_model_work: maximum(),
        max_mask_node_visits: extraction.mapping.mapping.max_mask_visits * 3,
        max_verification: GroundingBudget { max_fields: v.max_fields * 3,
            max_matches: v.max_matches * 3, max_scan_steps: v.max_scan_steps * 3 } };
    Int8SemanticObjectDocumentBatchPlanner::new(object, request, judge, identity, planning, options, extraction, review, limits).unwrap()
}
fn document(text: &str) -> BatchDocument<ExtractionDocumentArgs> {
    BatchDocument { id: "original".into(), text: text.into(), task_args: None }
}
fn context(seq: u64, epoch: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: seq, epoch, input_line: seq, byte_offset: 0 }
}

#[test]
fn original_source_unicode_and_factory_identity_survive_preparation_and_drop() {
    fn send_sync<T: Send + Sync>() {} send_sync::<Int8SemanticObjectDocumentBatchPlanner>();
    let compiler = factory(UntrustedEncoding::ByteFallback);
    let prepared = compiler.prepare(document(SOURCE), &mut Continue).unwrap();
    assert_eq!(prepared.source.as_str(), SOURCE); assert!(prepared.chunk_count() > 1);
    assert_eq!(prepared.identities.len(), prepared.chunk_count());
    let original = Arc::downgrade(&prepared.source);
    let same = compiler.plan(SOURCE, &mut Continue, false).unwrap();
    compiler.compare(&prepared, &same).unwrap();
    let changed = SOURCE.replace("Alice", "Elise"); assert_eq!(changed.len(), SOURCE.len());
    assert!(compiler.compare(&prepared, &compiler.plan(&changed, &mut Continue, false).unwrap()).is_err());
    assert!(factory(UntrustedEncoding::ByteFallback).verify_prepared(&prepared).is_err());
    drop(prepared); assert_eq!(original.upgrade().unwrap().as_str(), SOURCE);
    drop(compiler); assert!(original.upgrade().is_none());
}

#[test]
fn compact_preparation_and_reconstruction_share_actual_spent_work_without_refresh() {
    let compiler = factory(compact());
    let prepared = compiler.prepare(document(SOURCE), &mut Continue).unwrap();
    let first = compiler.encoding_work().unwrap().unwrap(); assert_eq!(first, prepared.encoding_work);
    assert!(first.input_bytes() > 0);
    let reconstructed = compiler.plan(SOURCE, &mut Continue, true).unwrap();
    compiler.compare(&prepared, &reconstructed).unwrap();
    assert_eq!(compiler.encoding_work().unwrap(), Some(first.checked_add(first).unwrap()));
    let reconstructed = reconstructed.with_prior_preparation_encoding_work(prepared.encoding_work).unwrap();
    assert_eq!(reconstructed.input_encoding_work(), compiler.encoding_work().unwrap());
    // Holding the actual invocation counter excludes alias/reentrant planning.
    compiler.extraction.base_planner().with_map_document_encoding_work(|_, _| {
        assert!(compiler.encoding_work().is_err());
        assert!(compiler.plan(SOURCE, &mut Continue, true).is_err());
    }).unwrap();
    assert_eq!(compiler.encoding_work().unwrap(), Some(first.checked_add(first).unwrap()));
}

#[test]
fn native_mask_and_verification_attempt_debits_are_atomic_and_survive_flush_epochs() {
    let compiler = factory(UntrustedEncoding::ByteFallback);
    let mut ledger = Ledger::default();
    ledger.begin(&compiler, context(1, 1)).unwrap();
    assert_eq!(ledger.work, compiler.options.max_model_work);
    assert_eq!(ledger.masks, compiler.extraction_limits.mapping.mapping.max_mask_visits);
    assert!(ledger.failed); assert!(ledger.begin(&compiler, context(2, 2)).is_err());
    ledger.failed = false; ledger.begin(&compiler, context(2, 2)).unwrap();
    ledger.failed = false; ledger.begin(&compiler, context(3, 3)).unwrap();
    let prior = (ledger.work, ledger.masks, ledger.verification, ledger.sequence);
    ledger.failed = false; assert!(ledger.begin(&compiler, context(4, 4)).is_err());
    assert_eq!((ledger.work, ledger.masks, ledger.verification, ledger.sequence), prior);
    assert!(ledger.failed);
}

#[test]
fn each_native_axis_can_exhaust_without_mutating_the_other_debits() {
    for axis in 0..5 {
        let mut compiler = factory(UntrustedEncoding::ByteFallback);
        let value = compiler.options.max_model_work;
        match axis { 0 => compiler.limits.max_model_work.forward_positions = value.forward_positions,
            1 => compiler.limits.max_model_work.projected_logits = value.projected_logits,
            2 => compiler.limits.max_model_work.attention_pairs = value.attention_pairs,
            3 => compiler.limits.max_model_work.projections.dot_products = value.projections.dot_products,
            _ => compiler.limits.max_model_work.projections.multiply_accumulates = value.projections.multiply_accumulates }
        let mut ledger = Ledger::default(); ledger.begin(&compiler, context(1, 1)).unwrap(); ledger.failed = false;
        let before = (ledger.work, ledger.masks, ledger.verification);
        assert!(ledger.begin(&compiler, context(2, 2)).is_err());
        assert_eq!((ledger.work, ledger.masks, ledger.verification), before);
    }
}

#[test]
fn overrides_and_empty_or_oversized_sources_fail_before_encoding() {
    let compiler = factory(compact());
    let mut overridden = document(SOURCE); overridden.task_args = Some(ExtractionDocumentArgs::default());
    assert_eq!(compiler.prepare(overridden, &mut Continue).err().unwrap().fault.code, BatchCode::InvalidEnvelope);
    for source in [String::new(), "x".repeat(compiler.source_bytes_limit() + 1)] {
        assert_eq!(compiler.prepare(document(&source), &mut Continue).err().unwrap().fault.code, BatchCode::DocumentLimit);
    }
    assert_eq!(compiler.encoding_work().unwrap(), Some(SafeBpeWork::default()));
}

#[test]
fn all_terminal_causes_remain_typed_before_work_and_after_refusal() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) } }
    let compiler = factory(compact());
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout, DecodeCancellationKind::Deadline,
        DecodeCancellationKind::PollQuota, DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled, DecodeCancellationKind::ResourceUnavailable,
        DecodeCancellationKind::Shutdown, DecodeCancellationKind::LinkedExit] {
        let error = compiler.prepare(document(SOURCE), &mut Stop(cause)).err().unwrap();
        assert_eq!(error.fault.cancellation, Some(cause)); assert!(error.stop);
    }
    assert_eq!(compiler.encoding_work().unwrap(), Some(SafeBpeWork::default()));
}

#[test]
fn unwind_poison_prevents_reusing_an_ambiguous_invocation_counter() {
    let compiler = factory(compact());
    compiler.prepare(document(SOURCE), &mut Continue).unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _: Result<(), BatchFault> = compiler.extraction.base_planner().with_map_document_encoding_work(|_, _| panic!("fixture"));
    })).is_err());
    assert!(compiler.encoding_work().is_err());
    assert!(compiler.prepare(document(SOURCE), &mut Continue).is_err());
}

#[test]
fn one_invocation_claim_keeps_per_record_reuse_but_refuses_aliases_and_stale_sources() {
    let compiler = factory(UntrustedEncoding::ByteFallback);
    compiler.claim_invocation().unwrap();
    let first = compiler.prepare(document(SOURCE), &mut Continue).unwrap();
    compiler.verify_prepared(&first).unwrap();
    assert_eq!(compiler.claim_invocation().unwrap_err().code, BatchCode::Admission);
    // A fixed factory can keep serving records without renewing its invocation.
    let second = compiler.prepare(document(SOURCE), &mut Continue).unwrap();
    compiler.verify_prepared(&second).unwrap();
    assert_eq!(compiler.verify_prepared(&first).err().unwrap().fault.code, BatchCode::Admission);
    assert!(!Arc::ptr_eq(&first.source, &second.source));
    let current = Arc::downgrade(&second.source);
    drop(second); assert!(current.upgrade().is_some());
    drop(first); assert!(current.upgrade().is_some());
    drop(compiler); assert!(current.upgrade().is_none());
}

#[test]
fn nested_tokenizer_masks_reconciliation_and_review_limits_keep_budget_failure_codes() {
    use crate::{native_engine::{constrained::JsonDecodeError, constrained_int8::Int8JsonError,
            strict_int8::StrictInt8Error},
        tasks::{extract::{ExtractError, quantized::Int8ExtractError,
                object_reconcile::RootObjectError, semantic::{SemanticError, int8::Int8SemanticError}},
            judge::{JudgeError, quantized::{Int8JudgeError, faithfulness_map::Int8FaithfulnessMapError}},
            mapreduce::MapReduceError, source_planning::quantized::{Int8SourceError, long::Int8SourceMapError}}};
    use Int8SemanticObjectDocumentError as E;
    for fatal in [false, true] {
        let errors = vec![
            E::Extraction(Int8ObjectExtractionMapError::Map(Int8SourceMapError::WorkLimit)),
            E::Extraction(Int8ObjectExtractionMapError::Map(Int8SourceMapError::Chunk(MapReduceError::TokenizerBudget))),
            E::Extraction(Int8ObjectExtractionMapError::Map(Int8SourceMapError::Source(Int8SourceError::Extraction(
                Int8ExtractError::Extraction(ExtractError::Contract("source encoding work budget exceeded")))))),
            E::Extraction(Int8ObjectExtractionMapError::Map(Int8SourceMapError::Source(Int8SourceError::Extraction(
                Int8ExtractError::Native(Int8JsonError::Decode(JsonDecodeError::BudgetExceeded("mask"))))))),
            E::Extraction(Int8ObjectExtractionMapError::Reconciliation(RootObjectError::Limit)),
            E::Semantic(Int8SemanticError::WorkBudget),
            E::Semantic(Int8SemanticError::Semantic(SemanticError::Limit("claims"))),
            E::JudgeMap(Int8FaithfulnessMapError::Work),
            E::JudgeMap(Int8FaithfulnessMapError::Judge(Int8JudgeError::Task(JudgeError::Limit("tokenizer_pair_bytes")))),
            E::JudgeMap(Int8FaithfulnessMapError::Judge(Int8JudgeError::Native(StrictInt8Error::Work))),
        ];
        for error in errors {
            let failure = document_failure(error, fatal);
            assert_eq!(failure.fault.code, BatchCode::WorkLimit);
            assert_eq!(failure.stop, fatal); assert_eq!(failure.fault.cancellation, None);
        }
    }
    let failure = document_failure(E::JudgeMap(Int8FaithfulnessMapError::Allocation), false);
    assert_eq!(failure.fault.code, BatchCode::Allocation); assert!(failure.stop);
    let failure = document_failure(E::Extraction(Int8ObjectExtractionMapError::Reconciliation(
        RootObjectError::MissingRequired)), true);
    assert_eq!(failure.fault.code, BatchCode::Execution); assert!(failure.stop);
}
