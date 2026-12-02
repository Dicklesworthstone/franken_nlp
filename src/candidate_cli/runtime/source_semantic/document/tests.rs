//! Complete admission, typed terminal failures and checked final delivery.
use super::*;
use crate::{
    candidate_cli::source_semantic::document::tests::{command, options},
    native_engine::{artifact_bridge::ArtifactBridgeError, strict_int8::StrictInt8Error},
    tasks::{extract::ExtractError, source_planning::{SourcePlanningError,
        quantized::{Int8SourceError, long::Int8SourceMapError}}},
};
use std::{cell::Cell, io};

fn quote_fixture(flags: &[&str]) -> (SummaryDocumentLimits, Int8SemanticSummaryDocumentRequirements, u64) {
    let cmd = command(flags); let document = cmd.validate().unwrap(); let options = options(&document);
    let config = cmd.configuration(&document, Default::default(), &options).unwrap();
    let host = Int8SemanticSummaryDocumentHostLimits {
        native: NativeLimits { context_tokens: document.common.context_tokens, allocator_reserve_bytes: 64 * MIB,
            run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1000, cleanup_reserve_bytes: 65_536 } },
        judge_planning: semantic_cli::judge_limits(&options), review: cmd.review_limits(&document, &options).unwrap(),
        preparation_reserve_bytes: document.shared.preparation_bytes,
        reduction_reserve_bytes: document.reduction_reserve_bytes,
    };
    let quote = int8_semantic_summary_document_requirements(config, &options, &document.encoding,
        document.encoding_work, host, document.prefill,
        (document.shared.compute.threads > 1).then_some(document.shared.compute.threads)).unwrap();
    let caller = 2 * SummarySemanticDocumentCommand::envelope_bytes(&options).unwrap() as u64;
    (document, quote, caller)
}

#[test]
fn full_quote_accounts_for_generation_review_caller_storage_and_all_four_schedules() {
    for flags in [&[][..], &["--prefill-rows", "3"][..], &["--compute-threads", "4"][..],
        &["--compute-threads", "4", "--prefill-rows", "3"][..],
        &["--synthesize-summary"][..],
        &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..],
        &["--input-encoding", "safe-bpe-v1"][..]] {
        let (document, quote, caller) = quote_fixture(flags);
        let total = minimum_memory(&document.common, document.shared, quote, caller, document.prefill).unwrap();
        assert_eq!(total, document.shared.preparation_bytes + caller + document.shared.weight_bytes
            + 192 * MIB + quote.total_bytes().unwrap().max(64 * 1024) + 65_536);
        assert_eq!(quote.team_workspace_bytes, document.shared.compute.workspace_bytes);
        assert!(quote.preparation_bytes > document.shared.preparation_bytes);
        admit_memory(&document.common, document.shared, quote, caller, document.prefill).unwrap();
        let mut tight = document.shared; tight.memory_bytes = total - 1;
        assert_eq!(admit_memory(&document.common, tight, quote, caller, document.prefill), Err(CandidateError::Memory));
        tight.memory_bytes = total;
        admit_memory(&document.common, tight, quote, caller, document.prefill).unwrap();
    }
}

#[test]
fn forged_coordinator_worker_or_native_quotes_cannot_pass_cli_admission() {
    let (document, quote, caller) = quote_fixture(&["--compute-threads", "3", "--prefill-rows", "2"]);
    for axis in 0..4 {
        let mut changed = quote;
        match axis {
            0 => changed.workspace_bytes -= 1,
            1 => changed.team_workspace_bytes -= 1,
            2 => changed.native.kv_bytes -= 1,
            _ => changed.output_reservation_bytes = u64::MAX,
        }
        assert!(minimum_memory(&document.common, document.shared, changed, caller, document.prefill).is_err());
    }
    let prefill = document.prefill.unwrap();
    assert!(same_prefill(Some(prefill), Some(prefill)));
    assert!(!same_prefill(None, Some(prefill)));
    assert!(!same_prefill(Some(prefill), Some(Int8PrefillLimits {
        max_batch_rows: prefill.max_batch_rows, max_extra_scratch_bytes: prefill.max_extra_scratch_bytes + 1,
    })));
    assert!(!same_prefill(Some(prefill), Some(Int8PrefillLimits {
        max_batch_rows: prefill.max_batch_rows + 1, max_extra_scratch_bytes: prefill.max_extra_scratch_bytes,
    })));
}

#[test]
fn actual_document_and_nested_work_failures_keep_their_frozen_categories() {
    for error in [
        Int8SemanticSummaryDocumentError::WorkBudget,
        Int8SemanticSummaryDocumentError::ClaimBudget,
        Int8SemanticSummaryDocumentError::OutputBudget,
        Int8SemanticSummaryDocumentError::Source(BatchCode::WorkLimit.into()),
        Int8SemanticSummaryDocumentError::Source(BatchCode::OutputLineLimit.into()),
        Int8SemanticSummaryDocumentError::Semantic(Int8SourceSemanticError::ClaimBudget),
        Int8SemanticSummaryDocumentError::Judge(Int8FaithfulnessMapError::Work),
        Int8SemanticSummaryDocumentError::Judge(Int8FaithfulnessMapError::Chunk(MapReduceError::TokenizerBudget)),
        Int8SemanticSummaryDocumentError::Judge(Int8FaithfulnessMapError::Judge(Int8JudgeError::WorkBudget)),
        Int8SemanticSummaryDocumentError::Judge(Int8FaithfulnessMapError::Judge(
            Int8JudgeError::Native(StrictInt8Error::Work))),
    ] { assert_eq!(document_error(error).code(), ErrorCode::BudgetOrTimeout); }
    for code in [BatchCode::Allocation, BatchCode::Admission] {
        assert_eq!(document_error(Int8SemanticSummaryDocumentError::Source(code.into())).code(),
            ErrorCode::AdmissionOrResourceLimit);
    }
    for (error, code) in [
        (Int8SemanticSummaryDocumentError::Contract, ErrorCode::Usage),
        (Int8SemanticSummaryDocumentError::Allocation, ErrorCode::AdmissionOrResourceLimit),
        (Int8SemanticSummaryDocumentError::AlreadyExecuted, ErrorCode::Generic),
        (Int8SemanticSummaryDocumentError::Accounting, ErrorCode::Generic),
    ] { assert_eq!(document_error(error).code(), code); }
    for message in ["cumulative source encoding budget exceeded", "source encoding work budget exceeded",
        "source context token budget exceeded", "source token budget exceeded", "source encoding byte budget exceeded",
        "source and context exceed aggregate byte or token budget"] {
        let source = Int8SourceError::Planning(SourcePlanningError::Extraction(ExtractError::Contract(message)));
        assert_eq!(source_error(source).code(), ErrorCode::BudgetOrTimeout);
    }
    assert_eq!(host_error(HostedError::SourceMap(Int8SourceMapError::Chunk(MapReduceError::ChunkBudget))).code(),
        ErrorCode::BudgetOrTimeout);
}

#[test]
fn all_original_cancellation_causes_survive_preparation_native_review_and_physical_scope() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let failures = [
            Int8SemanticSummaryDocumentError::Cancelled(cause),
            Int8SemanticSummaryDocumentError::Source(BatchFault::cancelled(cause)),
            Int8SemanticSummaryDocumentError::Semantic(Int8SourceSemanticError::Cancelled(cause)),
            Int8SemanticSummaryDocumentError::Judge(Int8FaithfulnessMapError::Judge(Int8JudgeError::Cancelled(cause))),
            Int8SemanticSummaryDocumentError::Judge(Int8FaithfulnessMapError::Judge(
                Int8JudgeError::Native(StrictInt8Error::Cancelled(cause)))),
        ];
        for error in failures {
            let error = HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(HostedError::SemanticSummaryDocument(error))),
            };
            assert_eq!(host_error(error), CandidateError::cancelled(cause));
        }
        assert_eq!(stage_error(SessionStageError::Artifact(ArtifactBridgeError::Cancelled(cause))),
            CandidateError::cancelled(cause));
    }
}

#[test]
fn supervised_stops_preserve_known_budget_and_resource_failures() {
    for cause in [DecodeCancellationKind::FailFast, DecodeCancellationKind::LinkedExit] {
        for (inner, code) in [
            (Int8SemanticSummaryDocumentError::WorkBudget, ErrorCode::BudgetOrTimeout),
            (Int8SemanticSummaryDocumentError::Allocation, ErrorCode::AdmissionOrResourceLimit),
        ] {
            let error = HostedError::Stopped { stop: crate::hosted::RunStop {
                kind: cause, runtime_reason: None, runtime_checkpoint_error: None,
            }, task_error: Some(Box::new(HostedError::SemanticSummaryDocument(inner))) };
            let failure = host_error(error);
            assert_eq!(failure.code(), code); assert_eq!(failure.cancellation(), Some(cause));
        }
    }
}

#[test]
fn stage_deadline_cannot_be_hidden_by_parse_error_and_never_replaces_an_observed_stop() {
    let checks = Cell::new(0);
    let result = check_stage(|| Err::<(), _>(CandidateError::Input), || {
        checks.set(checks.get() + 1);
        if checks.get() == 2 { Err(CandidateError::Timeout) } else { Ok(()) }
    });
    assert_eq!(result, Err(CandidateError::Timeout)); assert_eq!(checks.get(), 2);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let checks = Cell::new(0); let original = CandidateError::cancelled(cause);
        let result = check_stage(|| Err::<(), _>(original), || {
            checks.set(checks.get() + 1);
            if checks.get() == 2 { Err(CandidateError::Timeout) } else { Ok(()) }
        });
        assert_eq!(result, Err(original)); assert_eq!(checks.get(), 2);
    }
    let called = Cell::new(false);
    assert_eq!(check_stage(|| { called.set(true); Ok(()) }, || Err(CandidateError::Timeout)), Err(CandidateError::Timeout));
    assert!(!called.get());
}

#[test]
fn combined_publication_remains_fallible_after_native_success() {
    struct RefuseFlush { bytes: Vec<u8>, flushes: usize }
    impl Write for RefuseFlush {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { self.bytes.extend_from_slice(bytes); Ok(bytes.len()) }
        fn flush(&mut self) -> io::Result<()> { self.flushes += 1; Err(io::Error::other("fixture-only output failure")) }
    }
    let mut sink = RefuseFlush { bytes: Vec::new(), flushes: 0 };
    assert_eq!(publish_checked(&"fixture-combined-result", 4096, &mut sink, &|| Ok(())), Err(CandidateError::Output));
    assert_eq!(sink.flushes, 1);
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Deadline, DecodeCancellationKind::Shutdown] {
        let failure = CandidateError::cancelled(cause); let mut bytes = Vec::new();
        assert_eq!(publish_checked(&"fixture-combined-result", 4096, &mut bytes, &|| Err(failure)), Err(failure));
        assert!(bytes.is_empty());
    }
}
