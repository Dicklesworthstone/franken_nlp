//! Combined QA admission and typed failures across physical scope boundaries.
use super::*;
use crate::{
    batch::{BatchCode, BatchFault},
    candidate_cli::source_semantic::question::tests::{command, options},
    native_engine::strict_int8::StrictInt8Error,
    tasks::{judge::quantized::{Int8JudgeError, faithfulness_map::Int8FaithfulnessMapError},
        mapreduce::MapReduceError},
};

fn quote_fixture(flags: &[&str]) -> (QuestionDocumentLimits, Int8SemanticQuestionDocumentRequirements, u64) {
    let cmd = command(flags); let document = cmd.validate().unwrap(); let options = options(&document);
    let config = cmd.configuration(&document, Default::default(), &options).unwrap();
    let host = Int8SemanticQuestionDocumentHostLimits {
        native: NativeLimits { context_tokens: document.common.context_tokens, allocator_reserve_bytes: 64 * MIB,
            run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1000, cleanup_reserve_bytes: 65_536 } },
        judge_planning: semantic_cli::judge_limits(&options), review: cmd.review_limits(&document, &options).unwrap(),
        preparation_reserve_bytes: document.shared.preparation_bytes,
        reduction_reserve_bytes: document.reduction_reserve_bytes,
    };
    let quote = int8_semantic_question_document_requirements(config, &options, &document.encoding,
        document.encoding_work, host, document.prefill,
        (document.shared.compute.threads > 1).then_some(document.shared.compute.threads)).unwrap();
    let caller = 2 * QuestionSemanticDocumentCommand::envelope_bytes(&options).unwrap() as u64;
    (document, quote, caller)
}

#[test]
fn complete_quote_covers_both_inputs_generation_review_and_all_schedules() {
    for flags in [&[][..], &["--prefill-rows", "3"][..], &["--compute-threads", "4"][..],
        &["--compute-threads", "4", "--prefill-rows", "3"][..],
        &["--hierarchical-answer", "--answer-max-passes", "4"][..],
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
fn forged_native_worker_and_publication_quotes_cannot_pass_admission() {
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
}

#[test]
fn combined_and_nested_failures_keep_budget_resource_and_contract_categories() {
    for error in [
        Int8SemanticQuestionDocumentError::WorkBudget,
        Int8SemanticQuestionDocumentError::ClaimBudget,
        Int8SemanticQuestionDocumentError::OutputBudget,
        Int8SemanticQuestionDocumentError::Source(BatchCode::WorkLimit.into()),
        Int8SemanticQuestionDocumentError::Source(BatchCode::OutputLineLimit.into()),
        Int8SemanticQuestionDocumentError::Semantic(Int8SourceSemanticError::ClaimBudget),
        Int8SemanticQuestionDocumentError::Judge(Int8FaithfulnessMapError::Work),
        Int8SemanticQuestionDocumentError::Judge(Int8FaithfulnessMapError::Chunk(MapReduceError::TokenizerBudget)),
        Int8SemanticQuestionDocumentError::Judge(Int8FaithfulnessMapError::Judge(Int8JudgeError::WorkBudget)),
        Int8SemanticQuestionDocumentError::Judge(Int8FaithfulnessMapError::Judge(
            Int8JudgeError::Native(StrictInt8Error::Work))),
    ] { assert_eq!(document_error(error).code(), ErrorCode::BudgetOrTimeout); }
    for code in [BatchCode::Allocation, BatchCode::Admission] {
        assert_eq!(document_error(Int8SemanticQuestionDocumentError::Source(code.into())).code(),
            ErrorCode::AdmissionOrResourceLimit);
    }
    for (error, code) in [
        (Int8SemanticQuestionDocumentError::Contract, ErrorCode::Usage),
        (Int8SemanticQuestionDocumentError::Allocation, ErrorCode::AdmissionOrResourceLimit),
        (Int8SemanticQuestionDocumentError::AlreadyExecuted, ErrorCode::Generic),
        (Int8SemanticQuestionDocumentError::Accounting, ErrorCode::Generic),
    ] { assert_eq!(document_error(error).code(), code); }
}

#[test]
fn original_cancellation_survives_source_review_and_physical_scope() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for error in [
            Int8SemanticQuestionDocumentError::Cancelled(cause),
            Int8SemanticQuestionDocumentError::Source(BatchFault::cancelled(cause)),
            Int8SemanticQuestionDocumentError::Semantic(Int8SourceSemanticError::Cancelled(cause)),
            Int8SemanticQuestionDocumentError::Judge(Int8FaithfulnessMapError::Judge(Int8JudgeError::Cancelled(cause))),
            Int8SemanticQuestionDocumentError::Judge(Int8FaithfulnessMapError::Judge(
                Int8JudgeError::Native(StrictInt8Error::Cancelled(cause)))),
        ] {
            assert_eq!(host_error(HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(HostedError::SemanticQuestionDocument(error))),
            }), CandidateError::cancelled(cause));
        }
    }
}

#[test]
fn supervised_stop_retains_known_task_failure_and_its_original_cause() {
    for cause in [DecodeCancellationKind::FailFast, DecodeCancellationKind::LinkedExit] {
        for (inner, code) in [
            (Int8SemanticQuestionDocumentError::WorkBudget, ErrorCode::BudgetOrTimeout),
            (Int8SemanticQuestionDocumentError::Allocation, ErrorCode::AdmissionOrResourceLimit),
        ] {
            let error = HostedError::Stopped { stop: crate::hosted::RunStop {
                kind: cause, runtime_reason: None, runtime_checkpoint_error: None,
            }, task_error: Some(Box::new(HostedError::SemanticQuestionDocument(inner))) };
            let failure = host_error(error);
            assert_eq!(failure.code(), code); assert_eq!(failure.cancellation(), Some(cause));
        }
    }
}
