//! Pure complete-memory and typed failure classification, no artifact loads.
use super::*;
use crate::candidate_cli::resolve::corpus::tests::{command, policy};

#[test]
fn full_memory_quote_adds_two_planner_owners_native_rows_and_original_epoch_storage() {
    for flags in [&[][..], &["--chunked", "--compute-threads", "4", "--prefill-rows", "3"][..],
        &["--input-encoding", "safe-bpe-v1", "--compute-threads", "2"][..]] {
        let cmd = command(flags); let (args, admitted) = cmd.validate().unwrap();
        let task = cmd.configuration(admitted.common, policy()).unwrap();
        let total = memory_floor(&args, &cmd, admitted.common, admitted.transport, admitted.io_bytes, &task).unwrap();
        let (chunks, max_chunks) = cmd.chunks(&task).unwrap();
        let q = Int8EntityCorpusHostRequirements::for_config(&task, chunks, max_chunks, admitted.transport,
            native(&args, Duration::from_secs(args.timeout_seconds)), admitted.common.preparation_bytes,
            cmd.resolution.graph_reserve_mib * MIB, admitted.io_bytes, cmd.resolution.prefill.limits().unwrap()).unwrap();
        assert_eq!(total, admitted.common.weight_bytes + 192 * MIB + admitted.common.preparation_bytes
            + 4 * cmd.encoding_workspace().unwrap() + q.total_bytes().unwrap()
            + admitted.common.compute.workspace_bytes + 64 * 1024);
        assert!(total <= admitted.common.memory_bytes);
        let mut too_small = admitted.common; too_small.memory_bytes = total - 1;
        assert!(memory_floor(&args, &cmd, too_small, admitted.transport, admitted.io_bytes, &task).unwrap() > too_small.memory_bytes);
    }
}

#[test]
fn every_cancellation_class_survives_source_graph_native_and_completion_adapters() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let expected = CandidateError::cancelled(cause).code();
        for failure in [graph_failure(ResolveError::Cancelled(cause)),
            host_failure(HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause))),
            entity_failure(Int8EntityError::Source(crate::tasks::source_planning::quantized::Int8SourceError::Cancelled(cause))),
            corpus_failure(Int8EntityCorpusError::Transport(EntityStreamError::Resolution(ResolveError::Cancelled(cause))))] {
            assert_eq!(failure.cancellation, Some(cause)); assert_eq!(failure.exit, expected);
        }
    }
}

#[test]
fn input_budget_identity_structured_failure_and_unknown_delivery_remain_distinct() {
    assert_eq!(corpus_failure(Int8EntityCorpusError::Transport(EntityStreamError::InvalidRecord)).exit, ErrorCode::InputDecodeOrParse);
    assert_eq!(corpus_failure(Int8EntityCorpusError::Transport(EntityStreamError::RecordLimit)).exit, ErrorCode::BudgetOrTimeout);
    assert_eq!(host_failure(HostedError::Resolution(Int8ResolveError::WorkBudget)).exit, ErrorCode::BudgetOrTimeout);
    assert_eq!(host_failure(HostedError::Resolution(Int8ResolveError::Identity)).exit, CandidateError::Identity.code());
    assert_eq!(host_failure(HostedError::Resolution(Int8ResolveError::Accounting)).exit, ErrorCode::StructuredTaskNoResult);
    assert_eq!(corpus_failure(Int8EntityCorpusError::OutputIo).code, "entity_corpus_output_delivery_unknown");
    assert_eq!(host_failure(HostedError::Panicked).exit, ErrorCode::Generic);
    assert_eq!(stage_failure(SessionStageError::Setup(CandidateError::classified(ErrorCode::ModelNotFound))).exit,
        ErrorCode::ModelNotFound);
}

