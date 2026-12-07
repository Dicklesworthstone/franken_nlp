//! Pure CLI/runtime admission and terminal-classification regressions.
//! No model is loaded and no native forward is executed by these definitions.
use super::*;
use super::super::tests::fixture;
use crate::{
    batch::BatchCode,
    hosted::RunStop,
    native_engine::portable_int8::ProjectionWork,
    tasks::{judge::grouped_int4::Int4JudgeError,
        source_planning::grouped_int4::semantic::{Int4SourceSemanticError, Int4SourceSemanticOptions}},
};

fn quote(mode: usize, command: &DocumentArgs, args: &Int4Args,
    mut limits: source_map::MapLimits, options: &Int4SourceSemanticOptions)
    -> Int4SemanticSourceDocumentRequirements {
    limits.mapping.max_model_work = meet(limits.mapping.max_model_work, options.max_model_work);
    let budget = command.document.source.budget(args, limits.common);
    let question = (mode >= 3).then(|| "Where did Alice go? PRIVATE_RUNTIME_QUESTION".to_owned());
    let task = command.document.document_task(args, limits, None, question, 0).unwrap();
    let encoding = limits.encoding.map_or(UntrustedEncoding::ByteFallback,
        source_map::encoding::EncodingLimits::policy);
    let review = command.review_limits(args, limits.common, options).unwrap();
    int4_semantic_source_document_requirements(args.group_width, &task, budget,
        command.document.planning(args), limits.mapping, options, judge_limits(options), review,
        &encoding, limits.encoding.map(|settings| settings.complete),
        host_limits(args, limits, Duration::from_secs(30)),
        (limits.common.compute.threads > 1).then_some(limits.common.compute.threads)).unwrap()
}

#[test]
fn all_eleven_cancellation_causes_survive_generation_review_native_and_boxed_host_failures() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let expected = cancelled(cause);
        for error in [
            HostedError::Stopped { stop: RunStop { kind: cause,
                runtime_reason: None, runtime_checkpoint_error: None }, task_error: None },
            HostedError::BatchSetup(BatchFault::cancelled(cause)),
            HostedError::Int4(Int4HostError::Model(Int4ModelError::Cancelled(cause))),
            HostedError::Int4(Int4HostError::Snapshot(Int4SnapshotError::Cancelled(cause))),
            HostedError::Int4(Int4HostError::Native(StrictInt4Error::Cancelled(cause))),
            HostedError::Int4(Int4HostError::Judge(Int4JudgeError::Cancelled(cause))),
            HostedError::Int4(Int4HostError::FaithfulnessMap(
                Int4FaithfulnessMapError::Judge(Int4JudgeError::Cancelled(cause)))),
            HostedError::Int4(Int4HostError::SourceSemantic(Int4SourceSemanticError::Cancelled(cause))),
            HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::Cancelled(cause))),
            HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::Source(BatchFault::cancelled(cause)))),
            HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::Semantic(Int4SourceSemanticError::Cancelled(cause)))),
            HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::Judge(
                    Int4FaithfulnessMapError::Judge(Int4JudgeError::Cancelled(cause))))),
            HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(HostedError::Int4(Int4HostError::SemanticSourceDocument(
                    Int4SemanticSourceDocumentError::Source(BatchFault::cancelled(cause)))))),
            },
        ] {
            let failure = host_error(error);
            assert_eq!(failure.cancellation, Some(cause));
            assert_eq!(failure.exit, expected.exit);
            assert_eq!(failure.code, expected.code);
        }
        let failure = source_error(BatchFault::cancelled(cause));
        assert_eq!(failure.cancellation, Some(cause));
        assert_eq!(failure.exit, expected.exit);
    }
}

#[test]
fn supervised_stops_retain_actionable_combined_failure_and_original_stop_kind() {
    for cause in [DecodeCancellationKind::FailFast, DecodeCancellationKind::LinkedExit] {
        for (error, expected) in [
            (Int4SemanticSourceDocumentError::WorkBudget, ErrorCode::BudgetOrTimeout),
            (Int4SemanticSourceDocumentError::Source(BatchCode::WorkLimit.into()), ErrorCode::BudgetOrTimeout),
            (Int4SemanticSourceDocumentError::Allocation, ErrorCode::AdmissionOrResourceLimit),
            (Int4SemanticSourceDocumentError::Accounting, ErrorCode::Generic),
        ] {
            let failure = host_error(HostedError::Stopped {
                stop: RunStop { kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
                task_error: Some(Box::new(HostedError::Scope {
                    source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                    physical_error: Some(Box::new(HostedError::Int4(Int4HostError::SemanticSourceDocument(error)))),
                })),
            });
            assert_eq!(failure.cancellation, Some(cause));
            assert_eq!(failure.exit, expected);
        }
    }
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::Deadline] {
        let failure = host_error(HostedError::Stopped {
            stop: RunStop { kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::Int4(Int4HostError::SemanticSourceDocument(
                Int4SemanticSourceDocumentError::WorkBudget)))),
        });
        assert_eq!(failure.exit, cancelled(cause).exit);
        assert_eq!(failure.cancellation, Some(cause));
    }
}

#[test]
fn complete_generation_and_review_failures_keep_budget_resource_policy_and_invariant_classes() {
    use Int4SemanticSourceDocumentError::*;
    let cases = [
        (WorkBudget, ErrorCode::BudgetOrTimeout),
        (ClaimBudget, ErrorCode::BudgetOrTimeout),
        (OutputBudget, ErrorCode::BudgetOrTimeout),
        (Judge(Int4FaithfulnessMapError::Work), ErrorCode::BudgetOrTimeout),
        (Judge(Int4FaithfulnessMapError::Output), ErrorCode::BudgetOrTimeout),
        (Semantic(Int4SourceSemanticError::WorkBudget), ErrorCode::BudgetOrTimeout),
        (Semantic(Int4SourceSemanticError::ClaimBudget), ErrorCode::BudgetOrTimeout),
        (Source(BatchCode::WorkLimit.into()), ErrorCode::BudgetOrTimeout),
        (Source(BatchCode::OutputLineLimit.into()), ErrorCode::BudgetOrTimeout),
        (Source(BatchCode::OutputLimit.into()), ErrorCode::BudgetOrTimeout),
        (Allocation, ErrorCode::AdmissionOrResourceLimit),
        (Judge(Int4FaithfulnessMapError::Allocation), ErrorCode::AdmissionOrResourceLimit),
        (Semantic(Int4SourceSemanticError::Allocation), ErrorCode::AdmissionOrResourceLimit),
        (Source(BatchCode::Allocation.into()), ErrorCode::AdmissionOrResourceLimit),
        (Source(BatchCode::Admission.into()), ErrorCode::AdmissionOrResourceLimit),
        (Contract, ErrorCode::Usage),
        (Semantic(Int4SourceSemanticError::Contract), ErrorCode::Usage),
        (Source(BatchCode::InvalidLimits.into()), ErrorCode::Usage),
        (Accounting, ErrorCode::Generic),
        (Serialization, ErrorCode::Generic),
        (AlreadyExecuted, ErrorCode::Generic),
        (Semantic(Int4SourceSemanticError::InputMismatch), ErrorCode::Generic),
        (Semantic(Int4SourceSemanticError::Accounting), ErrorCode::Generic),
        (Semantic(Int4SourceSemanticError::Serialization), ErrorCode::Generic),
        (Source(BatchCode::InvalidExecution.into()), ErrorCode::Generic),
        (Source(BatchCode::Serialization.into()), ErrorCode::Generic),
        (Source(BatchCode::Execution.into()), ErrorCode::StructuredTaskNoResult),
    ];
    for (error, expected) in cases {
        let failure = host_error(HostedError::Int4(Int4HostError::SemanticSourceDocument(error)));
        assert_eq!(failure.exit, expected);
        assert_eq!(failure.cancellation, None);
    }
}

#[test]
fn semantic_work_limits_tighten_all_five_axes_without_enlarging_original_generation_authority() {
    let source = Int4Work { forward_positions: 11, projected_logits: 13, attention_pairs: 17,
        projections: ProjectionWork { dot_products: 19, multiply_accumulates: 23 } };
    let combined = Int4Work { forward_positions: 29, projected_logits: 7, attention_pairs: 17,
        projections: ProjectionWork { dot_products: 31, multiply_accumulates: 3 } };
    let effective = meet(source, combined);
    assert_eq!(effective, Int4Work { forward_positions: 11, projected_logits: 7, attention_pairs: 17,
        projections: ProjectionWork { dot_products: 19, multiply_accumulates: 3 } });
    let unlimited = Int4Work { forward_positions: u64::MAX, projected_logits: u64::MAX,
        attention_pairs: u64::MAX, projections: ProjectionWork {
            dot_products: u64::MAX, multiply_accumulates: u64::MAX } };
    assert_eq!(meet(source, unlimited), source);
    assert_eq!(meet(unlimited, source), source);
    for axis in 0..5 {
        let mut cap = unlimited;
        match axis {
            0 => cap.forward_positions = 0,
            1 => cap.projected_logits = 0,
            2 => cap.attention_pairs = 0,
            3 => cap.projections.dot_products = 0,
            _ => cap.projections.multiply_accumulates = 0,
        }
        let actual = meet(source, cap);
        let values = [actual.forward_positions, actual.projected_logits, actual.attention_pairs,
            actual.projections.dot_products, actual.projections.multiply_accumulates];
        let original = [11, 13, 17, 19, 23];
        for index in 0..5 { assert_eq!(values[index], if index == axis { 0 } else { original[index] }); }
    }
}

#[test]
fn every_complete_mode_admits_loading_prepared_snapshot_and_team_peaks_before_source_io() {
    for mode in 0..5 { for compact in [false, true] { for threads in [1, 4] { for route in 0..3 {
        let (command, mut args, mut limits, options) = fixture(mode, threads, compact);
        if route == 1 { args.save_snapshot = Some(PathBuf::from("new-private.snapshot")); }
        if route == 2 {
            args.source_dir = None; args.source_manifest = None;
            args.snapshot = Some(PathBuf::from("private-pinned.snapshot"));
            args.expected_model_sha256 = Some("ab".repeat(32));
            limits = command.validate(&args).unwrap();
        }
        let quote = quote(mode, &command, &args, limits, &options);
        let mut common = limits.common;
        let staging = (options.limits.max_output_bytes + 4096) * 2;
        common.memory_bytes = u64::MAX;
        let admitted = admit_memory(&args, common, quote, staging).unwrap();
        let loading = if route == 2 { common.snapshot_need.scratch_bytes }
            else { common.source_preparation_bytes + common.load.scratch_payload_bytes };
        let saving = if route == 1 { quote.preparation_bytes + common.snapshot_need.scratch_bytes } else { 0 };
        let expected = common.preparation_bytes + staging + common.load.weight_payload_bytes + ALLOCATOR_BYTES
            + loading.max(saving).max(quote.total_bytes().unwrap()) + CLEANUP_BYTES;
        assert_eq!(admitted.minimum_memory_bytes, expected, "mode {mode}, compact {compact}, threads {threads}, route {route}");
        assert_eq!(quote.team_workspace_bytes, common.compute.workspace_bytes);
        common.memory_bytes = expected;
        assert!(admit_memory(&args, common, quote, staging).is_ok());
        common.memory_bytes -= 1;
        assert_eq!(admit_memory(&args, common, quote, staging).unwrap_err().exit,
            ErrorCode::AdmissionOrResourceLimit);
    } } } }
}

#[test]
fn snapshot_scratch_and_already_prepared_complete_source_are_simultaneous() {
    let (command, mut args, limits, options) = fixture(4, 4, true);
    args.save_snapshot = Some(PathBuf::from("new-private.snapshot"));
    let quote = quote(4, &command, &args, limits, &options);
    let mut common = limits.common;
    let staging = (options.limits.max_output_bytes + 4096) * 2;
    // Make the snapshot phase the decisive peak, independently of the model
    // fixture's chosen transition scratch and complete review declaration.
    common.snapshot_need.scratch_bytes = quote.total_bytes().unwrap()
        + common.source_preparation_bytes + common.load.scratch_payload_bytes + 1;
    common.memory_bytes = u64::MAX;
    let admitted = admit_memory(&args, common, quote, staging).unwrap();
    let outside = common.preparation_bytes + staging + common.load.weight_payload_bytes + ALLOCATOR_BYTES + CLEANUP_BYTES;
    assert_eq!(admitted.minimum_memory_bytes,
        outside + quote.preparation_bytes + common.snapshot_need.scratch_bytes);
    common.memory_bytes = outside + common.snapshot_need.scratch_bytes;
    assert_eq!(admit_memory(&args, common, quote, staging).unwrap_err().exit,
        ErrorCode::AdmissionOrResourceLimit,
        "taking max(snapshot, execution) must not release the already prepared original");
}

#[test]
fn actual_native_team_capacity_and_checked_totals_cannot_escape_cli_admission() {
    let (command, args, limits, options) = fixture(1, 4, false);
    let quote = quote(1, &command, &args, limits, &options);
    let mut common = limits.common;
    common.memory_bytes = u64::MAX;
    let staging = (options.limits.max_output_bytes + 4096) * 2;
    for axis in 0..4 {
        let mut changed = quote;
        match axis {
            0 => changed.native.kv_bytes += 1,
            1 => changed.native.rope_bytes += 1,
            2 => changed.native.scratch_payload_bound += 1,
            _ => changed.team_workspace_bytes += 1,
        }
        assert_eq!(admit_memory(&args, common, changed, staging).unwrap_err().exit,
            ErrorCode::ArtifactIntegrityOrFormatOrVersion);
    }
    let overflow = Int4SemanticSourceDocumentRequirements { preparation_bytes: u64::MAX, ..quote };
    assert!(admit_memory(&args, common, overflow, staging).is_err());
    assert!(admit_memory(&args, common, quote, u64::MAX).is_err());
}
