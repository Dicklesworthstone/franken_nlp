//! Terminal failures remain typed after the complete hosted document run.
use super::*;

#[test]
fn all_original_cancellation_causes_survive_document_and_physical_scope_errors() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for depth in 0..=3 {
            let mut error = HostedError::SemanticObjectDocument(
                Int8SemanticObjectDocumentError::Cancelled(cause));
            for _ in 0..depth {
                error = HostedError::Scope {
                    source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                    physical_error: Some(Box::new(error)),
                };
            }
            let failure = host_error(error);
            assert_eq!(failure, CandidateError::cancelled(cause));
            assert_eq!(failure.cancellation(), Some(cause));
        }
    }
}

#[test]
fn known_document_failure_category_survives_supervised_stop() {
    for cause in [DecodeCancellationKind::FailFast, DecodeCancellationKind::LinkedExit] {
        let error = HostedError::Stopped { stop: crate::hosted::RunStop {
            kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::SemanticObjectDocument(
                Int8SemanticObjectDocumentError::WorkBudget))) };
        let failure = host_error(error);
        assert_eq!(failure.code(), ErrorCode::BudgetOrTimeout);
        assert_eq!(failure.cancellation(), Some(cause));
    }
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::CostBudget,
        DecodeCancellationKind::ParentCancelled] {
        let error = HostedError::Stopped { stop: crate::hosted::RunStop {
            kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::SemanticObjectDocument(
                Int8SemanticObjectDocumentError::Accounting))) };
        assert_eq!(host_error(error), CandidateError::cancelled(cause));
    }
}

#[test]
fn document_budget_and_invariant_refusals_remain_distinct() {
    for (error, code) in [
        (Int8SemanticObjectDocumentError::Contract, ErrorCode::Usage),
        (Int8SemanticObjectDocumentError::WorkBudget, ErrorCode::BudgetOrTimeout),
        (Int8SemanticObjectDocumentError::OutputBudget, ErrorCode::BudgetOrTimeout),
        (Int8SemanticObjectDocumentError::Accounting, ErrorCode::Generic),
        (Int8SemanticObjectDocumentError::Serialization, ErrorCode::Generic),
    ] {
        let failure = document_error(error);
        assert_eq!(failure.code(), code);
        let mut diagnostic = Vec::new();
        failure.write_diagnostic(&mut diagnostic).unwrap();
        assert_eq!(String::from_utf8(diagnostic).unwrap().lines().count(), 1);
    }
}

#[test]
fn late_document_cancellation_prevents_success_prefix_publication() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let failure = host_error(HostedError::SemanticObjectDocument(
            Int8SemanticObjectDocumentError::Cancelled(cause)));
        let mut output = Vec::new();
        assert_eq!(publish_checked(&"private-original-object", 4096, &mut output,
            &|| Err(failure)), Err(failure));
        assert!(output.is_empty());
    }
}

use crate::{
    batch::{BatchFault, extract::quantized::long::object::Int8ObjectExtractionMapError as ObjectError},
    candidate_cli::semantic::document::tests::{command as parsed, review_options},
    native_engine::decode::DecodeStepControl,
    tasks::{judge::{JudgeError, quantized::Int8JudgeError},
        source_planning::quantized::{Int8SourceError, long::Int8SourceMapError}},
};

#[test]
fn preparation_failures_keep_their_causes_before_the_combined_task_exists() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let errors = [
            HostedError::Int8ObjectExtractionMap(ObjectError::Map(
                Int8SourceMapError::Source(Int8SourceError::Cancelled(cause)))),
            HostedError::FaithfulnessMap(Int8FaithfulnessMapError::Judge(Int8JudgeError::Cancelled(cause))),
            HostedError::SemanticExtraction(Int8SemanticError::Semantic(
                SemanticError::Judge(JudgeError::Cancelled(cause)))),
            HostedError::BatchSetup(BatchFault::cancelled(cause)),
        ];
        for error in errors {
            let failure = host_error(error);
            assert_eq!(failure, CandidateError::cancelled(cause));
            assert_eq!(failure.cancellation(), Some(cause));
        }
    }
}

#[test]
fn planning_budget_resource_schema_identity_and_invariant_refusals_keep_distinct_codes() {
    let errors = [
        (HostedError::Int8ObjectExtractionMap(ObjectError::Map(Int8SourceMapError::WorkLimit)),
            ErrorCode::BudgetOrTimeout),
        (HostedError::Int8ObjectExtractionMap(ObjectError::Map(Int8SourceMapError::Allocation)),
            ErrorCode::AdmissionOrResourceLimit),
        (HostedError::Int8ObjectExtractionMap(ObjectError::Map(Int8SourceMapError::InvalidLimits)),
            ErrorCode::Usage),
        (HostedError::Int8ObjectExtractionMap(ObjectError::Map(Int8SourceMapError::EmptySource)),
            ErrorCode::InputDecodeOrParse),
        (HostedError::Int8ObjectExtractionMap(ObjectError::Reconciliation(RootObjectError::Schema)),
            ErrorCode::SchemaOrRecipeCompile),
        (HostedError::Int8ObjectExtractionMap(ObjectError::Reconciliation(RootObjectError::Conflict)),
            ErrorCode::StructuredTaskNoResult),
        (HostedError::FaithfulnessMap(Int8FaithfulnessMapError::Judge(Int8JudgeError::Identity)),
            ErrorCode::ArtifactIntegrityOrFormatOrVersion),
        (HostedError::FaithfulnessMap(Int8FaithfulnessMapError::Admission),
            ErrorCode::AdmissionOrResourceLimit),
        (HostedError::FaithfulnessMap(Int8FaithfulnessMapError::Serialization), ErrorCode::Generic),
        (HostedError::SemanticExtraction(Int8SemanticError::Accounting), ErrorCode::Generic),
        (HostedError::SemanticExtraction(Int8SemanticError::Semantic(SemanticError::Limit("private-claim"))),
            ErrorCode::BudgetOrTimeout),
    ];
    for (error, expected) in errors {
        let failure = host_error(error);
        assert_eq!(failure.code(), expected);
        let mut diagnostics = Vec::new();
        failure.write_diagnostic(&mut diagnostics).unwrap();
        assert!(!String::from_utf8(diagnostics).unwrap().contains("private-claim"));
    }
    for cause in [DecodeCancellationKind::FailFast, DecodeCancellationKind::LinkedExit] {
        let error = HostedError::Stopped { stop: crate::hosted::RunStop {
            kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::Int8ObjectExtractionMap(
                ObjectError::Map(Int8SourceMapError::WorkLimit)))) };
        let failure = host_error(error);
        assert_eq!(failure.code(), ErrorCode::BudgetOrTimeout);
        assert_eq!(failure.cancellation(), Some(cause));
    }
}

fn declaration(extra: &[&str]) -> (SemanticObjectDocumentCommand, CandidateArgs, Limits,
    Int8SemanticOptions, Int8SemanticObjectDocumentHostLimits) {
    let command = parsed(extra);
    let (args, limits) = command.source.validate().unwrap();
    let options = review_options(&command, limits);
    let host = Int8SemanticObjectDocumentHostLimits {
        native: crate::hosted::NativeLimits { context_tokens: args.context_tokens,
            allocator_reserve_bytes: 64 * MIB, run: crate::hosted::RunLimits {
                max_elapsed: std::time::Duration::from_secs(args.timeout_seconds),
                max_checkpoints: args.max_checkpoints, cleanup_reserve_bytes: 65_536 } },
        compiler: extract::compiler(&command.source.host),
        source: command.source.host.planning().source,
        extraction: command.mapping_limits(limits, &options).unwrap(),
        judge_planning: command::judge_limits(&options),
        review: command.review_limits(&args, limits, &options).unwrap(),
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_bytes().unwrap(),
    };
    (command, args, limits, options, host)
}

#[test]
fn complete_declared_frontier_and_caller_storage_remain_in_every_schedule_quote() {
    for extra in [vec![], vec!["--prefill-rows", "4"], vec!["--compute-threads", "2"],
        vec!["--prefill-rows", "4", "--compute-threads", "2"]] {
        let (command, args, limits, options, host) = declaration(&extra);
        let prefill = command.source.prefill().unwrap();
        let encoding = command.source.encoding_policy().unwrap();
        let quote = int8_semantic_object_document_requirements(command.source.host.task_budget(limits),
            &options, &encoding, host, prefill,
            (limits.compute.threads > 1).then_some(limits.compute.threads)).unwrap();
        let caller_extra = 2 * command.source.admit_options(&args, limits, &options).unwrap() as u64
            + RootObjectSchema::workspace_bytes(host.compiler).unwrap();
        let minimum = minimum_memory(&args, limits, quote, caller_extra).unwrap();
        assert!(minimum >= limits.weight_bytes + limits.preparation_bytes + caller_extra
            + quote.total_bytes().unwrap());
        assert_eq!(quote.team_workspace_bytes, limits.compute.workspace_bytes);
        assert_eq!(minimum_memory(&args, limits, quote, caller_extra + 1).unwrap(), minimum + 1);
        assert_eq!(minimum_memory(&args, limits, quote, u64::MAX), Err(CandidateError::Memory));
        let mut mismatched = quote;
        mismatched.team_workspace_bytes = mismatched.team_workspace_bytes.checked_add(1).unwrap();
        assert_eq!(minimum_memory(&args, limits, mismatched, caller_extra), Err(CandidateError::Identity));
        let mut mismatched = quote;
        mismatched.native = Int8MemoryRequirement::for_context(args.context_tokens / 2).unwrap();
        assert_eq!(minimum_memory(&args, limits, mismatched, caller_extra), Err(CandidateError::Identity));
    }
}

struct Control(Option<DecodeCancellationKind>);
impl DecodeStepControl for Control {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0 }
}

#[test]
fn original_object_schema_is_retained_exactly_and_claim_rules_are_checked_before_source_io() {
    let (command, _, limits, options, host) = declaration(&[]);
    let schema = r#" { "type": "object", "properties": {"amount": {"type": "integer"}},
        "required": ["amount"], "additionalProperties": false } "#.to_owned();
    let request = source_request(&command.source, &options, schema.clone(),
        command.source.host.task_budget(limits), host.extraction, &mut Control(None)).unwrap();
    assert_eq!(request.schema, schema);
    assert_eq!(request.grounding, ExtractionBatchGrounding::Structural);
    for schema in [
        r#"{"type":"array","items":{"type":"integer"},"maxItems":4}"#,
        r#"{"type":"object","properties":{"amount":{"type":"boolean"}},"required":["amount"],"additionalProperties":false}"#,
    ] {
        let error = source_request(&command.source, &options, schema.to_owned(),
            command.source.host.task_budget(limits), host.extraction, &mut Control(None)).err().expect("schema must refuse");
        assert_eq!(error.code(), ErrorCode::SchemaOrRecipeCompile);
    }
}

#[test]
fn original_verbatim_schema_requires_the_explicit_source_membership_declaration() {
    let schema = r#"{"type":"object","properties":{"amount":{"type":"integer"},
        "quote":{"type":"string","maxLength":32,"x-fnlp-source":"verbatim"}},
        "required":["amount","quote"],"additionalProperties":false}"#;
    for source_membership in [false, true] {
        let extra = if source_membership { vec!["--source-membership"] } else { vec![] };
        let (command, _, limits, options, host) = declaration(&extra);
        let request = source_request(&command.source, &options, schema.to_owned(),
            command.source.host.task_budget(limits), host.extraction, &mut Control(None));
        if source_membership {
            assert_eq!(request.unwrap().grounding, ExtractionBatchGrounding::SourceMembership);
        } else {
            assert_eq!(request.err().expect("source-membership mismatch must refuse").code(), ErrorCode::SchemaOrRecipeCompile);
        }
    }
}

#[test]
fn cancellation_during_original_schema_validation_is_not_relabelled_as_schema_failure() {
    let (command, _, limits, options, host) = declaration(&[]);
    let schema = r#"{"type":"object","properties":{"amount":{"type":"integer"}},"required":["amount"],"additionalProperties":false}"#;
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let failure = source_request(&command.source, &options, schema.to_owned(),
            command.source.host.task_budget(limits), host.extraction, &mut Control(Some(cause))).err().expect("cancelled schema preparation must refuse");
        assert_eq!(failure, CandidateError::cancelled(cause));
    }
}
