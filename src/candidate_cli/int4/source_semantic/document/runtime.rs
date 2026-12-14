//! One bounded owned generation/review result through physical drain and publication.
use super::*;
use std::{sync::Arc, time::{Duration, Instant}};
use crate::{
    MemoryClass, NlpEngine,
    batch::{BatchCode, BatchFault, source::grouped_int4::document::{
        Int4SourceDocumentBatchLimits, Int4SourceDocumentBatchPlanner,
        semantic::{Int4SemanticSourceDocumentError, PreparedInt4SemanticSourceDocument}}},
    hosted::{CancellationToken, HostedError, Int4HostError, NativeLimits, RunLimits,
        Int4SemanticSourceDocumentHostLimits, Int4SemanticSourceDocumentRequirements,
        int4_semantic_source_document_requirements},
    native_engine::{decode::{DecodeCancellationKind, DecodeStepControl},
        generation::grouped_int4::INT4_SOURCE_FORMAT,
        strict_int4::{Int4ModelError, Int4Work, StrictInt4Error,
            weights::snapshot::{Int4SnapshotError, INT4_SNAPSHOT_VERSION}}},
    tasks::{judge::grouped_int4::{Int4JudgePlanner, faithfulness_map::Int4FaithfulnessMapError},
        source_planning::grouped_int4::semantic::{Int4SourceSemanticError, SOURCE_SEMANTIC_CALIBRATION}},
    tokenizer::untrusted::UntrustedEncoding,
};

struct DeadlineControl { started: Instant, deadline: Duration }
impl DecodeStepControl for DeadlineControl {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        (self.started.elapsed() >= self.deadline).then_some(DecodeCancellationKind::Deadline)
    }
}

pub(super) fn execute(args: Int4Args, command: DocumentArgs, _admitted: source_map::MapLimits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), Failure> {
    let started = Instant::now();
    let mut limits = command.validate(&args)?;
    let initial = limits.common;
    let deadline = Duration::from_secs(args.timeout_seconds);
    let remaining = || deadline.checked_sub(started.elapsed()).filter(|time| !time.is_zero())
        .ok_or_else(|| cancelled(DecodeCancellationKind::Deadline));
    let engine = NlpEngine::builder().resource_config(compute::resource_config(initial))
        .build().map_err(|_| CandidateError::Runtime)?;
    let lease = engine.resources().acquire_lease();
    let _caller = lease.reserve(MemoryClass::JobBuffers, initial.preparation_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    let options = parse_options(&read_local(&command.semantic_options, OPTIONS_BYTES, &remaining)?)?;
    let review = command.review_limits(&args, initial, &options)?;
    // The complete semantic allowance only tightens the generation ceiling.
    // Early EOS never donates its reserved work to later review passes.
    limits.mapping.max_model_work = meet(limits.mapping.max_model_work, options.max_model_work);
    let budget = command.document.source.budget(&args, initial);
    let planning = command.document.planning(&args);
    let raw = command.document.source.options_path().map(|path|
        read_local(path, crate::candidate_cli::source::OPTIONS_BYTES, &remaining)).transpose()?;
    let question = command.document.question_path().map(|path|
        read_local(path, crate::candidate_cli::source::OPTIONS_BYTES.min(options.limits.max_claim_bytes),
            &remaining)).transpose()?;
    // The actual bounded private question is part of the immutable task and
    // its allocation capacity participates in the quote. No stand-in task.
    let task = command.document.document_task(&args, limits, raw.as_deref(), question, 0)?;
    drop(raw);
    let run = Int4SourceDocumentBatchLimits {
        max_model_work: limits.mapping.max_model_work,
        max_mask_visits: limits.mapping.max_mask_visits,
        max_verification: task.verification(limits.mapping),
        max_summary_scan_steps: task.summary_scan_steps(), max_keyphrase_scan_work: 0,
    };
    let encoding = limits.encoding.map_or(UntrustedEncoding::ByteFallback,
        source_map::encoding::EncodingLimits::policy);
    let encoding_limits = limits.encoding.map(|settings| settings.complete);
    let judge_planning = judge_limits(&options);
    let mut host = host_limits(&args, limits, remaining()?);
    let team = (initial.compute.threads > 1).then_some(initial.compute.threads);
    let quote = int4_semantic_source_document_requirements(args.group_width, &task, budget, planning,
        limits.mapping, &options, judge_planning, review, &encoding, encoding_limits, host, team)
        .map_err(host_error)?;
    let envelope_bytes = options.limits.max_output_bytes.checked_add(4096)
        .and_then(|bytes| usize::try_from(bytes).ok()).ok_or(CandidateError::Memory)?;
    let staging_bytes = (envelope_bytes as u64).checked_mul(2).ok_or(CandidateError::Memory)?;
    let common = admit_memory(&args, initial, quote, staging_bytes)?;
    let _staging = lease.reserve(MemoryClass::JobBuffers, staging_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    // Complete native, source/review, team, output and model transition
    // admission precedes original source or model acquisition.
    remaining()?;
    let source = if args.input.as_os_str() == "-" { read_input(input, args.max_input_bytes)? }
        else { read_local(&args.input, args.max_input_bytes, &remaining)? };
    if source.is_empty() { return Err(CandidateError::Input.into()); }
    // The bounded reader may retain spare allocation capacity. Compact the
    // transferred owner while the caller's input reservation is still held.
    let source = source.into_boxed_str().into_string();
    remaining()?;
    let cancellation = CancellationToken::default();
    let model = crate::candidate_cli::int4::runtime::load_model_with_failure(
        &engine, &args, common, remaining()?, cancellation.clone(), host_error)?;
    let preparation = lease.reserve(MemoryClass::JobBuffers, quote.preparation_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    let (compiler, vocabulary) = source::planner()?;
    let factory = Int4SourceDocumentBatchPlanner::for_model(model.model_identity(), Arc::new(compiler),
        task, budget, planning, limits.mapping, run).map_err(source_error)?;
    let factory = if let Some(settings) = limits.encoding {
        factory.with_map_document_encoding(settings.policy(), settings.complete).map_err(source_error)?
    } else { factory };
    let judge = Int4JudgePlanner::for_model(model.model_identity(), options.judge_budget, judge_planning)
        .and_then(|planner| planner.with_document_encoding(encoding.clone()))
        .map_err(|error| error.cancellation().map(cancelled).unwrap_or_else(|| CandidateError::Planning.into()))?;
    let prepared = PreparedInt4SemanticSourceDocument::new(Arc::new(factory), source, Arc::new(judge),
        options, review, &mut DeadlineControl { started, deadline }).map_err(document_error)?;
    let factory = prepared.factory();
    let actual = int4_semantic_source_document_requirements(prepared.group_width(), factory.task(),
        factory.task_budget(), factory.planning_limits(), factory.document_limits(), prepared.options(),
        prepared.judge_planning_limits(), prepared.judge_mapping_limits(), prepared.input_encoding(),
        prepared.encoding_work_limits(), host, team).map_err(host_error)?;
    if quote != actual || prepared.source_capacity_bytes() > limits.mapping.chunks.max_input_bytes
        || prepared.input_encoding() != &encoding || prepared.encoding_work_limits() != encoding_limits {
        return Err(CandidateError::Identity.into());
    }
    remaining()?;
    let mut snapshot = common.snapshot_pin.map(|_| SnapshotRecord::new("loaded", common.snapshot_need));
    if let Some(path) = &args.save_snapshot {
        let pin = engine.save_int4_snapshot(&model, path.clone(), common.snapshot_budget(false)?,
            RunLimits { max_elapsed: remaining()?, max_checkpoints: args.snapshot_checkpoints,
                cleanup_reserve_bytes: CLEANUP_BYTES }, cancellation.clone()).map_err(host_error)?;
        if pin != model.model_identity().snapshot_pin() { return Err(CandidateError::Identity.into()); }
        snapshot = Some(SnapshotRecord::new("saved", common.snapshot_need));
    }
    host.native.run.max_elapsed = remaining()?;
    // Transfer to the host's own preparation reservation immediately before
    // its atomic admission. The immutable prepared input cannot grow here.
    drop(preparation);
    let result = if common.compute.threads > 1 {
        compute::Completion::Team(engine.execute_int4_semantic_source_document_with_threads(
            &model, prepared, Arc::new(vocabulary), host, common.kernel, common.compute.threads,
            cancellation.clone()).map_err(host_error)?)
    } else {
        compute::Completion::serial(engine.execute_int4_semantic_source_document(
            &model, prepared, Arc::new(vocabulary), host, common.kernel,
            cancellation.clone()).map_err(host_error)?)
    };
    if let Some(cause) = cancellation.cause() { return Err(cancelled(cause)); }
    remaining()?;
    let identity = model.model_identity();
    let content: String = identity.content_sha256().iter().map(|byte| format!("{byte:02x}")).collect();
    let recipe = format!("{}:group={}", identity.matrix_recipe(), identity.group_width());
    let response = Response {
        protocol: "fnlp-candidate-int4-semantic-source-document-v1", schema_version: 1,
        scope: "real-source-current-candidate-int4", evidence: "non_authoritative",
        same_model_correlated: true, calibration: SOURCE_SEMANTIC_CALIBRATION,
        model_id: "Nanbeige4.2-3B", source_revision: identity.revision(),
        source_root_sha256: identity.source_root_sha256(), model_content_sha256: &content,
        candidate_format: INT4_SOURCE_FORMAT, quant_recipe: &recipe, group_width: identity.group_width(),
        integer_kernel: common.kernel.kind().id(), snapshot,
        input_encoding: input_encoding::reported_policy(&encoding), output: result.result(),
    };
    let response = compute::Response { response: &response, compute: result.compute() };
    publish_checked(&response, envelope_bytes, output, &|| {
        if cancellation.cause().is_some() { return Err(CandidateError::Execution); }
        remaining().map(|_| ()).map_err(|_| CandidateError::Timeout)
    }).map_err(|error| match (error, cancellation.cause()) {
        (_, Some(cause)) => cancelled(cause),
        (CandidateError::Timeout, None) => cancelled(DecodeCancellationKind::Deadline),
        (error, None) => error.into(),
    })
}

pub(super) fn meet(left: Int4Work, right: Int4Work) -> Int4Work {
    Int4Work { forward_positions: left.forward_positions.min(right.forward_positions),
        projected_logits: left.projected_logits.min(right.projected_logits),
        attention_pairs: left.attention_pairs.min(right.attention_pairs),
        projections: crate::native_engine::portable_int8::ProjectionWork {
            dot_products: left.projections.dot_products.min(right.projections.dot_products),
            multiply_accumulates: left.projections.multiply_accumulates.min(right.projections.multiply_accumulates) } }
}
fn host_limits(args: &Int4Args, limits: source_map::MapLimits, remaining: Duration)
    -> Int4SemanticSourceDocumentHostLimits {
    Int4SemanticSourceDocumentHostLimits {
        native: NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: ALLOCATOR_BYTES,
            run: RunLimits { max_elapsed: remaining, max_checkpoints: args.max_checkpoints,
                cleanup_reserve_bytes: CLEANUP_BYTES } },
        preparation_reserve_bytes: limits.common.preparation_bytes,
        reduction_reserve_bytes: limits.reduction_reserve_bytes,
    }
}
fn admit_memory(args: &Int4Args, mut common: Int4Limits,
    quote: Int4SemanticSourceDocumentRequirements, staging_bytes: u64) -> Result<Int4Limits, Failure> {
    if quote.native != common.native || quote.team_workspace_bytes != common.compute.workspace_bytes {
        return Err(CandidateError::Identity.into());
    }
    let loading = if common.snapshot_pin.is_some() { common.snapshot_need.scratch_bytes }
        else { sum(&[common.source_preparation_bytes, common.load.scratch_payload_bytes])? };
    // Prepared source/judge owners are still live during optional snapshot IO.
    let saving = if args.save_snapshot.is_some() {
        sum(&[quote.preparation_bytes, common.snapshot_need.scratch_bytes])?
    } else { 0 };
    common.minimum_memory_bytes = sum(&[common.preparation_bytes, staging_bytes,
        common.load.weight_payload_bytes, ALLOCATOR_BYTES,
        loading.max(saving).max(quote.total_bytes().map_err(host_error)?), CLEANUP_BYTES])?;
    if common.minimum_memory_bytes > common.memory_bytes { return Err(CandidateError::Memory.into()); }
    Ok(common)
}
pub(super) fn read_local(path: &std::path::Path, cap: usize, remaining: &impl Fn() -> Result<Duration, Failure>)
    -> Result<String, Failure> {
    remaining()?;
    let text = read_input(&mut crate::local_io::open_document(path).map_err(|_| CandidateError::Input)?, cap)?;
    remaining()?;
    Ok(text)
}
pub(super) fn source_error(error: BatchFault) -> Failure {
    if let Some(cause) = error.cancellation { return cancelled(cause); }
    let (exit, code) = match error.code {
        BatchCode::WorkLimit | BatchCode::OutputLineLimit | BatchCode::OutputLimit =>
            (ErrorCode::BudgetOrTimeout, "semantic_source_map_budget"),
        BatchCode::Allocation | BatchCode::Admission =>
            (ErrorCode::AdmissionOrResourceLimit, "semantic_source_map_resources"),
        BatchCode::InvalidLimits => (ErrorCode::Usage, "semantic_source_map_policy"),
        BatchCode::InvalidExecution | BatchCode::Serialization =>
            (ErrorCode::Generic, "semantic_source_map_invariant"),
        _ => (ErrorCode::StructuredTaskNoResult, "semantic_source_map_no_result"),
    };
    Failure { exit, code, cancellation: None }
}
fn document_error(error: Int4SemanticSourceDocumentError) -> Failure {
    if let Some(cause) = error.cancellation() { return cancelled(cause); }
    use Int4SemanticSourceDocumentError::*;
    let (exit, code) = match error {
        Source(fault) => return source_error(fault),
        WorkBudget | ClaimBudget | OutputBudget
            | Semantic(Int4SourceSemanticError::WorkBudget | Int4SourceSemanticError::ClaimBudget)
            | Judge(Int4FaithfulnessMapError::Work | Int4FaithfulnessMapError::Output) =>
            (ErrorCode::BudgetOrTimeout, "semantic_source_map_budget"),
        Contract | Semantic(Int4SourceSemanticError::Contract) => (ErrorCode::Usage, "semantic_source_map_policy"),
        Allocation | Semantic(Int4SourceSemanticError::Allocation) | Judge(Int4FaithfulnessMapError::Allocation) =>
            (ErrorCode::AdmissionOrResourceLimit, "semantic_source_map_resources"),
        Accounting | Serialization | AlreadyExecuted
            | Semantic(Int4SourceSemanticError::InputMismatch | Int4SourceSemanticError::Accounting
                | Int4SourceSemanticError::Serialization) =>
            (ErrorCode::Generic, "semantic_source_map_invariant"),
        _ => (ErrorCode::StructuredTaskNoResult, "semantic_source_map_no_result"),
    };
    Failure { exit, code, cancellation: None }
}
pub(super) fn cancelled(cause: DecodeCancellationKind) -> Failure {
    use DecodeCancellationKind::*;
    let (exit, code) = match cause {
        Timeout | Deadline | PollQuota | CostBudget => (ErrorCode::BudgetOrTimeout, "semantic_source_map_budget"),
        User | ParentCancelled | Shutdown => (ErrorCode::Cancelled, "semantic_source_map_cancelled"),
        ResourceUnavailable => (ErrorCode::AdmissionOrResourceLimit, "semantic_source_map_resources"),
        FailFast | LinkedExit => (ErrorCode::Generic, "semantic_source_map_supervised_failure"),
        RaceLost => (ErrorCode::Generic, "semantic_source_map_root_race"),
    };
    Failure { exit, code, cancellation: Some(cause) }
}
pub(super) fn host_error(error: HostedError) -> Failure {
    match error {
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_error(*error),
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    let mut failure = host_error(*error);
                    failure.cancellation = Some(stop.kind);
                    return failure;
                }
            }
            cancelled(stop.kind)
        }
        HostedError::Int4(Int4HostError::SemanticSourceDocument(error)) => document_error(error),
        HostedError::Int4(Int4HostError::Model(Int4ModelError::Cancelled(cause)))
            | HostedError::Int4(Int4HostError::Snapshot(Int4SnapshotError::Cancelled(cause)))
            | HostedError::Int4(Int4HostError::Native(StrictInt4Error::Cancelled(cause))) => cancelled(cause),
        HostedError::Int4(Int4HostError::Judge(error)) =>
            error.cancellation().map(cancelled).unwrap_or_else(|| CandidateError::Planning.into()),
        HostedError::Int4(Int4HostError::FaithfulnessMap(error)) =>
            error.cancellation().map(cancelled).unwrap_or_else(|| CandidateError::Planning.into()),
        HostedError::Int4(Int4HostError::SourceSemantic(error)) =>
            error.cancellation().map(cancelled).unwrap_or_else(|| CandidateError::Planning.into()),
        HostedError::BatchSetup(fault) => source_error(fault),
        HostedError::Batch(error) => source_error(error.fault),
        HostedError::Reservation(_) => CandidateError::Memory.into(),
        HostedError::ModelIdentity | HostedError::ResourceDomain
            | HostedError::Int4(Int4HostError::Snapshot(Int4SnapshotError::Format
                | Int4SnapshotError::Integrity | Int4SnapshotError::Values)) => CandidateError::Identity.into(),
        HostedError::Limits(_) => CandidateError::Arguments.into(),
        _ => CandidateError::Execution.into(),
    }
}

#[derive(Serialize)]
struct SnapshotRecord { operation: &'static str, format: &'static str, file_bytes: u64 }
impl SnapshotRecord {
    fn new(operation: &'static str, need: Int4SnapshotRequirements) -> Self {
        Self { operation, format: INT4_SNAPSHOT_VERSION, file_bytes: need.file_bytes }
    }
}
#[derive(Serialize)]
struct Response<'a, T: Serialize> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str,
    same_model_correlated: bool, calibration: &'static str, model_id: &'static str,
    source_revision: &'a str, source_root_sha256: &'a str, model_content_sha256: &'a str,
    candidate_format: &'static str, quant_recipe: &'a str, group_width: usize, integer_kernel: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    snapshot: Option<SnapshotRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<&'a UntrustedEncoding>,
    output: &'a T,
}

#[cfg(test)]
mod tests;
