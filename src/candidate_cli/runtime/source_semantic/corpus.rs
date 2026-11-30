//! One resident source/review stream with complete pre-IO admission.
use super::*;
use std::io::{BufRead, BufReader};
use crate::{
    batch::{BatchCode, BatchFault, source::quantized::semantic::{
        Int8SemanticSourceBatchLimits, Int8SemanticSourceBatchPlanner, Int8SemanticSourceBatchTask}},
    candidate_cli::{batch::{CandidateWriter, IO_BUFFER_BYTES}, source_semantic::{self as semantic_cli,
        corpus::{self as command, BatchCommand, BatchEnvelope}}, stream::Failure},
    hosted::corpus::{CorpusLimits, source_semantic::{Int8SourceSemanticCorpusRequirements,
        int8_source_semantic_corpus_requirements}},
    native_engine::{artifact_bridge::ArtifactBridgeError,
        strict_int8::CurrentCandidateInt8Error},
    tasks::{extract::ExtractionVocabulary, source_planning::quantized::semantic::{
        Int8SourceSemanticOptions, INT8_SOURCE_SEMANTIC_EXECUTION,
        SOURCE_SEMANTIC_SCOPE, SOURCE_SEMANTIC_CALIBRATION}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};
use super::super::source_tasks::{self, SessionStageError};

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(
    command: BatchCommand, args: CandidateArgs, limits: Limits, mut input: R, output: W)
    -> Result<(), Failure> {
    let (_, actual_limits) = command.validate().map_err(command::population_failure)?;
    let prefill = command.semantic.prefill().map_err(command::population_failure)?;
    if actual_limits != limits || args.compute != command.semantic.args.compute
        || limits.compute != command.semantic.args.compute.admit_prefill(prefill).map_err(command::population_failure)? {
        return Err(Failure::usage("semantic_source_batch_schedule_admission"));
    }
    // Declare this owner before private options, compiler and IO allocations;
    // its reservation remains live until physical stream completion.
    let session = Session::new_with_prefill(&args, limits, prefill).map_err(command::population_failure)?;
    let text = session.read(&command.semantic.args.semantic_options, &mut input, semantic_cli::OPTIONS_BYTES)
        .map_err(command::population_failure)?;
    let options = checked_stage(&session, || semantic_cli::parse_options(&text).map_err(command::population_failure))?;
    drop(text);
    let envelope = command.policy_limits(&args, limits, &options).map_err(command::population_failure)?;
    let encoding = command.semantic.encoding_policy().map_err(command::population_failure)?;
    let host = host_limits(&session, &args, limits, envelope).map_err(command::population_failure)?;
    let quote = requirements(&command, limits, &options, envelope, host, prefill)?;
    admit_memory(&args, limits, quote, prefill).map_err(command::population_failure)?;

    // Only the bounded semantic policy is read before complete source,
    // review, transport, output and worker admission. The source-options file
    // cannot reduce this declared worst-case geometry or renew native work.
    let source_options = command.semantic.args.options.as_ref().map(|path|
        session.read(path, &mut input, source::OPTIONS_BYTES).map_err(command::population_failure)).transpose()?;
    let task = checked_stage(&session, || command.load_task(source_options.as_deref(),
        command.semantic.args.host.task_budget(limits), command.semantic.args.host.planning(), &options)
        .map_err(command::population_failure))?;
    drop(source_options);
    let facts = checked_stage(&session, || session.facts_with_error_detail(&args).map_err(stage_failure))?;
    let (planner, vocabulary) = checked_stage(&session, || planner(&facts, &command.semantic, limits,
        task, options.clone(), envelope.native, envelope.encoding_work_limits))?;
    let actual = check_factory(&command, limits, &options, envelope, host, prefill, task, &planner)?;
    if actual != quote { return Err(Failure::usage("semantic_source_batch_quote_mismatch")); }
    admit_memory(&args, limits, actual, prefill).map_err(command::population_failure)?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(&args, limits, &facts,
        cancellation.clone()).map_err(stage_failure))?;
    let provenance = Provenance {
        protocol: command::PROTOCOL, schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", task: command::task_name(command.semantic.kind),
        execution: INT8_SOURCE_SEMANTIC_EXECUTION, same_model_correlated: true,
        calibration: SOURCE_SEMANTIC_CALIBRATION, evidence_scope: SOURCE_SEMANTIC_SCOPE,
        model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, compute_threads: (limits.compute.threads > 1).then_some(limits.compute.threads),
        prefill_rows: prefill.map(|p| p.max_batch_rows),
        input_encoding: input_encoding::reported_policy(&encoding),
        invocation_encoding_work_limits: envelope.encoding_work_limits,
    };
    let writer = checked_stage(&session, || CandidateWriter::new(output, &provenance,
        envelope.transport.max_output_line_bytes, envelope.output_bytes).map_err(command::population_failure))?;
    let reader: Box<dyn BufRead + Send> = checked_stage(&session, || {
        if command.semantic.args.input.as_os_str() == "-" {
            Ok(Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input)) as Box<dyn BufRead + Send>)
        } else {
            let file = crate::local_io::open_document(&command.semantic.args.input)
                .map_err(|_| command::population_failure(CandidateError::Input))?;
            Ok(Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, file)) as Box<dyn BufRead + Send>)
        }
    })?;
    let host = host_limits(&session, &args, limits, envelope).map_err(command::population_failure)?;
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let summary = session.engine.corpus_int8_semantic_source_scheduled(&model, planner, vocabulary,
        host, prefill, team, reader, writer, cancellation.clone()).map_err(host_failure)?;
    if let Some(cause) = cancellation.cause() { return Err(cancelled(cause)); }
    session.remaining().map_err(command::population_failure)?;
    command::completed(summary)
}

/// A stage cannot hide the original invocation deadline behind a parse/IO
/// error. An already observed typed stop retains precedence during cleanup.
pub(super) fn checked_stage<T>(session: &Session, stage: impl FnOnce() -> Result<T, Failure>) -> Result<T, Failure> {
    check_stage(stage, || session.remaining().map(|_| ()).map_err(command::population_failure))
}
fn check_stage<T>(stage: impl FnOnce() -> Result<T, Failure>,
    mut check: impl FnMut() -> Result<(), Failure>) -> Result<T, Failure> {
    check()?;
    let result = stage();
    let terminal = check();
    if result.as_ref().err().is_some_and(|failure| failure.cancellation.is_some()) { return result; }
    terminal?;
    result
}
pub(super) fn stage_failure(error: SessionStageError) -> Failure {
    match error {
        SessionStageError::Setup(error) => command::population_failure(error),
        SessionStageError::Artifact(ArtifactBridgeError::Cancelled(cause)) => cancelled(cause),
        SessionStageError::Artifact(_) => command::population_failure(CandidateError::Identity),
        SessionStageError::Host(error) => host_failure(error),
    }
}
fn host_limits(session: &Session, args: &CandidateArgs, limits: Limits, envelope: BatchEnvelope)
    -> Result<CorpusLimits, CandidateError> {
    Ok(CorpusLimits { native: session.native(args)?, transport: envelope.transport,
        preparation_reserve_bytes: limits.preparation_bytes, io_reserve_bytes: envelope.io_bytes })
}
fn requirements(command: &BatchCommand, limits: Limits, options: &Int8SourceSemanticOptions,
    envelope: BatchEnvelope, host: CorpusLimits, prefill: Option<Int8PrefillLimits>)
    -> Result<Int8SourceSemanticCorpusRequirements, Failure> {
    int8_source_semantic_corpus_requirements(command.semantic.args.host.task_budget(limits), options,
        semantic_cli::judge_limits(options), command.semantic.input_ceiling(options),
        &command.semantic.encoding_policy().map_err(command::population_failure)?,
        envelope.encoding_work_limits, envelope.native, host, prefill,
        (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_failure)
}

fn planner(facts: &ArtifactIdentity, command: &SourceSemanticCommand, limits: Limits,
    task: Int8SemanticSourceBatchTask, options: Int8SourceSemanticOptions,
    work: Int8SemanticSourceBatchLimits, total: Option<SafeBpeWorkLimits>)
    -> Result<(Arc<Int8SemanticSourceBatchPlanner>, Arc<ExtractionVocabulary>), Failure> {
    let encoding = command.encoding_policy().map_err(command::population_failure)?;
    let (source, vocabulary) = source_tasks::planner().map_err(command::population_failure)?;
    let source = source.with_document_encoding(encoding.clone())
        .map_err(|_| command::population_failure(CandidateError::Planning))?;
    let identity = source_tasks::source_identity(facts, &source, task.built_in()).map_err(command::population_failure)?;
    let registry = pinned_controls::pinned().map_err(|_| command::population_failure(CandidateError::Identity))?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or_else(|| command::population_failure(CandidateError::Identity))?;
    let judge = Arc::new(JudgePlanner::pinned(controls, eos)
        .map_err(|_| command::population_failure(CandidateError::Planning))?
        .with_document_encoding(encoding).map_err(|_| command::population_failure(CandidateError::Planning))?);
    let mut judge_identity = identity.clone();
    judge_identity.task_spec = "judge-v1".to_owned();
    judge_identity.tokenizer_digest = judge.tokenizer_digest();
    judge_identity.template_digest = *judge.template_digest();
    let planning = semantic_cli::judge_limits(&options);
    let planner = Int8SemanticSourceBatchPlanner::new(Arc::new(source), identity,
        command.args.host.task_budget(limits), command.args.host.planning(), task,
        judge, judge_identity, planning, options, work, total).map_err(batch_failure)?;
    Ok((Arc::new(planner), Arc::new(vocabulary)))
}

#[allow(clippy::too_many_arguments)]
fn check_factory(command: &BatchCommand, limits: Limits, options: &Int8SourceSemanticOptions,
    envelope: BatchEnvelope, host: CorpusLimits, prefill: Option<Int8PrefillLimits>,
    task: Int8SemanticSourceBatchTask, planner: &Int8SemanticSourceBatchPlanner)
    -> Result<Int8SourceSemanticCorpusRequirements, Failure> {
    let selected = command.semantic.encoding_policy().map_err(command::population_failure)?;
    let actual = planner.limits(); let expected = envelope.native;
    let geometry = planner.planning_limits(); let declared = command.semantic.args.host.planning();
    let expected_workspace = match &selected {
        UntrustedEncoding::ByteFallback => 0,
        UntrustedEncoding::SafeBpeV1(call) => call.requirements()
            .map_err(|_| Failure::usage("semantic_source_batch_encoding_quote"))?.workspace_bytes
            .checked_add(1024).ok_or_else(|| Failure::usage("semantic_source_batch_encoding_quote"))?,
    };
    if planner.document_encoding() != &selected || planner.encoding_work_limits() != envelope.encoding_work_limits
        || planner.encoding_workspace_bytes().map_err(batch_failure)? != expected_workspace
        || planner.source_budget() != command.semantic.args.host.task_budget(limits)
        || planner.task_ceiling() != command.semantic.args.host.task_budget(limits)
        || planner.judge_budget() != options.judge_budget || planner.semantic_limits() != options.limits
        || planner.max_result_bytes() != options.limits.max_output_bytes
        || geometry.max_input_bytes != declared.max_input_bytes
        || geometry.max_context_tokens != declared.max_context_tokens || geometry.max_passages != declared.max_passages
        || actual.max_model_work != expected.max_model_work
        || actual.masks.max_visits_per_item != expected.masks.max_visits_per_item
        || actual.masks.max_visits_per_run != expected.masks.max_visits_per_run
        || actual.masks.per_mask.max_trie_node_visits != expected.masks.per_mask.max_trie_node_visits
        || actual.masks.per_mask.checkpoint_interval_nodes != expected.masks.per_mask.checkpoint_interval_nodes
        || canonjson::canonical_bytes(planner.task()).map_err(|_| Failure::usage("semantic_source_batch_task_binding"))?
            != canonjson::canonical_bytes(&task).map_err(|_| Failure::usage("semantic_source_batch_task_binding"))?
        || canonjson::canonical_bytes(planner.options()).map_err(|_| Failure::usage("semantic_source_batch_options_binding"))?
            != canonjson::canonical_bytes(options).map_err(|_| Failure::usage("semantic_source_batch_options_binding"))? {
        return Err(Failure::usage("semantic_source_batch_factory_mismatch"));
    }
    let input = SourceSemanticInputFacts {
        source_bytes: geometry.max_input_bytes.min(planner.options().limits.max_source_bytes),
        question_bytes: if matches!(planner.task(), Int8SemanticSourceBatchTask::Answer { .. }) {
            geometry.max_input_bytes.min(planner.options().limits.max_claim_bytes)
        } else { 0 },
        passage_count: if matches!(planner.task(), Int8SemanticSourceBatchTask::Answer { .. }) {
            geometry.max_passages
        } else { 0 },
    };
    int8_source_semantic_corpus_requirements(planner.source_budget(), planner.options(),
        planner.judge_planning_limits(), input, planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), host, prefill,
        (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_failure)
}

pub(super) fn minimum_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticCorpusRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<u64, CandidateError> {
    let native = Int8MemoryRequirement::for_context(args.context_tokens).map_err(|_| CandidateError::Arguments)?;
    let extra = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let coordinator = native.rope_bytes.checked_add(native.scratch_payload_bound)
        .and_then(|n| n.checked_add(64 * MIB)).and_then(|n| n.checked_add(extra)).ok_or(CandidateError::Arguments)?;
    if quote.native != native || quote.native_workspace_bytes < coordinator
        || quote.team_workspace_bytes != limits.compute.workspace_bytes
        || limits.compute != args.compute.admit_prefill(prefill)?
        || quote.input_bytes < quote.preparation_bytes || quote.preparation_bytes < limits.preparation_bytes {
        return Err(CandidateError::Arguments);
    }
    let sum = |values: &[u64]| values.iter().try_fold(0_u64,
        |total, &bytes| total.checked_add(bytes).ok_or(CandidateError::Arguments));
    let loading = sum(&[limits.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[limits.weight_bytes, 192 * MIB,
        quote.total_bytes().map_err(|_| CandidateError::Arguments)?, 65_536])?;
    sum(&[limits.preparation_bytes, loading.max(execution)])
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticCorpusRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill)? > limits.memory_bytes { return Err(CandidateError::Memory); }
    Ok(())
}

pub(super) fn cancelled(cause: DecodeCancellationKind) -> Failure {
    use DecodeCancellationKind::*;
    let (exit, code) = match cause {
        Timeout | Deadline | PollQuota | CostBudget => (ErrorCode::BudgetOrTimeout, "semantic_source_batch_budget"),
        User | ParentCancelled | Shutdown => (ErrorCode::Cancelled, "semantic_source_batch_cancelled"),
        ResourceUnavailable => (ErrorCode::AdmissionOrResourceLimit, "semantic_source_batch_resources"),
        FailFast | LinkedExit => (ErrorCode::Generic, "semantic_source_batch_supervised_failure"),
        RaceLost => (ErrorCode::Generic, "semantic_source_batch_root_race"),
    };
    Failure { exit, code, cancellation: Some(cause) }
}
pub(super) fn batch_failure(fault: BatchFault) -> Failure {
    if let Some(cause) = fault.cancellation { return cancelled(cause); }
    use BatchCode::*;
    let (exit, code) = match fault.code {
        InvalidLimits => (ErrorCode::Usage, "semantic_source_batch_limits"),
        InvalidUtf8 | InvalidJson | InvalidEnvelope | InvalidId | DuplicateId | Planning | InputIo =>
            (ErrorCode::InputDecodeOrParse, "semantic_source_batch_input"),
        LineLimit | DocumentLimit | EpochIdLimit | InputLimit | RequestLimit | OutputLineLimit | OutputLimit | WorkLimit =>
            (ErrorCode::BudgetOrTimeout, "semantic_source_batch_budget"),
        Admission | Allocation => (ErrorCode::AdmissionOrResourceLimit, "semantic_source_batch_admission"),
        Execution => (ErrorCode::StructuredTaskNoResult, "semantic_source_batch_no_result"),
        Cancelled => (ErrorCode::Generic, "semantic_source_batch_missing_cancellation"),
        SequenceOverflow | InvalidExecution | Serialization | OutputIo =>
            (ErrorCode::Generic, "semantic_source_batch_runtime_or_delivery"),
    };
    Failure { exit, code, cancellation: None }
}
fn semantic_failure(error: Int8SourceSemanticError) -> Failure {
    if let Some(cause) = error.cancellation() { return cancelled(cause); }
    let (exit, code) = match error {
        Int8SourceSemanticError::WorkBudget | Int8SourceSemanticError::ClaimBudget =>
            (ErrorCode::BudgetOrTimeout, "semantic_source_batch_budget"),
        Int8SourceSemanticError::Contract => (ErrorCode::Usage, "semantic_source_batch_policy"),
        Int8SourceSemanticError::Allocation => (ErrorCode::AdmissionOrResourceLimit, "semantic_source_batch_resources"),
        Int8SourceSemanticError::InputMismatch | Int8SourceSemanticError::Accounting
            | Int8SourceSemanticError::Serialization => (ErrorCode::Generic, "semantic_source_batch_invariant"),
        _ => (ErrorCode::StructuredTaskNoResult, "semantic_source_batch_no_result"),
    };
    Failure { exit, code, cancellation: None }
}
pub(super) fn host_failure(error: HostedError) -> Failure {
    match error {
        HostedError::BatchSetup(fault) => batch_failure(fault),
        HostedError::Batch(error) => batch_failure(error.fault),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_failure(*error),
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    let mut failure = host_failure(*error); failure.cancellation = Some(stop.kind); return failure;
                }
            }
            cancelled(stop.kind)
        }
        HostedError::SourceSemantic(error) => semantic_failure(error),
        HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause))
            | HostedError::Model(CurrentCandidateInt8Error::Artifact(ArtifactBridgeError::Cancelled(cause))) => cancelled(cause),
        HostedError::Limits(_) | HostedError::Reservation(_) | HostedError::Reentrant
            | HostedError::MissingRuntimeContext | HostedError::SingleCoordinatorRequired => Failure {
                exit: ErrorCode::AdmissionOrResourceLimit, code: "semantic_source_batch_admission", cancellation: None },
        HostedError::ModelIdentity | HostedError::ResourceDomain | HostedError::Model(_) => Failure {
            exit: ErrorCode::ArtifactIntegrityOrFormatOrVersion, code: "semantic_source_batch_model_identity", cancellation: None },
        _ => Failure::output("semantic_source_batch_runtime_or_completion"),
    }
}

#[derive(Serialize)]
struct Provenance<'a> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str,
    task: &'static str, execution: &'static str, same_model_correlated: bool,
    calibration: &'static str, evidence_scope: &'static str,
    model_id: &'a str, source_revision: &'a str, source_root_sha256: &'a str,
    logical_model_sha256: &'a str, quant_recipe: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
}

#[cfg(test)] mod tests;
