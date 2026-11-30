//! Checked resident source-document streams. Complete input/compiler/output
//! owners remain charged through the one native engine and physical team join.
use super::*;
use super::source_tasks::{Session, SessionStageError};
use std::{io::{BufRead, BufReader}, sync::Arc};
use crate::{
    batch::{BatchCode, BatchFault, source::quantized::document::Int8SourceDocumentBatchPlanner},
    candidate_cli::{batch::{CandidateWriter, IO_BUFFER_BYTES},
        source_document_corpus::{self as command, Admitted, SourceDocumentCorpusCommand}, stream::Failure},
    hosted::{HostedError, corpus::{CorpusLimits, int8_source_document_corpus_requirements}},
    native_engine::{artifact_bridge::ArtifactBridgeError, decode::DecodeCancellationKind,
        strict_int8::{CurrentCandidateInt8Error, StrictInt8Error}},
    tasks::{ir::PlanContext, source_planning::{SourcePlanningError, quantized::Int8SourceError}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

fn cancelled(cause: DecodeCancellationKind) -> Failure {
    use DecodeCancellationKind::*;
    let (exit, code) = match cause {
        Timeout | Deadline | PollQuota | CostBudget => (ErrorCode::BudgetOrTimeout, "int8_source_corpus_budget"),
        User | ParentCancelled | Shutdown => (ErrorCode::Cancelled, "int8_source_corpus_cancelled"),
        ResourceUnavailable => (ErrorCode::AdmissionOrResourceLimit, "int8_source_corpus_resources"),
        FailFast | LinkedExit => (ErrorCode::Generic, "int8_source_corpus_supervised_failure"),
        RaceLost => (ErrorCode::Generic, "int8_source_corpus_root_race"),
    };
    Failure { exit, code, cancellation: Some(cause) }
}
fn setup_failure(error: CandidateError) -> Failure {
    if let CandidateError::Classified { cancellation, .. } = error {
        return Failure { exit: error.code(), code: "int8_source_corpus_typed_failure", cancellation };
    }
    if error == CandidateError::Timeout { return cancelled(DecodeCancellationKind::Deadline); }
    let (exit, code) = match error {
        CandidateError::Arguments => (ErrorCode::Usage, "int8_source_corpus_options"),
        CandidateError::Input => (ErrorCode::InputDecodeOrParse, "int8_source_corpus_input"),
        CandidateError::Planning | CandidateError::Memory | CandidateError::Runtime =>
            (ErrorCode::AdmissionOrResourceLimit, "int8_source_corpus_admission"),
        CandidateError::Identity | CandidateError::Model =>
            (ErrorCode::ArtifactIntegrityOrFormatOrVersion, "int8_source_corpus_model_identity"),
        _ => (ErrorCode::Generic, "int8_source_corpus_setup_or_delivery"),
    };
    Failure { exit, code, cancellation: None }
}
fn session_failure(error: SessionStageError) -> Failure {
    match error {
        SessionStageError::Setup(error) => setup_failure(error),
        SessionStageError::Artifact(ArtifactBridgeError::Cancelled(cause)) => cancelled(cause),
        SessionStageError::Artifact(_) => setup_failure(CandidateError::Model),
        SessionStageError::Host(error) => host_failure(error),
    }
}
fn batch_failure(fault: BatchFault) -> Failure {
    if let Some(cause) = fault.cancellation { return cancelled(cause); }
    use BatchCode::*;
    let (exit, code) = match fault.code {
        InvalidLimits => (ErrorCode::Usage, "int8_source_corpus_limits"),
        InvalidUtf8 | InvalidJson | InvalidEnvelope | InvalidId | DuplicateId | Planning | InputIo =>
            (ErrorCode::InputDecodeOrParse, "int8_source_corpus_record"),
        LineLimit | DocumentLimit | EpochIdLimit | InputLimit | RequestLimit | OutputLineLimit | OutputLimit | WorkLimit =>
            (ErrorCode::BudgetOrTimeout, "int8_source_corpus_work"),
        Admission | Allocation => (ErrorCode::AdmissionOrResourceLimit, "int8_source_corpus_admission"),
        Execution => (ErrorCode::StructuredTaskNoResult, "int8_source_corpus_no_result"),
        _ => (ErrorCode::Generic, "int8_source_corpus_delivery_or_invariant"),
    };
    Failure { exit, code, cancellation: None }
}
fn source_failure(error: Int8SourceError) -> Failure {
    if let Some(cause) = error.cancellation() { return cancelled(cause); }
    match error {
        Int8SourceError::Planning(SourcePlanningError::InputBudget | SourcePlanningError::ContextBudget
            | SourcePlanningError::OutputBudget) => Failure { exit: ErrorCode::BudgetOrTimeout,
                code: "int8_source_corpus_scaffold_budget", cancellation: None },
        Int8SourceError::Planning(SourcePlanningError::AllocationRefused) => setup_failure(CandidateError::Memory),
        _ => setup_failure(CandidateError::Planning),
    }
}
fn host_failure(error: HostedError) -> Failure {
    match error {
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    let mut failure = host_failure(*error); failure.cancellation = Some(stop.kind); return failure;
                }
            }
            cancelled(stop.kind)
        }
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_failure(*error),
        HostedError::BatchSetup(fault) => batch_failure(fault),
        HostedError::Batch(error) => batch_failure(error.fault),
        HostedError::Source(error) => source_failure(error),
        HostedError::Native(StrictInt8Error::Cancelled(cause))
            | HostedError::Model(CurrentCandidateInt8Error::Artifact(ArtifactBridgeError::Cancelled(cause)))
            | HostedError::Model(CurrentCandidateInt8Error::Engine(StrictInt8Error::Cancelled(cause))) => cancelled(cause),
        HostedError::Native(StrictInt8Error::Work) => Failure { exit: ErrorCode::BudgetOrTimeout,
            code: "int8_source_corpus_native_work", cancellation: None },
        HostedError::Native(StrictInt8Error::Context | StrictInt8Error::Memory | StrictInt8Error::Allocation)
            | HostedError::Limits(_) | HostedError::Reservation(_) | HostedError::Spawn(_)
            | HostedError::Reentrant | HostedError::MissingRuntimeContext | HostedError::SingleCoordinatorRequired =>
                setup_failure(CandidateError::Memory),
        HostedError::ModelIdentity | HostedError::ResourceDomain | HostedError::Model(_) => setup_failure(CandidateError::Identity),
        _ => Failure::output("int8_source_corpus_runtime_or_completion"),
    }
}
/// Poll the original invocation after every synchronous stage, including an
/// unsuccessful one. A previously observed typed cancellation stays first.
fn checked_stage<T, E>(result: Result<T, E>, check: impl FnOnce() -> Result<(), CandidateError>,
    classify: impl FnOnce(E) -> Failure) -> Result<T, Failure> {
    let checked = check().map_err(setup_failure);
    match result {
        Ok(value) => { checked?; Ok(value) }
        Err(error) => { let failure = classify(error);
            if failure.cancellation.is_some() { return Err(failure); }
            checked?; Err(failure) }
    }
}
fn corpus_limits(a: &Admitted, elapsed: Duration) -> CorpusLimits {
    CorpusLimits { native: NativeLimits { context_tokens: a.common.context_tokens,
        allocator_reserve_bytes: 64 * MIB, run: RunLimits { max_elapsed: elapsed,
            max_checkpoints: a.common.max_checkpoints, cleanup_reserve_bytes: 65_536 } },
        transport: a.transport, preparation_reserve_bytes: a.shared.preparation_bytes,
        io_reserve_bytes: a.io_bytes }
}
fn admit(a: &Admitted) -> Result<u64, CandidateError> {
    let peak = command::validate_peak(a)?;
    let quote = int8_source_document_corpus_requirements(&a.config,
        corpus_limits(a, Duration::from_secs(a.common.timeout_seconds)), a.reduction_reserve_bytes,
        a.memory.encoding_workspace_bytes, a.prefill,
        (a.shared.compute.threads > 1).then_some(a.shared.compute.threads))
        .map_err(|_| CandidateError::Arguments)?;
    let mut expected = a.memory;
    expected.workspace_bytes = expected.workspace_bytes.checked_add(a.prefill
        .map(|p| p.validate()).transpose().map_err(|_| CandidateError::Arguments)?.unwrap_or(0))
        .ok_or(CandidateError::Arguments)?;
    if quote.document != expected || quote.team_workspace_bytes != a.shared.compute.workspace_bytes {
        return Err(CandidateError::Arguments);
    }
    quote.total_bytes().map_err(|_| CandidateError::Arguments)?;
    Ok(peak)
}

#[derive(Serialize)]
struct Provenance<'a> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str,
    task: &'static str, source_mode: &'static str, reduction: &'static str,
    model_id: &'a str, source_revision: &'a str, source_root_sha256: &'a str,
    logical_model_sha256: &'a str, quant_recipe: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compute_threads: Option<usize>,
}

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(
    command: SourceDocumentCorpusCommand, declared: Admitted, mut input: R, output: W) -> Result<(), Failure> {
    admit(&declared).map_err(setup_failure)?;
    let session = Session::new_with_prefill(&declared.common, declared.shared, declared.prefill).map_err(setup_failure)?;
    let check = || session.remaining().map(|_| ());
    let raw_options = command.options_path().map(|path| checked_stage(
        session.read(path, &mut input, crate::candidate_cli::source::OPTIONS_BYTES), &check, setup_failure)).transpose()?;
    let task = checked_stage(command.parse_options(raw_options.as_deref()), &check, setup_failure)?;
    drop(raw_options);
    let admitted = checked_stage(command.admit_options(task), &check, setup_failure)?;
    if admitted.memory != declared.memory || admitted.shared != declared.shared {
        return Err(setup_failure(CandidateError::Planning));
    }
    checked_stage(admit(&admitted), &check, setup_failure)?;
    let facts = checked_stage(session.facts_with_error_detail(&admitted.common), &check, session_failure)?;
    let (planner, vocabulary) = checked_stage(source_tasks::planner(), &check, setup_failure)?;
    let planner = match admitted.encoding_work {
        Some(total) => checked_stage(planner.with_map_document_encoding(admitted.encoding.clone(), total),
            &check, |error| source_failure(error.into()))?,
        None => planner,
    };
    if planner.document_encoding() != &admitted.encoding
        || planner.map_document_encoding_limits() != admitted.encoding_work
        || checked_stage(planner.map_document_encoding_workspace_bytes(), &check,
            |error| source_failure(error.into()))? != admitted.memory.encoding_workspace_bytes {
        return Err(setup_failure(CandidateError::Planning));
    }
    let identity = checked_stage(source_tasks::source_identity(&facts, &planner, command.task()), &check, setup_failure)?;
    let config = &admitted.config;
    let context = PlanContext::new(&identity, config.budget).map_err(|_| setup_failure(CandidateError::Planning))?;
    let capacity = checked_stage(planner.int8_map_capacity_with_control(&config.task, config.budget,
        &context, config.planning, &mut session.control()), &check, source_failure)?;
    checked_stage(capacity.constrain_chunks(config.mapping.chunks), &check, source_failure)?;
    let planner = Arc::new(checked_stage(Int8SourceDocumentBatchPlanner::new(Arc::new(planner), identity,
        config.clone()), &check, batch_failure)?);
    let vocabulary = Arc::new(vocabulary);
    let provenance = Provenance {
        protocol: "fnlp-candidate-int8-source-corpus-v1", schema_version: 1,
        scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: command.name(),
        source_mode: "complete_document", reduction: command::reduction_name(config.reduction),
        model_id: &facts.model_id, source_revision: &facts.revision, source_root_sha256: &facts.source_root_sha256,
        logical_model_sha256: &facts.logical_model_sha256, quant_recipe: &facts.recipe_id,
        input_encoding: input_encoding::reported_policy(&admitted.encoding),
        invocation_encoding_work_limits: admitted.encoding_work,
        prefill_rows: admitted.prefill.map(|p| p.max_batch_rows),
        compute_threads: (admitted.shared.compute.threads > 1).then_some(admitted.shared.compute.threads),
    };
    let writer = checked_stage(CandidateWriter::new(output, &provenance,
        admitted.transport.max_output_line_bytes, admitted.output_bytes), &check, setup_failure)?;
    let reader: Box<dyn BufRead + Send> = if admitted.common.input.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input))
    } else {
        let file = checked_stage(crate::local_io::open_document(&admitted.common.input)
            .map_err(|_| CandidateError::Input), &check, setup_failure)?;
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, file))
    };
    let cancellation = CancellationToken::default();
    let model = checked_stage(session.load_with_error_detail(&admitted.common, admitted.shared,
        &facts, cancellation.clone()), &check, session_failure)?;
    let host = corpus_limits(&admitted, checked_stage(session.remaining(), &check, setup_failure)?);
    let width = admitted.shared.compute.threads;
    let reduction = admitted.reduction_reserve_bytes;
    let summary = checked_stage(match (width, admitted.prefill) {
        (1, None) => session.engine.batch_int8_source_document(&model, planner, vocabulary,
            reduction, host, reader, writer, cancellation),
        (1, Some(prefill)) => session.engine.batch_int8_source_document_layer_major(&model,
            planner, vocabulary, reduction, host, prefill, reader, writer, cancellation),
        (_, None) => session.engine.batch_int8_source_document_with_threads(&model,
            planner, vocabulary, reduction, host, crate::native_engine::simd::config::process_kernel(),
            width, reader, writer, cancellation),
        (_, Some(prefill)) => session.engine.batch_int8_source_document_layer_major_with_threads(&model,
            planner, vocabulary, reduction, host, crate::native_engine::simd::config::process_kernel(),
            width, prefill, reader, writer, cancellation),
    }, &check, host_failure)?;
    if summary.failed != 0 { return Err(Failure::output("int8_source_corpus_items_failed")); }
    Ok(())
}

#[cfg(test)] mod tests;
