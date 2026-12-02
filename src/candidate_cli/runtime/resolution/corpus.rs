//! Owned INT8 epoch transport. The host writes success only after native drain.
use super::*;
use std::io::{BufRead, BufReader};
use crate::{
    candidate_cli::{batch::IO_BUFFER_BYTES, stream::Failure,
        resolve::corpus::{ResolveCorpusCommand, CorpusLimits, Policy, candidate_failure, input_failure},
        runtime::source_tasks::{self, SessionStageError}},
    corpus::{entities_int8::{prepare_int8_entities, Int8EntityConfig, Int8EntityError},
        entity_stream::{EntityStreamError, EntityStreamLimits},
        native_resolve::quantized::Int8ResolveError, resolve::ResolveError},
    hosted::{HostedError, Int8EntityCorpusHostConfig, Int8EntityCorpusHostRequirements, Int8EntityCorpusError},
    tasks::BuiltInTask,
};

fn native(args: &CandidateArgs, remaining: Duration) -> NativeLimits {
    NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: 64 * MIB,
        run: RunLimits { max_elapsed: remaining, max_checkpoints: args.max_checkpoints, cleanup_reserve_bytes: 65_536 } }
}
pub(in crate::candidate_cli) fn memory_floor(args: &CandidateArgs, command: &ResolveCorpusCommand,
    limits: Limits, transport: EntityStreamLimits, io_bytes: u64, task: &Int8EntityConfig) -> Result<u64, Failure> {
    let (chunks, max_chunks) = command.chunks(task)?;
    let required = Int8EntityCorpusHostRequirements::for_config(task, chunks, max_chunks, transport,
        native(args, Duration::from_secs(args.timeout_seconds)), limits.preparation_bytes,
        command.resolution.graph_reserve_mib * MIB, io_bytes,
        command.resolution.prefill.limits().map_err(candidate_failure)?).map_err(host_failure)?;
    let encoding = command.encoding_workspace().map_err(candidate_failure)?;
    // Startup owns both policy/compiler workspaces while the hosted admission
    // independently retains the same planners and both operation ledgers.
    [limits.weight_bytes, 128 * MIB, 64 * MIB, limits.preparation_bytes,
        encoding, encoding, encoding, encoding, required.total_bytes().map_err(host_failure)?,
        limits.compute.workspace_bytes, 64 * 1024].into_iter().try_fold(0_u64, |sum, bytes| sum.checked_add(bytes))
        .ok_or_else(|| Failure::usage("entity_corpus_memory_arithmetic"))
}

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(
    command: ResolveCorpusCommand, args: CandidateArgs, admitted: CorpusLimits, input: R, output: W)
    -> Result<(), Failure> {
    // Revalidate all untrusted options before any policy, population or artifact
    // IO. No record can override the fixed options or replenish an allowance.
    let (_, limits) = command.validate()?;
    if limits.common != admitted.common { return Err(Failure::usage("entity_corpus_admission_contract")); }
    let common = limits.common;
    let prefill = command.resolution.prefill.limits().map_err(candidate_failure)?;
    let session = Session::new_with_prefill(&args, common, prefill).map_err(candidate_failure)?;
    let lease = session.engine.resources().acquire_lease();
    let encoding_bytes = command.encoding_workspace().map_err(candidate_failure)?.checked_mul(2)
        .ok_or_else(|| Failure::usage("entity_corpus_memory_arithmetic"))?;
    let _encoding = if encoding_bytes == 0 { None } else {
        Some(lease.reserve(MemoryClass::JobBuffers, encoding_bytes).map_err(|_| candidate_failure(CandidateError::Memory))?
            .commit().map_err(|_| candidate_failure(CandidateError::Memory))?)
    };
    let text = checked_stage(&session, || {
        let mut file = crate::local_io::open_document(command.policy_path())
            .map_err(|_| input_failure("entity_corpus_policy_input"))?;
        read_input(&mut file, command.policy_capacity()).map_err(candidate_failure)
    })?;
    let policy = Policy::parse(&text)?; drop(text);
    let task = command.configuration(common, policy)?;
    if memory_floor(&args, &command, common, limits.transport, limits.io_bytes, &task)? > common.memory_bytes {
        return Err(Failure { exit: ErrorCode::AdmissionOrResourceLimit, code: "entity_corpus_memory_floor", cancellation: None });
    }
    let encoding = command.encoding_policy().map_err(candidate_failure)?;
    let complete = command.encoding_limits().map_err(candidate_failure)?;
    let (source, vocabulary) = checked_stage(&session, || source_tasks::planner().map_err(candidate_failure))?;
    let source = match complete {
        Some(work) => source.with_map_document_encoding(encoding.clone(), work)
            .map_err(|error| host_failure(HostedError::Source(error.into())))?,
        None => source,
    };
    let facts = checked_stage(&session, || session.facts_with_error_detail(&args).map_err(stage_failure))?;
    let source_identity = source_tasks::source_identity(&facts, &source, BuiltInTask::Ner).map_err(candidate_failure)?;
    let (resolver, mut resolution_identity) = planner(&facts).map_err(candidate_failure)?;
    let resolver = match complete {
        Some(work) => resolver.with_document_encoding(encoding, work)
            .map_err(|error| host_failure(HostedError::Resolution(error.into())))?,
        None => resolver,
    };
    resolution_identity.template_digest = resolver.template_digest();
    let (source, resolver, vocabulary) = (Arc::new(source), Arc::new(resolver), Arc::new(vocabulary));
    // Authenticate both fixed policies against the exact inspected artifact
    // before weights or original population input. These same planners and
    // compact ledgers pass into the host; preflight cannot receive a reset.
    checked_stage(&session, || prepare_int8_entities(Vec::new(), Arc::clone(&source), source_identity.clone(),
        Arc::clone(&resolver), resolution_identity.clone(), task.clone(), &mut session.control())
        .map(|_| ()).map_err(entity_failure))?;
    let cancellation = CancellationToken::default();
    let model = checked_stage(&session, || session.load_with_error_detail(&args, common, &facts, cancellation.clone())
        .map_err(stage_failure))?;
    let reader: Box<dyn BufRead + Send> = if args.input.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input))
    } else {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES,
            crate::local_io::open_document(&args.input).map_err(|_| input_failure("entity_corpus_input_open"))?))
    };
    let (chunks, max_snapshot_chunks) = command.chunks(&task)?;
    let config = Int8EntityCorpusHostConfig { source_identity, resolution_identity, task,
        chunks, max_snapshot_chunks, transport: limits.transport,
        native: session.native(&args).map_err(candidate_failure)?, preparation_reserve_bytes: common.preparation_bytes,
        graph_reserve_bytes: command.resolution.graph_reserve_mib * MIB, io_reserve_bytes: limits.io_bytes };
    let team = (common.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), common.compute.threads));
    let completed = session.engine.execute_int8_entity_corpus_scheduled(&model, source, resolver, vocabulary,
        config, prefill, team, reader, output, cancellation).map_err(corpus_failure)?;
    // A completed epoch is not terminal success. Every child is now joined;
    // the host-owned writer and reservations remain until this fallible flush.
    session.remaining().map_err(candidate_failure)?;
    completed.finish().map_err(corpus_failure)?;
    Ok(())
}
fn checked_stage<T>(session: &Session, stage: impl FnOnce() -> Result<T, Failure>) -> Result<T, Failure> {
    session.remaining().map_err(candidate_failure)?;
    let result = stage(); let terminal = session.remaining().map_err(candidate_failure);
    if result.as_ref().err().is_some_and(|error| error.cancellation.is_some()) { return result; }
    terminal?; result
}
fn stage_failure(error: SessionStageError) -> Failure {
    match error {
        SessionStageError::Setup(error) => candidate_failure(error),
        SessionStageError::Artifact(error) => candidate_failure(crate::candidate_cli::failure::artifact(error)),
        SessionStageError::Host(error) => host_failure(error),
    }
}
fn budget_failure(code: &'static str) -> Failure {
    Failure { exit: ErrorCode::BudgetOrTimeout, code, cancellation: None }
}
fn graph_failure(error: ResolveError) -> Failure {
    match error {
        ResolveError::Cancelled(cause) => candidate_failure(CandidateError::cancelled(cause)),
        ResolveError::InvalidLimits => Failure::usage("entity_corpus_graph_options"),
        ResolveError::InvalidInput | ResolveError::InvalidAnchor => input_failure("entity_corpus_original_documents"),
        ResolveError::InputBudget | ResolveError::BlockBudget | ResolveError::PairBudget | ResolveError::ScanBudget
            | ResolveError::ClusterBudget | ResolveError::OutputBudget => budget_failure("entity_corpus_graph_budget"),
        ResolveError::AllocationRefused => candidate_failure(CandidateError::Memory),
        _ => Failure::output("entity_corpus_graph_contract"),
    }
}
fn entity_failure(error: Int8EntityError) -> Failure {
    match error {
        Int8EntityError::Source(error) => host_failure(HostedError::Source(error)),
        Int8EntityError::Resolution(error) => host_failure(HostedError::Resolution(error)),
        Int8EntityError::Graph(error) => graph_failure(error),
        Int8EntityError::Native(error) => host_failure(HostedError::Native(error)),
        Int8EntityError::Identity => candidate_failure(CandidateError::Identity),
        Int8EntityError::WorkBudget => budget_failure("entity_corpus_lifetime_budget"),
        Int8EntityError::Accounting => Failure::output("entity_corpus_native_contract"),
        Int8EntityError::InvalidInput => input_failure("entity_corpus_original_documents"),
        Int8EntityError::InvalidLimits => Failure::usage("entity_corpus_task_options"),
        Int8EntityError::Allocation => candidate_failure(CandidateError::Memory),
    }
}
fn host_failure(error: HostedError) -> Failure {
    match error {
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_failure(*error),
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    let mut failure = host_failure(*error); failure.cancellation = Some(stop.kind); return failure;
                }
            }
            candidate_failure(CandidateError::cancelled(stop.kind))
        }
        HostedError::Resolution(error) => {
            if let Some(cause) = error.cancellation() { return candidate_failure(CandidateError::cancelled(cause)); }
            match error {
                Int8ResolveError::Identity => candidate_failure(CandidateError::Identity),
                Int8ResolveError::WorkBudget => budget_failure("entity_corpus_pair_budget"),
                Int8ResolveError::Resolution(error) => graph_failure(error),
                Int8ResolveError::Native(error) => candidate_failure(HostedError::Native(error).into()),
                _ => Failure { exit: ErrorCode::StructuredTaskNoResult, code: "entity_corpus_epoch_no_result", cancellation: None },
            }
        }
        HostedError::Join { .. } | HostedError::Scope { .. } | HostedError::Panicked | HostedError::CompletionMissing =>
            Failure::output("entity_corpus_runtime_or_completion"),
        error => candidate_failure(error.into()),
    }
}
fn corpus_failure(error: Int8EntityCorpusError) -> Failure {
    match error {
        Int8EntityCorpusError::Host(error) => host_failure(error),
        Int8EntityCorpusError::Transport(error) => match error {
            EntityStreamError::InvalidLimits => Failure::usage("entity_corpus_transport_options"),
            EntityStreamError::InputIo | EntityStreamError::InvalidRecord => input_failure("entity_corpus_record"),
            EntityStreamError::InputLimit | EntityStreamError::LineLimit | EntityStreamError::RecordLimit
                | EntityStreamError::SnapshotLimit | EntityStreamError::OutputLimit => budget_failure("entity_corpus_transport_budget"),
            EntityStreamError::Resolution(error) => graph_failure(error),
            EntityStreamError::Handler(error) => host_failure(error),
            EntityStreamError::OutputIo => Failure::output("entity_corpus_output_delivery_unknown"),
        },
        Int8EntityCorpusError::OutputIo => Failure::output("entity_corpus_output_delivery_unknown"),
        Int8EntityCorpusError::Completion => Failure::output("entity_corpus_completion_contract"),
    }
}

#[cfg(test)] mod tests;
