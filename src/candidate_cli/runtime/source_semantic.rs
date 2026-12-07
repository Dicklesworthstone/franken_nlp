//! One owned INT8 generation/review invocation and end-to-end deadline.
pub(in crate::candidate_cli) mod corpus;
pub(in crate::candidate_cli) mod document;
pub(in crate::candidate_cli) mod document_corpus;
pub(in crate::candidate_cli) mod question;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(in crate::candidate_cli) mod jobs;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(in crate::candidate_cli) mod document_jobs;
use super::*;
use std::sync::Arc;
use super::source_tasks::Session;
use crate::{
    candidate_cli::source_semantic::{self as command, SourceSemanticCommand},
    hosted::{HostedError, Int8SourceSemanticHostLimits, Int8SourceSemanticHostRequirements},
    native_engine::{decode::DecodeCancellationKind, strict_int8::prefill::Int8PrefillLimits},
    tasks::{ir::PlanContext, judge::JudgePlanner,
        source_planning::quantized::semantic::{Int8SourceSemanticError,
            PreparedInt8SourceSemantic, SourceSemanticInputFacts}},
};

fn cancelled(cause: DecodeCancellationKind) -> CandidateError {
    match cause { DecodeCancellationKind::Deadline | DecodeCancellationKind::Timeout => CandidateError::Timeout,
        _ => CandidateError::Execution }
}
fn planning_error(error: Int8SourceSemanticError) -> CandidateError {
    error.cancellation().map(cancelled).unwrap_or(CandidateError::Planning)
}
fn execution_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::Stopped { stop, .. } => cancelled(stop.kind),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => execution_error(*error),
        HostedError::SourceSemantic(error) => error.cancellation().map(cancelled).unwrap_or(CandidateError::Execution),
        HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause)) => cancelled(cause),
        HostedError::Reservation(_) => CandidateError::Memory,
        HostedError::ModelIdentity | HostedError::ResourceDomain => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}

/// Parsing failures cannot conceal a deadline crossed during the same stage;
/// an already observed terminal cause keeps precedence over a later deadline.
fn checked<T>(session: &Session, stage: impl FnOnce() -> Result<T, CandidateError>) -> Result<T, CandidateError> {
    session.remaining()?;
    let result = stage();
    let terminal = session.remaining();
    if matches!(&result, Err(CandidateError::Timeout | CandidateError::Execution)) { return result; }
    terminal?;
    result
}

pub(in crate::candidate_cli) fn execute(command: SourceSemanticCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let encoding = command.encoding_policy()?; let prefill = command.prefill()?;
    let selected_rows = command.args.head.limits()?;
    if limits.compute != command.args.compute.admit_prefill(prefill)? || args.compute != command.args.compute {
        return Err(CandidateError::Arguments);
    }
    let session = Session::new_with_prefill(&args, limits, prefill)?;
    let text = session.read(&command.args.semantic_options, input, command::OPTIONS_BYTES)?;
    let options = checked(&session, || command::parse_options(&text))?;
    drop(text);
    let envelope_bytes = command.admit_options(&args, limits, &options)?;
    let source_budget = command.args.host.task_budget(limits);
    let judge_budget = options.judge_budget; let semantic_limits = options.limits;
    let planning = command::judge_limits(&options); let max_work = options.max_model_work;
    let policy = options.policy_digest().map_err(planning_error)?;
    let upper_input = command.input_ceiling(&options);
    let host = host_limits(&session, &args, &command, limits)?;
    let upper = host.requirements_with_schedule(source_budget, judge_budget, semantic_limits,
        planning, upper_input, &encoding, prefill).map_err(|_| CandidateError::Arguments)?;
    admit_memory(&args, limits, upper, prefill)?;
    // Fixed review policy, all retained plans and whole-result storage are
    // admitted before source/options reads and model inspection/loading.
    let source_options = command.args.options.as_ref()
        .map(|path| session.read(path, input, source::OPTIONS_BYTES)).transpose()?;
    let source_text = session.read(&command.args.input, input, args.max_input_bytes)?;
    let request = checked(&session, || source::request(command.kind, source_text,
        source_options.as_deref(), source_budget, args.max_input_bytes))?;
    drop(source_options);
    let input_facts = checked(&session, || options.validate_evidence_with_control(&request,
        &mut session.control()).map_err(planning_error))?;
    if !input_fits(input_facts, upper_input) { return Err(CandidateError::Identity); }
    let quote = host.requirements_with_schedule(source_budget, judge_budget, semantic_limits,
        planning, input_facts, &encoding, prefill).map_err(|_| CandidateError::Arguments)?;
    if !quote_fits(quote, upper) { return Err(CandidateError::Identity); }
    admit_memory(&args, limits, quote, prefill)?;
    let facts = session.facts(&args)?;
    let (planner, vocabulary) = checked(&session, source_tasks::planner)?;
    let planner = planner.with_document_encoding(encoding.clone()).map_err(|_| CandidateError::Planning)?;
    let identity = source_tasks::source_identity(&facts, &planner, request.task())?;
    let context = PlanContext::new(&identity, source_budget).map_err(|_| CandidateError::Planning)?;
    let prepared_source = checked(&session, || planner.plan_int8_with_control(&request, &context,
        command.args.host.planning(), &mut session.control()).map_err(|error|
            error.cancellation().map(cancelled).unwrap_or(CandidateError::Planning)))?;
    let prepared_source = checked(&session, || command.args.head.source(prepared_source))?;
    drop(planner);
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or(CandidateError::Identity)?;
    let judge = checked(&session, || Ok(Arc::new(JudgePlanner::pinned(controls, eos)
        .map_err(|_| CandidateError::Planning)?.with_document_encoding(encoding.clone())
        .map_err(|_| CandidateError::Planning)?)))?;
    let mut judge_identity = prepared_source.execution_identity().clone();
    judge_identity.task_spec = "judge-v1".into();
    judge_identity.tokenizer_digest = judge.tokenizer_digest();
    judge_identity.template_digest = *judge.template_digest();
    let prepared = checked(&session, || PreparedInt8SourceSemantic::new(prepared_source, request,
        judge, judge_identity, planning, options, &mut session.control()).map_err(planning_error))?;
    let actual = host.requirements_with_schedule(prepared.source_budget(), prepared.judge_budget(),
        prepared.semantic_limits(), prepared.judge_planning_limits(), prepared.input_facts(),
        prepared.input_encoding(), prefill).map_err(|_| CandidateError::Arguments)?;
    if prepared.source_budget() != source_budget || prepared.judge_budget() != judge_budget
        || prepared.semantic_limits() != semantic_limits || prepared.input_facts() != input_facts
        || prepared.max_model_work() != max_work || prepared.policy_digest() != policy
        || prepared.input_encoding() != &encoding || prepared.source_selected_rows() != selected_rows || actual != quote {
        return Err(CandidateError::Identity);
    }
    admit_memory(&args, limits, actual, prefill)?;
    let source_execution = prepared.source_execution_version();
    let initial_encoding = prepared.input_encoding_work().unwrap_or_default();
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let host = host_limits(&session, &args, &command, limits)?;
    let vocabulary = Arc::new(vocabulary);
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(match prefill {
            None => session.engine.execute_int8_semantic_source(&model, prepared, vocabulary, host, cancellation),
            Some(prefill) => session.engine.execute_int8_semantic_source_layer_major(&model, prepared,
                vocabulary, host, prefill, cancellation),
        }.map_err(execution_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match prefill {
            None => session.engine.execute_int8_semantic_source_with_threads(&model, prepared,
                vocabulary, host, kernel, limits.compute.threads, cancellation),
            Some(prefill) => session.engine.execute_int8_semantic_source_layer_major_with_threads(&model,
                prepared, vocabulary, host, kernel, limits.compute.threads, prefill, cancellation),
        }.map_err(execution_error)?)
    };
    result.result().verify_input_encoding(&encoding, initial_encoding).map_err(|_| CandidateError::Execution)?;
    if result.result().semantic.policy_digest != policy || result.result().source_task.execution != source_execution {
        return Err(CandidateError::Identity);
    }
    session.remaining()?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: result.result() };
    let response = SourceSemanticResponse { response: &response,
        max_selected_rows: selected_rows.map(|rows| rows.max_rows_per_step) };
    let response = compute::Response { response: &response, compute: result.compute() };
    // Native output and caller preparation owners survive serialization and
    // external flush; a late deadline cannot authorize a completion result.
    publish_checked(&response, envelope_bytes, output, &|| session.remaining().map(|_| ()))
}

#[derive(Serialize)]
struct SourceSemanticResponse<'a, T: Serialize> {
    #[serde(flatten)]
    response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_selected_rows: Option<usize>,
}

fn host_limits(session: &Session, args: &CandidateArgs, command: &SourceSemanticCommand, limits: Limits)
    -> Result<Int8SourceSemanticHostLimits, CandidateError> {
    Ok(Int8SourceSemanticHostLimits { native: session.native(args)?, masks: command.args.host.masks(),
        max_mask_node_visits: command.args.host.max_mask_node_visits,
        preparation_reserve_bytes: limits.preparation_bytes })
}
fn minimum_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticHostRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<u64, CandidateError> {
    let native = Int8MemoryRequirement::for_context(args.context_tokens).map_err(|_| CandidateError::Arguments)?;
    let extra = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let coordinator = native.rope_bytes.checked_add(native.scratch_payload_bound)
        .and_then(|n| n.checked_add(64 * MIB)).and_then(|n| n.checked_add(extra))
        .ok_or(CandidateError::Arguments)?;
    if quote.native != native || limits.kv_bytes != native.kv_bytes || quote.native_workspace_bytes < coordinator
        || limits.compute != args.compute.admit_prefill(prefill)? {
        return Err(CandidateError::Arguments);
    }
    let sum = |values: &[u64]| values.iter().try_fold(0_u64,
        |total, &bytes| total.checked_add(bytes).ok_or(CandidateError::Arguments));
    let loading = sum(&[limits.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[limits.weight_bytes, 192 * MIB,
        quote.total_bytes().map_err(|_| CandidateError::Arguments)?, limits.compute.workspace_bytes, 65_536])?;
    sum(&[limits.preparation_bytes, loading.max(execution)])
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SourceSemanticHostRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill)? > limits.memory_bytes { return Err(CandidateError::Arguments); }
    Ok(())
}
fn quote_fits(actual: Int8SourceSemanticHostRequirements, ceiling: Int8SourceSemanticHostRequirements) -> bool {
    actual.native == ceiling.native && actual.native_workspace_bytes <= ceiling.native_workspace_bytes
        && actual.preparation_bytes <= ceiling.preparation_bytes && actual.output_bytes <= ceiling.output_bytes
}
fn input_fits(actual: SourceSemanticInputFacts, cap: SourceSemanticInputFacts) -> bool {
    actual.source_bytes <= cap.source_bytes && actual.question_bytes <= cap.question_bytes
        && actual.passage_count <= cap.passage_count
}

#[cfg(test)] mod tests;
