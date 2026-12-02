//! One admitted resident INT8 invocation for extraction and every field judge.
use super::*;
use std::sync::Arc;
use super::source_tasks::Session;
use crate::{
    batch::{BatchDocument, extract::{ExtractionBatchArgs, ExtractionBatchGrounding}},
    candidate_cli::semantic::{self as command, SemanticCommand},
    grammar::runtime::JsonProgram,
    hosted::{HostedError, Int8SemanticHostLimits, Int8SemanticHostRequirements},
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, decode::DecodeCancellationKind,
        strict_int8::{Int8Work, STRICT_INT8_PROFILE, prefill::Int8PrefillLimits}},
    tasks::{extract::semantic::int8::{Int8SemanticError, Int8SemanticOptions,
        Int8SemanticExtractionRun, PreparedInt8SemanticExtraction, INT8_SEMANTIC_EXECUTION},
        judge::JudgePlanner},
};

fn cancelled(cause: DecodeCancellationKind) -> CandidateError {
    match cause { DecodeCancellationKind::Deadline | DecodeCancellationKind::Timeout => CandidateError::Timeout,
        _ => CandidateError::Execution }
}
fn planning_error(error: Int8SemanticError) -> CandidateError {
    error.cancellation().map(cancelled).unwrap_or(CandidateError::Planning)
}
fn execution_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::Stopped { stop, .. } => cancelled(stop.kind),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => execution_error(*error),
        HostedError::SemanticExtraction(error) => error.cancellation().map(cancelled).unwrap_or(CandidateError::Execution),
        HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause)) => cancelled(cause),
        HostedError::Reservation(_) => CandidateError::Memory,
        HostedError::ModelIdentity | HostedError::ResourceDomain => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}

pub(in crate::candidate_cli) fn execute(command: SemanticCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let encoding = command.encoding_policy()?;
    let prefill = command.prefill()?;
    let selected_rows = command.head.limits()?;
    if limits.compute != command.compute.admit_prefill(prefill)? || args.compute != command.compute {
        return Err(CandidateError::Arguments);
    }
    // This owner is established before any private options/source/schema or
    // output allocation and lives through the final external flush.
    let session = Session::new_with_prefill(&args, limits, prefill)?;
    let options = command::parse_options(&session.read(&command.semantic_options, input, command::OPTIONS_BYTES)?)?;
    let envelope_bytes = command.admit_options(&args, limits, &options)?;
    let budget = command.host.task_budget(limits);
    let judge_budget = options.specification.judge_budget;
    let semantic_limits = options.limits;
    let planning = command::judge_limits(&options);
    let max_work = options.max_model_work;
    let host = host_limits(&session, &args, &command, limits)?;
    let upper = host.requirements_with_schedule(budget, judge_budget, semantic_limits, planning,
        args.max_input_bytes, &encoding, prefill)
        .map_err(|_| CandidateError::Arguments)?;
    admit_memory(&args, limits, upper, prefill)?;
    // Fixed policy and whole-source capacity are admitted before these reads.
    let schema = session.read(&command.schema, input, extract::SCHEMA_BYTES)?;
    let document = session.read(&command.input, input, args.max_input_bytes)?;
    let source_bytes = document.len();
    let request = source_schema(&command, &options, schema, &document, budget)?;
    session.remaining()?;
    let quote = host.requirements_with_schedule(budget, judge_budget, semantic_limits, planning,
        source_bytes, &encoding, prefill)
        .map_err(|_| CandidateError::Arguments)?;
    if !quote_fits(quote, upper) { return Err(CandidateError::Identity); }
    admit_memory(&args, limits, quote, prefill)?;
    let facts = session.facts(&args)?;
    let compiler = super::extraction::planner(&facts, &command.host, limits, None)?;
    let document = BatchDocument { id: "cli".to_owned(), text: document, task_args: Some(request) };
    let extraction = match &encoding {
        crate::tokenizer::untrusted::UntrustedEncoding::ByteFallback =>
            compiler.prepare_with_control(document, &mut session.control()),
        crate::tokenizer::untrusted::UntrustedEncoding::SafeBpeV1(_) =>
            compiler.prepare_with_document_encoding(document, &encoding, &mut session.control()),
    }.map_err(|error| error.fault.cancellation.map(cancelled).unwrap_or(CandidateError::Planning))?;
    // Seal the requested strategy before native admission without discarding
    // the original task/source needed by the complete field-review stage.
    let extraction = match selected_rows {
        Some(rows) => extraction.with_selected_rows(rows).map_err(|_| CandidateError::Planning)?,
        None => extraction,
    };
    if extraction.planned_work().forward_positions > args.context_tokens as u64 {
        return Err(CandidateError::Planning);
    }
    extraction.verify_identity(extraction.execution_identity()).map_err(|_| CandidateError::Identity)?;
    drop(compiler);
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or(CandidateError::Identity)?;
    let judge = Arc::new(JudgePlanner::pinned(controls, eos).map_err(|_| CandidateError::Planning)?
        .with_document_encoding(encoding.clone()).map_err(|_| CandidateError::Planning)?);
    let mut judge_identity = extraction.execution_identity().clone();
    judge_identity.task_spec = "judge-v1".to_owned();
    judge_identity.tokenizer_digest = judge.tokenizer_digest();
    judge_identity.template_digest = *judge.template_digest();
    let prepared = PreparedInt8SemanticExtraction::new(extraction, judge, judge_identity,
        planning, options, &mut session.control()).map_err(planning_error)?;
    let actual = host.requirements_with_schedule(prepared.extraction_budget(), prepared.judge_budget(),
        prepared.semantic_limits(), prepared.judge_planning_limits(), prepared.source_bytes(),
        prepared.input_encoding(), prefill)
        .map_err(|_| CandidateError::Arguments)?;
    if prepared.extraction_budget() != budget || prepared.judge_budget() != judge_budget
        || prepared.semantic_limits() != semantic_limits || prepared.source_bytes() != source_bytes
        || prepared.max_model_work() != max_work || prepared.input_encoding() != &encoding || actual != quote
        || prepared.extraction_selected_rows() != selected_rows {
        return Err(CandidateError::Identity);
    }
    admit_memory(&args, limits, actual, prefill)?;
    let reserved = prepared.extraction_reserved_work();
    let initial_encoding_work = prepared.input_encoding_work().unwrap_or_default();
    let vocabulary = super::extraction::vocabulary()?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let host = host_limits(&session, &args, &command, limits)?;
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(match prefill {
            None => session.engine.execute_int8_semantic_extract(&model, prepared, vocabulary, host, cancellation),
            Some(prefill) => session.engine.execute_int8_semantic_extract_layer_major(&model, prepared,
                vocabulary, host, prefill, cancellation),
        }.map_err(execution_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match prefill {
            None => session.engine.execute_int8_semantic_extract_with_threads(&model, prepared,
                vocabulary, host, kernel, limits.compute.threads, cancellation),
            Some(prefill) => session.engine.execute_int8_semantic_extract_layer_major_with_threads(&model,
                prepared, vocabulary, host, kernel, limits.compute.threads, prefill, cancellation),
        }.map_err(execution_error)?)
    };
    check_result(result.result(), reserved, max_work, selected_rows)?;
    result.result().verify_input_encoding(&encoding, initial_encoding_work).map_err(|_| CandidateError::Execution)?;
    session.remaining()?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: result.result() };
    // The original JSON remains an exact string, never a floating-point Value.
    // Result and caller preparation guards remain live through write and flush.
    let response = SemanticResponse { response: &response,
        max_selected_rows: selected_rows.map(|rows| rows.max_rows_per_step) };
    let response = compute::Response { response: &response, compute: result.compute() };
    publish_checked(&response, envelope_bytes, output, &|| session.remaining().map(|_| ()))
}

fn source_schema(command: &SemanticCommand, options: &Int8SemanticOptions, schema: String,
    source: &str, budget: TaskBudget) -> Result<ExtractionBatchArgs, CandidateError> {
    if source.len() > command.host.max_input_bytes { return Err(CandidateError::Input); }
    let request = extract::arguments(schema, command.source_membership, budget)?;
    let program = match request.grounding {
        ExtractionBatchGrounding::Structural => JsonProgram::compile(&request.schema, extract::compiler(&command.host)),
        ExtractionBatchGrounding::SourceMembership => JsonProgram::compile_with_source(&request.schema,
            source, extract::compiler(&command.host), command.host.planning().source),
    }.map_err(|_| CandidateError::Planning)?;
    if program.requires_source() != command.source_membership { return Err(CandidateError::Planning); }
    options.validate_source_schema(program.declarative_schema(), source).map_err(planning_error)?;
    Ok(request)
}

fn host_limits(session: &Session, args: &CandidateArgs, command: &SemanticCommand, limits: Limits)
    -> Result<Int8SemanticHostLimits, CandidateError> {
    Ok(Int8SemanticHostLimits { native: session.native(args)?, masks: command.host.masks(),
        max_mask_node_visits: command.host.max_mask_node_visits,
        preparation_reserve_bytes: limits.preparation_bytes })
}

fn minimum_memory(args: &CandidateArgs, limits: Limits, quote: Int8SemanticHostRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<u64, CandidateError> {
    let required = Int8MemoryRequirement::for_context(args.context_tokens).map_err(|_| CandidateError::Arguments)?;
    let extra = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let coordinator = required.rope_bytes.checked_add(required.scratch_payload_bound)
        .and_then(|n| n.checked_add(64 * MIB)).and_then(|n| n.checked_add(extra))
        .ok_or(CandidateError::Arguments)?;
    if quote.native != required || limits.kv_bytes != required.kv_bytes
        || quote.native_workspace_bytes < coordinator || limits.compute != args.compute.admit_prefill(prefill)? {
        return Err(CandidateError::Arguments);
    }
    let sum = |values: &[u64]| values.iter().try_fold(0_u64,
        |total, &bytes| total.checked_add(bytes).ok_or(CandidateError::Arguments));
    let load = sum(&[limits.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[limits.weight_bytes, 192 * MIB,
        quote.total_bytes().map_err(|_| CandidateError::Arguments)?, limits.compute.workspace_bytes, 65_536])?;
    sum(&[limits.preparation_bytes, load.max(execution)])
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SemanticHostRequirements,
    prefill: Option<Int8PrefillLimits>) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill)? > limits.memory_bytes { return Err(CandidateError::Arguments); }
    Ok(())
}
fn quote_fits(actual: Int8SemanticHostRequirements, ceiling: Int8SemanticHostRequirements) -> bool {
    actual.native == ceiling.native && actual.native_workspace_bytes <= ceiling.native_workspace_bytes
        && actual.preparation_bytes <= ceiling.preparation_bytes && actual.output_bytes <= ceiling.output_bytes
}
fn fits(work: Int8Work, cap: Int8Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn check_result(run: &Int8SemanticExtractionRun, extraction: Int8Work, cap: Int8Work,
    selected_rows: Option<Int8JsonSparseLimits>)
    -> Result<(), CandidateError> {
    let expected = match selected_rows {
        None => crate::tasks::extract::quantized::INT8_EXTRACT_VERSION,
        Some(rows) => {
            rows.validate().map_err(|_| CandidateError::Execution)?;
            let count = run.extraction.result.output.token_ids.len() as u64;
            let ceiling = count.checked_mul(rows.max_rows_per_step as u64)
                .ok_or(CandidateError::Execution)?;
            if count == 0 || run.extraction.model_work.projected_logits < count
                || run.extraction.model_work.projected_logits > ceiling {
                return Err(CandidateError::Execution);
            }
            crate::tasks::extract::quantized::INT8_SPARSE_EXTRACT_VERSION
        }
    };
    let reserved = extraction.checked_add(run.semantic_model_work).map_err(|_| CandidateError::Execution)?;
    let actual = run.extraction.model_work.checked_add(run.semantic_model_work).map_err(|_| CandidateError::Execution)?;
    if run.schema_version != 1 || run.execution != INT8_SEMANTIC_EXECUTION || run.numerics_profile != STRICT_INT8_PROFILE
        || run.extraction.schema_version != 1 || run.extraction.execution != expected
        || run.extraction.result.output.forward_positions != run.extraction.model_work.forward_positions
        || run.extraction.result.output.projected_logits != run.extraction.model_work.projected_logits
        || run.extraction_reserved_work != extraction || run.reserved_model_work != reserved || run.model_work != actual
        || !fits(run.extraction.model_work, extraction) || !fits(actual, reserved) || !fits(reserved, cap)
        || !run.semantic.same_model_correlated || run.semantic.calibration != "experimental_uncalibrated_diagnostic_only" {
        return Err(CandidateError::Execution);
    }
    Ok(())
}

#[derive(Serialize)]
struct SemanticResponse<'a, T: Serialize> {
    #[serde(flatten)]
    response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_selected_rows: Option<usize>,
}

pub(in crate::candidate_cli) mod corpus;
pub(in crate::candidate_cli) mod document;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(in crate::candidate_cli) mod jobs;

#[cfg(test)] mod tests;
