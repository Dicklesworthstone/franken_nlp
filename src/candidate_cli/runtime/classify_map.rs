//! Complete INT8 classification: preflight, owned execution, sealed publication.
use super::*;
use super::source_tasks::Session;
use crate::{
    candidate_cli::classify_map::{self as command, MapLimits},
    hosted::{HostedError, Int8ComputeReceipt, Int8ClassificationMapHostConfig,
        Int8ClassificationMapMemoryRequirement, Int8ClassificationMapCohortMemoryRequirement},
    native_engine::{decode::{DecodeCancellationKind, DecodeStepControl},
        strict_int8::{Int8MemoryBudget, Int8RunBudget}},
    tasks::{classify::{ClassificationPlanner, ClassificationRequest,
        quantized::long::{Int8ClassificationMapError, Int8ClassificationMapPreflight,
            Int8ClassificationMapRun, cohort::Int8ClassificationMapCohortBudget}},
        ir::PlanContext},
};

fn config(admitted: &MapLimits, elapsed: Duration) -> Int8ClassificationMapHostConfig {
    Int8ClassificationMapHostConfig {
        native: NativeLimits { context_tokens: admitted.common.context_tokens,
            allocator_reserve_bytes: 64 * MIB, run: RunLimits {
                max_elapsed: elapsed, max_checkpoints: admitted.common.max_checkpoints,
                cleanup_reserve_bytes: 65_536 } },
        planning: admitted.planning, mapping: admitted.mapping,
        preparation_reserve_bytes: admitted.limits.preparation_bytes,
    }
}

fn cohort_quote(admitted: &MapLimits)
    -> Result<Int8ClassificationMapCohortMemoryRequirement, CandidateError> {
    let chunks = admitted.cohort_chunks.ok_or(CandidateError::Arguments)?;
    if admitted.prefill.is_some() { return Err(CandidateError::Arguments); }
    config(admitted, Duration::from_secs(admitted.common.timeout_seconds))
        .cohort_requirements(admitted.task, chunks)
        .and_then(|quote| quote.with_input_encoding(&admitted.encoding))
        .map_err(|_| CandidateError::Arguments)
}

/// Reject an impossible declared process envelope before opening private input.
/// Load and execution peaks are alternatives; CLI preparation spans both.
pub(in crate::candidate_cli) fn admit(admitted: &MapLimits)
    -> Result<Int8ClassificationMapMemoryRequirement, CandidateError> {
    let (quote, expected_compute) = if admitted.cohort_chunks.is_some() {
        let cohort = cohort_quote(admitted)?;
        (cohort.memory, admitted.common.compute.admit_cohort_rows(cohort.max_heads)?)
    } else {
        let quote = config(admitted, Duration::from_secs(admitted.common.timeout_seconds))
            .requirements_with_encoding(admitted.task, &admitted.encoding)
            .map_err(|_| CandidateError::Arguments)?;
        let quote = match admitted.prefill {
            Some(prefill) => quote.with_prefill(prefill).map_err(|_| CandidateError::Arguments)?,
            None => quote,
        };
        (quote, admitted.common.compute.admit_prefill(admitted.prefill)?)
    };
    if admitted.limits.compute != expected_compute { return Err(CandidateError::Arguments); }
    let sum = |values: &[u64]| values.iter().try_fold(0_u64,
        |total, &bytes| total.checked_add(bytes).ok_or(CandidateError::Arguments));
    // Mirrors the existing checked candidate loader: weights, tokenizer/
    // metadata, allocator headroom, and one bounded streaming payload window.
    let load = sum(&[admitted.limits.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[admitted.limits.weight_bytes, 192 * MIB, quote.input_bytes,
        quote.native.kv_bytes, quote.workspace_bytes, admitted.limits.compute.workspace_bytes,
        quote.output_reservation_bytes, 65_536])?;
    let peak = sum(&[admitted.limits.preparation_bytes, load.max(execution).max(quote.input_bytes)])?;
    if peak > admitted.limits.memory_bytes { return Err(CandidateError::Arguments); }
    Ok(quote)
}

fn stopped(cause: DecodeCancellationKind) -> CandidateError {
    match cause {
        DecodeCancellationKind::Deadline | DecodeCancellationKind::Timeout => CandidateError::Timeout,
        _ => CandidateError::Execution,
    }
}
fn planning_error(error: Int8ClassificationMapError) -> CandidateError {
    error.cancellation().map(stopped).unwrap_or(CandidateError::Planning)
}
fn completion_error(error: Int8ClassificationMapError) -> CandidateError {
    error.cancellation().map(stopped).unwrap_or(CandidateError::Execution)
}
fn host_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::Stopped { stop, .. } => stopped(stop.kind),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_error(*error),
        HostedError::ClassificationMap(error) => completion_error(error),
        HostedError::Classification(error) => error.cancellation().map(stopped).unwrap_or(CandidateError::Execution),
        HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause)) => stopped(cause),
        HostedError::Reservation(_) => CandidateError::Memory,
        HostedError::ModelIdentity | HostedError::ResourceDomain => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), CandidateError> {
    match control.prefill_checkpoint(0) { Some(cause) => Err(stopped(cause)), None => Ok(()) }
}

/// Uses the same pinned planner and policy as hosted preparation. Only the
/// content-free sealed authority survives; all prompt/tokenizer owners drop
/// before weights load or the host reconstructs its owned request.
fn prepare(request: &ClassificationRequest, facts: &ArtifactIdentity, admitted: &MapLimits,
    control: &mut impl DecodeStepControl)
    -> Result<(ExecutionIdentity, Int8ClassificationMapPreflight), CandidateError> {
    poll(control)?;
    let mut identity = candidate_identity(facts)?;
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry|
        entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or(CandidateError::Identity)?;
    let planner = ClassificationPlanner::pinned(controls, eos)
        .and_then(|planner| planner.with_document_encoding(admitted.encoding.clone()))
        .map_err(|_| CandidateError::Planning)?;
    identity.task_spec = "classify-v1".to_owned();
    identity.template_digest = *planner.template_digest();
    identity.tokenizer_digest = planner.tokenizer_digest();
    let context = PlanContext::new(&identity, request.budget).map_err(|_| CandidateError::Planning)?;
    let plan = planner.plan_int8_document_with_control(request, &context,
        admitted.planning, admitted.mapping, control).map_err(planning_error)?;
    if let Some(chunks) = admitted.cohort_chunks {
        let quote = cohort_quote(admitted)?;
        let identities = plan.identities().map_err(planning_error)?;
        plan.preflight_cohorts_with_control(&identities, facts, chunks,
            Int8ClassificationMapCohortBudget {
                native: Int8RunBudget::exact(plan.planned_work()),
                memory: Int8MemoryBudget { max_kv_bytes: quote.memory.native.kv_bytes,
                    max_rope_bytes: quote.memory.native.rope_bytes,
                    max_scratch_payload_bytes: quote.memory.native.scratch_payload_bound },
                max_task_workspace_bytes: quote.task_workspace_bytes,
                max_output_bytes: quote.max_cohort_output_bytes,
            }, control).map_err(planning_error)?;
    }
    let expected = plan.preflight_metadata();
    drop(plan);
    poll(control)?;
    Ok((identity, expected))
}

pub(in crate::candidate_cli) fn execute(admitted: MapLimits,
    labels: Option<crate::candidate_cli::scored::inline_labels::InlineLabels>,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let quote = admit(&admitted)?;
    let session = if admitted.cohort_chunks.is_some() {
        Session::new_with_cohort_rows(&admitted.common, admitted.limits, cohort_quote(&admitted)?.max_heads)?
    } else {
        Session::new_with_prefill(&admitted.common, admitted.limits, admitted.prefill)?
    };
    let text = session.read(&admitted.common.input, input, admitted.common.max_input_bytes)?;
    let request = match labels {
        Some(labels) => labels.request(text, admitted.task, admitted.common.max_input_bytes)?,
        None => {
            let parsed = command::request(&text, &admitted)?;
            drop(text);
            parsed
        }
    };
    if request.labels.len() > admitted.planning.max_labels { return Err(CandidateError::Input); }
    session.remaining()?;
    let facts = session.facts(&admitted.common)?;
    let (identity, expected) = {
        let lease = session.engine.resources().acquire_lease();
        let _preparation = lease.reserve(MemoryClass::JobBuffers, quote.input_bytes)
            .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
        prepare(&request, &facts, &admitted, &mut session.control())?
    };
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&admitted.common, admitted.limits, &facts, cancellation.clone())?;
    let config = config(&admitted, session.remaining()?);
    if let Some(chunks) = admitted.cohort_chunks {
        let kernel = crate::native_engine::simd::config::process_kernel();
        let result = if admitted.limits.compute.threads == 1 {
            compute::Completion::Serial(session.engine.map_int8_classify_cohorts_with_encoding(
                &model, request, identity, config, admitted.encoding.clone(), chunks, kernel,
                cancellation).map_err(host_error)?)
        } else {
            compute::Completion::Team(session.engine.map_int8_classify_cohorts_with_threads(
                &model, request, identity, config, admitted.encoding.clone(), chunks, kernel,
                admitted.limits.compute.threads, cancellation).map_err(host_error)?)
        };
        expected.verify_completed_cohorts_with_control(result.result(), chunks, &mut session.control())
            .map_err(completion_error)?;
        let run = result.result();
        let cohort = Cohort { schema_version: run.schema_version, execution: &run.execution,
            max_chunks: chunks, chunk_cohorts: run.chunk_cohorts,
            group_steps: run.group_steps, projection_groups: run.projection_groups };
        return publish_result(&run.output, result.compute(), Some(cohort), &facts, &admitted,
            &session, output);
    }
    let result = if admitted.limits.compute.threads == 1 {
        compute::Completion::Serial(match admitted.prefill {
            None => session.engine.map_int8_classify_with_encoding(&model, request,
                identity, config, admitted.encoding.clone(), cancellation),
            Some(prefill) => session.engine.map_int8_classify_layer_major_with_encoding(&model, request,
                identity, config, admitted.encoding.clone(), prefill, cancellation),
        }.map_err(host_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match admitted.prefill {
            None => session.engine.map_int8_classify_with_threads(&model, request,
                identity, config, admitted.encoding.clone(), kernel,
                admitted.limits.compute.threads, cancellation),
            Some(prefill) => session.engine.map_int8_classify_layer_major_with_threads(&model, request,
                identity, config, admitted.encoding.clone(), kernel,
                admitted.limits.compute.threads, prefill, cancellation),
        }.map_err(host_error)?)
    };
    expected.verify_completed_with_control(result.result(), &mut session.control())
        .map_err(completion_error)?;
    publish_result(result.result(), result.compute(), None, &facts, &admitted, &session, output)
}

#[derive(Serialize)]
struct Cohort<'a> {
    schema_version: u32, execution: &'a str,
    max_chunks: usize, chunk_cohorts: usize, group_steps: u64, projection_groups: u64,
}

#[derive(Serialize)]
struct CohortResponse<'a, T: Serialize> {
    #[serde(flatten)]
    response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    cohort: Option<Cohort<'a>>,
}

fn publish_result(run: &Int8ClassificationMapRun, compute: Option<&Int8ComputeReceipt>,
    cohort: Option<Cohort<'_>>, facts: &ArtifactIdentity, admitted: &MapLimits,
    session: &Session, output: &mut impl Write) -> Result<(), CandidateError> {
    session.remaining()?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: run };
    let response = compute::Response { response: &response, compute };
    let response = input_encoding::Response { response: &response,
        input_encoding: input_encoding::reported_policy(&admitted.encoding) };
    let response = CohortResponse { response: &response, cohort };
    // Both result memory and CLI staging remain charged until write/flush end.
    // The original deadline is checked after serialization and before delivery.
    publish_checked(&response, admitted.envelope_bytes, output, &|| session.remaining().map(|_| ()))
}

#[cfg(test)] mod tests;
