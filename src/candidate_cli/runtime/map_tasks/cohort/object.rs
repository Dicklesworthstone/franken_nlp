//! Complete partial-object cohorts followed by original-schema reconciliation.
use super::*;
use crate::{
    batch::extract::quantized::long::object::{Int8ObjectExtractionPlanner,
        Int8ObjectExtractionMapLimits, Int8ObjectExtractionMapPreflight,
        Int8ObjectExtractionMapError},
    hosted::Int8ObjectExtractionMapConfig,
};

fn object_planning_error(error: Int8ObjectExtractionMapError) -> CandidateError {
    error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning)
}
fn object_completion_error(error: Int8ObjectExtractionMapError) -> CandidateError {
    error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Execution)
}

#[allow(clippy::too_many_arguments)]
fn preflight_object(source: &str, request: &ExtractionBatchArgs,
    planner: &Int8ObjectExtractionPlanner, mapping: Int8ObjectExtractionMapLimits,
    selected: Int8JsonSparseLimits, facts: &ArtifactIdentity, vocabulary: &ExtractionVocabulary,
    budget: Int8ExtractionMapCohortBudget, control: &mut impl DecodeStepControl)
    -> Result<Int8ObjectExtractionMapPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_document_selected_with_control(source, request, mapping, selected, control)
        .map_err(object_planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.preflight_metadata().chunk_count()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, facts, vocabulary, budget, control)
        .map_err(object_planning_error)?;
    Ok(prepared.preflight_metadata())
}

pub(super) fn execute(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (session, selected, required) = session(&command, &args, limits)?;
    let reconciliation = command.extraction.object_limits(&command)?.ok_or(CandidateError::Arguments)?;
    let object_bytes = command.extraction.object_workspace_bytes(&command)?;
    // The CLI owns the original schema/preflight workspace through publication.
    // The host independently owns its reconstruction/reducer through team join.
    let lease = session.engine.resources().acquire_lease();
    let _object_preparation = lease.reserve(MemoryClass::JobBuffers, object_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    let schema_text = session.read(command.extraction.path()?, input, schema::SCHEMA_BYTES)?;
    let text = session.read(&command.input, input, args.max_input_bytes)?;
    let request = schema::arguments(schema_text, command.extraction.source_membership,
        command.host.task_budget(limits))?;
    let mapping = Int8ObjectExtractionMapLimits { mapping: command.extraction_mapping()?, reconciliation };
    let facts = session.facts(&args)?;
    let base = compiler::planner(&facts, &command.host, limits, None)?;
    let base = match command.encoding.limits(&command)? {
        Some(encoding) => base.with_map_document_encoding(encoding.policy(), encoding.complete)
            .map_err(|_| CandidateError::Planning)?,
        None => base,
    };
    let planner = Int8ObjectExtractionPlanner::new(base).map_err(object_planning_error)?;
    let vocabulary = compiler::vocabulary()?;
    // Both schema authorities, all real selected-row plans and every native
    // window are admitted before weight materialization. The host consumes
    // the same compact-tokenizer operation ledger when rebuilding its plans.
    let expected = preflight_object(&text, &request, &planner, mapping, selected, &facts,
        &vocabulary, extraction_budget(args.context_tokens, required), &mut session.control())?;
    command.admit_work(expected.planned_work(), expected.reserved_mask_visits())?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let config = Int8ObjectExtractionMapConfig { mapping: ExtractionMapConfig {
        request, limits: mapping.mapping, native: session.native(&args)?,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)?,
    }, reconciliation };
    let planner = Arc::new(planner);
    let kernel = crate::native_engine::simd::config::process_kernel();
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(session.engine.extract_int8_object_document_cohorts(&model,
            text, Arc::clone(&planner), vocabulary, config, selected, kernel, cancellation)
            .map_err(CandidateError::from)?)
    } else {
        compute::Completion::Team(session.engine.extract_int8_object_document_cohorts_with_threads(&model,
            text, Arc::clone(&planner), vocabulary, config, selected, kernel,
            limits.compute.threads, cancellation).map_err(CandidateError::from)?)
    };
    expected.verify_completed_cohorts_with_control(result.result(), &mut session.control())
        .map_err(object_completion_error)?;
    let report = encoding::extraction_report(planner.base_planner())?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: result.result() };
    let response = super::super::extraction::object::wrap_response(response, reconciliation);
    let response = encoding::EncodedResponse { response, input_encoding: report.as_ref() };
    let response = compute::Response { response: &response, compute: result.compute() };
    // Retain the exact native map, reconciled JSON and both output/preparation
    // owners through the final checked write and flush.
    publish_checked(&response, publication_cap(&command)?, output,
        &|| session.remaining().map(|_| ()))
}

#[cfg(test)] mod tests;
