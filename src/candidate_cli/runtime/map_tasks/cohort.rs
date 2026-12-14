//! Explicit complete-document native cohorts. Every actual chunk and window
//! preflights before materializing weights; no successful prefix is published.
use super::*;
mod object;
mod question;
mod synthesis;
use super::super::extraction as compiler;
use crate::{
    batch::extract::{ExtractionBatchArgs, quantized::Int8ExtractionBatchPlanner,
        quantized::long::{Int8ExtractionMapLimits, Int8ExtractionMapPreflight,
            cohort::{Int8ExtractionMapCohortBudget, Int8ExtractionMapCohortRequirement}}},
    candidate_cli::extract as schema,
    hosted::ExtractionMapConfig,
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
        strict_int8::Int8MemoryBudget},
    tasks::{extract::ExtractionVocabulary,
        source_planning::quantized::long::{Int8SourceMapError,
            cohort::Int8SourceMapCohortBudget,
            summary::Int8SummaryPreflight, keyphrase_reduction::Int8KeyphrasePreflight}},
};

fn session(command: &MapCommand, args: &CandidateArgs, limits: Limits)
    -> Result<(Session, Int8JsonSparseLimits, Int8ExtractionMapCohortRequirement), CandidateError> {
    let selected = command.cohort_selection()?.ok_or(CandidateError::Arguments)?;
    let rows = command.cohort_chunks.ok_or(CandidateError::Arguments)?;
    if args.compute != command.compute || limits.compute != command.compute.admit_cohort_rows(rows)? {
        return Err(CandidateError::Arguments);
    }
    command.extraction.check_schedule_memory(command, args, limits)?;
    let required = command.cohort_requirements(limits)?.ok_or(CandidateError::Arguments)?;
    Ok((Session::new_with_cohort_rows(args, limits, rows)?, selected, required))
}

fn memory(required: Int8ExtractionMapCohortRequirement) -> Int8MemoryBudget {
    Int8MemoryBudget { max_kv_bytes: required.native.kv_bytes,
        max_rope_bytes: required.native.rope_bytes,
        max_scratch_payload_bytes: required.native.scratch_payload_bound }
}
fn extraction_budget(context_limit: usize, required: Int8ExtractionMapCohortRequirement)
    -> Int8ExtractionMapCohortBudget {
    Int8ExtractionMapCohortBudget { context_limit, native_memory: memory(required),
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}
fn source_budget(context_limit: usize, required: Int8ExtractionMapCohortRequirement)
    -> Int8SourceMapCohortBudget {
    Int8SourceMapCohortBudget { context_limit, native_memory: memory(required),
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}
fn planning_error(error: Int8SourceMapError) -> CandidateError {
    error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning)
}
fn completion_error(error: Int8SourceMapError) -> CandidateError {
    error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Execution)
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), CandidateError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(CandidateError::cancelled(cause)),
        None => Ok(()),
    }
}
fn publication_cap(command: &MapCommand) -> Result<usize, CandidateError> {
    command.max_map_result_bytes.checked_add(8192).ok_or(CandidateError::Arguments)
}

pub(super) fn execute(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    match command.kind()? {
        crate::tasks::BuiltInTask::Summarize if command.summary.synthesis.synthesize_summary =>
            synthesis::summary(command, args, limits, input, output),
        crate::tasks::BuiltInTask::Answer if command.question.synthesis.synthesize_answer =>
            synthesis::answer(command, args, limits, input, output),
        crate::tasks::BuiltInTask::Answer => question::execute(command, args, limits, input, output),
        crate::tasks::BuiltInTask::Extract if command.extraction.reconcile_object =>
            object::execute(command, args, limits, input, output),
        crate::tasks::BuiltInTask::Extract => extraction(command, args, limits, input, output),
        _ => source(command, args, limits, input, output),
    }
}

#[allow(clippy::too_many_arguments)]
fn extraction_preflight(source: &str, request: &ExtractionBatchArgs,
    planner: &Int8ExtractionBatchPlanner, mapping: Int8ExtractionMapLimits,
    selected: Int8JsonSparseLimits, facts: &ArtifactIdentity, vocabulary: &ExtractionVocabulary,
    budget: Int8ExtractionMapCohortBudget, control: &mut impl DecodeStepControl)
    -> Result<Int8ExtractionMapPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_document_selected_with_control(source, request, mapping, selected, control)
        .map_err(planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.preflight_metadata().chunk_count()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, facts, vocabulary, budget, control)
        .map_err(planning_error)?;
    Ok(prepared.preflight_metadata())
}

fn extraction(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (session, selected, required) = session(&command, &args, limits)?;
    let schema_text = session.read(command.extraction.path()?, input, schema::SCHEMA_BYTES)?;
    let text = session.read(&command.input, input, args.max_input_bytes)?;
    if text.is_empty() { return Err(CandidateError::Input); }
    let request = schema::arguments(schema_text, command.extraction.source_membership,
        command.host.task_budget(limits))?;
    let mapping = command.extraction_mapping()?;
    let facts = session.facts(&args)?;
    let planner = compiler::planner(&facts, &command.host, limits, None)?;
    let planner = match command.encoding.limits(&command)? {
        Some(encoding) => planner.with_map_document_encoding(encoding.policy(), encoding.complete)
            .map_err(|_| CandidateError::Planning)?,
        None => planner,
    };
    let vocabulary = compiler::vocabulary()?;
    let expected = extraction_preflight(&text, &request, &planner, mapping, selected,
        &facts, &vocabulary, extraction_budget(args.context_tokens, required), &mut session.control())?;
    command.admit_work(expected.planned_work(), expected.reserved_mask_visits())?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let config = ExtractionMapConfig { request, limits: mapping, native: session.native(&args)?,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)? };
    let planner = Arc::new(planner);
    let kernel = crate::native_engine::simd::config::process_kernel();
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(session.engine.extract_int8_document_cohorts(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, cancellation).map_err(CandidateError::from)?)
    } else {
        compute::Completion::Team(session.engine.extract_int8_document_cohorts_with_threads(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, limits.compute.threads,
            cancellation).map_err(CandidateError::from)?)
    };
    expected.verify_completed_cohorts_with_control(result.result(), &mut session.control()).map_err(completion_error)?;
    // Exact extraction JSON remains a string, preserving bounded decimal
    // values and source evidence without a lossy serde Value roundtrip.
    deliver_scheduled(&session, &facts, result.result(), encoding::extraction_report(&planner)?.as_ref(),
        result.compute(), publication_cap(&command)?, output)
}

struct SourcePreflight {
    map: Int8SourceMapPreflight,
    summary: Option<Int8SummaryPreflight>,
    keyphrases: Option<Int8KeyphrasePreflight>,
}

#[allow(clippy::too_many_arguments)]
fn source_preflight(source: &str, task: &SourceMapTask, planner: &SourceTaskPlanner,
    command: &MapCommand, context: &PlanContext<'_>, mapping: Int8SourceMapLimits,
    budget: TaskBudget, selected: Int8JsonSparseLimits, facts: &ArtifactIdentity,
    vocabulary: &ExtractionVocabulary, native: Int8SourceMapCohortBudget,
    control: &mut impl DecodeStepControl) -> Result<SourcePreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_int8_map_selected_with_control(source, task, budget, context,
        command.host.planning(), mapping, selected, control).map_err(planning_error)?;
    let summary = command.summary.limits(command.max_map_result_bytes)?;
    if let Some(summary) = summary {
        prepared.check_summary(summary).map_err(|error|
            error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning))?;
    }
    let keyphrases = command.keyphrases.limits(command.max_map_result_bytes)?;
    if let Some(keyphrases) = keyphrases {
        prepared.check_keyphrases(keyphrases).map_err(|error|
            error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning))?;
    }
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.chunk_count()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, facts, vocabulary, native, control)
        .map_err(planning_error)?;
    let map = prepared.preflight_metadata();
    let summary = summary.map(|limits| map.summary_with_control(limits, control).map_err(|error|
        error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning))).transpose()?;
    let keyphrases = keyphrases.map(|limits| map.keyphrases_with_control(limits, control).map_err(|error|
        error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning))).transpose()?;
    Ok(SourcePreflight { map, summary, keyphrases })
}

fn source(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (session, selected, required) = session(&command, &args, limits)?;
    let text = session.read(&command.input, input, args.max_input_bytes)?;
    let option_text = command.options.as_ref()
        .map(|path| session.read(path, input, crate::candidate_cli::source::OPTIONS_BYTES)).transpose()?;
    let task = command.map_task(option_text.as_deref())?;
    if text.is_empty() { return Err(CandidateError::Input); }
    let facts = session.facts(&args)?;
    let (planner, vocabulary) = planner()?;
    let planner = match command.encoding.limits(&command)? {
        Some(encoding) => planner.with_map_document_encoding(encoding.policy(), encoding.complete)
            .map_err(|_| CandidateError::Planning)?,
        None => planner,
    };
    let budget = command.host.task_budget(limits);
    let identity = source_identity(&facts, &planner, command.kind()?)?;
    let context = PlanContext::new(&identity, budget).map_err(|_| CandidateError::Planning)?;
    let capacity = planner.int8_map_capacity_with_control(&task, budget, &context,
        command.host.planning(), &mut session.control()).map_err(|error|
            error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning))?;
    let mapping = command.mapping(capacity)?;
    let entities = command.entities.limits(&command.task, command.max_map_result_bytes)?;
    if let Some(entities) = entities { entities.validate(mapping).map_err(|_| CandidateError::Planning)?; }
    let expected = source_preflight(&text, &task, &planner, &command, &context, mapping,
        budget, selected, &facts, &vocabulary, source_budget(args.context_tokens, required),
        &mut session.control())?;
    command.admit_work(expected.map.planned_work(), expected.map.reserved_mask_visits())?;
    let summary = command.summary.limits(command.max_map_result_bytes)?;
    let keyphrases = command.keyphrases.limits(command.max_map_result_bytes)?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let config = SourceMapConfig { identity, task, budget, planning: command.host.planning(), mapping,
        native: session.native(&args)?, preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)? };
    let planner = Arc::new(planner);
    let vocabulary = Arc::new(vocabulary);
    let kernel = crate::native_engine::simd::config::process_kernel();
    if let (Some(summary), Some(expected)) = (summary, expected.summary) {
        let result = if limits.compute.threads == 1 {
            compute::Completion::Serial(session.engine.summarize_int8_source_cohorts(&model, text,
                Arc::clone(&planner), vocabulary, config, summary, selected, kernel, cancellation)
                .map_err(CandidateError::from)?)
        } else {
            compute::Completion::Team(session.engine.summarize_int8_source_cohorts_with_threads(&model, text,
                Arc::clone(&planner), vocabulary, config, summary, selected, kernel, limits.compute.threads,
                cancellation).map_err(CandidateError::from)?)
        };
        expected.verify_completed_cohorts_with_control(result.result(), &mut session.control())
            .map_err(|error| error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Execution))?;
        return deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
            result.compute(), publication_cap(&command)?, output);
    }
    if let (Some(keyphrases), Some(expected)) = (keyphrases, expected.keyphrases) {
        let result = if limits.compute.threads == 1 {
            compute::Completion::Serial(session.engine.keyphrases_int8_source_cohorts(&model, text,
                Arc::clone(&planner), vocabulary, config, keyphrases, selected, kernel, cancellation)
                .map_err(CandidateError::from)?)
        } else {
            compute::Completion::Team(session.engine.keyphrases_int8_source_cohorts_with_threads(&model, text,
                Arc::clone(&planner), vocabulary, config, keyphrases, selected, kernel, limits.compute.threads,
                cancellation).map_err(CandidateError::from)?)
        };
        expected.verify_completed_cohorts_with_control(result.result(), &mut session.control())
            .map_err(|error| error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Execution))?;
        return deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
            result.compute(), publication_cap(&command)?, output);
    }
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(session.engine.map_int8_source_cohorts(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, cancellation).map_err(CandidateError::from)?)
    } else {
        compute::Completion::Team(session.engine.map_int8_source_cohorts_with_threads(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, limits.compute.threads,
            cancellation).map_err(CandidateError::from)?)
    };
    expected.map.verify_completed_cohorts_with_control(result.result(), &mut session.control()).map_err(completion_error)?;
    if let Some(entities) = entities {
        let reduced = expected.map.reduce_entities_with_control(&result.result().document, entities,
            &mut session.control()).map_err(completion_error)?;
        let output_value = ReducedDocument { document: &reduced, cohorts: &result.result().cohorts };
        return deliver_scheduled(&session, &facts, &output_value, encoding::report(&planner)?.as_ref(),
            result.compute(), publication_cap(&command)?, output);
    }
    deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
        result.compute(), publication_cap(&command)?, output)
}

#[derive(Serialize)]
struct ReducedDocument<'a, T: Serialize, U: Serialize> { document: &'a T, cohorts: &'a U }

#[cfg(test)] mod tests;
