//! Native discovery cohorts followed by one admitted evidence-only continuation.
//! The original complete request is preflighted before weights and retained for
//! final verification; the same compact encoder spans both preparation passes.
use super::*;
mod hierarchy;
use crate::{
    candidate_cli::map::question::QUESTION_BYTES,
    tasks::{BuiltInTask, source_planning::quantized::long::{
        summary::synthesis::{SourceSummarySynthesis, Int8SummarySynthesisPreflight},
        question::synthesis::{SourceQuestionSynthesis, Int8QuestionSynthesisPreflight},
    }},
};

enum SummaryAdmission {
    Flat(Int8SummarySynthesisPreflight),
    Hierarchy(hierarchy::Int8SummaryHierarchyPreflight),
}
enum AnswerAdmission {
    Flat(Int8QuestionSynthesisPreflight),
    Hierarchy(hierarchy::Int8QuestionHierarchyPreflight),
}

#[allow(clippy::too_many_arguments)]
fn summary_preflight(source: &str, request: SourceSummarySynthesis, planner: &SourceTaskPlanner,
    command: &MapCommand, context: &PlanContext<'_>, mapping: Int8SourceMapLimits,
    budget: TaskBudget, selected: Int8JsonSparseLimits, facts: &ArtifactIdentity,
    vocabulary: &ExtractionVocabulary, native: Int8SourceMapCohortBudget,
    control: &mut impl DecodeStepControl) -> Result<Int8SummarySynthesisPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_int8_summary_synthesis_selected_with_control(source, request,
        budget, context, command.host.planning(), mapping, selected, control).map_err(planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, planner, facts, vocabulary, native, control)
        .map_err(planning_error)?;
    let expected = prepared.preflight_metadata();
    command.admit_work(expected.reserved_model_work().map_err(planning_error)?,
        expected.reserved_mask_visits().map_err(planning_error)?)?;
    Ok(expected)
}

#[allow(clippy::too_many_arguments)]
fn answer_preflight(source: &str, request: &SourceQuestionSynthesis, planner: &SourceTaskPlanner,
    command: &MapCommand, context: &PlanContext<'_>, mapping: Int8SourceMapLimits,
    budget: TaskBudget, selected: Int8JsonSparseLimits, facts: &ArtifactIdentity,
    vocabulary: &ExtractionVocabulary, native: Int8SourceMapCohortBudget,
    control: &mut impl DecodeStepControl) -> Result<Int8QuestionSynthesisPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_int8_question_synthesis_selected_with_control(source, request,
        budget, context, command.question.synthesis.planning(command.host.planning()), mapping,
        selected, control).map_err(planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, planner, facts, vocabulary, native, control)
        .map_err(planning_error)?;
    let expected = prepared.preflight_metadata();
    command.admit_work(expected.reserved_model_work().map_err(planning_error)?,
        expected.reserved_mask_visits().map_err(planning_error)?)?;
    Ok(expected)
}

pub(super) fn summary(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (session, selected, required) = session(&command, &args, limits)?;
    let text = session.read(&command.input, input, args.max_input_bytes)?;
    let option_text = command.options.as_ref()
        .map(|path| session.read(path, input, crate::candidate_cli::source::OPTIONS_BYTES)).transpose()?;
    let SourceMapTask::Summarize(options) = command.map_task(option_text.as_deref())?
        else { return Err(CandidateError::Arguments); };
    let request = command.summary.synthesis.request(options, command.host.planning())?;
    let facts = session.facts(&args)?;
    let (planner, vocabulary) = planner()?;
    let planner = match command.encoding.limits(&command)? {
        Some(encoding) => planner.with_map_document_encoding(encoding.policy(), encoding.complete)
            .map_err(|_| CandidateError::Planning)?,
        None => planner,
    };
    let budget = command.host.task_budget(limits);
    let identity = source_identity(&facts, &planner, BuiltInTask::Summarize)?;
    let context = PlanContext::new(&identity, budget).map_err(|_| CandidateError::Planning)?;
    let capacity = planner.int8_map_capacity_with_control(&SourceMapTask::Summarize(options), budget,
        &context, command.host.planning(), &mut session.control()).map_err(|error|
            error.cancellation().map(CandidateError::cancelled).unwrap_or(CandidateError::Planning))?;
    let mapping = command.mapping(capacity)?;
    let expected = match command.summary.synthesis.hierarchy.limits(true)? {
        Some(hierarchy) => hierarchy::summary_preflight(&text, request, hierarchy, &planner, &command, &context, mapping,
            budget, selected, &facts, &vocabulary, source_budget(args.context_tokens, required),
            &mut session.control()).map(SummaryAdmission::Hierarchy),
        None => summary_preflight(&text, request, &planner, &command, &context, mapping,
            budget, selected, &facts, &vocabulary, source_budget(args.context_tokens, required),
            &mut session.control()).map(SummaryAdmission::Flat),
    }?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let config = SourceMapConfig { identity, task: request, budget, planning: command.host.planning(), mapping,
        native: session.native(&args)?, preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)? };
    let planner = Arc::new(planner);
    let vocabulary = Arc::new(vocabulary);
    let kernel = crate::native_engine::simd::config::process_kernel();
    let expected = match expected {
        SummaryAdmission::Flat(expected) => expected,
        SummaryAdmission::Hierarchy(expected) => {
            let hierarchy = expected.limits();
            let result = if limits.compute.threads == 1 {
                compute::Completion::Serial(session.engine.synthesize_int8_summary_hierarchical_cohorts(&model, text,
                    Arc::clone(&planner), vocabulary, config, hierarchy, selected, kernel, cancellation)
                    .map_err(CandidateError::from)?)
            } else {
                compute::Completion::Team(session.engine.synthesize_int8_summary_hierarchical_cohorts_with_threads(&model, text,
                    Arc::clone(&planner), vocabulary, config, hierarchy, selected, kernel, limits.compute.threads,
                    cancellation).map_err(CandidateError::from)?)
            };
            expected.verify_completed_cohorts_with_control(result.result(), &mut session.control()).map_err(completion_error)?;
            return deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
                result.compute(), publication_cap(&command)?, output);
        }
    };
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(session.engine.synthesize_int8_summary_cohorts(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, cancellation).map_err(CandidateError::from)?)
    } else {
        compute::Completion::Team(session.engine.synthesize_int8_summary_cohorts_with_threads(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, limits.compute.threads,
            cancellation).map_err(CandidateError::from)?)
    };
    expected.verify_completed_cohorts_with_control(result.result(), &mut session.control())
        .map_err(completion_error)?;
    deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
        result.compute(), publication_cap(&command)?, output)
}

pub(super) fn answer(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (session, selected, required) = session(&command, &args, limits)?;
    let text = session.read(&command.input, input, args.max_input_bytes)?;
    let question = session.read(command.question.path()?, input, QUESTION_BYTES)?;
    let option_text = command.options.as_ref()
        .map(|path| session.read(path, input, crate::candidate_cli::source::OPTIONS_BYTES)).transpose()?;
    let question = command.question.task(question, option_text.as_deref())?;
    let request = command.question.synthesis.request(question, &command.host)?;
    let mapping = command.question_mapping()?;
    let budget = command.host.task_budget(limits);
    let facts = session.facts(&args)?;
    let (planner, vocabulary) = planner()?;
    let planner = match command.encoding.limits(&command)? {
        Some(encoding) => planner.with_map_document_encoding(encoding.policy(), encoding.complete)
            .map_err(|_| CandidateError::Planning)?,
        None => planner,
    };
    let identity = source_identity(&facts, &planner, BuiltInTask::Answer)?;
    let context = PlanContext::new(&identity, budget).map_err(|_| CandidateError::Planning)?;
    let expected = match command.question.synthesis.hierarchy.limits(true)? {
        Some(hierarchy) => hierarchy::answer_preflight(&text, &request, hierarchy, &planner, &command, &context, mapping,
            budget, selected, &facts, &vocabulary, source_budget(args.context_tokens, required),
            &mut session.control()).map(AnswerAdmission::Hierarchy),
        None => answer_preflight(&text, &request, &planner, &command, &context, mapping,
            budget, selected, &facts, &vocabulary, source_budget(args.context_tokens, required),
            &mut session.control()).map(AnswerAdmission::Flat),
    }?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let config = SourceMapConfig { identity, task: request, budget,
        planning: command.question.synthesis.planning(command.host.planning()), mapping,
        native: session.native(&args)?, preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)? };
    let planner = Arc::new(planner);
    let vocabulary = Arc::new(vocabulary);
    let kernel = crate::native_engine::simd::config::process_kernel();
    let expected = match expected {
        AnswerAdmission::Flat(expected) => expected,
        AnswerAdmission::Hierarchy(expected) => {
            let hierarchy = expected.limits();
            let result = if limits.compute.threads == 1 {
                compute::Completion::Serial(session.engine.synthesize_int8_document_answer_hierarchical_cohorts(&model, text,
                    Arc::clone(&planner), vocabulary, config, hierarchy, selected, kernel, cancellation)
                    .map_err(CandidateError::from)?)
            } else {
                compute::Completion::Team(session.engine.synthesize_int8_document_answer_hierarchical_cohorts_with_threads(&model, text,
                    Arc::clone(&planner), vocabulary, config, hierarchy, selected, kernel, limits.compute.threads,
                    cancellation).map_err(CandidateError::from)?)
            };
            expected.verify_completed_cohorts_with_control(result.result(), &mut session.control()).map_err(completion_error)?;
            return deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
                result.compute(), publication_cap(&command)?, output);
        }
    };
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(session.engine.synthesize_int8_document_answer_cohorts(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, cancellation).map_err(CandidateError::from)?)
    } else {
        compute::Completion::Team(session.engine.synthesize_int8_document_answer_cohorts_with_threads(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, limits.compute.threads,
            cancellation).map_err(CandidateError::from)?)
    };
    expected.verify_completed_cohorts_with_control(result.result(), &mut session.control())
        .map_err(completion_error)?;
    deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
        result.compute(), publication_cap(&command)?, output)
}

#[cfg(test)] mod tests;
