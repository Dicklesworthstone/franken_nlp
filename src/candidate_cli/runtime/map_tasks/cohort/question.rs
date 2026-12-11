//! Question-aware native cohorts retain independent original passage evidence.
use super::*;
use crate::{candidate_cli::map::question::QUESTION_BYTES,
    tasks::{BuiltInTask, source_planning::quantized::long::question::{
        SourceQuestion, Int8QuestionPreflight}},
};

#[allow(clippy::too_many_arguments)]
fn preflight_question(source: &str, task: &SourceQuestion, planner: &SourceTaskPlanner,
    command: &MapCommand, context: &PlanContext<'_>, mapping: Int8SourceMapLimits,
    budget: TaskBudget, selected: Int8JsonSparseLimits, facts: &ArtifactIdentity,
    vocabulary: &ExtractionVocabulary, native: Int8SourceMapCohortBudget,
    control: &mut impl DecodeStepControl) -> Result<Int8QuestionPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_int8_question_selected_with_control(source, task, budget, context,
        command.host.planning(), mapping, selected, control).map_err(planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.preflight_metadata().native_chunks()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, facts, vocabulary, native, control)
        .map_err(planning_error)?;
    Ok(prepared.preflight_metadata())
}

pub(super) fn execute(command: MapCommand, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (session, selected, required) = session(&command, &args, limits)?;
    let text = session.read(&command.input, input, args.max_input_bytes)?;
    let question = session.read(command.question.path()?, input, QUESTION_BYTES)?;
    let option_text = command.options.as_ref()
        .map(|path| session.read(path, input, crate::candidate_cli::source::OPTIONS_BYTES)).transpose()?;
    let task = command.question.task(question, option_text.as_deref())?;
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
    // Compile the exact repeated question and real passage manifest for every
    // nonblank chunk, then preflight all windows before loading any weights.
    // Blank chunks remain logical source coverage without fabricated answers.
    let expected = preflight_question(&text, &task, &planner, &command, &context, mapping,
        budget, selected, &facts, &vocabulary, source_budget(args.context_tokens, required),
        &mut session.control())?;
    command.admit_work(expected.planned_work(), expected.reserved_mask_visits())?;
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let config = SourceMapConfig { identity, task, budget, planning: command.host.planning(), mapping,
        native: session.native(&args)?, preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_mib.checked_mul(MIB).ok_or(CandidateError::Arguments)? };
    let planner = Arc::new(planner);
    let vocabulary = Arc::new(vocabulary);
    let kernel = crate::native_engine::simd::config::process_kernel();
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(session.engine.answer_int8_document_cohorts(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, cancellation).map_err(CandidateError::from)?)
    } else {
        compute::Completion::Team(session.engine.answer_int8_document_cohorts_with_threads(&model, text,
            Arc::clone(&planner), vocabulary, config, selected, kernel, limits.compute.threads,
            cancellation).map_err(CandidateError::from)?)
    };
    expected.verify_completed_cohorts_with_control(result.result(), &mut session.control()).map_err(completion_error)?;
    deliver_scheduled(&session, &facts, result.result(), encoding::report(&planner)?.as_ref(),
        result.compute(), publication_cap(&command)?, output)
}

#[cfg(test)] mod tests;
