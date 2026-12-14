//! Actual selected-row hierarchy preparation before any model materialization.
use super::*;
pub(super) use crate::tasks::source_planning::quantized::long::{
    summary::synthesis::hierarchy::{Int8SummaryHierarchyPreflight, SummaryHierarchyLimits},
    question::synthesis::hierarchy::{Int8QuestionHierarchyPreflight, QuestionHierarchyLimits},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn summary_preflight(source: &str, request: SourceSummarySynthesis, hierarchy: SummaryHierarchyLimits,
    planner: &SourceTaskPlanner, command: &MapCommand, context: &PlanContext<'_>, mapping: Int8SourceMapLimits,
    budget: TaskBudget, selected: Int8JsonSparseLimits, facts: &ArtifactIdentity,
    vocabulary: &ExtractionVocabulary, native: Int8SourceMapCohortBudget,
    control: &mut impl DecodeStepControl) -> Result<Int8SummaryHierarchyPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_int8_summary_hierarchy_selected_with_control(source, request, hierarchy,
        budget, context, command.host.planning(), mapping, selected, control).map_err(planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?; admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, planner, facts, vocabulary, native, control).map_err(planning_error)?;
    let expected = prepared.preflight_metadata();
    command.admit_work(expected.reserved_model_work(), expected.reserved_mask_visits())?;
    Ok(expected)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn answer_preflight(source: &str, request: &SourceQuestionSynthesis, hierarchy: QuestionHierarchyLimits,
    planner: &SourceTaskPlanner, command: &MapCommand, context: &PlanContext<'_>, mapping: Int8SourceMapLimits,
    budget: TaskBudget, selected: Int8JsonSparseLimits, facts: &ArtifactIdentity,
    vocabulary: &ExtractionVocabulary, native: Int8SourceMapCohortBudget,
    control: &mut impl DecodeStepControl) -> Result<Int8QuestionHierarchyPreflight, CandidateError> {
    if source.is_empty() { return Err(CandidateError::Input); }
    let prepared = planner.plan_int8_question_hierarchy_selected_with_control(source, request, hierarchy,
        budget, context, command.question.synthesis.planning(command.host.planning()), mapping,
        selected, control).map_err(planning_error)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len()).map_err(|_| CandidateError::Memory)?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?; admitted.push(identity.clone());
    }
    prepared.preflight_cohorts_with_control(&admitted, planner, facts, vocabulary, native, control).map_err(planning_error)?;
    let expected = prepared.preflight_metadata();
    command.admit_work(expected.reserved_model_work(), expected.reserved_mask_visits())?;
    Ok(expected)
}
