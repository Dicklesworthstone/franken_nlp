//! Selected-row native discovery followed by a scalar answer over verified quotes.
use super::*;
use super::super::cohort::Int8QuestionCohortRun;
use super::super::super::cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement,
    Int8SourceMapCohortStats, synthesis::{self as phases, Int8SynthesisCohortRun,
        INT8_SYNTHESIS_COHORT_EXECUTION}};
use crate::native_engine::{artifact_bridge::ArtifactIdentity, simd::Int8Kernel,
    strict_int8::CurrentCandidateInt8Model};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub type Int8QuestionSynthesisCohortRun = Int8SynthesisCohortRun<Int8QuestionSynthesisRun>;

impl Int8QuestionSynthesisPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8QuestionSynthesisCohortRun)
        -> Result<(), Int8SourceMapError> {
        self.verify_completed_cohorts_with_control(run, &mut binding::Continue)
    }

    /// Bind the original question, selected discovery and scalar answer to the
    /// actual discovery schedule. Blank logical ranges never become native rows.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8QuestionSynthesisCohortRun, control: &mut C) -> Result<(), Int8SourceMapError> {
        checkpoint(control)?;
        if run.schema_version != 1 || run.execution != INT8_SYNTHESIS_COHORT_EXECUTION
            || run.cohort_chunks != self.discovery.cohort_chunks { return Err(invalid()); }
        self.verify_completed_with_control(&run.document, control)?;
        self.discovery.check_cohort_schedule_with_control(
            &run.document.discovery, run.discovery_cohorts, control)?;
        if run.result_binding != completion_binding(run, *self, control)? { return Err(invalid()); }
        checkpoint(control)?; Ok(())
    }
}

impl PreparedInt8QuestionSynthesis<'_> {
    /// Discovery and scalar continuation are sequential. Their componentwise
    /// peak includes the full final context even when all passages abstain.
    pub fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        if context_limit < self.planning.max_context_tokens { return Err(Int8SourceMapError::Admission); }
        self.map.cohort_requirements(context_limit)?
            .with_synthesis_context(context_limit, self.budget.max_kv_bytes)
    }

    /// Preflight every actual nonblank row and both phases against the immutable
    /// artifact identity before weights or a native engine are needed.
    #[allow(clippy::too_many_arguments)]
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self,
        admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner, artifact: &ArtifactIdentity,
        vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget, control: &mut C)
        -> Result<(), Int8SourceMapError> {
        checkpoint(control)?;
        self.check_planner(planner)?;
        self.cohort_requirements(budget.context_limit)?.check(budget)?;
        self.map.preflight_cohorts_with_control(admitted, artifact, vocabulary, budget, control)?;
        checkpoint(control)?; Ok(())
    }

    /// Retain every independent answer while only verbatim verified citations
    /// feed the original scalar answer continuation after native discovery drains.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8QuestionSynthesisCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, model.artifact_identity(), vocabulary, budget, control)?;
        let mapping = self.mapping;
        let (map, continuation) = self.into_phases();
        let mapped = map.execute_cohorts_with_control(admitted, model, vocabulary, budget, kernel, control)?;
        continuation.finish_cohorts(mapped, control, |plan, control| {
            // All-abstaining nonblank discovery allocates no scalar engine.
            let mut engine = phases::scalar_engine(model, budget, kernel, control)?;
            let run = phases::run_scalar(plan, &mut engine, vocabulary, mapping, control)?;
            drop(engine);
            checkpoint(control)?; Ok(run)
        })
    }

    /// Keep one caller-owned projection team across both physical phases.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model,
        vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8QuestionSynthesisCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, model.artifact_identity(), vocabulary, budget, control)?;
        let mapping = self.mapping;
        let (map, continuation) = self.into_phases();
        let mapped = map.execute_cohorts_with_executor_control(
            admitted, model, vocabulary, budget, kernel, &mut *executor, control)?;
        continuation.finish_cohorts(mapped, control, |plan, control| {
            let mut engine = phases::scalar_engine_with_executor(model, budget, kernel, &mut *executor, control)?;
            let run = phases::run_scalar(plan, &mut engine, vocabulary, mapping, control)?;
            drop(engine);
            checkpoint(control)?; Ok(run)
        })
    }
}

impl Continuation<'_> {
    fn finish_cohorts<C: DecodeStepControl, F>(self, mapped: Int8QuestionCohortRun,
        control: &mut C, run: F) -> Result<Int8QuestionSynthesisCohortRun, Int8SourceMapError>
        where F: FnOnce(&PreparedInt8SourceTask, &mut C) -> Result<Int8SourceTaskRun, Int8SourceMapError> {
        let expected = self.expected;
        expected.discovery.verify_completed_cohorts_with_control(&mapped, control)?;
        let document = self.execute(mapped.document, control, run)?;
        finish(document, mapped.cohorts, expected, control)
    }
}

fn finish<C: DecodeStepControl>(document: Int8QuestionSynthesisRun, discovery_cohorts: Int8SourceMapCohortStats,
    expected: Int8QuestionSynthesisPreflight, control: &mut C)
    -> Result<Int8QuestionSynthesisCohortRun, Int8SourceMapError> {
    let mut run = Int8SynthesisCohortRun { schema_version: 1, execution: INT8_SYNTHESIS_COHORT_EXECUTION,
        document, discovery_cohorts, cohort_chunks: expected.discovery.cohort_chunks, result_binding: [0; 32] };
    run.result_binding = completion_binding(&run, expected, control)?;
    expected.verify_completed_cohorts_with_control(&run, control)?;
    Ok(run)
}
fn completion_binding<C: DecodeStepControl>(run: &Int8QuestionSynthesisCohortRun,
    expected: Int8QuestionSynthesisPreflight, control: &mut C) -> Result<[u8; 32], Int8SourceMapError> {
    phases::result_binding(run, expected.request_binding,
        &[run.document.result_binding, run.document.discovery.request_binding, run.document.discovery.result_binding],
        expected.max_result_bytes, control)
}

#[cfg(test)] mod tests;
