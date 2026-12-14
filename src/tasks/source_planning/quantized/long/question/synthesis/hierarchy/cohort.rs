//! Selected discovery cohorts followed by the original question quote hierarchy.
use super::*;
use crate::tasks::source_planning::quantized::long::{question::cohort::Int8QuestionCohortRun,
    cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement, Int8SourceMapCohortStats,
        synthesis::{self as phases, Int8SynthesisCohortRun, INT8_HIERARCHY_COHORT_EXECUTION}}};
use crate::native_engine::{artifact_bridge::ArtifactIdentity, simd::Int8Kernel,
    strict_int8::CurrentCandidateInt8Model};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub type Int8QuestionHierarchyCohortRun = Int8SynthesisCohortRun<Int8QuestionHierarchyRun>;

impl Int8QuestionHierarchyPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8QuestionHierarchyCohortRun)
        -> Result<(), Int8SourceMapError> {
        self.verify_completed_cohorts_with_control(run, &mut binding::Continue)
    }
    /// Bind the original question and every retained native receipt to the exact
    /// discovery schedule. Blank logical ranges do not become native rows.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8QuestionHierarchyCohortRun, control: &mut C) -> Result<(), Int8SourceMapError> {
        checkpoint(control)?;
        if run.schema_version != 1 || run.execution != INT8_HIERARCHY_COHORT_EXECUTION
            || run.cohort_chunks != self.base.discovery.cohort_chunks { return Err(invalid()); }
        self.verify_completed_with_control(&run.document, control)?;
        self.base.discovery.check_cohort_schedule_with_control(
            &run.document.discovery, run.discovery_cohorts, control)?;
        if run.result_binding != completion_binding(run, *self, control)? { return Err(invalid()); }
        checkpoint(control)?; Ok(())
    }
}

impl PreparedInt8QuestionHierarchy<'_> {
    /// Componentwise discovery/hierarchy peak, without multiplying the scalar
    /// KV by the number of hierarchy passes or discounting an empty frontier.
    pub fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        self.base.cohort_requirements(context_limit)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self,
        admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner, artifact: &ArtifactIdentity,
        vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget, control: &mut C)
        -> Result<(), Int8SourceMapError> {
        self.base.preflight_cohorts_with_control(admitted, planner, artifact, vocabulary, budget, control)
    }
    /// Finish selected discovery before creating one scalar engine for all
    /// hierarchy levels. All-abstaining discovery needs no hierarchy engine.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8QuestionHierarchyCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, model.artifact_identity(), vocabulary, budget, control)?;
        let (map, continuation) = self.into_phases();
        let mapped = map.execute_cohorts_with_control(admitted, model, vocabulary, budget, kernel, control)?;
        continuation.finish_cohorts(mapped, control, |continuation, collection, remaining, control| {
            let mut engine = phases::scalar_engine(model, budget, kernel, control)?;
            let reduced = continuation.reduce_with_engine(collection, remaining, &mut engine, vocabulary, None, control)?;
            drop(engine);
            checkpoint(control)?; Ok(reduced)
        })
    }
    /// One scoped team remains borrowed through both phases and every level.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model,
        vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8QuestionHierarchyCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, model.artifact_identity(), vocabulary, budget, control)?;
        let (map, continuation) = self.into_phases();
        let mapped = map.execute_cohorts_with_executor_control(
            admitted, model, vocabulary, budget, kernel, &mut *executor, control)?;
        continuation.finish_cohorts(mapped, control, |continuation, collection, remaining, control| {
            let mut engine = phases::scalar_engine_with_executor(model, budget, kernel, &mut *executor, control)?;
            let reduced = continuation.reduce_with_engine(collection, remaining, &mut engine, vocabulary, None, control)?;
            drop(engine);
            checkpoint(control)?; Ok(reduced)
        })
    }
}

impl HierarchyContinuation<'_> {
    fn finish_cohorts<C: DecodeStepControl, F>(self, mapped: Int8QuestionCohortRun,
        control: &mut C, reduce: F) -> Result<Int8QuestionHierarchyCohortRun, Int8SourceMapError>
        where F: FnOnce(&Self, evidence::Collection, &mut GroundingBudget, &mut C)
            -> Result<execution::Reduced, Int8SourceMapError> {
        let expected = self.expected;
        expected.base.discovery.verify_completed_cohorts_with_control(&mapped, control)?;
        let document = self.execute(mapped.document, control, reduce)?;
        finish(document, mapped.cohorts, expected, control)
    }
}
fn finish<C: DecodeStepControl>(document: Int8QuestionHierarchyRun, discovery_cohorts: Int8SourceMapCohortStats,
    expected: Int8QuestionHierarchyPreflight, control: &mut C)
    -> Result<Int8QuestionHierarchyCohortRun, Int8SourceMapError> {
    let mut run = Int8SynthesisCohortRun { schema_version: 1, execution: INT8_HIERARCHY_COHORT_EXECUTION,
        document, discovery_cohorts, cohort_chunks: expected.base.discovery.cohort_chunks, result_binding: [0; 32] };
    run.result_binding = completion_binding(&run, expected, control)?;
    expected.verify_completed_cohorts_with_control(&run, control)?;
    Ok(run)
}
fn completion_binding<C: DecodeStepControl>(run: &Int8QuestionHierarchyCohortRun,
    expected: Int8QuestionHierarchyPreflight, control: &mut C) -> Result<[u8; 32], Int8SourceMapError> {
    phases::result_binding(run, expected.request_binding,
        &[run.document.result_binding, run.document.discovery.request_binding, run.document.discovery.result_binding],
        expected.max_result_bytes, control)
}

#[cfg(test)] mod tests;
