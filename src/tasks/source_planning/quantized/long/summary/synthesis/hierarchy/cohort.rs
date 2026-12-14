//! Selected discovery cohorts followed by the original bounded quote hierarchy.
use super::*;
use crate::tasks::source_planning::quantized::long::cohort::{Int8SourceMapCohortBudget,
    Int8SourceMapCohortRequirement, Int8SourceMapCohortRun, Int8SourceMapCohortStats,
    synthesis::{self as phases, Int8SynthesisCohortRun, INT8_HIERARCHY_COHORT_EXECUTION}};
use crate::native_engine::{artifact_bridge::ArtifactIdentity, simd::Int8Kernel,
    strict_int8::CurrentCandidateInt8Model};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub type Int8SummaryHierarchyCohortRun = Int8SynthesisCohortRun<Int8SummaryHierarchyRun>;

impl Int8SummaryHierarchyPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8SummaryHierarchyCohortRun)
        -> Result<(), Int8SourceMapError> {
        self.verify_completed_cohorts_with_control(run, &mut binding::Continue)
    }
    /// Authenticate every discovery row, every hierarchy pass, and the actual
    /// discovery-only schedule against the original selected request.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8SummaryHierarchyCohortRun, control: &mut C) -> Result<(), Int8SourceMapError> {
        checkpoint(control)?;
        if run.schema_version != 1 || run.execution != INT8_HIERARCHY_COHORT_EXECUTION
            || run.cohort_chunks != self.discovery.discovery.cohort_chunks { return Err(invalid()); }
        self.verify_completed_with_control(&run.document, control)?;
        self.discovery.discovery.check_cohort_schedule_with_control(
            &run.document.discovery, run.discovery_cohorts, control)?;
        if run.result_binding != completion_binding(run, *self, control)? { return Err(invalid()); }
        checkpoint(control)?; Ok(())
    }
}

impl PreparedInt8SummaryHierarchy<'_> {
    /// The sequential native peak includes a complete hierarchy context before
    /// discovery begins, even if discovery later produces no usable citations.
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
    /// Drain every discovery engine before allocating one scalar hierarchy
    /// engine. All levels retain the original evidence and work ledgers.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8SummaryHierarchyCohortRun, Int8SourceMapError> {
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
    /// Reuse the same borrowed projection team across discovery and every
    /// hierarchy level, with no overlap between their native engine lifetimes.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model,
        vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8SummaryHierarchyCohortRun, Int8SourceMapError> {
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

impl SummaryHierarchyTail<'_> {
    fn finish_cohorts<C: DecodeStepControl, F>(self, mapped: Int8SourceMapCohortRun,
        control: &mut C, reduce: F) -> Result<Int8SummaryHierarchyCohortRun, Int8SourceMapError>
        where F: FnOnce(&Self, evidence::Collection, &mut GroundingBudget, &mut C)
            -> Result<execution::Reduced, Int8SourceMapError> {
        let expected = self.expected;
        expected.discovery.discovery.verify_completed_cohorts_with_control(&mapped, control)?;
        let document = self.execute(mapped.document, control, reduce)?;
        finish(document, mapped.cohorts, expected, control)
    }
}
fn finish<C: DecodeStepControl>(document: Int8SummaryHierarchyRun, discovery_cohorts: Int8SourceMapCohortStats,
    expected: Int8SummaryHierarchyPreflight, control: &mut C)
    -> Result<Int8SummaryHierarchyCohortRun, Int8SourceMapError> {
    let mut run = Int8SynthesisCohortRun { schema_version: 1, execution: INT8_HIERARCHY_COHORT_EXECUTION,
        document, discovery_cohorts, cohort_chunks: expected.discovery.discovery.cohort_chunks, result_binding: [0; 32] };
    run.result_binding = completion_binding(&run, expected, control)?;
    expected.verify_completed_cohorts_with_control(&run, control)?;
    Ok(run)
}
fn completion_binding<C: DecodeStepControl>(run: &Int8SummaryHierarchyCohortRun,
    expected: Int8SummaryHierarchyPreflight, control: &mut C) -> Result<[u8; 32], Int8SourceMapError> {
    phases::result_binding(run, expected.request_binding,
        &[run.document.result_binding, run.document.discovery.request_binding, run.document.discovery.result_binding],
        expected.max_result_bytes, control)
}

#[cfg(test)] mod tests;
