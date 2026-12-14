//! Native selected-row discovery windows with one scalar quote-only summary.
use super::*;
use super::super::super::cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement,
    Int8SourceMapCohortRun, Int8SourceMapCohortStats, synthesis::{self as phases,
        Int8SynthesisCohortRun, INT8_SYNTHESIS_COHORT_EXECUTION}};
use crate::native_engine::{artifact_bridge::ArtifactIdentity, simd::Int8Kernel,
    strict_int8::CurrentCandidateInt8Model};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub type Int8SummarySynthesisCohortRun = Int8SynthesisCohortRun<Int8SummarySynthesisRun>;

impl Int8SummarySynthesisPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8SummarySynthesisCohortRun)
        -> Result<(), Int8SourceMapError> {
        self.verify_completed_cohorts_with_control(run, &mut binding::Continue)
    }

    /// Authenticate the original selected discovery, scalar continuation and
    /// discovery-only physical schedule. Public work counters cannot self-admit.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8SummarySynthesisCohortRun, control: &mut C) -> Result<(), Int8SourceMapError> {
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

impl PreparedInt8SummarySynthesis<'_> {
    /// Admit the componentwise native peak before discovery. The full scalar
    /// context remains authorized even when no map chunk yields a citation.
    pub fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        if context_limit < self.planning.max_context_tokens { return Err(Int8SourceMapError::Admission); }
        self.map.cohort_requirements(context_limit)?
            .with_synthesis_context(context_limit, self.budget.max_kv_bytes)
    }

    /// Check every actual selected row, identity and phase limit before weights
    /// are needed. The caller may use the immutable artifact identity alone.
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

    /// Every discovery engine drains before scalar synthesis allocates. Only
    /// verified verbatim quotes enter the original bounded continuation.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8SummarySynthesisCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, model.artifact_identity(), vocabulary, budget, control)?;
        let (map, tail) = self.into_parts();
        let mapped = map.execute_cohorts_with_control(admitted, model, vocabulary, budget, kernel, control)?;
        let mapping = tail.mapping;
        tail.finish_cohorts(mapped, |plan, control| {
            // Empty evidence never invokes this closure or allocates scalar KV.
            let mut engine = phases::scalar_engine(model, budget, kernel, control)?;
            let run = phases::run_scalar(plan, &mut engine, vocabulary, mapping, control)?;
            drop(engine);
            checkpoint(control)?; Ok(run)
        }, control)
    }

    /// One caller-owned projection team serves both physical phases. Every
    /// discovery borrow ends before the fresh scalar engine uses that team.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner, model: &CurrentCandidateInt8Model,
        vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8SummarySynthesisCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, model.artifact_identity(), vocabulary, budget, control)?;
        let (map, tail) = self.into_parts();
        let mapped = map.execute_cohorts_with_executor_control(
            admitted, model, vocabulary, budget, kernel, &mut *executor, control)?;
        let mapping = tail.mapping;
        tail.finish_cohorts(mapped, |plan, control| {
            let mut engine = phases::scalar_engine_with_executor(model, budget, kernel, &mut *executor, control)?;
            let run = phases::run_scalar(plan, &mut engine, vocabulary, mapping, control)?;
            drop(engine);
            checkpoint(control)?; Ok(run)
        }, control)
    }
}

impl SummarySynthesisTail<'_> {
    fn finish_cohorts<C: DecodeStepControl, F>(self, mapped: Int8SourceMapCohortRun,
        run: F, control: &mut C) -> Result<Int8SummarySynthesisCohortRun, Int8SourceMapError>
        where F: FnOnce(&PreparedInt8SourceTask, &mut C) -> Result<Int8SourceTaskRun, Int8SourceMapError> {
        let expected = self.expected;
        expected.discovery.verify_completed_cohorts_with_control(&mapped, control)?;
        let document = self.execute(mapped.document, run, control)?;
        finish(document, mapped.cohorts, expected, control)
    }
}

fn finish<C: DecodeStepControl>(document: Int8SummarySynthesisRun, discovery_cohorts: Int8SourceMapCohortStats,
    expected: Int8SummarySynthesisPreflight, control: &mut C)
    -> Result<Int8SummarySynthesisCohortRun, Int8SourceMapError> {
    let mut run = Int8SynthesisCohortRun { schema_version: 1, execution: INT8_SYNTHESIS_COHORT_EXECUTION,
        document, discovery_cohorts, cohort_chunks: expected.discovery.cohort_chunks, result_binding: [0; 32] };
    run.result_binding = completion_binding(&run, expected, control)?;
    expected.verify_completed_cohorts_with_control(&run, control)?;
    Ok(run)
}
fn completion_binding<C: DecodeStepControl>(run: &Int8SummarySynthesisCohortRun,
    expected: Int8SummarySynthesisPreflight, control: &mut C) -> Result<[u8; 32], Int8SourceMapError> {
    phases::result_binding(run, expected.request_binding,
        &[run.document.result_binding, run.document.discovery.request_binding, run.document.discovery.result_binding],
        expected.max_result_bytes, control)
}

#[cfg(test)] mod tests;
