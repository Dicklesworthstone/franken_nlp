//! Discovery-only native cohorts followed by one scalar evidence-only summary.
use super::*;
use super::super::super::cohort::synthesis::{self as hosted_cohort, SynthesisMode, SynthesisPlan};
use crate::{
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, decode::DecodeStepControl,
        strict_int8::{CurrentCandidateInt8Model, projection::Int8ProjectionExecutor}},
    tasks::source_planning::quantized::long::{
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement},
        summary::synthesis::{PreparedInt8SummarySynthesis,
            cohort::Int8SummarySynthesisCohortRun},
    },
};

impl NlpEngine {
    /// Discover every original chunk with selected-row native cohorts, then
    /// synthesize a cited summary from the complete verified evidence set.
    /// The original request reserves the final scalar pass before discovery.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_int8_summary_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceSummarySynthesis>, selected: Int8JsonSparseLimits,
        kernel: Int8Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SummarySynthesisCohortRun>, HostedError> {
        hosted_cohort::execute(self, model, source, planner, vocabulary, config,
            Summary, selected, kernel, cancellation)
    }

    /// One persistent projection team serves discovery and the final scalar
    /// summary. Complete source, evidence and native charges survive physical
    /// join on success, failure, cancellation and unwind.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_int8_summary_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceSummarySynthesis>, selected: Int8JsonSparseLimits,
        kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SummarySynthesisCohortRun>, HostedError> {
        hosted_cohort::execute_team(self, model, source, planner, vocabulary, config,
            Summary, selected, kernel, compute_threads, cancellation)
    }
}

#[derive(Clone, Copy)]
struct Summary;

impl SynthesisMode for Summary {
    type Task = SourceSummarySynthesis;
    type Output = Int8SummarySynthesisCohortRun;
    type Prepared<'s> = PreparedInt8SummarySynthesis<'s>;

    fn validate(self, config: &SourceMapConfig<Self::Task>, source_bytes: usize, kv_bytes: u64,
        _: &SourceTaskPlanner) -> Result<(), HostedError> {
        validate_synthesis(config, source_bytes, kv_bytes)
    }
    fn input_bytes(self, config: &SourceMapConfig<Self::Task>, source_capacity: usize,
        planner: &SourceTaskPlanner) -> Result<u64, HostedError> {
        super::input_bytes(config, source_capacity, planner)
    }
    fn workspace_bytes(self, config: &SourceMapConfig<Self::Task>, chunks: usize) -> Result<u64, HostedError> {
        synthesis_bytes(config, chunks)
    }
    fn output_tokens(self, config: &SourceMapConfig<Self::Task>, chunks: usize) -> Result<u64, HostedError> {
        // Unlike exact reducers, this result retains every discovery transcript
        // and the one final native synthesis transcript.
        (chunks as u64).checked_add(1)
            .and_then(|count| count.checked_mul(u64::from(config.budget.max_output_tokens)))
            .ok_or(HostedError::Limits("summary synthesis cohort token arithmetic"))
    }
    fn prepare<'s, C: DecodeStepControl>(self, source: &'s str, planner: &SourceTaskPlanner,
        config: &SourceMapConfig<Self::Task>, context: &PlanContext<'_>, selected: Int8JsonSparseLimits,
        control: &mut C) -> Result<Self::Prepared<'s>, HostedError> {
        planner.plan_int8_summary_synthesis_selected_with_control(source, config.task,
            config.budget, context, config.planning, config.mapping, selected, control)
            .map_err(HostedError::SourceMap)
    }
}

impl SynthesisPlan for PreparedInt8SummarySynthesis<'_> {
    type Output = Int8SummarySynthesisCohortRun;
    fn source_chunks(&self) -> usize { self.preflight_metadata().chunk_count() }
    fn native_chunks(&self) -> usize { self.preflight_metadata().chunk_count() }
    fn max_result_bytes(&self) -> u64 { PreparedInt8SummarySynthesis::max_result_bytes(self) }
    fn execution_identities(&self) -> impl ExactSizeIterator<Item = &ExecutionIdentity> {
        PreparedInt8SummarySynthesis::execution_identities(self)
    }
    fn cohort_requirements(&self, context_limit: usize) -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        PreparedInt8SummarySynthesis::cohort_requirements(self, context_limit)
    }
    fn preflight<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner,
        artifact: &ArtifactIdentity, vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget,
        control: &mut C) -> Result<(), Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, artifact, vocabulary, budget, control)
    }
    fn run<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner,
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
        -> Result<Self::Output, HostedError> {
        // Preserve independently bound whole-source and task authority before
        // the plan is consumed; public result counters cannot attest to it.
        let expected = self.preflight_metadata();
        let result = match executor {
            None => self.execute_cohorts_with_control(admitted, planner, model, vocabulary, budget, kernel, control),
            Some(executor) => self.execute_cohorts_with_executor_control(
                admitted, planner, model, vocabulary, budget, kernel, executor, control),
        }.map_err(HostedError::SourceMap)?;
        expected.verify_completed_cohorts_with_control(&result, control).map_err(HostedError::SourceMap)?;
        Ok(result)
    }
}

#[cfg(test)] mod tests;
