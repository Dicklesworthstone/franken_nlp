//! Owned selected discovery and every question hierarchy level under one lease.
use super::*;
use crate::hosted::source_map::cohort::synthesis::{self as hosted_cohort, SynthesisMode, SynthesisPlan};
use crate::{
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, decode::DecodeStepControl,
        strict_int8::{CurrentCandidateInt8Model, projection::Int8ProjectionExecutor}},
    tasks::source_planning::quantized::long::{
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement},
        question::synthesis::hierarchy::{PreparedInt8QuestionHierarchy, cohort::Int8QuestionHierarchyCohortRun},
    },
};

impl NlpEngine {
    /// Discover exact nonblank rows in native cohorts before bounded lossy
    /// quote selection with the original question at every hierarchy pass.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_int8_document_answer_hierarchical_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceQuestionSynthesis>, hierarchy: QuestionHierarchyLimits,
        selected: Int8JsonSparseLimits, kernel: Int8Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8QuestionHierarchyCohortRun>, HostedError> {
        hosted_cohort::execute(self, model, source, planner, vocabulary, config,
            Hierarchy(hierarchy), selected, kernel, cancellation)
    }
    /// Source/question owners, all retained receipts, verifier workspace and
    /// native claims survive the persistent team's final physical join.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_int8_document_answer_hierarchical_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceQuestionSynthesis>, hierarchy: QuestionHierarchyLimits,
        selected: Int8JsonSparseLimits, kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8QuestionHierarchyCohortRun>, HostedError> {
        hosted_cohort::execute_team(self, model, source, planner, vocabulary, config,
            Hierarchy(hierarchy), selected, kernel, compute_threads, cancellation)
    }
}

#[derive(Clone, Copy)]
struct Hierarchy(QuestionHierarchyLimits);
impl SynthesisMode for Hierarchy {
    type Task = SourceQuestionSynthesis;
    type Output = Int8QuestionHierarchyCohortRun;
    type Prepared<'s> = PreparedInt8QuestionHierarchy<'s>;
    fn validate(self, config: &SourceMapConfig<Self::Task>, source_bytes: usize, kv_bytes: u64,
        planner: &SourceTaskPlanner) -> Result<(), HostedError> {
        validate_synthesis(config, source_bytes, kv_bytes, planner.document_encoding())?;
        hierarchy_bytes(config, config.mapping.chunks.max_chunks, self.0)?;
        Ok(())
    }
    fn input_bytes(self, config: &SourceMapConfig<Self::Task>, source_capacity: usize,
        planner: &SourceTaskPlanner) -> Result<u64, HostedError> {
        input_bytes(config, source_capacity, planner)
    }
    fn workspace_bytes(self, config: &SourceMapConfig<Self::Task>, chunks: usize) -> Result<u64, HostedError> {
        hierarchy_bytes(config, chunks, self.0)
    }
    fn output_tokens(self, config: &SourceMapConfig<Self::Task>, native_chunks: usize) -> Result<u64, HostedError> {
        transcript_tokens(config.budget.max_output_tokens, native_chunks, self.0)
    }
    fn prepare<'s, C: DecodeStepControl>(self, source: &'s str, planner: &SourceTaskPlanner,
        config: &SourceMapConfig<Self::Task>, context: &PlanContext<'_>, selected: Int8JsonSparseLimits,
        control: &mut C) -> Result<Self::Prepared<'s>, HostedError> {
        planner.plan_int8_question_hierarchy_selected_with_control(source, &config.task, self.0,
            config.budget, context, config.planning, config.mapping, selected, control).map_err(HostedError::SourceMap)
    }
}

impl SynthesisPlan for PreparedInt8QuestionHierarchy<'_> {
    type Output = Int8QuestionHierarchyCohortRun;
    fn source_chunks(&self) -> usize { self.preflight_metadata().discovery().chunk_count() }
    fn native_chunks(&self) -> usize { self.preflight_metadata().discovery().native_chunks() }
    fn max_result_bytes(&self) -> u64 { PreparedInt8QuestionHierarchy::max_result_bytes(self) }
    fn execution_identities(&self) -> impl ExactSizeIterator<Item = &ExecutionIdentity> {
        PreparedInt8QuestionHierarchy::execution_identities(self)
    }
    fn cohort_requirements(&self, context_limit: usize) -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        PreparedInt8QuestionHierarchy::cohort_requirements(self, context_limit)
    }
    fn preflight<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner,
        artifact: &ArtifactIdentity, vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget,
        control: &mut C) -> Result<(), Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, planner, artifact, vocabulary, budget, control)
    }
    fn run<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner,
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C) -> Result<Self::Output, HostedError> {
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
