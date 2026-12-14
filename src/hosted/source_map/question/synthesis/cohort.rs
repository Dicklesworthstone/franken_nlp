//! Discovery-only question cohorts with one evidence-only scalar continuation.
use super::*;
use super::super::super::cohort::synthesis::{self as hosted_cohort, SynthesisMode, SynthesisPlan};
use crate::{
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, decode::DecodeStepControl,
        strict_int8::{CurrentCandidateInt8Model, projection::Int8ProjectionExecutor}},
    tasks::source_planning::quantized::long::{
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement},
        question::synthesis::{PreparedInt8QuestionSynthesis,
            cohort::Int8QuestionSynthesisCohortRun},
    },
};

impl NlpEngine {
    /// Discover answers for every nonblank original passage in native cohorts,
    /// then synthesize from all verified original-source evidence. Selected
    /// projection applies to discovery; the final dense pass has its own
    /// reservation within the original whole-document work grant.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_int8_document_answer_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceQuestionSynthesis>, selected: Int8JsonSparseLimits,
        kernel: Int8Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8QuestionSynthesisCohortRun>, HostedError> {
        hosted_cohort::execute(self, model, source, planner, vocabulary, config,
            Question, selected, kernel, cancellation)
    }

    /// One persistent numerical team serves every discovery window and the
    /// scalar final pass. Question/source bytes, complete evidence, independent
    /// verification storage and native claims remain owned through worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_int8_document_answer_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceQuestionSynthesis>, selected: Int8JsonSparseLimits,
        kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8QuestionSynthesisCohortRun>, HostedError> {
        hosted_cohort::execute_team(self, model, source, planner, vocabulary, config,
            Question, selected, kernel, compute_threads, cancellation)
    }
}

#[derive(Clone, Copy)]
struct Question;

impl SynthesisMode for Question {
    type Task = SourceQuestionSynthesis;
    type Output = Int8QuestionSynthesisCohortRun;
    type Prepared<'s> = PreparedInt8QuestionSynthesis<'s>;

    fn validate(self, config: &SourceMapConfig<Self::Task>, source_bytes: usize, kv_bytes: u64,
        planner: &SourceTaskPlanner) -> Result<(), HostedError> {
        validate_synthesis(config, source_bytes, kv_bytes, planner.document_encoding())
    }
    fn input_bytes(self, config: &SourceMapConfig<Self::Task>, source_capacity: usize,
        planner: &SourceTaskPlanner) -> Result<u64, HostedError> {
        super::input_bytes(config, source_capacity, planner)
    }
    fn workspace_bytes(self, config: &SourceMapConfig<Self::Task>, chunks: usize) -> Result<u64, HostedError> {
        // The complete independent discovery verifier coexists with retained
        // answers and synthesis evidence; the final evidence cap never narrows
        // the original field/occurrence allowances.
        sum(&[reduction_bytes(config, chunks)?,
            super::super::question_verification_bytes(config.task.question.verification)?,
            synthesis_bytes(config.task.limits, config.task.question.verification,
                config.budget.max_output_bytes, u64::from(config.budget.max_output_tokens))?])
    }
    fn output_tokens(self, _: &SourceMapConfig<Self::Task>, _: usize) -> Result<u64, HostedError> {
        // All native transcripts are temporary; the returned answer is lifted
        // into original-source citations without retaining native token IDs.
        Ok(0)
    }
    fn prepare<'s, C: DecodeStepControl>(self, source: &'s str, planner: &SourceTaskPlanner,
        config: &SourceMapConfig<Self::Task>, context: &PlanContext<'_>, selected: Int8JsonSparseLimits,
        control: &mut C) -> Result<Self::Prepared<'s>, HostedError> {
        planner.plan_int8_question_synthesis_selected_with_control(source, &config.task,
            config.budget, context, config.planning, config.mapping, selected, control)
            .map_err(HostedError::SourceMap)
    }
}

impl SynthesisPlan for PreparedInt8QuestionSynthesis<'_> {
    type Output = Int8QuestionSynthesisCohortRun;
    fn source_chunks(&self) -> usize { self.preflight_metadata().discovery().chunk_count() }
    fn native_chunks(&self) -> usize { self.preflight_metadata().discovery().native_chunks() }
    fn max_result_bytes(&self) -> u64 { PreparedInt8QuestionSynthesis::max_result_bytes(self) }
    fn execution_identities(&self) -> impl ExactSizeIterator<Item = &ExecutionIdentity> {
        PreparedInt8QuestionSynthesis::execution_identities(self)
    }
    fn cohort_requirements(&self, context_limit: usize) -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        PreparedInt8QuestionSynthesis::cohort_requirements(self, context_limit)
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
