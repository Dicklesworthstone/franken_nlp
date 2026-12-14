//! Durable selected-row discovery with complete original-document authority.
//! The journal, result spool and retained-input replay remain JobRunner's sole
//! responsibility. One durable attempt debits discovery and every continuation.
use super::*;
use crate::{
    batch::source::quantized::summary::{cohort::{Int8SummaryDocumentCohortBatchPlanner,
        Int8SummaryDocumentCohortRun, NativeInt8SummaryDocumentCohortBatch}, encoding},
    jobs::summary_document::check_cohort_limits,
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, simd::Int8Kernel,
        strict_int8::CurrentCandidateInt8Model},
    tasks::source_planning::quantized::long::{Int8SourceMapError,
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement,
            INT8_SOURCE_MAP_COHORT_EXECUTION}},
};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

/// A separate factory keeps selected discovery work from authorizing a dense
/// executor. Construction revokes every preparation made by the input factory.
pub struct Int8SummaryDocumentCohortJobPlanner {
    compiler: Int8SummaryDocumentCohortBatchPlanner,
    recipe: Int8SummaryDocumentJobRecipe,
    limits: JobLimits,
}
impl Int8SummaryDocumentCohortJobPlanner {
    pub fn new(compiler: Int8SummaryDocumentBatchPlanner, limits: JobLimits,
        selected: Int8JsonSparseLimits) -> Result<Self, BatchFault> {
        check_cohort_limits(*compiler.config(), limits, selected)?;
        let Int8JsonSparseLimits { max_rows_per_step } = selected;
        let mut recipe = Int8SummaryDocumentJobRecipe::new(&compiler, limits, None)?;
        let compiler = Int8SummaryDocumentCohortBatchPlanner::new(compiler, selected)?;
        recipe.discovery_cohorts = Some(DiscoveryCohortsRecipe {
            execution: INT8_SOURCE_MAP_COHORT_EXECUTION, max_chunks: compiler.cohort_chunks(),
            max_rows_per_step });
        recipe.max_stored_result_bytes = compiler.max_result_bytes();
        bounded_json(&recipe, RECIPE_BYTES).map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { compiler, recipe, limits })
    }
    /// The original document owns one bounded tokenizer operation through
    /// preparation, exact reconstruction, and dense synthesis/hierarchy.
    pub fn with_map_document_encoding(mut self, policy: UntrustedEncoding, complete: SafeBpeWorkLimits)
        -> Result<Self, BatchFault> {
        self.compiler = self.compiler.with_map_document_encoding(policy, complete)?;
        self.recipe.input_encoding = encoding::recipe(&self.compiler.retained_owners())?;
        bounded_json(&self.recipe, RECIPE_BYTES).map_err(|_| BatchCode::InvalidLimits)?;
        Ok(self)
    }
    pub fn batch_planner(&self) -> &Int8SummaryDocumentCohortBatchPlanner { &self.compiler }
    pub fn retained_owners(&self) -> Arc<SourceTaskPlanner> { self.compiler.retained_owners() }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.compiler.execution_identity() }
    pub fn config(&self) -> &Int8SummaryDocumentBatchConfig { self.compiler.config() }
    pub fn job_limits(&self) -> JobLimits { self.limits }
    pub fn job_recipe(&self) -> &Int8SummaryDocumentJobRecipe { &self.recipe }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.compiler.document_encoding() }
    pub fn map_document_encoding_limits(&self) -> Option<SafeBpeWorkLimits> {
        self.compiler.map_document_encoding_limits()
    }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> { self.compiler.encoding_workspace_bytes() }
    pub fn task_budget(&self) -> TaskBudget { self.config().budget }
    pub fn planning_limits(&self) -> SourcePlanningLimits { self.config().planning }
    pub fn document_limits(&self) -> Int8SourceMapLimits { self.config().mapping }
    pub fn selected_rows(&self) -> Int8JsonSparseLimits { self.compiler.selected_rows() }
    pub fn cohort_chunks(&self) -> usize { self.compiler.cohort_chunks() }
    pub fn native_requirements(&self) -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        self.compiler.native_requirements()
    }
    pub fn max_result_bytes(&self) -> u64 { self.compiler.max_result_bytes() }
    pub fn max_output_tokens(&self) -> u64 { self.compiler.max_output_tokens() }
    pub fn retained_defaults_bytes(&self) -> Result<u64, BatchFault> { Ok(0) }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        if limits != self.limits { return Err(BatchCode::InvalidLimits.into()); }
        check_cohort_limits(*self.config(), limits, self.selected_rows())
    }
    pub fn prepare_with_control<C: DecodeStepControl>(&self, document: BatchDocument<SummaryDocumentArgs>,
        control: &mut C) -> Result<PreparedInt8SummaryDocument, BatchItemFailure> {
        if let Some(cause) = control.prefill_checkpoint(0) {
            return Err(BatchItemFailure::fatal(BatchFault::cancelled(cause)));
        }
        let document = self.checked_document(document)?;
        self.compiler.prepare_with_control(document.text, document.task_args.unwrap_or_default(), control)
    }
    fn checked_document(&self, document: BatchDocument<SummaryDocumentArgs>)
        -> Result<BatchDocument<SummaryDocumentArgs>, BatchItemFailure> {
        if document.text.len() > self.limits.max_input_bytes_per_item {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        Ok(document)
    }
    fn durable_work(&self, prepared: &PreparedInt8SummaryDocument) -> Result<JobWork, BatchItemFailure> {
        self.compiler.owns(prepared)?;
        let work = JobWork { model: prepared.planned_work(), mask_node_visits: prepared.reserved_mask_visits() };
        if !work.fits(self.limits.max_work) { return Err(BatchItemFailure::fatal(BatchCode::WorkLimit)); }
        Ok(work)
    }
}

/// Native row engines live inside admitted cohort windows. Discovery drains
/// before allocating any scalar continuation; no standing dense engine is held.
pub struct Int8SummaryDocumentCohortJobProcessor<'p, 'm, 'v, A: Int8SummaryDocumentBatchAdmission> {
    planner: &'p Int8SummaryDocumentCohortJobPlanner,
    native: NativeInt8SummaryDocumentCohortBatch<'p, 'm, 'v, A>,
}
impl<'p, 'm, 'v, A: Int8SummaryDocumentBatchAdmission> Int8SummaryDocumentCohortJobProcessor<'p, 'm, 'v, A> {
    pub fn new(planner: &'p Int8SummaryDocumentCohortJobPlanner, model: &'m CurrentCandidateInt8Model,
        vocabulary: &'v ExtractionVocabulary, admission: A, budget: Int8SourceMapCohortBudget,
        kernel: Int8Kernel) -> Result<Self, BatchFault> {
        planner.check_job_limits(planner.limits)?;
        let native = NativeInt8SummaryDocumentCohortBatch::new(&planner.compiler, model, vocabulary,
            admission, budget, kernel)?;
        Ok(Self { planner, native })
    }
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_executor(planner: &'p Int8SummaryDocumentCohortJobPlanner,
        model: &'m CurrentCandidateInt8Model, vocabulary: &'v ExtractionVocabulary, admission: A,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &'m mut dyn Int8ProjectionExecutor) -> Result<Self, BatchFault> {
        planner.check_job_limits(planner.limits)?;
        let native = NativeInt8SummaryDocumentCohortBatch::new_with_executor(&planner.compiler, model,
            vocabulary, admission, budget, kernel, executor)?;
        Ok(Self { planner, native })
    }
}
impl<A: Int8SummaryDocumentBatchAdmission> BatchProcessor for Int8SummaryDocumentCohortJobProcessor<'_, '_, '_, A> {
    type Args = SummaryDocumentArgs;
    type Prepared = PreparedInt8SummaryDocument;
    type Output = GuardedOutput<Int8SummaryDocumentCohortRun, A::Guard>;
    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare(self.planner.checked_document(document)?)
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare_with_control(self.planner.checked_document(document)?, control)
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork { self.native.planned_work(prepared) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute(prepared, control) }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.native.execute_with_context(prepared, context, control)
    }
}
impl<A: Int8SummaryDocumentBatchAdmission> DurableBatchProcessor for Int8SummaryDocumentCohortJobProcessor<'_, '_, '_, A> {
    type Recipe = Int8SummaryDocumentJobRecipe;
    fn execution_identity(&self) -> &ExecutionIdentity { self.planner.execution_identity() }
    fn job_recipe(&self) -> &Self::Recipe { self.planner.job_recipe() }
    fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.planner.check_job_limits(limits) }
    fn durable_work(&self, prepared: &Self::Prepared) -> Result<JobWork, BatchItemFailure> {
        if self.native.is_poisoned() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        self.planner.durable_work(prepared)
    }
    fn max_result_bytes(&self, _: &Self::Prepared) -> u64 { self.planner.max_result_bytes() }
}

#[cfg(test)] mod tests;
