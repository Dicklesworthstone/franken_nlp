//! Complete-document summary populations with exact selected-row discovery.
//! A private planner type prevents a selected work quote from entering the
//! dense population/job executor. Every document keeps the original evidence,
//! compact-tokenizer ledger, continuation reserve and full completion seals.
use super::*;
use crate::{
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
        portable_int8::batch::MAX_BATCH_ROWS, simd::Int8Kernel,
        strict_int8::{CurrentCandidateInt8Model, Int8MemoryBudget}},
    tasks::source_planning::quantized::long::{
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortMemoryLimits,
            Int8SourceMapCohortRequirement, COHORT_ENVELOPE_BYTES},
        summary::{Int8CorpusSummaryCohortRun,
            synthesis::{cohort::Int8SummarySynthesisCohortRun,
                hierarchy::cohort::Int8SummaryHierarchyCohortRun}},
    },
};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

/// Input-independent peak for every permitted discovery window and, when
/// enabled, the complete scalar continuation. The caller separately retains
/// source/preparation, evidence, final output, allocator and worker storage.
pub fn native_requirements(config: Int8SummaryDocumentBatchConfig, selected: Int8JsonSparseLimits)
    -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
    config.validate().map_err(|_| Int8SourceMapError::InvalidLimits)?;
    selected.validate().map_err(Int8SourceError::from)?;
    let width = config.mapping.reduction.map_batch_chunks;
    if !(1..=MAX_BATCH_ROWS).contains(&width) { return Err(Int8SourceMapError::InvalidLimits); }
    let required = Int8SourceMapCohortMemoryLimits {
        max_chunks: width.min(config.mapping.chunks.max_chunks),
        context_tokens: config.planning.max_context_tokens,
        max_output_tokens_per_chunk: u64::from(config.budget.max_output_tokens),
        max_result_bytes_per_chunk: config.budget.max_output_bytes,
    }.requirements()?;
    if config.synthesis.is_some() {
        required.with_synthesis_context(config.planning.max_context_tokens, config.budget.max_kv_bytes)
    } else { Ok(required) }
}

/// Consumes a model-bound summary factory. No conversion back to the dense
/// factory is exposed: selected admission cannot silently execute full heads.
pub struct Int8SummaryDocumentCohortBatchPlanner {
    base: Int8SummaryDocumentBatchPlanner,
    selected: Int8JsonSparseLimits,
}
impl Int8SummaryDocumentCohortBatchPlanner {
    pub fn new(mut base: Int8SummaryDocumentBatchPlanner, selected: Int8JsonSparseLimits)
        -> Result<Self, BatchFault> {
        native_requirements(base.config, selected).map_err(|_| BatchCode::InvalidLimits)?;
        base.max_result_bytes().checked_add(COHORT_ENVELOPE_BYTES).ok_or(BatchCode::InvalidLimits)?;
        // A preparation under the prior dense factory never authorizes this
        // new scheduler, even when a full-vocabulary selected cap is supplied.
        base.reset_preparation_owner();
        Ok(Self { base, selected })
    }
    pub fn with_map_document_encoding(mut self, policy: UntrustedEncoding, complete: SafeBpeWorkLimits)
        -> Result<Self, BatchFault> {
        self.base = self.base.with_map_document_encoding(policy, complete)?;
        Ok(self)
    }
    pub fn config(&self) -> &Int8SummaryDocumentBatchConfig { self.base.config() }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.base.execution_identity() }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.base.base_execution_identity() }
    pub fn retained_owners(&self) -> Arc<SourceTaskPlanner> { self.base.retained_owners() }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.base.document_encoding() }
    pub fn map_document_encoding_limits(&self) -> Option<SafeBpeWorkLimits> {
        self.base.map_document_encoding_limits()
    }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> { self.base.encoding_workspace_bytes() }
    pub fn selected_rows(&self) -> Int8JsonSparseLimits { self.selected }
    pub fn cohort_chunks(&self) -> usize { self.base.config.mapping.reduction.map_batch_chunks }
    pub fn max_result_bytes(&self) -> u64 { self.base.max_result_bytes() + COHORT_ENVELOPE_BYTES }
    pub fn max_output_tokens(&self) -> u64 { self.base.max_output_tokens() }
    pub fn native_requirements(&self) -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        native_requirements(self.base.config, self.selected)
    }
    pub(crate) fn owns(&self, prepared: &PreparedInt8SummaryDocument) -> Result<(), BatchItemFailure> {
        self.base.owns(prepared)
    }
    pub fn prepare_with_control<C: DecodeStepControl>(&self, source: String,
        _: SummaryDocumentArgs, control: &mut C) -> Result<PreparedInt8SummaryDocument, BatchItemFailure> {
        let result = (|| {
            poll(control)?;
            let operation = encoding::operation(&self.base.planner)?;
            let plan = self.plan(&source, &operation, control, false)?;
            let (expected, identities) = self.base.snapshot(&plan, control)?;
            drop(plan); poll(control)?;
            Ok(PreparedInt8SummaryDocument { source, expected, identities,
                owner: Arc::clone(&self.base.owner), operation })
        })();
        poll(control)?;
        result
    }
    fn plan<'s, C: DecodeStepControl>(&self, source: &'s str, operation: &SourceTaskPlanner,
        control: &mut C, fatal: bool) -> Result<NativePlan<'s>, BatchItemFailure> {
        self.base.plan_strategy(source, operation, control, fatal, Some(self.selected))
    }
}

/// Preserve the native complete summary and its separately authenticated
/// discovery schedule. Physical grouping is never inferred from a scalar run.
#[derive(Serialize)]
#[serde(untagged)]
pub enum Int8SummaryDocumentCohortRun {
    Aggregated(Int8CorpusSummaryCohortRun),
    Synthesized(Int8SummarySynthesisCohortRun),
    Hierarchical(Int8SummaryHierarchyCohortRun),
}
impl Expected {
    fn verify_completed_cohorts<C: DecodeStepControl>(&self, run: &Int8SummaryDocumentCohortRun,
        control: &mut C) -> Result<(), BatchItemFailure> {
        poll(control)?;
        match (self.proof, run) {
            (Proof::Aggregated { summary, .. }, Int8SummaryDocumentCohortRun::Aggregated(run)) =>
                summary.verify_completed_cohorts_with_control(run, control).map_err(|e| summary_failure(e, true))?,
            (Proof::Synthesized(p), Int8SummaryDocumentCohortRun::Synthesized(run)) =>
                p.verify_completed_cohorts_with_control(run, control).map_err(|e| map_failure(e, true))?,
            (Proof::Hierarchical(p), Int8SummaryDocumentCohortRun::Hierarchical(run)) =>
                p.verify_completed_cohorts_with_control(run, control).map_err(|e| map_failure(e, true))?,
            _ => return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)),
        }
        poll(control)
    }
}
impl NativePlan<'_> {
    fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8SourceMapCohortRequirement, BatchItemFailure> {
        match self {
            Self::Aggregated { plan, .. } => plan.cohort_requirements(context_limit),
            Self::Synthesized(plan) => plan.cohort_requirements(context_limit),
            Self::Hierarchical(plan) => plan.cohort_requirements(context_limit),
        }.map_err(|e| map_failure(e, true))
    }
    fn preflight_cohorts<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        operation: &SourceTaskPlanner, artifact: &ArtifactIdentity, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, control: &mut C) -> Result<(), BatchItemFailure> {
        poll(control)?;
        if admitted.is_empty() || admitted.len() != self.expected()?.chunk_count()
            || self.identities(control)? != admitted {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        for identity in admitted { poll(control)?; check_model(identity, artifact).map_err(BatchItemFailure::fatal)?; }
        self.cohort_requirements(budget.context_limit)?.check(budget).map_err(|e| map_failure(e, true))?;
        let result = match self {
            Self::Aggregated { plan, .. } => plan.preflight_cohorts_with_control(admitted, artifact, vocabulary, budget, control),
            Self::Synthesized(plan) => plan.preflight_cohorts_with_control(admitted, operation, artifact, vocabulary, budget, control),
            Self::Hierarchical(plan) => plan.preflight_cohorts_with_control(admitted, operation, artifact, vocabulary, budget, control),
        };
        poll(control)?;
        result.map_err(|e| map_failure(e, true))
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_cohorts<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        operation: &SourceTaskPlanner, model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8SummaryDocumentCohortRun, BatchItemFailure> {
        match self {
            Self::Aggregated { plan, limits, .. } =>
                plan.execute_summary_cohorts_with_control(admitted, model, vocabulary, limits, budget, kernel, control)
                    .map(Int8SummaryDocumentCohortRun::Aggregated).map_err(|e| summary_failure(e, true)),
            Self::Synthesized(plan) =>
                plan.execute_cohorts_with_control(admitted, operation, model, vocabulary, budget, kernel, control)
                    .map(Int8SummaryDocumentCohortRun::Synthesized).map_err(|e| map_failure(e, true)),
            Self::Hierarchical(plan) =>
                plan.execute_cohorts_with_control(admitted, operation, model, vocabulary, budget, kernel, control)
                    .map(Int8SummaryDocumentCohortRun::Hierarchical).map_err(|e| map_failure(e, true)),
        }
    }
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    fn execute_cohorts_with_executor<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        operation: &SourceTaskPlanner, model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8SummaryDocumentCohortRun, BatchItemFailure> {
        match self {
            Self::Aggregated { plan, limits, .. } =>
                plan.execute_summary_cohorts_with_executor_control(admitted, model, vocabulary, limits, budget, kernel, executor, control)
                    .map(Int8SummaryDocumentCohortRun::Aggregated).map_err(|e| summary_failure(e, true)),
            Self::Synthesized(plan) =>
                plan.execute_cohorts_with_executor_control(admitted, operation, model, vocabulary, budget, kernel, executor, control)
                    .map(Int8SummaryDocumentCohortRun::Synthesized).map_err(|e| map_failure(e, true)),
            Self::Hierarchical(plan) =>
                plan.execute_cohorts_with_executor_control(admitted, operation, model, vocabulary, budget, kernel, executor, control)
                    .map(Int8SummaryDocumentCohortRun::Hierarchical).map_err(|e| map_failure(e, true)),
        }
    }
}

/// One model, one whole-invocation ledger, and optionally one borrowed fixed
/// projection team. Native engines are allocated only inside admitted windows;
/// discovery drains before any scalar synthesis/hierarchy engine is allocated.
pub struct NativeInt8SummaryDocumentCohortBatch<'p, 'm, 'v, A: Int8SummaryDocumentBatchAdmission> {
    planner: &'p Int8SummaryDocumentCohortBatchPlanner,
    model: &'m CurrentCandidateInt8Model,
    vocabulary: &'v ExtractionVocabulary,
    admission: A,
    budget: Int8SourceMapCohortBudget,
    required: Int8SourceMapCohortRequirement,
    kernel: Int8Kernel,
    ledger: Ledger,
    #[cfg(any(feature = "asupersync-runtime", test))]
    executor: Option<&'m mut dyn Int8ProjectionExecutor>,
}
impl<'p, 'm, 'v, A: Int8SummaryDocumentBatchAdmission> NativeInt8SummaryDocumentCohortBatch<'p, 'm, 'v, A> {
    pub fn new(planner: &'p Int8SummaryDocumentCohortBatchPlanner, model: &'m CurrentCandidateInt8Model,
        vocabulary: &'v ExtractionVocabulary, admission: A,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel) -> Result<Self, BatchFault> {
        check_model(planner.execution_identity(), model.artifact_identity())?;
        let required = planner.native_requirements().map_err(|_| BatchCode::InvalidLimits)?;
        if budget.context_limit != planner.config().planning.max_context_tokens {
            return Err(BatchCode::Admission.into());
        }
        required.check(budget).map_err(|_| BatchCode::Admission)?;
        Ok(Self { planner, model, vocabulary, admission, budget, required, kernel, ledger: Ledger::default(),
            #[cfg(any(feature = "asupersync-runtime", test))] executor: None })
    }
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_executor(planner: &'p Int8SummaryDocumentCohortBatchPlanner,
        model: &'m CurrentCandidateInt8Model, vocabulary: &'v ExtractionVocabulary, admission: A,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &'m mut dyn Int8ProjectionExecutor) -> Result<Self, BatchFault> {
        let mut native = Self::new(planner, model, vocabulary, admission, budget, kernel)?;
        if executor.artifact_identity() != model.artifact_identity() || executor.kernel_kind() != kernel.kind()
            || executor.max_batch_rows() < planner.cohort_chunks().min(planner.config().mapping.chunks.max_chunks) {
            return Err(BatchCode::Admission.into());
        }
        native.executor = Some(executor); Ok(native)
    }
    pub fn reserved_model_work(&self) -> Int8Work { self.ledger.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.ledger.masks }
    pub fn reserved_verification(&self) -> GroundingBudget { self.ledger.verification }
    pub fn reserved_synthesis_verification(&self) -> GroundingBudget { self.ledger.synthesis_verification }
    pub fn reserved_summary_scan_steps(&self) -> u64 { self.ledger.summary_scan_steps }
    pub fn is_poisoned(&self) -> bool { self.ledger.failed }
    fn execute_plan<C: DecodeStepControl>(&mut self, plan: NativePlan<'_>, admitted: &[ExecutionIdentity],
        operation: &SourceTaskPlanner, control: &mut C) -> Result<Int8SummaryDocumentCohortRun, BatchItemFailure> {
        #[cfg(any(feature = "asupersync-runtime", test))]
        if let Some(executor) = self.executor.as_deref_mut() {
            return plan.execute_cohorts_with_executor(admitted, operation, self.model, self.vocabulary,
                self.budget, self.kernel, executor, control);
        }
        plan.execute_cohorts(admitted, operation, self.model, self.vocabulary, self.budget, self.kernel, control)
    }
}
impl<A: Int8SummaryDocumentBatchAdmission> BatchProcessor for NativeInt8SummaryDocumentCohortBatch<'_, '_, '_, A> {
    type Args = SummaryDocumentArgs;
    type Prepared = PreparedInt8SummaryDocument;
    type Output = GuardedOutput<Int8SummaryDocumentCohortRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        let result = (|| {
            poll(control)?;
            self.ledger.ready()?; self.ledger.failed = true;
            let operation = encoding::operation(&self.planner.base.planner)?;
            let plan = self.planner.plan(&document.text, &operation, control, false)?;
            let (expected, identities) = self.planner.base.snapshot(&plan, control)?;
            plan.preflight_cohorts(&identities, &operation, self.model.artifact_identity(),
                self.vocabulary, self.budget, control)?;
            drop(plan); poll(control)?;
            Ok(PreparedInt8SummaryDocument { source: document.text, expected, identities,
                owner: Arc::clone(&self.planner.base.owner), operation })
        })();
        let terminal = poll(control);
        if let Err(failure) = terminal { self.ledger.failed = true; return Err(failure); }
        if !result.as_ref().is_err_and(|e: &BatchItemFailure| e.stop) { self.ledger.failed = false; }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.planned_work();
        BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.ledger.failed = true; poll(control)?;
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        let result = (|| {
            poll(control)?;
            self.planner.base.owns(&prepared)?;
            self.ledger.begin(self.planner.config(), prepared.expected, context)?;
            let plan = self.planner.plan(&prepared.source, &prepared.operation, control, true)?;
            self.planner.base.compare(&plan, &prepared, control)?;
            plan.preflight_cohorts(&prepared.identities, &prepared.operation, self.model.artifact_identity(),
                self.vocabulary, self.budget, control)?;
            let claim = self.admission.admit(Int8SummaryDocumentAdmission {
                identities: &prepared.identities, model_work: prepared.planned_work(),
                mask_node_visits: prepared.reserved_mask_visits(), mask_limits: self.planner.config().mapping.mask_limits,
                kv_reservation_bytes: self.required.native.kv_bytes, max_result_bytes: self.planner.max_result_bytes(),
                max_output_tokens: self.planner.max_output_tokens(),
                chunk_count: prepared.chunk_count(), native_chunks: prepared.native_chunks(),
            });
            poll(control)?;
            let (admitted, guard) = claim?;
            if admitted != prepared.identities { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
            let native = self.execute_plan(plan, &admitted, &prepared.operation, control);
            poll(control)?;
            let output = native?;
            prepared.expected.verify_completed_cohorts(&output, control)?;
            poll(control)?;
            Ok(GuardedOutput::new(output, guard))
        })();
        // A failure after any completed native phase cannot hide a terminal
        // caller/deadline stop. No failed attempt refunds an invocation debit.
        if let Err(failure) = poll(control) { self.ledger.failed = true; return Err(failure); }
        match result {
            Ok(output) => { self.ledger.failed = false; Ok(output) },
            Err(mut failure) => { self.ledger.failed = true; failure.stop = true; Err(failure) },
        }
    }
}

/// The pure cohort peak has a direct, immutable native budget projection.
pub fn budget_for(required: Int8SourceMapCohortRequirement, context_limit: usize) -> Int8SourceMapCohortBudget {
    Int8SourceMapCohortBudget { context_limit,
        native_memory: Int8MemoryBudget { max_kv_bytes: required.native.kv_bytes,
            max_rope_bytes: required.native.rope_bytes,
            max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}

#[cfg(test)] mod tests;
