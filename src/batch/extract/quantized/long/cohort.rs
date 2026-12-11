//! Complete-document extraction through real selected-row native cohorts.
//!
//! Each original chunk keeps its independent schema, causal KV and finalizer.
//! Every future window is checked before the first forward. One admitted peak
//! reservation spans all windows, original-coordinate checks and exact reduce.
use super::*;
use crate::{
    native_engine::{
        artifact_bridge::ArtifactIdentity,
        constrained_int8::sparse::cohort::{Int8JsonCohortBudget, required_workspace_bytes},
        portable_int8::batch::MAX_BATCH_ROWS,
        simd::Int8Kernel,
        strict_int8::{CurrentCandidateInt8Model, Int8MemoryBudget, Int8MemoryRequirement,
            cohort::Int8CohortEngine},
    },
    tasks::extract::quantized::cohort::{self as extraction, Int8ExtractCohortBudget,
        Int8ExtractCohortRequest, Int8ExtractCohortRun, INT8_EXTRACT_COHORT_EXECUTION},
};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub const INT8_EXTRACTION_MAP_COHORT_EXECUTION: &str = "portable-int8-selected-row-exact-schema-document-cohorts-v1";
pub const COHORT_ENVELOPE_BYTES: u64 = 4096;

/// Input-independent simultaneous bounds. Retained source/schema plans, map
/// values, final output, allocator slack and worker storage are separate grants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8ExtractionMapCohortMemoryLimits {
    pub max_chunks: usize,
    pub context_tokens: usize,
    pub max_output_tokens_per_chunk: u64,
    pub max_result_bytes_per_chunk: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8ExtractionMapCohortRequirement {
    pub native: Int8MemoryRequirement,
    /// Additional live token, cursor, mask and native-result storage.
    pub workspace_bytes: u64,
    /// Complete transient cohort envelope, independently of the final map cap.
    pub max_result_bytes: u64,
}
impl Int8ExtractionMapCohortMemoryLimits {
    pub fn requirements(self) -> Result<Int8ExtractionMapCohortRequirement, Int8SourceMapError> {
        if !(1..=MAX_BATCH_ROWS).contains(&self.max_chunks)
            || self.max_output_tokens_per_chunk == 0
            || self.max_output_tokens_per_chunk > self.context_tokens as u64
            || self.max_result_bytes_per_chunk == 0 {
            return Err(Int8SourceMapError::InvalidLimits);
        }
        let contexts = [self.context_tokens; MAX_BATCH_ROWS];
        let native = Int8MemoryRequirement::for_cohort(&contexts[..self.max_chunks]).map_err(native_error)?;
        let count = self.max_chunks as u64;
        let tokens = count.checked_mul(self.max_output_tokens_per_chunk).ok_or(Int8SourceMapError::WorkLimit)?;
        let bytes = count.checked_mul(self.max_result_bytes_per_chunk).ok_or(Int8SourceMapError::WorkLimit)?;
        requirement(native, self.max_chunks, tokens, bytes)
    }
}

/// One peak admission for the entire document. Starting another window cannot
/// enlarge any native, mask, verification or retained-result allowance.
#[derive(Clone, Copy, Debug)]
pub struct Int8ExtractionMapCohortBudget {
    pub context_limit: usize,
    pub native_memory: Int8MemoryBudget,
    pub max_workspace_bytes: u64,
    pub max_result_bytes: u64,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Int8ExtractionMapCohortStats {
    pub cohorts: u64,
    pub chunks: u64,
    pub group_steps: u64,
    pub planned_work: Int8Work,
    pub model_work: Int8Work,
}
#[derive(Serialize)]
pub struct Int8ExtractionMapCohortRun {
    pub schema_version: u32,
    pub execution: &'static str,
    /// Original complete-document contract, with unchanged exact JSON strings,
    /// all source occurrences and the original independent reduction policy.
    pub document: Int8ExtractionMapRun,
    pub cohorts: Int8ExtractionMapCohortStats,
    #[serde(skip)]
    result_binding: [u8; 32],
}

impl Int8ExtractionMapPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8ExtractionMapCohortRun) -> Result<(), Int8SourceMapError> {
        self.verify_completed_cohorts_with_control(run, &mut VerificationOnly)
    }
    /// Bind both the genuine document and its physical grouping receipt to
    /// the exact original source/schema, strategy and unused request ceilings.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8ExtractionMapCohortRun, control: &mut C) -> Result<(), Int8SourceMapError> {
        step(control)?;
        let cap = self.max_result_bytes.checked_add(COHORT_ENVELOPE_BYTES).ok_or(Int8SourceMapError::WorkLimit)?;
        if self.selected_rows.is_none() || !(1..=MAX_BATCH_ROWS).contains(&self.map_batch_chunks)
            || run.schema_version != 1 || run.execution != INT8_EXTRACTION_MAP_COHORT_EXECUTION
            || run.result_binding != cohort_binding(run, cap, control)?
            || run.cohorts.chunks != self.chunks as u64
            || run.cohorts.cohorts != self.chunks.div_ceil(self.map_batch_chunks) as u64
            || run.cohorts.cohorts != run.document.mapped.map_batches() as u64
            || run.cohorts.planned_work != self.work || run.cohorts.model_work != run.document.model_work {
            return Err(Int8SourceError::InvalidResult.into());
        }
        self.verify_completed_with_control(&run.document, control)?;
        let mut steps = 0_u64;
        let mut longest = 0_u64;
        for (index, chunk) in run.document.mapped.root().value().chunks().enumerate() {
            step(control)?;
            longest = longest.max(chunk.native.model_work.forward_positions);
            if (index + 1) % self.map_batch_chunks == 0 || index + 1 == self.chunks {
                steps = steps.checked_add(longest).ok_or(Int8SourceMapError::WorkLimit)?;
                longest = 0;
            }
        }
        if steps == 0 || run.cohorts.group_steps != steps { return Err(Int8SourceError::InvalidResult.into()); }
        step(control)?; Ok(())
    }
}

struct Window {
    contexts: [usize; MAX_BATCH_ROWS],
    count: usize,
    requirement: Int8ExtractionMapCohortRequirement,
    work: Int8Work,
}
impl PreparedInt8ExtractionMap<'_> {
    /// Componentwise peak over ALL actual windows, including a ragged final
    /// window. Original task context and output authority may only narrow it.
    pub fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8ExtractionMapCohortRequirement, Int8SourceMapError> {
        self.check_cohort_shape()?;
        Int8MemoryRequirement::for_context(context_limit).map_err(native_error)?;
        let mut peak = None;
        let mut work = Int8Work::default();
        for plans in self.plans.chunks(self.limits.mapping.reduction.map_batch_chunks) {
            let window = window(plans, context_limit)?;
            work = add_work(work, window.work).ok_or(Int8SourceMapError::WorkLimit)?;
            peak = Some(match peak { None => window.requirement, Some(previous) => maximum(previous, window.requirement) });
        }
        let masks = self.limits.mapping.mask_visits_per_chunk.checked_mul(self.plans.len() as u64)
            .ok_or(Int8SourceMapError::WorkLimit)?;
        if work != self.expected.work || !fits(work, self.limits.mapping.max_model_work)
            || masks != self.expected.masks || masks > self.limits.mapping.max_mask_visits {
            return Err(Int8SourceMapError::WorkLimit);
        }
        peak.ok_or(Int8SourceMapError::EmptySource)
    }

    /// Full prepared-row, model, memory and grammar-mask preflight before
    /// weight materialization or the first native forward, including later
    /// windows whose shorter/longer prompts need different resident capacity.
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, vocabulary: &ExtractionVocabulary,
        budget: Int8ExtractionMapCohortBudget, control: &mut C) -> Result<(), Int8SourceMapError> {
        step(control)?;
        if admitted.len() != self.plans.len() { return Err(Int8SourceMapError::Admission); }
        for identity in admitted {
            step(control)?;
            constrained_int8::check_model(identity, model).map_err(Int8ExtractError::from).map_err(Int8SourceError::from)?;
        }
        self.preflight_rows(admitted, vocabulary, budget, control)
    }

    /// One native cohort per fixed input-order window. All rows use complete
    /// legal-token selection, independent all-44-slot KV and unchanged task
    /// finalizers. The caller retains the complete peak reservation throughout.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8ExtractionMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8ExtractionMapCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, model.artifact_identity(), vocabulary, budget, control)?;
        let masks = self.mask_budget();
        self.execute_cohorts_with_driver(admitted, budget, |plans, identities, window, control| {
            let rows = rows(plans, identities, window, masks)?;
            step(control)?;
            let mut engine = Int8CohortEngine::new(model.weight_view().map_err(native_source_error)?,
                &window.contexts[..window.count], budget.native_memory).map_err(native_source_error)?.with_kernel(kernel);
            let result = extraction::execute(&mut engine, &rows, vocabulary,
                native_budget(window, masks)?, control).map_err(Int8SourceError::from);
            let result = after_window(result, control)?;
            engine.check_idle().map_err(native_source_error)?;
            Ok(result)
        }, control)
    }

    /// One separately admitted persistent team serves every window. Its
    /// activation width and exact model/kernel binding are checked before KV
    /// construction; task/input owners remain the host's through physical join.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], model: &CurrentCandidateInt8Model,
        vocabulary: &ExtractionVocabulary, budget: Int8ExtractionMapCohortBudget,
        kernel: Int8Kernel, executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8ExtractionMapCohortRun, Int8SourceMapError> {
        self.preflight_cohorts_with_control(admitted, model.artifact_identity(), vocabulary, budget, control)?;
        if executor.artifact_identity() != model.artifact_identity() || executor.kernel_kind() != kernel.kind()
            || executor.max_batch_rows() < self.plans.len().min(self.limits.mapping.reduction.map_batch_chunks) {
            return Err(native_error(StrictInt8Error::ProjectionExecutor));
        }
        let masks = self.mask_budget();
        self.execute_cohorts_with_driver(admitted, budget, |plans, identities, window, control| {
            let rows = rows(plans, identities, window, masks)?;
            step(control)?;
            let mut engine = Int8CohortEngine::new(model.weight_view().map_err(native_source_error)?,
                &window.contexts[..window.count], budget.native_memory).map_err(native_source_error)?.with_kernel(kernel)
                .with_projection_executor(&mut *executor).map_err(native_source_error)?;
            let result = extraction::execute(&mut engine, &rows, vocabulary,
                native_budget(window, masks)?, control).map_err(Int8SourceError::from);
            let result = after_window(result, control)?;
            engine.check_idle().map_err(native_source_error)?;
            drop(engine);
            Ok(result)
        }, control)
    }

    fn check_cohort_shape(&self) -> Result<(), Int8SourceMapError> {
        if !(1..=MAX_BATCH_ROWS).contains(&self.limits.mapping.reduction.map_batch_chunks)
            || self.expected.map_batch_chunks != self.limits.mapping.reduction.map_batch_chunks
            || self.expected.selected_rows.is_none() || self.plans.is_empty()
            || self.plans.len() != self.expected.chunks || self.plans.len() != self.chunks.chunks().len() {
            return Err(Int8SourceMapError::InvalidLimits);
        }
        if self.plans.iter().any(|plan| plan.plan.selected_rows() != self.expected.selected_rows) {
            return Err(Int8SourceMapError::Admission);
        }
        Ok(())
    }
    fn mask_budget(&self) -> ExtractionMaskBudget {
        ExtractionMaskBudget { per_mask: self.limits.mapping.mask_limits,
            max_visits_per_item: self.limits.mapping.mask_visits_per_chunk,
            max_visits_per_run: self.limits.mapping.max_mask_visits }
    }
    fn preflight_rows<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        vocabulary: &ExtractionVocabulary, budget: Int8ExtractionMapCohortBudget, control: &mut C)
        -> Result<(), Int8SourceMapError> {
        step(control)?;
        check_budget(self.cohort_requirements(budget.context_limit)?, budget)?;
        if admitted.len() != self.plans.len() { return Err(Int8SourceMapError::Admission); }
        let masks = self.mask_budget();
        for ((plan, identity), chunk) in self.plans.iter().zip(admitted).zip(self.chunks.chunks()) {
            step(control)?;
            if plan.source().text() != chunk.text() || plan.source().total_token_count() != chunk.tokens() {
                return Err(Int8SourceMapError::Admission);
            }
            let context = usize::try_from(plan.planned_work().forward_positions).map_err(|_| Int8SourceMapError::Admission)?;
            extraction::preflight(&Int8ExtractCohortRequest { prepared: &plan.plan, admitted_identity: identity,
                budget: row_budget(plan, context, masks)? }, vocabulary).map_err(Int8SourceError::from)?;
        }
        step(control)?; Ok(())
    }

    // Private fault-injection seam only. Public routes preflight the actual
    // model, exact task/vocabulary and every window before supplying native code.
    fn execute_cohorts_with_driver<C, D>(self, admitted: &[ExecutionIdentity],
        budget: Int8ExtractionMapCohortBudget, driver: D, control: &mut C)
        -> Result<Int8ExtractionMapCohortRun, Int8SourceMapError>
    where C: DecodeStepControl, D: FnMut(&[PreparedInt8BatchExtraction], &[ExecutionIdentity],
        &Window, &mut C) -> Result<Int8ExtractCohortRun, Int8SourceError> {
        step(control)?;
        check_budget(self.cohort_requirements(budget.context_limit)?, budget)?;
        if admitted.len() != self.plans.len() { return Err(Int8SourceMapError::Admission); }
        for ((plan, identity), chunk) in self.plans.iter().zip(admitted).zip(self.chunks.chunks()) {
            step(control)?;
            plan.verify_identity(identity).map_err(Int8SourceError::from)?;
            if plan.source().text() != chunk.text() || plan.source().total_token_count() != chunk.tokens() {
                return Err(Int8SourceMapError::Admission);
            }
        }
        let control = RefCell::new(control);
        let mut task = Executor { plans: &self.plans, admitted, driver, control: &control, budget,
            next: 0, masks: 0, remaining: self.limits.verification,
            mask_budget: self.mask_budget(), stats: Int8ExtractionMapCohortStats::default() };
        let mut cancelled = None;
        let mapped = mapreduce::execute(&self.chunks, &mut task, self.limits.mapping.reduction, || {
            match step(&mut **control.borrow_mut()) {
                Ok(()) => Ok(()), Err(error) => { cancelled = Some(error); Err(MapReduceError::Cancelled) }
            }
        });
        if let Some(error) = cancelled { return Err(error.into()); }
        let mapped = mapped.map_err(Int8SourceMapError::Reduction)?;
        step(&mut **control.borrow_mut())?;
        if task.next != self.expected.chunks || task.stats.chunks != self.expected.chunks as u64
            || task.stats.cohorts != mapped.map_batches() as u64 || task.stats.planned_work != self.expected.work {
            return Err(Int8SourceError::InvalidResult.into());
        }
        let document = execution::complete(self.expected, self.limits.verification, task.remaining,
            task.stats.model_work, task.masks, mapped, self.max_result_bytes(), &mut **control.borrow_mut())?;
        let mut run = Int8ExtractionMapCohortRun { schema_version: 1, execution: INT8_EXTRACTION_MAP_COHORT_EXECUTION,
            document, cohorts: task.stats, result_binding: [0; 32] };
        let cap = self.max_result_bytes().checked_add(COHORT_ENVELOPE_BYTES).ok_or(Int8SourceMapError::WorkLimit)?;
        run.result_binding = cohort_binding(&run, cap, &mut **control.borrow_mut())?;
        self.expected.verify_completed_cohorts_with_control(&run, &mut **control.borrow_mut())?;
        check_size(&run, cap).map_err(Int8SourceError::from)?;
        step(&mut **control.borrow_mut())?;
        Ok(run)
    }
}

fn requirement(native: Int8MemoryRequirement, count: usize, tokens: u64, bytes: u64)
    -> Result<Int8ExtractionMapCohortRequirement, Int8SourceMapError> {
    let max_result_bytes = bytes.checked_add(COHORT_ENVELOPE_BYTES).and_then(|n| n.checked_add(count as u64))
        .ok_or(Int8SourceMapError::WorkLimit)?;
    let workspace_bytes = required_workspace_bytes(count, tokens, max_result_bytes)
        .map_err(Int8ExtractError::from).map_err(Int8SourceError::from)?;
    Ok(Int8ExtractionMapCohortRequirement { native, workspace_bytes, max_result_bytes })
}
fn window(plans: &[PreparedInt8BatchExtraction], context_limit: usize) -> Result<Window, Int8SourceMapError> {
    if plans.is_empty() || plans.len() > MAX_BATCH_ROWS { return Err(Int8SourceMapError::InvalidLimits); }
    let mut contexts = [0; MAX_BATCH_ROWS];
    let mut work = Int8Work::default();
    let mut tokens = 0_u64;
    let mut bytes = 0_u64;
    for (slot, prepared) in plans.iter().enumerate() {
        let plan = &prepared.plan;
        let context = usize::try_from(plan.planned_work().forward_positions).map_err(|_| Int8SourceMapError::Admission)?;
        if plan.selected_rows().is_none() || context == 0 || context > context_limit || plan.max_result_bytes() == 0 {
            return Err(Int8SourceMapError::Admission);
        }
        let native = Int8MemoryRequirement::for_context(context).map_err(native_error)?;
        if native.kv_bytes > plan.max_kv_bytes() || native.kv_bytes > prepared.task.ir().budget().max_kv_bytes {
            return Err(Int8SourceMapError::Admission);
        }
        contexts[slot] = context;
        work = add_work(work, plan.planned_work()).ok_or(Int8SourceMapError::WorkLimit)?;
        tokens = tokens.checked_add(plan.options().max_new_tokens as u64).ok_or(Int8SourceMapError::WorkLimit)?;
        bytes = bytes.checked_add(plan.max_result_bytes()).ok_or(Int8SourceMapError::WorkLimit)?;
    }
    let native = Int8MemoryRequirement::for_cohort(&contexts[..plans.len()]).map_err(native_error)?;
    Ok(Window { contexts, count: plans.len(), requirement: requirement(native, plans.len(), tokens, bytes)?, work })
}
fn maximum(a: Int8ExtractionMapCohortRequirement, b: Int8ExtractionMapCohortRequirement)
    -> Int8ExtractionMapCohortRequirement {
    Int8ExtractionMapCohortRequirement { native: Int8MemoryRequirement {
        kv_bytes: a.native.kv_bytes.max(b.native.kv_bytes), rope_bytes: a.native.rope_bytes.max(b.native.rope_bytes),
        scratch_payload_bound: a.native.scratch_payload_bound.max(b.native.scratch_payload_bound) },
        workspace_bytes: a.workspace_bytes.max(b.workspace_bytes),
        max_result_bytes: a.max_result_bytes.max(b.max_result_bytes) }
}
fn check_budget(need: Int8ExtractionMapCohortRequirement, budget: Int8ExtractionMapCohortBudget)
    -> Result<(), Int8SourceMapError> {
    if need.native.kv_bytes > budget.native_memory.max_kv_bytes || need.native.rope_bytes > budget.native_memory.max_rope_bytes
        || need.native.scratch_payload_bound > budget.native_memory.max_scratch_payload_bytes
        || need.workspace_bytes > budget.max_workspace_bytes || need.max_result_bytes > budget.max_result_bytes {
        return Err(Int8SourceMapError::Admission);
    }
    Ok(())
}
fn row_budget(plan: &PreparedInt8BatchExtraction, context: usize, masks: ExtractionMaskBudget)
    -> Result<Int8JsonBudget, Int8SourceError> {
    let mut budget = plan.budget(masks);
    budget.json.max_kv_bytes = (context as u64).checked_mul(KV_BYTES_PER_TOKEN as u64)
        .ok_or(Int8SourceError::InvalidResult)?;
    Ok(budget)
}
fn rows<'a>(plans: &'a [PreparedInt8BatchExtraction], admitted: &'a [ExecutionIdentity],
    window: &Window, masks: ExtractionMaskBudget) -> Result<Vec<Int8ExtractCohortRequest<'a>>, Int8SourceError> {
    if plans.len() != admitted.len() || plans.len() != window.count { return Err(Int8SourceError::InvalidResult); }
    let mut rows = Vec::new(); rows.try_reserve_exact(plans.len()).map_err(|_| ExtractError::AllocationRefused)?;
    for ((plan, identity), &context) in plans.iter().zip(admitted).zip(&window.contexts[..window.count]) {
        rows.push(Int8ExtractCohortRequest { prepared: &plan.plan, admitted_identity: identity,
            budget: row_budget(plan, context, masks)? });
    }
    Ok(rows)
}
fn native_budget(window: &Window, masks: ExtractionMaskBudget) -> Result<Int8ExtractCohortBudget, Int8SourceError> {
    let mask_cap = masks.max_visits_per_item.checked_mul(window.count as u64)
        .filter(|&n| n <= masks.max_visits_per_run).ok_or(ExtractError::OutputBudgetExceeded)?;
    Ok(Int8ExtractCohortBudget { decode: Int8JsonCohortBudget { native: Int8RunBudget::exact(window.work),
        max_kv_bytes: window.requirement.native.kv_bytes, max_mask_node_visits: mask_cap,
        max_result_bytes: window.requirement.max_result_bytes }, max_result_bytes: window.requirement.max_result_bytes })
}
fn native_source_error(error: StrictInt8Error) -> Int8SourceError {
    Int8SourceError::from(Int8ExtractError::from(Int8JsonError::from(error)))
}
fn native_error(error: StrictInt8Error) -> Int8SourceMapError { native_source_error(error).into() }

/// Observe terminal authority after native work even on failure, while keeping
/// an earlier typed cancellation as the original cause through cleanup/join.
fn after_window<T, C: DecodeStepControl>(result: Result<T, Int8SourceError>, control: &mut C)
    -> Result<T, Int8SourceError> {
    let terminal = step(control);
    match result {
        Err(error) if error.cancellation().is_some() => Err(error),
        result => { terminal?; result }
    }
}

struct Executor<'a, 'c, D, C> {
    plans: &'a [PreparedInt8BatchExtraction], admitted: &'a [ExecutionIdentity], driver: D,
    control: &'a RefCell<&'c mut C>, budget: Int8ExtractionMapCohortBudget,
    next: usize, masks: u64, remaining: GroundingBudget,
    mask_budget: ExtractionMaskBudget, stats: Int8ExtractionMapCohortStats,
}
impl<C, D> MapReduceTask for Executor<'_, '_, D, C>
where C: DecodeStepControl, D: FnMut(&[PreparedInt8BatchExtraction], &[ExecutionIdentity],
    &Window, &mut C) -> Result<Int8ExtractCohortRun, Int8SourceError> {
    type Value = ExtractionMapValue;
    type Error = Int8SourceError;
    fn policy(&self) -> ReductionPolicy { execution::policy() }
    fn map_batch(&mut self, chunks: &[SourceChunk<'_>]) -> Result<Vec<MapOutput<Self::Value>>, Self::Error> {
        let end = self.next.checked_add(chunks.len()).ok_or(Int8SourceError::InvalidResult)?;
        if chunks.is_empty() || chunks.iter().enumerate().any(|(i, chunk)| chunk.id() != self.next + i) {
            return Err(Int8SourceError::InvalidResult);
        }
        let plans = self.plans.get(self.next..end).ok_or(Int8SourceError::InvalidResult)?;
        let admitted = self.admitted.get(self.next..end).ok_or(Int8SourceError::InvalidResult)?;
        let window = window(plans, self.budget.context_limit).map_err(task_error)?;
        check_budget(window.requirement, self.budget).map_err(task_error)?;
        let mut control = self.control.borrow_mut(); step(&mut **control)?;
        let result = (self.driver)(plans, admitted, &window, &mut **control);
        let run = after_window(result, &mut **control)?;
        validate_group(plans, &run)?;
        let next_stats = accumulate(self.stats, &run)?;
        let mut output = Vec::new(); output.try_reserve_exact(chunks.len()).map_err(|_| ExtractError::AllocationRefused)?;
        for ((chunk, plan), native) in chunks.iter().zip(plans).zip(run.sequences) {
            step(&mut **control)?;
            let masks = native.result.output.mask_node_visit_charge;
            output.push(execution::map_output(chunk, plan, native, self.mask_budget.max_visits_per_item,
                &mut self.remaining, &mut **control)?);
            self.masks = self.masks.checked_add(masks).ok_or(Int8SourceError::InvalidResult)?;
        }
        self.next = end; self.stats = next_stats;
        step(&mut **control)?; Ok(output)
    }
    fn reduce(&mut self, input: ReduceInput<'_, Self::Value>) -> Result<Self::Value, Self::Error> {
        execution::reduce(input, &mut **self.control.borrow_mut())
    }
}
fn task_error(error: Int8SourceMapError) -> Int8SourceError {
    match error {
        Int8SourceMapError::Source(error) => error,
        Int8SourceMapError::Allocation => ExtractError::AllocationRefused.into(),
        Int8SourceMapError::WorkLimit => ExtractError::OutputBudgetExceeded.into(),
        _ => Int8SourceError::InvalidResult,
    }
}
fn validate_group(plans: &[PreparedInt8BatchExtraction], run: &Int8ExtractCohortRun) -> Result<(), Int8SourceError> {
    if plans.is_empty() || run.schema_version != 1 || run.execution != INT8_EXTRACT_COHORT_EXECUTION
        || run.sequences.len() != plans.len() { return Err(Int8SourceError::InvalidResult); }
    let mut planned = Int8Work::default();
    let mut actual = Int8Work::default();
    let mut longest = 0_u64;
    for (plan, row) in plans.iter().zip(&run.sequences) {
        if plan.plan.selected_rows().is_none() { return Err(Int8SourceError::InvalidResult); }
        planned = add_work(planned, plan.planned_work()).ok_or(Int8SourceError::InvalidResult)?;
        actual = add_work(actual, row.model_work).ok_or(Int8SourceError::InvalidResult)?;
        longest = longest.max(row.model_work.forward_positions);
    }
    if run.planned_work != planned || run.model_work != actual || run.group_steps != longest {
        return Err(Int8SourceError::InvalidResult);
    }
    Ok(())
}
fn accumulate(previous: Int8ExtractionMapCohortStats, run: &Int8ExtractCohortRun)
    -> Result<Int8ExtractionMapCohortStats, Int8SourceError> {
    let add = |a: u64, b: u64| a.checked_add(b).ok_or(Int8SourceError::InvalidResult);
    Ok(Int8ExtractionMapCohortStats { cohorts: add(previous.cohorts, 1)?,
        chunks: add(previous.chunks, run.sequences.len() as u64)?,
        group_steps: add(previous.group_steps, run.group_steps)?,
        planned_work: add_work(previous.planned_work, run.planned_work).ok_or(Int8SourceError::InvalidResult)?,
        model_work: add_work(previous.model_work, run.model_work).ok_or(Int8SourceError::InvalidResult)? })
}
fn cohort_binding<C: DecodeStepControl>(run: &Int8ExtractionMapCohortRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8SourceMapError> {
    let mut writer = PrivateDigest::new(b"fnlp-int8-extraction-map-cohort-result-v1", cap, control)?;
    writer.hash.update(run.document.request_binding); writer.hash.update([0]);
    writer.hash.update(run.document.result_binding); writer.hash.update([0]);
    writer.value(run)?;
    writer.finish()
}

#[cfg(test)] pub(crate) mod tests;
