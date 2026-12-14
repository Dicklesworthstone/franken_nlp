//! Ordered source documents through one native cohort per bounded window.
//! Each row retains its source language, task finalizer and original budget.
use super::*;
use std::sync::Arc;
#[cfg(any(feature = "asupersync-runtime", test))]
use std::sync::Mutex;
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int4::projection::Int4ProjectionExecutor;
use crate::{batch::grouped::{GroupedBatchProcessor, GroupedOutput, GroupedRequest, GroupedRow},
    native_engine::{int4::PackedInt4Kernel,
        constrained_int4::cohort::{Int4JsonCohortBudget, required_workspace_bytes},
        strict_int4::{Int4MemoryBudget, Int4ModelWeights, cohort::Int4CohortEngine, prefill::Int4PrefillLimits}},
    tasks::{extract::grouped_int4::cohort::Int4ExtractCohortBudget,
        source_planning::grouped_int4::cohort::{self as source_group,
            Int4SourceCohortRequest, INT4_SOURCE_COHORT_EXECUTION, INT4_SOURCE_PACKED_COHORT_EXECUTION,
            INT4_SOURCE_SELECTED_COHORT_EXECUTION, INT4_SOURCE_SELECTED_PACKED_COHORT_EXECUTION}}};

/// A prepared source task sealed to the actual processor that admitted it.
/// Wire records cannot replace its prompt, source, finalizer or model identity.
pub struct PreparedInt4CohortSource { prepared: PreparedInt4SourceTask, seal: Arc<()> }
impl PreparedInt4CohortSource {
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.prepared.execution_identity() }
    pub fn planned_work(&self) -> Int4Work { self.prepared.planned_work() }
}

pub struct NativeInt4SourceCohortBatch<'p, 'w, 'v, A: Int4SourceBatchAdmission> {
    compiler: Int4SourceBatchPlanner<'p>,
    weights: &'w Int4ModelWeights,
    vocabulary: &'v ExtractionVocabulary,
    admission: A,
    work: Int4SourceBatchLimits,
    limits: Int4SourceCohortBatchLimits,
    kernel: PackedInt4Kernel,
    prefill: Option<Int4PrefillLimits>,
    #[cfg(any(feature = "asupersync-runtime", test))]
    projection: Mutex<Option<&'w mut (dyn Int4ProjectionExecutor + 'w)>>,
    seal: Arc<()>,
    account: Account,
    last_context: Option<BatchRequestContext>,
    failed: bool,
    statistics: Int4SourceCohortBatchStats,
}
impl<'p, 'w, 'v, A: Int4SourceBatchAdmission> NativeInt4SourceCohortBatch<'p, 'w, 'v, A> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(compiler: Int4SourceBatchPlanner<'p>, weights: &'w Int4ModelWeights,
        vocabulary: &'v ExtractionVocabulary, admission: A, work: Int4SourceBatchLimits,
        limits: Int4SourceCohortBatchLimits, kernel: PackedInt4Kernel) -> Result<Self, BatchFault> {
        compiler.require_byte_encoding()?;
        Self::new_with_document_encoding(compiler, weights, vocabulary, admission, work, limits, kernel)
    }
    /// Explicit policy-aware preparation with one charged encoder workspace,
    /// independent of the retained window and lookahead preparation storage.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_document_encoding(compiler: Int4SourceBatchPlanner<'p>, weights: &'w Int4ModelWeights,
        vocabulary: &'v ExtractionVocabulary, admission: A, work: Int4SourceBatchLimits,
        limits: Int4SourceCohortBatchLimits, kernel: PackedInt4Kernel) -> Result<Self, BatchFault> {
        work.validate()?; limits.validate(compiler.group_width())?;
        constrained_int4::check_model(compiler.base_execution_identity(), weights.identity())
            .map_err(|_| BatchCode::Admission)?;
        if compiler.group_width() != weights.group_width() { return Err(BatchCode::Admission.into()); }
        Ok(Self { compiler, weights, vocabulary, admission, work, limits, kernel, prefill: None, seal: Arc::new(()),
            #[cfg(any(feature = "asupersync-runtime", test))]
            projection: Mutex::new(None),
            account: Account::default(), last_context: None, failed: false,
            statistics: Int4SourceCohortBatchStats::default() })
    }
    /// Pack only prompt positions and already sampled feedback under one
    /// explicit total-token cap. The validated extra scratch must be reserved
    /// separately from the ordinary cohort and decoder memory requirements.
    #[allow(clippy::too_many_arguments)]
    pub fn new_packed(compiler: Int4SourceBatchPlanner<'p>, weights: &'w Int4ModelWeights,
        vocabulary: &'v ExtractionVocabulary, admission: A, work: Int4SourceBatchLimits,
        limits: Int4SourceCohortBatchLimits, kernel: PackedInt4Kernel, prefill: Int4PrefillLimits)
        -> Result<Self, BatchFault> {
        compiler.require_byte_encoding()?;
        Self::new_packed_with_document_encoding(compiler, weights, vocabulary, admission, work, limits, kernel, prefill)
    }
    /// Both optional workspaces remain charged once per stream. Record policy
    /// and every native/mask ledger remain unchanged at flush boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn new_packed_with_document_encoding(compiler: Int4SourceBatchPlanner<'p>, weights: &'w Int4ModelWeights,
        vocabulary: &'v ExtractionVocabulary, admission: A, work: Int4SourceBatchLimits,
        limits: Int4SourceCohortBatchLimits, kernel: PackedInt4Kernel, prefill: Int4PrefillLimits)
        -> Result<Self, BatchFault> {
        prefill.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let mut processor = Self::new_with_document_encoding(compiler, weights, vocabulary, admission, work, limits, kernel)?;
        processor.prefill = Some(prefill);
        Ok(processor)
    }
    /// One host-owned team spans every source task, ragged window and flush.
    /// Admit its larger document/prompt capacity before accepting input.
    /// The complete stream's existing native and mask debits stay in place.
    #[cfg(any(feature = "asupersync-runtime", test))]
    pub(crate) fn with_projection_executor(mut self,
        executor: &'w mut (dyn Int4ProjectionExecutor + 'w)) -> Result<Self, BatchFault> {
        let slot = self.projection.get_mut().map_err(|_| BatchCode::InvalidExecution)?;
        if slot.is_some() || self.failed || self.last_context.is_some()
            || self.account != Account::default() || self.statistics != Int4SourceCohortBatchStats::default() {
            return Err(BatchCode::InvalidExecution.into());
        }
        let rows = self.limits.max_documents.max(self.prefill.map_or(1, |limits| limits.max_batch_rows));
        if executor.model_identity() != self.weights.identity() || executor.kernel_kind() != self.kernel.kind()
            || executor.max_batch_rows() < rows {
            return Err(BatchCode::Admission.into());
        }
        *slot = Some(executor);
        Ok(self)
    }
    pub fn reserved_model_work(&self) -> Int4Work { self.account.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.account.masks }
    pub fn is_poisoned(&self) -> bool { self.failed }
    pub fn cohort_stats(&self) -> Int4SourceCohortBatchStats { self.statistics }

    fn execute<C: DecodeStepControl>(&mut self, requests: Vec<GroupedRequest<PreparedInt4CohortSource>>,
        control: &mut C) -> Result<GroupedOutput<Int4SourceTaskRun, Vec<A::Guard>>, BatchFault> {
        validate_contexts(&requests, self.last_context, self.limits.max_documents)?;
        checkpoint(control).map_err(|error| error.fault)?;
        // Result storage drops before these guards on every failure path;
        // successful delivery retains the whole guard set through final flush.
        let mut guards = reserve(requests.len())?;
        let mut identities = reserve(requests.len())?;
        let mut contexts = reserve(requests.len())?;
        let mut work = Int4Work::default(); let mut tokens = 0_u64;
        for request in &requests {
            if !Arc::ptr_eq(&request.prepared.seal, &self.seal) { return Err(BatchCode::Admission.into()); }
            let prepared = &request.prepared.prepared;
            self.compiler.check_projection(prepared)?;
            let (context, kv) = price_plan(prepared, self.limits).map_err(|error| error.fault)?;
            let row = prepared.planned_work();
            work = work.checked_add(row).map_err(native_error)?;
            tokens = tokens.checked_add(u64::from(prepared.task_budget().max_output_tokens))
                .ok_or(BatchCode::Admission)?;
            let (identity, guard) = self.admission.admit(Int4SourceAdmission {
                identity: prepared.execution_identity(), model_work: row,
                mask_node_visits: self.work.masks.max_visits_per_item, mask_limits: self.work.masks.per_mask,
                kv_reservation_bytes: kv, max_result_bytes: prepared.max_result_bytes(),
            }).map_err(|error| error.fault)?;
            guards.push(guard);
            prepared.verify_identity(&identity).map_err(|_| BatchCode::Admission)?;
            identities.push(identity); contexts.push(context);
        }
        let required = Int4MemoryRequirement::for_cohort(&contexts, self.compiler.group_width()).map_err(native_error)?;
        if !memory_fits(required, self.limits.native_memory) { return Err(BatchCode::Admission.into()); }
        let workspace = required_workspace_bytes(requests.len(), tokens, self.limits.max_result_bytes)
            .map_err(|_| BatchCode::Admission)?;
        if workspace > self.limits.max_workspace_bytes { return Err(BatchCode::Admission.into()); }
        let mask_visits = self.work.masks.max_visits_per_item.checked_mul(requests.len() as u64)
            .filter(|&count| count <= self.work.masks.max_visits_per_run).ok_or(BatchCode::WorkLimit)?;
        let mut rows = reserve(requests.len())?;
        for ((request, identity), &context) in requests.iter().zip(&identities).zip(&contexts) {
            let prepared = &request.prepared.prepared;
            let row = Int4SourceCohortRequest { prepared, admitted_identity: identity,
                budget: row_budget(prepared, context, self.work.masks)? };
            source_group::preflight(&row, self.vocabulary).map_err(|error| execution_failure(error).fault)?;
            rows.push(row);
        }
        checkpoint(control).map_err(|error| error.fault)?;
        let mut engine = Int4CohortEngine::new(self.weights, &contexts, self.limits.native_memory)
            .map_err(native_error)?.with_kernel(self.kernel);
        #[cfg(any(feature = "asupersync-runtime", test))]
        if let Some(executor) = self.projection.get_mut().map_err(|_| BatchCode::InvalidExecution)? {
            engine = engine.with_projection_executor(&mut **executor).map_err(native_error)?;
        }
        let budget = Int4ExtractCohortBudget {
            decode: Int4JsonCohortBudget { native: Int4RunBudget::exact(work), max_kv_bytes: required.kv_bytes,
                max_mask_node_visits: mask_visits, max_result_bytes: self.limits.max_result_bytes },
            max_result_bytes: self.limits.max_result_bytes,
        };
        let raw = match self.prefill {
            Some(prefill) => source_group::execute_packed(&mut engine, &rows, self.vocabulary, budget,
                prefill, control),
            None => source_group::execute(&mut engine, &rows, self.vocabulary, budget, control),
        };
        let execution = match (self.compiler.selected_rows().is_some(), self.prefill.is_some()) {
            (false, false) => INT4_SOURCE_COHORT_EXECUTION,
            (false, true) => INT4_SOURCE_PACKED_COHORT_EXECUTION,
            (true, false) => INT4_SOURCE_SELECTED_COHORT_EXECUTION,
            (true, true) => INT4_SOURCE_SELECTED_PACKED_COHORT_EXECUTION,
        };
        let raw = raw.map_err(|error| execution_failure(error).fault)?;
        engine.check_idle().map_err(native_error)?; drop(engine);
        if raw.schema_version != 1 || raw.execution != execution
            || raw.sequences.len() != requests.len() || raw.planned_work != work {
            return Err(BatchCode::InvalidExecution.into());
        }
        for (request, result) in requests.iter().zip(&raw.sequences) {
            if !valid_result(&request.prepared.prepared, result, self.work.masks.max_visits_per_item) {
                return Err(BatchCode::InvalidExecution.into());
            }
        }
        checkpoint(control).map_err(|error| error.fault)?;
        let statistics = add_statistics(self.statistics, requests.len(), raw.group_steps,
            raw.projection_groups, raw.planned_work, raw.model_work)?;
        let mut output = reserve(requests.len())?;
        for (request, value) in requests.iter().zip(raw.sequences) {
            output.push(GroupedRow { request_seq: request.context.request_seq, result: Ok(value) });
        }
        self.last_context = requests.last().map(|request| request.context);
        self.statistics = statistics;
        Ok(GroupedOutput::new(output, guards))
    }
}
impl<A: Int4SourceBatchAdmission> GroupedBatchProcessor for NativeInt4SourceCohortBatch<'_, '_, '_, A> {
    type Args = SourceBatchArgs;
    type Prepared = PreparedInt4CohortSource;
    type Output = Int4SourceTaskRun;
    type Guard = Vec<A::Guard>;
    fn max_group_size(&self) -> usize { self.limits.max_documents }
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        if self.failed { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        self.failed = true;
        let result = prepare_document(&self.compiler, document, self.vocabulary, self.limits,
            self.work, &mut self.account, control)
            .map(|prepared| PreparedInt4CohortSource { prepared, seal: Arc::clone(&self.seal) });
        if !result.as_ref().is_err_and(|error| error.stop) { self.failed = false; }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> Result<BatchWork, BatchItemFailure> {
        if self.failed || !Arc::ptr_eq(&prepared.seal, &self.seal) {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let work = prepared.planned_work();
        Ok(BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits })
    }
    fn execute_group<C: DecodeStepControl>(&mut self, requests: Vec<GroupedRequest<Self::Prepared>>, control: &mut C)
        -> Result<GroupedOutput<Self::Output, Self::Guard>, BatchFault> {
        if self.failed { return Err(BatchCode::InvalidExecution.into()); }
        self.failed = true;
        let result = self.execute(requests, control);
        if result.is_ok() { self.failed = false; }
        result
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Account { work: Int4Work, masks: u64 }
impl Account {
    fn reserve(&mut self, work: Int4Work, limits: Int4SourceBatchLimits) -> Result<(), BatchItemFailure> {
        let total = self.work.checked_add(work).ok().filter(|&value| fits(value, limits.max_model_work))
            .ok_or_else(|| BatchItemFailure::reject(BatchCode::WorkLimit))?;
        let masks = self.masks.checked_add(limits.masks.max_visits_per_item)
            .filter(|&value| value <= limits.masks.max_visits_per_run)
            .ok_or_else(|| BatchItemFailure::reject(BatchCode::WorkLimit))?;
        self.work = total; self.masks = masks; Ok(())
    }
}
#[allow(clippy::too_many_arguments)]
fn prepare_document<C: DecodeStepControl>(compiler: &Int4SourceBatchPlanner<'_>,
    document: BatchDocument<SourceBatchArgs>, vocabulary: &ExtractionVocabulary,
    limits: Int4SourceCohortBatchLimits, work: Int4SourceBatchLimits,
    account: &mut Account, control: &mut C) -> Result<PreparedInt4SourceTask, BatchItemFailure> {
    let prepared = compiler.prepare_with_control(document, control)?;
    let (context, _) = price_plan(&prepared, limits)?;
    let budget = row_budget(&prepared, context, work.masks).map_err(BatchItemFailure::reject)?;
    source_group::preflight(&Int4SourceCohortRequest { prepared: &prepared,
        admitted_identity: prepared.execution_identity(), budget }, vocabulary).map_err(execution_failure)?;
    account.reserve(prepared.planned_work(), work)?;
    checkpoint(control)?;
    Ok(prepared)
}
fn price_plan(prepared: &PreparedInt4SourceTask, limits: Int4SourceCohortBatchLimits)
    -> Result<(usize, u64), BatchItemFailure> {
    let context = usize::try_from(prepared.planned_work().forward_positions)
        .map_err(|_| BatchItemFailure::reject(BatchCode::Admission))?;
    if context == 0 || context > limits.context_limit { return Err(BatchItemFailure::reject(BatchCode::Admission)); }
    let required = Int4MemoryRequirement::for_context(context, prepared.group_width())
        .map_err(|_| BatchItemFailure::reject(BatchCode::Admission))?;
    if required.kv_bytes > prepared.max_kv_bytes() || required.kv_bytes > limits.native_memory.max_kv_bytes {
        return Err(BatchItemFailure::reject(BatchCode::Admission));
    }
    if prepared.max_result_bytes() == 0 || prepared.max_result_bytes() > limits.max_item_result_bytes {
        return Err(BatchItemFailure::reject(BatchCode::OutputLineLimit));
    }
    Ok((context, required.kv_bytes))
}
fn row_budget(prepared: &PreparedInt4SourceTask, context: usize, masks: SourceMaskBudget)
    -> Result<Int4JsonBudget, BatchFault> {
    let work = prepared.planned_work();
    Ok(Int4JsonBudget { native: Int4RunBudget::exact(work), json: JsonWorkBudget {
        max_forward_positions: work.forward_positions, max_projected_logits: work.projected_logits,
        max_kv_bytes: (context as u64).checked_mul(KV_BYTES_PER_TOKEN as u64).ok_or(BatchCode::Admission)?,
        max_total_mask_node_visits: masks.max_visits_per_item, mask_limits: masks.per_mask,
    } })
}
fn memory_fits(required: Int4MemoryRequirement, budget: Int4MemoryBudget) -> bool {
    required.kv_bytes <= budget.max_kv_bytes && required.rope_bytes <= budget.max_rope_bytes
        && required.scratch_payload_bound <= budget.max_scratch_payload_bytes
}
fn validate_contexts<T>(requests: &[GroupedRequest<T>], previous: Option<BatchRequestContext>, maximum: usize)
    -> Result<(), BatchFault> {
    if requests.is_empty() || requests.len() > maximum { return Err(BatchCode::InvalidExecution.into()); }
    let epoch = requests[0].context.epoch; let mut previous = previous;
    for request in requests {
        let context = request.context;
        if context.epoch == 0 || context.epoch != epoch || context.request_seq == 0 || context.input_line == 0
            || previous.is_some_and(|last| context.epoch < last.epoch || context.request_seq <= last.request_seq
                || context.input_line <= last.input_line || context.byte_offset <= last.byte_offset) {
            return Err(BatchCode::InvalidExecution.into());
        }
        previous = Some(context);
    }
    Ok(())
}
fn add_statistics(previous: Int4SourceCohortBatchStats, documents: usize, steps: u64, projections: u64,
    planned: Int4Work, actual: Int4Work) -> Result<Int4SourceCohortBatchStats, BatchFault> {
    let add = |a: u64, b: u64| a.checked_add(b).ok_or(BatchCode::SequenceOverflow);
    Ok(Int4SourceCohortBatchStats { cohorts: add(previous.cohorts, 1)?,
        documents: add(previous.documents, documents as u64)?, group_steps: add(previous.group_steps, steps)?,
        projection_groups: add(previous.projection_groups, projections)?,
        planned_work: previous.planned_work.checked_add(planned).map_err(native_error)?,
        model_work: previous.model_work.checked_add(actual).map_err(native_error)? })
}
fn native_error(error: StrictInt4Error) -> BatchFault {
    match error {
        StrictInt4Error::Cancelled(cause) => BatchFault::cancelled(cause),
        StrictInt4Error::Allocation => BatchCode::Allocation.into(),
        StrictInt4Error::Context | StrictInt4Error::Memory => BatchCode::Admission.into(),
        StrictInt4Error::Work => BatchCode::WorkLimit.into(),
        _ => BatchCode::InvalidExecution.into(),
    }
}
fn reserve<T>(count: usize) -> Result<Vec<T>, BatchFault> {
    let mut values = Vec::new(); values.try_reserve_exact(count).map_err(|_| BatchCode::Allocation)?; Ok(values)
}

#[cfg(test)] mod tests;
