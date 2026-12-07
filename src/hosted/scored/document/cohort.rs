//! Complete classification chunks share native layers without changing labels,
//! score spaces, original-source aggregation or the task's work authority.
use super::*;
use crate::{
    native_engine::{portable_int8::batch::MAX_BATCH_ROWS,
        strict_int8::scoring::cohort::required_task_workspace_bytes},
    tasks::classify::quantized::long::{
        Int8ClassificationMapCohortBudget, Int8ClassificationMapCohortRun,
    },
};

const COHORT_WRAPPER_BYTES: u64 = 4096;

/// Complete retained ownership plus one simultaneous native chunk window.
/// `memory.input_bytes` already includes the additional task workspace.
/// Immutable weights and persistent workers are separate process charges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8ClassificationMapCohortMemoryRequirement {
    pub memory: Int8ClassificationMapMemoryRequirement,
    pub max_heads: usize,
    pub task_workspace_bytes: u64,
    pub max_cohort_output_bytes: u64,
}
impl Int8ClassificationMapCohortMemoryRequirement {
    pub fn with_input_encoding(mut self, encoding: &UntrustedEncoding) -> Result<Self, HostedError> {
        self.memory = self.memory.with_input_encoding(encoding)?;
        Ok(self)
    }
}

impl Int8ClassificationMapHostConfig {
    /// Price the largest valid independent-label head set before private IO.
    /// More than 64 actual heads is an error, never a truncated label list.
    pub fn cohort_requirements(self, task: TaskBudget, cohort_chunks: usize)
        -> Result<Int8ClassificationMapCohortMemoryRequirement, HostedError> {
        self.cohort_requirements_with_max_heads(task,
            self.planning.max_labels.min(MAX_BATCH_ROWS), cohort_chunks)
    }

    /// Bind this bound to the request: one head for exclusive classification,
    /// one independent binary head per label for multilabel classification.
    pub fn cohort_requirements_with_max_heads(self, task: TaskBudget, max_heads: usize,
        cohort_chunks: usize) -> Result<Int8ClassificationMapCohortMemoryRequirement, HostedError> {
        let mut memory = self.requirements(task)?;
        if max_heads == 0 || max_heads > self.planning.max_labels || max_heads > MAX_BATCH_ROWS
            || cohort_chunks == 0 || cohort_chunks > self.mapping.chunks.max_chunks
            || cohort_chunks > MAX_BATCH_ROWS {
            return Err(map_error(Int8ClassificationMapError::Limits));
        }
        if mul(memory.native.kv_bytes, max_heads as u64)? > task.max_kv_bytes {
            return Err(map_error(Int8ClassificationMapError::Admission));
        }
        // Capacity clipping is only a quote. Prepared preflight still checks
        // every requested window and refuses any actual count above 64.
        let heads = max_heads.checked_mul(cohort_chunks)
            .ok_or_else(|| map_error(Int8ClassificationMapError::Limits))?.min(MAX_BATCH_ROWS);
        let contexts = [self.native.context_tokens; MAX_BATCH_ROWS];
        memory.native = Int8MemoryRequirement::for_cohort(&contexts[..heads]).map_err(HostedError::Native)?;
        memory.workspace_bytes = sum(&[memory.native.rope_bytes, memory.native.scratch_payload_bound,
            self.native.allocator_reserve_bytes])?;
        let complete_task_outputs = mul(task.max_output_bytes, cohort_chunks as u64)?;
        let max_cohort_output_bytes = sum(&[complete_task_outputs, COHORT_WRAPPER_BYTES])?;
        if max_cohort_output_bytes > 64 * 1024 * 1024 {
            return Err(map_error(Int8ClassificationMapError::Limits));
        }
        let task_workspace_bytes = sum(&[
            required_task_workspace_bytes(self.mapping.max_model_work, heads, max_cohort_output_bytes)
                .map_err(|error| map_error(Int8ClassificationMapError::Classification(error.into())))?,
            mul(complete_task_outputs, 8)?,
        ])?;
        let additional_results = mul(max_cohort_output_bytes.checked_sub(task.max_output_bytes)
            .ok_or_else(|| map_error(Int8ClassificationMapError::Limits))?, 8)?;
        memory.input_bytes = sum(&[memory.input_bytes, task_workspace_bytes, additional_results])?;
        memory.max_output_bytes = sum(&[self.mapping.max_result_bytes, COHORT_WRAPPER_BYTES])?;
        memory.output_reservation_bytes = sum(&[mul(memory.max_output_bytes, 8)?, 4096])?;
        sum(&[memory.native.kv_bytes, memory.workspace_bytes, memory.input_bytes, memory.output_reservation_bytes])?;
        Ok(Int8ClassificationMapCohortMemoryRequirement { memory, max_heads: heads,
            task_workspace_bytes, max_cohort_output_bytes })
    }
}

impl NlpEngine {
    /// Execute complete source chunks in explicit finite native cohorts.
    /// Every chunk retains every label and the original exact reducer.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_classify_cohorts(&self, model: &ResidentInt8, request: ClassificationRequest,
        base_identity: ExecutionIdentity, config: Int8ClassificationMapHostConfig,
        cohort_chunks: usize, kernel: Int8Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8ClassificationMapCohortRun>, HostedError> {
        self.map_int8_classify_cohorts_with_encoding(model, request, base_identity, config,
            UntrustedEncoding::ByteFallback, cohort_chunks, kernel, cancellation)
    }

    /// One byte-preserving encoder and one cumulative tokenizer/work ledger
    /// span every chunk, independent label and native window.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_classify_cohorts_with_encoding(&self, model: &ResidentInt8,
        request: ClassificationRequest, base_identity: ExecutionIdentity,
        config: Int8ClassificationMapHostConfig, encoding: UntrustedEncoding,
        cohort_chunks: usize, kernel: Int8Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8ClassificationMapCohortRun>, HostedError> {
        dispatch::preflight(self, config.native.run)?;
        self.check_resident_domain(model)?;
        validate_base_identity(&base_identity)?;
        check_model_identity(model.artifact_identity(), &base_identity)?;
        let required = request_requirements(&request, config, &encoding, cohort_chunks, None)?;
        let memory = required.memory;
        let bytes = owned_input_bytes(&request, &base_identity, config, memory)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
            || Ok(MapInput { request, identity: base_identity, config, encoding }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, memory.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, memory.output_reservation_bytes)?;
        let model = model.clone();
        dispatch::run(self, config.native.run, cancellation, move |control| {
            let input = input;
            let (prepared, admitted) = prepare_map(&input.value, model.artifact_identity(), control)?;
            let budget = cohort_budget(&prepared, required);
            prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                cohort_chunks, budget, control).map_err(map_error)?;
            let kv = kv.commit()?;
            let scratch = scratch.commit()?;
            let result = allocate(output, || {
                let run = prepared.execute_cohorts_with_control(&admitted, &model.inner.loaded.value,
                    kernel, cohort_chunks, budget, control).map_err(map_error)?;
                verify_completed(&prepared, &run, cohort_chunks, control)?;
                Ok(run)
            })?;
            drop(admitted); drop(prepared); drop(input); drop(scratch); drop(kv); drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }

    /// One fixed projection team spans all chunk windows. Its storage is
    /// priced by simultaneous head rows, separately from thread count.
    /// Input, native and output owners survive physical join on every path.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_classify_cohorts_with_threads(&self, model: &ResidentInt8,
        request: ClassificationRequest, base_identity: ExecutionIdentity,
        config: Int8ClassificationMapHostConfig, encoding: UntrustedEncoding,
        cohort_chunks: usize, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ClassificationMapCohortRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.native.run, compute_threads)?;
        self.check_resident_domain(model)?;
        validate_base_identity(&base_identity)?;
        check_model_identity(model.artifact_identity(), &base_identity)?;
        let required = request_requirements(&request, config, &encoding, cohort_chunks, Some(compute_threads))?;
        let memory = required.memory;
        let bytes = owned_input_bytes(&request, &base_identity, config, memory)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
            || Ok(MapInput { request, identity: base_identity, config, encoding }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, memory.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, memory.output_reservation_bytes)?;
        let admission = MapTeamAdmission { input, native: MapNativeClaims {
            kv: Some(kv), scratch: Some(scratch), _kv: None, _scratch: None },
            output: Some(output), _lease: lease };
        dispatch::run_int8_prefill_team(self, config.native.run, cancellation, model.clone(),
            compute_threads, kernel, required.max_heads, admission, move |model, admission, control, team| {
                let (prepared, admitted) = prepare_map(&admission.input.value, model.artifact_identity(), control)?;
                let budget = cohort_budget(&prepared, required);
                prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                    cohort_chunks, budget, control).map_err(map_error)?;
                admission.native.commit()?;
                let result = prepared.execute_cohorts_with_executor_control(&admitted, model, kernel,
                    cohort_chunks, budget, team, control).map_err(map_error)?;
                verify_completed(&prepared, &result, cohort_chunks, control)?;
                drop(admitted); drop(prepared);
                let compute = team.stats().into();
                admission.finish(result, compute)
            })
    }
}

fn request_requirements(request: &ClassificationRequest, config: Int8ClassificationMapHostConfig,
    encoding: &UntrustedEncoding, chunks: usize, width: Option<usize>)
    -> Result<Int8ClassificationMapCohortMemoryRequirement, HostedError> {
    validate_request(request, config)?;
    let heads = if request.mode == ClassificationMode::Exclusive { 1 } else { request.labels.len() };
    scheduled_requirements(config, request.budget, heads, encoding, chunks, width)
}

fn scheduled_requirements(config: Int8ClassificationMapHostConfig, task: TaskBudget, heads: usize,
    encoding: &UntrustedEncoding, chunks: usize, width: Option<usize>)
    -> Result<Int8ClassificationMapCohortMemoryRequirement, HostedError> {
    let required = config.cohort_requirements_with_max_heads(task, heads, chunks)?
        .with_input_encoding(encoding)?;
    if let Some(width) = width {
        let workers = dispatch::int8_prefill_team_workspace_bytes(width, required.max_heads)?;
        let memory = required.memory;
        sum(&[memory.native.kv_bytes, memory.workspace_bytes, memory.input_bytes,
            memory.output_reservation_bytes, workers])?;
    }
    Ok(required)
}

fn cohort_budget(prepared: &PreparedInt8ClassificationMap<'_>, required: Int8ClassificationMapCohortMemoryRequirement)
    -> Int8ClassificationMapCohortBudget {
    Int8ClassificationMapCohortBudget { native: Int8RunBudget::exact(prepared.planned_work()),
        memory: memory_budget(required.memory.native),
        max_task_workspace_bytes: required.task_workspace_bytes,
        max_output_bytes: required.max_cohort_output_bytes }
}

fn verify_completed(prepared: &PreparedInt8ClassificationMap<'_>, run: &Int8ClassificationMapCohortRun,
    chunks: usize, control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    prepared.preflight_metadata().verify_completed_cohorts_with_control(run, chunks, control).map_err(map_error)?;
    checkpoint(control)
}

#[cfg(test)]
mod tests;
