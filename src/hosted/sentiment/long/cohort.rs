//! One owned invocation and fixed optional team for complete sentiment maps.
use super::*;
use crate::tasks::sentiment::quantized::long::{
    Int8SentimentMapCohortBudget, Int8SentimentMapCohortRun,
};
pub use crate::tasks::sentiment::quantized::long::memory::Int8SentimentMapCohortMemoryRequirement;

impl Int8SentimentMapHostConfig {
    /// Pure pre-input quote for any supported axis selection. The planner's
    /// exact input encoding is added once through the returned quote.
    pub fn cohort_requirements(&self, task: TaskBudget, cohort_chunks: usize)
        -> Result<Int8SentimentMapCohortMemoryRequirement, HostedError> {
        self.cohort_requirements_with_max_heads(task, 4, cohort_chunks)
    }

    /// All axes of every chunk remain independent model heads. This host
    /// delegates to the same pure memory contract used before CLI input IO.
    pub fn cohort_requirements_with_max_heads(&self, task: TaskBudget, max_heads: usize,
        cohort_chunks: usize) -> Result<Int8SentimentMapCohortMemoryRequirement, HostedError> {
        self.native.run.validate()?;
        Int8SentimentMapMemoryLimits {
            context_tokens: self.native.context_tokens,
            preparation_reserve_bytes: self.preparation_reserve_bytes,
            allocator_reserve_bytes: self.native.allocator_reserve_bytes,
            max_axes: max_heads,
        }.cohort_requirements(task, self.planning, self.mapping, cohort_chunks)
            .map_err(HostedError::SentimentMap)
    }
}

impl NlpEngine {
    /// Group complete source chunks using the supplied planner's exact score
    /// space and byte-preserving input policy. The original scalar-weighted
    /// aggregate retains all chunks and is never a full-context posterior.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_sentiment_cohorts(&self, model: &ResidentInt8,
        request: SentimentRequest, planner: Arc<SentimentPlanner>,
        config: Int8SentimentMapHostConfig, cohort_chunks: usize, kernel: Int8Kernel,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SentimentMapCohortRun>, HostedError> {
        dispatch::preflight(self, config.native.run)?;
        self.check_resident_domain(model)?;
        validate_input(&request, &planner, &config, model.artifact_identity())?;
        let required = scheduled_requirements(&config, request.budget, request.axes.len(),
            planner.document_encoding(), cohort_chunks, None)?;
        let memory = required.memory;
        let input_bytes = owned_input_bytes(&request, &config, memory)?;
        let native = config.native;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, input_bytes)?,
            || Ok(MapInput { request, planner, config }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, memory.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, memory.output_reservation_bytes)?;
        let model = model.clone();
        dispatch::run(self, native.run, cancellation, move |control| {
            let input = input;
            let (prepared, admitted) = prepare_map(&input.value, model.artifact_identity(), control)?;
            let budget = cohort_budget(&prepared, required);
            prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                cohort_chunks, budget, control).map_err(HostedError::SentimentMap)?;
            let kv = kv.commit()?;
            let scratch = scratch.commit()?;
            let result = allocate(output, || {
                let run = prepared.execute_cohorts_with_control(&admitted, &model.inner.loaded.value,
                    kernel, cohort_chunks, budget, control).map_err(HostedError::SentimentMap)?;
                verify_completed(&prepared, &run, cohort_chunks, control)?;
                Ok(run)
            })?;
            drop(admitted); drop(prepared); drop(input); drop(scratch); drop(kv); drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }

    /// One fixed team owns all source windows and independent axes. The
    /// dispatcher retains the original source/planner and every reservation
    /// until physical join, including errors, cancellation and unwinding.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_sentiment_cohorts_with_threads(&self, model: &ResidentInt8,
        request: SentimentRequest, planner: Arc<SentimentPlanner>,
        config: Int8SentimentMapHostConfig, cohort_chunks: usize, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SentimentMapCohortRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.native.run, compute_threads)?;
        self.check_resident_domain(model)?;
        validate_input(&request, &planner, &config, model.artifact_identity())?;
        let required = scheduled_requirements(&config, request.budget, request.axes.len(),
            planner.document_encoding(), cohort_chunks, Some(compute_threads))?;
        let memory = required.memory;
        let input_bytes = owned_input_bytes(&request, &config, memory)?;
        let native = config.native;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, input_bytes)?,
            || Ok(MapInput { request, planner, config }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, memory.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, memory.output_reservation_bytes)?;
        let admission = MapTeamAdmission { input, native: MapNativeClaims {
            kv: Some(kv), scratch: Some(scratch), _kv: None, _scratch: None },
            output: Some(output), _lease: lease };
        dispatch::run_int8_prefill_team(self, native.run, cancellation, model.clone(),
            compute_threads, kernel, required.max_heads, admission, move |model, admission, control, team| {
                let (prepared, admitted) = prepare_map(&admission.input.value, model.artifact_identity(), control)?;
                let budget = cohort_budget(&prepared, required);
                prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                    cohort_chunks, budget, control).map_err(HostedError::SentimentMap)?;
                admission.native.commit()?;
                let result = prepared.execute_cohorts_with_executor_control(&admitted, model, kernel,
                    cohort_chunks, budget, team, control).map_err(HostedError::SentimentMap)?;
                verify_completed(&prepared, &result, cohort_chunks, control)?;
                drop(admitted); drop(prepared);
                let compute = team.stats().into();
                admission.finish(result, compute)
            })
    }
}

fn scheduled_requirements(config: &Int8SentimentMapHostConfig, task: TaskBudget, axes: usize,
    encoding: &UntrustedEncoding, chunks: usize, width: Option<usize>)
    -> Result<Int8SentimentMapCohortMemoryRequirement, HostedError> {
    let required = config.cohort_requirements_with_max_heads(task, axes, chunks)?
        .with_input_encoding(encoding).map_err(HostedError::SentimentMap)?;
    if let Some(width) = width {
        let workers = dispatch::int8_prefill_team_workspace_bytes(width, required.max_heads)?;
        let memory = required.memory;
        sum(&[memory.native.kv_bytes, memory.workspace_bytes, memory.input_bytes,
            memory.output_reservation_bytes, workers])?;
    }
    Ok(required)
}

fn cohort_budget(prepared: &PreparedInt8SentimentMap<'_>, required: Int8SentimentMapCohortMemoryRequirement)
    -> Int8SentimentMapCohortBudget {
    Int8SentimentMapCohortBudget { native: Int8RunBudget::exact(prepared.planned_work()),
        memory: memory_budget(required.memory.native),
        max_task_workspace_bytes: required.task_workspace_bytes,
        max_output_bytes: required.max_cohort_output_bytes }
}

fn verify_completed(prepared: &PreparedInt8SentimentMap<'_>, run: &Int8SentimentMapCohortRun,
    chunks: usize, control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    // The sealed core verifier knows exact projection counts for every score
    // space; selected-row modes must never be divided by vocabulary size.
    prepared.preflight_metadata().verify_completed_cohorts_with_control(run, chunks, control)
        .map_err(HostedError::SentimentMap)?;
    checkpoint(control)
}

#[cfg(test)]
mod tests;
