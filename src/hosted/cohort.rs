//! Owned resource admission and physical drain for cross-document INT8 chat.
use super::*;
use crate::{native_engine::{portable_int8::batch::MAX_BATCH_ROWS, strict_int8::{Int8Work, prefill::Int8PrefillLimits},
    generation::quantized::cohort::Int8CohortBudget},
    tasks::chat::quantized::cohort::{self as task, Int8ChatCohortRequest, Int8ChatCohortBudget, Int8ChatCohortResult}};
use crate::native_engine::{simd::Int8Kernel, strict_int8::cohort::Int8CohortEngine};

#[derive(Clone, Copy, Debug)]
pub struct ChatCohortLimits {
    /// context_tokens is a PER-ROW ceiling. Fixed cohorts derive each capacity;
    /// refilling epochs reserve the maximum planned context in each live slot.
    pub native: NativeLimits,
    /// Aggregate simultaneous sampler workspaces, not one row's allowance.
    pub max_sampler_bytes: u64,
    /// Entire transferred plans/tokenizer graphs and cohort bookkeeping.
    pub preparation_reserve_bytes: u64,
    /// Complete retained canonical cohort output, including metadata.
    pub max_result_bytes: u64,
}
struct Input {
    prepared: Vec<PreparedInt8Chat>, contexts: Vec<usize>, work: Int8Work,
    sampler_bytes: u64, output_tokens: u64,
}

#[derive(Clone, Copy)]
enum Schedule { Fixed(Option<Int8PrefillLimits>), Refilling(Int8PrefillLimits) }
impl Schedule {
    fn prefill(self) -> Option<Int8PrefillLimits> {
        match self { Self::Fixed(prefill) => prefill, Self::Refilling(prefill) => Some(prefill) }
    }
}

/// This owner remains outside the scoped work callback. Plan storage, native
/// charges and pending output survive every error/unwind until all children
/// physically join; successful output keeps its own charge through delivery.
struct TeamAdmission<T> {
    input: Charged<T>, kv: Option<Pending>, scratch: Option<Pending>, output: Option<Pending>,
    _kv: Option<CommittedMemory>, _scratch: Option<CommittedMemory>, _lease: EngineLease,
}
impl<T> TeamAdmission<T> {
    fn commit_native(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take().ok_or(HostedError::Limits("INT8 cohort KV admission consumed"))?.commit()?);
        self._scratch = Some(self.scratch.take().ok_or(HostedError::Limits("INT8 cohort scratch admission consumed"))?.commit()?);
        Ok(())
    }
    fn finish<R>(&mut self, result: R) -> Result<HostedOutput<R>, HostedError> {
        let output = self.output.take().ok_or(HostedError::Limits("INT8 cohort output admission consumed"))?;
        match output.commit() {
            Ok(memory) => Ok(GuardedOutput::new(result, memory)),
            Err(error) => { drop(result); Err(error) }
        }
    }
}

impl NlpEngine {
    /// Execute a bounded set of prepared chat/generate requests together on the
    /// existing single blocking coordinator. All rows use one resident binding,
    /// one native scope and one deadline/checkpoint budget. No extra worker team,
    /// hidden retry, catalog activation, or numerical/performance award.
    ///
    /// Returns input-order results only after EVERY task validates and the
    /// physical invocation drains. The real output reservation remains owned
    /// by the returned guard through serialization, delivery and flush.
    pub fn execute_int8_chat_cohort(&self, model: &ResidentInt8, prepared: Vec<PreparedInt8Chat>,
        first_request_seq: u64, limits: ChatCohortLimits, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8ChatCohortResult>, HostedError> {
        self.run_int8_chat_cohort(model, prepared, first_request_seq, limits, None, cancellation)
    }

    /// Combine cross-document batching with fair layer-major prompt morsels.
    /// max_batch_rows is the TOTAL number of prompt/decode token rows per pack,
    /// not a multiplier per document. Additional scratch is separately priced
    /// and retained through physical drain. Ordinary cohort defaults are intact.
    pub fn execute_int8_chat_cohort_packed(&self, model: &ResidentInt8, prepared: Vec<PreparedInt8Chat>,
        first_request_seq: u64, limits: ChatCohortLimits, prefill: Int8PrefillLimits,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8ChatCohortResult>, HostedError> {
        self.run_int8_chat_cohort(model, prepared, first_request_seq, limits, Some(prefill), cancellation)
    }

    /// Combine cross-document decoder batching with one fixed output-row team.
    /// Every row keeps its own causal KV and addressed sampler. Full f32 heads
    /// reuse one sequence's worker stripes at a time, avoiding M*V child buffers.
    /// The complete cohort returns only after every row validates and workers join.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_chat_cohort_with_threads(&self, model: &ResidentInt8, prepared: Vec<PreparedInt8Chat>,
        first_request_seq: u64, limits: ChatCohortLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ChatCohortResult>, HostedError> {
        self.run_int8_chat_cohort_team(model, prepared, first_request_seq, limits, None,
            Schedule::Fixed(None), kernel, compute_threads, cancellation)
    }

    /// Keep the same team through bounded ragged prompt packs and cohort decode.
    /// Worker activation capacity is max(resident sequences, prompt-pack rows),
    /// while coordinator packed scratch remains an additional reservation.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_chat_cohort_packed_with_threads(&self, model: &ResidentInt8,
        prepared: Vec<PreparedInt8Chat>, first_request_seq: u64, limits: ChatCohortLimits,
        prefill: Int8PrefillLimits, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt8TeamResult<Int8ChatCohortResult>, HostedError> {
        self.run_int8_chat_cohort_team(model, prepared, first_request_seq, limits, None,
            Schedule::Fixed(Some(prefill)), kernel, compute_threads, cancellation)
    }

    fn run_int8_chat_cohort(&self, model: &ResidentInt8, prepared: Vec<PreparedInt8Chat>,
        first_request_seq: u64, limits: ChatCohortLimits, prefill: Option<Int8PrefillLimits>,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8ChatCohortResult>, HostedError> {
        dispatch::preflight(self, limits.native.run)?;
        self.check_resident_domain(model)?;
        validate_limits(limits, prepared.len(), first_request_seq)?;
        let extra_scratch = packed_scratch(prefill)?;
        for plan in &prepared { check_model_identity(model.artifact_identity(), plan.execution_identity())?; }
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, limits.preparation_reserve_bytes)?,
            || build_input(prepared, limits))?;
        let required = Int8MemoryRequirement::for_cohort(&input.value.contexts).map_err(HostedError::Native)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?;
        let workspace = Pending::reserve(&lease, MemoryClass::ActivationScratch,
            workspace_bytes(required, input.value.sampler_bytes, limits.native.allocator_reserve_bytes, extra_scratch)?)?;
        let output = output_claim(&lease, limits.max_result_bytes, input.value.output_tokens)?;
        let model = model.clone();
        dispatch::run(self, limits.native.run, cancellation, move |control| {
            // Capture the aggregate, not uncharged disjoint fields. Input and
            // native storage both drain before their owning memory guards.
            let input = input;
            let mut engine = allocate_native(kv, workspace, || model.inner.loaded.value
                .cohort_engine(&input.value.contexts, memory_budget(required)).map_err(HostedError::Model))?;
            let result = execute_prepared(&input.value, &mut engine.value, first_request_seq,
                limits.max_result_bytes, required.kv_bytes, Schedule::Fixed(prefill), control)?;
            drop(engine); drop(input);
            let committed = output.commit()?; drop(lease);
            Ok(GuardedOutput::new(result, committed))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_int8_chat_cohort_team(&self, model: &ResidentInt8, prepared: Vec<PreparedInt8Chat>,
        first_request_seq: u64, limits: ChatCohortLimits, active_sequences: Option<usize>,
        schedule: Schedule, kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ChatCohortResult>, HostedError> {
        dispatch::preflight_int8_team(self, limits.native.run, compute_threads)?;
        self.check_resident_domain(model)?;
        validate_limits(limits, prepared.len(), first_request_seq)?;
        if let Some(active) = active_sequences { refill::validate_slots(active, prepared.len())?; }
        let rows = team_rows(active_sequences.unwrap_or(prepared.len()), schedule.prefill())?;
        let extra = packed_scratch(schedule.prefill())?;
        dispatch::int8_prefill_team_workspace_bytes(compute_threads, rows)?;
        for plan in &prepared { check_model_identity(model.artifact_identity(), plan.execution_identity())?; }
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, limits.preparation_reserve_bytes)?,
            || match active_sequences {
                Some(active) => refill::build_input(prepared, limits, active),
                None => build_input(prepared, limits),
            })?;
        let required = Int8MemoryRequirement::for_cohort(&input.value.contexts).map_err(HostedError::Native)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch,
            workspace_bytes(required, input.value.sampler_bytes, limits.native.allocator_reserve_bytes, extra)?)?;
        let output = output_claim(&lease, limits.max_result_bytes, input.value.output_tokens)?;
        let admission = TeamAdmission { input, kv: Some(kv), scratch: Some(scratch), output: Some(output),
            _kv: None, _scratch: None, _lease: lease };
        dispatch::run_int8_prefill_team(self, limits.native.run, cancellation, model.clone(),
            compute_threads, kernel, rows, admission, move |model, admission, control, team| {
                let mut engine = model.cohort_engine(&admission.input.value.contexts, memory_budget(required))
                    .map_err(HostedError::Model)?.with_kernel(kernel)
                    .with_projection_executor(team).map_err(HostedError::Native)?;
                admission.commit_native()?;
                let result = execute_prepared(&admission.input.value, &mut engine, first_request_seq,
                    limits.max_result_bytes, required.kv_bytes, schedule, control)?;
                drop(engine);
                let compute = team.stats().into();
                Ok(HostedInt8TeamResult::from_guarded(admission.finish(result)?, compute))
            })
    }
}

fn team_rows(resident: usize, prefill: Option<Int8PrefillLimits>) -> Result<usize, HostedError> {
    if resident == 0 || resident > MAX_BATCH_ROWS { return Err(HostedError::Limits("INT8 cohort team capacity")); }
    packed_scratch(prefill)?;
    Ok(resident.max(prefill.map_or(1, |limits| limits.max_batch_rows)))
}

fn execute_prepared(input: &Input, engine: &mut Int8CohortEngine<'_>, first_request_seq: u64,
    max_result_bytes: u64, max_kv_bytes: u64, schedule: Schedule, control: &mut RunControl)
    -> Result<Int8ChatCohortResult, HostedError> {
    let mut requests = Vec::new(); requests.try_reserve_exact(input.prepared.len())
        .map_err(|_| HostedError::Native(StrictInt8Error::Allocation))?;
    for (index, plan) in input.prepared.iter().enumerate() {
        let slot = if matches!(schedule, Schedule::Refilling(_)) { 0 } else { index };
        let context = *input.contexts.get(slot).ok_or(HostedError::Limits("INT8 cohort context binding"))?;
        requests.push(Int8ChatCohortRequest { prepared: plan, admitted_identity: plan.execution_identity(),
            request_seq: first_request_seq + index as u64,
            budget: Int8GenerationBudget { native: Int8RunBudget::exact(plan.planned_work()),
                max_kv_bytes: context as u64 * crate::native_engine::kv::KV_BYTES_PER_TOKEN as u64,
                max_sampler_bytes: plan.native_plan().sampler_bytes() } });
    }
    let budget = Int8ChatCohortBudget { generation: Int8CohortBudget {
        native: Int8RunBudget::exact(input.work), max_kv_bytes,
        max_sampler_bytes: input.sampler_bytes }, max_result_bytes };
    let result = match schedule {
        Schedule::Fixed(None) => task::execute(engine, &requests, budget, control),
        Schedule::Fixed(Some(prefill)) => task::packed::execute(engine, &requests, budget, prefill, control),
        Schedule::Refilling(prefill) => task::packed::refill::execute(engine, &requests, budget, prefill, control),
    }.map_err(HostedError::Chat)?;
    engine.check_idle().map_err(HostedError::Native)?;
    Ok(result)
}
fn packed_scratch(prefill: Option<Int8PrefillLimits>) -> Result<u64, HostedError> {
    match prefill { Some(limits) => limits.validate().map_err(HostedError::Native), None => Ok(0) }
}
fn workspace_bytes(required: Int8MemoryRequirement, sampler: u64, allocator: u64, extra: u64)
    -> Result<u64, HostedError> {
    sum(&[required.rope_bytes, required.scratch_payload_bound, sampler, allocator, extra])
}
fn validate_limits(limits: ChatCohortLimits, count: usize, first: u64) -> Result<(), HostedError> {
    limits.native.run.validate()?;
    if count == 0 || count > MAX_BATCH_ROWS || first == 0 || first.checked_add((count - 1) as u64).is_none()
        || limits.native.allocator_reserve_bytes == 0 || limits.max_sampler_bytes == 0
        || limits.preparation_reserve_bytes == 0 || limits.max_result_bytes == 0 {
        return Err(HostedError::Limits("cohort count, delivery range or memory admission"));
    }
    Int8MemoryRequirement::for_context(limits.native.context_tokens).map_err(HostedError::Native)?; Ok(())
}
fn build_input(prepared: Vec<PreparedInt8Chat>, limits: ChatCohortLimits) -> Result<Input, HostedError> {
    let mut contexts = Vec::new(); contexts.try_reserve_exact(prepared.len())
        .map_err(|_| HostedError::Native(StrictInt8Error::Allocation))?;
    let mut work = Int8Work::default(); let mut sampler_bytes = 0_u64; let mut output_tokens = 0_u64;
    let mut output_bytes = 4096_u64; // bounded wrapper/array punctuation and work metadata
    for plan in &prepared {
        let row = plan.planned_work();
        let context = usize::try_from(row.forward_positions).map_err(|_| HostedError::Limits("cohort context arithmetic"))?;
        if context == 0 || context > limits.native.context_tokens { return Err(HostedError::Limits("cohort row context")); }
        let required = Int8MemoryRequirement::for_context(context).map_err(HostedError::Native)?;
        if required.kv_bytes > plan.task_plan().ir().budget().max_kv_bytes { return Err(HostedError::Limits("cohort task KV")); }
        contexts.push(context); work = work.checked_add(row).map_err(HostedError::Native)?;
        sampler_bytes = sum(&[sampler_bytes, plan.native_plan().sampler_bytes()])?;
        output_tokens = sum(&[output_tokens, u64::from(plan.task_plan().ir().budget().max_output_tokens)])?;
        output_bytes = sum(&[output_bytes, plan.task_plan().ir().budget().max_output_bytes])?;
    }
    // Reserve enough for all rows to exist simultaneously, not just one frame
    // or an optimistic early-EOS estimate. Refuse before native allocations.
    if sampler_bytes > limits.max_sampler_bytes || output_bytes > limits.max_result_bytes {
        return Err(HostedError::Limits("aggregate cohort sampler or retained result"));
    }
    Ok(Input { prepared, contexts, work, sampler_bytes, output_tokens })
}
#[cfg(test)] mod tests;
mod refill;
mod structured;
pub use structured::{Int8StructuredCohortBounds, Int8StructuredCohortRequirements};
pub(crate) use structured::{int8_extract_cohort_requirements, int8_source_cohort_requirements};
