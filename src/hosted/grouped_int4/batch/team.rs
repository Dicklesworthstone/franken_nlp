//! One persistent numerical team across a complete fixed or refilling cohort.
use super::*;
use std::sync::Mutex;
use crate::hosted::grouped_int4::parallel::HostedInt4TeamResult;

#[derive(Clone, Copy)]
enum Schedule {
    Fixed(Option<Int4PrefillLimits>),
    Refilling { active: usize, prefill: Int4PrefillLimits },
}
impl Schedule {
    fn prefill(self) -> Option<Int4PrefillLimits> {
        match self { Self::Fixed(prefill) => prefill, Self::Refilling { prefill, .. } => Some(prefill) }
    }
}

// The dispatcher owns this aggregate outside its scoped callback. Plans and
// native/output charges remain live through join on success, cancellation,
// coordinator errors and worker panics. Private input drops before its charges.
struct Admission {
    members: Vec<Int4ChatBatchMember>, contexts: Vec<usize>,
    _kv: CommittedMemory, _workspace: CommittedMemory,
    _output: Arc<Mutex<Option<Pending>>>, _lease: EngineLease,
}

impl NlpEngine {
    /// Share one fixed output-row team across every layer and decode step in
    /// the cohort. Each request retains its own causal KV and sampler address.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_chat_batch_with_threads(&self, model: &ResidentInt4,
        members: Vec<Int4ChatBatchMember>, limits: Int4BatchHostLimits, kernel: PackedInt4Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt4TeamResult<Int4ChatBatchResult>, HostedError> {
        execute(self, model, members, limits, kernel, Schedule::Fixed(None), compute_threads, cancellation)
    }

    /// Use the same sealed team for ragged prompt packs and cohort decode.
    /// Worker capacity covers the larger of live sequences and prompt rows.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_chat_batch_packed_with_threads(&self, model: &ResidentInt4,
        members: Vec<Int4ChatBatchMember>, limits: Int4BatchHostLimits, kernel: PackedInt4Kernel,
        prefill: Int4PrefillLimits, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt4TeamResult<Int4ChatBatchResult>, HostedError> {
        execute(self, model, members, limits, kernel, Schedule::Fixed(Some(prefill)), compute_threads, cancellation)
    }

    /// Refill bounded physical slots while retaining one team and one complete
    /// epoch budget. Retiring a slot never renews work, checkpoints or sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_chat_refilling_with_threads(&self, model: &ResidentInt4,
        members: Vec<Int4ChatBatchMember>, limits: Int4BatchHostLimits, kernel: PackedInt4Kernel,
        active_sequences: usize, prefill: Int4PrefillLimits, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt4TeamResult<Int4ChatBatchResult>, HostedError> {
        execute(self, model, members, limits, kernel,
            Schedule::Refilling { active: active_sequences, prefill }, compute_threads, cancellation)
    }
}

#[allow(clippy::too_many_arguments)]
fn execute(host: &NlpEngine, model: &ResidentInt4, members: Vec<Int4ChatBatchMember>,
    limits: Int4BatchHostLimits, kernel: PackedInt4Kernel, schedule: Schedule,
    compute_threads: usize, cancellation: CancellationToken)
    -> Result<HostedInt4TeamResult<Int4ChatBatchResult>, HostedError> {
    dispatch::preflight_int4_team(host, limits.run, compute_threads)?;
    if !Arc::ptr_eq(host.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
    let required = match schedule {
        Schedule::Fixed(prefill) => limits.requirements_for_schedule(&members, prefill)?,
        Schedule::Refilling { active, prefill } => limits.requirements_refill(&members, active, prefill)?,
    };
    let contexts = match schedule {
        Schedule::Fixed(_) => {
            let mut contexts = Vec::new();
            contexts.try_reserve_exact(members.len()).map_err(|_| HostedError::Limits("INT4 cohort allocation"))?;
            contexts.extend(members.iter().map(|member| member.context_tokens));
            contexts
        }
        Schedule::Refilling { active, .. } => refill_contexts(&members, active)?,
    };
    let rows = team_rows(contexts.len(), schedule.prefill())?;
    sum(&[required.workspace_bytes, dispatch::int4_prefill_team_workspace_bytes(compute_threads,
        model.model_identity().group_width(), rows)?])?;
    for member in &members {
        let rebound = bind_candidate_model(member.prepared.execution_identity().clone(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        if &rebound != member.prepared.execution_identity()
            || member.prepared.native_plan().group_width() != model.model_identity().group_width() {
            return Err(HostedError::ModelIdentity);
        }
    }
    let lease = host.resources().acquire_lease();
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.generation.native.kv_bytes)?.commit()?;
    let workspace = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?.commit()?;
    let output = Arc::new(Mutex::new(Some(output_claim(&lease,
        limits.task.max_result_bytes, required.max_output_tokens)?)));
    let admission = Admission { members, contexts, _kv: kv, _workspace: workspace,
        _output: Arc::clone(&output), _lease: lease };
    let (result, compute) = dispatch::run_int4_prefill_team_with_state(host, limits.run, cancellation,
        model.clone(), compute_threads, kernel, rows, admission, move |weights, admission, control, team| {
            checkpoint(control)?;
            let need = required.generation.native;
            let mut engine = Int4CohortEngine::new(weights, &admission.contexts, Int4MemoryBudget {
                max_kv_bytes: need.kv_bytes, max_rope_bytes: need.rope_bytes,
                max_scratch_payload_bytes: need.scratch_payload_bound,
            }).map_err(native_error)?.with_kernel(kernel).with_projection_executor(team).map_err(native_error)?;
            let requests = bindings(&admission.members)?;
            let result = match schedule {
                Schedule::Fixed(None) => task::execute(&mut engine, &requests, limits.task, control),
                Schedule::Fixed(Some(prefill)) => task::execute_packed(&mut engine, &requests, limits.task, prefill, control),
                Schedule::Refilling { prefill, .. } => task::refill::execute(&mut engine, &requests, limits.task, prefill, control),
            }.map_err(chat_error)?;
            engine.check_idle().map_err(native_error)?;
            drop(requests); drop(engine);
            Ok((result, team.stats().into()))
        })?;
    // Commit only after the physical invocation drains. A detached cancelled
    // caller still leaves the state's output reservation with the live team.
    let claim = output.lock().map_err(|_| HostedError::Panicked)?.take()
        .ok_or(HostedError::CompletionMissing)?.commit()?;
    Ok(HostedInt4TeamResult::new(GuardedOutput::new(result, claim), compute))
}

fn team_rows(resident: usize, prefill: Option<Int4PrefillLimits>) -> Result<usize, HostedError> {
    if resident == 0 || resident > MAX_INT4_SEQUENCES {
        return Err(HostedError::Limits("INT4 cohort team capacity"));
    }
    if let Some(prefill) = prefill { prefill.validate().map_err(native_error)?; }
    Ok(resident.max(prefill.map_or(1, |limits| limits.max_batch_rows)))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packed(rows: usize) -> Int4PrefillLimits {
        Int4PrefillLimits { max_batch_rows: rows,
            max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
    }
    #[test]
    fn fixed_and_refilling_teams_price_the_larger_of_live_slots_and_prompt_rows() {
        for resident in [1, 3, 16, 64] {
            assert_eq!(team_rows(resident, None).unwrap(), resident);
            for prompt in [1, 5, 32, 64] {
                let rows = team_rows(resident, Some(packed(prompt))).unwrap();
                assert_eq!(rows, resident.max(prompt));
                let quote = dispatch::int4_prefill_team_workspace_bytes(3, 128, rows).unwrap();
                assert!(quote >= dispatch::int4_prefill_team_workspace_bytes(3, 128, resident).unwrap());
                assert!(quote >= dispatch::int4_prefill_team_workspace_bytes(3, 128, prompt).unwrap());
            }
        }
        // Refill retains all queued output, but queues do not multiply the
        // immutable workers' live activation capacity.
        assert_eq!(team_rows(2, Some(packed(4))).unwrap(), 4);
        assert!(team_rows(64, Some(packed(4))).unwrap() > 4);
    }
    #[test]
    fn invalid_slot_or_prompt_capacity_refuses_before_worker_allocation() {
        for resident in [0, 65, usize::MAX] { assert!(team_rows(resident, None).is_err()); }
        let mut prefill = packed(3); prefill.max_extra_scratch_bytes -= 1;
        assert!(team_rows(2, Some(prefill)).is_err());
        for rows in [0, 65, usize::MAX] {
            assert!(team_rows(2, Some(Int4PrefillLimits { max_batch_rows: rows,
                max_extra_scratch_bytes: u64::MAX })).is_err());
        }
    }
}
