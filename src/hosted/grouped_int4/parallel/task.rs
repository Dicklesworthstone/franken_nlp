//! One admission and physical ownership boundary for complete native tasks.
use super::*;
use std::sync::Mutex;

/// Values are produced by the existing task-specific admission functions.
/// Team scratch is separate and reserved by the sealed-team dispatcher.
pub(in crate::hosted::grouped_int4) struct TaskMemory {
    pub required: Int4MemoryRequirement,
    pub scratch_bytes: u64,
    pub output_bytes: u64,
    pub output_tokens: u64,
    pub preparation_bytes: Option<u64>,
}

// Keep the entire preparation owner intact through native finalization. In
// particular, early refusal drops its storage before its optional host charge.
struct AdmittedInput<P> { prepared: P, _memory: Option<CommittedMemory> }

// The dispatcher retains this owner outside its scoped callback. Even an
// error or unwind cannot release input/native claims before physical join.
// Field order drops private input before its preparation and native charges.
struct TaskState<P> {
    input: AdmittedInput<P>,
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _output: Arc<Mutex<Option<Pending>>>,
    _lease: EngineLease,
}

/// The callback may borrow the native engine and request, but cannot return
/// either borrow. Every task uses its ordinary exact driver/finalizer; this
/// helper only installs the already-admitted fixed projection team.
#[allow(clippy::too_many_arguments)]
pub(in crate::hosted::grouped_int4) fn execute_task<P, T, F>(host: &NlpEngine,
    model: &ResidentInt4, prepared: P, native: NativeLimits, kernel: PackedInt4Kernel,
    compute_threads: usize, memory: TaskMemory, prefill: Option<Int4PrefillLimits>,
    cancellation: CancellationToken, execute: F)
    -> Result<HostedInt4TeamResult<T>, HostedError>
where P: Send + 'static, T: Send + 'static,
    F: for<'weights> FnOnce(&P, &mut StrictInt4Engine<'weights>, &mut RunControl)
        -> Result<T, HostedError> + Send + 'static {
    dispatch::preflight_int4_team(host, native.run, compute_threads)?;
    if !Arc::ptr_eq(host.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
    // The coordinator's prompt rails and each worker's packed-row buffers are
    // separate live allocations. Validate both before any reservation; the
    // dispatcher owns the worker quote until every child has joined.
    let scratch_bytes = super::super::prefill::with_extra_workspace(memory.scratch_bytes, prefill)?;
    let max_batch_rows = prefill.map_or(1, |limits| limits.max_batch_rows);
    sum(&[scratch_bytes, dispatch::int4_prefill_team_workspace_bytes(compute_threads,
        model.model_identity().group_width(), max_batch_rows)?])?;
    let lease = host.resources().acquire_lease();
    let input_memory = memory.preparation_bytes.map(|bytes|
        Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?.commit()).transpose()?;
    let input = AdmittedInput { prepared, _memory: input_memory };
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.required.kv_bytes)?.commit()?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, scratch_bytes)?.commit()?;
    // The result is built against this reservation, then committed only after
    // the complete scoped team has joined. On every error the state still
    // owns a clone, including when the cancelled caller returns before work.
    let output = Arc::new(Mutex::new(Some(output_claim(&lease, memory.output_bytes, memory.output_tokens)?)));
    let state = TaskState { input, _kv: kv, _scratch: scratch,
        _output: Arc::clone(&output), _lease: lease };
    let (result, compute) = dispatch::run_int4_prefill_team_with_state(host, native.run, cancellation,
        model.clone(), compute_threads, kernel, max_batch_rows, state, move |weights, state, control, team| {
            let mut engine = StrictInt4Engine::new(weights, native.context_tokens, Int4MemoryBudget {
                    max_kv_bytes: memory.required.kv_bytes,
                    max_rope_bytes: memory.required.rope_bytes,
                    max_scratch_payload_bytes: memory.required.scratch_payload_bound,
                }).map_err(native_error)?.with_kernel(kernel)
                    .with_projection_executor(team).map_err(native_error)?;
            let result = execute(&state.input.prepared, &mut engine, control)?;
            checkpoint(control)?;
            drop(engine);
            let compute = team.stats().into();
            Ok((result, compute))
        })?;
    let claim = output.lock().map_err(|_| HostedError::Panicked)?.take()
        .ok_or(HostedError::CompletionMissing)?.commit()?;
    Ok(HostedInt4TeamResult { output: GuardedOutput::new(result, claim), compute })
}

#[cfg(test)]
mod tests;
