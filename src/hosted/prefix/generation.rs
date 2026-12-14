//! Process-admitted generation from an explicit private INT8 prompt prefix.
//!
//! The prefix keeps its original model, input and immutable-page owners.
//! This invocation owns the full generation plan and only private KV, while
//! the complete sampler/processor policy remains the cold plan's policy.

use super::*;
use crate::native_engine::{
    generation::quantized::{
        Int8GenerationPlan, Int8GenerationRun, Int8PrefixGenerationBudget,
    },
    kv::KV_BYTES_PER_TOKEN,
};

/// The suffix capacity covers all remaining prompt positions AND generated
/// feedback positions. A completely retained prompt with one decision needs
/// zero private positions. Native memory caps are independently checked.
#[derive(Clone, Copy, Debug)]
pub struct Int8PrefixGenerationLimits {
    pub suffix_capacity: usize,
    pub memory: Int8MemoryBudget,
    pub native: Int8RunBudget,
    pub max_sampler_bytes: u64,
    pub host: PrefixHostLimits,
}

/// Additional invocation charges. Already resident weights and shared prefix
/// storage remain charged to the opaque prefix owner and are not repeated.
/// Allocator/tree metadata overhead is covered by the caller's explicit
/// reserve; these are modeled commitments, not an RSS measurement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8PrefixGenerationRequirements {
    pub native: Int8MemoryRequirement,
    pub work: Int8Work,
    pub retained_plan_payload_bytes: u64,
    pub sampler_bytes: u64,
    pub workspace_bytes: u64,
    pub output_reservation_bytes: u64,
    pub cleanup_reserve_bytes: u64,
}
impl Int8PrefixGenerationRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedPrefixError> {
        Ok(sum(&[self.native.kv_bytes, self.workspace_bytes,
            self.output_reservation_bytes, self.cleanup_reserve_bytes])?)
    }
}

/// Pure complete admission quote, with no native allocation or model access.
/// The supplied length is a quote input only; execution authenticates the
/// actual opaque prefix and exact leading tokens before importing any KV.
pub fn int8_prefix_generation_requirements(
    plan: &Int8GenerationPlan,
    prefix_positions: usize,
    limits: Int8PrefixGenerationLimits,
) -> Result<Int8PrefixGenerationRequirements, HostedPrefixError> {
    limits.host.validate()?;
    let work = plan.prefix_work(prefix_positions)?;
    let context = prefix_positions.checked_add(limits.suffix_capacity)
        .ok_or(HostedPrefixError::Memory)?;
    let mut native = Int8MemoryRequirement::for_context(context).map_err(Int8PrefixError::from)?;
    native.kv_bytes = u64::try_from(limits.suffix_capacity).ok()
        .and_then(|positions| positions.checked_mul(KV_BYTES_PER_TOKEN as u64))
        .ok_or(HostedPrefixError::Memory)?;
    check_memory(native.kv_bytes, native.rope_bytes, native.scratch_payload_bound,
        limits.memory.max_kv_bytes, limits.memory.max_rope_bytes,
        limits.memory.max_scratch_payload_bytes)?;
    if work.forward_positions > limits.suffix_capacity as u64
        || work.forward_positions > limits.native.max_forward_positions
        || work.attention_pairs > limits.native.max_attention_pairs
        || !work.projections.fits(limits.native.max_projection_work)
    {
        return Err(Int8PrefixError::from(crate::native_engine::strict_int8::StrictInt8Error::Work).into());
    }
    let sampler_bytes = plan.sampler_bytes();
    if sampler_bytes > limits.max_sampler_bytes { return Err(HostedPrefixError::Memory); }
    let retained_plan_payload_bytes = plan.retained_payload_bytes()?;
    let workspace_bytes = sum(&[
        native.rope_bytes, native.scratch_payload_bound, sampler_bytes,
        retained_plan_payload_bytes, size_of::<GenerationPackage>() as u64,
        limits.host.allocator_reserve_bytes,
    ])?;
    // Same bounded result/tree/byte-staging model as the ordinary hosted
    // generation route. This quote itself is the reservation authority.
    let bytes = u64::try_from(plan.options().max_output_bytes).map_err(|_| HostedPrefixError::Memory)?;
    let tokens = u64::try_from(plan.options().max_new_tokens).map_err(|_| HostedPrefixError::Memory)?;
    let output_reservation_bytes = sum(&[
        bytes.checked_mul(4).ok_or(HostedPrefixError::Memory)?,
        tokens.checked_mul(8).ok_or(HostedPrefixError::Memory)?, 4096,
    ])?;
    let required = Int8PrefixGenerationRequirements {
        native, work, retained_plan_payload_bytes, sampler_bytes, workspace_bytes,
        output_reservation_bytes, cleanup_reserve_bytes: limits.host.run.cleanup_reserve_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}

// This aggregate is captured whole, including when queued work is cancelled
// before invocation. Plans and prefix owners drop before the corresponding
// pending/committed private claims. The lease retires after all those owners.
struct GenerationPackage {
    plan: Option<Int8GenerationPlan>,
    prefix: ResidentInt8Prefix,
    output: Option<Pending>,
    kv: Option<Pending>,
    scratch: Option<Pending>,
    temporary: Option<TemporaryCharges>,
    _lease: EngineLease,
}
impl GenerationPackage {
    fn activate(&mut self) -> Result<(), HostedPrefixError> {
        let scratch = self.scratch.take().ok_or(HostedError::CompletionMissing)?;
        self.temporary = Some(commit_temporary(self.kv.take(), scratch)?);
        Ok(())
    }
    fn retire_private(&mut self) {
        drop(self.plan.take());
        drop(self.temporary.take());
    }
}

impl NlpEngine {
    /// Generate repeatedly from an explicitly prepared private INT8 prefix,
    /// using the resident model's pinned tokenizer and the existing complete
    /// processor/sampler policy. This is a blocking, buffered library method;
    /// native streaming remains available through the explicit core driver.
    ///
    /// The prefix must have been prepared with this full prompt's execution
    /// identity. Different item/sample/sampling policies may reuse it when the
    /// canonical prefix projection permits them; a changed full prompt digest,
    /// token, role, namespace or kernel route remains a miss.
    pub fn execute_int8_prefix_generation(
        &self,
        prefix: &ResidentInt8Prefix,
        plan: Int8GenerationPlan,
        request_seq: u64,
        limits: Int8PrefixGenerationLimits,
        cancellation: CancellationToken,
    ) -> Result<HostedOutput<Int8GenerationRun>, HostedPrefixError> {
        limits.host.validate()?;
        dispatch::preflight(self, limits.host.run)?;
        check_domain(self, prefix.resources())?;
        if request_seq == 0 { return Err(HostedPrefixError::Input); }
        let required = int8_prefix_generation_requirements(&plan, prefix.positions(), limits)?;
        if prefix.continuation_requirements(limits.suffix_capacity)? != required.native {
            return Err(HostedPrefixError::Memory);
        }
        let lease = self.resources().acquire_lease();
        let kv = reserve_optional(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
        let package = GenerationPackage {
            plan: Some(plan), prefix: prefix.clone(), output: Some(output),
            kv, scratch: Some(scratch), temporary: None, _lease: lease,
        };
        run_prefix(self, limits.host.run, cancellation, move |control| {
            let mut package = package;
            package.activate()?;
            let plan = package.plan.as_ref().ok_or(HostedError::CompletionMissing)?;
            let held = &package.prefix.inner.retained.value;
            plan.check_prefix_tokens(&held.request.tokens, control)?;
            let weights = held.model.inner.loaded.value.weight_view().map_err(Int8PrefixError::from)?;
            // Use the CURRENT complete plan identity, not the identity saved
            // by preparation; otherwise a changed prompt/template could evade
            // the canonical prefix key during import.
            let memory = Int8MemoryBudget {
                max_kv_bytes: required.native.kv_bytes,
                max_rope_bytes: required.native.rope_bytes,
                max_scratch_payload_bytes: required.native.scratch_payload_bound,
            };
            let mut native = StrictInt8Engine::from_prefix(
                weights, &held.native, plan.execution_identity(), held.request.input(),
                held.kernel, limits.suffix_capacity, memory, control,
            )?;
            let budget = Int8PrefixGenerationBudget {
                native: limits.native,
                max_private_kv_bytes: required.native.kv_bytes,
                max_sampler_bytes: required.sampler_bytes,
            };
            let result = plan.execute_from_prefix(
                plan.execution_identity(), &mut native, held.request.input(),
                held.model.inner.loaded.value.tokenizer().tokenizer(), request_seq, budget, control,
            )?;
            drop(native);
            package.retire_private();
            let output = package.output.take().ok_or(HostedError::CompletionMissing)?.commit()?;
            // The dispatcher returns this guard only after the physical
            // scoped invocation has completed and its closure latch has fired.
            Ok(GuardedOutput::new(result, output))
        })
    }
}

#[cfg(test)]
mod tests;
