//! Process-admitted generation from an explicit private INT4 prompt prefix.
//!
//! The retained owner keeps its model, original request and immutable pages.
//! This invocation owns the complete current plan, allocated private tail,
//! sampler, output staging and finite control through physical completion.

use super::*;
use crate::tokenizer::embedded::{EmbeddedTokenizer, PINNED_TOKENIZER_DIGESTS};
use crate::native_engine::{
    generation::grouped_int4::{
        Int4GenerationPlan, Int4GenerationRun, Int4PrefixGenerationBudget,
    },
    kv::KV_BYTES_PER_TOKEN,
};

/// Conservative preparation/resident envelope for the binary-pinned tokenizer
/// tables, following the existing 128 MiB pinned-compiler preparation floor.
/// Callers may raise it; allocator overhead also has its separate host reserve.
pub const INT4_PREFIX_TOKENIZER_PREPARATION_BYTES: u64 = 128 * 1024 * 1024;

/// Covers every remaining prompt and generated feedback position. A fully
/// retained prompt and one decision require zero private KV positions while
/// still admitting the complete group-scaled vocabulary head and workspace.
#[derive(Clone, Copy, Debug)]
pub struct Int4PrefixGenerationLimits {
    pub suffix_capacity: usize,
    pub memory: Int4MemoryBudget,
    pub native: Int4RunBudget,
    pub max_sampler_bytes: u64,
    pub tokenizer_preparation_bytes: u64,
    pub host: PrefixHostLimits,
}

/// Additional modeled invocation commitment. Shared prefix/model charges
/// remain with their original resident owner. Explicit allocator headroom
/// covers tree-node and allocation overhead; this is not an RSS measurement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4PrefixGenerationRequirements {
    pub native: Int4MemoryRequirement,
    pub work: Int4Work,
    pub retained_plan_payload_bytes: u64,
    pub sampler_bytes: u64,
    pub tokenizer_preparation_bytes: u64,
    pub workspace_bytes: u64,
    pub output_reservation_bytes: u64,
    pub cleanup_reserve_bytes: u64,
}
impl Int4PrefixGenerationRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedPrefixError> {
        Ok(sum(&[self.native.kv_bytes, self.workspace_bytes,
            self.output_reservation_bytes, self.cleanup_reserve_bytes])?)
    }
}

/// Pure complete admission quote. Its prefix length is only a quote input;
/// execution authenticates the genuine retained owner and current full-prompt
/// identity, exact leading tokens, roles, namespace, kernel and group width.
pub fn int4_prefix_generation_requirements(
    plan: &Int4GenerationPlan,
    prefix_positions: usize,
    limits: Int4PrefixGenerationLimits,
) -> Result<Int4PrefixGenerationRequirements, HostedPrefixError> {
    limits.host.validate()?;
    if limits.tokenizer_preparation_bytes < INT4_PREFIX_TOKENIZER_PREPARATION_BYTES {
        return Err(HostedPrefixError::Memory);
    }
    if plan.execution_identity().tokenizer_digest != PINNED_TOKENIZER_DIGESTS.model {
        return Err(HostedError::ModelIdentity.into());
    }
    let work = plan.prefix_work(prefix_positions)?;
    let context = prefix_positions.checked_add(limits.suffix_capacity)
        .ok_or(HostedPrefixError::Memory)?;
    let mut native = Int4MemoryRequirement::for_context(context, plan.group_width())
        .map_err(Int4PrefixError::from)?;
    native.kv_bytes = u64::try_from(limits.suffix_capacity).ok()
        .and_then(|positions| positions.checked_mul(KV_BYTES_PER_TOKEN as u64))
        .ok_or(HostedPrefixError::Memory)?;
    check_memory(native.kv_bytes, native.rope_bytes, native.scratch_payload_bound,
        limits.memory.max_kv_bytes, limits.memory.max_rope_bytes,
        limits.memory.max_scratch_payload_bytes)?;
    let private_positions = u64::try_from(limits.suffix_capacity).map_err(|_| HostedPrefixError::Memory)?;
    if work.forward_positions > private_positions
        || work.forward_positions > limits.native.max_forward_positions
        || work.attention_pairs > limits.native.max_attention_pairs
        || !work.projections.fits(limits.native.max_projection_work)
    {
        return Err(Int4PrefixError::from(crate::native_engine::strict_int4::StrictInt4Error::Work).into());
    }
    let sampler_bytes = plan.sampler_bytes();
    if sampler_bytes > limits.max_sampler_bytes { return Err(HostedPrefixError::Memory); }
    let retained_plan_payload_bytes = plan.retained_payload_bytes()?;
    let workspace_bytes = sum(&[
        native.rope_bytes, native.scratch_payload_bound, sampler_bytes,
        retained_plan_payload_bytes, size_of::<GenerationPackage>() as u64,
        limits.tokenizer_preparation_bytes,
        limits.host.allocator_reserve_bytes,
    ])?;
    // The result retains raw bytes, token IDs and optional logprobs. Price the
    // same bounded tree/byte-staging model as ordinary hosted generation.
    let bytes = u64::try_from(plan.options().max_output_bytes).map_err(|_| HostedPrefixError::Memory)?;
    let tokens = u64::try_from(plan.options().max_new_tokens).map_err(|_| HostedPrefixError::Memory)?;
    let output_reservation_bytes = sum(&[
        bytes.checked_mul(4).ok_or(HostedPrefixError::Memory)?,
        tokens.checked_mul(8).ok_or(HostedPrefixError::Memory)?, 4096,
    ])?;
    let required = Int4PrefixGenerationRequirements {
        native, work, retained_plan_payload_bytes, sampler_bytes, workspace_bytes,
        tokenizer_preparation_bytes: limits.tokenizer_preparation_bytes,
        output_reservation_bytes, cleanup_reserve_bytes: limits.host.run.cleanup_reserve_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}

// Capture this aggregate whole, including cancellation before invocation.
// Owned plan/prefix values drop before pending/committed private claims, and
// the lease retires last. Native borrows never escape the physical closure.
struct GenerationPackage {
    plan: Option<Int4GenerationPlan>,
    tokenizer: Option<EmbeddedTokenizer>,
    prefix: ResidentInt4Prefix,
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
        drop(self.tokenizer.take());
        drop(self.temporary.take());
    }
}

impl NlpEngine {
    /// Run an independent buffered sample from an explicitly retained INT4
    /// prefix using the binary-pinned tokenizer constructed under this
    /// invocation's declared preparation reserve. No ambient cache,
    /// worker team, durable input or callback-based native escape is added.
    ///
    /// Preparation must bind this full prompt's execution identity. Different
    /// item/sample and sampling policy may reuse the handle when its canonical
    /// projection permits them. A changed full prompt, role, namespace, model,
    /// group width or kernel route continues to refuse.
    pub fn execute_int4_prefix_generation(
        &self,
        prefix: &ResidentInt4Prefix,
        plan: Int4GenerationPlan,
        request_seq: u64,
        limits: Int4PrefixGenerationLimits,
        cancellation: CancellationToken,
    ) -> Result<HostedOutput<Int4GenerationRun>, HostedPrefixError> {
        limits.host.validate()?;
        dispatch::preflight(self, limits.host.run)?;
        check_domain(self, prefix.resources())?;
        if request_seq == 0 { return Err(HostedPrefixError::Input); }
        let required = int4_prefix_generation_requirements(&plan, prefix.positions(), limits)?;
        if prefix.continuation_requirements(limits.suffix_capacity)? != required.native {
            return Err(HostedPrefixError::Memory);
        }
        let lease = self.resources().acquire_lease();
        let kv = reserve_optional(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
        let package = GenerationPackage {
            plan: Some(plan), tokenizer: None, prefix: prefix.clone(), output: Some(output),
            kv, scratch: Some(scratch), temporary: None, _lease: lease,
        };
        run_prefix(self, limits.host.run, cancellation, move |control| {
            let mut package = package;
            package.activate()?;
            if let Some(cause) = control.prefill_checkpoint(0) {
                return Err(HostedPrefixError::Cancelled(cause));
            }
            let tokenizer = EmbeddedTokenizer::pinned();
            if let Some(cause) = control.prefill_checkpoint(0) {
                return Err(HostedPrefixError::Cancelled(cause));
            }
            package.tokenizer = Some(tokenizer.map_err(HostedPrefixError::Tokenizer)?);
            let plan = package.plan.as_ref().ok_or(HostedError::CompletionMissing)?;
            let tokenizer = package.tokenizer.as_ref().ok_or(HostedError::CompletionMissing)?;
            let held = &package.prefix.inner.retained.value;
            plan.check_prefix_tokens(&held.request.tokens, control)?;
            let memory = Int4MemoryBudget {
                max_kv_bytes: required.native.kv_bytes,
                max_rope_bytes: required.native.rope_bytes,
                max_scratch_payload_bytes: required.native.scratch_payload_bound,
            };
            // Import with the CURRENT plan identity, never the saved request
            // identity: changed full-prompt/template authority must miss.
            let mut native = StrictInt4Engine::from_prefix(
                held.model.weights(), &held.native, plan.execution_identity(), held.request.input(),
                held.kernel, limits.suffix_capacity, memory, control,
            )?;
            let budget = Int4PrefixGenerationBudget {
                native: limits.native,
                max_private_kv_bytes: required.native.kv_bytes,
                max_sampler_bytes: required.sampler_bytes,
            };
            let result = plan.execute_from_prefix(
                plan.execution_identity(), &mut native, held.request.input(),
                tokenizer.tokenizer(), request_seq, budget, control,
            )?;
            drop(native);
            package.retire_private();
            let output = package.output.take().ok_or(HostedError::CompletionMissing)?.commit()?;
            // Return the guard only after the dispatcher observes physical
            // invocation completion and its ordinary closure latch.
            Ok(GuardedOutput::new(result, output))
        })
    }
}

#[cfg(test)]
mod tests;
