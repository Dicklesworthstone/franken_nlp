//! Process-admitted, owner-retained immutable native prefixes.
//!
//! Preparation and continuation execute inside the existing owned blocking
//! invocation. An opaque resident handle shares the prefix, resident model and
//! their ledger charges together. It exposes neither a native prefix nor an
//! engine callback from which shared KV could escape uncharged.
//!
//! This is explicit private reuse for a caller that already owns exact token
//! and role input. It does not create an ambient cache, select shared-cache
//! eligible prompts, or qualify model fidelity.

use std::{error::Error, fmt, sync::Arc};

mod generation;
pub use generation::{int8_prefix_generation_requirements, Int8PrefixGenerationLimits,
    Int8PrefixGenerationRequirements};
mod int4_generation;
pub use int4_generation::{int4_prefix_generation_requirements, Int4PrefixGenerationLimits,
    Int4PrefixGenerationRequirements, INT4_PREFIX_TOKENIZER_PREPARATION_BYTES};

use serde::{Deserialize, Serialize};

use super::{
    allocate, dispatch, output_claim, sum, CancellationToken, Charged,
    HostedError, HostedOutput, Pending, ResidentInt4, ResidentInt8, RunControl,
    RunLimits,
};
use crate::{
    CommittedMemory, EngineLease, EngineResources, MemoryClass, NlpEngine,
    batch::generation::GuardedOutput,
    execution_identity::ExecutionIdentity,
    native_engine::{
        decode::{DecodeCancellationKind, DecodeStepControl},
        int4::PackedInt4Kernel,
        lmhead::NANBEIGE_VOCAB_SIZE,
        portable_int8::LinearRows,
        prefix::{PrefixInput, PrefixMask, PrefixNamespace, PrefixTokenRole},
        rope::DEFAULT_ADMITTED_CONTEXT_CAP,
        simd::Int8Kernel,
        strict_int4::{
            Int4MemoryBudget, Int4MemoryRequirement, Int4RunBudget, Int4Work, StrictInt4Engine,
            prefix::{Int4Prefix, Int4PrefixBudget, Int4PrefixError, prepare_int4_prefix},
        },
        strict_int8::{
            Int8MemoryBudget, Int8MemoryRequirement, Int8RunBudget, Int8Work, StrictInt8Engine,
            prefix::{Int8Prefix, Int8PrefixBudget, Int8PrefixError, prepare_int8_prefix},
        },
    },
};

/// Owned exact preparation input. Heap capacity is included in the retained
/// process charge after transfer. No Debug/serde representation exposes private
/// tokens, namespace bytes, or content-derived identity digests.
pub struct PrefixRequest {
    identity: ExecutionIdentity,
    namespace: PrefixNamespace,
    tokens: Vec<u32>,
    roles: Vec<PrefixTokenRole>,
    mask: PrefixMask,
}

impl PrefixRequest {
    #[must_use]
    pub fn new(
        identity: ExecutionIdentity,
        namespace: PrefixNamespace,
        tokens: Vec<u32>,
        roles: Vec<PrefixTokenRole>,
        mask: PrefixMask,
    ) -> Self {
        Self { identity, namespace, tokens, roles, mask }
    }

    #[must_use]
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    fn input(&self) -> PrefixInput<'_> {
        PrefixInput {
            namespace: &self.namespace,
            tokens: &self.tokens,
            roles: &self.roles,
            mask: self.mask,
        }
    }

    fn check_shape(&self) -> Result<(), HostedPrefixError> {
        if self.tokens.is_empty()
            || self.tokens.len() > DEFAULT_ADMITTED_CONTEXT_CAP
            || self.tokens.len() != self.roles.len()
            || self.mask != PrefixMask::Causal
        {
            return Err(HostedPrefixError::Input);
        }
        Ok(())
    }

    fn heap_bytes(&self) -> Result<u64, HostedPrefixError> {
        let mut total = sum(&[
            vector_bytes::<u32>(self.tokens.capacity())?,
            vector_bytes::<PrefixTokenRole>(self.roles.capacity())?,
        ])?;
        for field in [
            &self.identity.source_revision,
            &self.identity.artifact_format,
            &self.identity.quant_recipe,
            &self.identity.task_spec,
            &self.identity.grammar_compiler_version,
            &self.identity.kv_dtype,
            &self.identity.sampler_version,
            &self.identity.backend_semantic_version,
        ] {
            total = sum(&[total, vector_bytes::<u8>(field.capacity())?])?;
        }
        for field in [&self.identity.host_class, &self.identity.compiler_identity]
            .into_iter().flatten()
        {
            total = sum(&[total, vector_bytes::<u8>(field.capacity())?])?;
        }
        Ok(total)
    }
}

impl fmt::Debug for PrefixRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixRequest { [redacted] }")
    }
}

/// Explicit finite invocation and allocator headroom. Preparation allocations
/// made by the caller are caller-owned until transfer to this hosted call.
#[derive(Clone, Copy, Debug)]
pub struct PrefixHostLimits {
    pub allocator_reserve_bytes: u64,
    pub run: RunLimits,
}

impl PrefixHostLimits {
    fn validate(self) -> Result<(), HostedPrefixError> {
        self.run.validate()?;
        if self.allocator_reserve_bytes == 0 {
            return Err(HostedPrefixError::Memory);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Int8PrefixPreparationLimits {
    pub page_tokens: usize,
    pub native: Int8PrefixBudget,
    pub host: PrefixHostLimits,
}

/// Pure simultaneous preparation quote, including the retained request and
/// owner, temporary cold KV/scratch, allocator margins and cleanup reserve.
/// A caller can admit a complete repeated-sample invocation before loading
/// weights. Existing resident model and caller preparation claims are extra.
pub fn int8_prefix_preparation_bytes(request: &PrefixRequest,
    limits: Int8PrefixPreparationLimits) -> Result<u64, HostedPrefixError> {
    limits.host.validate()?;
    request.check_shape()?;
    let required = Int8Prefix::requirements(request.token_count(), limits.page_tokens)?;
    check_memory(required.preparation.kv_bytes, required.preparation.rope_bytes,
        required.preparation.scratch_payload_bound, limits.native.memory.max_kv_bytes,
        limits.native.memory.max_rope_bytes, limits.native.memory.max_scratch_payload_bytes)?;
    if required.total_retained_bytes() > limits.native.max_retained_bytes
        || required.retained_kv.payload_bytes > limits.native.prefix.max_payload_bytes
        || required.retained_kv.metadata_bytes > limits.native.prefix.max_metadata_bytes {
        return Err(HostedPrefixError::Memory);
    }
    sum(&[retained_bytes::<Int8Owner>(request, limits.native.max_retained_bytes,
            limits.host.allocator_reserve_bytes)?,
        limits.native.memory.max_kv_bytes, limits.native.memory.max_rope_bytes,
        limits.native.memory.max_scratch_payload_bytes, limits.host.allocator_reserve_bytes,
        limits.host.run.cleanup_reserve_bytes]).map_err(Into::into)
}

#[derive(Clone, Copy, Debug)]
pub struct Int4PrefixPreparationLimits {
    pub page_tokens: usize,
    pub native: Int4PrefixBudget,
    pub host: PrefixHostLimits,
}

#[derive(Clone, Copy, Debug)]
pub struct Int8PrefixContinuationLimits {
    pub suffix_capacity: usize,
    pub memory: Int8MemoryBudget,
    pub native: Int8RunBudget,
    pub host: PrefixHostLimits,
}

#[derive(Clone, Copy, Debug)]
pub struct Int4PrefixContinuationLimits {
    pub suffix_capacity: usize,
    pub memory: Int4MemoryBudget,
    pub native: Int4RunBudget,
    pub host: PrefixHostLimits,
}

/// Stage-specific causes remain available without printing private inputs.
pub enum HostedPrefixError {
    Hosted(HostedError),
    Int8(Int8PrefixError),
    Int4(Int4PrefixError),
    Generation(crate::native_engine::generation::quantized::Int8GenerationError),
    Int4Generation(crate::native_engine::generation::grouped_int4::Int4GenerationError),
    Tokenizer(crate::tokenizer::embedded::EmbeddedTokenizerError),
    Input,
    Memory,
    WorkMismatch,
    Cancelled(DecodeCancellationKind),
}

impl fmt::Display for HostedPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Hosted(_) => "hosted prefix admission or physical execution failed",
            Self::Int8(_) => "hosted strict INT8 prefix preparation or continuation failed",
            Self::Int4(_) => "hosted strict INT4 prefix preparation or continuation failed",
            Self::Generation(_) => "hosted INT8 private-prefix generation failed",
            Self::Int4Generation(_) => "hosted INT4 private-prefix generation failed",
            Self::Tokenizer(_) => "hosted prefix pinned tokenizer preparation failed",
            Self::Input => "invalid hosted prefix or continuation input",
            Self::Memory => "hosted prefix memory envelope refused",
            Self::WorkMismatch => "hosted prefix continuation work did not match its admitted plan",
            Self::Cancelled(_) => "hosted prefix input validation cancelled",
        })
    }
}

impl fmt::Debug for HostedPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl Error for HostedPrefixError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Hosted(error) => Some(error),
            Self::Int8(error) => Some(error),
            Self::Int4(error) => Some(error),
            Self::Generation(error) => Some(error),
            Self::Int4Generation(error) => Some(error),
            Self::Tokenizer(error) => Some(error),
            _ => None,
        }
    }
}

impl From<HostedError> for HostedPrefixError {
    fn from(error: HostedError) -> Self { Self::Hosted(error) }
}
impl From<Int8PrefixError> for HostedPrefixError {
    fn from(error: Int8PrefixError) -> Self { Self::Int8(error) }
}
impl From<Int4PrefixError> for HostedPrefixError {
    fn from(error: Int4PrefixError) -> Self { Self::Int4(error) }
}
impl From<crate::native_engine::generation::quantized::Int8GenerationError> for HostedPrefixError {
    fn from(error: crate::native_engine::generation::quantized::Int8GenerationError) -> Self {
        Self::Generation(error)
    }
}
impl From<crate::native_engine::generation::grouped_int4::Int4GenerationError> for HostedPrefixError {
    fn from(error: crate::native_engine::generation::grouped_int4::Int4GenerationError) -> Self {
        Self::Int4Generation(error)
    }
}

// Value fields drop before the corresponding committed charge in Charged.
// The model's own shared weight charge and the runtime lease remain retained
// for the complete lifetime of every prefix clone and blocking continuation.
struct Int8Retained {
    native: Int8Prefix,
    request: PrefixRequest,
    kernel: Int8Kernel,
    model: ResidentInt8,
    charged_bytes: u64,
}
struct Int4Retained {
    native: Int4Prefix,
    request: PrefixRequest,
    kernel: PackedInt4Kernel,
    model: ResidentInt4,
    charged_bytes: u64,
}
struct Int8Owner { retained: Charged<Int8Retained>, lease: EngineLease }
struct Int4Owner { retained: Charged<Int4Retained>, lease: EngineLease }

// Capturing each aggregate as a whole preserves field drop order even when
// queued work is cancelled without invocation. Owned input drops before its
// pending/committed claims, then the runtime lease. Native buffers are local
// borrows and retire before the aggregate can be dropped.
struct PreparationPackage<M> {
    request: Option<PrefixRequest>,
    model: Option<M>,
    resident: Option<Pending>,
    kv: Option<Pending>,
    scratch: Option<Pending>,
    temporary: Option<TemporaryCharges>,
    lease: Option<EngineLease>,
}
impl<M> PreparationPackage<M> {
    fn activate(&mut self) -> Result<(), HostedPrefixError> {
        let scratch = self.scratch.take().ok_or(HostedError::CompletionMissing)?;
        self.temporary = Some(commit_temporary(self.kv.take(), scratch)?);
        Ok(())
    }
}

struct ContinuationPackage<P> {
    suffix: Vec<u32>,
    rows: Vec<u32>,
    prefix: P,
    output: Option<Pending>,
    kv: Option<Pending>,
    scratch: Option<Pending>,
    temporary: Option<TemporaryCharges>,
    _lease: EngineLease,
}
impl<P> ContinuationPackage<P> {
    fn activate(&mut self) -> Result<(), HostedPrefixError> {
        let scratch = self.scratch.take().ok_or(HostedError::CompletionMissing)?;
        self.temporary = Some(commit_temporary(self.kv.take(), scratch)?);
        Ok(())
    }

    fn retire_suffix(&mut self) {
        drop(std::mem::take(&mut self.suffix));
        drop(self.temporary.take());
    }
}

#[derive(Clone)]
pub struct ResidentInt8Prefix { inner: Arc<Int8Owner> }
#[derive(Clone)]
pub struct ResidentInt4Prefix { inner: Arc<Int4Owner> }

impl ResidentInt8Prefix {
    #[must_use]
    pub fn positions(&self) -> usize { self.inner.retained.value.native.positions() }
    #[must_use]
    pub fn preparation_work(&self) -> Int8Work { self.inner.retained.value.native.preparation_work() }
    #[must_use]
    pub fn charged_bytes(&self) -> u64 { self.inner.retained.value.charged_bytes }
    #[must_use]
    pub fn resources(&self) -> &Arc<EngineResources> { self.inner.lease.resources() }
    /// Pure admission quote; shared pages remain charged to this owner.
    pub fn continuation_requirements(&self, suffix_capacity: usize)
        -> Result<Int8MemoryRequirement, HostedPrefixError> {
        Ok(self.inner.retained.value.native.continuation_requirements(suffix_capacity)?)
    }
    /// Exact work for a suffix and selected head projection, without executing.
    pub fn continuation_work(&self, suffix_positions: usize, projected_logits: usize)
        -> Result<Int8Work, HostedPrefixError> {
        self.continuation_requirements(suffix_positions)?;
        if projected_logits == 0 || projected_logits > NANBEIGE_VOCAB_SIZE {
            return Err(HostedPrefixError::Input);
        }
        Ok(Int8Work::for_sequence(self.positions(), suffix_positions, projected_logits)
            .map_err(Int8PrefixError::from)?)
    }
}
impl ResidentInt4Prefix {
    #[must_use]
    pub fn positions(&self) -> usize { self.inner.retained.value.native.positions() }
    #[must_use]
    pub fn preparation_work(&self) -> Int4Work { self.inner.retained.value.native.preparation_work() }
    #[must_use]
    pub fn charged_bytes(&self) -> u64 { self.inner.retained.value.charged_bytes }
    #[must_use]
    pub fn resources(&self) -> &Arc<EngineResources> { self.inner.lease.resources() }
    /// Pure admission quote; shared pages remain charged to this owner.
    pub fn continuation_requirements(&self, suffix_capacity: usize)
        -> Result<Int4MemoryRequirement, HostedPrefixError> {
        Ok(self.inner.retained.value.native.continuation_requirements(suffix_capacity)?)
    }
    /// Exact work including the retained model's group width, without executing.
    pub fn continuation_work(&self, suffix_positions: usize, projected_logits: usize)
        -> Result<Int4Work, HostedPrefixError> {
        self.continuation_requirements(suffix_positions)?;
        if projected_logits == 0 || projected_logits > NANBEIGE_VOCAB_SIZE {
            return Err(HostedPrefixError::Input);
        }
        Ok(Int4Work::for_sequence(self.inner.retained.value.model.model_identity().group_width(),
            self.positions(), suffix_positions, projected_logits).map_err(Int4PrefixError::from)?)
    }
}
impl fmt::Debug for ResidentInt8Prefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ResidentInt8Prefix { [redacted] }")
    }
}
impl fmt::Debug for ResidentInt4Prefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ResidentInt4Prefix { [redacted] }")
    }
}

pub const INT8_PREFIX_LOGITS_EXECUTION: &str = "hosted-strict-int8-private-prefix-selected-logits-v1";
pub const INT4_PREFIX_LOGITS_EXECUTION: &str = "hosted-strict-int4-private-prefix-selected-logits-v1";

/// Selected next-token logits after a private suffix. Work counts only this
/// continuation and its head projection; shared preparation is reported by
/// ResidentInt8Prefix::preparation_work rather than charged again here.
#[derive(Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Int8PrefixLogits {
    pub schema_version: u32,
    pub execution: String,
    pub retained_prefix_positions: usize,
    pub suffix_positions: usize,
    pub projected_token_ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub work: Int8Work,
}

#[derive(Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Int4PrefixLogits {
    pub schema_version: u32,
    pub execution: String,
    pub retained_prefix_positions: usize,
    pub suffix_positions: usize,
    pub projected_token_ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub work: Int4Work,
}

impl fmt::Debug for Int8PrefixLogits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Int8PrefixLogits { [redacted] }")
    }
}
impl fmt::Debug for Int4PrefixLogits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Int4PrefixLogits { [redacted] }")
    }
}

impl NlpEngine {
    /// Prepare a real INT8 prefix once, retaining exact private input authority,
    /// model ownership and the complete immutable allocation charge together.
    /// Cold KV, scratch and retained pages are admitted simultaneously.
    pub fn prepare_int8_prefix(
        &self,
        model: &ResidentInt8,
        request: PrefixRequest,
        kernel: Int8Kernel,
        limits: Int8PrefixPreparationLimits,
        cancellation: CancellationToken,
    ) -> Result<ResidentInt8Prefix, HostedPrefixError> {
        limits.host.validate()?;
        dispatch::preflight(self, limits.host.run)?;
        self.check_resident_domain(model)?;
        request.check_shape()?;
        let required = Int8Prefix::requirements(request.token_count(), limits.page_tokens)?;
        check_memory(
            required.preparation.kv_bytes,
            required.preparation.rope_bytes,
            required.preparation.scratch_payload_bound,
            limits.native.memory.max_kv_bytes,
            limits.native.memory.max_rope_bytes,
            limits.native.memory.max_scratch_payload_bytes,
        )?;
        if required.total_retained_bytes() > limits.native.max_retained_bytes
            || required.retained_kv.payload_bytes > limits.native.prefix.max_payload_bytes
            || required.retained_kv.metadata_bytes > limits.native.prefix.max_metadata_bytes
        {
            return Err(HostedPrefixError::Memory);
        }
        let charged_bytes = retained_bytes::<Int8Owner>(
            &request, limits.native.max_retained_bytes, limits.host.allocator_reserve_bytes,
        )?;
        let lease = self.resources().acquire_lease();
        let resident = Pending::reserve(&lease, MemoryClass::PrefixCache, charged_bytes)?;
        let kv = reserve_optional(&lease, MemoryClass::KvPages, limits.native.memory.max_kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, sum(&[
            limits.native.memory.max_rope_bytes,
            limits.native.memory.max_scratch_payload_bytes,
            limits.host.allocator_reserve_bytes,
        ])?)?;
        let package = PreparationPackage {
            request: Some(request), model: Some(model.clone()),
            resident: Some(resident), kv, scratch: Some(scratch),
            temporary: None, lease: Some(lease),
        };
        run_prefix(self, limits.host.run, cancellation, move |control| {
            let mut package = package;
            package.activate()?;
            let request = package.request.as_ref().ok_or(HostedError::CompletionMissing)?;
            let model = package.model.as_ref().ok_or(HostedError::CompletionMissing)?;
            let weights = model.inner.loaded.value.weight_view().map_err(Int8PrefixError::from)?;
            let native = prepare_int8_prefix(
                weights, &request.identity, request.input(), kernel,
                limits.page_tokens, limits.native, control,
            )?;
            if native.allocated_bytes() > limits.native.max_retained_bytes {
                return Err(HostedPrefixError::Memory);
            }
            // Native preparation has already dropped its cold engine.
            drop(package.temporary.take());
            let request = package.request.take().ok_or(HostedError::CompletionMissing)?;
            let model = package.model.take().ok_or(HostedError::CompletionMissing)?;
            let value = Int8Retained { native, request, kernel, model, charged_bytes };
            let resident = package.resident.take().ok_or(HostedError::CompletionMissing)?;
            let retained = allocate(resident, || Ok(value))?;
            let lease = package.lease.take().ok_or(HostedError::CompletionMissing)?;
            Ok(ResidentInt8Prefix { inner: Arc::new(Int8Owner { retained, lease }) })
        })
    }

    /// The grouped-INT4 counterpart, bound to the resident model's actual group
    /// width and checked kernel. It never converts or reloads model weights.
    pub fn prepare_int4_prefix(
        &self,
        model: &ResidentInt4,
        request: PrefixRequest,
        kernel: PackedInt4Kernel,
        limits: Int4PrefixPreparationLimits,
        cancellation: CancellationToken,
    ) -> Result<ResidentInt4Prefix, HostedPrefixError> {
        limits.host.validate()?;
        dispatch::preflight(self, limits.host.run)?;
        check_domain(self, model.resources())?;
        request.check_shape()?;
        let required = Int4Prefix::requirements(
            request.token_count(), limits.page_tokens, model.model_identity().group_width(),
        )?;
        check_memory(
            required.preparation.kv_bytes,
            required.preparation.rope_bytes,
            required.preparation.scratch_payload_bound,
            limits.native.memory.max_kv_bytes,
            limits.native.memory.max_rope_bytes,
            limits.native.memory.max_scratch_payload_bytes,
        )?;
        if required.total_retained_bytes() > limits.native.max_retained_bytes
            || required.retained_kv.payload_bytes > limits.native.prefix.max_payload_bytes
            || required.retained_kv.metadata_bytes > limits.native.prefix.max_metadata_bytes
        {
            return Err(HostedPrefixError::Memory);
        }
        let charged_bytes = retained_bytes::<Int4Owner>(
            &request, limits.native.max_retained_bytes, limits.host.allocator_reserve_bytes,
        )?;
        let lease = self.resources().acquire_lease();
        let resident = Pending::reserve(&lease, MemoryClass::PrefixCache, charged_bytes)?;
        let kv = reserve_optional(&lease, MemoryClass::KvPages, limits.native.memory.max_kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, sum(&[
            limits.native.memory.max_rope_bytes,
            limits.native.memory.max_scratch_payload_bytes,
            limits.host.allocator_reserve_bytes,
        ])?)?;
        let package = PreparationPackage {
            request: Some(request), model: Some(model.clone()),
            resident: Some(resident), kv, scratch: Some(scratch),
            temporary: None, lease: Some(lease),
        };
        run_prefix(self, limits.host.run, cancellation, move |control| {
            let mut package = package;
            package.activate()?;
            let request = package.request.as_ref().ok_or(HostedError::CompletionMissing)?;
            let model = package.model.as_ref().ok_or(HostedError::CompletionMissing)?;
            let native = prepare_int4_prefix(
                model.weights(), &request.identity, request.input(), kernel,
                limits.page_tokens, limits.native, control,
            )?;
            if native.allocated_bytes() > limits.native.max_retained_bytes {
                return Err(HostedPrefixError::Memory);
            }
            drop(package.temporary.take());
            let request = package.request.take().ok_or(HostedError::CompletionMissing)?;
            let model = package.model.take().ok_or(HostedError::CompletionMissing)?;
            let value = Int4Retained { native, request, kernel, model, charged_bytes };
            let resident = package.resident.take().ok_or(HostedError::CompletionMissing)?;
            let retained = allocate(resident, || Ok(value))?;
            let lease = package.lease.take().ok_or(HostedError::CompletionMissing)?;
            Ok(ResidentInt4Prefix { inner: Arc::new(Int4Owner { retained, lease }) })
        })
    }

    /// Fork immutable pages, execute only the private suffix, and project an
    /// ordered unique token-id selection. An empty suffix projects the sealed
    /// prefix's final hidden state without repeating any decoder position.
    /// No model cache or native handle can escape through the output.
    pub fn execute_int8_prefix_logits(
        &self,
        prefix: &ResidentInt8Prefix,
        suffix: Vec<u32>,
        projected_token_ids: Vec<u32>,
        limits: Int8PrefixContinuationLimits,
        cancellation: CancellationToken,
    ) -> Result<HostedOutput<Int8PrefixLogits>, HostedPrefixError> {
        limits.host.validate()?;
        dispatch::preflight(self, limits.host.run)?;
        check_domain(self, prefix.resources())?;
        check_continuation_shape(&suffix, &projected_token_ids, limits.suffix_capacity)?;
        let required = prefix.inner.retained.value.native.continuation_requirements(limits.suffix_capacity)?;
        check_memory(
            required.kv_bytes, required.rope_bytes, required.scratch_payload_bound,
            limits.memory.max_kv_bytes, limits.memory.max_rope_bytes,
            limits.memory.max_scratch_payload_bytes,
        )?;
        let planned = Int8Work::for_sequence(prefix.positions(), suffix.len(), projected_token_ids.len())
            .map_err(Int8PrefixError::from)?;
        if planned.forward_positions > limits.native.max_forward_positions
            || planned.attention_pairs > limits.native.max_attention_pairs
            || !planned.projections.fits(limits.native.max_projection_work)
        {
            return Err(Int8PrefixError::from(crate::native_engine::strict_int8::StrictInt8Error::Work).into());
        }
        let lease = self.resources().acquire_lease();
        let kv = reserve_optional(&lease, MemoryClass::KvPages, limits.memory.max_kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, sum(&[
            limits.memory.max_rope_bytes,
            limits.memory.max_scratch_payload_bytes,
            vector_bytes::<u32>(suffix.capacity())?,
            limits.host.allocator_reserve_bytes,
        ])?)?;
        let output = output_claim(&lease, output_bytes::<Int8PrefixLogits>(&projected_token_ids)?, 0)?;
        let package = ContinuationPackage {
            suffix, rows: projected_token_ids, prefix: prefix.clone(), output: Some(output),
            kv, scratch: Some(scratch), temporary: None, _lease: lease,
        };
        run_prefix(self, limits.host.run, cancellation, move |control| {
            let mut package = package;
            validate_continuation(&package.suffix, &package.rows, control)?;
            package.activate()?;
            let suffix_positions = package.suffix.len();
            let prefix_positions = package.prefix.positions();
            let held = &package.prefix.inner.retained.value;
            let weights = held.model.inner.loaded.value.weight_view().map_err(Int8PrefixError::from)?;
            let mut engine = StrictInt8Engine::from_prefix(
                weights, &held.native, &held.request.identity, held.request.input(),
                held.kernel, limits.suffix_capacity, limits.memory, control,
            )?;
            let mut session = engine.prefix_session(limits.native, control).map_err(Int8PrefixError::from)?;
            session.preflight(suffix_positions, package.rows.len()).map_err(Int8PrefixError::from)?;
            for &token in &package.suffix {
                session.append(token).map_err(Int8PrefixError::from)?;
            }
            let logits = session.logits(LinearRows::Selected(&package.rows))
                .map_err(Int8PrefixError::from)?;
            let work = session.work();
            if work != planned || logits.len() != package.rows.len() {
                return Err(HostedPrefixError::WorkMismatch);
            }
            drop(session);
            drop(engine);
            package.retire_suffix();
            let result = Int8PrefixLogits {
                schema_version: 1,
                execution: INT8_PREFIX_LOGITS_EXECUTION.into(),
                retained_prefix_positions: prefix_positions,
                suffix_positions,
                projected_token_ids: std::mem::take(&mut package.rows),
                logits,
                work,
            };
            let output = package.output.take().ok_or(HostedError::CompletionMissing)?;
            let committed = output.commit()?;
            drop(package);
            Ok(GuardedOutput::new(result, committed))
        })
    }

    /// Execute a grouped-INT4 continuation with the same private-owner and
    /// physical-retirement contract as execute_int8_prefix_logits.
    pub fn execute_int4_prefix_logits(
        &self,
        prefix: &ResidentInt4Prefix,
        suffix: Vec<u32>,
        projected_token_ids: Vec<u32>,
        limits: Int4PrefixContinuationLimits,
        cancellation: CancellationToken,
    ) -> Result<HostedOutput<Int4PrefixLogits>, HostedPrefixError> {
        limits.host.validate()?;
        dispatch::preflight(self, limits.host.run)?;
        check_domain(self, prefix.resources())?;
        check_continuation_shape(&suffix, &projected_token_ids, limits.suffix_capacity)?;
        let held = &prefix.inner.retained.value;
        let required = held.native.continuation_requirements(limits.suffix_capacity)?;
        check_memory(
            required.kv_bytes, required.rope_bytes, required.scratch_payload_bound,
            limits.memory.max_kv_bytes, limits.memory.max_rope_bytes,
            limits.memory.max_scratch_payload_bytes,
        )?;
        let planned = Int4Work::for_sequence(
            held.model.model_identity().group_width(), prefix.positions(),
            suffix.len(), projected_token_ids.len(),
        ).map_err(Int4PrefixError::from)?;
        if planned.forward_positions > limits.native.max_forward_positions
            || planned.attention_pairs > limits.native.max_attention_pairs
            || !planned.projections.fits(limits.native.max_projection_work)
        {
            return Err(Int4PrefixError::from(crate::native_engine::strict_int4::StrictInt4Error::Work).into());
        }
        let lease = self.resources().acquire_lease();
        let kv = reserve_optional(&lease, MemoryClass::KvPages, limits.memory.max_kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, sum(&[
            limits.memory.max_rope_bytes,
            limits.memory.max_scratch_payload_bytes,
            vector_bytes::<u32>(suffix.capacity())?,
            limits.host.allocator_reserve_bytes,
        ])?)?;
        let output = output_claim(&lease, output_bytes::<Int4PrefixLogits>(&projected_token_ids)?, 0)?;
        let package = ContinuationPackage {
            suffix, rows: projected_token_ids, prefix: prefix.clone(), output: Some(output),
            kv, scratch: Some(scratch), temporary: None, _lease: lease,
        };
        run_prefix(self, limits.host.run, cancellation, move |control| {
            let mut package = package;
            validate_continuation(&package.suffix, &package.rows, control)?;
            package.activate()?;
            let suffix_positions = package.suffix.len();
            let prefix_positions = package.prefix.positions();
            let held = &package.prefix.inner.retained.value;
            let mut engine = StrictInt4Engine::from_prefix(
                held.model.weights(), &held.native, &held.request.identity, held.request.input(),
                held.kernel, limits.suffix_capacity, limits.memory, control,
            )?;
            let mut session = engine.prefix_session(limits.native, control).map_err(Int4PrefixError::from)?;
            session.preflight(suffix_positions, package.rows.len()).map_err(Int4PrefixError::from)?;
            for &token in &package.suffix {
                session.append(token).map_err(Int4PrefixError::from)?;
            }
            let logits = session.logits(LinearRows::Selected(&package.rows))
                .map_err(Int4PrefixError::from)?;
            let work = session.work();
            if work != planned || logits.len() != package.rows.len() {
                return Err(HostedPrefixError::WorkMismatch);
            }
            drop(session);
            drop(engine);
            package.retire_suffix();
            let result = Int4PrefixLogits {
                schema_version: 1,
                execution: INT4_PREFIX_LOGITS_EXECUTION.into(),
                retained_prefix_positions: prefix_positions,
                suffix_positions,
                projected_token_ids: std::mem::take(&mut package.rows),
                logits,
                work,
            };
            let output = package.output.take().ok_or(HostedError::CompletionMissing)?;
            let committed = output.commit()?;
            drop(package);
            Ok(GuardedOutput::new(result, committed))
        })
    }
}

fn check_domain(engine: &NlpEngine, resources: &Arc<EngineResources>) -> Result<(), HostedPrefixError> {
    if !Arc::ptr_eq(engine.resources(), resources) {
        return Err(HostedError::ResourceDomain.into());
    }
    Ok(())
}

fn vector_bytes<T>(capacity: usize) -> Result<u64, HostedPrefixError> {
    capacity.checked_mul(size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(HostedPrefixError::Memory)
}

fn retained_bytes<T>(
    request: &PrefixRequest,
    native_maximum: u64,
    allocator: u64,
) -> Result<u64, HostedPrefixError> {
    // The small Arc owner and request's actual heap capacities are additional
    // to the native retention cap. Some embedded native handle metadata is
    // conservatively counted twice; no measured-RSS claim is made.
    Ok(sum(&[
        native_maximum,
        request.heap_bytes()?,
        vector_bytes::<u8>(size_of::<T>())?,
        vector_bytes::<usize>(2)?,
        allocator,
    ])?)
}

fn output_bytes<T>(rows: &Vec<u32>) -> Result<u64, HostedPrefixError> {
    Ok(sum(&[
        vector_bytes::<u32>(rows.capacity())?,
        vector_bytes::<f32>(rows.len())?,
        vector_bytes::<u8>(size_of::<T>())?,
        256,
    ])?)
}

fn check_memory(
    kv: u64,
    rope: u64,
    scratch: u64,
    max_kv: u64,
    max_rope: u64,
    max_scratch: u64,
) -> Result<(), HostedPrefixError> {
    if kv > max_kv || rope > max_rope || scratch > max_scratch {
        return Err(HostedPrefixError::Memory);
    }
    Ok(())
}

fn check_continuation_shape(
    suffix: &[u32],
    rows: &[u32],
    suffix_capacity: usize,
) -> Result<(), HostedPrefixError> {
    if suffix.len() > suffix_capacity
        || suffix_capacity > DEFAULT_ADMITTED_CONTEXT_CAP
        || rows.is_empty()
        || rows.len() > NANBEIGE_VOCAB_SIZE
    {
        return Err(HostedPrefixError::Input);
    }
    Ok(())
}

fn validate_continuation<C: DecodeStepControl>(
    suffix: &[u32],
    rows: &[u32],
    control: &mut C,
) -> Result<(), HostedPrefixError> {
    let mut previous = None;
    for (index, &token) in suffix.iter().chain(rows).enumerate() {
        if index % 128 == 0 {
            if let Some(cause) = control.prefill_checkpoint(index) {
                return Err(HostedPrefixError::Cancelled(cause));
            }
        }
        if token as usize >= NANBEIGE_VOCAB_SIZE {
            return Err(HostedPrefixError::Input);
        }
        if index >= suffix.len() {
            if previous.is_some_and(|last| last >= token) {
                return Err(HostedPrefixError::Input);
            }
            previous = Some(token);
        }
    }
    if let Some(cause) = control.prefill_checkpoint(suffix.len() + rows.len()) {
        return Err(HostedPrefixError::Cancelled(cause));
    }
    Ok(())
}

fn reserve_optional(
    lease: &EngineLease,
    class: MemoryClass,
    bytes: u64,
) -> Result<Option<Pending>, HostedPrefixError> {
    if bytes == 0 { Ok(None) } else { Ok(Some(Pending::reserve(lease, class, bytes)?)) }
}

struct TemporaryCharges {
    _kv: Option<CommittedMemory>,
    _scratch: CommittedMemory,
}

fn commit_temporary(
    kv: Option<Pending>,
    scratch: Pending,
) -> Result<TemporaryCharges, HostedPrefixError> {
    let kv = kv.map(Pending::commit).transpose()?;
    let scratch = scratch.commit()?;
    Ok(TemporaryCharges { _kv: kv, _scratch: scratch })
}

// Keep the existing dispatcher's cancellation, panic and actual-completion
// contract. The inner Result retains prefix-specific typed errors without
// adding private material to HostedError or exposing a user engine callback.
fn run_prefix<T, F>(
    engine: &NlpEngine,
    limits: RunLimits,
    cancellation: CancellationToken,
    work: F,
) -> Result<T, HostedPrefixError>
where
    T: Send + 'static,
    F: FnOnce(&mut RunControl) -> Result<T, HostedPrefixError> + Send + 'static,
{
    dispatch::run(engine, limits, cancellation, move |control| Ok(work(control)))?
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Live;
    impl DecodeStepControl for Live {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }

    #[test]
    fn continuation_rows_are_exact_ordered_unique_and_bounded() {
        assert!(check_continuation_shape(&[], &[2, 5], 0).is_ok());
        assert!(validate_continuation(&[], &[2, 5], &mut Live).is_ok());
        assert!(validate_continuation(&[9, 3, 9], &[2, 5], &mut Live).is_ok());
        assert!(matches!(validate_continuation(&[], &[5, 2], &mut Live), Err(HostedPrefixError::Input)));
        assert!(matches!(validate_continuation(&[], &[2, 2], &mut Live), Err(HostedPrefixError::Input)));
        assert!(matches!(
            validate_continuation(&[NANBEIGE_VOCAB_SIZE as u32], &[2], &mut Live),
            Err(HostedPrefixError::Input),
        ));
        assert!(matches!(check_continuation_shape(&[1], &[2], 0), Err(HostedPrefixError::Input)));
        assert!(matches!(check_continuation_shape(&[], &[], 0), Err(HostedPrefixError::Input)));
    }

    #[test]
    fn input_validation_keeps_cancellation_cause_at_chunk_boundary() {
        struct Stop { seen: Vec<usize> }
        impl DecodeStepControl for Stop {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                panic!("prefix input validation uses prefill checkpoints")
            }
            fn prefill_checkpoint(&mut self, position: usize) -> Option<DecodeCancellationKind> {
                self.seen.push(position);
                (position == 128).then_some(DecodeCancellationKind::PollQuota)
            }
        }
        let mut control = Stop { seen: Vec::new() };
        assert!(matches!(
            validate_continuation(&[7; 256], &[2], &mut control),
            Err(HostedPrefixError::Cancelled(DecodeCancellationKind::PollQuota)),
        ));
        assert_eq!(control.seen, vec![0, 128]);
    }

    #[test]
    fn zero_suffix_payload_is_admissible_and_native_memory_is_not_rounded_up() {
        assert!(check_memory(0, 16, 32, 0, 16, 32).is_ok());
        assert!(matches!(check_memory(1, 16, 32, 0, 16, 32), Err(HostedPrefixError::Memory)));
        assert!(matches!(check_memory(0, 17, 32, 0, 16, 32), Err(HostedPrefixError::Memory)));
        assert!(matches!(check_memory(0, 16, 33, 0, 16, 32), Err(HostedPrefixError::Memory)));
        assert!(matches!(vector_bytes::<u32>(usize::MAX), Err(HostedPrefixError::Memory)));
    }

    #[test]
    fn owner_handles_cross_blocking_boundaries_without_exposing_native_storage() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<ResidentInt8Prefix>();
        send_sync::<ResidentInt4Prefix>();
    }
}
