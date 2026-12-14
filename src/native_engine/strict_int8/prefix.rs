//! Explicitly prepared, private immutable INT8 prefixes.
//!
//! Execute exact keyed tokens through the real materialized decoder. Imported
//! continuations share completed BF16 state and own independent suffixes.

use std::sync::Arc;
use super::*;
use crate::execution_identity::ExecutionIdentity;
use crate::native_engine::{
    generation::quantized,
    kv::{KvPrefix, KvPrefixBudget, KvPrefixError, KvPrefixRequirements},
    prefix::{PrefixError, PrefixInput, PrefixKey, PrefixRoute},
};

#[derive(Debug)]
pub enum Int8PrefixError {
    Authority(PrefixError), Native(StrictInt8Error), Storage(KvPrefixError),
    ModelIdentity, Memory, Cancelled(DecodeCancellationKind),
}
impl fmt::Display for Int8PrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Authority(error) => write!(f, "INT8 prefix authority refused: {error}"),
            Self::Native(error) => write!(f, "INT8 prefix execution refused: {error}"),
            Self::Storage(error) => write!(f, "INT8 prefix storage refused: {error}"),
            Self::ModelIdentity => f.write_str("INT8 prefix does not match the materialized model"),
            Self::Memory => f.write_str("INT8 prefix retained memory budget exceeded"),
            Self::Cancelled(_) => f.write_str("INT8 prefix operation cancelled"),
        }
    }
}
impl Error for Int8PrefixError {}
impl From<PrefixError> for Int8PrefixError {
    fn from(error: PrefixError) -> Self {
        match error { PrefixError::Cancelled(cause) => Self::Cancelled(cause), other => Self::Authority(other) }
    }
}
impl From<StrictInt8Error> for Int8PrefixError {
    fn from(error: StrictInt8Error) -> Self {
        match error { StrictInt8Error::Cancelled(cause) => Self::Cancelled(cause), other => Self::Native(other) }
    }
}
impl From<KvPrefixError> for Int8PrefixError {
    fn from(error: KvPrefixError) -> Self {
        match error { KvPrefixError::Cancelled(cause) => Self::Cancelled(cause), other => Self::Storage(other) }
    }
}

/// Simultaneous preparation and retained payload. Weights, caller inputs,
/// allocator bookkeeping and hosted task overhead have separate authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8PrefixMemoryRequirement {
    pub preparation: Int8MemoryRequirement,
    pub retained_kv: KvPrefixRequirements,
    pub retained_hidden_bytes: u64,
    pub retained_metadata_bytes: u64,
}
impl Int8PrefixMemoryRequirement {
    /// Saturation makes even a caller-modified quote conservatively bounded.
    pub fn total_retained_bytes(self) -> u64 {
        self.retained_kv.total_bytes().saturating_add(self.retained_hidden_bytes)
            .saturating_add(self.retained_metadata_bytes)
    }
    pub fn peak_bytes(self) -> u64 {
        self.total_retained_bytes().saturating_add(self.preparation.kv_bytes)
            .saturating_add(self.preparation.rope_bytes)
            .saturating_add(self.preparation.scratch_payload_bound)
    }
    fn check(self, budget: Int8PrefixBudget) -> Result<(), Int8PrefixError> {
        self.preparation.check(budget.memory)?;
        if self.retained_kv.payload_bytes > budget.prefix.max_payload_bytes
            || self.retained_kv.metadata_bytes > budget.prefix.max_metadata_bytes
            || self.total_retained_bytes() > budget.max_retained_bytes {
            return Err(Int8PrefixError::Memory);
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Int8PrefixBudget {
    pub native: Int8RunBudget,
    pub memory: Int8MemoryBudget,
    pub prefix: KvPrefixBudget,
    pub max_retained_bytes: u64,
}
struct PrefixState {
    key: PrefixKey, kv: KvPrefix, hidden: Vec<Bf16>,
    kernel: Int8KernelKind, work: Int8Work,
    requirement: Int8PrefixMemoryRequirement, allocated_bytes: u64,
}

/// Owner-retained prompt state. Only real native preparation constructs this
/// handle. It exposes no mutable pages, token digest, or serialization.
#[derive(Clone)]
pub struct Int8Prefix(Arc<PrefixState>);
impl fmt::Debug for Int8Prefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8Prefix")
            .field("positions", &self.positions())
            .field("allocated_bytes", &self.allocated_bytes()).finish_non_exhaustive()
    }
}

impl Int8Prefix {
    pub fn requirements(positions: usize, page_tokens: usize)
        -> Result<Int8PrefixMemoryRequirement, Int8PrefixError> {
        Ok(Int8PrefixMemoryRequirement {
            preparation: Int8MemoryRequirement::for_context(positions)?,
            retained_kv: KvPrefix::requirements(positions, page_tokens)?,
            retained_hidden_bytes: (H * size_of::<Bf16>()) as u64,
            retained_metadata_bytes: (size_of::<PrefixState>() + 2 * size_of::<usize>()) as u64,
        })
    }
    pub fn positions(&self) -> usize { self.0.key.token_count() }
    pub fn preparation_work(&self) -> Int8Work { self.0.work }
    pub fn memory_requirements(&self) -> Int8PrefixMemoryRequirement { self.0.requirement }
    pub fn allocated_bytes(&self) -> u64 { self.0.allocated_bytes }

    /// Shared pages are retained by the prefix owner. This quote prices only
    /// private KV plus full-context RoPE and attention scratch.
    pub fn continuation_requirements(&self, suffix_capacity: usize)
        -> Result<Int8MemoryRequirement, Int8PrefixError> {
        let context = self.positions().checked_add(suffix_capacity)
            .ok_or(StrictInt8Error::Context)?;
        let mut required = Int8MemoryRequirement::for_context(context)?;
        required.kv_bytes = u64::try_from(suffix_capacity).ok()
            .and_then(|n| n.checked_mul(KV_BYTES_PER_TOKEN as u64))
            .ok_or(StrictInt8Error::Memory)?;
        Ok(required)
    }

    pub(super) fn session_hidden<C: DecodeStepControl>(&self, kernel: Int8KernelKind, control: &mut C)
        -> Result<Vec<Bf16>, StrictInt8Error> {
        if self.0.kernel != kernel || self.0.hidden.len() != H {
            return Err(StrictInt8Error::Prefix);
        }
        poll(control)?;
        let mut hidden = filled(H, Bf16::from_bits(0))?;
        hidden.copy_from_slice(&self.0.hidden);
        poll(control)?;
        Ok(hidden)
    }
}

/// Execute and seal exactly these tokens under the caller's original control.
/// All work and simultaneous preparation/retention memory are admitted first.
#[allow(clippy::too_many_arguments)]
pub fn prepare_int8_prefix<C: DecodeStepControl>(
    weights: Int8WeightView<'_>, identity: &ExecutionIdentity, input: PrefixInput<'_>,
    kernel: Int8Kernel, page_tokens: usize, budget: Int8PrefixBudget, control: &mut C,
) -> Result<Int8Prefix, Int8PrefixError> {
    let key = PrefixKey::for_prefill(identity, PrefixRoute::strict_int8(kernel),
        input, input.tokens.len(), control)?;
    quantized::check_model(identity, weights.artifact_identity())
        .map_err(|_| Int8PrefixError::ModelIdentity)?;
    let requirement = Int8Prefix::requirements(input.tokens.len(), page_tokens)?;
    requirement.check(budget)?;
    let expected = Int8Work::for_sequence(0, input.tokens.len(), 0)?;
    check_work(expected, budget.native)?;
    poll(control)?;
    let mut engine = StrictInt8Engine::new(weights.with_kernel(kernel), input.tokens.len(), budget.memory)?;
    let mut session = engine.session(budget.native, control)?;
    session.preflight(input.tokens.len(), 0)?;
    for &token in input.tokens { session.append(token)?; }
    if session.position()? != input.tokens.len() || session.work() != expected {
        return Err(StrictInt8Error::Boundary.into());
    }

    let kv = KvPrefix::capture(&session.engine.cache, page_tokens, budget.prefix, &mut *session.control)?;
    let hidden = session.hidden.take().ok_or(StrictInt8Error::EmptyHidden)?;
    if hidden.len() != H { return Err(StrictInt8Error::Boundary.into()); }
    finite(&hidden)?;
    let hidden_bytes = u64::try_from(hidden.capacity()).ok()
        .and_then(|n| n.checked_mul(size_of::<Bf16>() as u64))
        .ok_or(Int8PrefixError::Memory)?;
    let allocated_bytes = kv.memory_requirements().total_bytes()
        .checked_add(hidden_bytes).and_then(|n| n.checked_add(requirement.retained_metadata_bytes))
        .ok_or(Int8PrefixError::Memory)?;
    if allocated_bytes > budget.max_retained_bytes { return Err(Int8PrefixError::Memory); }
    poll(session.control)?;
    let prefix = Int8Prefix(Arc::new(PrefixState {
        key, kv, hidden, kernel: kernel.kind(), work: expected, requirement, allocated_bytes,
    }));
    drop(session);
    drop(engine);
    poll(control)?;
    Ok(prefix)
}

fn check_work(work: Int8Work, budget: Int8RunBudget) -> Result<(), StrictInt8Error> {
    if work.forward_positions > budget.max_forward_positions
        || work.attention_pairs > budget.max_attention_pairs
        || !work.projections.fits(budget.max_projection_work) {
        return Err(StrictInt8Error::Work);
    }
    Ok(())
}

impl<'weights> StrictInt8Engine<'weights> {
    /// Closed generation drivers must bind their full prompt to the imported
    /// prefix before opening a session. A matching length is insufficient:
    /// authenticate exact tokens, roles, namespace, identity and kernel route.
    pub(crate) fn validate_prefix_input<C: DecodeStepControl>(
        &self, identity: &ExecutionIdentity, input: PrefixInput<'_>, control: &mut C,
    ) -> Result<usize, StrictInt8Error> {
        let prefix = self.prefix.as_ref().ok_or(StrictInt8Error::Prefix)?;
        let positions = prefix.positions();
        if self.state.active || self.state.poisoned {
            return Err(StrictInt8Error::EngineUnavailable);
        }
        if self.cache.prefix_positions() != positions || !self.cache.all_slots_have_len(positions) {
            return Err(StrictInt8Error::Cache);
        }
        let kernel = Int8Kernel::detect(self.weights.kernel_kind()).map_err(|_| StrictInt8Error::Prefix)?;
        prefix.0.key.check(identity, PrefixRoute::strict_int8(kernel), input,
            self.cache.capacity_positions(), control).map_err(|error| match error {
                PrefixError::Cancelled(cause) => StrictInt8Error::Cancelled(cause),
                _ => StrictInt8Error::Prefix,
            })?;
        Ok(positions)
    }

    /// Revalidate authority before allocation, retain shared immutable state,
    /// and allocate only the continuation's private KV capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn from_prefix<C: DecodeStepControl>(
        weights: Int8WeightView<'weights>, prefix: &Int8Prefix,
        identity: &ExecutionIdentity, input: PrefixInput<'_>, kernel: Int8Kernel,
        suffix_capacity: usize, memory: Int8MemoryBudget, control: &mut C,
    ) -> Result<Self, Int8PrefixError> {
        let required = prefix.continuation_requirements(suffix_capacity)?;
        let context = prefix.positions().checked_add(suffix_capacity).ok_or(StrictInt8Error::Context)?;
        prefix.0.key.check(identity, PrefixRoute::strict_int8(kernel), input, context, control)?;
        quantized::check_model(identity, weights.artifact_identity())
            .map_err(|_| Int8PrefixError::ModelIdentity)?;
        required.check(memory)?;
        poll(control)?;
        let cache = KvCache::try_with_prefix(&prefix.0.kv, suffix_capacity)
            .map_err(|_| StrictInt8Error::Allocation)?;
        if cache.allocation().map_err(|_| StrictInt8Error::Cache)?.private_payload_bytes > memory.max_kv_bytes {
            return Err(StrictInt8Error::Memory.into());
        }
        let engine = Self {
            weights: weights.with_kernel(kernel), cache,
            rope: RopeTablesF32::nanbeige(context).map_err(|_| StrictInt8Error::Rope)?,
            activation: ActivationBuffer::try_new(I).map_err(StrictInt8Error::from)?,
            workspace: DecoderWorkspace::try_new(context).map_err(|_| StrictInt8Error::Allocation)?,
            state: RunState::default(), prefix: Some(prefix.clone()),
            projection: Mutex::new(None),
        };
        poll(control)?;
        Ok(engine)
    }
}

