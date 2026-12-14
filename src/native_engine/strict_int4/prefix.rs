//! Explicitly prepared, private immutable INT4 prefixes.
//!
//! Preparation executes the exact keyed tokens through the real decoder.
//! Import shares only completed BF16 pages and the final hidden state; each
//! continuation owns its own suffix storage, work ledger, and cancellation.

use std::sync::Arc;
use super::*;
use crate::execution_identity::ExecutionIdentity;
use crate::native_engine::{
    generation::grouped_int4,
    kv::{KvPrefix, KvPrefixBudget, KvPrefixError, KvPrefixRequirements},
    prefix::{PrefixError, PrefixInput, PrefixKey, PrefixRoute},
};

#[derive(Debug)]
pub enum Int4PrefixError {
    Authority(PrefixError),
    Native(StrictInt4Error),
    Storage(KvPrefixError),
    ModelIdentity,
    Memory,
    Cancelled(DecodeCancellationKind),
}
impl fmt::Display for Int4PrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Authority(error) => write!(f, "INT4 prefix authority refused: {error}"),
            Self::Native(error) => write!(f, "INT4 prefix execution refused: {error}"),
            Self::Storage(error) => write!(f, "INT4 prefix storage refused: {error}"),
            Self::ModelIdentity => f.write_str("INT4 prefix does not match the materialized model"),
            Self::Memory => f.write_str("INT4 prefix retained memory budget exceeded"),
            Self::Cancelled(_) => f.write_str("INT4 prefix operation cancelled"),
        }
    }
}
impl Error for Int4PrefixError {}
impl From<PrefixError> for Int4PrefixError {
    fn from(error: PrefixError) -> Self {
        match error { PrefixError::Cancelled(cause) => Self::Cancelled(cause), other => Self::Authority(other) }
    }
}
impl From<StrictInt4Error> for Int4PrefixError {
    fn from(error: StrictInt4Error) -> Self {
        match error { StrictInt4Error::Cancelled(cause) => Self::Cancelled(cause), other => Self::Native(other) }
    }
}
impl From<KvPrefixError> for Int4PrefixError {
    fn from(error: KvPrefixError) -> Self {
        match error { KvPrefixError::Cancelled(cause) => Self::Cancelled(cause), other => Self::Storage(other) }
    }
}

/// Preparation and retained state coexist while the completed KV is sealed.
/// Weights, caller input, allocator bookkeeping and hosted task overhead are
/// separate. The retained charge survives every clone and private fork.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4PrefixMemoryRequirement {
    pub preparation: Int4MemoryRequirement,
    pub retained_kv: KvPrefixRequirements,
    pub retained_hidden_bytes: u64,
    pub retained_metadata_bytes: u64,
}
impl Int4PrefixMemoryRequirement {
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
    fn check(self, budget: Int4PrefixBudget) -> Result<(), Int4PrefixError> {
        self.preparation.check(budget.memory)?;
        if self.retained_kv.payload_bytes > budget.prefix.max_payload_bytes
            || self.retained_kv.metadata_bytes > budget.prefix.max_metadata_bytes
            || self.total_retained_bytes() > budget.max_retained_bytes {
            return Err(Int4PrefixError::Memory);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Int4PrefixBudget {
    pub native: Int4RunBudget,
    pub memory: Int4MemoryBudget,
    pub prefix: KvPrefixBudget,
    pub max_retained_bytes: u64,
}

struct PrefixState {
    key: PrefixKey,
    kv: KvPrefix,
    hidden: Vec<Bf16>,
    kernel: Int8KernelKind,
    group_width: usize,
    work: Int4Work,
    requirement: Int4PrefixMemoryRequirement,
    allocated_bytes: u64,
}

/// Owner-retained completed prompt state. Cloning shares immutable storage.
/// There is no public constructor from arbitrary KV, no serialization, and no
/// public key/token digest. Hosted callers retain this inside a charged owner.
#[derive(Clone)]
pub struct Int4Prefix(Arc<PrefixState>);

impl fmt::Debug for Int4Prefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int4Prefix")
            .field("positions", &self.positions())
            .field("allocated_bytes", &self.allocated_bytes())
            .finish_non_exhaustive()
    }
}
impl Int4Prefix {
    pub fn requirements(positions: usize, page_tokens: usize, group_width: usize)
        -> Result<Int4PrefixMemoryRequirement, Int4PrefixError> {
        Ok(Int4PrefixMemoryRequirement {
            preparation: Int4MemoryRequirement::for_context(positions, group_width)?,
            retained_kv: KvPrefix::requirements(positions, page_tokens)?,
            retained_hidden_bytes: (H * size_of::<Bf16>()) as u64,
            // PrefixState has no over-aligned fields. Include the Arc counters;
            // KvPrefix quotes its separate page owner and table independently.
            retained_metadata_bytes: (size_of::<PrefixState>() + 2 * size_of::<usize>()) as u64,
        })
    }
    pub fn positions(&self) -> usize { self.0.key.token_count() }
    pub fn preparation_work(&self) -> Int4Work { self.0.work }
    pub fn memory_requirements(&self) -> Int4PrefixMemoryRequirement { self.0.requirement }
    pub fn allocated_bytes(&self) -> u64 { self.0.allocated_bytes }

    /// Immutable payload is already retained by this handle. Allocate only a
    /// private suffix, with RoPE and attention scratch for the full context.
    pub fn continuation_requirements(&self, suffix_capacity: usize)
        -> Result<Int4MemoryRequirement, Int4PrefixError> {
        let context = self.positions().checked_add(suffix_capacity)
            .ok_or(StrictInt4Error::Context)?;
        let mut required = Int4MemoryRequirement::for_context(context, self.0.group_width)?;
        required.kv_bytes = u64::try_from(suffix_capacity).ok()
            .and_then(|n| n.checked_mul(KV_BYTES_PER_TOKEN as u64))
            .ok_or(StrictInt4Error::Memory)?;
        Ok(required)
    }

    pub(super) fn session_hidden<C: DecodeStepControl>(&self, kernel: Int8KernelKind, control: &mut C)
        -> Result<Vec<Bf16>, StrictInt4Error> {
        if self.0.kernel != kernel || self.0.hidden.len() != H {
            return Err(StrictInt4Error::Prefix);
        }
        poll(control)?;
        let mut hidden = filled(H, Bf16::from_bits(0))?;
        hidden.copy_from_slice(&self.0.hidden);
        poll(control)?;
        Ok(hidden)
    }
}

/// Execute and seal the exact supplied tokens. The complete native work,
/// preparation payload, immutable pages, hidden state and metadata are
/// admitted before allocating the decoder or starting its first forward.
#[allow(clippy::too_many_arguments)]
pub fn prepare_int4_prefix<C: DecodeStepControl>(
    weights: &Int4ModelWeights,
    identity: &ExecutionIdentity,
    input: PrefixInput<'_>,
    kernel: PackedInt4Kernel,
    page_tokens: usize,
    budget: Int4PrefixBudget,
    control: &mut C,
) -> Result<Int4Prefix, Int4PrefixError> {
    let route = PrefixRoute::strict_int4(weights.group_width(), kernel)?;
    let key = PrefixKey::for_prefill(identity, route, input, input.tokens.len(), control)?;
    grouped_int4::check_model(identity, weights.group_width(), weights.identity())
        .map_err(|_| Int4PrefixError::ModelIdentity)?;
    let requirement = Int4Prefix::requirements(input.tokens.len(), page_tokens, weights.group_width())?;
    requirement.check(budget)?;
    let expected = Int4Work::for_sequence(weights.group_width(), 0, input.tokens.len(), 0)?;
    check_work(expected, budget.native)?;
    poll(control)?;
    let mut engine = StrictInt4Engine::new(weights, input.tokens.len(), budget.memory)?.with_kernel(kernel);
    let mut session = engine.session(budget.native, control)?;
    session.preflight(input.tokens.len(), 0)?;
    for &token in input.tokens { session.append(token)?; }
    if session.position()? != input.tokens.len() || session.work() != expected {
        return Err(StrictInt4Error::Boundary.into());
    }
    let kv = KvPrefix::capture(&session.engine.cache, page_tokens, budget.prefix, &mut *session.control)?;
    let hidden = session.hidden.take().ok_or(StrictInt4Error::EmptyHidden)?;
    if hidden.len() != H { return Err(StrictInt4Error::Boundary.into()); }
    finite(&hidden)?;
    let hidden_bytes = u64::try_from(hidden.capacity()).ok()
        .and_then(|n| n.checked_mul(size_of::<Bf16>() as u64))
        .ok_or(Int4PrefixError::Memory)?;
    let allocated_bytes = kv.memory_requirements().total_bytes()
        .checked_add(hidden_bytes).and_then(|n| n.checked_add(requirement.retained_metadata_bytes))
        .ok_or(Int4PrefixError::Memory)?;
    if allocated_bytes > budget.max_retained_bytes { return Err(Int4PrefixError::Memory); }
    poll(session.control)?;
    let prefix = Int4Prefix(Arc::new(PrefixState {
        key, kv, hidden, kernel: kernel.kind(), group_width: weights.group_width(),
        work: expected, requirement, allocated_bytes,
    }));
    drop(session);
    drop(engine);
    poll(control)?;
    Ok(prefix)
}

fn check_work(work: Int4Work, budget: Int4RunBudget) -> Result<(), StrictInt4Error> {
    if work.forward_positions > budget.max_forward_positions
        || work.attention_pairs > budget.max_attention_pairs
        || !work.projections.fits(budget.max_projection_work) {
        return Err(StrictInt4Error::Work);
    }
    Ok(())
}

impl<'weights> StrictInt4Engine<'weights> {
    /// Authenticate the current generation plan against the imported prefix,
    /// including its exact role/namespace/key and current kernel/group route.
    /// Matching position counts alone never authorize reuse of private KV.
    pub(crate) fn validate_prefix_input<C: DecodeStepControl>(
        &self, identity: &ExecutionIdentity, input: PrefixInput<'_>, control: &mut C,
    ) -> Result<usize, StrictInt4Error> {
        let prefix = self.prefix.as_ref().ok_or(StrictInt4Error::Prefix)?;
        let positions = prefix.positions();
        if self.state.active || self.state.poisoned {
            return Err(StrictInt4Error::EngineUnavailable);
        }
        if self.cache.prefix_positions() != positions || !self.cache.all_slots_have_len(positions) {
            return Err(StrictInt4Error::Cache);
        }
        let route = PrefixRoute::strict_int4(self.weights.group_width(), self.kernel)
            .map_err(|_| StrictInt4Error::Prefix)?;
        prefix.0.key.check(identity, route, input, self.cache.capacity_positions(), control)
            .map_err(|error| match error {
                PrefixError::Cancelled(cause) => StrictInt4Error::Cancelled(cause),
                _ => StrictInt4Error::Prefix,
            })?;
        Ok(positions)
    }

    /// Authenticate before allocation and share immutable pages without
    /// copying their final partial page. Logical positions include the prefix;
    /// fresh session work counts only newly executed forwards/projections.
    #[allow(clippy::too_many_arguments)]
    pub fn from_prefix<C: DecodeStepControl>(
        weights: &'weights Int4ModelWeights,
        prefix: &Int4Prefix,
        identity: &ExecutionIdentity,
        input: PrefixInput<'_>,
        kernel: PackedInt4Kernel,
        suffix_capacity: usize,
        memory: Int4MemoryBudget,
        control: &mut C,
    ) -> Result<Self, Int4PrefixError> {
        let required = prefix.continuation_requirements(suffix_capacity)?;
        let context = prefix.positions().checked_add(suffix_capacity).ok_or(StrictInt4Error::Context)?;
        prefix.0.key.check(identity, PrefixRoute::strict_int4(weights.group_width(), kernel)?,
            input, context, control)?;
        grouped_int4::check_model(identity, weights.group_width(), weights.identity())
            .map_err(|_| Int4PrefixError::ModelIdentity)?;
        required.check(memory)?;
        poll(control)?;
        let cache = KvCache::try_with_prefix(&prefix.0.kv, suffix_capacity)
            .map_err(|_| StrictInt4Error::Allocation)?;
        if cache.allocation().map_err(|_| StrictInt4Error::Cache)?.private_payload_bytes > memory.max_kv_bytes {
            return Err(StrictInt4Error::Memory.into());
        }
        let engine = Self {
            weights, cache,
            rope: RopeTablesF32::nanbeige(context).map_err(|_| StrictInt4Error::Rope)?,
            activation: ActivationBuffer::try_new(I).map_err(StrictInt4Error::from)?,
            workspace: DecoderWorkspace::try_new(context).map_err(|_| StrictInt4Error::Allocation)?,
            unpack: filled(weights.group_width(), 0_i8)?,
            kernel, state: RunState::default(), prefix: Some(prefix.clone()),
            projection: Mutex::new(None),
        };
        poll(control)?;
        Ok(engine)
    }
}

