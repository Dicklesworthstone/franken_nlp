//! Explicit layer-major prompt execution on the existing grouped-INT4 session.
//!
//! Bounded prompt morsels share packed group reductions. Attention appends
//! ONE token's K/V before attending to precisely that prefix. Both loop passes
//! and post-pass norms use LoopRunner; no cache is prefilled with future rows.
//! Limits declare additional workspace, not a host memory permit or speed claim.
//! Per-row norms and attention reuse the engine's admitted rails. Prompt hidden
//! rows and batch projection outputs are admitted once and reused across all
//! layers and morsels, without changing the grouped reduction order.
use super::*;
use crate::native_engine::{attention::eager_gqa_attention_in_place_prefix_with_scratch,
    layer::NANBEIGE_Q_PROJECTION_SIZE as Q,
    looprun::GroupLayerExecutor, portable_int8::int4::batch::MAX_INT4_BATCH_ROWS};

pub const INT4_LAYER_MAJOR_PREFILL_VERSION: &str = "grouped-int4-layer-major-causal-prefill-v1";

#[derive(Clone, Copy, Debug)]
pub struct Int4PrefillLimits {
    /// Simultaneous prompt rows, 1..=64; longer prompts use finite morsels.
    pub max_batch_rows: usize,
    /// Additional payload, on top of Int4MemoryRequirement. The existing
    /// engine owns one group-unpacking buffer, independent of prompt rows.
    pub max_extra_scratch_bytes: u64,
}
impl Int4PrefillLimits {
    pub fn required_extra_scratch_bytes(rows: usize) -> Result<u64, StrictInt4Error> {
        if rows == 0 || rows > MAX_INT4_BATCH_ROWS { return Err(StrictInt4Error::Memory); }
        // Conservative bound for simultaneously live BF16 rails, activation
        // bytes, descriptors and finite projection tiles. Allocator slack,
        // model, KV, RoPE and attention scratch remain separately priced.
        // Retained projection/hidden BF16 payload per row is
        // 2 * (Q + 2*K + 2*H + 2*I), plus I activation bytes and descriptors.
        // All rails now coexist, still strictly inside this existing bound.
        (rows as u64).checked_mul((32 * I * std::mem::size_of::<f32>() + 4096) as u64)
            .ok_or(StrictInt4Error::Memory)
    }
    pub fn validate(self) -> Result<u64, StrictInt4Error> {
        let bytes = Self::required_extra_scratch_bytes(self.max_batch_rows)?;
        if bytes > self.max_extra_scratch_bytes { return Err(StrictInt4Error::Memory); }
        Ok(bytes)
    }
}

/// Q/K/V and gate/up remain distinct until their consumers finish. Only the
/// attention-output and down rails share storage, after residual consumption.
/// A short morsel borrows exact active prefixes; stale tail rows stay private.
pub(super) struct PrefillProjectionWorkspace {
    query: Vec<Bf16>, key: Vec<Bf16>, value: Vec<Bf16>,
    update: Vec<Bf16>, gate: Vec<Bf16>, up: Vec<Bf16>,
    capacity: usize,
}
pub(super) struct PrefillProjectionRows<'a> {
    pub(super) query: &'a mut [Bf16], pub(super) key: &'a mut [Bf16], pub(super) value: &'a mut [Bf16],
    pub(super) update: &'a mut [Bf16], pub(super) gate: &'a mut [Bf16], pub(super) up: &'a mut [Bf16],
}
impl PrefillProjectionWorkspace {
    pub(super) fn try_new(capacity: usize) -> Result<Self, StrictInt4Error> {
        if capacity == 0 || capacity > MAX_INT4_BATCH_ROWS { return Err(StrictInt4Error::Memory); }
        let rail = |width: usize| {
            let length = capacity.checked_mul(width).ok_or(StrictInt4Error::Memory)?;
            filled(length, Bf16::from_bits(0))
        };
        Ok(Self { query: rail(Q)?, key: rail(K)?, value: rail(K)?,
            update: rail(H)?, gate: rail(I)?, up: rail(I)?, capacity })
    }
    pub(super) fn active(&mut self, rows: usize) -> Result<PrefillProjectionRows<'_>, StrictInt4Error> {
        if rows == 0 || rows > self.capacity { return Err(StrictInt4Error::Boundary); }
        Ok(PrefillProjectionRows { query: &mut self.query[..rows * Q],
            key: &mut self.key[..rows * K], value: &mut self.value[..rows * K],
            update: &mut self.update[..rows * H], gate: &mut self.gate[..rows * I],
            up: &mut self.up[..rows * I] })
    }
}

fn hidden_workspace(capacity: usize) -> Result<Vec<Vec<Bf16>>, StrictInt4Error> {
    if capacity == 0 || capacity > MAX_INT4_BATCH_ROWS { return Err(StrictInt4Error::Memory); }
    let mut hidden = Vec::new();
    hidden.try_reserve_exact(capacity).map_err(|_| StrictInt4Error::Allocation)?;
    for _ in 0..capacity { hidden.push(filled(H, Bf16::from_bits(0))?); }
    Ok(hidden)
}

impl<C: DecodeStepControl> Int4Session<'_, '_, C> {
    /// Admit the ENTIRE exact prompt before mutation, including continuation
    /// from a complete prefix. Once execution starts, errors poison the normal
    /// session; Drop clears all 44 slots without refunding performed work.
    pub fn append_layer_major(&mut self, tokens: &[u32], limits: Int4PrefillLimits)
        -> Result<(), StrictInt4Error> {
        check_tokens(tokens)?;
        limits.validate()?;
        if self.engine.projection.get_mut().map_err(|_| StrictInt4Error::ProjectionExecutor)?
            .as_ref().is_some_and(|executor| limits.max_batch_rows > executor.max_batch_rows()) {
            return Err(StrictInt4Error::ProjectionExecutor);
        }
        self.preflight(tokens.len(), 0)?;
        let capacity = tokens.len().min(limits.max_batch_rows);
        let mut activations = Vec::new();
        activations.try_reserve_exact(capacity).map_err(|_| StrictInt4Error::Allocation)?;
        for _ in 0..capacity { activations.push(ActivationBuffer::try_new(I)?); }
        let mut projected = PrefillProjectionWorkspace::try_new(capacity)?;
        let mut hidden = hidden_workspace(capacity)?;
        for chunk in tokens.chunks(limits.max_batch_rows) {
            let start = self.position()?;
            let bound = self.preflight(chunk.len(), 0)?;
            self.remaining_positions -= bound.forward_positions;
            self.remaining_attention -= bound.attention_pairs;
            self.engine.state.poisoned = true;
            self.hidden = None;
            poll(self.control)?;
            for (&token, row) in chunk.iter().zip(&mut hidden) {
                poll(self.control)?;
                let source = self.engine.weights.embeddings.row(token as usize).map_err(|_| StrictInt4Error::Input)?;
                row.copy_from_slice(source); finite(row)?;
            }
            let runner = LoopRunner::from_layer_weights(&self.engine.weights.layers);
            let mut executor = PrefillExecutor {
                final_norm: &self.engine.weights.final_norm, rope: &self.engine.rope,
                cache: &mut self.engine.cache, activations: &mut activations[..chunk.len()],
                workspace: &mut self.engine.workspace, projected: &mut projected,
                unpack: &mut self.engine.unpack, kernel: self.engine.kernel,
                projection: self.engine.projection.get_mut().map_err(|_| StrictInt4Error::ProjectionExecutor)?,
                ledger: &mut self.ledger, control: &mut *self.control,
                start, rows: chunk.len(), completed: 0, norms: 0,
            };
            runner.run_group(&mut executor, &mut hidden)?;
            if executor.completed != KV_SLOT_COUNT || executor.norms != 2 { return Err(StrictInt4Error::Boundary); }
            if !executor.cache.all_slots_have_len(start + chunk.len()) { return Err(StrictInt4Error::Cache); }
            let last = hidden.get(chunk.len() - 1).ok_or(StrictInt4Error::EmptyHidden)?;
            finite(last)?; poll(self.control)?;
            self.work.forward_positions = self.work.forward_positions.checked_add(bound.forward_positions).ok_or(StrictInt4Error::Work)?;
            self.work.attention_pairs = self.work.attention_pairs.checked_add(bound.attention_pairs).ok_or(StrictInt4Error::Work)?;
            self.engine.state.poisoned = false;
        }
        // Transfer the final active row's existing allocation into decode;
        // inactive tail rows and all intermediate states remain private.
        self.hidden = Some(hidden.swap_remove((tokens.len() - 1) % limits.max_batch_rows));
        Ok(())
    }
    /// Project only the final prompt position, including at morsel boundaries.
    /// Selected rows stay a real lm-head slice; no intermediate head is run.
    pub fn prefill_layer_major(&mut self, tokens: &[u32], rows: LinearRows<'_>, limits: Int4PrefillLimits)
        -> Result<Vec<f32>, StrictInt4Error> {
        check_tokens(tokens)?;
        limits.validate()?;
        self.preflight(tokens.len(), rows.checked_count(V)?)?;
        self.append_layer_major(tokens, limits)?;
        self.logits(rows)
    }
}
fn check_tokens(tokens: &[u32]) -> Result<(), StrictInt4Error> {
    if tokens.is_empty() || tokens.iter().any(|&id| id as usize >= V) { Err(StrictInt4Error::Input) } else { Ok(()) }
}

struct PrefillExecutor<'a, 'executor, C> {
    final_norm: &'a [Bf16], rope: &'a RopeTablesF32, cache: &'a mut KvCache,
    activations: &'a mut [ActivationBuffer], workspace: &'a mut DecoderWorkspace,
    projected: &'a mut PrefillProjectionWorkspace,
    unpack: &'a mut [i8], kernel: PackedInt4Kernel,
    projection: &'a mut Option<&'executor mut (dyn Int4ProjectionExecutor + 'executor)>,
    ledger: &'a mut ProjectionLedger, control: &'a mut C,
    start: usize, rows: usize, completed: usize, norms: usize,
}
impl<C: DecodeStepControl> GroupLayerExecutor<Int4Layer> for PrefillExecutor<'_, '_, C> {
    type HiddenGroup = Vec<Vec<Bf16>>;
    type Error = StrictInt4Error;
    fn layer_group(&mut self, binding: &LayerBinding<'_, Int4Layer>, hidden: &mut Self::HiddenGroup)
        -> Result<(), Self::Error> {
        if slot_for(binding.loop_index(), binding.layer_index()) != Some(binding.kv_slot())
            || binding.kv_slot() != self.completed { return Err(StrictInt4Error::Boundary); }
        let hidden = hidden.get_mut(..self.rows).ok_or(StrictInt4Error::Boundary)?;
        if hidden.iter().any(|row| row.len() != H) { return Err(StrictInt4Error::Boundary); }
        let layer = binding.weights();
        let projection = |kind| Int4ProjectionOp::Layer { layer: binding.layer_index(), kind };
        encode_norms(hidden, &layer.norm1, self.activations, &mut self.workspace.normalized, self.control)?;
        let rails = self.projected.active(self.rows)?;
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::Query), &layer.q,
            self.activations, LinearRows::All, rails.query, self.unpack, self.kernel, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::Key), &layer.k,
            self.activations, LinearRows::All, rails.key, self.unpack, self.kernel, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::Value), &layer.v,
            self.activations, LinearRows::All, rails.value, self.unpack, self.kernel, self.ledger, self.control)?;
        attend_rows(rails.query, rails.key, rails.value, self.rows, self.start,
            binding.kv_slot(), self.rope, self.cache, &mut self.workspace.attention, self.control)?;
        for (input, row) in self.activations.iter_mut().zip(rails.query.chunks_exact(Q)) { input.encode_bf16(row)?; }
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::AttentionOutput), &layer.o,
            self.activations, LinearRows::All, rails.update, self.unpack, self.kernel, self.ledger, self.control)?;
        for (row, update) in hidden.iter_mut().zip(rails.update.chunks_exact(H)) {
            poll(self.control)?;
            residual_add_f32_cast_back_in_place(row, update).map_err(|_| StrictInt4Error::Primitive)?;
            finite(row)?;
        }
        encode_norms(hidden, &layer.norm2, self.activations, &mut self.workspace.normalized, self.control)?;
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::Gate), &layer.gate,
            self.activations, LinearRows::All, rails.gate, self.unpack, self.kernel, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::Up), &layer.up,
            self.activations, LinearRows::All, rails.up, self.unpack, self.kernel, self.ledger, self.control)?;
        for ((input, gate), up) in self.activations.iter_mut().zip(rails.gate.chunks_exact_mut(I)).zip(rails.up.chunks_exact(I)) {
            poll(self.control)?;
            swiglu_f32_cast_back_in_place(gate, up).map_err(|_| StrictInt4Error::Primitive)?;
            input.encode_bf16(gate)?;
        }
        projection::project_batch_bf16(self.projection, projection(Int4ProjectionKind::Down), &layer.down,
            self.activations, LinearRows::All, rails.update, self.unpack, self.kernel, self.ledger, self.control)?;
        for (row, update) in hidden.iter_mut().zip(rails.update.chunks_exact(H)) {
            poll(self.control)?;
            residual_add_f32_cast_back_in_place(row, update).map_err(|_| StrictInt4Error::Primitive)?;
            finite(row)?;
        }
        self.completed += 1; Ok(())
    }
    fn final_norm_group(&mut self, hidden: &mut Self::HiddenGroup) -> Result<(), Self::Error> {
        if self.norms >= 2 || self.completed != (self.norms + 1) * PHYSICAL_LAYER_COUNT {
            return Err(StrictInt4Error::Boundary);
        }
        let hidden = hidden.get_mut(..self.rows).ok_or(StrictInt4Error::Boundary)?;
        for row in hidden {
            poll(self.control)?;
            norm_into(row, self.final_norm, &mut self.workspace.normalized)?;
            row.copy_from_slice(&self.workspace.normalized);
        }
        self.norms += 1; Ok(())
    }
}
fn encode_norms<C: DecodeStepControl>(hidden: &[Vec<Bf16>], scale: &[Bf16],
    activations: &mut [ActivationBuffer], normalized: &mut [Bf16], control: &mut C) -> Result<(), StrictInt4Error> {
    if hidden.len() != activations.len() { return Err(StrictInt4Error::Boundary); }
    for (row, activation) in hidden.iter().zip(activations) {
        poll(control)?;
        norm_into(row, scale, normalized)?;
        activation.encode_bf16(normalized)?;
    }
    Ok(())
}

/// The causal seam is fixture-tested against the existing single-row primitive.
#[allow(clippy::too_many_arguments)]
fn attend_rows<C: DecodeStepControl>(query: &mut [Bf16], key: &mut [Bf16], value: &[Bf16],
    rows: usize, start: usize, slot: usize, rope: &RopeTablesF32, cache: &mut KvCache,
    attention: &mut [f32], control: &mut C) -> Result<(), StrictInt4Error> {
    if rows == 0 || rows > MAX_INT4_BATCH_ROWS || query.len() != rows * Q || key.len() != rows * K || value.len() != rows * K
        || start.checked_add(rows).is_none_or(|end| end > cache.capacity_positions()) {
        return Err(StrictInt4Error::Input);
    }
    let end = start + rows; // checked against cache capacity above
    if attention.len() < end {
        return Err(AttentionError::ScratchTooSmall { required: end, actual: attention.len() }.into());
    }
    if cache.len_for_slot(slot).map_err(|_| StrictInt4Error::Cache)? != start { return Err(StrictInt4Error::Cache); }
    for index in 0..rows {
        poll(control)?;
        let position = start + index;
        let q = &mut query[index * Q..(index + 1) * Q];
        let k = &mut key[index * K..(index + 1) * K];
        let v = &value[index * K..(index + 1) * K];
        for head in q.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt4Error::Rope)?; }
        for head in k.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt4Error::Rope)?; }
        finite(q)?; finite(k)?; finite(v)?;
        cache.append_bf16(slot, position, k, v).map_err(|_| StrictInt4Error::Cache)?;
        poll(control)?;
        eager_gqa_attention_in_place_prefix_with_scratch(q, cache, slot, position + 1, attention, control)?;
        finite(q)?;
    }
    poll(control)?; Ok(())
}

#[cfg(test)] mod tests;
