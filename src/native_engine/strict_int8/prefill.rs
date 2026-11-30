//! Opt-in bounded layer-major prefill on the existing strict INT8 session.
//!
//! Linear operators share weight traversals across prompt rows. Attention
//! remains token-ordered: append ONE row's K/V, attend to exactly that prefix,
//! then append the next. Never preappend the whole chunk to a causal cache.
//! Both passes use LoopRunner, including both post-pass norms. Sequential
//! append/prefill remain unchanged; callers must separately admit this extra
//! workspace. Per-row norms and attention reuse the engine's admitted rails;
//! prompt hidden rows and batch projection outputs are admitted once and
//! reused across every layer and morsel. This candidate carries no
//! model-parity or performance award.
use super::*;
use crate::native_engine::{attention::eager_gqa_attention_in_place_prefix_with_scratch,
    looprun::GroupLayerExecutor, portable_int8::batch::MAX_BATCH_ROWS};

pub const LAYER_MAJOR_PREFILL_VERSION: &str = "portable-int8-layer-major-causal-prefill-v1";

#[derive(Clone, Copy, Debug)]
pub struct Int8PrefillLimits {
    /// Maximum simultaneous prompt rows; 1..=64. Long prompts use morsels.
    pub max_batch_rows: usize,
    /// ADDITIONAL payload allowance, on top of Int8MemoryRequirement. This is
    /// not a memory permit; the host owns admission, allocator slack and RSS.
    pub max_extra_scratch_bytes: u64,
}
impl Int8PrefillLimits {
    /// Conservative simultaneous payload bound including hidden/activation
    /// rows, Q/K/V, attention, residuals, MLP rails and vector descriptors.
    pub fn required_extra_scratch_bytes(rows: usize) -> Result<u64, StrictInt8Error> {
        if rows == 0 || rows > MAX_BATCH_ROWS { return Err(StrictInt8Error::Memory); }
        // Retained projection/hidden BF16 payload per row is
        // 2 * (Q + 2*K + 2*H + 2*I), plus I activation bytes and descriptors.
        // All rails now coexist, still strictly inside this existing bound.
        (rows as u64).checked_mul((32 * I * size_of::<f32>() + 4096) as u64)
            .ok_or(StrictInt8Error::Memory)
    }
    pub fn validate(self) -> Result<u64, StrictInt8Error> {
        let bytes = Self::required_extra_scratch_bytes(self.max_batch_rows)?;
        if bytes > self.max_extra_scratch_bytes { return Err(StrictInt8Error::Memory); }
        Ok(bytes)
    }
}

/// Distinct output rails preserve the lifetimes of Q/K/V and gate/up. The
/// attention-output and down projections share `update` only after its
/// previous residual addition has completed. No output aliases an input.
/// All rails keep their full admitted length; only the active morsel prefix
/// is ever exposed to arithmetic, so a short tail cannot read stale rows.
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
    pub(super) fn try_new(capacity: usize) -> Result<Self, StrictInt8Error> {
        if capacity == 0 || capacity > MAX_BATCH_ROWS { return Err(StrictInt8Error::Memory); }
        let rail = |width: usize| {
            let length = capacity.checked_mul(width).ok_or(StrictInt8Error::Memory)?;
            filled(length, Bf16::from_bits(0))
        };
        Ok(Self { query: rail(Q)?, key: rail(K)?, value: rail(K)?,
            update: rail(H)?, gate: rail(I)?, up: rail(I)?, capacity })
    }
    pub(super) fn active(&mut self, rows: usize) -> Result<PrefillProjectionRows<'_>, StrictInt8Error> {
        if rows == 0 || rows > self.capacity { return Err(StrictInt8Error::Boundary); }
        Ok(PrefillProjectionRows { query: &mut self.query[..rows * Q],
            key: &mut self.key[..rows * K], value: &mut self.value[..rows * K],
            update: &mut self.update[..rows * H], gate: &mut self.gate[..rows * I],
            up: &mut self.up[..rows * I] })
    }
}

fn hidden_workspace(capacity: usize) -> Result<Vec<Vec<Bf16>>, StrictInt8Error> {
    if capacity == 0 || capacity > MAX_BATCH_ROWS { return Err(StrictInt8Error::Memory); }
    let mut hidden = Vec::new();
    hidden.try_reserve_exact(capacity).map_err(|_| StrictInt8Error::Allocation)?;
    for _ in 0..capacity { hidden.push(filled(H, Bf16::from_bits(0))?); }
    Ok(hidden)
}

impl<C: DecodeStepControl> Int8Session<'_, '_, C> {
    /// Append an entire exact prompt in finite layer-major morsels, retaining
    /// only the final hidden state. Works from an existing complete prefix.
    /// Whole input/context/work and declared workspace are preflighted BEFORE
    /// mutation. Once native work starts, failure poisons the normal RAII
    /// session; no caller may continue from partly updated layer slots.
    pub fn append_layer_major(&mut self, tokens: &[u32], limits: Int8PrefillLimits)
        -> Result<(), StrictInt8Error> {
        check_tokens(tokens)?;
        limits.validate()?;
        let capacity = tokens.len().min(limits.max_batch_rows);
        // An installed executor must admit the whole largest morsel before
        // allocations, work or KV mutation. No prompt projection bypasses it.
        if self.engine.projection.get_mut().map_err(|_| StrictInt8Error::ProjectionExecutor)?
            .as_deref().is_some_and(|executor| capacity > executor.max_batch_rows()) {
            return Err(StrictInt8Error::ProjectionExecutor);
        }
        self.preflight(tokens.len(), 0)?;
        let mut activations = Vec::new();
        activations.try_reserve_exact(capacity).map_err(|_| StrictInt8Error::Allocation)?;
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
                let source = self.engine.weights.embeddings.row(token as usize).map_err(|_| StrictInt8Error::Input)?;
                row.copy_from_slice(source); finite(row)?;
            }
            let runner = LoopRunner::from_layer_weights(&self.engine.weights.layers);
            let mut executor = PrefillExecutor {
                final_norm: self.engine.weights.final_norm, rope: &self.engine.rope,
                cache: &mut self.engine.cache, activations: &mut activations[..chunk.len()],
                workspace: &mut self.engine.workspace, projected: &mut projected,
                ledger: &mut self.ledger, control: &mut *self.control,
                projection: self.engine.projection.get_mut().map_err(|_| StrictInt8Error::ProjectionExecutor)?,
                start, rows: chunk.len(), completed: 0, norms: 0,
            };
            runner.run_group(&mut executor, &mut hidden)?;
            if executor.completed != KV_SLOT_COUNT || executor.norms != 2 { return Err(StrictInt8Error::Boundary); }
            if !executor.cache.all_slots_have_len(start + chunk.len()) { return Err(StrictInt8Error::Cache); }
            let last = hidden.get(chunk.len() - 1).ok_or(StrictInt8Error::EmptyHidden)?;
            finite(last)?; poll(self.control)?;
            self.work.forward_positions = self.work.forward_positions.checked_add(bound.forward_positions).ok_or(StrictInt8Error::Work)?;
            self.work.attention_pairs = self.work.attention_pairs.checked_add(bound.attention_pairs).ok_or(StrictInt8Error::Work)?;
            self.engine.state.poisoned = false;
        }
        // Only the final complete prompt state escapes; every other row is
        // private scratch. Its existing allocation becomes the decode rail.
        self.hidden = Some(hidden.swap_remove((tokens.len() - 1) % limits.max_batch_rows));
        Ok(())
    }

    /// Full or genuinely selected final-position projection. No intermediate
    /// prompt position computes an lm-head row, including morsel boundaries.
    pub fn prefill_layer_major(&mut self, tokens: &[u32], rows: LinearRows<'_>, limits: Int8PrefillLimits)
        -> Result<Vec<f32>, StrictInt8Error> {
        check_tokens(tokens)?;
        limits.validate()?;
        self.preflight(tokens.len(), rows.checked_count(V)?)?;
        self.append_layer_major(tokens, limits)?;
        self.logits(rows)
    }
}
fn check_tokens(tokens: &[u32]) -> Result<(), StrictInt8Error> {
    if tokens.is_empty() || tokens.iter().any(|&id| id as usize >= V) { Err(StrictInt8Error::Input) } else { Ok(()) }
}

struct PrefillExecutor<'a, 'executor, C> {
    final_norm: &'a [Bf16], rope: &'a RopeTablesF32, cache: &'a mut KvCache,
    activations: &'a mut [ActivationBuffer], workspace: &'a mut DecoderWorkspace,
    projected: &'a mut PrefillProjectionWorkspace,
    ledger: &'a mut ProjectionLedger, control: &'a mut C,
    projection: &'a mut Option<&'executor mut (dyn Int8ProjectionExecutor + 'executor)>,
    start: usize, rows: usize, completed: usize, norms: usize,
}
impl<'w, C: DecodeStepControl> GroupLayerExecutor<Int8Layer<'w>> for PrefillExecutor<'_, '_, C> {
    type HiddenGroup = Vec<Vec<Bf16>>;
    type Error = StrictInt8Error;
    fn layer_group(&mut self, binding: &LayerBinding<'_, Int8Layer<'w>>, hidden: &mut Self::HiddenGroup)
        -> Result<(), Self::Error> {
        if slot_for(binding.loop_index(), binding.layer_index()) != Some(binding.kv_slot())
            || binding.kv_slot() != self.completed { return Err(StrictInt8Error::Boundary); }
        let hidden = hidden.get_mut(..self.rows).ok_or(StrictInt8Error::Boundary)?;
        if hidden.iter().any(|row| row.len() != H) { return Err(StrictInt8Error::Boundary); }
        let layer = binding.weights();
        encode_norms(hidden, layer.norm1, self.activations, &mut self.workspace.normalized, self.control)?;
        let index = binding.layer_index();
        let op = |kind| Int8ProjectionOp::Layer { layer: index, kind };
        let rails = self.projected.active(self.rows)?;
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::Query), layer.q,
            self.activations, LinearRows::All, rails.query, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::Key), layer.k,
            self.activations, LinearRows::All, rails.key, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::Value), layer.v,
            self.activations, LinearRows::All, rails.value, self.ledger, self.control)?;
        attend_rows(rails.query, rails.key, rails.value, self.rows, self.start,
            binding.kv_slot(), self.rope, self.cache, &mut self.workspace.attention, self.control)?;
        for (input, row) in self.activations.iter_mut().zip(rails.query.chunks_exact(Q)) { input.encode_bf16(row)?; }
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::AttentionOutput), layer.o,
            self.activations, LinearRows::All, rails.update, self.ledger, self.control)?;
        for (row, update) in hidden.iter_mut().zip(rails.update.chunks_exact(H)) {
            poll(self.control)?;
            residual_add_f32_cast_back_in_place(row, update).map_err(|_| StrictInt8Error::Primitive)?;
            finite(row)?;
        }
        encode_norms(hidden, layer.norm2, self.activations, &mut self.workspace.normalized, self.control)?;
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::Gate), layer.gate,
            self.activations, LinearRows::All, rails.gate, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::Up), layer.up,
            self.activations, LinearRows::All, rails.up, self.ledger, self.control)?;
        for ((input, gate), up) in self.activations.iter_mut().zip(rails.gate.chunks_exact_mut(I)).zip(rails.up.chunks_exact(I)) {
            poll(self.control)?;
            swiglu_f32_cast_back_in_place(gate, up).map_err(|_| StrictInt8Error::Primitive)?;
            input.encode_bf16(gate)?;
        }
        projection::project_batch_bf16(self.projection, op(Int8ProjectionKind::Down), layer.down,
            self.activations, LinearRows::All, rails.update, self.ledger, self.control)?;
        for (row, update) in hidden.iter_mut().zip(rails.update.chunks_exact(H)) {
            poll(self.control)?;
            residual_add_f32_cast_back_in_place(row, update).map_err(|_| StrictInt8Error::Primitive)?;
            finite(row)?;
        }
        self.completed += 1; Ok(())
    }
    fn final_norm_group(&mut self, hidden: &mut Self::HiddenGroup) -> Result<(), Self::Error> {
        if self.norms >= 2 || self.completed != (self.norms + 1) * PHYSICAL_LAYER_COUNT {
            return Err(StrictInt8Error::Boundary);
        }
        let hidden = hidden.get_mut(..self.rows).ok_or(StrictInt8Error::Boundary)?;
        for row in hidden {
            poll(self.control)?;
            norm_into(row, self.final_norm, &mut self.workspace.normalized)?;
            row.copy_from_slice(&self.workspace.normalized);
        }
        self.norms += 1; Ok(())
    }
}
fn encode_norms<C: DecodeStepControl>(hidden: &[Vec<Bf16>], scale: &[Bf16],
    activations: &mut [ActivationBuffer], normalized: &mut [Bf16], control: &mut C) -> Result<(), StrictInt8Error> {
    if hidden.len() != activations.len() { return Err(StrictInt8Error::Boundary); }
    for (row, activation) in hidden.iter().zip(activations) {
        poll(control)?;
        norm_into(row, scale, normalized)?;
        activation.encode_bf16(normalized)?;
    }
    Ok(())
}
/// Separate causal seam exercised by model-free fixtures against the SAME
/// single-token attention primitive. Each rotated query row becomes its own
/// attention output after its matching K/V has been appended.
#[allow(clippy::too_many_arguments)]
fn attend_rows<C: DecodeStepControl>(query: &mut [Bf16], key: &mut [Bf16], value: &[Bf16],
    rows: usize, start: usize, slot: usize, rope: &RopeTablesF32, cache: &mut KvCache,
    attention: &mut [f32], control: &mut C) -> Result<(), StrictInt8Error> {
    if rows == 0 || rows > MAX_BATCH_ROWS || query.len() != rows * Q || key.len() != rows * K || value.len() != rows * K
        || start.checked_add(rows).is_none_or(|end| end > cache.capacity_positions()) {
        return Err(StrictInt8Error::Input);
    }
    let end = start + rows; // checked against cache capacity above
    if attention.len() < end {
        return Err(AttentionError::ScratchTooSmall { required: end, actual: attention.len() }.into());
    }
    if cache.len_for_slot(slot).map_err(|_| StrictInt8Error::Cache)? != start { return Err(StrictInt8Error::Cache); }
    for index in 0..rows {
        poll(control)?;
        let position = start + index;
        let q = &mut query[index * Q..(index + 1) * Q];
        let k = &mut key[index * K..(index + 1) * K];
        let v = &value[index * K..(index + 1) * K];
        for head in q.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt8Error::Rope)?; }
        for head in k.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt8Error::Rope)?; }
        finite(q)?; finite(k)?; finite(v)?;
        cache.append_bf16(slot, position, k, v).map_err(|_| StrictInt8Error::Cache)?;
        poll(control)?;
        eager_gqa_attention_in_place_prefix_with_scratch(q, cache, slot, position + 1, attention, control)?;
        finite(q)?;
    }
    poll(control)?; Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)] struct Control { polls: usize, cancel: Option<usize> }
    impl DecodeStepControl for Control {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.polls += 1; (self.cancel == Some(self.polls)).then_some(DecodeCancellationKind::User)
        }
    }
    #[test] fn workspace_limits_are_finite_and_checked_in_bytes() {
        for rows in [1, 3, 4, 5, MAX_BATCH_ROWS] {
            let bytes = Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
            assert!(Int8PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: bytes }.validate().is_ok());
            assert!(Int8PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: bytes - 1 }.validate().is_err());
        }
        for rows in [0, 65, usize::MAX] { assert!(Int8PrefillLimits::required_extra_scratch_bytes(rows).is_err()); }
    }
    #[test] fn morsel_work_is_exactly_the_whole_sequence_without_intermediate_heads() {
        for start in [0, 7, 63] { for size in [1, 3, 4, 8, 64] {
            let tokens = vec![0_u32; 67]; let mut at = start; let mut sum = Int8Work::default();
            for chunk in tokens.chunks(size) {
                sum = sum.checked_add(Int8Work::for_sequence(at, chunk.len(), 0).unwrap()).unwrap(); at += chunk.len();
            }
            sum = sum.checked_add(Int8Work::for_sequence(at, 0, V).unwrap()).unwrap();
            assert_eq!(sum, Int8Work::for_sequence(start, tokens.len(), V).unwrap());
        } }
    }
    fn attention_case(start: usize, slot: usize) {
        let rows = 3; let capacity = start + rows;
        let rope = RopeTablesF32::nanbeige(capacity).unwrap();
        let mut grouped = KvCache::try_with_capacity(capacity).unwrap();
        let mut serial = KvCache::try_with_capacity(capacity).unwrap();
        for pos in 0..start {
            let key = vec![0; K]; let value = vec![Bf16::from_f32((pos + 1) as f32).to_bits(); K];
            grouped.append(slot, pos, &key, &value).unwrap(); serial.append(slot, pos, &key, &value).unwrap();
        }
        let query: Vec<_> = (0..rows * Q).map(|i| Bf16::from_f32(((i * 3) % 11) as f32 * 0.03125)).collect();
        let key: Vec<_> = (0..rows * K).map(|i| Bf16::from_f32(((i * 7) % 13) as f32 * 0.0625)).collect();
        let values: Vec<_> = [1.0, 3.0, 9.0].into_iter().flat_map(|x| vec![Bf16::from_f32(x); K]).collect();
        let original_query = query.clone(); let original_key = key.clone();
        let mut projected = PrefillProjectionWorkspace::try_new(rows + 2).unwrap();
        projected.query.fill(Bf16::from_bits(0x7fc1));
        projected.key.fill(Bf16::from_bits(0x7fc1));
        projected.value.fill(Bf16::from_bits(0x7fc1));
        let rails = projected.active(rows).unwrap();
        rails.query.copy_from_slice(&query); rails.key.copy_from_slice(&key);
        rails.value.copy_from_slice(&values);
        let mut scratch = vec![f32::from_bits(0x7fc0_1234); capacity + 7];
        let pointer = scratch.as_ptr();
        attend_rows(rails.query, rails.key, rails.value, rows, start, slot, &rope, &mut grouped,
            &mut scratch, &mut Control::default()).unwrap();
        assert_eq!(scratch.as_ptr(), pointer);
        assert!(scratch[capacity..].iter().all(|value| value.to_bits() == 0x7fc0_1234));
        let output = &projected.query[..rows * Q];
        assert!(projected.query[rows * Q..].iter().all(|v| v.to_bits() == 0x7fc1));
        assert!(projected.key[rows * K..].iter().all(|v| v.to_bits() == 0x7fc1));
        assert!(projected.value[rows * K..].iter().all(|v| v.to_bits() == 0x7fc1));
        let mut reference = Vec::new();
        for i in 0..rows {
            let mut q = original_query[i * Q..(i + 1) * Q].to_vec();
            let mut k = original_key[i * K..(i + 1) * K].to_vec();
            // Independent token-at-a-time replay, not the grouped helper.
            for h in q.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(start + i, h).unwrap(); }
            for h in k.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(start + i, h).unwrap(); }
            let kb: Vec<_> = k.iter().map(|v| v.to_bits()).collect();
            let vb: Vec<_> = values[i * K..(i + 1) * K].iter().map(|v| v.to_bits()).collect();
            serial.append(slot, start + i, &kb, &vb).unwrap();
            reference.extend(eager_gqa_attention_from_cache(&q, &serial, slot).unwrap());
        }
        assert_eq!(output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(grouped, serial);
        assert_eq!(grouped.len_for_slot(slot).unwrap(), capacity);
        if start == 0 { assert!(output[..Q].iter().all(|v| v.to_f32() == 1.0)); }
    }
    #[test] fn batched_prompt_attention_never_sees_future_tokens() { attention_case(0, 0); }
    #[test] fn existing_prefix_and_second_loop_keep_exact_causal_coordinates() { attention_case(2, 22); }
    #[test] fn retained_prompt_scratch_crosses_attention_checkpoint_blocks() { attention_case(32, 43); }
    #[test] fn malformed_attention_geometry_does_not_append_any_cache_row() {
        let mut cache = KvCache::try_with_capacity(2).unwrap(); let rope = RopeTablesF32::nanbeige(2).unwrap();
        assert!(attend_rows(&mut [Bf16::from_bits(0)], &mut [], &[], 1, 0, 0, &rope, &mut cache, &mut [0.0; 2], &mut Control::default()).is_err());
        assert!(cache.all_slots_have_len(0));
    }
    #[test] fn cancellation_before_a_row_cannot_append_its_kv() {
        let mut cache = KvCache::try_with_capacity(2).unwrap(); let rope = RopeTablesF32::nanbeige(2).unwrap();
        let mut q = vec![Bf16::from_bits(0); Q]; let mut k = vec![Bf16::from_bits(0); K]; let v = k.clone();
        assert!(matches!(attend_rows(&mut q, &mut k, &v, 1, 0, 0, &rope, &mut cache, &mut [0.0; 2],
            &mut Control { polls: 0, cancel: Some(1) }), Err(StrictInt8Error::Cancelled(DecodeCancellationKind::User))));
        assert!(cache.all_slots_have_len(0));
    }
    #[test]
    fn cancellation_inside_attention_keeps_its_cause_and_requires_poisoned_cleanup() {
        struct DeadlineControl { polls: usize }
        impl DecodeStepControl for DeadlineControl {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                self.polls += 1;
                // Driver checks, attention entry and all score/normalization
                // phases have run. Stop at the first weighted-value block.
                (self.polls == 9).then_some(DecodeCancellationKind::Deadline)
            }
        }
        let mut cache = KvCache::try_with_capacity(2).unwrap();
        let rope = RopeTablesF32::nanbeige(2).unwrap();
        let mut query = vec![Bf16::from_bits(0); 2 * Q];
        let mut key = vec![Bf16::from_bits(0); 2 * K];
        let value = vec![Bf16::from_f32(3.0); 2 * K];
        let error = attend_rows(&mut query, &mut key, &value, 2, 0, 22, &rope,
            &mut cache, &mut [0.0; 2], &mut DeadlineControl { polls: 0 }).unwrap_err();
        assert_eq!(error, StrictInt8Error::Cancelled(DecodeCancellationKind::Deadline));
        assert_eq!(cache.len_for_slot(22).unwrap(), 1);
        let mut state = RunState { active: true, poisoned: true };
        end_session(&mut cache, &mut state);
        assert!(cache.all_slots_have_len(0));
        assert!(state.poisoned);
        assert!(state.open().is_err());
    }
    #[test]
    fn insufficient_prompt_scratch_refuses_before_any_row_or_cache_mutation() {
        let mut cache = KvCache::try_with_capacity(2).unwrap();
        let rope = RopeTablesF32::nanbeige(2).unwrap();
        let mut query = vec![Bf16::from_f32(0.5); 2 * Q];
        let mut key = vec![Bf16::from_f32(0.25); 2 * K]; let value = key.clone();
        let before_query = query.clone(); let before_key = key.clone();
        let mut scratch = [123.0]; let mut control = Control::default();
        assert_eq!(attend_rows(&mut query, &mut key, &value, 2, 0, 0, &rope,
            &mut cache, &mut scratch, &mut control), Err(StrictInt8Error::Attention));
        assert_eq!(query, before_query); assert_eq!(key, before_key);
        assert_eq!(scratch, [123.0]); assert_eq!(control.polls, 0);
        assert!(cache.all_slots_have_len(0));
    }

    #[test]
    fn prompt_norm_rows_reuse_storage_and_preserve_encoded_activations() {
        let scale: Vec<_> = (0..H).map(|i| Bf16::from_f32(0.5 + (i % 7) as f32 * 0.125)).collect();
        let mut hidden: Vec<Vec<_>> = (0..3).map(|row| (0..H).map(|i|
            Bf16::from_f32(((i * 11 + row * 17) % 63) as f32 * 0.0625 - 1.5)).collect()).collect();
        let mut activations: Vec<_> = (0..3).map(|_| ActivationBuffer::try_new(I).unwrap()).collect();
        let mut workspace = DecoderWorkspace::try_new(1).unwrap();
        let pointer = workspace.normalized.as_ptr(); let mut control = Control::default();
        for round in 0..2 {
            workspace.normalized.fill(Bf16::from_bits(0x7fc1));
            encode_norms(&hidden, &scale, &mut activations, &mut workspace.normalized, &mut control).unwrap();
            for (row, actual) in hidden.iter().zip(&activations) {
                let mut expected = ActivationBuffer::try_new(I).unwrap();
                expected.encode_bf16(&norm(row, &scale).unwrap()).unwrap();
                assert_eq!(actual.values().unwrap(), expected.values().unwrap());
                assert_eq!(actual.scale().unwrap().to_bits(), expected.scale().unwrap().to_bits());
            }
            assert_eq!(workspace.normalized.as_ptr(), pointer);
            assert_eq!(control.polls, (round + 1) * hidden.len());
            hidden.reverse();
        }
        let mut stopped: Vec<_> = (0..3).map(|_| ActivationBuffer::try_new(I).unwrap()).collect();
        let mut control = Control { polls: 0, cancel: Some(2) };
        assert_eq!(encode_norms(&hidden, &scale, &mut stopped, &mut workspace.normalized, &mut control),
            Err(StrictInt8Error::Cancelled(DecodeCancellationKind::User)));
        assert!(stopped[0].values().is_ok()); assert!(stopped[1].values().is_err());
        assert!(stopped[2].values().is_err()); assert_eq!(control.polls, 2);
    }

    #[test]
    fn both_prompt_loop_norms_keep_each_hidden_row_in_its_own_allocation() {
        let scale = vec![Bf16::from_f32(1.125); H];
        let mut hidden: Vec<Vec<_>> = (0..3).map(|row| (0..H).map(|i|
            Bf16::from_f32(((i + row * 7) % 31) as f32 * 0.125 - 1.0)).collect()).collect();
        let pointers: Vec<_> = hidden.iter().map(|row| row.as_ptr()).collect();
        let mut expected = hidden.clone(); let rope = RopeTablesF32::nanbeige(1).unwrap();
        let mut cache = KvCache::try_with_capacity(1).unwrap();
        let mut activations: Vec<_> = (0..3).map(|_| ActivationBuffer::try_new(I).unwrap()).collect();
        let mut workspace = DecoderWorkspace::try_new(1).unwrap();
        let mut projected = PrefillProjectionWorkspace::try_new(3).unwrap();
        let mut ledger = ProjectionLedger::new(ProjectionWork::default());
        let mut control = Control::default(); let mut projection = None;
        let mut executor = PrefillExecutor { final_norm: &scale, rope: &rope, cache: &mut cache,
            activations: &mut activations, workspace: &mut workspace, projected: &mut projected, ledger: &mut ledger,
            control: &mut control, projection: &mut projection, start: 0, rows: 3,
            completed: PHYSICAL_LAYER_COUNT, norms: 0 };
        for pass in 1..=2 {
            for row in &mut expected { *row = norm(row, &scale).unwrap(); }
            executor.completed = pass * PHYSICAL_LAYER_COUNT;
            executor.workspace.normalized.fill(Bf16::from_bits(0x7fc1));
            executor.final_norm_group(&mut hidden).unwrap();
            assert_eq!(hidden, expected);
            assert_eq!(hidden.iter().map(|row| row.as_ptr()).collect::<Vec<_>>(), pointers);
        }
        assert_eq!(executor.final_norm_group(&mut hidden), Err(StrictInt8Error::Boundary));
        assert_eq!(executor.control.polls, 6);
    }

    fn projection_pointers(workspace: &PrefillProjectionWorkspace) -> [(*const Bf16, usize); 6] {
        [&workspace.query, &workspace.key, &workspace.value, &workspace.update,
            &workspace.gate, &workspace.up].map(|rail| (rail.as_ptr(), rail.capacity()))
    }

    #[test]
    fn projection_and_hidden_payloads_fit_the_unchanged_prefill_admission() {
        for rows in [1, 3, MAX_BATCH_ROWS] {
            let workspace = PrefillProjectionWorkspace::try_new(rows).unwrap();
            let hidden = hidden_workspace(rows).unwrap();
            let projection_elements = [&workspace.query, &workspace.key, &workspace.value,
                &workspace.update, &workspace.gate, &workspace.up].iter().map(|rail| rail.len()).sum::<usize>();
            assert_eq!(projection_elements, rows * (Q + 2 * K + H + 2 * I));
            assert!(hidden.iter().all(|row| row.len() == H));
            let payload = (projection_elements + rows * H) * size_of::<Bf16>() + rows * I
                + rows * (size_of::<Vec<Bf16>>() + size_of::<ActivationBuffer>())
                + size_of::<PrefillProjectionWorkspace>() + 2 * size_of::<Vec<Bf16>>();
            assert!(payload as u64 <= Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap());
        }
        for rows in [0, MAX_BATCH_ROWS + 1, usize::MAX] {
            assert!(PrefillProjectionWorkspace::try_new(rows).is_err());
            assert!(hidden_workspace(rows).is_err());
        }
    }

    #[test]
    fn retained_projection_rails_isolate_short_morsel_tails_without_reallocating() {
        let mut workspace = PrefillProjectionWorkspace::try_new(5).unwrap();
        let pointers = projection_pointers(&workspace);
        let sentinel = Bf16::from_bits(0x7fc1);
        for rows in [5, 1, 4, 2, 5] {
            for rail in [&mut workspace.query, &mut workspace.key, &mut workspace.value,
                &mut workspace.update, &mut workspace.gate, &mut workspace.up] { rail.fill(sentinel); }
            {
                let active = workspace.active(rows).unwrap();
                for (index, rail) in [active.query, active.key, active.value,
                    active.update, active.gate, active.up].into_iter().enumerate() {
                    rail.fill(Bf16::from_f32((index + 1) as f32));
                }
            }
            for (index, (rail, width)) in [&workspace.query, &workspace.key, &workspace.value,
                &workspace.update, &workspace.gate, &workspace.up].into_iter().zip([Q, K, K, H, I, I]).enumerate() {
                assert!(rail[..rows * width].iter().all(|&value| value == Bf16::from_f32((index + 1) as f32)));
                assert!(rail[rows * width..].iter().all(|&value| value == sentinel));
            }
            assert_eq!(projection_pointers(&workspace), pointers);
        }
        assert!(workspace.active(0).is_err());
        assert!(workspace.active(6).is_err());
        assert_eq!(projection_pointers(&workspace), pointers);
    }

    #[test]
    fn reused_projection_matches_fresh_scalar_rows_after_full_and_partial_morsels() {
        let columns = 33;
        let values: Vec<i8> = (0..K * columns).map(|i| ((i * 53 + 128) % 256) as u8 as i8).collect();
        let scales: Vec<f32> = (0..K).map(|row| 0.03125 * (1 + row % 5) as f32).collect();
        let sums: Vec<i32> = values.chunks_exact(columns).map(|row| row.iter().map(|&v| i32::from(v)).sum()).collect();
        let matrix = QuantizedLinear::checked(K, columns, &values, &scales, &sums).unwrap();
        let mut workspace = PrefillProjectionWorkspace::try_new(5).unwrap();
        let pointers = projection_pointers(&workspace);
        let inputs: Vec<_> = (0..5).map(|row| {
            let mut input = ActivationBuffer::try_new(I).unwrap();
            let values: Vec<_> = (0..columns).map(|column| ((row * 19 + column * 13) % 255) as f32 - 127.0).collect();
            input.encode_f32(&values).unwrap(); input
        }).collect();
        for rows in [5, 1, 3, 5] {
            let sentinel = Bf16::from_bits(0x7fc1); workspace.key.fill(sentinel);
            let work = ProjectionWork::for_shape(rows * K, columns).unwrap();
            let mut expected = vec![Bf16::default(); rows * K];
            let mut scalar = ProjectionLedger::new(work);
            for (input, output) in inputs[..rows].iter().zip(expected.chunks_exact_mut(K)) {
                matrix.project_bf16_into(input, LinearRows::All, output, &mut scalar, &mut Control::default()).unwrap();
            }
            let mut actual = ProjectionLedger::new(work);
            projection::project_batch_bf16(&mut None,
                Int8ProjectionOp::Layer { layer: 21, kind: Int8ProjectionKind::Key }, matrix,
                &inputs[..rows], LinearRows::All, workspace.active(rows).unwrap().key,
                &mut actual, &mut Control::default()).unwrap();
            assert_eq!(&workspace.key[..rows * K], expected.as_slice());
            assert!(workspace.key[rows * K..].iter().all(|&value| value == sentinel));
            assert_eq!(actual.reserved(), scalar.reserved()); assert_eq!(actual.reserved(), work);
            assert_eq!(projection_pointers(&workspace), pointers);
        }
        let work = ProjectionWork::for_shape(3 * K, columns).unwrap();
        let mut ledger = ProjectionLedger::new(work);
        assert_eq!(projection::project_batch_bf16(&mut None,
            Int8ProjectionOp::Layer { layer: 0, kind: Int8ProjectionKind::Key }, matrix,
            &inputs[..3], LinearRows::All, workspace.active(3).unwrap().key,
            &mut ledger, &mut Control { polls: 0, cancel: Some(2) }),
            Err(StrictInt8Error::Cancelled(DecodeCancellationKind::User)));
        assert_eq!(ledger.reserved(), work);
        assert_eq!(projection_pointers(&workspace), pointers);
    }

    #[test]
    fn final_norm_touches_only_active_hidden_rows_and_preserves_reusable_allocations() {
        let scale = vec![Bf16::from_f32(1.125); H];
        let mut hidden = hidden_workspace(5).unwrap();
        for (row, values) in hidden.iter_mut().enumerate() {
            for (index, value) in values.iter_mut().enumerate() {
                *value = Bf16::from_f32(((index + row * 7) % 31) as f32 * 0.125 - 1.0);
            }
        }
        let pointers: Vec<_> = hidden.iter().map(|row| row.as_ptr()).collect();
        let mut expected = hidden.clone(); let rope = RopeTablesF32::nanbeige(1).unwrap();
        let mut cache = KvCache::try_with_capacity(1).unwrap();
        let mut activations = vec![ActivationBuffer::try_new(I).unwrap()];
        let mut workspace = DecoderWorkspace::try_new(1).unwrap();
        let mut projected = PrefillProjectionWorkspace::try_new(5).unwrap();
        let mut ledger = ProjectionLedger::new(ProjectionWork::default());
        let mut control = Control::default(); let mut projection = None;
        let mut executor = PrefillExecutor { final_norm: &scale, rope: &rope, cache: &mut cache,
            activations: &mut activations, workspace: &mut workspace, projected: &mut projected,
            ledger: &mut ledger, control: &mut control, projection: &mut projection,
            start: 0, rows: 1, completed: PHYSICAL_LAYER_COUNT, norms: 0 };
        for pass in 1..=2 {
            expected[0] = norm(&expected[0], &scale).unwrap();
            executor.completed = pass * PHYSICAL_LAYER_COUNT;
            executor.final_norm_group(&mut hidden).unwrap();
            assert_eq!(hidden, expected);
            assert_eq!(hidden.iter().map(|row| row.as_ptr()).collect::<Vec<_>>(), pointers);
        }
        assert_eq!(executor.control.polls, 2);
    }

    #[test] fn invalid_prompt_tokens_are_rejected_as_one_complete_input() {
        assert!(check_tokens(&[]).is_err()); assert!(check_tokens(&[0, V as u32]).is_err());
        assert!(check_tokens(&[0, V as u32 - 1]).is_ok());
    }
}
