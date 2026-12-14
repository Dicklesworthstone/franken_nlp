//! Operator-major INT4 linear work with independently addressed causal KV.
use super::*;
use crate::native_engine::{layer::NANBEIGE_Q_PROJECTION_SIZE as Q, looprun::GroupLayerExecutor};

pub(super) struct Executor<'a, 'executor, C> {
    pub(super) final_norm: &'a [Bf16], pub(super) rope: &'a RopeTablesF32,
    pub(super) sequences: &'a mut [Sequence], pub(super) activations: &'a mut [ActivationBuffer],
    pub(super) normalized: &'a mut [Bf16], pub(super) attention: &'a mut [f32],
    pub(super) projected: &'a mut prefill::PrefillProjectionWorkspace,
    pub(super) projection: &'a mut Option<&'executor mut (dyn Int4ProjectionExecutor + 'executor)>,
    pub(super) unpack: &'a mut [i8], pub(super) kernel: PackedInt4Kernel,
    pub(super) steps: &'a [Int4CohortToken], pub(super) positions: &'a [usize],
    pub(super) ledger: &'a mut ProjectionLedger, pub(super) control: &'a mut C,
    pub(super) completed: usize, pub(super) norms: usize,
}
impl<C: DecodeStepControl> GroupLayerExecutor<Int4Layer> for Executor<'_, '_, C> {
    type HiddenGroup = Vec<Vec<Bf16>>;
    type Error = StrictInt4Error;
    fn layer_group(&mut self, binding: &LayerBinding<'_, Int4Layer>, hidden: &mut Self::HiddenGroup)
        -> Result<(), Self::Error> {
        if slot_for(binding.loop_index(), binding.layer_index()) != Some(binding.kv_slot())
            || binding.kv_slot() != self.completed || hidden.len() != self.steps.len()
            || hidden.iter().any(|row| row.len() != H) { return Err(StrictInt4Error::Boundary); }
        let layer = binding.weights();
        let operation = |kind| Int4ProjectionOp::Layer { layer: binding.layer_index(), kind };
        let rails = self.projected.active(self.steps.len())?;
        encode_norms(hidden, &layer.norm1, self.activations, self.normalized, self.control)?;
        project_group(self.projection, operation(Int4ProjectionKind::Query), &layer.q,
            self.kernel, self.activations, rails.query, self.unpack, self.ledger, self.control)?;
        project_group(self.projection, operation(Int4ProjectionKind::Key), &layer.k,
            self.kernel, self.activations, rails.key, self.unpack, self.ledger, self.control)?;
        project_group(self.projection, operation(Int4ProjectionKind::Value), &layer.v,
            self.kernel, self.activations, rails.value, self.unpack, self.ledger, self.control)?;
        attend_sequences(rails.query, rails.key, rails.value, self.steps, self.positions,
            binding.kv_slot(), self.rope, self.sequences, self.attention, self.control)?;
        for (input, row) in self.activations.iter_mut().zip(rails.query.chunks_exact(Q)) { input.encode_bf16(row)?; }
        project_group(self.projection, operation(Int4ProjectionKind::AttentionOutput), &layer.o,
            self.kernel, self.activations, rails.update, self.unpack, self.ledger, self.control)?;
        add_rows(hidden, rails.update, self.control)?;
        encode_norms(hidden, &layer.norm2, self.activations, self.normalized, self.control)?;
        project_group(self.projection, operation(Int4ProjectionKind::Gate), &layer.gate,
            self.kernel, self.activations, rails.gate, self.unpack, self.ledger, self.control)?;
        project_group(self.projection, operation(Int4ProjectionKind::Up), &layer.up,
            self.kernel, self.activations, rails.up, self.unpack, self.ledger, self.control)?;
        for ((input, gate), up) in self.activations.iter_mut().zip(rails.gate.chunks_exact_mut(I)).zip(rails.up.chunks_exact(I)) {
            poll(self.control)?;
            swiglu_f32_cast_back_in_place(gate, up).map_err(|_| StrictInt4Error::Primitive)?;
            input.encode_bf16(gate)?;
        }
        project_group(self.projection, operation(Int4ProjectionKind::Down), &layer.down,
            self.kernel, self.activations, rails.update, self.unpack, self.ledger, self.control)?;
        add_rows(hidden, rails.update, self.control)?;
        self.completed += 1; Ok(())
    }
    fn final_norm_group(&mut self, hidden: &mut Self::HiddenGroup) -> Result<(), Self::Error> {
        if self.norms >= 2 || self.completed != (self.norms + 1) * PHYSICAL_LAYER_COUNT
            || hidden.len() != self.steps.len() { return Err(StrictInt4Error::Boundary); }
        for row in hidden {
            poll(self.control)?;
            norm_into(row, self.final_norm, self.normalized)?;
            row.copy_from_slice(self.normalized);
        }
        self.norms += 1; Ok(())
    }
}
#[allow(clippy::too_many_arguments)]
fn project_group<'executor, C: DecodeStepControl>(
    executor: &mut Option<&'executor mut (dyn Int4ProjectionExecutor + 'executor)>,
    op: Int4ProjectionOp, matrix: &GroupedInt4Matrix, kernel: PackedInt4Kernel,
    activations: &[ActivationBuffer], output: &mut [Bf16], unpack: &mut [i8],
    ledger: &mut ProjectionLedger, control: &mut C) -> Result<(), StrictInt4Error> {
    projection::project_batch_bf16(executor, op, matrix, activations, LinearRows::All,
        output, unpack, kernel, ledger, control)
}
fn add_rows<C: DecodeStepControl>(hidden: &mut [Vec<Bf16>], update: &[Bf16], control: &mut C)
    -> Result<(), StrictInt4Error> {
    if update.len() != hidden.len() * H { return Err(StrictInt4Error::Boundary); }
    for (row, update) in hidden.iter_mut().zip(update.chunks_exact(H)) {
        poll(control)?;
        residual_add_f32_cast_back_in_place(row, update).map_err(|_| StrictInt4Error::Primitive)?;
        finite(row)?;
    }
    Ok(())
}
fn encode_norms<C: DecodeStepControl>(hidden: &[Vec<Bf16>], scale: &[Bf16],
    activations: &mut [ActivationBuffer], normalized: &mut [Bf16], control: &mut C) -> Result<(), StrictInt4Error> {
    if hidden.len() != activations.len() { return Err(StrictInt4Error::Boundary); }
    for (row, input) in hidden.iter().zip(activations) {
        poll(control)?; norm_into(row, scale, normalized)?; input.encode_bf16(normalized)?;
    }
    Ok(())
}
/// Validate the COMPLETE pack before cache mutation. A repeated sequence is
/// legal only in its contiguous, increasing-position run. Later positions are
/// checked against a virtual append cursor, not against a prematurely filled
/// real cache. The ordinary append_group boundary still requires unique slots.
fn check_addresses(steps: &[Int4CohortToken], positions: &[usize], slot: usize,
    sequences: &[Sequence]) -> Result<(), StrictInt4Error> {
    if steps.is_empty() || steps.len() > MAX_INT4_BATCH_ROWS || positions.len() != steps.len() {
        return Err(StrictInt4Error::Input);
    }
    let mut previous = None;
    let mut expected = 0_usize;
    for (step, &position) in steps.iter().zip(positions) {
        if step.sequence >= sequences.len() || previous.is_some_and(|prior| prior > step.sequence) {
            return Err(StrictInt4Error::Input);
        }
        let cache = &sequences[step.sequence].cache;
        if previous != Some(step.sequence) {
            expected = cache.len_for_slot(slot).map_err(|_| StrictInt4Error::Cache)?;
        }
        if position != expected { return Err(StrictInt4Error::Cache); }
        if position >= cache.capacity_positions() { return Err(StrictInt4Error::Context); }
        expected = position.checked_add(1).ok_or(StrictInt4Error::Context)?;
        previous = Some(step.sequence);
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_sequences<C: DecodeStepControl>(query: &mut [Bf16], key: &mut [Bf16], value: &[Bf16],
    steps: &[Int4CohortToken], positions: &[usize], slot: usize, rope: &RopeTablesF32,
    sequences: &mut [Sequence], attention: &mut [f32], control: &mut C) -> Result<(), StrictInt4Error> {
    check_addresses(steps, positions, slot, sequences)?;
    if query.len() != steps.len() * Q || key.len() != steps.len() * K
        || value.len() != steps.len() * K { return Err(StrictInt4Error::Input); }
    if positions.iter().any(|&position| position >= attention.len()) { return Err(StrictInt4Error::Memory); }
    for (index, (step, &position)) in steps.iter().zip(positions).enumerate() {
        poll(control)?;
        let q = &mut query[index * Q..(index + 1) * Q];
        let k = &mut key[index * K..(index + 1) * K];
        let v = &value[index * K..(index + 1) * K];
        for head in q.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt4Error::Rope)?; }
        for head in k.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt4Error::Rope)?; }
        finite(q)?; finite(k)?; finite(v)?;
        let cache = &mut sequences[step.sequence].cache;
        cache.append_bf16(slot, position, k, v).map_err(|_| StrictInt4Error::Cache)?;
        poll(control)?;
        eager_gqa_attention_in_place_with_scratch(q, cache, slot, attention, control)?;
        finite(q)?;
    }
    poll(control)?; Ok(())
}

#[cfg(test)]
mod workspace_tests {
    use super::*;
    struct Control;
    impl DecodeStepControl for Control {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }
    fn rows() -> Vec<Vec<Bf16>> {
        (0..3).map(|row| (0..H).map(|column|
            Bf16::from_f32(((column * 7 + row * 11) % 31) as f32 / 16.0 - 0.75)).collect()).collect()
    }
    #[test]
    fn grouped_norm_encoding_and_residuals_keep_storage_and_reference_bits() {
        let mut hidden = rows(); let original = hidden.clone();
        let pointers: Vec<_> = hidden.iter().map(|row| row.as_ptr()).collect();
        let scale = vec![Bf16::from_f32(0.75); H];
        let mut normalized = vec![Bf16::from_bits(0x7fc1); H];
        let pointer = normalized.as_ptr();
        let mut inputs: Vec<_> = (0..hidden.len()).map(|_| ActivationBuffer::try_new(I).unwrap()).collect();
        encode_norms(&hidden, &scale, &mut inputs, &mut normalized, &mut Control).unwrap();
        assert_eq!(hidden, original); assert_eq!(normalized.as_ptr(), pointer);
        for (row, input) in hidden.iter().zip(&inputs) {
            let mut expected = ActivationBuffer::try_new(H).unwrap();
            expected.encode_bf16(&norm(row, &scale).unwrap()).unwrap();
            assert_eq!(input.values().unwrap(), expected.values().unwrap());
            assert_eq!(input.scale().unwrap().to_bits(), expected.scale().unwrap().to_bits());
        }
        let update: Vec<_> = (0..3 * H).map(|i| Bf16::from_f32((i % 9) as f32 / 32.0)).collect();
        let expected: Vec<_> = hidden.iter().zip(update.chunks_exact(H)).map(|(row, update)|
            crate::native_engine::nn::residual_add_f32_cast_back(row, update).unwrap()).collect();
        add_rows(&mut hidden, &update, &mut Control).unwrap();
        assert_eq!(hidden, expected);
        assert_eq!(hidden.iter().map(|row| row.as_ptr()).collect::<Vec<_>>(), pointers);
    }
    #[test]
    fn both_grouped_loop_norms_keep_every_hidden_allocation_and_exact_order() {
        let mut hidden = rows();
        let pointers: Vec<_> = hidden.iter().map(|row| row.as_ptr()).collect();
        let mut expected = hidden.clone();
        let scale = vec![Bf16::from_f32(0.75); H];
        let rope = RopeTablesF32::nanbeige(1).unwrap();
        let steps: Vec<_> = (0..hidden.len()).map(|sequence| Int4CohortToken { sequence, token: 1 }).collect();
        let mut normalized = vec![Bf16::from_bits(0x7fc1); H];
        let mut projected = prefill::PrefillProjectionWorkspace::try_new(hidden.len()).unwrap();
        let mut ledger = ProjectionLedger::new(ProjectionWork::default());
        let mut executor = Executor { final_norm: &scale, rope: &rope,
            sequences: &mut [], activations: &mut [], normalized: &mut normalized,
            attention: &mut [], projected: &mut projected, unpack: &mut [], kernel: PackedInt4Kernel::scalar(),
            projection: &mut None,
            steps: &steps, positions: &[], ledger: &mut ledger, control: &mut Control, completed: 0, norms: 0 };
        assert_eq!(executor.final_norm_group(&mut hidden), Err(StrictInt4Error::Boundary));
        assert_eq!(hidden, expected);
        for pass in 1..=2 {
            executor.completed = pass * PHYSICAL_LAYER_COUNT;
            for row in &mut expected { *row = norm(row, &scale).unwrap(); }
            executor.final_norm_group(&mut hidden).unwrap();
            assert_eq!(hidden, expected);
            assert_eq!(hidden.iter().map(|row| row.as_ptr()).collect::<Vec<_>>(), pointers);
        }
        assert_eq!(executor.final_norm_group(&mut hidden), Err(StrictInt4Error::Boundary));
        assert_eq!(ledger.reserved(), ProjectionWork::default());
    }
}
