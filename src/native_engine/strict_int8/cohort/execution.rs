//! Operator-major linear work with independently addressed causal attention.
use super::*;
use crate::native_engine::looprun::GroupLayerExecutor;

pub(super) struct Executor<'a, 'executor, C> {
    pub(super) final_norm: &'a [Bf16], pub(super) rope: &'a RopeTablesF32,
    pub(super) sequences: &'a mut [Sequence], pub(super) activations: &'a mut [ActivationBuffer],
    pub(super) normalized: &'a mut [Bf16], pub(super) attention: &'a mut [f32],
    pub(super) projected: &'a mut prefill::PrefillProjectionWorkspace,
    pub(super) projection: &'a mut Option<&'executor mut (dyn Int8ProjectionExecutor + 'executor)>,
    pub(super) steps: &'a [CohortToken], pub(super) positions: &'a [usize],
    pub(super) ledger: &'a mut ProjectionLedger, pub(super) control: &'a mut C,
    pub(super) completed: usize, pub(super) norms: usize,
}
impl<'w, C: DecodeStepControl> GroupLayerExecutor<Int8Layer<'w>> for Executor<'_, '_, C> {
    type HiddenGroup = Vec<Vec<Bf16>>;
    type Error = StrictInt8Error;
    fn layer_group(&mut self, binding: &LayerBinding<'_, Int8Layer<'w>>, hidden: &mut Self::HiddenGroup)
        -> Result<(), Self::Error> {
        if slot_for(binding.loop_index(), binding.layer_index()) != Some(binding.kv_slot())
            || binding.kv_slot() != self.completed || hidden.len() != self.steps.len()
            || hidden.iter().any(|row| row.len() != H) { return Err(StrictInt8Error::Boundary); }
        let layer = binding.weights();
        let operation = |kind| Int8ProjectionOp::Layer { layer: binding.layer_index(), kind };
        let rails = self.projected.active(self.steps.len())?;
        encode_norms(hidden, layer.norm1, self.activations, self.normalized, self.control)?;
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::Query),
            layer.q, self.activations, LinearRows::All, rails.query, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::Key),
            layer.k, self.activations, LinearRows::All, rails.key, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::Value),
            layer.v, self.activations, LinearRows::All, rails.value, self.ledger, self.control)?;
        attend_sequences(rails.query, rails.key, rails.value, self.steps, self.positions,
            binding.kv_slot(), self.rope, self.sequences, self.attention, self.control)?;
        for (input, row) in self.activations.iter_mut().zip(rails.query.chunks_exact(Q)) { input.encode_bf16(row)?; }
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::AttentionOutput),
            layer.o, self.activations, LinearRows::All, rails.update, self.ledger, self.control)?;
        add_rows(hidden, rails.update, self.control)?;
        encode_norms(hidden, layer.norm2, self.activations, self.normalized, self.control)?;
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::Gate),
            layer.gate, self.activations, LinearRows::All, rails.gate, self.ledger, self.control)?;
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::Up),
            layer.up, self.activations, LinearRows::All, rails.up, self.ledger, self.control)?;
        for ((input, gate), up) in self.activations.iter_mut().zip(rails.gate.chunks_exact_mut(I)).zip(rails.up.chunks_exact(I)) {
            poll(self.control)?;
            swiglu_f32_cast_back_in_place(gate, up).map_err(|_| StrictInt8Error::Primitive)?;
            input.encode_bf16(gate)?;
        }
        projection::project_batch_bf16(self.projection, operation(Int8ProjectionKind::Down),
            layer.down, self.activations, LinearRows::All, rails.update, self.ledger, self.control)?;
        add_rows(hidden, rails.update, self.control)?;
        self.completed += 1; Ok(())
    }
    fn final_norm_group(&mut self, hidden: &mut Self::HiddenGroup) -> Result<(), Self::Error> {
        if self.norms >= 2 || self.completed != (self.norms + 1) * PHYSICAL_LAYER_COUNT
            || hidden.len() != self.steps.len() { return Err(StrictInt8Error::Boundary); }
        for row in hidden {
            poll(self.control)?;
            norm_into(row, self.final_norm, self.normalized)?;
            row.copy_from_slice(self.normalized);
        }
        self.norms += 1; Ok(())
    }
}
fn add_rows<C: DecodeStepControl>(hidden: &mut [Vec<Bf16>], update: &[Bf16], control: &mut C)
    -> Result<(), StrictInt8Error> {
    if update.len() != hidden.len() * H { return Err(StrictInt8Error::Boundary); }
    for (row, update) in hidden.iter_mut().zip(update.chunks_exact(H)) {
        poll(control)?;
        residual_add_f32_cast_back_in_place(row, update).map_err(|_| StrictInt8Error::Primitive)?;
        finite(row)?;
    }
    Ok(())
}
fn encode_norms<C: DecodeStepControl>(hidden: &[Vec<Bf16>], scale: &[Bf16],
    activations: &mut [ActivationBuffer], normalized: &mut [Bf16], control: &mut C) -> Result<(), StrictInt8Error> {
    if hidden.len() != activations.len() { return Err(StrictInt8Error::Boundary); }
    for (row, input) in hidden.iter().zip(activations) {
        poll(control)?; norm_into(row, scale, normalized)?; input.encode_bf16(normalized)?;
    }
    Ok(())
}
/// Check a complete address program before its first append. Repeated sequence
/// slots are permitted ONLY for consecutive positions in one contiguous run.
/// Neither positions nor documents are padded, broadcast, sorted or repaired.
fn check_addresses(steps: &[CohortToken], positions: &[usize], slot: usize,
    sequences: &[Sequence]) -> Result<(), StrictInt8Error> {
    check_count(steps.len())?;
    if positions.len() != steps.len() { return Err(StrictInt8Error::Input); }
    let mut previous = None;
    let mut expected = 0;
    for (step, &position) in steps.iter().zip(positions) {
        if step.sequence >= sequences.len() || previous.is_some_and(|prior| prior > step.sequence) {
            return Err(StrictInt8Error::Input);
        }
        let cache = &sequences[step.sequence].cache;
        if previous != Some(step.sequence) {
            expected = cache.len_for_slot(slot).map_err(|_| StrictInt8Error::Cache)?;
        }
        if position != expected { return Err(StrictInt8Error::Cache); }
        if position >= cache.capacity_positions() { return Err(StrictInt8Error::Context); }
        expected = position.checked_add(1).ok_or(StrictInt8Error::Context)?;
        previous = Some(step.sequence);
    }
    Ok(())
}

/// No padded or broadcast attention. Validate the complete ragged address set
/// before the first KV write; each token then uses the existing scalar primitive.
/// In a packed prompt, a later token is not appended until the previous token's
/// attention has completed. Other documents never enter that cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_sequences<C: DecodeStepControl>(query: &mut [Bf16], key: &mut [Bf16], value: &[Bf16],
    steps: &[CohortToken], positions: &[usize], slot: usize, rope: &RopeTablesF32,
    sequences: &mut [Sequence], attention: &mut [f32], control: &mut C) -> Result<(), StrictInt8Error> {
    check_addresses(steps, positions, slot, sequences)?;
    if query.len() != steps.len() * Q || key.len() != steps.len() * K
        || value.len() != steps.len() * K { return Err(StrictInt8Error::Input); }
    if positions.iter().any(|&position| position >= attention.len()) { return Err(StrictInt8Error::Memory); }
    for (index, (step, &position)) in steps.iter().zip(positions).enumerate() {
        poll(control)?;
        let q = &mut query[index * Q..(index + 1) * Q];
        let k = &mut key[index * K..(index + 1) * K];
        let v = &value[index * K..(index + 1) * K];
        for head in q.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt8Error::Rope)?; }
        for head in k.chunks_exact_mut(NANBEIGE_HEAD_DIM) { rope.apply_split_half(position, head).map_err(|_| StrictInt8Error::Rope)?; }
        finite(q)?; finite(k)?; finite(v)?;
        let cache = &mut sequences[step.sequence].cache;
        cache.append_bf16(slot, position, k, v).map_err(|_| StrictInt8Error::Cache)?;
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
        let steps: Vec<_> = (0..hidden.len()).map(|sequence| CohortToken { sequence, token: 1 }).collect();
        let mut normalized = vec![Bf16::from_bits(0x7fc1); H];
        let mut projected = prefill::PrefillProjectionWorkspace::try_new(hidden.len()).unwrap();
        let mut ledger = ProjectionLedger::new(ProjectionWork::default());
        // This seam performs only the loop-boundary norms; no model, KV
        // writes or projections are simulated by the empty execution rails.
        let mut executor = Executor { final_norm: &scale, rope: &rope,
            sequences: &mut [], activations: &mut [], normalized: &mut normalized,
            attention: &mut [], projected: &mut projected, projection: &mut None, steps: &steps, positions: &[],
            ledger: &mut ledger, control: &mut Control, completed: 0, norms: 0 };
        assert_eq!(executor.final_norm_group(&mut hidden), Err(StrictInt8Error::Boundary));
        assert_eq!(hidden, expected);
        for pass in 1..=2 {
            executor.completed = pass * PHYSICAL_LAYER_COUNT;
            for row in &mut expected { *row = norm(row, &scale).unwrap(); }
            executor.final_norm_group(&mut hidden).unwrap();
            assert_eq!(hidden, expected);
            assert_eq!(hidden.iter().map(|row| row.as_ptr()).collect::<Vec<_>>(), pointers);
        }
        assert_eq!(executor.final_norm_group(&mut hidden), Err(StrictInt8Error::Boundary));
        assert_eq!(ledger.reserved(), ProjectionWork::default());
    }
}
