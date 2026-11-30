//! Full 201-tensor conversion from the existing sealed prepared-source session.
//! No whole BF16 model, whole shard, output file, or dense dequantized copy.

use std::{error::Error, fmt};
use sha2::{Digest, Sha256};
use crate::artifact::{
    converter::{ConverterError, PanelPlan, PreparedConversionInput, PINNED_REVISION, validate_nanbeige42_census},
    safetensors::{RowPanel, PINNED_SHARD_BYTES},
};
use crate::native_engine::{
    decode::{DecodeCancellationKind, DecodeStepControl},
    kv::PHYSICAL_LAYER_COUNT,
    layer::{NANBEIGE_HIDDEN_SIZE as H, NANBEIGE_INTERMEDIATE_SIZE as I,
        NANBEIGE_Q_PROJECTION_SIZE as Q, NANBEIGE_KV_PROJECTION_SIZE as K},
    lmhead::NANBEIGE_VOCAB_SIZE as V,
    portable_int8::int4::{GroupedInt4Error, convert::{GroupedInt4Matrix,
        Int4ConversionBudget, Int4ConversionError, Int4ConversionRequirement, GROUPED_INT4_RECIPE}},
    quant_algebra::MAX_MODEL_K,
    tensor::Bf16,
    weights::Bf16Matrix,
};
use super::STRICT_INT4_PROFILE;

// Shared heap ceiling for a raw source window and one decoded converter row.
const SOURCE_SCRATCH_BYTES: usize = 4 * MAX_MODEL_K;

pub(super) const PROJECTION_SHAPES: [(usize, usize); 7] =
    [(Q, H), (K, H), (K, H), (H, Q), (I, H), (I, H), (H, I)];

#[derive(Debug)]
pub enum Int4ModelError {
    Contract, Budget, Allocation, Source, NonFinite,
    Quantization(GroupedInt4Error), Cancelled(DecodeCancellationKind),
}
impl fmt::Display for Int4ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "grouped INT4 full-model source contract refused",
            Self::Budget => "grouped INT4 full-model load budget exceeded",
            Self::Allocation => "grouped INT4 full-model allocation refused",
            Self::Source => "grouped INT4 prepared source read or revalidation failed",
            Self::NonFinite => "grouped INT4 source must contain complete finite BF16 values",
            Self::Quantization(_) => "grouped INT4 matrix conversion refused",
            Self::Cancelled(_) => "grouped INT4 full-model conversion cancelled",
        })
    }
}
impl Error for Int4ModelError {}
impl From<GroupedInt4Error> for Int4ModelError {
    fn from(error: GroupedInt4Error) -> Self { Self::Quantization(error) }
}

/// Algorithmic tensor-heap bounds, not process RSS or an instruction count.
/// The host separately admits source-session metadata/hash workspace, fixed
/// stack storage, caller-owned buffers, source preparation and allocator slack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4ModelLoadRequirement {
    pub weight_payload_bytes: u64,
    pub scratch_payload_bytes: u64,
    pub source_values: u64,
    pub groups: u64,
    pub shard_revalidation_bytes: u64,
}
impl Int4ModelLoadRequirement {
    pub fn for_group_width(width: usize) -> Result<Self, Int4ModelError> {
        let mut result = Self {
            weight_payload_bytes: ((V * H + (2 * PHYSICAL_LAYER_COUNT + 1) * H) as u64) * 2,
            // A bounded raw window coexists with at most one BF16 converter row.
            scratch_payload_bytes: SOURCE_SCRATCH_BYTES as u64,
            source_values: (V * H + (2 * PHYSICAL_LAYER_COUNT + 1) * H) as u64,
            groups: 0,
            // The sealed retained handles are checked before AND after loading.
            shard_revalidation_bytes: 2 * PINNED_SHARD_BYTES,
        };
        for (rows, columns, copies) in PROJECTION_SHAPES.into_iter()
            .map(|(rows, columns)| (rows, columns, PHYSICAL_LAYER_COUNT))
            .chain(std::iter::once((V, H, 1))) {
            let matrix = Int4ConversionRequirement::for_shape(rows, columns, width)?;
            let copies = copies as u64;
            result.weight_payload_bytes = result.weight_payload_bytes
                .checked_add((matrix.packed_bytes + matrix.scale_bytes) * copies).ok_or(Int4ModelError::Budget)?;
            result.source_values = result.source_values.checked_add(matrix.source_values * copies).ok_or(Int4ModelError::Budget)?;
            result.groups = result.groups.checked_add(matrix.groups * copies).ok_or(Int4ModelError::Budget)?;
        }
        Ok(result)
    }
    pub fn peak_payload_bytes(self) -> Result<u64, Int4ModelError> {
        self.weight_payload_bytes.checked_add(self.scratch_payload_bytes).ok_or(Int4ModelError::Budget)
    }
    fn check(self, budget: Int4ModelLoadBudget) -> Result<(), Int4ModelError> {
        if self.peak_payload_bytes()? > budget.max_payload_bytes || self.source_values > budget.max_source_values
            || self.groups > budget.max_groups || self.shard_revalidation_bytes > budget.max_shard_revalidation_bytes {
            return Err(Int4ModelError::Budget);
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Int4ModelLoadBudget {
    pub max_payload_bytes: u64,
    pub max_source_values: u64,
    pub max_groups: u64,
    pub max_shard_revalidation_bytes: u64,
}

/// Source-bound candidate content identity, NOT a canonical artifact/model
/// digest or task ExecutionIdentity. It cannot be deserialized or supplied by
/// a caller. Kernel choice does not change it; group partition and bytes do.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Int4ModelIdentity {
    source_root_sha256: String,
    content_sha256: [u8; 32],
    group_width: usize,
}
impl Int4ModelIdentity {
    pub fn source_root_sha256(&self) -> &str { &self.source_root_sha256 }
    pub fn content_sha256(&self) -> [u8; 32] { self.content_sha256 }
    pub fn group_width(&self) -> usize { self.group_width }
    pub fn revision(&self) -> &'static str { PINNED_REVISION }
    pub fn profile(&self) -> &'static str { STRICT_INT4_PROFILE }
    pub fn matrix_recipe(&self) -> &'static str { GROUPED_INT4_RECIPE }
}

pub(super) struct Int4Layer {
    pub norm1: Vec<Bf16>, pub norm2: Vec<Bf16>,
    pub q: GroupedInt4Matrix, pub k: GroupedInt4Matrix, pub v: GroupedInt4Matrix,
    pub o: GroupedInt4Matrix, pub gate: GroupedInt4Matrix, pub up: GroupedInt4Matrix, pub down: GroupedInt4Matrix,
}
/// One owned immutable model; all engines borrow it. Private fields prevent
/// a partial/mixed census or caller-supplied content identity entering execution.
pub struct Int4ModelWeights {
    pub(super) embeddings: Bf16Matrix,
    pub(super) final_norm: Vec<Bf16>,
    pub(super) layers: [Int4Layer; PHYSICAL_LAYER_COUNT],
    pub(super) head: GroupedInt4Matrix,
    identity: Int4ModelIdentity,
}
impl Int4ModelWeights {
    /// Source preparation remains separately admitted by the host. All load
    /// ceilings are checked before rehash, source reads or weight allocation.
    /// The prepared source must not be mutated concurrently. Retained-handle
    /// checks detect persistent changes, not an adversarial mutate/restore race.
    /// Shard rehash polls the same control between at most 64-KiB chunks.
    /// Individual reads remain synchronous; row/group conversion and both
    /// complete retained-shard passes share the original checkpoint allowance.
    pub fn from_prepared<C: DecodeStepControl>(source: &PreparedConversionInput, group_width: usize,
        budget: Int4ModelLoadBudget, control: &mut C) -> Result<Self, Int4ModelError> {
        Int4ModelLoadRequirement::for_group_width(group_width)?.check(budget)?;
        let (census, _, plans) = source.checked_plan_parts().map_err(|_| Int4ModelError::Contract)?;
        validate_nanbeige42_census(census).map_err(|_| Int4ModelError::Contract)?;
        checkpoint(control)?;
        source.revalidate_retained_shards_with_checkpoint(|| control.prefill_checkpoint(0))
            .map_err(source_error)?;
        checkpoint(control)?;
        let input = SourceRows { source, plans };
        let embeddings = Bf16Matrix::new(V, H, read_bf16(&input, "model.embed_tokens.weight", V, H, false, control)?)
            .map_err(|_| Int4ModelError::Contract)?;
        let final_norm = read_bf16(&input, "model.norm.weight", 1, H, true, control)?;
        let head = read_linear(&input, "lm_head.weight", V, H, group_width, control)?;
        let mut layers = Vec::new();
        layers.try_reserve_exact(PHYSICAL_LAYER_COUNT).map_err(|_| Int4ModelError::Allocation)?;
        for index in 0..PHYSICAL_LAYER_COUNT {
            let prefix = format!("model.layers.{index}");
            layers.push(Int4Layer {
                norm1: read_bf16(&input, &format!("{prefix}.input_layernorm.weight"), 1, H, true, control)?,
                norm2: read_bf16(&input, &format!("{prefix}.post_attention_layernorm.weight"), 1, H, true, control)?,
                q: read_linear(&input, &format!("{prefix}.self_attn.q_proj.weight"), Q, H, group_width, control)?,
                k: read_linear(&input, &format!("{prefix}.self_attn.k_proj.weight"), K, H, group_width, control)?,
                v: read_linear(&input, &format!("{prefix}.self_attn.v_proj.weight"), K, H, group_width, control)?,
                o: read_linear(&input, &format!("{prefix}.self_attn.o_proj.weight"), H, Q, group_width, control)?,
                gate: read_linear(&input, &format!("{prefix}.mlp.gate_proj.weight"), I, H, group_width, control)?,
                up: read_linear(&input, &format!("{prefix}.mlp.up_proj.weight"), I, H, group_width, control)?,
                down: read_linear(&input, &format!("{prefix}.mlp.down_proj.weight"), H, I, group_width, control)?,
            });
        }
        let mut model = Self { embeddings, final_norm, head,
            layers: layers.try_into().map_err(|_| Int4ModelError::Contract)?,
            identity: Int4ModelIdentity { source_root_sha256: source.source_root_sha256().to_owned(),
                content_sha256: [0; 32], group_width } };
        model.identity.content_sha256 = model.digest(control)?;
        checkpoint(control)?;
        source.revalidate_retained_shards_with_checkpoint(|| control.prefill_checkpoint(0))
            .map_err(source_error)?;
        checkpoint(control)?;
        Ok(model)
    }
    pub fn identity(&self) -> &Int4ModelIdentity { &self.identity }
    pub fn group_width(&self) -> usize { self.identity.group_width }

    fn digest<C: DecodeStepControl>(&self, control: &mut C) -> Result<[u8; 32], Int4ModelError> {
        let mut hash = identity_prefix(&self.identity.source_root_sha256, self.group_width());
        frame(&mut hash, b"embed");
        for row in 0..V {
            checkpoint(control)?;
            hash_bf16(&mut hash, self.embeddings.row(row).map_err(|_| Int4ModelError::Contract)?);
        }
        frame(&mut hash, b"final_norm"); hash_bf16(&mut hash, &self.final_norm);
        frame(&mut hash, b"lm_head"); hash_matrix(&mut hash, &self.head, control)?;
        for (index, layer) in self.layers.iter().enumerate() {
            checkpoint(control)?;
            frame(&mut hash, b"layer"); hash.update((index as u64).to_le_bytes());
            frame(&mut hash, b"norm1"); hash_bf16(&mut hash, &layer.norm1);
            frame(&mut hash, b"norm2"); hash_bf16(&mut hash, &layer.norm2);
            for (name, matrix) in [("q", &layer.q), ("k", &layer.k), ("v", &layer.v), ("o", &layer.o),
                ("gate", &layer.gate), ("up", &layer.up), ("down", &layer.down)] {
                frame(&mut hash, name.as_bytes()); hash_matrix(&mut hash, matrix, control)?;
            }
        }
        checkpoint(control)?;
        Ok(hash.finalize().into())
    }
}
fn source_error(error: ConverterError) -> Int4ModelError {
    match error.cancellation_kind() {
        Some(cause) => Int4ModelError::Cancelled(cause),
        None => Int4ModelError::Source,
    }
}

fn identity_prefix(source_root: &str, width: usize) -> Sha256 {
    let mut hash = Sha256::new();
    for field in ["fnlp-candidate-int4-model-content-v1", "Nanbeige4.2-3B", PINNED_REVISION,
        STRICT_INT4_PROFILE, GROUPED_INT4_RECIPE, source_root] { frame(&mut hash, field.as_bytes()); }
    for value in [width, V, H, Q, K, I, PHYSICAL_LAYER_COUNT] { hash.update((value as u64).to_le_bytes()); }
    hash
}
fn frame(hash: &mut Sha256, bytes: &[u8]) { hash.update((bytes.len() as u64).to_le_bytes()); hash.update(bytes); }
fn hash_bf16(hash: &mut Sha256, values: &[Bf16]) {
    hash.update((values.len() as u64).to_le_bytes());
    hash_little_endian(hash, values, |value| value.to_bits().to_le_bytes());
}

// Feed contiguous little-endian bytes to SHA-256 without depending on host
// endianness, adding a second model-sized buffer, or changing frame boundaries.
// An entire 3072-element embedding row fits in one update.
fn hash_little_endian<T, const N: usize>(hash: &mut Sha256, values: &[T],
    encode: impl Fn(&T) -> [u8; N]) {
    let mut buffer = [0_u8; 8192];
    for chunk in values.chunks(buffer.len() / N) {
        let used = &mut buffer[..chunk.len() * N];
        for (destination, value) in used.chunks_exact_mut(N).zip(chunk) {
            destination.copy_from_slice(&encode(value));
        }
        hash.update(used);
    }
}
fn hash_matrix<C: DecodeStepControl>(hash: &mut Sha256, matrix: &GroupedInt4Matrix,
    control: &mut C) -> Result<(), Int4ModelError> {
    // Bound cancellation latency during the content pass too. In particular,
    // the full lm-head must not be one uninterruptible hash operation.
    for value in [matrix.rows(), matrix.columns(), matrix.group_width(),
        matrix.packed_bytes().len(), matrix.group_scales().len()] {
        hash.update((value as u64).to_le_bytes());
    }
    for bytes in matrix.packed_bytes().chunks(64 * 1024) {
        checkpoint(control)?; hash.update(bytes);
    }
    for scales in matrix.group_scales().chunks(1024) {
        checkpoint(control)?;
        hash_little_endian(hash, scales, |scale| scale.to_bits().to_le_bytes());
    }
    Ok(())
}
struct SourceRows<'a> {
    source: &'a PreparedConversionInput,
    plans: &'a [PanelPlan],
}

impl SourceRows<'_> {
    fn window(&self, name: &str, rows: usize, columns: usize) -> Result<RowWindow, Int4ModelError> {
        let plan = self.plans.iter().find(|plan| plan.tensor == name).ok_or(Int4ModelError::Contract)?;
        RowWindow::new(rows, columns, plan.largest_source_panel_bytes)
    }

    fn panel(&self, name: &str, panel: RowPanel) -> Result<Vec<u8>, Int4ModelError> {
        self.source.read_verified_panel(name, panel).map_err(source_error)
    }
}

// Each retained-handle range covers whole rows and fits both the prepared
// tensor's panel cap and the original INT4 loader scratch admission.
struct RowWindow {
    rows: usize,
    row_bytes: usize,
    per_panel: usize,
    start: usize,
    bytes: Vec<u8>,
}

impl RowWindow {
    fn new(rows: usize, columns: usize, prepared_bytes: u64) -> Result<Self, Int4ModelError> {
        if rows == 0 || columns == 0 || columns > MAX_MODEL_K { return Err(Int4ModelError::Contract); }
        let row_bytes = columns * 2;
        let available = prepared_bytes.min((SOURCE_SCRATCH_BYTES - row_bytes) as u64);
        let per_panel = available as usize / row_bytes;
        if per_panel == 0 { return Err(Int4ModelError::Budget); }
        Ok(Self { rows, row_bytes, per_panel, start: 0, bytes: Vec::new() })
    }

    fn decode(&mut self, row: usize, output: &mut [Bf16],
        read: impl FnOnce(RowPanel) -> Result<Vec<u8>, Int4ModelError>) -> Result<(), Int4ModelError> {
        if row >= self.rows || output.len() != self.row_bytes / 2 { return Err(Int4ModelError::Contract); }
        if !(self.start..self.start + self.bytes.len() / self.row_bytes).contains(&row) {
            // Release the old window before the next range read allocates.
            self.bytes = Vec::new();
            let count = self.per_panel.min(self.rows - row);
            let bytes = read(RowPanel::Rows { start_row: row as u64, row_count: count as u64 })?;
            if bytes.len() != count * self.row_bytes { return Err(Int4ModelError::Contract); }
            self.bytes = bytes;
            self.start = row;
        }
        let offset = (row - self.start) * self.row_bytes;
        decode_row(&self.bytes[offset..offset + self.row_bytes], output)
    }
}

fn read_linear<C: DecodeStepControl>(source: &SourceRows<'_>, name: &str, rows: usize,
    columns: usize, width: usize, control: &mut C) -> Result<GroupedInt4Matrix, Int4ModelError> {
    let need = Int4ConversionRequirement::for_shape(rows, columns, width)?;
    let budget = Int4ConversionBudget { max_payload_bytes: need.peak_payload_bytes().ok_or(Int4ModelError::Budget)?,
        max_source_values: need.source_values, max_groups: need.groups };
    let mut window = source.window(name, rows, columns)?;
    GroupedInt4Matrix::from_bf16_rows(rows, columns, width, budget, control, |row, output| {
        window.decode(row, output, |panel| source.panel(name, panel))
    }).map_err(|error| match error {
        Int4ConversionError::Contract(error) => Int4ModelError::Quantization(error),
        Int4ConversionError::Budget => Int4ModelError::Budget,
        Int4ConversionError::Allocation => Int4ModelError::Allocation,
        Int4ConversionError::NonFiniteSource | Int4ConversionError::ScaleUnderflow => Int4ModelError::NonFinite,
        Int4ConversionError::Source(error) => error,
        Int4ConversionError::Cancelled(cause) => Int4ModelError::Cancelled(cause),
    })
}
fn read_bf16<C: DecodeStepControl>(source: &SourceRows<'_>, name: &str, rows: usize,
    columns: usize, vector: bool, control: &mut C) -> Result<Vec<Bf16>, Int4ModelError> {
    let length = rows.checked_mul(columns).ok_or(Int4ModelError::Contract)?;
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|_| Int4ModelError::Allocation)?;
    if vector {
        checkpoint(control)?;
        values.resize(length, Bf16::from_bits(0));
        let result = source.panel(name, RowPanel::WholeTensor);
        checkpoint(control)?;
        decode_row(&result?, &mut values)?;
    } else {
        let mut window = source.window(name, rows, columns)?;
        for row in 0..rows {
            checkpoint(control)?;
            // Initialize only the pending output row between cancellation checks.
            let start = values.len();
            values.resize(start + columns, Bf16::from_bits(0));
            let result = window.decode(row, &mut values[start..], |panel| source.panel(name, panel));
            checkpoint(control)?;
            result?;
        }
    }
    Ok(values)
}
fn decode_row(bytes: &[u8], output: &mut [Bf16]) -> Result<(), Int4ModelError> {
    if output.len().checked_mul(2) != Some(bytes.len()) { return Err(Int4ModelError::Contract); }
    for (out, pair) in output.iter_mut().zip(bytes.chunks_exact(2)) {
        let value = Bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]]));
        if !value.to_f32().is_finite() { return Err(Int4ModelError::NonFinite); }
        *out = value;
    }
    Ok(())
}
pub(super) fn checkpoint<C: DecodeStepControl>(control: &mut C) -> Result<(), Int4ModelError> {
    match control.prefill_checkpoint(0) { Some(cause) => Err(Int4ModelError::Cancelled(cause)), None => Ok(()) }
}

/// Synthetic projection/protocol fixture only. Its deliberately tiny tensors
/// are NOT a decoder model, pinned-source evidence or a model-quality oracle.
/// Only tests can bypass the complete production loader's 201-tensor census.
#[cfg(test)]
pub(crate) fn projection_fixture(group_width: usize)
    -> (Int4ModelWeights, crate::native_engine::portable_int8::ActivationBuffer) {
    struct Continue;
    impl DecodeStepControl for Continue {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }
    let matrix = |rows: usize, seed: usize| {
        let values: Vec<_> = (0..rows * 6).map(|i| Bf16::from_f32(
            ((i * 7 + seed) % 37) as f32 - 18.0)).collect();
        let need = Int4ConversionRequirement::for_shape(rows, 6, group_width).unwrap();
        GroupedInt4Matrix::from_bf16(rows, 6, group_width, &values, Int4ConversionBudget {
            max_payload_bytes: need.peak_payload_bytes().unwrap(), max_source_values: need.source_values,
            max_groups: need.groups }, &mut Continue).unwrap()
    };
    let model = Int4ModelWeights {
        embeddings: Bf16Matrix::new(10, 6, vec![Bf16::from_f32(1.0); 60]).unwrap(),
        final_norm: vec![Bf16::from_f32(1.0); 6],
        layers: std::array::from_fn(|layer| Int4Layer {
            norm1: vec![Bf16::from_f32(1.0); 6], norm2: vec![Bf16::from_f32(1.0); 6],
            q: matrix(6, layer * 7), k: matrix(6, layer * 7 + 1), v: matrix(6, layer * 7 + 2),
            o: matrix(6, layer * 7 + 3), gate: matrix(6, layer * 7 + 4),
            up: matrix(6, layer * 7 + 5), down: matrix(6, layer * 7 + 6),
        }),
        head: matrix(10, 31),
        identity: Int4ModelIdentity {
            source_root_sha256: "synthetic-int4-projection-protocol-fixture".to_owned(),
            content_sha256: Sha256::digest(format!("test-only-int4-projection-width-{group_width}").as_bytes()).into(),
            group_width,
        },
    };
    let mut input = crate::native_engine::portable_int8::ActivationBuffer::try_new(6).unwrap();
    input.encode_f32(&[-3.0, 127.0, -12.0, 0.0, 2.5, -55.0]).unwrap();
    (model, input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_source_cancellation_reaches_the_native_model_boundary_unchanged() {
        use crate::artifact::safetensors::SafetensorsError;
        use DecodeCancellationKind::*;
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
            ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            for error in [ConverterError::Cancelled(cause),
                ConverterError::Safetensors(SafetensorsError::Cancelled(cause))] {
                assert!(matches!(source_error(error), Int4ModelError::Cancelled(observed) if observed == cause));
            }
        }
        assert!(matches!(source_error(ConverterError::Arithmetic { invariant: "fixture" }), Int4ModelError::Source));
    }

    #[test]
    fn complete_census_work_and_memory_are_admitted_together() {
        let need = Int4ModelLoadRequirement::for_group_width(128).unwrap();
        assert_eq!(need.source_values * 2, crate::artifact::converter::PINNED_LOGICAL_PAYLOAD_BYTES);
        assert_eq!(need.scratch_payload_bytes, 43_008);
        let budget = Int4ModelLoadBudget { max_payload_bytes: need.peak_payload_bytes().unwrap(),
            max_source_values: need.source_values, max_groups: need.groups,
            max_shard_revalidation_bytes: need.shard_revalidation_bytes };
        assert!(need.check(budget).is_ok());
        for axis in 0..4 {
            let mut bad = budget;
            match axis { 0 => bad.max_payload_bytes -= 1, 1 => bad.max_source_values -= 1,
                2 => bad.max_groups -= 1, _ => bad.max_shard_revalidation_bytes -= 1 }
            assert!(matches!(need.check(bad), Err(Int4ModelError::Budget)));
        }
        for width in [0, MAX_MODEL_K + 1, usize::MAX] { assert!(Int4ModelLoadRequirement::for_group_width(width).is_err()); }
    }
    #[test]
    fn group_tail_accounting_covers_every_supported_partition() {
        let source_values = Int4ModelLoadRequirement::for_group_width(1).unwrap().source_values;
        for width in 1..=MAX_MODEL_K {
            let need = Int4ModelLoadRequirement::for_group_width(width).unwrap();
            let groups: u64 = PROJECTION_SHAPES.iter().map(|&(n, k)| (n * k.div_ceil(width)) as u64).sum::<u64>()
                * PHYSICAL_LAYER_COUNT as u64 + (V * H.div_ceil(width)) as u64;
            assert_eq!(need.groups, groups); assert_eq!(need.source_values, source_values);
        }
    }
    #[test]
    fn row_decode_rejects_truncation_extra_bytes_and_every_nonfinite_encoding() {
        for bits in 0_u32..=u16::MAX as u32 {
            let mut output = [Bf16::from_bits(0)];
            let result = decode_row(&(bits as u16).to_le_bytes(), &mut output);
            assert_eq!(result.is_ok(), f32::from_bits(bits << 16).is_finite());
            if result.is_ok() { assert_eq!(output[0].to_bits(), bits as u16); }
        }
        for bytes in [&[][..], &[1][..], &[1, 2, 3][..], &[1, 2, 3, 4][..]] {
            assert!(decode_row(bytes, &mut [Bf16::from_bits(0)]).is_err());
        }
    }
    #[test]
    fn source_windows_obey_both_budgets_and_preserve_all_rows_including_the_tail() {
        for columns in [1, H, Q, MAX_MODEL_K] {
            for prepared_rows in [1, 2, 11] {
                let rows = 17;
                let cap = (prepared_rows * columns * 2) as u64;
                let mut window = RowWindow::new(rows, columns, cap).unwrap();
                let mut calls = 0;
                let mut next = 0;
                let mut output = vec![Bf16::from_bits(0); columns];
                for row in 0..rows {
                    window.decode(row, &mut output, |panel| {
                        let RowPanel::Rows { start_row, row_count } = panel else { panic!("expected row range") };
                        assert_eq!(start_row as usize, next);
                        let count = row_count as usize;
                        next += count;
                        calls += 1;
                        assert!(count * columns * 2 <= cap as usize);
                        assert!((count + 1) * columns * 2 <= SOURCE_SCRATCH_BYTES);
                        Ok((start_row as u16..next as u16).flat_map(|r|
                            (0..columns).flat_map(move |k| (r + k as u16).to_le_bytes())).collect())
                    }).unwrap();
                    assert!(output.iter().enumerate().all(|(k, v)| v.to_bits() == (row + k) as u16));
                }
                assert_eq!(next, rows);
                assert_eq!(calls, rows.div_ceil(window.per_panel));
            }
        }
        assert!(RowWindow::new(1, H, (H * 2 - 1) as u64).is_err());
        let mut window = RowWindow::new(2, 1, 4).unwrap();
        let mut output = [Bf16::from_bits(0)];
        assert!(window.decode(0, &mut output, |_| Ok(vec![1, 2])).is_err());
        assert!(window.decode(0, &mut output, |_| Ok(vec![0, 0, 0x80, 0x7f])).is_ok());
        assert!(matches!(window.decode(1, &mut output, |_| panic!("cached row")),
            Err(Int4ModelError::NonFinite)));
    }

    #[test]
    fn blocked_model_hash_preserves_scalar_framing_and_every_storage_bit() {
        let values = (0..=u16::MAX).map(Bf16::from_bits).collect::<Vec<_>>();
        for width in [1, H, 4095, 4096, 4097, MAX_MODEL_K] {
            let mut old = Sha256::new();
            let mut new = Sha256::new();
            for row in values.chunks(width) {
                old.update((row.len() as u64).to_le_bytes());
                for value in row { old.update(value.to_bits().to_le_bytes()); }
                hash_bf16(&mut new, row);
            }
            assert_eq!(old.finalize(), new.finalize());
        }
        let scales = (0..4097_u32).map(|index| f32::from_bits(index.wrapping_mul(0x9e37_79b9)))
            .collect::<Vec<_>>();
        let mut old = Sha256::new();
        for scale in &scales { old.update(scale.to_bits().to_le_bytes()); }
        let mut new = Sha256::new();
        hash_little_endian(&mut new, &scales, |scale| scale.to_bits().to_le_bytes());
        assert_eq!(old.finalize(), new.finalize());
    }

    #[test]
    fn identity_binds_source_partition_roles_and_exact_bf16_bits() {
        let digest = |root: &str, width, role: &[u8], bits| {
            let mut hash = identity_prefix(root, width); frame(&mut hash, role);
            hash_bf16(&mut hash, &[Bf16::from_bits(bits)]); <[u8; 32]>::from(hash.finalize())
        };
        let base = digest("source-a", 128, b"q", 0);
        assert_ne!(base, digest("source-b", 128, b"q", 0));
        assert_ne!(base, digest("source-a", 127, b"q", 0));
        assert_ne!(base, digest("source-a", 128, b"k", 0));
        assert_ne!(base, digest("source-a", 128, b"q", 0x8000));
    }
}

/// Digest-pinned local candidate snapshots; never canonical FNLPQ activation.
pub mod snapshot;
