//! The pinned eager bf16 reference forward for Nanbeige4.2-3B.
//!
//! This is deliberately the semantic, not performance, implementation.  It
//! shares the single 44-binding loop runner with every other profile, keeps
//! activations and K/V in bf16 at the named cast boundaries, and exports only
//! the final untied lm-head logits as f32.

use std::{error::Error, fmt, path::Path};

use crate::artifact::safetensors::{
    DEFAULT_MAX_RANGE_BYTES, RowPanel, SafetensorDtype, SafetensorsRangeIndex,
};

use super::{
    attention::{AttentionError, eager_gqa_attention_in_place_with_scratch},
    decode::{DecodeCancellationKind, DecodeStepControl},
    kv::{
        KV_BYTES_PER_TOKEN, KV_ELEMENTS_PER_POSITION, KV_SLOT_COUNT, KvCache, KvCacheError, LOOP_COUNT,
        PHYSICAL_LAYER_COUNT, slot_for,
    },
    layer::{
        HfBf16EagerLayerWeights, HfBf16LayerError, NANBEIGE_HIDDEN_SIZE,
        NANBEIGE_INTERMEDIATE_SIZE, NANBEIGE_KV_PROJECTION_SIZE, NANBEIGE_Q_PROJECTION_SIZE,
    },
    lmhead::{NANBEIGE_VOCAB_SIZE, export_logits_f32, greedy_argmax},
    looprun::{LayerBinding, LayerExecutor, LoopRunner, PositionContext},
    nn::{RMS_NORM_EPSILON, embedding_row_stays_bf16, rms_norm_f32_reduce_cast_back},
    rope::{NANBEIGE_HEAD_DIM, RopeError, RopeTablesF32},
    tensor::Bf16,
    weights::{Bf16Matrix, WeightShapeError},
};

pub mod candidate_scoring;

/// The execution-identity label selected by this exact cast schedule.
pub const HF_BF16_EAGER_PROFILE: &str = "hf-bf16-eager";

/// A refusal while materializing the explicit test/oracle source closure.
///
/// Production activation remains artifact-led; this source loader exists only
/// for the model-gated `hf-bf16-eager` conformance route and is never reached
/// from the CLI or ordinary model activation path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HfBf16EagerSourceError {
    /// The pinned source closure failed authenticated range-index construction.
    SourceClosure { detail: String },
    /// A named source tensor was absent or disagreed with its fixed bf16 shape.
    TensorContract { tensor: String, detail: String },
    /// A bounded, authenticated source panel could not be read.
    TensorRead { tensor: String, detail: String },
    /// A source tensor could not form its declared row-major matrix.
    TensorMatrix { tensor: String, detail: String },
    /// The assembled tensors failed the eager engine's one-model validation.
    ModelContract { detail: String },
}

impl fmt::Display for HfBf16EagerSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceClosure { detail } => {
                write!(formatter, "hf-bf16 eager source closure rejected: {detail}")
            }
            Self::TensorContract { tensor, detail } => {
                write!(
                    formatter,
                    "hf-bf16 eager source tensor {tensor} rejected: {detail}"
                )
            }
            Self::TensorRead { tensor, detail } => {
                write!(
                    formatter,
                    "hf-bf16 eager source tensor {tensor} unreadable: {detail}"
                )
            }
            Self::TensorMatrix { tensor, detail } => {
                write!(
                    formatter,
                    "hf-bf16 eager source tensor {tensor} has invalid matrix: {detail}"
                )
            }
            Self::ModelContract { detail } => {
                write!(
                    formatter,
                    "hf-bf16 eager assembled model rejected: {detail}"
                )
            }
        }
    }
}

impl Error for HfBf16EagerSourceError {}

/// Shape-checked bf16 model tensors used by the eager semantic oracle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HfBf16EagerWeights {
    /// Vocabulary embedding table. Rows remain bf16 at the embedding boundary.
    pub embeddings: Bf16Matrix,
    /// The 22 physical layers reused in both logical loop passes.
    pub layers: [HfBf16EagerLayerWeights; PHYSICAL_LAYER_COUNT],
    /// The same final RMSNorm applied after each 22-layer pass.
    pub final_norm: Vec<Bf16>,
    /// Untied output projection with f32 logit export.
    pub lm_head: Bf16Matrix,
}

/// One completed eager forward position and its replay-relevant boundaries.
#[derive(Clone, Debug, PartialEq)]
pub struct HfBf16EagerForward {
    /// The common cache/RoPE/causal position used in both loop passes.
    pub position: usize,
    /// One post-MLP hidden state from each of the 44 logical layer executions.
    /// These are the profile-owned L2 taps; the two loop norms remain distinct.
    pub layer_outputs: Vec<HfBf16EagerLayerOutput>,
    /// Post-loop states; index zero is precisely the input to loop two.
    pub post_loop_norms: [Vec<Bf16>; LOOP_COUNT],
    /// Untied lm-head output, exported in f32 without an activation cast-back.
    pub logits: Vec<f32>,
    /// Deterministic first-index-wins greedy selection over `logits`.
    pub greedy_token: usize,
}

/// One L2-visible post-layer hidden state from the shared two-pass schedule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HfBf16EagerLayerOutput {
    /// Zero-based pass index.
    pub loop_index: usize,
    /// Zero-based physical layer index.
    pub layer_index: usize,
    /// Resolved logical K/V slot, always `layer + loop * 22`.
    pub kv_slot: usize,
    /// Post-MLP residual hidden state in the profile's bf16 activation dtype.
    pub hidden: Vec<Bf16>,
}

/// A typed refusal from the eager bf16 profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HfBf16EagerError {
    /// A top-level model tensor disagreed with the one-model wedge shape.
    ModelMatrixShape {
        name: &'static str,
        rows: usize,
        columns: usize,
        expected_rows: usize,
        expected_columns: usize,
    },
    /// A top-level norm vector disagreed with the hidden width.
    ModelVectorShape {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// The combined context-dependent buffer payload cannot fit in memory addressing.
    ContextBufferOverflow { positions: usize },
    /// A caller stopped native execution between projection tiles or attention positions.
    Cancelled(DecodeCancellationKind),
    /// A native activation or full-vocabulary output could not be reserved.
    ProjectionAllocation,
    /// A physical decoder layer failed its own no-bias shape check.
    Layer(HfBf16LayerError),
    /// A projection or embedding-row lookup failed.
    Weights(WeightShapeError),
    /// A 44-slot K/V append/read invariant failed.
    Kv(KvCacheError),
    /// Eager GQA grouping or attention failed.
    Attention(AttentionError),
    /// Admitted-cap RoPE lookup/application failed.
    Rope(RopeError),
    /// The requested input id is outside the fixed vocabulary.
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    /// Prior decoding left one of the 44 logical K/V slots at another length.
    DivergentCacheLength {
        slot: usize,
        expected_positions: usize,
        actual_positions: usize,
    },
    /// The fixed loop runner delivered an impossible boundary callback order.
    InvalidRunnerBoundary,
    /// The untied lm_head unexpectedly contained no output rows.
    EmptyLogits,
    /// Prefill must contain at least one token position to execute.
    EmptyPrefill,
}

impl From<HfBf16LayerError> for HfBf16EagerError {
    fn from(value: HfBf16LayerError) -> Self {
        Self::Layer(value)
    }
}

impl From<WeightShapeError> for HfBf16EagerError {
    fn from(value: WeightShapeError) -> Self {
        Self::Weights(value)
    }
}

impl From<KvCacheError> for HfBf16EagerError {
    fn from(value: KvCacheError) -> Self {
        Self::Kv(value)
    }
}

impl From<AttentionError> for HfBf16EagerError {
    fn from(value: AttentionError) -> Self {
        Self::Attention(value)
    }
}

impl From<RopeError> for HfBf16EagerError {
    fn from(value: RopeError) -> Self {
        Self::Rope(value)
    }
}

impl HfBf16EagerWeights {
    /// Materialize the authenticated pinned source closure for the
    /// model-gated semantic-oracle route.
    ///
    /// This intentionally reads one bounded row panel at a time: the source
    /// index verifies the complete closure before exposing a byte range, and
    /// this adapter never maps a shard or opens an unchecked tensor path.
    pub fn from_pinned_source(
        source_dir: impl AsRef<Path>,
    ) -> Result<Self, HfBf16EagerSourceError> {
        let source =
            SafetensorsRangeIndex::open_pinned_nanbeige42(source_dir).map_err(|error| {
                HfBf16EagerSourceError::SourceClosure {
                    detail: error.to_string(),
                }
            })?;
        let embeddings = read_pinned_matrix(
            &source,
            "model.embed_tokens.weight",
            NANBEIGE_VOCAB_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?;
        let final_norm = read_pinned_vector(&source, "model.norm.weight", NANBEIGE_HIDDEN_SIZE)?;
        let lm_head = read_pinned_matrix(
            &source,
            "lm_head.weight",
            NANBEIGE_VOCAB_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?;
        let layer_values = (0..PHYSICAL_LAYER_COUNT)
            .map(|layer_index| read_pinned_layer(&source, layer_index))
            .collect::<Result<Vec<_>, _>>()?;
        let layers =
            layer_values
                .try_into()
                .map_err(|observed: Vec<HfBf16EagerLayerWeights>| {
                    HfBf16EagerSourceError::ModelContract {
                        detail: format!(
                            "expected {PHYSICAL_LAYER_COUNT} physical layers, materialized {}",
                            observed.len()
                        ),
                    }
                })?;
        let weights = Self {
            embeddings,
            layers,
            final_norm,
            lm_head,
        };
        weights
            .validate()
            .map_err(|error| HfBf16EagerSourceError::ModelContract {
                detail: format!("{error:?}"),
            })?;
        Ok(weights)
    }

    fn validate(&self) -> Result<(), HfBf16EagerError> {
        validate_matrix(
            "embeddings",
            &self.embeddings,
            NANBEIGE_VOCAB_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?;
        for layer in &self.layers {
            layer.validate()?;
        }
        if self.final_norm.len() != NANBEIGE_HIDDEN_SIZE {
            return Err(HfBf16EagerError::ModelVectorShape {
                name: "final_norm",
                expected: NANBEIGE_HIDDEN_SIZE,
                actual: self.final_norm.len(),
            });
        }
        validate_matrix(
            "lm_head",
            &self.lm_head,
            NANBEIGE_VOCAB_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )
    }
}

fn read_pinned_layer(
    source: &SafetensorsRangeIndex,
    layer_index: usize,
) -> Result<HfBf16EagerLayerWeights, HfBf16EagerSourceError> {
    let prefix = format!("model.layers.{layer_index}");
    Ok(HfBf16EagerLayerWeights {
        input_norm: read_pinned_vector(
            source,
            &format!("{prefix}.input_layernorm.weight"),
            NANBEIGE_HIDDEN_SIZE,
        )?,
        q_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.self_attn.q_proj.weight"),
            NANBEIGE_Q_PROJECTION_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?,
        k_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.self_attn.k_proj.weight"),
            NANBEIGE_KV_PROJECTION_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?,
        v_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.self_attn.v_proj.weight"),
            NANBEIGE_KV_PROJECTION_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?,
        o_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.self_attn.o_proj.weight"),
            NANBEIGE_HIDDEN_SIZE,
            NANBEIGE_Q_PROJECTION_SIZE,
        )?,
        post_attention_norm: read_pinned_vector(
            source,
            &format!("{prefix}.post_attention_layernorm.weight"),
            NANBEIGE_HIDDEN_SIZE,
        )?,
        gate_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.mlp.gate_proj.weight"),
            NANBEIGE_INTERMEDIATE_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?,
        up_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.mlp.up_proj.weight"),
            NANBEIGE_INTERMEDIATE_SIZE,
            NANBEIGE_HIDDEN_SIZE,
        )?,
        down_proj: read_pinned_matrix(
            source,
            &format!("{prefix}.mlp.down_proj.weight"),
            NANBEIGE_HIDDEN_SIZE,
            NANBEIGE_INTERMEDIATE_SIZE,
        )?,
    })
}

fn read_pinned_vector(
    source: &SafetensorsRangeIndex,
    tensor: &str,
    length: usize,
) -> Result<Vec<Bf16>, HfBf16EagerSourceError> {
    check_pinned_tensor(source, tensor, &[length])?;
    let bytes = source
        .read_range(tensor, RowPanel::WholeTensor)
        .map_err(|error| HfBf16EagerSourceError::TensorRead {
            tensor: tensor.to_owned(),
            detail: error.to_string(),
        })?;
    let mut values = Vec::with_capacity(length);
    append_bf16_values(tensor, &mut values, &bytes, length)?;
    Ok(values)
}

fn read_pinned_matrix(
    source: &SafetensorsRangeIndex,
    tensor: &str,
    rows: usize,
    columns: usize,
) -> Result<Bf16Matrix, HfBf16EagerSourceError> {
    check_pinned_tensor(source, tensor, &[rows, columns])?;
    let expected_values =
        rows.checked_mul(columns)
            .ok_or_else(|| HfBf16EagerSourceError::TensorContract {
                tensor: tensor.to_owned(),
                detail: "matrix element count overflowed usize".to_owned(),
            })?;
    let row_bytes = columns
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: "matrix row byte count overflowed usize".to_owned(),
        })?;
    let panel_cap = usize::try_from(DEFAULT_MAX_RANGE_BYTES).map_err(|_| {
        HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: "bounded source panel cap does not fit usize".to_owned(),
        }
    })?;
    let rows_per_panel = panel_cap / row_bytes;
    if rows_per_panel == 0 {
        return Err(HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: format!(
                "one {row_bytes}-byte row exceeds bounded source panel cap {panel_cap}"
            ),
        });
    }

    let mut values = Vec::with_capacity(expected_values);
    let mut start_row = 0_usize;
    while start_row < rows {
        let row_count = rows_per_panel.min(rows - start_row);
        let source_start =
            u64::try_from(start_row).map_err(|_| HfBf16EagerSourceError::TensorContract {
                tensor: tensor.to_owned(),
                detail: "row start does not fit source range index".to_owned(),
            })?;
        let source_count =
            u64::try_from(row_count).map_err(|_| HfBf16EagerSourceError::TensorContract {
                tensor: tensor.to_owned(),
                detail: "row count does not fit source range index".to_owned(),
            })?;
        let bytes = source
            .read_range(
                tensor,
                RowPanel::Rows {
                    start_row: source_start,
                    row_count: source_count,
                },
            )
            .map_err(|error| HfBf16EagerSourceError::TensorRead {
                tensor: tensor.to_owned(),
                detail: error.to_string(),
            })?;
        append_bf16_values(tensor, &mut values, &bytes, row_count * columns)?;
        start_row += row_count;
    }
    Bf16Matrix::new(rows, columns, values).map_err(|error| HfBf16EagerSourceError::TensorMatrix {
        tensor: tensor.to_owned(),
        detail: format!("{error:?}"),
    })
}

fn check_pinned_tensor(
    source: &SafetensorsRangeIndex,
    tensor: &str,
    expected_shape: &[usize],
) -> Result<(), HfBf16EagerSourceError> {
    let expected_shape = expected_shape
        .iter()
        .copied()
        .map(u64::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: "expected shape does not fit source index dimensions".to_owned(),
        })?;
    let expected_values = expected_shape
        .iter()
        .try_fold(1_u64, |total, dimension| total.checked_mul(*dimension));
    let expected_bytes = expected_values
        .and_then(|values| values.checked_mul(SafetensorDtype::Bf16.byte_width()))
        .ok_or_else(|| HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: "expected bf16 byte count overflowed u64".to_owned(),
        })?;
    let observed = source
        .census()
        .into_iter()
        .find(|entry| entry.name == tensor)
        .ok_or_else(|| HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: "tensor is absent from the verified source census".to_owned(),
        })?;
    if observed.dtype != SafetensorDtype::Bf16
        || observed.shape != expected_shape
        || observed.len != expected_bytes
    {
        return Err(HfBf16EagerSourceError::TensorContract {
            tensor: tensor.to_owned(),
            detail: format!(
                "expected dtype={} shape={expected_shape:?} bytes={expected_bytes}; observed dtype={} shape={:?} bytes={}",
                SafetensorDtype::Bf16.as_str(),
                observed.dtype.as_str(),
                observed.shape,
                observed.len,
            ),
        });
    }
    Ok(())
}

fn append_bf16_values(
    tensor: &str,
    destination: &mut Vec<Bf16>,
    bytes: &[u8],
    expected_values: usize,
) -> Result<(), HfBf16EagerSourceError> {
    let expected_bytes = expected_values
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| HfBf16EagerSourceError::TensorRead {
            tensor: tensor.to_owned(),
            detail: "expected bf16 panel byte count overflowed usize".to_owned(),
        })?;
    if bytes.len() != expected_bytes {
        return Err(HfBf16EagerSourceError::TensorRead {
            tensor: tensor.to_owned(),
            detail: format!(
                "expected {expected_bytes} bytes for {expected_values} bf16 values, read {}",
                bytes.len()
            ),
        });
    }
    destination.extend(
        bytes
            .chunks_exact(std::mem::size_of::<u16>())
            .map(|pair| Bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]]))),
    );
    Ok(())
}

/// The one-model eager semantic reference engine.
#[derive(Clone, Debug)]
pub struct HfBf16EagerEngine {
    weights: HfBf16EagerWeights,
    kv_cache: KvCache,
    rope: RopeTablesF32,
    attention_scratch: Vec<f32>,
}

impl HfBf16EagerEngine {
    /// Heap payload of the context buffers reserved by a new engine: all 44
    /// K/V pairs, the RoPE inverse-frequency and cos/sin tables, and the
    /// reusable f32 attention scores. Hosts can price these bytes before
    /// constructing an engine. Model weights, transient activations, output,
    /// and allocator overhead require separate admission.
    pub fn context_buffer_bytes(positions: usize) -> Result<usize, HfBf16EagerError> {
        if positions == 0 { return Err(RopeError::ZeroAdmittedContext.into()); }
        let rope_row_bytes = NANBEIGE_HEAD_DIM * size_of::<f32>();
        let inverse_frequency_bytes = rope_row_bytes / 2;
        let bytes_per_position = KV_BYTES_PER_TOKEN + rope_row_bytes + size_of::<f32>();
        positions.checked_mul(bytes_per_position)
            .and_then(|bytes| bytes.checked_add(inverse_frequency_bytes))
            .ok_or(HfBf16EagerError::ContextBufferOverflow { positions })
    }

    /// Validates every fixed tensor shape and provisions all bf16 K/V slots
    /// and RoPE rows before entering the token loop. One f32 per admitted
    /// position serves every query head and logical layer across requests.
    pub fn new(
        weights: HfBf16EagerWeights,
        admitted_context_cap: usize,
    ) -> Result<Self, HfBf16EagerError> {
        weights.validate()?;
        Self::context_buffer_bytes(admitted_context_cap)?;
        let kv_cache = KvCache::try_with_capacity(admitted_context_cap)?;
        let rope = RopeTablesF32::nanbeige(admitted_context_cap)?;
        let mut attention_scratch = Vec::new();
        attention_scratch.try_reserve_exact(admitted_context_cap)
            .map_err(|_| AttentionError::Allocation)?;
        attention_scratch.resize(admitted_context_cap, 0.0);
        Ok(Self {
            kv_cache,
            rope,
            attention_scratch,
            weights,
        })
    }

    /// Returns the profile selected by this engine.
    #[must_use]
    pub const fn profile(&self) -> &'static str {
        HF_BF16_EAGER_PROFILE
    }

    /// Exposes the shared cache for slot-depth conformance assertions.
    #[must_use]
    pub const fn kv_cache(&self) -> &KvCache {
        &self.kv_cache
    }

    /// Decodes one token through `22 layers -> norm -> 22 layers -> norm`.
    pub fn decode(&mut self, token_id: u32) -> Result<HfBf16EagerForward, HfBf16EagerError> {
        let position = self.sequence_len()?;
        let mut taps = EagerTaps {
            layer_outputs: Vec::with_capacity(KV_SLOT_COUNT),
            post_loop_norms: [Vec::new(), Vec::new()],
        };
        let hidden = self.forward_at(token_id, position, Some(&mut taps))?;
        let logits = export_logits_f32(&hidden, &self.weights.lm_head)?;
        let greedy_token = greedy_argmax(&logits).ok_or(HfBf16EagerError::EmptyLogits)?;
        Ok(HfBf16EagerForward {
            position,
            layer_outputs: taps.layer_outputs,
            post_loop_norms: taps.post_loop_norms,
            logits,
            greedy_token,
        })
    }

    /// Advance all 44 cache slots and both loop norms. Only token-selection
    /// positions need logits. Diagnostic taps are collected only by decode.
    #[cfg(test)]
    fn advance_for_selection(&mut self, token_id: u32, project: bool)
        -> Result<Option<Vec<f32>>, HfBf16EagerError> {
        let position = self.sequence_len()?;
        let hidden = self.forward_at(token_id, position, None)?;
        if project {
            Ok(Some(export_logits_f32(&hidden, &self.weights.lm_head)?))
        } else {
            Ok(None)
        }
    }

    /// Run an untapped scalar position against the original request control.
    /// A fixed boundary throughout the forward keeps internal matrix/attention
    /// polls from counting as new prompt or generated tokens.
    pub(crate) fn advance_controlled<C: DecodeStepControl>(&mut self, token: u32, project: bool,
        boundary: EagerBoundary, control: &mut C) -> Result<Option<Vec<f32>>, HfBf16EagerError> {
        self.with_controlled_hidden(token, boundary, control, |hidden, head, control| {
            if project {
                Ok(Some(collect_projection(head, hidden, control, |row| row.to_f32())?))
            } else {
                Ok(None)
            }
        })
    }

    /// Ordered-generation greedy projection. A non-finite row or unexpected
    /// vocabulary width rejects the whole head. Equal signed zeros retain
    /// the first token ID just like the ordered generation processors.
    pub(crate) fn advance_finite_greedy<C: DecodeStepControl>(&mut self, token: u32, width: usize,
        boundary: EagerBoundary, control: &mut C) -> Result<Option<u32>, HfBf16EagerError> {
        self.with_controlled_hidden(token, boundary, control, |hidden, head, control| {
            finite_greedy_rows(head.projected_rows(hidden)?, width, control)
        })
    }

    /// Raw greedy selection retains only the maximum unless the caller needs
    /// every row for the logprob denominator. Both paths poll the same request.
    pub(crate) fn advance_greedy_with_control<C: DecodeStepControl>(&mut self, token: u32,
        capture_logits: bool, boundary: EagerBoundary, control: &mut C)
        -> Result<(usize, Option<Vec<f32>>), HfBf16EagerError> {
        self.with_controlled_hidden(token, boundary, control, |hidden, head, control| {
            if capture_logits {
                let logits = collect_projection(head, hidden, control, |row| row.to_f32())?;
                let selected = greedy_argmax(&logits).ok_or(HfBf16EagerError::EmptyLogits)?;
                return Ok((selected, Some(logits)));
            }
            let mut best = super::lmhead::GreedyMaximum::default();
            if let Some(cause) = control.checkpoint(0) { return Err(HfBf16EagerError::Cancelled(cause)); }
            visit_rows(head.projected_rows(hidden)?, control, |index, row| best.observe(index, row.to_f32()))?;
            Ok((best.token().ok_or(HfBf16EagerError::EmptyLogits)?, None))
        })
    }

    fn with_controlled_hidden<C: DecodeStepControl, T>(&mut self, token: u32,
        boundary: EagerBoundary, control: &mut C,
        select: impl FnOnce(&[Bf16], &Bf16Matrix, &mut EagerControl<'_, C>) -> Result<T, HfBf16EagerError>,
    ) -> Result<T, HfBf16EagerError> {
        let position = self.sequence_len()?;
        let mut control = EagerControl { boundary, inner: control };
        let result = self.forward_at_with_control(token, position, None, &mut control)
            .and_then(|hidden| select(&hidden, &self.weights.lm_head, &mut control));
        if result.is_err() { self.kv_cache.discard_incomplete_forward(position); }
        result
    }

    fn forward_at(&mut self, token_id: u32, position: usize, taps: Option<&mut EagerTaps>)
        -> Result<Vec<Bf16>, HfBf16EagerError> {
        self.forward_at_with_control(token_id, position, taps, &mut candidate_scoring::Continue)
    }

    fn forward_at_with_control<C: DecodeStepControl>(&mut self, token_id: u32, position: usize,
        taps: Option<&mut EagerTaps>, control: &mut C) -> Result<Vec<Bf16>, HfBf16EagerError> {
        let token = usize::try_from(token_id).map_err(|_| HfBf16EagerError::TokenOutOfRange {
            token_id,
            vocab_size: NANBEIGE_VOCAB_SIZE,
        })?;
        if token >= NANBEIGE_VOCAB_SIZE {
            return Err(HfBf16EagerError::TokenOutOfRange {
                token_id,
                vocab_size: NANBEIGE_VOCAB_SIZE,
            });
        }

        let mut hidden = embedding_row_stays_bf16(self.weights.embeddings.row(token)?);
        let runner = LoopRunner::from_layer_weights(&self.weights.layers);
        let mut executor = HfBf16EagerExecutor {
            final_norm: &self.weights.final_norm,
            rope: &self.rope,
            attention_scratch: &mut self.attention_scratch,
            completed_layers: 0,
            control,
            taps,
        };
        runner.run_token(
            &mut executor,
            &mut hidden,
            PositionContext::at(position),
            &mut self.kv_cache,
        )?;
        Ok(hidden)
    }

    /// Prefills a nonempty prefix in strict token order, retaining all 44 K/V
    /// slots between positions exactly as decode does.
    pub fn prefill(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Vec<HfBf16EagerForward>, HfBf16EagerError> {
        if token_ids.is_empty() {
            return Err(HfBf16EagerError::EmptyPrefill);
        }
        token_ids
            .iter()
            .map(|&token_id| self.decode(token_id))
            .collect()
    }

    fn sequence_len(&self) -> Result<usize, HfBf16EagerError> {
        let expected_positions = self.kv_cache.len_for_slot(0)?;
        for slot in 1..KV_SLOT_COUNT {
            let actual_positions = self.kv_cache.len_for_slot(slot)?;
            if actual_positions != expected_positions {
                return Err(HfBf16EagerError::DivergentCacheLength {
                    slot,
                    expected_positions,
                    actual_positions,
                });
            }
        }
        Ok(expected_positions)
    }
}

struct EagerTaps {
    layer_outputs: Vec<HfBf16EagerLayerOutput>,
    post_loop_norms: [Vec<Bf16>; LOOP_COUNT],
}

#[derive(Clone, Copy)]
pub(crate) enum EagerBoundary { Prompt(usize), Feedback(usize) }

struct EagerControl<'a, C> { boundary: EagerBoundary, inner: &'a mut C }
impl<C: DecodeStepControl> DecodeStepControl for EagerControl<'_, C> {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        match self.boundary {
            EagerBoundary::Prompt(position) => self.inner.prefill_checkpoint(position),
            EagerBoundary::Feedback(step) => self.inner.checkpoint(step),
        }
    }
}

struct HfBf16EagerExecutor<'a, C> {
    control: &'a mut C,
    final_norm: &'a [Bf16],
    rope: &'a RopeTablesF32,
    attention_scratch: &'a mut [f32],
    completed_layers: usize,
    taps: Option<&'a mut EagerTaps>,
}

impl<C: DecodeStepControl> LayerExecutor<HfBf16EagerLayerWeights> for HfBf16EagerExecutor<'_, C> {
    type Hidden = Vec<Bf16>;
    type Error = HfBf16EagerError;

    fn layer_forward(
        &mut self,
        binding: &LayerBinding<'_, HfBf16EagerLayerWeights>,
        hidden: &mut Self::Hidden,
        positions: PositionContext,
        kv_cache: &mut KvCache,
    ) -> Result<(), Self::Error> {
        *hidden = run_hf_bf16_layer(
            binding.weights(),
            binding.loop_index(),
            binding.layer_index(),
            binding.kv_slot(),
            hidden,
            positions,
            self.rope,
            kv_cache,
            self.attention_scratch,
            self.control,
        )?;
        if let Some(taps) = &mut self.taps {
            taps.layer_outputs.push(HfBf16EagerLayerOutput {
                loop_index: binding.loop_index(),
                layer_index: binding.layer_index(),
                kv_slot: binding.kv_slot(),
                hidden: hidden.clone(),
            });
        }
        self.completed_layers += 1;
        Ok(())
    }

    fn final_rms_norm(
        &mut self,
        hidden: &mut Self::Hidden,
        _positions: PositionContext,
    ) -> Result<(), Self::Error> {
        let loop_index = self
            .completed_layers
            .checked_div(PHYSICAL_LAYER_COUNT)
            .and_then(|completed| completed.checked_sub(1))
            .filter(|&loop_index| loop_index < LOOP_COUNT)
            .ok_or(HfBf16EagerError::InvalidRunnerBoundary)?;
        *hidden = rms_norm_f32_reduce_cast_back(hidden, self.final_norm, RMS_NORM_EPSILON)
            .map_err(HfBf16LayerError::from)
            .map_err(HfBf16EagerError::from)?;
        if let Some(taps) = &mut self.taps {
            taps.post_loop_norms[loop_index] = hidden.clone();
        }
        Ok(())
    }
}

/// Input shapes are validated before reserving output. No partial projection
/// escapes cancellation. The largest matrix row is the 10,752-wide MLP down row.
fn collect_projection<C: DecodeStepControl + ?Sized, T>(matrix: &Bf16Matrix, hidden: &[Bf16],
    control: &mut C, mut export: impl FnMut(Bf16) -> T) -> Result<Vec<T>, HfBf16EagerError> {
    if let Some(cause) = control.checkpoint(0) { return Err(HfBf16EagerError::Cancelled(cause)); }
    let rows = matrix.projected_rows(hidden)?;
    let mut output = Vec::new();
    output.try_reserve_exact(rows.len()).map_err(|_| HfBf16EagerError::ProjectionAllocation)?;
    visit_rows(rows, control, |_, row| output.push(export(row)))?;
    Ok(output)
}

fn finite_greedy_rows<C: DecodeStepControl + ?Sized>(rows: impl ExactSizeIterator<Item = Bf16>,
    width: usize, control: &mut C) -> Result<Option<u32>, HfBf16EagerError> {
    if let Some(cause) = control.checkpoint(0) { return Err(HfBf16EagerError::Cancelled(cause)); }
    if rows.len() != width || width == 0 || u32::try_from(width - 1).is_err() { return Ok(None); }
    let mut valid = true;
    let mut selected = 0;
    let mut maximum = f32::NEG_INFINITY;
    visit_rows(rows, control, |index, row| {
        let value = row.to_f32();
        valid &= value.is_finite();
        if value > maximum { maximum = value; selected = index as u32; }
    })?;
    Ok(valid.then_some(selected))
}

fn visit_rows<C: DecodeStepControl + ?Sized>(rows: impl ExactSizeIterator<Item = Bf16>,
    control: &mut C, mut observe: impl FnMut(usize, Bf16)) -> Result<(), HfBf16EagerError> {
    let mut rows = rows.enumerate();
    while rows.len() != 0 {
        for (index, row) in rows.by_ref().take(32) { observe(index, row); }
        if let Some(cause) = control.checkpoint(0) { return Err(HfBf16EagerError::Cancelled(cause)); }
    }
    Ok(())
}

fn run_hf_bf16_layer<C: DecodeStepControl + ?Sized>(
    layer: &HfBf16EagerLayerWeights,
    loop_index: usize,
    layer_index: usize,
    kv_slot: usize,
    hidden: &[Bf16],
    positions: PositionContext,
    rope: &RopeTablesF32,
    cache: &mut KvCache,
    attention_scratch: &mut [f32],
    control: &mut C,
) -> Result<Vec<Bf16>, HfBf16EagerError> {
    if slot_for(loop_index, layer_index) != Some(kv_slot) {
        return Err(HfBf16EagerError::InvalidRunnerBoundary);
    }
    let attention_norm = layer.input_rms_norm(hidden)?;
    let mut query = collect_projection(&layer.q_proj, &attention_norm, control, |row| row)?;
    let mut key = collect_projection(&layer.k_proj, &attention_norm, control, |row| row)?;
    let value = collect_projection(&layer.v_proj, &attention_norm, control, |row| row)?;
    for head in query.chunks_exact_mut(NANBEIGE_HEAD_DIM) {
        rope.apply_split_half(positions.rope_position, head)?;
    }
    for head in key.chunks_exact_mut(NANBEIGE_HEAD_DIM) {
        rope.apply_split_half(positions.rope_position, head)?;
    }
    cache.append_bf16(kv_slot, positions.cache_position, &key, &value)?;
    eager_gqa_attention_in_place_with_scratch(&mut query, cache, kv_slot, attention_scratch, control)
        .map_err(|error| match error {
            AttentionError::Cancelled(cause) => HfBf16EagerError::Cancelled(cause),
            other => HfBf16EagerError::Attention(other),
        })?;
    let attention_output = collect_projection(&layer.o_proj, &query, control, |row| row)?;
    layer.finish_attention_and_mlp_with(hidden, &attention_output,
        |matrix, input| collect_projection(matrix, input, control, |row| row))
}

fn validate_matrix(
    name: &'static str,
    matrix: &Bf16Matrix,
    expected_rows: usize,
    expected_columns: usize,
) -> Result<(), HfBf16EagerError> {
    if matrix.rows() != expected_rows || matrix.columns() != expected_columns {
        return Err(HfBf16EagerError::ModelMatrixShape {
            name,
            rows: matrix.rows(),
            columns: matrix.columns(),
            expected_rows,
            expected_columns,
        });
    }
    Ok(())
}

const _: () = assert!(NANBEIGE_KV_PROJECTION_SIZE == KV_ELEMENTS_PER_POSITION);

#[cfg(test)]
mod generation_forward_tests {
    use super::*;

    // Keep the real 44-slot schedule, GQA geometry, attention and cast points.
    // Only the residual, MLP and vocabulary dimensions shrink for this fixture.
    fn matrix(rows: usize, columns: usize, offset: usize) -> Bf16Matrix {
        let values = (0..rows * columns).map(|index| {
            let centered = ((index + offset) % 13) as f32 - 6.0;
            Bf16::from_f32(centered / 128.0)
        }).collect();
        Bf16Matrix::new(rows, columns, values).unwrap()
    }

    fn small_engine() -> HfBf16EagerEngine {
        let hidden = 3;
        let query = NANBEIGE_Q_PROJECTION_SIZE;
        let kv = NANBEIGE_KV_PROJECTION_SIZE;
        let norm = vec![Bf16::from_f32(1.0); hidden];
        let weights = HfBf16EagerWeights {
            embeddings: matrix(7, hidden, 1),
            layers: std::array::from_fn(|layer| HfBf16EagerLayerWeights {
                input_norm: norm.clone(),
                q_proj: matrix(query, hidden, layer),
                k_proj: matrix(kv, hidden, layer + 1),
                v_proj: matrix(kv, hidden, layer + 2),
                o_proj: matrix(hidden, query, layer + 3),
                post_attention_norm: norm.clone(),
                gate_proj: matrix(5, hidden, layer + 4),
                up_proj: matrix(5, hidden, layer + 5),
                down_proj: matrix(hidden, 5, layer + 6),
            }),
            final_norm: norm,
            lm_head: matrix(7, hidden, 7),
        };
        // The public constructor correctly requires full production geometry.
        HfBf16EagerEngine {
            weights,
            kv_cache: KvCache::try_with_capacity(3).unwrap(),
            rope: RopeTablesF32::nanbeige(3).unwrap(),
            attention_scratch: vec![0.0; 3],
        }
    }

    #[test]
    fn context_quote_accounts_for_all_resident_payloads_before_allocation() {
        for cap in [1, 3, 8192] {
            let kv = cap * 44 * 2 * 1024 * size_of::<u16>();
            let rope = (64 + 2 * cap * 64) * size_of::<f32>();
            assert_eq!(HfBf16EagerEngine::context_buffer_bytes(cap), Ok(kv + rope + cap * size_of::<f32>()));
        }
        assert_eq!(HfBf16EagerEngine::context_buffer_bytes(0),
            Err(HfBf16EagerError::Rope(RopeError::ZeroAdmittedContext)));
        for cap in [usize::MAX / KV_BYTES_PER_TOKEN, usize::MAX] {
            assert_eq!(HfBf16EagerEngine::context_buffer_bytes(cap),
                Err(HfBf16EagerError::ContextBufferOverflow { positions: cap }));
        }
    }

    #[test]
    fn matrix_tiles_keep_prompt_and_feedback_control_at_the_original_index() {
        struct Stop { expected: usize, feedback: bool, polls: usize }
        impl DecodeStepControl for Stop {
            fn checkpoint(&mut self, index: usize) -> Option<DecodeCancellationKind> {
                assert!(self.feedback);
                assert_eq!(self.expected, index);
                self.polls += 1;
                (self.polls == 3).then_some(DecodeCancellationKind::LinkedExit)
            }
            fn prefill_checkpoint(&mut self, index: usize) -> Option<DecodeCancellationKind> {
                assert!(!self.feedback);
                assert_eq!(self.expected, index);
                self.polls += 1;
                (self.polls == 3).then_some(DecodeCancellationKind::Deadline)
            }
        }
        let weights = matrix(100, 3, 2);
        let hidden = [Bf16::from_f32(1.0); 3];
        for feedback in [false, true] {
            let mut inner = Stop { expected: 7, feedback, polls: 0 };
            let boundary = if feedback { EagerBoundary::Feedback(7) } else { EagerBoundary::Prompt(7) };
            let mut control = EagerControl { boundary, inner: &mut inner };
            let mut visited = 0;
            let result = collect_projection(&weights, &hidden, &mut control, |row| { visited += 1; row });
            let cause = if feedback { DecodeCancellationKind::LinkedExit } else { DecodeCancellationKind::Deadline };
            assert_eq!(result, Err(HfBf16EagerError::Cancelled(cause)));
            assert_eq!(visited, 64);
        }
    }

    #[test]
    fn cached_scoring_cancels_within_forward_and_reuses_engine_after_cleanup() {
        use candidate_scoring::{EagerPrefixSession, PrefixBudget, PrefixScoringError};
        use crate::native_engine::{
            decode::DecodeCancellationKind,
            lmhead::scoring::{CandidateLogits, ProjectionRows},
        };

        struct CancelDuringSecondPosition { polls: usize }
        impl DecodeStepControl for CancelDuringSecondPosition {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                panic!("finite candidate scoring never commits generated tokens")
            }
            fn prefill_checkpoint(&mut self, position: usize) -> Option<DecodeCancellationKind> {
                if position == 1 {
                    self.polls += 1;
                    // This exceeds all 44 layer and both norm boundary polls.
                    if self.polls == 128 { return Some(DecodeCancellationKind::Deadline); }
                }
                None
            }
        }

        let mut engine = small_engine();
        let scratch_address = engine.attention_scratch.as_ptr();
        let mut control = CancelDuringSecondPosition { polls: 0 };
        let rows = ProjectionRows::Selected(&[1]);
        {
            let mut session = EagerPrefixSession::new(&mut engine, &[2, 4], 0, u64::MAX,
                PrefixBudget::default(), &mut control).unwrap();
            assert_eq!(session.project(&[], rows), Err(PrefixScoringError::Cancelled(DecodeCancellationKind::Deadline)));
            assert!(session.is_poisoned());
            assert_eq!(session.work().forward_positions, 1);
            assert_eq!(session.project(&[], rows), Err(PrefixScoringError::Poisoned));
        }
        assert_eq!(control.polls, 128);
        assert!(engine.kv_cache.all_slots_have_len(0));
        let mut reference = small_engine();
        assert_eq!(engine.decode(4).unwrap().logits, reference.decode(4).unwrap().logits);
        assert_eq!(engine.attention_scratch.as_ptr(), scratch_address);
    }

    #[test]
    fn interrupted_raw_greedy_retains_only_the_previously_completed_cache() {
        struct Stop { polls: usize, at: usize }
        impl DecodeStepControl for Stop {
            fn checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
                assert_eq!(step, 1);
                self.polls += 1;
                (self.polls == self.at).then_some(DecodeCancellationKind::Deadline)
            }
        }

        let mut primed = small_engine();
        primed.decode(3).unwrap();
        for capture in [false, true] {
            let mut reference = primed.clone();
            let mut count = Stop { polls: 0, at: usize::MAX };
            let expected = reference.advance_greedy_with_control(4, capture, EagerBoundary::Feedback(1), &mut count).unwrap();
            for at in [count.polls / 2, count.polls] {
                let mut engine = primed.clone();
                let mut stop = Stop { polls: 0, at };
                assert_eq!(engine.advance_greedy_with_control(4, capture, EagerBoundary::Feedback(1), &mut stop),
                    Err(HfBf16EagerError::Cancelled(DecodeCancellationKind::Deadline)));
                assert!(engine.kv_cache.all_slots_have_len(1));
                for slot in 0..KV_SLOT_COUNT {
                    assert_eq!(engine.kv_cache.key_at(slot, 0), primed.kv_cache.key_at(slot, 0));
                    assert_eq!(engine.kv_cache.value_at(slot, 0), primed.kv_cache.value_at(slot, 0));
                }
                let resumed = engine.advance_greedy_with_control(4, capture, EagerBoundary::Feedback(1),
                    &mut candidate_scoring::Continue).unwrap();
                assert_eq!(resumed, expected);
            }
        }
    }

    #[test]
    fn append_only_selection_matches_forkable_prefix_scoring_and_preserves_rewind() {
        use candidate_scoring::{EagerPrefixSession, PrefixBudget, PrefixScoringError};
        use crate::native_engine::lmhead::scoring::{CandidateLogits, ProjectionRows};

        let mut streaming = small_engine();
        let mut reference = streaming.clone();
        let (mut control, mut other) = (candidate_scoring::Continue, candidate_scoring::Continue);
        {
            let mut a = EagerPrefixSession::new(&mut streaming, &[1], 2, u64::MAX,
                PrefixBudget::default(), &mut control).unwrap();
            let mut b = EagerPrefixSession::new(&mut reference, &[1], 2, u64::MAX,
                PrefixBudget::default(), &mut other).unwrap();
            let rows = ProjectionRows::Selected(&[0, 2, 6]);
            let mut ids = Vec::new();
            for token in [None, Some(3), Some(4)] {
                ids.extend(token);
                assert_eq!(a.project_next(token, rows).unwrap(), b.project(&ids, rows).unwrap());
                assert_eq!(a.work(), b.work());
            }
            assert_eq!(a.project(&[], rows).unwrap(), b.project(&[], rows).unwrap());
            assert_eq!(a.project_next(Some(4), rows).unwrap(), b.project(&[4], rows).unwrap());
            assert_eq!(a.project_next(None, rows), Err(PrefixScoringError::InvalidPrefix));
            assert!(a.is_poisoned());
        }
        assert!(streaming.kv_cache.all_slots_have_len(0));
    }

    #[test]
    fn controlled_prefill_and_feedback_match_all_reference_positions() {
        struct Observe { expected: usize, feedback: bool, polls: usize }
        impl DecodeStepControl for Observe {
            fn checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
                assert!(self.feedback);
                assert_eq!(step, self.expected);
                self.polls += 1;
                None
            }
            fn prefill_checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
                assert!(!self.feedback);
                assert_eq!(step, self.expected);
                self.polls += 1;
                None
            }
        }
        let mut engine = small_engine();
        let mut reference = engine.clone();
        for (position, token) in [2, 4, 3].into_iter().enumerate() {
            let expected = reference.decode(token).unwrap();
            let project = position != 0;
            let mut control = Observe { expected: position.min(1), feedback: position == 2, polls: 0 };
            let boundary = if position < 2 { EagerBoundary::Prompt(position) } else { EagerBoundary::Feedback(1) };
            let logits = engine.advance_controlled(token, project, boundary, &mut control).unwrap();
            assert!(control.polls > KV_SLOT_COUNT);
            assert_eq!(logits, project.then_some(expected.logits));
            for slot in 0..KV_SLOT_COUNT {
                assert_eq!(engine.kv_cache.key_at(slot, position), reference.kv_cache.key_at(slot, position));
                assert_eq!(engine.kv_cache.value_at(slot, position), reference.kv_cache.value_at(slot, position));
            }
        }
    }

    #[test]
    fn finite_generation_head_rejects_a_bad_tail_and_keeps_first_equal_zero() {
        let score = |values: &[f32], width| {
            finite_greedy_rows(values.iter().copied().map(Bf16::from_f32), width, &mut candidate_scoring::Continue).unwrap()
        };
        assert_eq!(score(&[-1.0, -0.0, 0.0], 3), Some(1));
        assert_eq!(score(&[1.0, 2.0], 3), None);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(score(&[3.0, 2.0, value], 3), None);
        }
    }

    #[test]
    fn finite_generation_head_preserves_prefill_kv_and_rolls_back_interrupted_feedback() {
        struct Stop { at: usize, polls: usize }
        impl DecodeStepControl for Stop {
            fn checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
                assert_eq!(step, 1);
                self.polls += 1;
                (self.polls == self.at).then_some(DecodeCancellationKind::User)
            }
        }
        let mut dense = small_engine();
        let mut streamed = dense.clone();
        let mut feedback_start = None;
        let mut polls = 0;
        for (position, token) in [2, 4, 3].into_iter().enumerate() {
            let logits = dense.decode(token).unwrap().logits;
            let expected = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |best, (id, &x)| {
                if x > best.1 { (id as u32, x) } else { best }
            }).0;
            if position < 2 {
                assert_eq!(streamed.advance_finite_greedy(token, 7, EagerBoundary::Prompt(position),
                    &mut candidate_scoring::Continue), Ok(Some(expected)));
            } else {
                feedback_start = Some(streamed.clone());
                let mut count = Stop { at: usize::MAX, polls: 0 };
                assert_eq!(streamed.advance_finite_greedy(token, 7, EagerBoundary::Feedback(1), &mut count), Ok(Some(expected)));
                polls = count.polls;
            }
            for slot in 0..KV_SLOT_COUNT {
                assert_eq!(dense.kv_cache.key_at(slot, position), streamed.kv_cache.key_at(slot, position));
                assert_eq!(dense.kv_cache.value_at(slot, position), streamed.kv_cache.value_at(slot, position));
            }
        }
        let mut interrupted = feedback_start.unwrap();
        assert_eq!(interrupted.advance_finite_greedy(3, 7, EagerBoundary::Feedback(1), &mut Stop { at: polls, polls: 0 }),
            Err(HfBf16EagerError::Cancelled(DecodeCancellationKind::User)));
        assert!(interrupted.kv_cache.all_slots_have_len(2));
        for slot in 0..KV_SLOT_COUNT {
            for position in 0..2 {
                assert_eq!(interrupted.kv_cache.key_at(slot, position), dense.kv_cache.key_at(slot, position));
                assert_eq!(interrupted.kv_cache.value_at(slot, position), dense.kv_cache.value_at(slot, position));
            }
        }
    }

    #[test]
    fn raw_greedy_matches_traced_prefill_and_feedback_with_or_without_logprobs() {
        let mut reference = small_engine();
        let mut streaming = reference.clone();
        let mut capturing = reference.clone();
        for (position, token) in [2, 4, 3].into_iter().enumerate() {
            let expected = reference.decode(token).unwrap();
            if position == 0 {
                assert!(streaming.advance_for_selection(token, false).unwrap().is_none());
                assert!(capturing.advance_for_selection(token, false).unwrap().is_none());
            } else {
                assert_eq!(streaming.advance_greedy_with_control(token, false, EagerBoundary::Prompt(position), &mut candidate_scoring::Continue), Ok((expected.greedy_token, None)));
                assert_eq!(capturing.advance_greedy_with_control(token, true, EagerBoundary::Prompt(position), &mut candidate_scoring::Continue), Ok((expected.greedy_token, Some(expected.logits))));
            }
            for slot in 0..KV_SLOT_COUNT {
                for engine in [&streaming, &capturing] {
                    assert_eq!(engine.kv_cache.key_at(slot, position), reference.kv_cache.key_at(slot, position));
                    assert_eq!(engine.kv_cache.value_at(slot, position), reference.kv_cache.value_at(slot, position));
                }
            }
        }
    }

    #[test]
    fn untapped_prefill_matches_diagnostic_hidden_logits_and_all_cache_slots() {
        let mut diagnostic = small_engine();
        let mut untapped = diagnostic.clone();
        let scratch_address = untapped.attention_scratch.as_ptr();
        // A one-token prompt requests its first head. Then skip an intermediate
        // head and verify that the next selected position still agrees exactly.
        for (position, (token, project)) in [(2, true), (4, false), (3, true)].into_iter().enumerate() {
            let expected = diagnostic.decode(token).unwrap();
            untapped.attention_scratch.fill(f32::NAN);
            let actual = untapped.advance_for_selection(token, project).unwrap();
            assert_eq!(untapped.attention_scratch.as_ptr(), scratch_address);
            assert!(untapped.attention_scratch[..=position].iter().all(|p| p.is_finite()));
            assert!(untapped.attention_scratch[position + 1..].iter().all(|p| p.is_nan()));
            assert_eq!(actual.as_ref(), project.then_some(&expected.logits));
            assert_eq!(untapped.sequence_len(), Ok(position + 1));
            for slot in 0..KV_SLOT_COUNT {
                assert_eq!(untapped.kv_cache.key_at(slot, position), diagnostic.kv_cache.key_at(slot, position));
                assert_eq!(untapped.kv_cache.value_at(slot, position), diagnostic.kv_cache.value_at(slot, position));
            }
            // Replay just this position without taps and inspect its final
            // loop norm, including the position whose head was skipped.
            untapped.kv_cache.rewind_completed(position).unwrap();
            let hidden = untapped.forward_at(token, position, None).unwrap();
            assert_eq!(hidden, expected.post_loop_norms[LOOP_COUNT - 1]);
        }
    }
}
