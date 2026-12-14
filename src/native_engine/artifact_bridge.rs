//! Checked `.fnlpq` tensor materialization for native-engine profiles.
//!
//! This module deliberately separates the checked envelope metadata from the
//! bytes used to materialize a tensor.  This is synthetic code-first
//! scaffolding, not an artifact activation path.  A future production source
//! must expose one mapping at a time and may not retain the envelope while the
//! native weight set is assembled.  The current owned-buffer reader is
//! deliberately not adapted here: artifact schema and transaction authority
//! remain unresolved.

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    fs::File,
    io::Read,
    path::Path,
};

use sha2::{Digest, Sha256};

use crate::artifact::{
    converter::{
        BF16_VERBATIM_V1, PORTABLE_QUANT_V1, StorageStage, expected_nanbeige42_census,
        remap_tensor_name,
    },
    format::{
        FORMAT_VERSION, MAGIC, MAX_ENTRIES, MAX_FILE_BYTES, MAX_HEADER_BYTES, PRELUDE_BYTES,
        SECTION_DIRECTORY_ENTRY_BYTES, SectionKind,
    },
    reader::{CheckedTensorMapping, FnlpqRangeReader, FnlpqReadError},
};

use super::{
    decode::DecodeCancellationKind,
    tensor::Bf16,
    weights::{Bf16Matrix, WeightShapeError},
};

const NANBEIGE_MODEL_ID: &str = "Nanbeige4.2-3B";
const SYNTHETIC_SCOPE: &str = "scope=synthetic evidence=non_authoritative";
const FORENSIC_SCOPE: &str = "scope=real-artifact-forensic evidence=non_authoritative";
const CURRENT_CANDIDATE_SCOPE: &str = "scope=real-artifact-current-candidate evidence=non_authoritative";
const FILE_SOURCE_CHUNK_BYTES: usize = 64 * 1024;

/// Conservative finite checkpoint allowance for this candidate's complete
/// authentication and materialization, derived from its observed file length.
///
/// The reader checks nonoverlapping Generic mappings and four distinct source
/// sections before semantic hashing. Sixteen polls per 64-KiB file chunk cover
/// stored/semantic identities, tokenizer binding, two materialization polls
/// per chunk and bounded row-sum verification. The entry allowance covers
/// alignment, partial mapping chunks, descriptors and fixed stage boundaries.
/// This is a work ceiling, not permission to skip a check or extend a deadline.
pub fn current_candidate_load_checkpoints(file_bytes: u64) -> Result<u64, ArtifactBridgeError> {
    if file_bytes == 0 || file_bytes > MAX_FILE_BYTES {
        return Err(ArtifactBridgeError::Memory {
            subject: "candidate-file-bytes", observed: file_bytes, limit: MAX_FILE_BYTES,
        });
    }
    Ok(file_bytes.div_ceil(FILE_SOURCE_CHUNK_BYTES as u64) * 16
        + MAX_ENTRIES as u64 * 32 + 1024)
}

/// Complete candidate-load allowance when the caller supplies a raw file pin.
/// Adds three bounded whole-file scans: construction, pre-materialization and
/// completion. The same nonrenewable control covers all three scans.
pub fn pinned_candidate_load_checkpoints(file_bytes: u64) -> Result<u64, ArtifactBridgeError> {
    Ok(current_candidate_load_checkpoints(file_bytes)?
        + file_bytes.div_ceil(FILE_SOURCE_CHUNK_BYTES as u64) * 6 + 16)
}

/// Maximum bytes the bounded forensic census may read from a real artifact.
///
/// This is a metadata-I/O cap, not a resident-set measurement or a production
/// admission limit.  It covers the fixed prelude, maximum header, and maximum
/// 80-byte current-writer directory only; it never authorizes payload reads.
pub const FORENSIC_METADATA_READ_CAP: usize =
    PRELUDE_BYTES + MAX_HEADER_BYTES as usize + MAX_ENTRIES * SECTION_DIRECTORY_ENTRY_BYTES;

/// One Generic mapping selected from a checked tensor declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorMapping {
    /// Logical tensor payload bytes.
    Data,
    /// Per-output-row f32 quantization scales.
    Scale,
    /// Per-output-row i32 semantic sums.
    RowSum,
}

impl TensorMapping {
    const fn stage_name(self) -> &'static str {
        match self {
            Self::Data => "payload",
            Self::Scale => "scales",
            Self::RowSum => "row-sums",
        }
    }
}

/// Public, non-byte metadata required before a tensor may be materialized.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactTensorDescriptor {
    /// Source-census tensor name retained by the artifact schema.
    pub name: String,
    /// Closed canonical dtype spelling.
    pub canonical_dtype: String,
    /// Declared row-major logical shape.
    pub shape: Vec<u32>,
    /// Converter-selected representation identity.
    pub quantization: String,
    /// Exact declared Generic mapping byte counts.
    pub mapping_lengths: TensorMappingLengths,
}

/// Declared byte lengths for a tensor's three Generic mappings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TensorMappingLengths {
    /// Logical payload bytes.
    pub data: u64,
    /// Quantization-scale bytes.
    pub scale: u64,
    /// Semantic row-sum bytes.
    pub row_sum: u64,
}

impl TensorMappingLengths {
    const fn for_mapping(self, mapping: TensorMapping) -> u64 {
        match mapping {
            TensorMapping::Data => self.data,
            TensorMapping::Scale => self.scale,
            TensorMapping::RowSum => self.row_sum,
        }
    }
}

/// Identity facts passed from the checked artifact boundary into native code.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactIdentity {
    /// One-model artifact identity.
    pub model_id: String,
    /// Immutable source revision declared by the envelope.
    pub revision: String,
    /// Converter recipe identity.
    pub recipe_id: String,
    /// Source-root digest declared by the envelope.
    pub source_root_sha256: String,
    /// Packing-independent logical model identity.
    pub logical_model_sha256: String,
}

/// A checked source that can expose only bounded portions of one tensor mapping.
///
/// Implementations are responsible for validating the envelope before they
/// expose bytes.  The bridge verifies that every callback contributes exactly
/// the mapping length declared in `tensors()`, so a source cannot truncate or
/// append a tensor silently.
pub trait CheckedArtifactSource {
    /// Checked immutable identity facts.
    fn identity(&self) -> &ArtifactIdentity;

    /// Checked tensor declarations, in any stable order.
    fn tensors(&self) -> &[ArtifactTensorDescriptor];

    /// Bytes already resident solely because of the source representation.
    ///
    /// The current candidate file source reports zero; it does not retain a
    /// whole-artifact buffer while materializing weights.
    fn resident_envelope_bytes(&self) -> u64;

    /// Recheck external byte authority before allocating weights and before
    /// reporting completed materialization. Immutable synthetic sources have
    /// no external file pin. A file-backed implementation must preserve the
    /// caller's checkpoint state throughout any verification it performs.
    fn verify_materialization_boundary(
        &self,
        _checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<(), ArtifactBridgeError> { Ok(()) }

    /// Visit one mapping in bounded chunks after the envelope is checked.
    fn stream_mapping(
        &self,
        tensor: &ArtifactTensorDescriptor,
        mapping: TensorMapping,
        visitor: &mut dyn FnMut(&[u8]) -> Result<(), ArtifactBridgeError>,
    ) -> Result<(), ArtifactBridgeError>;
}

/// Explicit allocation and streaming limits for synthetic bridge exercises.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArtifactLoadBudget {
    /// Maximum bytes in the completed native weight set.
    pub max_weight_bytes: u64,
    /// Maximum callback chunk accepted from the checked source.
    pub max_stream_chunk_bytes: u64,
    /// Maximum source-owned envelope bytes while native weights are built.
    /// All synthetic fixtures use zero.
    pub max_resident_envelope_bytes: u64,
}

impl ArtifactLoadBudget {
    /// Construct a budget that forbids envelope-plus-weights materialization.
    #[must_use]
    pub const fn streaming_only(max_weight_bytes: u64, max_stream_chunk_bytes: u64) -> Self {
        Self {
            max_weight_bytes,
            max_stream_chunk_bytes,
            max_resident_envelope_bytes: 0,
        }
    }
}

/// A typed tensor contract used only by synthetic bridge tests.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactTensorContract {
    /// Artifact-facing source tensor name.
    pub source_name: String,
    /// Native-engine-facing route name.
    pub internal_name: String,
    /// Exact frozen logical shape.
    pub shape: Vec<u32>,
    /// Required conversion storage stage.
    pub stage: StorageStage,
}

/// A bf16 tensor retained without an implicit conversion to f32.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArtifactBf16Tensor {
    /// Rank-one norm scale.
    Vector(Vec<Bf16>),
    /// Rank-two embedding matrix.
    Matrix(Bf16Matrix),
}

/// One portable quantized matrix retained in its canonical logical layout.
///
/// This immutable owner is constructed only after `decode_quantized_matrix`
/// validates exact payload/sidecar lengths, positive finite scales and every
/// signed row sum with caller-controlled checkpoints. Private fields, shared
/// accessors and the absence of deserialization/mutation preserve that content
/// invariant; cloning preserves it too. Native borrowed views may reuse these
/// checks, but still enforce their own stricter model/kernel shape limits.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableQuantizedMatrix {
    rows: usize,
    columns: usize,
    values: Vec<i8>,
    row_scales: Vec<f32>,
    row_sums: Vec<i32>,
}

impl PortableQuantizedMatrix {
    /// Number of output rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of values in each row.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Canonical signed weight bytes in row-major order.
    #[must_use]
    pub fn values(&self) -> &[i8] {
        &self.values
    }

    /// Positive finite f32 scale for each output row.
    #[must_use]
    pub fn row_scales(&self) -> &[f32] {
        &self.row_scales
    }

    /// Canonical signed row sum for each output row.
    #[must_use]
    pub fn row_sums(&self) -> &[i32] {
        &self.row_sums
    }
}

/// The mixed native representation required by the first portable int8 recipe.
#[derive(Clone, Debug, PartialEq)]
pub struct ArtifactWeightSet {
    identity: ArtifactIdentity,
    bf16: BTreeMap<String, ArtifactBf16Tensor>,
    quantized: BTreeMap<String, PortableQuantizedMatrix>,
}

impl ArtifactWeightSet {
    /// Immutable artifact identity bound before any weight bytes were accepted.
    #[must_use]
    pub fn identity(&self) -> &ArtifactIdentity {
        &self.identity
    }

    /// Verbatim bf16 tensors, indexed by their native route names.
    #[must_use]
    pub fn bf16(&self) -> &BTreeMap<String, ArtifactBf16Tensor> {
        &self.bf16
    }

    /// Portable int8 matrices and their required scale/row-sum sidecars.
    #[must_use]
    pub fn quantized(&self) -> &BTreeMap<String, PortableQuantizedMatrix> {
        &self.quantized
    }
}

/// Declared synthetic-memory facts retained for a later process-RSS rehearsal gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArtifactLoadReceipt {
    /// Sum of the tensor mappings declared by the synthetic contract.
    pub declared_mapping_bytes: u64,
    /// Largest source callback actually observed during this load.
    pub largest_stream_chunk_bytes: u64,
    /// Source representation residency declared by the synthetic source.
    pub declared_source_resident_bytes: u64,
}

impl ArtifactLoadReceipt {
    /// Declared mapping bytes plus one observed chunk and source residency.
    ///
    /// This omits allocator, `BTreeMap`, key, descriptor, contract, and vector
    /// capacity overhead.  It is neither a resident-set measurement nor an
    /// admissible peak-RSS assertion.
    #[must_use]
    pub fn modeled_declared_bytes_without_overhead(self) -> Option<u64> {
        self.declared_mapping_bytes
            .checked_add(self.largest_stream_chunk_bytes)?
            .checked_add(self.declared_source_resident_bytes)
    }
}

/// Loader failures with the responsible source tensor and stage preserved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArtifactBridgeError {
    /// A caller-owned request checkpoint stopped bounded artifact work.
    Cancelled(DecodeCancellationKind),
    /// The held artifact bytes differ from the independently supplied raw
    /// SHA-256. This is distinct from the envelope's framed file identity.
    FileDigest { expected: [u8; 32], observed: [u8; 32] },
    /// The artifact did not identify the only supported model.
    ModelId { observed: String },
    /// Current OQ-31 schema and artifact-activation authority is unresolved.
    SchemaAuthority { detail: &'static str },
    /// A source descriptor did not match the explicit on-load census contract.
    Census { tensor: String, reason: String },
    /// A mapping's dtype, bytes, or values violated its selected stage.
    Tensor {
        tensor: String,
        stage: &'static str,
        reason: String,
    },
    /// The source disclosed an envelope or callback beyond admitted bounds.
    Memory {
        subject: &'static str,
        observed: u64,
        limit: u64,
    },
    /// A checked source could not expose the requested bounded mapping.
    Source { tensor: String, detail: String },
    /// Matrix construction exposed an impossible checked shape relationship.
    Matrix { tensor: String, detail: String },
}

impl fmt::Display for ArtifactBridgeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled(cause) => write!(formatter, "artifact engine load cancelled: {cause:?}"),
            Self::FileDigest { .. } => formatter.write_str("artifact engine file differs from the caller's SHA-256 pin"),
            Self::ModelId { observed } => {
                write!(
                    formatter,
                    "artifact engine bridge rejects model_id={observed:?}"
                )
            }
            Self::SchemaAuthority { detail } => {
                write!(
                    formatter,
                    "artifact engine bridge authority unavailable: {detail}"
                )
            }
            Self::Census { tensor, reason } => {
                write!(
                    formatter,
                    "artifact engine census tensor {tensor:?}: {reason}"
                )
            }
            Self::Tensor {
                tensor,
                stage,
                reason,
            } => write!(
                formatter,
                "artifact engine tensor {tensor:?} stage={stage}: {reason}"
            ),
            Self::Memory {
                subject,
                observed,
                limit,
            } => write!(
                formatter,
                "artifact engine memory {subject}: observed={observed} limit={limit}"
            ),
            Self::Source { tensor, detail } => {
                write!(
                    formatter,
                    "artifact engine source tensor {tensor:?}: {detail}"
                )
            }
            Self::Matrix { tensor, detail } => {
                write!(
                    formatter,
                    "artifact engine matrix tensor {tensor:?}: {detail}"
                )
            }
        }
    }
}

impl Error for ArtifactBridgeError {}

fn load_checkpoint(
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), ArtifactBridgeError> {
    match checkpoint() {
        Some(cause) => Err(ArtifactBridgeError::Cancelled(cause)),
        None => Ok(()),
    }
}

fn artifact_read_error(tensor: &str, error: FnlpqReadError) -> ArtifactBridgeError {
    match error {
        FnlpqReadError::Cancelled(cause) => ArtifactBridgeError::Cancelled(cause),
        error => ArtifactBridgeError::Source {
            tensor: tensor.to_owned(),
            detail: error.to_string(),
        },
    }
}

fn finish_artifact_read<T>(
    result: Result<T, FnlpqReadError>,
    subject: &str,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<T, ArtifactBridgeError> {
    // Once the reader observes cancellation, do not poll again and overwrite
    // its original cause. Otherwise observe cancellation that arrived during
    // a synchronous filesystem failure before returning that failure.
    if let Err(FnlpqReadError::Cancelled(cause)) = &result {
        return Err(ArtifactBridgeError::Cancelled(*cause));
    }
    load_checkpoint(checkpoint)?;
    result.map_err(|error| artifact_read_error(subject, error))
}

/// The result of one checked materialization pass.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedArtifactWeights {
    /// Synthetic mixed bf16/int8 materialization output.
    pub weights: ArtifactWeightSet,
    /// Declared synthetic-memory facts; never a real-data RSS receipt.
    pub receipt: ArtifactLoadReceipt,
}

/// Metadata observed from the current writer's 80-byte directory representation.
///
/// This is a read-only forensic record.  It does not validate canonical JSON,
/// section payload digests, activation identity, transaction state, or any
/// native-engine equivalence condition; therefore it is never artifact
/// acceptance evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ForensicArtifactCensus {
    /// Observed regular-file byte length.
    pub observed_file_bytes: u64,
    /// Fixed prelude's declared file length.
    pub declared_file_bytes: u64,
    /// Header bytes read after the bounded prelude.
    pub header_bytes: u64,
    /// Directory bytes read after the header.
    pub directory_bytes: u64,
    /// Total metadata bytes read by this forensic walk.
    pub metadata_bytes_read: u64,
    /// Declared binary-directory entry count.
    pub section_count: u64,
    /// Declared header tensor count.
    pub tensor_count: u64,
    /// Header model identifier observed without activation.
    pub model_id: String,
    /// Header revision observed without activation.
    pub revision: String,
    /// Header recipe spelling observed without selecting a recipe authority.
    pub recipe_id: String,
    /// Source-root digest spelling observed without authenticating a source closure.
    pub source_root_sha256: String,
    /// Logical-model digest spelling observed without authenticating payloads.
    pub logical_model_sha256: String,
    /// Count by header `canonical_dtype` spelling.
    pub canonical_dtype_counts: BTreeMap<String, usize>,
    /// Count by header Generic quantization spelling.
    pub quantization_counts: BTreeMap<String, usize>,
    /// Tensors that can be decoded individually as bf16-verbatim values.
    pub bf16_verbatim_tensor_count: usize,
    /// Tensors whose comparison route, if an executable profile is later added,
    /// is the portable int8 profile rather than the bf16 eager profile.
    pub portable_quant_tensor_count: usize,
}

/// Read a bounded, non-accepting census from the current 80-byte-directory writer output.
///
/// This function intentionally does not call `FnlpqArtifact::open_owned`, does
/// not read a section payload, and does not choose an OQ-31 authority.  It is a
/// temporary forensic observation of the exact bytes a current writer emitted;
/// production admission must use the future ratified streaming reader instead.
pub fn scan_current_80_byte_forensic_census<F>(
    path: impl AsRef<Path>,
    mut stage_line: F,
) -> Result<ForensicArtifactCensus, ArtifactBridgeError>
where
    F: FnMut(&str),
{
    let path = path.as_ref();
    let symlink_metadata = std::fs::symlink_metadata(path)
        .map_err(|error| forensic_io("inspect artifact path", error))?;
    if symlink_metadata.file_type().is_symlink() || !symlink_metadata.file_type().is_file() {
        return Err(ArtifactBridgeError::Source {
            tensor: "<artifact>".to_owned(),
            detail: "forensic input must be a non-symlink regular file".to_owned(),
        });
    }
    let observed_file_bytes = symlink_metadata.len();
    let mut file = File::open(path).map_err(|error| forensic_io("open artifact", error))?;
    let mut prelude = [0_u8; PRELUDE_BYTES];
    file.read_exact(&mut prelude)
        .map_err(|error| forensic_io("read fixed prelude", error))?;
    if prelude[..8] != MAGIC {
        return Err(forensic_prelude(
            "magic",
            "does not match current writer magic",
        ));
    }
    let version = u32::from_le_bytes(prelude[8..12].try_into().expect("fixed prelude"));
    if version != FORMAT_VERSION {
        return Err(forensic_prelude(
            "format_version",
            &format!("observed {version}, expected current writer {FORMAT_VERSION}"),
        ));
    }
    let required_flags = u32::from_le_bytes(prelude[12..16].try_into().expect("fixed prelude"));
    if required_flags != 0 {
        return Err(forensic_prelude(
            "required_flags",
            &format!("observed nonzero value {required_flags}"),
        ));
    }
    let header_len = u64::from_le_bytes(prelude[16..24].try_into().expect("fixed prelude"));
    let section_count = u64::from_le_bytes(prelude[24..32].try_into().expect("fixed prelude"));
    let tensor_count = u64::from_le_bytes(prelude[32..40].try_into().expect("fixed prelude"));
    let declared_file_bytes =
        u64::from_le_bytes(prelude[40..48].try_into().expect("fixed prelude"));
    let header_sha256: [u8; 32] = prelude[48..80].try_into().expect("fixed prelude");
    if header_len > MAX_HEADER_BYTES {
        return Err(forensic_prelude(
            "header_len",
            &format!("observed {header_len}, cap {MAX_HEADER_BYTES}"),
        ));
    }
    let section_count_usize = usize::try_from(section_count)
        .map_err(|_| forensic_prelude("section_count", "does not fit host usize"))?;
    if section_count_usize > MAX_ENTRIES {
        return Err(forensic_prelude(
            "section_count",
            &format!("observed {section_count}, cap {MAX_ENTRIES}"),
        ));
    }
    if declared_file_bytes != observed_file_bytes {
        return Err(forensic_prelude(
            "file_len",
            &format!("declared {declared_file_bytes}, observed {observed_file_bytes}"),
        ));
    }
    let directory_bytes = section_count
        .checked_mul(SECTION_DIRECTORY_ENTRY_BYTES as u64)
        .ok_or_else(|| forensic_prelude("section_count", "directory byte count overflow"))?;
    let metadata_bytes = (PRELUDE_BYTES as u64)
        .checked_add(header_len)
        .and_then(|value| value.checked_add(directory_bytes))
        .ok_or_else(|| forensic_prelude("metadata", "metadata end overflow"))?;
    let metadata_cap = u64::try_from(FORENSIC_METADATA_READ_CAP).expect("metadata cap fits u64");
    if metadata_bytes > metadata_cap || metadata_bytes > observed_file_bytes {
        return Err(forensic_prelude(
            "metadata",
            &format!(
                "declared {metadata_bytes}, forensic cap {metadata_cap}, file {observed_file_bytes}"
            ),
        ));
    }
    stage_line(&format!(
        "LOAD STAGE=forensic-prelude {FORENSIC_SCOPE} status=OBSERVED file_bytes={observed_file_bytes} header_bytes={header_len} sections={section_count} tensors={tensor_count}"
    ));

    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| forensic_prelude("header_len", "does not fit host usize"))?;
    let mut header_bytes = vec![0_u8; header_len_usize];
    file.read_exact(&mut header_bytes)
        .map_err(|error| forensic_io("read bounded header", error))?;
    let observed_header_sha256: [u8; 32] = Sha256::digest(&header_bytes).into();
    if observed_header_sha256 != header_sha256 {
        return Err(forensic_prelude(
            "header_sha256",
            "raw header digest mismatch",
        ));
    }
    let header: serde_json::Value =
        serde_json::from_slice(&header_bytes).map_err(|error| ArtifactBridgeError::Source {
            tensor: "<header>".to_owned(),
            detail: format!("forensic JSON parse failed: {error}"),
        })?;
    let mut directory = vec![
        0_u8;
        usize::try_from(directory_bytes).map_err(|_| {
            forensic_prelude("directory_bytes", "does not fit host usize")
        })?
    ];
    file.read_exact(&mut directory)
        .map_err(|error| forensic_io("read bounded directory", error))?;
    validate_forensic_directory(&directory, metadata_bytes, observed_file_bytes)?;
    stage_line(&format!(
        "LOAD STAGE=forensic-directory {FORENSIC_SCOPE} status=OBSERVED bytes={directory_bytes} payload_bytes_read=0"
    ));

    let model = header
        .get("model")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| forensic_header("model", "missing object"))?;
    let model_id = forensic_string(model, "model_id", "model")?;
    let revision = forensic_string(model, "revision", "model")?;
    let recipe_id = forensic_root_string(&header, "recipe_id")?;
    let source_root_sha256 = forensic_root_string(&header, "source_root_sha256")?;
    let logical_model_sha256 = forensic_root_string(&header, "logical_model_sha256")?;
    let tensors = header
        .get("tensors")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| forensic_header("tensors", "missing array"))?;
    if u64::try_from(tensors.len()).ok() != Some(tensor_count) {
        return Err(forensic_header(
            "tensors",
            &format!(
                "prelude count {tensor_count}, header count {}",
                tensors.len()
            ),
        ));
    }
    let expected = expected_internal_nanbeige42_census()?;
    if model_id == NANBEIGE_MODEL_ID && tensors.len() != expected.len() {
        return Err(forensic_header(
            "tensors",
            &format!(
                "Nanbeige expected {} names, observed {}",
                expected.len(),
                tensors.len()
            ),
        ));
    }
    let mut seen_names = BTreeSet::new();
    let mut canonical_dtype_counts = BTreeMap::new();
    let mut quantization_counts = BTreeMap::new();
    let mut bf16_verbatim_tensor_count = 0_usize;
    let mut portable_quant_tensor_count = 0_usize;
    for tensor in tensors {
        let object = tensor
            .as_object()
            .ok_or_else(|| forensic_header("tensors[]", "entry is not an object"))?;
        let name = forensic_string(object, "name", "tensors[]")?;
        if !seen_names.insert(name.clone()) {
            return Err(forensic_header(
                "tensors[].name",
                &format!("duplicate {name:?}"),
            ));
        }
        let shape = forensic_shape(object, &name)?;
        if model_id == NANBEIGE_MODEL_ID {
            let expected_shape = expected.get(name.as_str()).ok_or_else(|| {
                forensic_header(
                    "tensors[].name",
                    &format!("unexpected Nanbeige internal tensor {name:?}"),
                )
            })?;
            if &shape != expected_shape {
                return Err(forensic_header(
                    "tensors[].shape",
                    &format!("tensor {name:?}: expected {expected_shape:?}, observed {shape:?}"),
                ));
            }
        }
        let canonical_dtype = forensic_string(object, "canonical_dtype", "tensors[]")?;
        *canonical_dtype_counts.entry(canonical_dtype).or_insert(0) += 1;
        let generic = object
            .get("generic")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| forensic_header("tensors[].generic", "missing object"))?;
        let quantization = forensic_string(generic, "quantization", "tensors[].generic")?;
        *quantization_counts.entry(quantization.clone()).or_insert(0) += 1;
        match quantization.as_str() {
            BF16_VERBATIM_V1 => bf16_verbatim_tensor_count += 1,
            PORTABLE_QUANT_V1 => portable_quant_tensor_count += 1,
            _ => {
                return Err(forensic_header(
                    "tensors[].generic.quantization",
                    &format!("tensor {name:?} uses unknown spelling {quantization:?}"),
                ));
            }
        }
    }
    if model_id == NANBEIGE_MODEL_ID && seen_names.len() == expected.len() {
        for expected_name in expected.keys() {
            if !seen_names.contains(expected_name) {
                return Err(forensic_header(
                    "tensors[].name",
                    &format!("missing Nanbeige internal tensor {expected_name:?}"),
                ));
            }
        }
    }
    stage_line(&format!(
        "LOAD STAGE=forensic-census {FORENSIC_SCOPE} status=OBSERVED model_id={model_id} tensors={} bf16_verbatim={bf16_verbatim_tensor_count} portable_quant={portable_quant_tensor_count}",
        tensors.len()
    ));
    stage_line(&format!(
        "LOAD STAGE=l2-from-artifact {FORENSIC_SCOPE} status=BLOCKED comparison_profile=int8 reason=portable-quant-tensors-present-and-no-artifact-backed-int8-forward"
    ));
    Ok(ForensicArtifactCensus {
        observed_file_bytes,
        declared_file_bytes,
        header_bytes: header_len,
        directory_bytes,
        metadata_bytes_read: metadata_bytes,
        section_count,
        tensor_count,
        model_id,
        revision,
        recipe_id,
        source_root_sha256,
        logical_model_sha256,
        canonical_dtype_counts,
        quantization_counts,
        bf16_verbatim_tensor_count,
        portable_quant_tensor_count,
    })
}

fn forensic_io(operation: &'static str, error: std::io::Error) -> ArtifactBridgeError {
    ArtifactBridgeError::Source {
        tensor: "<artifact>".to_owned(),
        detail: format!("forensic {operation}: {error}"),
    }
}

fn forensic_prelude(field: &str, reason: &str) -> ArtifactBridgeError {
    ArtifactBridgeError::Source {
        tensor: "<prelude>".to_owned(),
        detail: format!("forensic {field}: {reason}"),
    }
}

fn forensic_header(field: &str, reason: &str) -> ArtifactBridgeError {
    ArtifactBridgeError::Source {
        tensor: "<header>".to_owned(),
        detail: format!("forensic {field}: {reason}"),
    }
}

fn validate_forensic_directory(
    directory: &[u8],
    metadata_end: u64,
    file_len: u64,
) -> Result<(), ArtifactBridgeError> {
    let mut ranges = Vec::with_capacity(directory.len() / SECTION_DIRECTORY_ENTRY_BYTES);
    for (ordinal, entry) in directory
        .chunks_exact(SECTION_DIRECTORY_ENTRY_BYTES)
        .enumerate()
    {
        let flags = u32::from_le_bytes(entry[4..8].try_into().expect("fixed entry"));
        let file_offset = u64::from_le_bytes(entry[16..24].try_into().expect("fixed entry"));
        let stored_len = u64::from_le_bytes(entry[24..32].try_into().expect("fixed entry"));
        let logical_len = u64::from_le_bytes(entry[32..40].try_into().expect("fixed entry"));
        let alignment = u64::from_le_bytes(entry[40..48].try_into().expect("fixed entry"));
        if flags != 0 || logical_len != stored_len || alignment == 0 || !alignment.is_power_of_two()
        {
            return Err(ArtifactBridgeError::Source {
                tensor: "<directory>".to_owned(),
                detail: format!("forensic entry {ordinal} violates current writer fixed fields"),
            });
        }
        let end =
            file_offset
                .checked_add(stored_len)
                .ok_or_else(|| ArtifactBridgeError::Source {
                    tensor: "<directory>".to_owned(),
                    detail: format!("forensic entry {ordinal} range end overflow"),
                })?;
        if file_offset < metadata_end || end > file_len {
            return Err(ArtifactBridgeError::Source {
                tensor: "<directory>".to_owned(),
                detail: format!(
                    "forensic entry {ordinal} range is outside file metadata/payload bounds"
                ),
            });
        }
        ranges.push((file_offset, end));
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(ArtifactBridgeError::Source {
                tensor: "<directory>".to_owned(),
                detail: "forensic directory has overlapping payload ranges".to_owned(),
            });
        }
    }
    Ok(())
}

fn expected_internal_nanbeige42_census() -> Result<BTreeMap<String, Vec<u32>>, ArtifactBridgeError>
{
    expected_nanbeige42_census()
        .into_iter()
        .map(|expected| {
            let route = remap_tensor_name(&expected.name).map_err(|error| {
                forensic_header(
                    "expected-census",
                    &format!("route unavailable for {}: {error}", expected.name),
                )
            })?;
            let shape = expected
                .shape
                .into_iter()
                .map(|dimension| {
                    u32::try_from(dimension).map_err(|_| {
                        forensic_header(
                            "expected-census",
                            "frozen shape does not fit artifact v1 u32 dimensions",
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((route.internal_name, shape))
        })
        .collect()
}

fn forensic_string(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    context: &str,
) -> Result<String, ArtifactBridgeError> {
    object
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| forensic_header(context, &format!("missing string {key:?}")))
}

fn forensic_root_string(
    header: &serde_json::Value,
    key: &str,
) -> Result<String, ArtifactBridgeError> {
    header
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| forensic_header("header", &format!("missing string {key:?}")))
}

fn forensic_shape(
    object: &serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Result<Vec<u32>, ArtifactBridgeError> {
    object
        .get("shape")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            forensic_header("tensors[].shape", &format!("tensor {name:?} missing array"))
        })?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|dimension| u32::try_from(dimension).ok())
                .ok_or_else(|| {
                    forensic_header(
                        "tensors[].shape",
                        &format!("tensor {name:?} has non-u32 dimension"),
                    )
                })
        })
        .collect()
}

/// File-backed source over the current internal writer candidate.
///
/// This is intentionally non-authoritative while OQ-31 is unresolved. It exists
/// to exercise the real converted bytes through the native model without a
/// whole-artifact allocation. The range reader authenticates every stored
/// section once during bounded open-time preflight before mappings are served.
pub struct CurrentCandidateArtifactSource {
    reader: FnlpqRangeReader,
    identity: ArtifactIdentity,
    tensors: Vec<ArtifactTensorDescriptor>,
    expected_file_sha256: Option<[u8; 32]>,
}

impl CurrentCandidateArtifactSource {
    /// Exact regular-file length authenticated by the retained range reader.
    pub fn file_bytes(&self) -> u64 { self.reader.prelude().file_len }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, ArtifactBridgeError> {
        Self::open_with_checkpoint(path, || None)
    }

    /// Preflight this candidate while preserving caller-owned cancellation.
    /// Section reads and hashing use bounded chunks on the calling thread.
    pub fn open_with_checkpoint(
        path: impl AsRef<Path>,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<Self, ArtifactBridgeError> {
        let reader = FnlpqRangeReader::open_with_checkpoint(path, &mut checkpoint)
            .map_err(|error| artifact_read_error("<artifact>", error))?;
        Self::from_reader(reader, None, &mut checkpoint)
    }

    /// Authenticate an independently pinned, caller-owned artifact descriptor.
    /// All access is read-only and no pathname, ambient model store or network
    /// fallback is consulted. Keep the backing file immutable until loading
    /// finishes, and do not use a cloned descriptor with a shared cursor during
    /// the call. The pin proves exact bytes under the current candidate format;
    /// publisher authentication and artifact activation remain separate.
    pub fn from_pinned_file_with_checkpoint(
        file: File,
        expected_file_sha256: [u8; 32],
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<Self, ArtifactBridgeError> {
        let reader = FnlpqRangeReader::from_file_with_checkpoint(file, &mut checkpoint);
        let reader = finish_artifact_read(reader, "<artifact>", &mut checkpoint)?;
        Self::from_reader(reader, Some(expected_file_sha256), &mut checkpoint)
    }

    /// Present only when the caller supplied a raw whole-file identity. This
    /// never invents external authentication for the ordinary path constructor.
    pub fn expected_file_sha256(&self) -> Option<[u8; 32]> { self.expected_file_sha256 }

    fn from_reader(
        reader: FnlpqRangeReader,
        expected_file_sha256: Option<[u8; 32]>,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<Self, ArtifactBridgeError> {
        load_checkpoint(&mut checkpoint)?;
        let identity = ArtifactIdentity {
            model_id: reader.model_id().to_owned(),
            revision: reader.revision().to_owned(),
            recipe_id: reader.recipe_id().to_owned(),
            source_root_sha256: reader.source_root_sha256().to_owned(),
            logical_model_sha256: reader.logical_model_sha256().to_owned(),
        };
        let mut tensors = Vec::new();
        tensors.try_reserve_exact(reader.tensors().len()).map_err(|error| ArtifactBridgeError::Source {
            tensor: "<artifact>".to_owned(),
            detail: format!("descriptor allocation refused: {error}"),
        })?;
        for tensor in reader.tensors() {
            load_checkpoint(&mut checkpoint)?;
            tensors.push(ArtifactTensorDescriptor {
                name: tensor.name.clone(),
                canonical_dtype: tensor.canonical_dtype.clone(),
                shape: tensor.shape.clone(),
                quantization: tensor.quantization.clone(),
                mapping_lengths: TensorMappingLengths {
                    data: tensor.data.len,
                    scale: tensor.scale.len,
                    row_sum: tensor.row_sum.len,
                },
            });
        }
        load_checkpoint(&mut checkpoint)?;
        let source = Self { reader, identity, tensors, expected_file_sha256 };
        source.verify_materialization_boundary(&mut checkpoint)?;
        Ok(source)
    }

    /// Raw embedded tokenizer.model identity from this already-preflighted
    /// artifact. This does not reopen or rescan the model payload sections.
    pub fn tokenizer_model_sha256(&self) -> Result<[u8; 32], ArtifactBridgeError> {
        self.tokenizer_model_sha256_with_checkpoint(|| None)
    }

    /// Bind the tokenizer model identity with bounded cancellation checkpoints.
    pub fn tokenizer_model_sha256_with_checkpoint(
        &self,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<[u8; 32], ArtifactBridgeError> {
        self.raw_section_sha256(SectionKind::TokenizerModel, "<tokenizer_model>", &mut checkpoint)
    }

    /// Raw tokenizer_config.json identity from this same preflighted artifact.
    pub fn tokenizer_config_sha256(&self) -> Result<[u8; 32], ArtifactBridgeError> {
        self.tokenizer_config_sha256_with_checkpoint(|| None)
    }

    /// Bind the tokenizer configuration with bounded cancellation checkpoints.
    pub fn tokenizer_config_sha256_with_checkpoint(
        &self,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<[u8; 32], ArtifactBridgeError> {
        self.raw_section_sha256(SectionKind::TokenizerConfig, "<tokenizer_config>", &mut checkpoint)
    }

    fn raw_section_sha256(
        &self,
        kind: SectionKind,
        label: &'static str,
        checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<[u8; 32], ArtifactBridgeError> {
        load_checkpoint(checkpoint)?;
        let section = self.reader.sections().iter()
            .find(|section| section.kind == kind)
            .ok_or_else(|| ArtifactBridgeError::Source {
                tensor: label.to_owned(),
                detail: format!("artifact has no {} section", kind.header_name()),
            })?;
        self.reader.raw_section_sha256_with_checkpoint(section.ordinal, checkpoint)
            .map_err(|error| artifact_read_error(label, error))
    }

    /// Materialize this exact already-opened source with the frozen Nanbeige
    /// tensor contract. Keeping the source open lets callers bind auxiliary
    /// identities (notably tokenizer.model) before weight allocation without
    /// parsing and hashing the full artifact a second time.
    pub fn materialize_nanbeige42<F>(
        &self,
        budget: ArtifactLoadBudget,
        stage_line: F,
    ) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
    where
        F: FnMut(&str),
    {
        self.materialize_nanbeige42_with_checkpoint(budget, stage_line, || None)
    }

    /// Materialize bounded tensor chunks under the same caller-owned control
    /// used during artifact preflight and tokenizer identity binding.
    pub fn materialize_nanbeige42_with_checkpoint<F>(
        &self,
        budget: ArtifactLoadBudget,
        mut stage_line: F,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
    where
        F: FnMut(&str),
    {
        load_checkpoint(&mut checkpoint)?;
        if self.identity().model_id != NANBEIGE_MODEL_ID {
            return Err(ArtifactBridgeError::ModelId { observed: self.identity().model_id.clone() });
        }
        let contract = current_nanbeige42_contract()?;
        stage_line(&format!("LOAD STAGE=range-source {CURRENT_CANDIDATE_SCOPE} status=BEGIN tensors={}", contract.len()));
        let loaded = load_with_contract(
            self, budget, &contract, CURRENT_CANDIDATE_SCOPE, &mut stage_line, &mut checkpoint,
        )?;
        load_checkpoint(&mut checkpoint)?;
        stage_line(&format!("LOAD STAGE=range-source {CURRENT_CANDIDATE_SCOPE} status=PASS tensors={}", contract.len()));
        Ok(loaded)
    }
}

impl CheckedArtifactSource for CurrentCandidateArtifactSource {
    fn identity(&self) -> &ArtifactIdentity { &self.identity }
    fn tensors(&self) -> &[ArtifactTensorDescriptor] { &self.tensors }
    fn resident_envelope_bytes(&self) -> u64 { 0 }

    fn verify_materialization_boundary(
        &self,
        checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<(), ArtifactBridgeError> {
        let Some(expected) = self.expected_file_sha256 else { return Ok(()); };
        let observed = self.reader.file_digests_with_checkpoint(&mut *checkpoint);
        let observed = finish_artifact_read(observed, "<artifact-file-pin>", checkpoint)?
            .fnlpq_file_sha256;
        if observed != expected { return Err(ArtifactBridgeError::FileDigest { expected, observed }); }
        Ok(())
    }

    fn stream_mapping(
        &self,
        tensor: &ArtifactTensorDescriptor,
        mapping: TensorMapping,
        visitor: &mut dyn FnMut(&[u8]) -> Result<(), ArtifactBridgeError>,
    ) -> Result<(), ArtifactBridgeError> {
        let expected = self.tensors.binary_search_by(|candidate| candidate.name.as_str().cmp(tensor.name.as_str()))
            .ok().and_then(|index| self.tensors.get(index))
            .filter(|candidate| *candidate == tensor)
            .ok_or_else(|| ArtifactBridgeError::Source {
                tensor: tensor.name.clone(),
                detail: "descriptor was not issued by this artifact source".to_owned(),
            })?;
        let which = match mapping {
            TensorMapping::Data => CheckedTensorMapping::Data,
            TensorMapping::Scale => CheckedTensorMapping::Scale,
            TensorMapping::RowSum => CheckedTensorMapping::RowSum,
        };
        let total = expected.mapping_lengths.for_mapping(mapping);
        let mut mapping_reader = self.reader.open_mapping(&tensor.name, which)
            .map_err(|error| ArtifactBridgeError::Source {
                tensor: tensor.name.clone(),
                detail: format!("{} verification failed: {error}", mapping.stage_name()),
            })?;
        if mapping_reader.remaining() != total {
            return Err(ArtifactBridgeError::Source {
                tensor: tensor.name.clone(),
                detail: format!(
                    "{} verified length {} differs from descriptor {}",
                    mapping.stage_name(), mapping_reader.remaining(), total
                ),
            });
        }
        let mut observed = 0_u64;
        let mut buffer = [0_u8; FILE_SOURCE_CHUNK_BYTES];
        while mapping_reader.remaining() != 0 {
            let read = mapping_reader.read_chunk(&mut buffer).map_err(|error| ArtifactBridgeError::Source {
                tensor: tensor.name.clone(),
                detail: format!("{} range read failed: {error}", mapping.stage_name()),
            })?;
            if read == 0 {
                return Err(ArtifactBridgeError::Source {
                    tensor: tensor.name.clone(),
                    detail: format!("{} range ended before declared length", mapping.stage_name()),
                });
            }
            visitor(&buffer[..read])?;
            observed = observed.checked_add(read as u64).ok_or_else(|| ArtifactBridgeError::Source {
                tensor: tensor.name.clone(),
                detail: format!("{} streamed byte count overflow", mapping.stage_name()),
            })?;
        }
        if observed != total {
            return Err(ArtifactBridgeError::Source {
                tensor: tensor.name.clone(),
                detail: format!("{} expected {total} bytes, observed {observed}", mapping.stage_name()),
            });
        }
        Ok(())
    }
}

/// Materialize the current internal 80-byte-directory candidate from a real
/// file into the existing native weight set, without granting activation
/// authority. This is a model-integration/evidence path only: OQ-31, trusted
/// model-root activation, publication receipts and production admission remain
/// independent blockers.
pub fn load_current_candidate_nanbeige42<F>(
    path: impl AsRef<Path>,
    budget: ArtifactLoadBudget,
    mut stage_line: F,
) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
where
    F: FnMut(&str),
{
    let source = CurrentCandidateArtifactSource::open(path)?;
    source.materialize_nanbeige42(budget, &mut stage_line)
}

fn current_nanbeige42_contract() -> Result<Vec<ArtifactTensorContract>, ArtifactBridgeError> {
    let expected = expected_nanbeige42_census();
    let mut contract = Vec::new();
    contract.try_reserve_exact(expected.len()).map_err(|error| ArtifactBridgeError::Source {
        tensor: "<contract>".to_owned(),
        detail: format!("contract allocation refused: {error}"),
    })?;
    for tensor in expected {
        let route = remap_tensor_name(&tensor.name).map_err(|error| ArtifactBridgeError::Census {
            tensor: tensor.name.clone(),
            reason: error.to_string(),
        })?;
        let shape = tensor.shape.into_iter().map(|dimension| {
            u32::try_from(dimension).map_err(|_| ArtifactBridgeError::Census {
                tensor: tensor.name.clone(),
                reason: "frozen shape does not fit artifact v1 u32 dimension".to_owned(),
            })
        }).collect::<Result<Vec<_>, _>>()?;
        contract.push(ArtifactTensorContract {
            source_name: tensor.name,
            internal_name: route.internal_name,
            shape,
            stage: route.stage,
        });
    }
    Ok(contract)
}

/// Refuse one-model artifact activation until OQ-31 and xmy authority are ratified.
///
/// The model-id check keeps the refusal named; revision, recipe, source-root,
/// packing, tokenizer, transaction, and receipt binding must be defined by the
/// one ratified artifact authority before this function may materialize bytes.
pub fn load_nanbeige42<S, F>(
    source: &S,
    budget: ArtifactLoadBudget,
    mut stage_line: F,
) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
where
    S: CheckedArtifactSource,
    F: FnMut(&str),
{
    if source.identity().model_id != NANBEIGE_MODEL_ID {
        return Err(ArtifactBridgeError::ModelId {
            observed: source.identity().model_id.clone(),
        });
    }
    let _ = budget;
    stage_line(
        "LOAD STAGE=activation scope=synthetic evidence=non_authoritative status=REFUSED reason=oq31-authority-unresolved",
    );
    Err(ArtifactBridgeError::SchemaAuthority {
        detail: "OQ-31 schema selection and artifact activation identity are unresolved",
    })
}

/// Materialize an explicit synthetic tensor contract.
///
/// This is non-production test scaffolding.  It is intentionally unable to
/// activate a `.fnlpq`, bind a real artifact identity, or establish L2 proof.
#[doc(hidden)]
pub fn load_synthetic_with_contract<S, F>(
    source: &S,
    budget: ArtifactLoadBudget,
    contract: &[ArtifactTensorContract],
    stage_line: F,
) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
where
    S: CheckedArtifactSource,
    F: FnMut(&str),
{
    load_synthetic_with_contract_with_checkpoint(source, budget, contract, stage_line, || None)
}

/// Exercise caller-controlled materialization with a synthetic tensor contract.
#[doc(hidden)]
pub fn load_synthetic_with_contract_with_checkpoint<S, F>(
    source: &S,
    budget: ArtifactLoadBudget,
    contract: &[ArtifactTensorContract],
    mut stage_line: F,
    mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
where
    S: CheckedArtifactSource,
    F: FnMut(&str),
{
    load_with_contract(
        source, budget, contract, SYNTHETIC_SCOPE, &mut stage_line, &mut checkpoint,
    )
}

fn load_with_contract<S, F>(
    source: &S,
    budget: ArtifactLoadBudget,
    contract: &[ArtifactTensorContract],
    scope: &str,
    stage_line: &mut F,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<LoadedArtifactWeights, ArtifactBridgeError>
where
    S: CheckedArtifactSource,
    F: FnMut(&str),
{
    load_checkpoint(checkpoint)?;
    source.verify_materialization_boundary(checkpoint)?;
    let resident_envelope_bytes = source.resident_envelope_bytes();
    if resident_envelope_bytes > budget.max_resident_envelope_bytes {
        return Err(ArtifactBridgeError::Memory {
            subject: "resident-envelope-bytes",
            observed: resident_envelope_bytes,
            limit: budget.max_resident_envelope_bytes,
        });
    }
    stage_line(&format!(
        "LOAD STAGE=preflight {scope} status=BEGIN"
    ));
    let descriptors = index_descriptors(source.tensors())?;
    validate_contract(&descriptors, contract)?;
    let weight_bytes = contract.iter().try_fold(0_u64, |total, expected| {
        let descriptor = descriptors
            .get(expected.source_name.as_str())
            .expect("validate_contract requires every contract descriptor");
        total
            .checked_add(descriptor.mapping_lengths.data)
            .and_then(|value| value.checked_add(descriptor.mapping_lengths.scale))
            .and_then(|value| value.checked_add(descriptor.mapping_lengths.row_sum))
            .ok_or_else(|| ArtifactBridgeError::Memory {
                subject: "declared-weight-bytes-overflow",
                observed: u64::MAX,
                limit: budget.max_weight_bytes,
            })
    })?;
    if weight_bytes > budget.max_weight_bytes {
        return Err(ArtifactBridgeError::Memory {
            subject: "declared-weight-bytes",
            observed: weight_bytes,
            limit: budget.max_weight_bytes,
        });
    }
    stage_line(&format!(
        "LOAD STAGE=census {scope} status=PASS tensors={} declared_mapping_bytes={weight_bytes}",
        contract.len()
    ));

    let mut bf16 = BTreeMap::new();
    let mut quantized = BTreeMap::new();
    let mut largest_stream_chunk_bytes = 0_u64;
    for expected in contract {
        load_checkpoint(checkpoint)?;
        let descriptor = descriptors
            .get(expected.source_name.as_str())
            .expect("validate_contract requires every contract descriptor");
        match expected.stage {
            StorageStage::Bf16Verbatim => {
                let value = decode_bf16_tensor(
                    source,
                    descriptor,
                    budget.max_stream_chunk_bytes,
                    &mut largest_stream_chunk_bytes,
                    checkpoint,
                )?;
                bf16.insert(expected.internal_name.clone(), value);
            }
            StorageStage::Int8Stage2A | StorageStage::Int8Stage2B | StorageStage::Int8Stage2C => {
                let value = decode_quantized_matrix(
                    source,
                    descriptor,
                    budget.max_stream_chunk_bytes,
                    &mut largest_stream_chunk_bytes,
                    checkpoint,
                )?;
                quantized.insert(expected.internal_name.clone(), value);
            }
        }
        stage_line(&format!(
            "LOAD STAGE=tensor {scope} status=PASS tensor={} route={} storage={}",
            expected.source_name,
            expected.internal_name,
            expected.stage.as_str()
        ));
    }
    load_checkpoint(checkpoint)?;
    source.verify_materialization_boundary(checkpoint)?;
    let receipt = ArtifactLoadReceipt {
        declared_mapping_bytes: weight_bytes,
        largest_stream_chunk_bytes,
        declared_source_resident_bytes: resident_envelope_bytes,
    };
    stage_line(&format!(
        "LOAD STAGE=complete {scope} status=PASS bf16_tensors={} quantized_tensors={} modeled_declared_bytes_without_overhead={}",
        bf16.len(),
        quantized.len(),
        receipt
            .modeled_declared_bytes_without_overhead()
            .unwrap_or(u64::MAX)
    ));
    Ok(LoadedArtifactWeights {
        weights: ArtifactWeightSet {
            identity: source.identity().clone(),
            bf16,
            quantized,
        },
        receipt,
    })
}

fn index_descriptors<'a>(
    descriptors: &'a [ArtifactTensorDescriptor],
) -> Result<BTreeMap<&'a str, &'a ArtifactTensorDescriptor>, ArtifactBridgeError> {
    let mut indexed = BTreeMap::new();
    for descriptor in descriptors {
        if indexed
            .insert(descriptor.name.as_str(), descriptor)
            .is_some()
        {
            return Err(ArtifactBridgeError::Census {
                tensor: descriptor.name.clone(),
                reason: "duplicate checked tensor descriptor".to_owned(),
            });
        }
    }
    Ok(indexed)
}

fn validate_contract(
    descriptors: &BTreeMap<&str, &ArtifactTensorDescriptor>,
    contract: &[ArtifactTensorContract],
) -> Result<(), ArtifactBridgeError> {
    if descriptors.len() != contract.len() {
        return Err(ArtifactBridgeError::Census {
            tensor: "<census>".to_owned(),
            reason: format!(
                "expected {} tensors, observed {}",
                contract.len(),
                descriptors.len()
            ),
        });
    }
    for expected in contract {
        let actual = descriptors
            .get(expected.source_name.as_str())
            .ok_or_else(|| ArtifactBridgeError::Census {
                tensor: expected.source_name.clone(),
                reason: "missing expected tensor".to_owned(),
            })?;
        if actual.shape != expected.shape {
            return Err(ArtifactBridgeError::Census {
                tensor: expected.source_name.clone(),
                reason: format!(
                    "shape mismatch: expected {:?}, observed {:?}",
                    expected.shape, actual.shape
                ),
            });
        }
        let scalar_count = checked_scalar_count(actual)?;
        let rows = checked_rows(actual)?;
        let expected_lengths = match expected.stage {
            StorageStage::Bf16Verbatim => TensorMappingLengths {
                data: scalar_count
                    .checked_mul(2)
                    .ok_or_else(|| ArtifactBridgeError::Census {
                        tensor: actual.name.clone(),
                        reason: "bf16 byte length overflow".to_owned(),
                    })?,
                scale: 0,
                row_sum: 0,
            },
            StorageStage::Int8Stage2A | StorageStage::Int8Stage2B | StorageStage::Int8Stage2C => {
                let sidecar = rows
                    .checked_mul(4)
                    .ok_or_else(|| ArtifactBridgeError::Census {
                        tensor: actual.name.clone(),
                        reason: "quantized sidecar byte length overflow".to_owned(),
                    })?;
                TensorMappingLengths {
                    data: scalar_count,
                    scale: sidecar,
                    row_sum: sidecar,
                }
            }
        };
        // canonical_dtype describes the logical source tensor, not its
        // Generic storage representation. Nanbeige source tensors are BF16
        // even when their Generic payload is portable int8; quantization and
        // mapping lengths carry the physical representation contract.
        let expected_dtype = "bf16";
        let expected_quantization = match expected.stage {
            StorageStage::Bf16Verbatim => BF16_VERBATIM_V1,
            StorageStage::Int8Stage2A | StorageStage::Int8Stage2B | StorageStage::Int8Stage2C => PORTABLE_QUANT_V1,
        };
        if actual.canonical_dtype != expected_dtype
            || actual.quantization != expected_quantization
            || actual.mapping_lengths != expected_lengths
        {
            return Err(ArtifactBridgeError::Census {
                tensor: actual.name.clone(),
                reason: format!(
                    "expected dtype={expected_dtype} quantization={expected_quantization} mappings={expected_lengths:?}; observed dtype={} quantization={} mappings={:?}",
                    actual.canonical_dtype, actual.quantization, actual.mapping_lengths
                ),
            });
        }
    }
    Ok(())
}

fn checked_scalar_count(descriptor: &ArtifactTensorDescriptor) -> Result<u64, ArtifactBridgeError> {
    descriptor
        .shape
        .iter()
        .try_fold(1_u64, |count, &dimension| {
            count
                .checked_mul(u64::from(dimension))
                .ok_or_else(|| ArtifactBridgeError::Census {
                    tensor: descriptor.name.clone(),
                    reason: "shape scalar count overflow".to_owned(),
                })
        })
}

fn checked_rows(descriptor: &ArtifactTensorDescriptor) -> Result<u64, ArtifactBridgeError> {
    descriptor
        .shape
        .first()
        .copied()
        .map(u64::from)
        .filter(|rows| *rows > 0)
        .ok_or_else(|| ArtifactBridgeError::Census {
            tensor: descriptor.name.clone(),
            reason: "tensor has no nonzero leading row dimension".to_owned(),
        })
}

fn checked_usize(
    value: u64,
    tensor: &str,
    stage: &'static str,
) -> Result<usize, ArtifactBridgeError> {
    usize::try_from(value).map_err(|_| ArtifactBridgeError::Tensor {
        tensor: tensor.to_owned(),
        stage,
        reason: "declared byte count does not fit host usize".to_owned(),
    })
}

fn decode_bf16_tensor<S: CheckedArtifactSource>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<ArtifactBf16Tensor, ArtifactBridgeError> {
    let values = decode_bf16_mapping(
        source,
        descriptor,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        checkpoint,
    )?;
    match descriptor.shape.as_slice() {
        [length] => {
            let expected = checked_usize(u64::from(*length), &descriptor.name, "bf16-shape")?;
            if values.len() != expected {
                return Err(ArtifactBridgeError::Tensor {
                    tensor: descriptor.name.clone(),
                    stage: "bf16-shape",
                    reason: format!("expected {expected} values, observed {}", values.len()),
                });
            }
            Ok(ArtifactBf16Tensor::Vector(values))
        }
        [rows, columns] => Bf16Matrix::new(
            checked_usize(u64::from(*rows), &descriptor.name, "bf16-shape")?,
            checked_usize(u64::from(*columns), &descriptor.name, "bf16-shape")?,
            values,
        )
        .map(ArtifactBf16Tensor::Matrix)
        .map_err(|error| matrix_error(&descriptor.name, error)),
        _ => Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "bf16-shape",
            reason: "only rank-one vectors and rank-two matrices are engine materializable"
                .to_owned(),
        }),
    }
}

fn decode_bf16_mapping<S: CheckedArtifactSource>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<Vec<Bf16>, ArtifactBridgeError> {
    let expected_values =
        checked_usize(checked_scalar_count(descriptor)?, &descriptor.name, "bf16")?;
    load_checkpoint(checkpoint)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(expected_values)
        .map_err(|error| ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "bf16",
            reason: format!("weight admission reservation failed: {error}"),
        })?;
    let mut pending = None;
    stream_mapping(
        source,
        descriptor,
        TensorMapping::Data,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        |chunk| {
            let mut bytes = chunk;
            if let Some(first) = pending.take() {
                let second = *bytes.first().ok_or_else(|| ArtifactBridgeError::Tensor {
                    tensor: descriptor.name.clone(),
                    stage: "bf16",
                    reason: "empty chunk followed an incomplete bf16 word".to_owned(),
                })?;
                values.push(Bf16::from_bits(u16::from_le_bytes([first, second])));
                bytes = &bytes[1..];
            }
            let remainder = bytes.chunks_exact(2);
            for pair in remainder.clone() {
                values.push(Bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])));
            }
            pending = remainder.remainder().first().copied();
            if values.len() > expected_values {
                return Err(ArtifactBridgeError::Tensor {
                    tensor: descriptor.name.clone(),
                    stage: "bf16",
                    reason: format!("received more than declared {expected_values} values"),
                });
            }
            Ok(())
        },
        checkpoint,
    )?;
    if pending.is_some() || values.len() != expected_values {
        return Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "bf16",
            reason: format!(
                "expected {expected_values} complete values, observed {} with trailing_byte={}",
                values.len(),
                pending.is_some()
            ),
        });
    }
    Ok(values)
}

fn decode_quantized_matrix<S: CheckedArtifactSource>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<PortableQuantizedMatrix, ArtifactBridgeError> {
    let [rows, columns] = descriptor.shape.as_slice() else {
        return Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "quantized-shape",
            reason: "portable quantized engine tensors must be rank-two matrices".to_owned(),
        });
    };
    let rows = checked_usize(u64::from(*rows), &descriptor.name, "quantized-shape")?;
    let columns = checked_usize(u64::from(*columns), &descriptor.name, "quantized-shape")?;
    if rows == 0 || columns == 0 {
        return Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "quantized-shape",
            reason: "portable quantized matrix dimensions must be nonzero".to_owned(),
        });
    }
    let expected_values = rows
        .checked_mul(columns)
        .ok_or_else(|| ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "quantized-shape",
            reason: "matrix value count overflow".to_owned(),
        })?;
    let values = decode_i8_mapping(
        source,
        descriptor,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        expected_values,
        checkpoint,
    )?;
    let row_scales = decode_f32_mapping(
        source,
        descriptor,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        rows,
        checkpoint,
    )?;
    let row_sums = decode_i32_mapping(
        source,
        descriptor,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        rows,
        checkpoint,
    )?;
    // Row-sum verification revisits the full weight payload after streaming.
    // Bound that CPU work too, including rows wider than a single read chunk.
    load_checkpoint(checkpoint)?;
    let mut unchecked_values = 0_usize;
    for (row_index, (row, &declared_sum)) in values.chunks_exact(columns).zip(&row_sums).enumerate()
    {
        let mut observed_sum = 0_i64;
        for chunk in row.chunks(FILE_SOURCE_CHUNK_BYTES) {
            if unchecked_values + chunk.len() > FILE_SOURCE_CHUNK_BYTES {
                load_checkpoint(checkpoint)?;
                unchecked_values = 0;
            }
            observed_sum = chunk.iter().fold(observed_sum, |sum, &value| sum + i64::from(value));
            unchecked_values += chunk.len();
        }
        if observed_sum != i64::from(declared_sum) {
            return Err(ArtifactBridgeError::Tensor {
                tensor: descriptor.name.clone(),
                stage: "row-sums",
                reason: format!(
                    "row {row_index} declares {declared_sum}, recomputed {observed_sum}"
                ),
            });
        }
    }
    load_checkpoint(checkpoint)?;
    Ok(PortableQuantizedMatrix {
        rows,
        columns,
        values,
        row_scales,
        row_sums,
    })
}

fn decode_i8_mapping<S: CheckedArtifactSource>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    expected_values: usize,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<Vec<i8>, ArtifactBridgeError> {
    load_checkpoint(checkpoint)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(expected_values)
        .map_err(|error| ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "payload",
            reason: format!("weight admission reservation failed: {error}"),
        })?;
    stream_mapping(
        source,
        descriptor,
        TensorMapping::Data,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        |chunk| {
            values.extend(chunk.iter().map(|&value| i8::from_ne_bytes([value])));
            if values.len() > expected_values {
                return Err(ArtifactBridgeError::Tensor {
                    tensor: descriptor.name.clone(),
                    stage: "payload",
                    reason: format!("received more than declared {expected_values} values"),
                });
            }
            Ok(())
        },
        checkpoint,
    )?;
    if values.len() != expected_values {
        return Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: "payload",
            reason: format!(
                "expected {expected_values} values, observed {}",
                values.len()
            ),
        });
    }
    Ok(values)
}

fn decode_f32_mapping<S: CheckedArtifactSource>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    expected_values: usize,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<Vec<f32>, ArtifactBridgeError> {
    decode_fixed_width_mapping(
        source,
        descriptor,
        TensorMapping::Scale,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        expected_values,
        |bytes| {
            let value = f32::from_le_bytes(bytes);
            if !value.is_finite() || value <= 0.0 {
                return Err("must be finite and positive".to_owned());
            }
            Ok(value)
        },
        checkpoint,
    )
}

fn decode_i32_mapping<S: CheckedArtifactSource>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    expected_values: usize,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<Vec<i32>, ArtifactBridgeError> {
    decode_fixed_width_mapping(
        source,
        descriptor,
        TensorMapping::RowSum,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        expected_values,
        |bytes| Ok(i32::from_le_bytes(bytes)),
        checkpoint,
    )
}

// Keep the checked mapping, byte budget and caller control explicit at this boundary.
#[allow(clippy::too_many_arguments)]
fn decode_fixed_width_mapping<S, T, D>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    mapping: TensorMapping,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    expected_values: usize,
    mut decode: D,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<Vec<T>, ArtifactBridgeError>
where
    S: CheckedArtifactSource,
    D: FnMut([u8; 4]) -> Result<T, String>,
{
    load_checkpoint(checkpoint)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(expected_values)
        .map_err(|error| ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: mapping.stage_name(),
            reason: format!("weight admission reservation failed: {error}"),
        })?;
    let mut pending = [0_u8; 4];
    let mut pending_len = 0_usize;
    stream_mapping(
        source,
        descriptor,
        mapping,
        max_stream_chunk_bytes,
        largest_stream_chunk_bytes,
        |chunk| {
            for &byte in chunk {
                pending[pending_len] = byte;
                pending_len += 1;
                if pending_len == 4 {
                    let value = decode(pending).map_err(|reason| ArtifactBridgeError::Tensor {
                        tensor: descriptor.name.clone(),
                        stage: mapping.stage_name(),
                        reason,
                    })?;
                    values.push(value);
                    pending_len = 0;
                    if values.len() > expected_values {
                        return Err(ArtifactBridgeError::Tensor {
                            tensor: descriptor.name.clone(),
                            stage: mapping.stage_name(),
                            reason: format!("received more than declared {expected_values} values"),
                        });
                    }
                }
            }
            Ok(())
        },
        checkpoint,
    )?;
    if pending_len != 0 || values.len() != expected_values {
        return Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: mapping.stage_name(),
            reason: format!(
                "expected {expected_values} complete values, observed {} trailing_bytes={pending_len}",
                values.len()
            ),
        });
    }
    Ok(values)
}

fn stream_mapping<S, F>(
    source: &S,
    descriptor: &ArtifactTensorDescriptor,
    mapping: TensorMapping,
    max_stream_chunk_bytes: u64,
    largest_stream_chunk_bytes: &mut u64,
    mut consume: F,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), ArtifactBridgeError>
where
    S: CheckedArtifactSource,
    F: FnMut(&[u8]) -> Result<(), ArtifactBridgeError>,
{
    load_checkpoint(checkpoint)?;
    let expected_bytes = descriptor.mapping_lengths.for_mapping(mapping);
    let mut observed_bytes = 0_u64;
    source.stream_mapping(descriptor, mapping, &mut |chunk| {
        load_checkpoint(checkpoint)?;
        let chunk_len = u64::try_from(chunk.len()).map_err(|_| ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: mapping.stage_name(),
            reason: "stream chunk length does not fit u64".to_owned(),
        })?;
        if chunk_len > max_stream_chunk_bytes {
            return Err(ArtifactBridgeError::Memory {
                subject: "stream-chunk-bytes",
                observed: chunk_len,
                limit: max_stream_chunk_bytes,
            });
        }
        observed_bytes =
            observed_bytes
                .checked_add(chunk_len)
                .ok_or_else(|| ArtifactBridgeError::Tensor {
                    tensor: descriptor.name.clone(),
                    stage: mapping.stage_name(),
                    reason: "stream byte count overflow".to_owned(),
                })?;
        if observed_bytes > expected_bytes {
            return Err(ArtifactBridgeError::Tensor {
                tensor: descriptor.name.clone(),
                stage: mapping.stage_name(),
                reason: format!("stream exceeded declared {expected_bytes} bytes"),
            });
        }
        *largest_stream_chunk_bytes = (*largest_stream_chunk_bytes).max(chunk_len);
        consume(chunk)?;
        load_checkpoint(checkpoint)
    })?;
    load_checkpoint(checkpoint)?;
    if observed_bytes != expected_bytes {
        return Err(ArtifactBridgeError::Tensor {
            tensor: descriptor.name.clone(),
            stage: mapping.stage_name(),
            reason: format!("declared {expected_bytes} bytes, observed {observed_bytes}"),
        });
    }
    Ok(())
}

fn matrix_error(tensor: &str, error: WeightShapeError) -> ArtifactBridgeError {
    ArtifactBridgeError::Matrix {
        tensor: tensor.to_owned(),
        detail: format!("{error:?}"),
    }
}
