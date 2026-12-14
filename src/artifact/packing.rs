//! Host-native packing derivation from a checked Generic `.fnlpq` root.
//!
//! The published Generic root remains the reconstruction authority.  A native
//! cache is a separate, content-addressed envelope that retains the checked
//! Generic sections and adds one target-specific packed payload.  The first
//! tile table deliberately preserves logical row order inside a bounded native
//! payload: it establishes cache identity and byte-differential recovery
//! before a measured ISA kernel promotes a different tile table.

pub mod streaming;

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::format::{
    ArchTarget, CanonicalDtype, FnlpqWriterInput, PackingSetInput, SectionKind, SectionPayload,
    SectionRange, TensorInput, framed_sha256, validate_authority_identifier, write,
};
use super::reader::{CheckedMapping, CheckedPackingSet, FnlpqArtifact, FnlpqReadError};

/// The initial deterministic native payload table.  It preserves logical row
/// order; measured target kernels must introduce a new version rather than
/// changing bytes under this identifier.
pub const TILE_TABLE_VERSION_V1: &str = "tile-table-v1";
const NATIVE_PAYLOAD_MAGIC: [u8; 8] = *b"FNLPNTV1";
const NATIVE_PAYLOAD_ALIGNMENT: u64 = 64;

/// Every architecture-specific representation that v1 may derive locally.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum NativePackingTarget {
    /// AArch64 signed-dot product packing.
    Aarch64Sdot,
    /// AArch64 I8MM packing.
    Aarch64I8mm,
    /// x86 VNNI 256-bit packing.
    X86Vnni256,
    /// x86 VNNI 512-bit packing.
    X86Vnni512,
    /// Exact x86 AVX2 packing.
    X86Avx2,
}

impl NativePackingTarget {
    /// All closed v1 derivation targets in stable command order.
    pub const ALL: [Self; 5] = [
        Self::Aarch64Sdot,
        Self::Aarch64I8mm,
        Self::X86Vnni256,
        Self::X86Vnni512,
        Self::X86Avx2,
    ];

    /// Parse the stable `fnlp models derive --arch` spelling.
    pub fn parse(value: &str) -> Result<Self, PackingError> {
        match value {
            "aarch64-sdot" => Ok(Self::Aarch64Sdot),
            "aarch64-i8mm" => Ok(Self::Aarch64I8mm),
            "x86-vnni256" => Ok(Self::X86Vnni256),
            "x86-vnni512" => Ok(Self::X86Vnni512),
            "x86-avx2" => Ok(Self::X86Avx2),
            actual => Err(PackingError::UnsupportedTarget {
                actual: actual.to_owned(),
            }),
        }
    }

    /// Stable CLI spelling and portable filename component.
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Aarch64Sdot => "aarch64-sdot",
            Self::Aarch64I8mm => "aarch64-i8mm",
            Self::X86Vnni256 => "x86-vnni256",
            Self::X86Vnni512 => "x86-vnni512",
            Self::X86Avx2 => "x86-avx2",
        }
    }

    /// Corresponding closed envelope target.
    pub const fn arch_target(self) -> ArchTarget {
        match self {
            Self::Aarch64Sdot => ArchTarget::Aarch64Sdot,
            Self::Aarch64I8mm => ArchTarget::Aarch64I8mm,
            Self::X86Vnni256 => ArchTarget::X86Vnni256,
            Self::X86Vnni512 => ArchTarget::X86Vnni512,
            Self::X86Avx2 => ArchTarget::X86Avx2,
        }
    }

    /// Deterministic packing identity, including the tile-table version.
    pub fn packing_id(self, tile_table_version: &str) -> Result<String, PackingError> {
        validate_tile_table_version(tile_table_version)?;
        let id = format!("{}-{tile_table_version}", self.cli_name());
        validate_authority_identifier("native packing id", &id).map_err(PackingError::Format)?;
        Ok(id)
    }
}

/// Immutable cache address for one Generic root and native representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeCacheAddress {
    /// SHA-256 of the complete Generic root bytes.
    pub whole_artifact_sha256: String,
    /// Target/table-specific native representation identity.
    pub packing_id: String,
    /// Versioned tile-table identity included in `packing_id` and the address.
    pub tile_table_version: String,
    /// Domain-framed cache directory component derived from the exact triple.
    pub content_address: String,
}

impl NativeCacheAddress {
    /// Construct the one cache address for a closed target/table pair.
    pub fn for_target(
        whole_artifact_sha256: String,
        target: NativePackingTarget,
        tile_table_version: String,
    ) -> Result<Self, PackingError> {
        let packing_id = target.packing_id(&tile_table_version)?;
        Self::new(whole_artifact_sha256, packing_id, tile_table_version)
    }

    /// Construct an address only after the target-derived packing id has been
    /// bound by [`Self::for_target`].
    fn new(
        whole_artifact_sha256: String,
        packing_id: String,
        tile_table_version: String,
    ) -> Result<Self, PackingError> {
        validate_lower_sha256("whole artifact", &whole_artifact_sha256)?;
        validate_authority_identifier("native packing id", &packing_id)
            .map_err(PackingError::Format)?;
        validate_tile_table_version(&tile_table_version)?;
        if !packing_id.ends_with(&tile_table_version) {
            return Err(PackingError::Address {
                detail: "packing_id must include tile_table_version".to_owned(),
            });
        }
        let content_address = hex_lower(
            &framed_sha256(
                "fnlp-native-cache-v1",
                &[
                    whole_artifact_sha256.as_bytes(),
                    packing_id.as_bytes(),
                    tile_table_version.as_bytes(),
                ],
            )
            .map_err(PackingError::Format)?,
        );
        Ok(Self {
            whole_artifact_sha256,
            packing_id,
            tile_table_version,
            content_address,
        })
    }

    /// Cache destination beneath the caller's model root.  This has no
    /// side-effect; the ratified filesystem transaction owns creation.
    pub fn cache_path(&self, model_root: impl AsRef<Path>) -> PathBuf {
        model_root
            .as_ref()
            .join("native")
            .join(&self.content_address)
            .join(format!("{}.fnlpq", self.packing_id))
    }
}

/// Honest local footprint of one derived cache while its Generic root remains
/// retained for reconstruction and provenance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeDerivationFootprint {
    /// Bytes of the immutable Generic root already present locally.
    pub generic_root_bytes: u64,
    /// Bytes solely in the target-specific native representation.
    pub native_packing_set_bytes: u64,
    /// Peak payload bytes retained by the current materialized derive path.
    /// This counts exact byte buffers, not allocator or vector metadata.
    pub peak_derivation_bytes: u64,
    /// Generic root plus complete derived cache after a successful activation.
    pub steady_state_retained_bytes: u64,
}

/// Complete in-memory result of a deterministic native derivation.  A later
/// ratified filesystem layer may stage `bytes` at `address.cache_path(root)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DerivedNativeArtifact {
    /// Content address of the disposable native cache.
    pub address: NativeCacheAddress,
    /// Target that owns the derived representation.
    pub target: NativePackingTarget,
    /// Full checked derived envelope bytes.
    pub bytes: Vec<u8>,
    /// Raw SHA-256 of the derived bytes, distinct from the Generic root's checksum.
    pub fnlpq_file_sha256: String,
    /// Packing-set digest from the derived physical envelope.
    pub packing_set_sha256: String,
    /// Packing-independent logical-model identity preserved from the root.
    pub logical_model_sha256: String,
    /// Five-quantity derivation accounting subset for the local cache.
    pub footprint: NativeDerivationFootprint,
}

/// Native derivation and byte-differential refusals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PackingError {
    /// The original caller-owned cancellation or budget cause remains typed.
    Cancelled(crate::native_engine::decode::DecodeCancellationKind),
    /// The requested CLI architecture has no v1 native packing contract.
    UnsupportedTarget { actual: String },
    /// An id or digest failed a closed authority grammar.
    Address { detail: String },
    /// The source root is not a Generic-only reconstruction authority.
    GenericRoot { detail: String },
    /// The checked reader rejected the source or derived envelope.
    Reader(String),
    /// The canonical writer rejected reconstructed envelope records.
    Format(super::format::FnlpqWriteError),
    /// Native payload bytes are truncated, non-canonical, or inconsistent.
    NativePayload { detail: String },
    /// Derived bytes no longer reconstruct the root's exact logical tensor.
    LogicalMismatch {
        tensor: String,
        component: &'static str,
    },
    /// A native representation is absent and dispatch must not silently fall
    /// back to another architecture.
    MissingDerivation { command: String },
    /// Checked accounting would overflow a u64 contract value.
    Arithmetic { invariant: &'static str },
}

impl fmt::Display for PackingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled(cause) => write!(formatter, "native derivation cancelled: {cause:?}"),
            Self::UnsupportedTarget { actual } => write!(
                formatter,
                "unsupported native packing target {actual:?}; expected aarch64-sdot, aarch64-i8mm, x86-vnni256, x86-vnni512, or x86-avx2"
            ),
            Self::Address { detail } => write!(formatter, "invalid native cache address: {detail}"),
            Self::GenericRoot { detail } => write!(formatter, "Generic root refusal: {detail}"),
            Self::Reader(detail) => write!(formatter, "checked fnlpq reader: {detail}"),
            Self::Format(error) => write!(formatter, "canonical fnlpq writer: {error}"),
            Self::NativePayload { detail } => write!(formatter, "native payload: {detail}"),
            Self::LogicalMismatch { tensor, component } => {
                write!(
                    formatter,
                    "native reconstruction differs for tensor {tensor} {component}"
                )
            }
            Self::MissingDerivation { command } => {
                write!(
                    formatter,
                    "required native packing is absent; derive it with {command}"
                )
            }
            Self::Arithmetic { invariant } => {
                write!(formatter, "checked arithmetic overflow for {invariant}")
            }
        }
    }
}

impl Error for PackingError {}

/// Derive one deterministic target representation from a read-only Generic
/// root.  It neither chooses a dispatch default nor performs filesystem I/O.
pub fn derive_native_packing(
    generic_bytes: Vec<u8>,
    target: NativePackingTarget,
    tile_table_version: &str,
) -> Result<DerivedNativeArtifact, PackingError> {
    let generic_sha256 = hex_lower(&Sha256::digest(&generic_bytes));
    let generic_root_bytes =
        u64::try_from(generic_bytes.len()).map_err(|_| PackingError::Arithmetic {
            invariant: "Generic root bytes",
        })?;
    let generic = FnlpqArtifact::from_bytes(generic_bytes).map_err(reader_error)?;
    ensure_generic_root(&generic)?;
    let packing_id = target.packing_id(tile_table_version)?;
    let address = NativeCacheAddress::for_target(
        generic_sha256.clone(),
        target,
        tile_table_version.to_owned(),
    )?;
    let logical = logical_tensors(&generic)?;
    let native_payload = encode_native_payload(&logical, target, &packing_id, tile_table_version)?;
    let native_packing_set_bytes =
        u64::try_from(native_payload.len()).map_err(|_| PackingError::Arithmetic {
            invariant: "native packing payload bytes",
        })?;
    let mut sections = copy_sections(&generic)?;
    let native_section_name = format!("native-{}", target.cli_name());
    sections.push(SectionPayload::new(
        native_section_name.clone(),
        SectionKind::NativePackingPayload,
        native_payload,
        NATIVE_PAYLOAD_ALIGNMENT,
    ));
    let tensors = copy_tensor_inputs(&generic)?;
    let generic_section_names = generic
        .sections()
        .iter()
        .filter(|section| {
            matches!(
                section.kind,
                SectionKind::GenericTensorPayload
                    | SectionKind::GenericTensorScales
                    | SectionKind::GenericTensorRowSums
            )
        })
        .map(|section| section.name.clone())
        .collect();
    let written = write(&FnlpqWriterInput {
        model_id: generic.model_id().to_owned(),
        revision: generic.revision().to_owned(),
        recipe_id: generic.recipe_id().to_owned(),
        source_root_sha256: generic.source_root_sha256().to_owned(),
        logical_model_sha256: generic.logical_model_sha256().to_owned(),
        sections,
        tensors,
        packing_sets: vec![
            PackingSetInput {
                id: "generic".to_owned(),
                target: ArchTarget::Generic,
                section_names: generic_section_names,
            },
            PackingSetInput {
                id: packing_id,
                target: target.arch_target(),
                section_names: vec![native_section_name],
            },
        ],
    })
    .map_err(PackingError::Format)?;
    let fnlpq_file_sha256 = hex_lower(&written.fnlpq_file_sha256);
    if fnlpq_file_sha256 == generic_sha256 {
        return Err(PackingError::GenericRoot {
            detail: "derived physical bytes equal the Generic root".to_owned(),
        });
    }
    let derived = FnlpqArtifact::from_bytes(written.bytes.clone()).map_err(reader_error)?;
    verify_derived_packing(&generic, &derived, target, tile_table_version)?;
    let derived_file_bytes =
        u64::try_from(written.bytes.len()).map_err(|_| PackingError::Arithmetic {
            invariant: "derived artifact bytes",
        })?;
    let header_bytes =
        u64::try_from(written.header_bytes.len()).map_err(|_| PackingError::Arithmetic {
            invariant: "derived header bytes",
        })?;
    let retained =
        generic_root_bytes
            .checked_add(derived_file_bytes)
            .ok_or(PackingError::Arithmetic {
                invariant: "derived retained footprint",
            })?;
    // `write` retains the checked Generic root, borrowed logical views, the
    // input sections (including the native payload), canonical section copies,
    // and the resulting envelope/header at peak.  The accounting deliberately
    // excludes allocator bookkeeping, which cannot be made architecture
    // independent here.
    let copied_sections = generic_root_bytes
        .checked_add(native_packing_set_bytes)
        .ok_or(PackingError::Arithmetic {
            invariant: "derived copied section bytes",
        })?;
    let writer_peak_payload_bytes = checked_sum(
        &[
            generic_root_bytes,
            copied_sections,
            copied_sections,
            derived_file_bytes,
            header_bytes,
        ],
        "derived peak payload footprint",
    )?;
    let verification_peak_payload_bytes = checked_sum(
        &[
            generic_root_bytes,
            derived_file_bytes,
            derived_file_bytes,
            header_bytes,
        ],
        "derived verification payload footprint",
    )?;
    let peak_derivation_bytes = writer_peak_payload_bytes.max(verification_peak_payload_bytes);
    let packing_set_sha256 = derived.packing_set_sha256().to_owned();
    let logical_model_sha256 = derived.logical_model_sha256().to_owned();
    Ok(DerivedNativeArtifact {
        address,
        target,
        bytes: written.bytes,
        fnlpq_file_sha256,
        packing_set_sha256,
        logical_model_sha256,
        footprint: NativeDerivationFootprint {
            generic_root_bytes,
            native_packing_set_bytes,
            peak_derivation_bytes,
            steady_state_retained_bytes: retained,
        },
    })
}

/// Refuse a dispatch request whose matching target representation is not
/// installed.  The error names the exact derive command; it never offers a
/// differently-qualified target as a fallback.
pub fn require_native_packing(
    artifact: &FnlpqArtifact,
    target: NativePackingTarget,
    generic_path: impl AsRef<Path>,
) -> Result<(), PackingError> {
    match artifact.select_packing(target.arch_target()) {
        // The checked envelope authenticates opaque native section bytes, not
        // their interpretation. Dispatch only understands the v1 tile table.
        Ok(installed) => verify_native_section(artifact, installed, target, TILE_TABLE_VERSION_V1),
        Err(_) => Err(PackingError::MissingDerivation {
            command: format!(
                "fnlp models derive --generic {} --arch {}",
                generic_path.as_ref().display(),
                target.cli_name()
            ),
        }),
    }
}

/// Verify the derived envelope and its native payload against an already
/// checked Generic root.  This is the byte-differential gate used by derive
/// before any filesystem transaction may publish the cache.
pub fn verify_derived_packing(
    generic: &FnlpqArtifact,
    derived: &FnlpqArtifact,
    target: NativePackingTarget,
    tile_table_version: &str,
) -> Result<(), PackingError> {
    ensure_generic_root(generic)?;
    validate_tile_table_version(tile_table_version)?;
    if generic.logical_model_sha256() != derived.logical_model_sha256() {
        return Err(PackingError::GenericRoot {
            detail: "derived logical_model_sha256 differs from Generic root".to_owned(),
        });
    }
    if generic.packing_set_sha256() == derived.packing_set_sha256() {
        return Err(PackingError::GenericRoot {
            detail: "derived packing_set_sha256 did not change".to_owned(),
        });
    }
    // Logical identity intentionally omits provenance, recipe and notices.
    // Derivation must retain them too, including bytes outside tensor ranges.
    if generic.model_id() != derived.model_id()
        || generic.revision() != derived.revision()
        || generic.source_root_sha256() != derived.source_root_sha256()
        || generic.recipe_id() != derived.recipe_id()
        || generic.license_bundle_sha256() != derived.license_bundle_sha256()
        || generic.tensors() != derived.tensors()
    {
        return Err(PackingError::GenericRoot {
            detail: "derived metadata differs from Generic root".to_owned(),
        });
    }
    let native_count = derived
        .sections()
        .iter()
        .filter(|section| section.kind == SectionKind::NativePackingPayload)
        .count();
    if native_count != 1 {
        return Err(PackingError::NativePayload {
            detail: format!(
                "derived cache must contain exactly one native section, found {native_count}"
            ),
        });
    }
    for section in generic.sections() {
        let retained = derived
            .sections()
            .get(section.ordinal as usize)
            .ok_or_else(|| PackingError::GenericRoot {
                detail: format!("missing retained section {}", section.name),
            })?;
        if retained.kind != section.kind
            || retained.name != section.name
            || retained.alignment != section.alignment
            || generic.section_bytes(section.ordinal) != derived.section_bytes(section.ordinal)
        {
            return Err(PackingError::GenericRoot {
                detail: format!("derived cache changed Generic section {}", section.name),
            });
        }
    }
    let native_section = derived
        .sections()
        .last()
        .ok_or_else(|| PackingError::NativePayload {
            detail: "missing native payload".to_owned(),
        })?;
    if native_section.name != format!("native-{}", target.cli_name()) {
        return Err(PackingError::NativePayload {
            detail: format!(
                "derived native section {} does not match target {}",
                native_section.name,
                target.cli_name()
            ),
        });
    }
    let installed = derived
        .select_packing(target.arch_target())
        .map_err(|error| PackingError::NativePayload {
            detail: format!(
                "derived cache does not install target {}: {error}",
                target.cli_name()
            ),
        })?;
    verify_native_section(derived, installed, target, tile_table_version)
}

fn verify_native_section(
    artifact: &FnlpqArtifact,
    installed: &CheckedPackingSet,
    target: NativePackingTarget,
    tile_table_version: &str,
) -> Result<(), PackingError> {
    let packing_id = target.packing_id(tile_table_version)?;
    if installed.id != packing_id {
        return Err(PackingError::NativePayload {
            detail: format!(
                "installed packing id {} does not match payload id {packing_id}",
                installed.id
            ),
        });
    }
    let [representation] = installed.representations.as_slice() else {
        return Err(PackingError::NativePayload {
            detail: "expected a single native representation".to_owned(),
        });
    };
    let native_section = artifact
        .sections()
        .get(representation.section_ordinal as usize)
        .ok_or_else(|| PackingError::NativePayload {
            detail: "missing native payload".to_owned(),
        })?;
    if native_section.kind != SectionKind::NativePackingPayload
        || native_section.alignment != NATIVE_PAYLOAD_ALIGNMENT
        || native_section.name != format!("native-{}", target.cli_name())
    {
        return Err(PackingError::NativePayload {
            detail: format!("invalid native section for packing {}", installed.id),
        });
    }
    let bytes = artifact
        .section_bytes(native_section.ordinal)
        .ok_or_else(|| PackingError::NativePayload {
            detail: "checked native section bytes became unavailable".to_owned(),
        })?;
    verify_native_payload(
        bytes,
        &logical_tensors(artifact)?,
        target,
        &packing_id,
        tile_table_version,
    )
}

struct LogicalTensorBytes<'a> {
    name: &'a str,
    canonical_dtype: &'a str,
    shape: &'a [u32],
    quantization: &'a str,
    data: &'a [u8],
    scale: &'a [u8],
    row_sum: &'a [u8],
}

fn ensure_generic_root(artifact: &FnlpqArtifact) -> Result<(), PackingError> {
    if artifact
        .sections()
        .iter()
        .any(|section| section.kind == SectionKind::NativePackingPayload)
    {
        return Err(PackingError::GenericRoot {
            detail: "root already contains a native packing payload".to_owned(),
        });
    }
    artifact
        .select_packing(ArchTarget::Generic)
        .map_err(reader_error)?;
    Ok(())
}

fn copy_sections(artifact: &FnlpqArtifact) -> Result<Vec<SectionPayload>, PackingError> {
    artifact
        .sections()
        .iter()
        .map(|section| {
            let bytes = artifact.section_bytes(section.ordinal).ok_or_else(|| {
                PackingError::Reader(format!("section {} bytes became unavailable", section.name))
            })?;
            Ok(SectionPayload::new(
                section.name.clone(),
                section.kind,
                bytes.to_vec(),
                section.alignment,
            ))
        })
        .collect()
}

fn copy_tensor_inputs(artifact: &FnlpqArtifact) -> Result<Vec<TensorInput>, PackingError> {
    artifact
        .tensors()
        .iter()
        .map(|tensor| {
            Ok(TensorInput {
                name: tensor.name.clone(),
                canonical_dtype: canonical_dtype(&tensor.canonical_dtype)?,
                shape: tensor.shape.clone(),
                canonical_logical_sha256: tensor.canonical_logical_sha256.clone(),
                quantization: tensor.quantization.clone(),
                data: mapping_range(artifact, &tensor.data)?,
                scale: mapping_range(artifact, &tensor.scale)?,
                row_sum: mapping_range(artifact, &tensor.row_sum)?,
            })
        })
        .collect()
}

fn canonical_dtype(value: &str) -> Result<CanonicalDtype, PackingError> {
    match value {
        "bf16" => Ok(CanonicalDtype::Bf16),
        "f32" => Ok(CanonicalDtype::F32),
        "i8" => Ok(CanonicalDtype::I8),
        actual => Err(PackingError::GenericRoot {
            detail: format!("unsupported checked canonical dtype {actual}"),
        }),
    }
}

fn mapping_range(
    artifact: &FnlpqArtifact,
    mapping: &CheckedMapping,
) -> Result<SectionRange, PackingError> {
    Ok(SectionRange::new(
        section_for_mapping(artifact, mapping)?.name.clone(),
        mapping.offset,
        mapping.len,
    ))
}

fn logical_tensors(artifact: &FnlpqArtifact) -> Result<Vec<LogicalTensorBytes<'_>>, PackingError> {
    artifact
        .tensors()
        .iter()
        .map(|tensor| {
            Ok(LogicalTensorBytes {
                name: &tensor.name,
                canonical_dtype: &tensor.canonical_dtype,
                shape: &tensor.shape,
                quantization: &tensor.quantization,
                data: mapping_bytes(artifact, &tensor.data)?,
                scale: mapping_bytes(artifact, &tensor.scale)?,
                row_sum: mapping_bytes(artifact, &tensor.row_sum)?,
            })
        })
        .collect()
}

fn section_for_mapping<'a>(
    artifact: &'a FnlpqArtifact,
    mapping: &CheckedMapping,
) -> Result<&'a super::reader::CheckedSection, PackingError> {
    artifact
        .sections()
        .iter()
        .find(|section| section.ordinal == mapping.section_ordinal)
        .ok_or_else(|| {
            PackingError::Reader(format!(
                "mapping references unavailable section ordinal {}",
                mapping.section_ordinal
            ))
        })
}

fn mapping_bytes<'a>(
    artifact: &'a FnlpqArtifact,
    mapping: &CheckedMapping,
) -> Result<&'a [u8], PackingError> {
    let section = section_for_mapping(artifact, mapping)?;
    let section_bytes = artifact.section_bytes(section.ordinal).ok_or_else(|| {
        PackingError::Reader(format!("section {} bytes became unavailable", section.name))
    })?;
    let start = usize::try_from(mapping.offset).map_err(|_| PackingError::Arithmetic {
        invariant: "logical mapping offset",
    })?;
    let len = usize::try_from(mapping.len).map_err(|_| PackingError::Arithmetic {
        invariant: "logical mapping length",
    })?;
    let end = start.checked_add(len).ok_or(PackingError::Arithmetic {
        invariant: "logical mapping end",
    })?;
    section_bytes.get(start..end).ok_or_else(|| {
        PackingError::Reader(format!(
            "mapping range [{start},{end}) is unavailable in checked section {}",
            section.name
        ))
    })
}

fn encode_native_payload(
    tensors: &[LogicalTensorBytes<'_>],
    target: NativePackingTarget,
    packing_id: &str,
    tile_table_version: &str,
) -> Result<Vec<u8>, PackingError> {
    validate_tile_table_version(tile_table_version)?;
    validate_authority_identifier("native packing id", packing_id).map_err(PackingError::Format)?;
    let expected_id = target.packing_id(tile_table_version)?;
    if packing_id != expected_id {
        return Err(PackingError::NativePayload {
            detail: "packing id does not match target/tile-table pair".to_owned(),
        });
    }
    let tensor_count = u32::try_from(tensors.len()).map_err(|_| PackingError::Arithmetic {
        invariant: "native tensor count",
    })?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&NATIVE_PAYLOAD_MAGIC);
    push_bytes(&mut bytes, target.cli_name().as_bytes())?;
    push_bytes(&mut bytes, packing_id.as_bytes())?;
    push_bytes(&mut bytes, tile_table_version.as_bytes())?;
    bytes.extend_from_slice(&tensor_count.to_le_bytes());
    for tensor in tensors {
        push_bytes(&mut bytes, tensor.name.as_bytes())?;
        push_bytes(&mut bytes, tensor.canonical_dtype.as_bytes())?;
        let rank = u32::try_from(tensor.shape.len()).map_err(|_| PackingError::Arithmetic {
            invariant: "native tensor rank",
        })?;
        bytes.extend_from_slice(&rank.to_le_bytes());
        for dimension in tensor.shape {
            bytes.extend_from_slice(&dimension.to_le_bytes());
        }
        push_bytes(&mut bytes, tensor.quantization.as_bytes())?;
        push_bytes(&mut bytes, tensor.data)?;
        push_bytes(&mut bytes, tensor.scale)?;
        push_bytes(&mut bytes, tensor.row_sum)?;
    }
    Ok(bytes)
}

// Only the checked Generic declarations determine iteration counts. In
// particular, neither an authority string nor a length/count in the opaque
// native section may size an allocation, including diagnostics on failure.
fn verify_native_payload(
    bytes: &[u8],
    tensors: &[LogicalTensorBytes<'_>],
    target: NativePackingTarget,
    packing_id: &str,
    tile_table_version: &str,
) -> Result<(), PackingError> {
    let mut cursor = PayloadCursor::new(bytes);
    if cursor.read_exact(NATIVE_PAYLOAD_MAGIC.len(), "magic")? != NATIVE_PAYLOAD_MAGIC.as_slice() {
        return Err(PackingError::NativePayload {
            detail: "bad native payload magic".to_owned(),
        });
    }
    if cursor.read_bytes("target")? != target.cli_name().as_bytes()
        || cursor.read_bytes("packing id")? != packing_id.as_bytes()
        || cursor.read_bytes("tile table version")? != tile_table_version.as_bytes()
    {
        return Err(PackingError::NativePayload {
            detail: "native payload target, packing id or tile table differs".to_owned(),
        });
    }
    let count = cursor.read_u32("tensor count")?;
    if count as usize != tensors.len() {
        return Err(PackingError::NativePayload {
            detail: format!("expected {} tensors, found {count}", tensors.len()),
        });
    }
    for tensor in tensors {
        let mismatch = |component| PackingError::LogicalMismatch {
            tensor: tensor.name.to_owned(),
            component,
        };
        if cursor.read_bytes("name")? != tensor.name.as_bytes() {
            return Err(mismatch("name"));
        }
        if cursor.read_bytes("canonical_dtype")? != tensor.canonical_dtype.as_bytes() {
            return Err(mismatch("canonical_dtype"));
        }
        if cursor.read_u32("tensor rank")? as usize != tensor.shape.len() {
            return Err(mismatch("shape"));
        }
        for &dimension in tensor.shape {
            if cursor.read_u32("tensor shape dimension")? != dimension {
                return Err(mismatch("shape"));
            }
        }
        for (field, expected) in [
            ("quantization", tensor.quantization.as_bytes()),
            ("data", tensor.data),
            ("scale", tensor.scale),
            ("row_sum", tensor.row_sum),
        ] {
            if cursor.read_bytes(field)? != expected {
                return Err(mismatch(field));
            }
        }
    }
    if cursor.remaining() != 0 {
        return Err(PackingError::NativePayload {
            detail: format!("{} trailing native payload bytes", cursor.remaining()),
        });
    }
    Ok(())
}

fn validate_tile_table_version(value: &str) -> Result<(), PackingError> {
    validate_authority_identifier("tile_table_version", value).map_err(PackingError::Format)
}

fn validate_lower_sha256(field: &str, value: &str) -> Result<(), PackingError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(PackingError::Address {
            detail: format!("{field} must be lowercase SHA-256"),
        });
    }
    Ok(())
}

fn checked_sum(values: &[u64], invariant: &'static str) -> Result<u64, PackingError> {
    values.iter().try_fold(0_u64, |total, value| {
        total
            .checked_add(*value)
            .ok_or(PackingError::Arithmetic { invariant })
    })
}

fn push_bytes(output: &mut Vec<u8>, bytes: &[u8]) -> Result<(), PackingError> {
    let len = u64::try_from(bytes.len()).map_err(|_| PackingError::Arithmetic {
        invariant: "native payload field length",
    })?;
    output.extend_from_slice(&len.to_le_bytes());
    output.extend_from_slice(bytes);
    Ok(())
}

fn reader_error(error: FnlpqReadError) -> PackingError {
    match error {
        FnlpqReadError::Cancelled(cause) => PackingError::Cancelled(cause),
        error => PackingError::Reader(error.to_string()),
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut rendered = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        rendered.push(char::from(HEX[usize::from(byte >> 4)]));
        rendered.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    rendered
}

struct PayloadCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> PayloadCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn read_exact(&mut self, len: usize, field: &str) -> Result<&'a [u8], PackingError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(PackingError::Arithmetic {
                invariant: "native payload cursor end",
            })?;
        let bytes =
            self.bytes
                .get(self.offset..end)
                .ok_or_else(|| PackingError::NativePayload {
                    detail: format!("truncated {field}"),
                })?;
        self.offset = end;
        Ok(bytes)
    }

    fn read_u32(&mut self, field: &str) -> Result<u32, PackingError> {
        let bytes = self.read_exact(4, field)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self, field: &str) -> Result<u64, PackingError> {
        let bytes = self.read_exact(8, field)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_bytes(&mut self, field: &str) -> Result<&'a [u8], PackingError> {
        let len = usize::try_from(self.read_u64(field)?).map_err(|_| PackingError::Arithmetic {
            invariant: "native payload field length to usize",
        })?;
        self.read_exact(len, field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGET: NativePackingTarget = NativePackingTarget::X86Vnni256;
    const ID: &str = "x86-vnni256-tile-table-v1";
    const TENSORS: &[LogicalTensorBytes<'static>] = &[
        LogicalTensorBytes {
            name: "a",
            canonical_dtype: "bf16",
            shape: &[2],
            quantization: "bf16-verbatim-v1",
            data: &[0, 0, 0x80, 0x3f],
            scale: &[],
            row_sum: &[],
        },
        LogicalTensorBytes {
            name: "b",
            canonical_dtype: "bf16",
            shape: &[1, 2],
            quantization: "portable-quant-v1",
            data: &[0x01, 0x02],
            scale: &[0, 0, 0, 0x3f],
            row_sum: &[3, 0, 0, 0],
        },
    ];

    fn verify(bytes: &[u8]) -> Result<(), PackingError> {
        verify_native_payload(bytes, TENSORS, TARGET, ID, TILE_TABLE_VERSION_V1)
    }

    #[test]
    fn forged_native_count_and_lengths_do_not_control_allocation() {
        let bytes = encode_native_payload(TENSORS, TARGET, ID, TILE_TABLE_VERSION_V1).unwrap();
        let count_at = NATIVE_PAYLOAD_MAGIC.len()
            + 3 * 8
            + TARGET.cli_name().len()
            + ID.len()
            + TILE_TABLE_VERSION_V1.len();
        for count in [0, 1, 3, u32::MAX] {
            let mut forged = bytes.clone();
            forged[count_at..count_at + 4].copy_from_slice(&count.to_le_bytes());
            assert!(matches!(
                verify(&forged),
                Err(PackingError::NativePayload { .. })
            ));
        }
        for offset in [NATIVE_PAYLOAD_MAGIC.len(), count_at + 4, bytes.len() - 12] {
            let mut forged = bytes.clone();
            forged[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(verify(&forged).is_err());
        }
    }

    #[test]
    fn native_comparison_checks_each_byte_all_prefixes_and_trailing_input() {
        let mut bytes = encode_native_payload(TENSORS, TARGET, ID, TILE_TABLE_VERSION_V1).unwrap();
        verify(&bytes).unwrap();
        for index in 0..bytes.len() {
            assert!(verify(&bytes[..index]).is_err(), "accepted prefix {index}");
            bytes[index] ^= 1;
            assert!(verify(&bytes).is_err(), "accepted mutation at {index}");
            bytes[index] ^= 1;
        }
        bytes.push(0);
        assert!(verify(&bytes).is_err());
    }
}
