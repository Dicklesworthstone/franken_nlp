//! Checked owned-buffer reader for the frozen `.fnlpq` v1 envelope.
//!
//! This is deliberately the hostile-input counterpart of the canonical
//! writer.  The prelude is checked before a file path causes any
//! attacker-sized allocation; the bounded and hash-checked header is parsed
//! through the canonical JSON chokepoint before the directory is trusted.
//! `FNLP_MMAP=1` is rejected explicitly until a ratified safe suite mapping
//! surface exists, rather than adding an unreviewed unsafe dependency.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::error::Error;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::artifact::converter::expected_nanbeige42_census;
use crate::artifact::format::{
    ArchTarget, ArtifactHashers, BF16_VERBATIM_V1, CanonicalDtype, FORMAT_VERSION,
    FnlpqFileDigests, FnlpqWriterInput, MAGIC,
    MAX_ALIGNMENT, MAX_ENTRIES, MAX_FILE_BYTES, MAX_HEADER_BYTES, PRELUDE_BYTES, PackingSetInput,
    SECTION_DIRECTORY_ENTRY_BYTES, SectionKind, SectionPayload, SectionRange, TensorInput,
    digest_domain, framed_sha256, framed_stream_field_prefix, framed_stream_hasher,
    logical_model_sha256, logical_model_sha256_from_source_digests, logical_tensor_sha256,
    validate_f32_scale_bytes, validate_generic_sidecar_cardinality, write,
    LogicalTensorStreamingHasher, StreamingSectionHasher,
};
use crate::canonjson::{self, ParseLimits};
use crate::native_engine::decode::DecodeCancellationKind;

const RANGE_READ_CHUNK_BYTES: usize = 64 * 1024;

const REQUIRED_KINDS: [SectionKind; 8] = [
    SectionKind::GenericTensorPayload,
    SectionKind::GenericTensorScales,
    SectionKind::GenericTensorRowSums,
    SectionKind::TokenizerModel,
    SectionKind::ModelConfig,
    SectionKind::TokenizerConfig,
    SectionKind::ChatTemplate,
    SectionKind::LicenseBundle,
];

/// Typed, location-bearing failures from the untrusted artifact boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FnlpqReadError {
    /// A caller-owned request checkpoint stopped bounded file work.
    Cancelled(DecodeCancellationKind),
    /// Filesystem I/O or regular-file checks failed before parsing.
    Io {
        operation: &'static str,
        detail: String,
    },
    /// The requested mmap mode has no ratified safe implementation yet.
    MmapUnavailable,
    /// The fixed prelude was truncated or violated its v1 contract.
    Prelude { field: &'static str, reason: String },
    /// The bounded canonical header was malformed or schema-invalid.
    Header { field: String, reason: String },
    /// A fixed directory entry was malformed.
    Directory {
        ordinal: usize,
        field: &'static str,
        reason: String,
    },
    /// A stored section or tensor mapping was malformed.
    Section {
        ordinal: usize,
        name: String,
        reason: String,
    },
    /// The declared one-model tensor census differs from the loaded artifact.
    Census { tensor: String, reason: String },
    /// No declared packing set exists for the requested target.
    MissingPackingDerivation {
        requested_target: String,
        available_ids: Vec<String>,
    },
}

impl fmt::Display for FnlpqReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled(cause) => write!(formatter, "fnlpq read cancelled: {cause:?}"),
            Self::Io { operation, detail } => write!(formatter, "fnlpq {operation}: {detail}"),
            Self::MmapUnavailable => formatter.write_str(
                "FNLP_MMAP=1 requested, but no ratified safe mmap surface is available; use owned-buffer mode",
            ),
            Self::Prelude { field, reason } => write!(formatter, "fnlpq prelude.{field}: {reason}"),
            Self::Header { field, reason } => write!(formatter, "fnlpq header {field}: {reason}"),
            Self::Directory {
                ordinal,
                field,
                reason,
            } => write!(formatter, "fnlpq directory[{ordinal}].{field}: {reason}"),
            Self::Section {
                ordinal,
                name,
                reason,
            } => write!(
                formatter,
                "fnlpq section[{ordinal}] {name:?}: {reason}"
            ),
            Self::Census { tensor, reason } => {
                write!(formatter, "fnlpq census divergence at {tensor}: {reason}")
            }
            Self::MissingPackingDerivation {
                requested_target,
                available_ids,
            } => write!(
                formatter,
                "required packing derivation missing for target {requested_target}; available sets: {}",
                available_ids.join(",")
            ),
        }
    }
}

impl Error for FnlpqReadError {}

/// A validated, owned `.fnlpq` file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FnlpqArtifact {
    bytes: Vec<u8>,
    prelude: CheckedPrelude,
    header: CheckedHeader,
    sections: Vec<CheckedSection>,
}

/// Bounded file-backed reader for the current internal v1 candidate.
///
/// Unlike [FnlpqArtifact], this type never retains the full artifact envelope.
/// It validates bounded canonical metadata, range topology, stored sections,
/// scale encodings and every reconstructible semantic identity before serving
/// mappings. Payload and auxiliary-section verification use bounded scratch.
/// It is deliberately NOT an activation
/// capability while OQ-31 and filesystem immutability authority remain open.
pub struct FnlpqRangeReader {
    file: Mutex<File>,
    prelude: CheckedPrelude,
    header: CheckedHeader,
    sections: Vec<CheckedSection>,
}

/// Select one of a tensor's three Generic mappings without exposing unchecked
/// offsets to callers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckedTensorMapping {
    Data,
    Scale,
    RowSum,
}

impl FnlpqRangeReader {
    /// Open only a non-symlink regular file and retain bounded metadata.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FnlpqReadError> {
        Self::open_with_checkpoint(path, || None)
    }

    /// Open and authenticate the candidate with caller-owned cancellation and
    /// budget checks before file access and at every bounded read/hash chunk.
    /// Filesystem calls and the capped metadata parser are synchronous; this
    /// does not promise to preempt a blocked operating-system read.
    pub fn open_with_checkpoint(
        path: impl AsRef<Path>,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<Self, FnlpqReadError> {
        read_checkpoint(&mut checkpoint)?;
        if env::var_os("FNLP_MMAP").as_deref() == Some(std::ffi::OsStr::new("1")) {
            return Err(FnlpqReadError::MmapUnavailable);
        }
        let path = path.as_ref();
        let link_metadata = fs::symlink_metadata(path).map_err(|error| FnlpqReadError::Io {
            operation: "symlink_metadata",
            detail: error.to_string(),
        })?;
        if link_metadata.file_type().is_symlink() || !link_metadata.file_type().is_file() {
            return Err(FnlpqReadError::Io {
                operation: "regular-file check",
                detail: "artifact must be a non-symlink regular file".to_owned(),
            });
        }
        let file = File::open(path).map_err(|error| FnlpqReadError::Io {
            operation: "open range reader",
            detail: error.to_string(),
        })?;
        Self::from_file_with_checkpoint(file, checkpoint)
    }

    /// Authenticate a caller-owned regular-file handle without reopening a
    /// pathname. The descriptor is retained for all subsequent range reads.
    ///
    /// The caller still owns filesystem immutability and path-publication
    /// policy; a held descriptor prevents path replacement from changing the
    /// file being checked, but does not prevent another writer from changing
    /// its contents. A cloned descriptor may share its cursor with the caller.
    pub fn from_file_with_checkpoint(
        mut file: File,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<Self, FnlpqReadError> {
        read_checkpoint(&mut checkpoint)?;
        if env::var_os("FNLP_MMAP").as_deref() == Some(std::ffi::OsStr::new("1")) {
            return Err(FnlpqReadError::MmapUnavailable);
        }
        let metadata = file.metadata().map_err(|error| FnlpqReadError::Io {
            operation: "range-reader metadata",
            detail: error.to_string(),
        })?;
        if !metadata.is_file() {
            return Err(FnlpqReadError::Io {
                operation: "range-reader regular-file check",
                detail: "artifact handle must refer to a regular file".to_owned(),
            });
        }
        let observed_len = metadata.len();
        file.seek(SeekFrom::Start(0)).map_err(|error| FnlpqReadError::Io {
            operation: "seek range-reader prelude",
            detail: error.to_string(),
        })?;
        let mut fixed = [0_u8; PRELUDE_BYTES];
        file.read_exact(&mut fixed).map_err(|error| FnlpqReadError::Io {
            operation: "read range-reader prelude",
            detail: error.to_string(),
        })?;
        let prelude = validate_prelude(&fixed, observed_len)?;
        let mut header_bytes = vec![0_u8; usize_from_u64(prelude.header_len, "range-reader header_len")?];
        read_exact_with_checkpoint(&mut file, &mut header_bytes, "read range-reader header", &mut checkpoint)?;
        let mut header_hasher = Sha256::new();
        for chunk in header_bytes.chunks(RANGE_READ_CHUNK_BYTES) {
            read_checkpoint(&mut checkpoint)?;
            header_hasher.update(chunk);
        }
        let header_sha256: [u8; 32] = header_hasher.finalize().into();
        if header_sha256 != prelude.header_sha256 {
            return Err(header_error("prelude.header_sha256", "range-reader header digest mismatch"));
        }
        read_checkpoint(&mut checkpoint)?;
        let header = parse_header(&header_bytes, &prelude)?;
        read_checkpoint(&mut checkpoint)?;
        let directory_len = prelude.section_count
            .checked_mul(SECTION_DIRECTORY_ENTRY_BYTES as u64)
            .ok_or_else(|| header_error("section_count", "range-reader directory length overflow"))?;
        let mut directory = vec![0_u8; usize_from_u64(directory_len, "range-reader directory_len")?];
        read_exact_with_checkpoint(&mut file, &mut directory, "read range-reader directory", &mut checkpoint)?;
        let metadata_end = checked_metadata_end(&prelude)?;
        let sections = parse_directory_metadata(&directory, metadata_end, &prelude, &header)?;
        validate_zero_alignment_gaps(&mut file, metadata_end, &sections, &mut checkpoint)?;
        validate_header_relationships_metadata(&header, &sections)?;
        // This candidate reader has no filesystem immutability capability yet,
        // so it is not activation authority. Still, hash each stored section
        // exactly once before any mapping can be served. This keeps real-model
        // rehearsal O(file_bytes), rather than O(tensors * section_bytes).
        for section in &sections {
            verify_section_locked(&mut file, section, &mut checkpoint)?;
        }
        validate_header_identities_streaming(&mut file, &header, &sections, &mut checkpoint)?;
        let final_len = file.metadata().map_err(|error| FnlpqReadError::Io {
            operation: "range-reader post-open metadata",
            detail: error.to_string(),
        })?.len();
        if final_len != observed_len {
            return Err(FnlpqReadError::Io {
                operation: "range-reader file-length stability",
                detail: format!("changed during preflight: before={observed_len} after={final_len}"),
            });
        }
        read_checkpoint(&mut checkpoint)?;
        Ok(Self { file: Mutex::new(file), prelude, header, sections })
    }

    pub fn prelude(&self) -> &CheckedPrelude { &self.prelude }
    pub fn model_id(&self) -> &str { &self.header.model_id }
    pub fn revision(&self) -> &str { &self.header.revision }
    pub fn recipe_id(&self) -> &str { &self.header.recipe_id }
    pub fn source_root_sha256(&self) -> &str { &self.header.source_root_sha256 }
    pub fn logical_model_sha256(&self) -> &str { &self.header.logical_model_sha256 }
    pub fn packing_set_sha256(&self) -> &str { &self.header.packing_set_sha256 }
    pub fn license_bundle_sha256(&self) -> &str { &self.header.license_bundle_sha256 }
    pub fn tensors(&self) -> &[CheckedTensor] { &self.header.tensors }
    pub fn sections(&self) -> &[CheckedSection] { &self.sections }

    /// Select an explicitly retained and identity-checked packing. This never
    /// derives a representation or grants artifact activation authority.
    pub fn select_packing(&self, target: ArchTarget) -> Result<&CheckedPackingSet, FnlpqReadError> {
        let requested_target = target.header_name().to_owned();
        self.header.packing_sets.iter().find(|set| set.target == requested_target)
            .ok_or_else(|| FnlpqReadError::MissingPackingDerivation {
                requested_target,
                available_ids: self.header.packing_sets.iter().map(|set| set.id.clone()).collect(),
            })
    }

    /// Compute both whole-file identities from the held descriptor, including
    /// the prelude, directory and all padding. Keep this pass opt-in so ordinary
    /// inference does not pay for a second traversal. As with mapping reads,
    /// the caller owns file immutability and must release any mapping cursor first.
    pub fn file_digests_with_checkpoint(
        &self,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<FnlpqFileDigests, FnlpqReadError> {
        read_checkpoint(&mut checkpoint)?;
        let mut file = self.file.lock().map_err(|_| FnlpqReadError::Io {
            operation: "range-reader file lock",
            detail: "poisoned file mutex".to_owned(),
        })?;
        file.rewind().map_err(|error| FnlpqReadError::Io {
            operation: "rewind for file digests",
            detail: error.to_string(),
        })?;
        let mut remaining = self.prelude.file_len;
        let mut hashers = ArtifactHashers::new(remaining);
        let mut scratch = [0_u8; RANGE_READ_CHUNK_BYTES];
        while remaining != 0 {
            let take = usize_from_u64(remaining.min(RANGE_READ_CHUNK_BYTES as u64), "file digest chunk")?;
            read_exact_with_checkpoint(&mut *file, &mut scratch[..take], "read file digests", &mut checkpoint)?;
            hashers.update(&scratch[..take]);
            remaining -= take as u64;
        }
        read_checkpoint(&mut checkpoint)?;
        let trailing = file.read(&mut scratch[..1]).map_err(|error| FnlpqReadError::Io {
            operation: "check EOF after file digests",
            detail: error.to_string(),
        })?;
        read_checkpoint(&mut checkpoint)?;
        if trailing != 0 {
            return Err(FnlpqReadError::Io {
                operation: "check EOF after file digests",
                detail: "artifact grew after preflight".to_owned(),
            });
        }
        Ok(hashers.finish())
    }

    /// Raw SHA-256 of one already preflighted stored section, computed with
    /// bounded scratch. This is distinct from the directory's domain-framed
    /// stored identity and is useful for matching embedded source assets.
    pub fn raw_section_sha256(&self, ordinal: u64) -> Result<[u8; 32], FnlpqReadError> {
        self.raw_section_sha256_with_checkpoint(ordinal, || None)
    }

    /// Hash one auxiliary section without hiding a long read from the
    /// enclosing request's cancellation and checkpoint budget.
    pub fn raw_section_sha256_with_checkpoint(
        &self,
        ordinal: u64,
        mut checkpoint: impl FnMut() -> Option<DecodeCancellationKind>,
    ) -> Result<[u8; 32], FnlpqReadError> {
        read_checkpoint(&mut checkpoint)?;
        let section = section_for(&self.sections, ordinal, "raw section digest")?;
        let mut file = self.file.lock().map_err(|_| FnlpqReadError::Io {
            operation: "range-reader file lock",
            detail: "poisoned file mutex".to_owned(),
        })?;
        file.seek(SeekFrom::Start(section.file_offset)).map_err(|error| FnlpqReadError::Io {
            operation: "seek raw section digest",
            detail: error.to_string(),
        })?;
        let mut hasher = Sha256::new();
        let mut scratch = [0_u8; RANGE_READ_CHUNK_BYTES];
        let mut remaining = section.stored_len;
        while remaining != 0 {
            read_checkpoint(&mut checkpoint)?;
            let take = usize::try_from(remaining.min(RANGE_READ_CHUNK_BYTES as u64))
                .map_err(|_| section_error(section, "raw digest chunk does not fit host usize"))?;
            file.read_exact(&mut scratch[..take]).map_err(|error| FnlpqReadError::Io {
                operation: "read raw section digest",
                detail: error.to_string(),
            })?;
            hasher.update(&scratch[..take]);
            remaining -= take as u64;
        }
        read_checkpoint(&mut checkpoint)?;
        Ok(hasher.finalize().into())
    }

    /// Stream one selected mapping after open-time verification of every
    /// stored section. The opened file remains locked for this mapping cursor;
    /// no section-sized buffer or repeated section hash is created.
    pub fn open_mapping(
        &self,
        tensor_name: &str,
        which: CheckedTensorMapping,
    ) -> Result<VerifiedMappingReader<'_>, FnlpqReadError> {
        let tensor = self.header.tensors.binary_search_by(|t| t.name.as_str().cmp(tensor_name))
            .ok().and_then(|index| self.header.tensors.get(index))
            .ok_or_else(|| header_error("tensor mapping", format!("unknown tensor {tensor_name:?}")))?;
        let mapping = match which {
            CheckedTensorMapping::Data => &tensor.data,
            CheckedTensorMapping::Scale => &tensor.scale,
            CheckedTensorMapping::RowSum => &tensor.row_sum,
        };
        let section = section_for(&self.sections, mapping.section_ordinal, "range-reader mapping")?;
        self.open_verified_range(section, mapping.offset, mapping.len)
    }

    /// Stream one full checked section, without exposing adjacent alignment
    /// padding or the next section. Drop the cursor before opening another
    /// range on this reader.
    pub fn open_section(&self, ordinal: u64) -> Result<VerifiedMappingReader<'_>, FnlpqReadError> {
        let section = section_for(&self.sections, ordinal, "range-reader section")?;
        self.open_verified_range(section, 0, section.stored_len)
    }

    fn open_verified_range(
        &self,
        section: &CheckedSection,
        offset: u64,
        len: u64,
    ) -> Result<VerifiedMappingReader<'_>, FnlpqReadError> {
        offset.checked_add(len).filter(|&end| end <= section.stored_len)
            .ok_or_else(|| section_error(section, "mapping exceeds checked section range"))?;
        let absolute = section.file_offset.checked_add(offset)
            .ok_or_else(|| section_error(section, "mapping absolute offset overflow"))?;
        let mut file = self.file.lock().map_err(|_| FnlpqReadError::Io {
            operation: "range-reader file lock",
            detail: "poisoned file mutex".to_owned(),
        })?;
        file.seek(SeekFrom::Start(absolute)).map_err(|error| FnlpqReadError::Io {
            operation: "seek verified mapping",
            detail: error.to_string(),
        })?;
        Ok(VerifiedMappingReader { file, remaining: len })
    }
}

/// A bounded mapping cursor issued only after open-time stored and semantic
/// verification. Its file lock prevents callers through this reader from
/// interleaving cursor seeks or reads; external file immutability is not claimed.
pub struct VerifiedMappingReader<'a> {
    file: MutexGuard<'a, File>,
    remaining: u64,
}

impl VerifiedMappingReader<'_> {
    pub fn remaining(&self) -> u64 { self.remaining }

    pub fn read_chunk(&mut self, output: &mut [u8]) -> Result<usize, FnlpqReadError> {
        if self.remaining == 0 || output.is_empty() { return Ok(0); }
        let take = usize::try_from(self.remaining.min(output.len() as u64)).map_err(|_| {
            FnlpqReadError::Io {
                operation: "verified mapping chunk length",
                detail: "mapping chunk does not fit host usize".to_owned(),
            }
        })?;
        self.file.read_exact(&mut output[..take]).map_err(|error| FnlpqReadError::Io {
            operation: "read verified mapping chunk",
            detail: error.to_string(),
        })?;
        self.remaining -= take as u64;
        Ok(take)
    }
}

fn verify_section_locked(
    file: &mut (impl Read + Seek),
    section: &CheckedSection,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), FnlpqReadError> {
    read_checkpoint(checkpoint)?;
    file.seek(SeekFrom::Start(section.file_offset)).map_err(|error| FnlpqReadError::Io {
        operation: "seek section verification",
        detail: error.to_string(),
    })?;
    let mut hasher = StreamingSectionHasher::new(&section.name, section.stored_len)
        .map_err(|error| section_error(section, error.to_string()))?;
    let mut scratch = [0_u8; RANGE_READ_CHUNK_BYTES];
    let mut remaining = section.stored_len;
    while remaining != 0 {
        read_checkpoint(checkpoint)?;
        let take = usize::try_from(remaining.min(RANGE_READ_CHUNK_BYTES as u64))
            .map_err(|_| section_error(section, "section chunk does not fit host usize"))?;
        file.read_exact(&mut scratch[..take]).map_err(|error| FnlpqReadError::Io {
            operation: "verify section bytes",
            detail: error.to_string(),
        })?;
        hasher.write(&scratch[..take]).map_err(|error| section_error(section, error.to_string()))?;
        remaining -= take as u64;
    }
    read_checkpoint(checkpoint)?;
    let observed = hasher.finish().map_err(|error| section_error(section, error.to_string()))?;
    if observed != section.stored_sha256 {
        return Err(section_error(section, format!(
            "stored_sha256 mismatch expected={} actual={}",
            hex_lower(&section.stored_sha256), hex_lower(&observed)
        )));
    }
    Ok(())
}

fn read_checkpoint(
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), FnlpqReadError> {
    match checkpoint() {
        Some(cause) => Err(FnlpqReadError::Cancelled(cause)),
        None => Ok(()),
    }
}

fn read_exact_with_checkpoint(
    file: &mut impl Read,
    bytes: &mut [u8],
    operation: &'static str,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), FnlpqReadError> {
    for chunk in bytes.chunks_mut(RANGE_READ_CHUNK_BYTES) {
        read_checkpoint(checkpoint)?;
        file.read_exact(chunk).map_err(|error| FnlpqReadError::Io {
            operation,
            detail: error.to_string(),
        })?;
    }
    read_checkpoint(checkpoint)
}

/// Fixed prelude fields after their version and file-length checks succeed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedPrelude {
    /// Exact canonical-header byte length.
    pub header_len: u64,
    /// Number of directory entries.
    pub section_count: u64,
    /// Number of logical tensor declarations.
    pub tensor_count: u64,
    /// Observed and declared regular-file length.
    pub file_len: u64,
    /// SHA-256 over exactly `header_len` header bytes.
    pub header_sha256: [u8; 32],
}

/// A directory record after checked range, alignment, and digest validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedSection {
    /// Header/directory ordinal.
    pub ordinal: u64,
    /// Unique authority-bearing section name.
    pub name: String,
    /// Closed v1 kind.
    pub kind: SectionKind,
    /// Absolute stored-byte offset.
    pub file_offset: u64,
    /// Exact stored and logical byte length in v1.
    pub stored_len: u64,
    /// Required power-of-two alignment.
    pub alignment: u64,
    /// Domain-framed stored-byte digest.
    pub stored_sha256: [u8; 32],
}

/// A validated logical tensor declaration and generic byte mappings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedTensor {
    /// Sorted unique tensor name.
    pub name: String,
    /// `bf16`, `f32`, or `i8` in v1.
    pub canonical_dtype: String,
    /// Bounded logical shape.
    pub shape: Vec<u32>,
    /// Converter-provided canonical logical identity.
    pub canonical_logical_sha256: String,
    /// Exact byte length derived from the logical dtype and full shape.
    pub logical_bytes: u64,
    /// Fixed generic quantization recipe ID.
    pub quantization: String,
    /// Mapping into the generic payload section.
    pub data: CheckedMapping,
    /// Mapping into the generic scale section.
    pub scale: CheckedMapping,
    /// Mapping into the generic row-sum section.
    pub row_sum: CheckedMapping,
}

/// A validated byte mapping inside one declared section.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedMapping {
    /// Directory section ordinal.
    pub section_ordinal: u64,
    /// Offset relative to that section's stored bytes.
    pub offset: u64,
    /// Mapping byte length.
    pub len: u64,
}

/// A retained packing representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedPackingSet {
    /// Unique packing-set ID.
    pub id: String,
    /// Closed target spelling.
    pub target: String,
    /// Declared, hash-checked section references.
    pub representations: Vec<CheckedPackingRepresentation>,
}

/// A packing-set representation bound to one stored directory section.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedPackingRepresentation {
    /// Directory section ordinal.
    pub section_ordinal: u64,
    /// Exact retained stored-byte cost.
    pub byte_cost: u64,
    /// Stored-section digest also recorded in the header.
    pub sha256: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CheckedHeader {
    model_id: String,
    revision: String,
    recipe_id: String,
    source_root_sha256: String,
    logical_model_sha256: String,
    packing_set_sha256: String,
    license_bundle_sha256: String,
    sources: Vec<HeaderSource>,
    sections: Vec<HeaderSection>,
    tensors: Vec<CheckedTensor>,
    packing_sets: Vec<CheckedPackingSet>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HeaderSource {
    name: String,
    section_ordinal: u64,
    sha256: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct HeaderSection {
    name: String,
    kind: SectionKind,
}

impl FnlpqArtifact {
    /// Validate an already-owned byte buffer without borrowing untrusted ranges.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, FnlpqReadError> {
        let prelude = validate_prelude(&bytes, bytes.len() as u64)?;
        let header_end = checked_metadata_end(&prelude)?;
        let header_start = PRELUDE_BYTES;
        let header_end_usize = usize_from_u64(header_end, "prelude.metadata_end")?;
        let header_bytes = bytes
            .get(header_start..header_start + prelude.header_len as usize)
            .ok_or_else(|| FnlpqReadError::Prelude {
                field: "header_len",
                reason: "header range is outside observed file bytes".to_owned(),
            })?;
        let observed_header_sha256: [u8; 32] = Sha256::digest(header_bytes).into();
        if observed_header_sha256 != prelude.header_sha256 {
            return Err(FnlpqReadError::Header {
                field: "prelude.header_sha256".to_owned(),
                reason: format!(
                    "mismatch expected={} actual={}",
                    hex_lower(&prelude.header_sha256),
                    hex_lower(&observed_header_sha256)
                ),
            });
        }
        let header = parse_header(header_bytes, &prelude)?;
        let directory_start = header_start + prelude.header_len as usize;
        let sections =
            parse_directory(&bytes, directory_start, header_end_usize, &prelude, &header)?;
        validate_header_relationships(&bytes, &header, &sections)?;
        Ok(Self {
            bytes,
            prelude,
            header,
            sections,
        })
    }

    /// Open and validate a regular artifact file in owned-buffer mode.
    ///
    /// `FNLP_MMAP=1` is an explicit typed refusal until the project has a
    /// ratified safe mapping surface.  It is never silently ignored.
    pub fn open_owned(path: impl AsRef<Path>) -> Result<Self, FnlpqReadError> {
        if env::var_os("FNLP_MMAP").as_deref() == Some(std::ffi::OsStr::new("1")) {
            return Err(FnlpqReadError::MmapUnavailable);
        }
        let path = path.as_ref();
        let link_metadata = fs::symlink_metadata(path).map_err(|error| FnlpqReadError::Io {
            operation: "symlink_metadata",
            detail: error.to_string(),
        })?;
        if link_metadata.file_type().is_symlink() {
            return Err(FnlpqReadError::Io {
                operation: "regular-file check",
                detail: "symlink artifacts are forbidden".to_owned(),
            });
        }
        if !link_metadata.file_type().is_file() {
            return Err(FnlpqReadError::Io {
                operation: "regular-file check",
                detail: "artifact must be a regular file".to_owned(),
            });
        }
        let mut file = File::open(path).map_err(|error| FnlpqReadError::Io {
            operation: "open",
            detail: error.to_string(),
        })?;
        let observed_len = file
            .metadata()
            .map_err(|error| FnlpqReadError::Io {
                operation: "metadata",
                detail: error.to_string(),
            })?
            .len();
        let mut fixed = [0_u8; PRELUDE_BYTES];
        file.read_exact(&mut fixed)
            .map_err(|error| FnlpqReadError::Io {
                operation: "read fixed prelude",
                detail: error.to_string(),
            })?;
        let prelude = validate_prelude(&fixed, observed_len)?;
        // Read and authenticate the only bounded variable-sized object before
        // reserving the whole owned artifact buffer.
        let mut header_bytes = vec![0_u8; prelude.header_len as usize];
        file.read_exact(&mut header_bytes)
            .map_err(|error| FnlpqReadError::Io {
                operation: "read bounded header",
                detail: error.to_string(),
            })?;
        let header_sha256: [u8; 32] = Sha256::digest(&header_bytes).into();
        if header_sha256 != prelude.header_sha256 {
            return Err(FnlpqReadError::Header {
                field: "prelude.header_sha256".to_owned(),
                reason: "mismatch while preflighting bounded header".to_owned(),
            });
        }
        let _ = parse_header(&header_bytes, &prelude)?;
        let file_len = usize_from_u64(prelude.file_len, "prelude.file_len")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(file_len)
            .map_err(|error| FnlpqReadError::Io {
                operation: "reserve owned artifact buffer",
                detail: error.to_string(),
            })?;
        bytes.resize(file_len, 0);
        file.seek(SeekFrom::Start(0))
            .map_err(|error| FnlpqReadError::Io {
                operation: "rewind after header preflight",
                detail: error.to_string(),
            })?;
        file.read_exact(&mut bytes)
            .map_err(|error| FnlpqReadError::Io {
                operation: "read owned artifact buffer",
                detail: error.to_string(),
            })?;
        let final_len = file
            .metadata()
            .map_err(|error| FnlpqReadError::Io {
                operation: "post-read metadata",
                detail: error.to_string(),
            })?
            .len();
        if final_len != observed_len {
            return Err(FnlpqReadError::Io {
                operation: "regular-file length stability",
                detail: format!("changed during read: before={observed_len} after={final_len}"),
            });
        }
        Self::from_bytes(bytes)
    }

    /// Checked fixed prelude for diagnostics and receipts.
    pub fn prelude(&self) -> &CheckedPrelude {
        &self.prelude
    }

    /// Model identifier declared by the closed canonical header schema.
    pub fn model_id(&self) -> &str {
        &self.header.model_id
    }

    /// Immutable source revision declared by the closed canonical header schema.
    pub fn revision(&self) -> &str {
        &self.header.revision
    }

    /// Immutable converter recipe ID.
    pub fn recipe_id(&self) -> &str {
        &self.header.recipe_id
    }

    /// Canonical source-manifest identity supplied by the conversion receipt.
    pub fn source_root_sha256(&self) -> &str {
        &self.header.source_root_sha256
    }

    /// Packing-independent computational model identity.
    pub fn logical_model_sha256(&self) -> &str {
        &self.header.logical_model_sha256
    }

    /// Both identities over the exact checked bytes, without reserialization.
    pub fn file_digests(&self) -> FnlpqFileDigests {
        let mut hashers = ArtifactHashers::new(self.prelude.file_len);
        hashers.update(&self.bytes);
        hashers.finish()
    }

    /// Identity of the retained physical representation set.
    pub fn packing_set_sha256(&self) -> &str {
        &self.header.packing_set_sha256
    }

    /// Exact legal-bundle identity, deliberately distinct from model semantics.
    pub fn license_bundle_sha256(&self) -> &str {
        &self.header.license_bundle_sha256
    }

    /// Validated logical tensor declarations in ASCII-name order.
    pub fn tensors(&self) -> &[CheckedTensor] {
        &self.header.tensors
    }

    /// Checked binary directory entries in physical file order.
    pub fn sections(&self) -> &[CheckedSection] {
        &self.sections
    }

    /// Borrow exact stored bytes only after all format invariants have passed.
    pub fn section_bytes(&self, ordinal: u64) -> Option<&[u8]> {
        let section = self.sections.get(ordinal as usize)?;
        let start = section.file_offset as usize;
        let end = start.checked_add(section.stored_len as usize)?;
        self.bytes.get(start..end)
    }

    /// Return the declared packing set for one observed target.  No native
    /// target silently falls back to a differently-qualified representation.
    pub fn select_packing(&self, target: ArchTarget) -> Result<&CheckedPackingSet, FnlpqReadError> {
        let requested_target = target.header_name().to_owned();
        self.header
            .packing_sets
            .iter()
            .find(|set| set.target == requested_target)
            .ok_or_else(|| FnlpqReadError::MissingPackingDerivation {
                requested_target,
                available_ids: self
                    .header
                    .packing_sets
                    .iter()
                    .map(|set| set.id.clone())
                    .collect(),
            })
    }

    /// Rebuild the canonical envelope from checked records and compare its
    /// bytes at the caller's chosen gate.  No unchecked header JSON or stored
    /// range is reused in this path.
    pub fn reserialize(&self) -> Result<Vec<u8>, FnlpqReadError> {
        let sections = self
            .sections
            .iter()
            .map(|section| {
                let bytes = self.section_bytes(section.ordinal).ok_or_else(|| {
                    section_error(section, "checked section bytes became unavailable")
                })?;
                Ok(SectionPayload::new(
                    section.name.clone(),
                    section.kind,
                    bytes.to_vec(),
                    section.alignment,
                ))
            })
            .collect::<Result<Vec<_>, FnlpqReadError>>()?;
        let tensors = self
            .header
            .tensors
            .iter()
            .map(|tensor| {
                Ok(TensorInput {
                    name: tensor.name.clone(),
                    canonical_dtype: canonical_dtype(&tensor.canonical_dtype),
                    shape: tensor.shape.clone(),
                    canonical_logical_sha256: tensor.canonical_logical_sha256.clone(),
                    quantization: tensor.quantization.clone(),
                    data: mapping_range(&self.sections, &tensor.data)?,
                    scale: mapping_range(&self.sections, &tensor.scale)?,
                    row_sum: mapping_range(&self.sections, &tensor.row_sum)?,
                })
            })
            .collect::<Result<Vec<_>, FnlpqReadError>>()?;
        let packing_sets = self
            .header
            .packing_sets
            .iter()
            .map(|set| {
                let section_names = set
                    .representations
                    .iter()
                    .map(|representation| {
                        section_for(
                            &self.sections,
                            representation.section_ordinal,
                            "reserialize packing representation",
                        )
                        .map(|section| section.name.clone())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(PackingSetInput {
                    id: set.id.clone(),
                    target: arch_target(&set.target),
                    section_names,
                })
            })
            .collect::<Result<Vec<_>, FnlpqReadError>>()?;
        write(&FnlpqWriterInput {
            model_id: self.header.model_id.clone(),
            revision: self.header.revision.clone(),
            recipe_id: self.header.recipe_id.clone(),
            source_root_sha256: self.header.source_root_sha256.clone(),
            logical_model_sha256: self.header.logical_model_sha256.clone(),
            sections,
            tensors,
            packing_sets,
        })
        .map(|written| written.bytes)
        .map_err(|error| header_error("reserialize", error.to_string()))
    }
}

fn canonical_dtype(value: &str) -> CanonicalDtype {
    match value {
        "bf16" => CanonicalDtype::Bf16,
        "f32" => CanonicalDtype::F32,
        "i8" => CanonicalDtype::I8,
        _ => unreachable!("parse_tensors enforces the closed dtype set"),
    }
}

fn arch_target(value: &str) -> ArchTarget {
    match value {
        "generic" => ArchTarget::Generic,
        "aarch64-sdot" => ArchTarget::Aarch64Sdot,
        "aarch64-i8mm" => ArchTarget::Aarch64I8mm,
        "x86-vnni-256" => ArchTarget::X86Vnni256,
        "x86-vnni-512" => ArchTarget::X86Vnni512,
        "x86-avx2" => ArchTarget::X86Avx2,
        _ => unreachable!("parse_packing_sets enforces the closed target set"),
    }
}

fn mapping_range(
    sections: &[CheckedSection],
    mapping: &CheckedMapping,
) -> Result<SectionRange, FnlpqReadError> {
    let section = section_for(
        sections,
        mapping.section_ordinal,
        "reserialize tensor mapping",
    )?;
    Ok(SectionRange::new(
        section.name.clone(),
        mapping.offset,
        mapping.len,
    ))
}

fn validate_prelude(bytes: &[u8], observed_len: u64) -> Result<CheckedPrelude, FnlpqReadError> {
    if bytes.len() < PRELUDE_BYTES {
        return Err(FnlpqReadError::Prelude {
            field: "range [0,80)",
            reason: format!("truncated prelude: observed {} bytes", bytes.len()),
        });
    }
    if bytes[..8] != MAGIC {
        return Err(FnlpqReadError::Prelude {
            field: "magic",
            reason: "expected FNLPQ\\0\\0\\x01".to_owned(),
        });
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("fixed prelude range"));
    if version != FORMAT_VERSION {
        return Err(FnlpqReadError::Prelude {
            field: "format_version",
            reason: format!("expected {FORMAT_VERSION}, found {version}"),
        });
    }
    let required_flags = u32::from_le_bytes(bytes[12..16].try_into().expect("fixed prelude range"));
    if required_flags != 0 {
        return Err(FnlpqReadError::Prelude {
            field: "required_flags",
            reason: format!("unknown required flags 0x{required_flags:08x}"),
        });
    }
    let header_len = u64::from_le_bytes(bytes[16..24].try_into().expect("fixed prelude range"));
    if header_len > MAX_HEADER_BYTES {
        return Err(FnlpqReadError::Prelude {
            field: "header_len",
            reason: format!("cap={MAX_HEADER_BYTES} observed={header_len}"),
        });
    }
    let section_count = u64::from_le_bytes(bytes[24..32].try_into().expect("fixed prelude range"));
    if section_count == 0 || section_count > MAX_ENTRIES as u64 {
        return Err(FnlpqReadError::Prelude {
            field: "section_count",
            reason: format!("must be 1..={MAX_ENTRIES}, found {section_count}"),
        });
    }
    let tensor_count = u64::from_le_bytes(bytes[32..40].try_into().expect("fixed prelude range"));
    if tensor_count == 0 || tensor_count > MAX_ENTRIES as u64 {
        return Err(FnlpqReadError::Prelude {
            field: "tensor_count",
            reason: format!("must be 1..={MAX_ENTRIES}, found {tensor_count}"),
        });
    }
    let file_len = u64::from_le_bytes(bytes[40..48].try_into().expect("fixed prelude range"));
    if file_len > MAX_FILE_BYTES {
        return Err(FnlpqReadError::Prelude {
            field: "file_len",
            reason: format!("cap={MAX_FILE_BYTES} observed={file_len}"),
        });
    }
    if file_len != observed_len {
        return Err(FnlpqReadError::Prelude {
            field: "file_len",
            reason: format!("expected={file_len} observed={observed_len}"),
        });
    }
    let mut header_sha256 = [0_u8; 32];
    header_sha256.copy_from_slice(&bytes[48..80]);
    let checked = CheckedPrelude {
        header_len,
        section_count,
        tensor_count,
        file_len,
        header_sha256,
    };
    let metadata_end = checked_metadata_end(&checked)?;
    if metadata_end > file_len {
        return Err(FnlpqReadError::Prelude {
            field: "header_len/section_count",
            reason: format!("metadata end {metadata_end} exceeds file_len {file_len}"),
        });
    }
    Ok(checked)
}

fn checked_metadata_end(prelude: &CheckedPrelude) -> Result<u64, FnlpqReadError> {
    let directory_len = prelude
        .section_count
        .checked_mul(SECTION_DIRECTORY_ENTRY_BYTES as u64)
        .ok_or_else(|| FnlpqReadError::Prelude {
            field: "section_count",
            reason: "directory byte-count overflow".to_owned(),
        })?;
    (PRELUDE_BYTES as u64)
        .checked_add(prelude.header_len)
        .and_then(|value| value.checked_add(directory_len))
        .ok_or_else(|| FnlpqReadError::Prelude {
            field: "header_len/section_count",
            reason: "metadata end overflow".to_owned(),
        })
}

fn parse_header(bytes: &[u8], prelude: &CheckedPrelude) -> Result<CheckedHeader, FnlpqReadError> {
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        return Err(header_error("bytes", "UTF-8 BOM is forbidden"));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|error| header_error("bytes", format!("invalid UTF-8: {error}")))?;
    let limits = ParseLimits {
        max_depth: 64,
        max_string_bytes: MAX_HEADER_BYTES as usize,
    };
    let canonical = canonjson::canonicalize_str(text, limits)
        .map_err(|error| header_error("canonical_json", error.to_string()))?;
    if canonical != bytes {
        return Err(header_error(
            "canonical_json",
            "header is not the exact pinned canonical byte form",
        ));
    }
    let value = canonjson::parse_str_with_limits(text, limits)
        .map_err(|error| header_error("canonical_json", error.to_string()))?;
    let root = exact_object(
        &value,
        "$",
        &[
            "header_schema",
            "license_bundle_sha256",
            "limits_profile",
            "logical_model_sha256",
            "materialized_sources",
            "model",
            "packing_set_sha256",
            "packing_sets",
            "recipe_id",
            "sections",
            "source_root_sha256",
            "tensors",
        ],
    )?;
    exact_string(root, "header_schema", "$")
        .and_then(|value| ensure_exact(value, "fnlpq-header-v1", "header_schema"))?;
    exact_string(root, "limits_profile", "$")
        .and_then(|value| ensure_exact(value, "fnlpq-limits-v1", "limits_profile"))?;
    let model = exact_object(
        value_at(root, "model", "$")?,
        "$/model",
        &["model_id", "revision"],
    )?;
    let model_id = authority(
        exact_string(model, "model_id", "$/model")?,
        "model.model_id",
    )?;
    let revision = lowercase_hex(
        exact_string(model, "revision", "$/model")?,
        40,
        "model.revision",
    )?;
    let recipe_id = authority(exact_string(root, "recipe_id", "$")?, "recipe_id")?;
    let source_root_sha256 = lowercase_hex(
        exact_string(root, "source_root_sha256", "$")?,
        64,
        "source_root_sha256",
    )?;
    let logical_model_sha256 = lowercase_hex(
        exact_string(root, "logical_model_sha256", "$")?,
        64,
        "logical_model_sha256",
    )?;
    let packing_set_sha256 = lowercase_hex(
        exact_string(root, "packing_set_sha256", "$")?,
        64,
        "packing_set_sha256",
    )?;
    let license_bundle_sha256 = lowercase_hex(
        exact_string(root, "license_bundle_sha256", "$")?,
        64,
        "license_bundle_sha256",
    )?;
    let sections = parse_header_sections(value_at(root, "sections", "$")?)?;
    if sections.len() != prelude.section_count as usize {
        return Err(header_error(
            "sections",
            format!(
                "length {} differs from prelude.section_count {}",
                sections.len(),
                prelude.section_count
            ),
        ));
    }
    let tensors = parse_tensors(value_at(root, "tensors", "$")?)?;
    if tensors.len() != prelude.tensor_count as usize {
        return Err(header_error(
            "tensors",
            format!(
                "length {} differs from prelude.tensor_count {}",
                tensors.len(),
                prelude.tensor_count
            ),
        ));
    }
    let sources = parse_sources(value_at(root, "materialized_sources", "$")?)?;
    let packing_sets = parse_packing_sets(value_at(root, "packing_sets", "$")?)?;
    Ok(CheckedHeader {
        model_id,
        revision,
        recipe_id,
        source_root_sha256,
        logical_model_sha256,
        packing_set_sha256,
        license_bundle_sha256,
        sources,
        sections,
        tensors,
        packing_sets,
    })
}

fn parse_header_sections(value: &Value) -> Result<Vec<HeaderSection>, FnlpqReadError> {
    let array = array_at(value, "sections")?;
    if array.is_empty() || array.len() > MAX_ENTRIES {
        return Err(header_error(
            "sections",
            format!("length must be 1..={MAX_ENTRIES}"),
        ));
    }
    let mut names = BTreeSet::new();
    let mut kinds = BTreeMap::new();
    let mut output = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let path = format!("sections/{index}");
        let object = exact_object(item, &path, &["kind", "name", "ordinal", "required"])?;
        let ordinal = exact_u64(object, "ordinal", &path)?;
        if ordinal != index as u64 {
            return Err(header_error(
                format!("{path}/ordinal"),
                format!("must be contiguous ordinal {index}"),
            ));
        }
        let name = authority(exact_string(object, "name", &path)?, "section.name")?;
        if !names.insert(name.clone()) {
            return Err(header_error(
                format!("{path}/name"),
                "duplicate section name",
            ));
        }
        let kind = section_kind_name(exact_string(object, "kind", &path)?, &path)?;
        *kinds.entry(kind).or_insert(0_usize) += 1;
        let required = exact_bool(object, "required", &path)?;
        if required != required_singleton(kind) {
            return Err(header_error(
                format!("{path}/required"),
                "must match v1 section-kind cardinality",
            ));
        }
        output.push(HeaderSection { name, kind });
    }
    for kind in REQUIRED_KINDS {
        if kinds.get(&kind).copied() != Some(1) {
            return Err(header_error(
                "sections",
                format!(
                    "required section kind {} must occur exactly once",
                    kind.header_name()
                ),
            ));
        }
    }
    Ok(output)
}

fn parse_sources(value: &Value) -> Result<Vec<HeaderSource>, FnlpqReadError> {
    const EXPECTED: [&str; 4] = [
        "model_config",
        "tokenizer_model",
        "tokenizer_config",
        "chat_template",
    ];
    let array = array_at(value, "materialized_sources")?;
    if array.len() != EXPECTED.len() {
        return Err(header_error(
            "materialized_sources",
            "must contain exactly four materialized source entries",
        ));
    }
    let mut output = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let path = format!("materialized_sources/{index}");
        let object = exact_object(item, &path, &["name", "section_ordinal", "sha256"])?;
        let name = authority(
            exact_string(object, "name", &path)?,
            "materialized_source.name",
        )?;
        if name != EXPECTED[index] {
            return Err(header_error(
                format!("{path}/name"),
                format!("expected {}", EXPECTED[index]),
            ));
        }
        output.push(HeaderSource {
            name,
            section_ordinal: exact_u64(object, "section_ordinal", &path)?,
            sha256: lowercase_hex(exact_string(object, "sha256", &path)?, 64, "source.sha256")?,
        });
    }
    Ok(output)
}

fn parse_tensors(value: &Value) -> Result<Vec<CheckedTensor>, FnlpqReadError> {
    let array = array_at(value, "tensors")?;
    if array.is_empty() || array.len() > MAX_ENTRIES {
        return Err(header_error(
            "tensors",
            format!("length must be 1..={MAX_ENTRIES}"),
        ));
    }
    let mut previous = None::<String>;
    let mut output = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let path = format!("tensors/{index}");
        let object = exact_object(
            item,
            &path,
            &[
                "canonical_dtype",
                "canonical_logical_sha256",
                "generic",
                "logical_bytes",
                "name",
                "shape",
            ],
        )?;
        let name = authority(exact_string(object, "name", &path)?, "tensor.name")?;
        if previous
            .as_ref()
            .is_some_and(|previous| previous.as_bytes() >= name.as_bytes())
        {
            return Err(header_error(
                format!("{path}/name"),
                "tensor names must be strictly increasing ASCII order",
            ));
        }
        previous = Some(name.clone());
        let canonical_dtype = exact_string(object, "canonical_dtype", &path)?.to_owned();
        if !matches!(canonical_dtype.as_str(), "bf16" | "f32" | "i8") {
            return Err(header_error(
                format!("{path}/canonical_dtype"),
                "unknown v1 dtype",
            ));
        }
        let shape_values = array_at(value_at(object, "shape", &path)?, &format!("{path}/shape"))?;
        if shape_values.is_empty() || shape_values.len() > 8 {
            return Err(header_error(format!("{path}/shape"), "rank must be 1..=8"));
        }
        let mut element_count = 1_u64;
        let mut shape = Vec::with_capacity(shape_values.len());
        for (dimension_index, dimension) in shape_values.iter().enumerate() {
            let number = dimension.as_u64().ok_or_else(|| {
                header_error(
                    format!("{path}/shape/{dimension_index}"),
                    "must be an unsigned integer",
                )
            })?;
            if number == 0 || number > u32::MAX as u64 {
                return Err(header_error(
                    format!("{path}/shape/{dimension_index}"),
                    "must be 1..=4294967295",
                ));
            }
            element_count = element_count.checked_mul(number).ok_or_else(|| {
                header_error(format!("{path}/shape"), "element product overflows u64")
            })?;
            shape.push(number as u32);
        }
        let generic = exact_object(
            value_at(object, "generic", &path)?,
            &format!("{path}/generic"),
            &["data", "quantization", "row_sum", "scale"],
        )?;
        let quantization = authority(
            exact_string(generic, "quantization", &format!("{path}/generic"))?,
            "tensor.generic.quantization",
        )?;
        let logical_bytes = exact_u64(object, "logical_bytes", &path)?;
        let expected_logical_bytes = element_count
            .checked_mul(self::canonical_dtype(&canonical_dtype).logical_bytes_per_element())
            .ok_or_else(|| {
                header_error(
                    format!("{path}/logical_bytes"),
                    "logical byte length overflows u64",
                )
            })?;
        if logical_bytes != expected_logical_bytes {
            let storage_stage = if canonical_dtype == "bf16" && quantization == BF16_VERBATIM_V1 {
                "bf16-verbatim-v1 "
            } else {
                ""
            };
            return Err(header_error(
                format!("{path}/logical_bytes"),
                format!(
                    "{storage_stage}requires logical_bytes={expected_logical_bytes} for dtype {canonical_dtype} and shape {shape:?}, observed {logical_bytes}"
                ),
            ));
        }
        let data = parse_mapping(
            value_at(generic, "data", &format!("{path}/generic"))?,
            &path,
            "data",
        )?;
        if canonical_dtype == "bf16" && quantization == BF16_VERBATIM_V1 {
            let expected_data_len = element_count.checked_mul(2).ok_or_else(|| {
                header_error(
                    format!("{path}/shape"),
                    "bf16-verbatim byte length overflows u64",
                )
            })?;
            if data.len != expected_data_len {
                return Err(header_error(
                    format!("{path}/generic/data/length"),
                    format!(
                        "bf16-verbatim-v1 requires {expected_data_len} bytes for shape {shape:?}, observed {}",
                        data.len
                    ),
                ));
            }
        }
        output.push(CheckedTensor {
            name,
            canonical_dtype,
            shape,
            canonical_logical_sha256: lowercase_hex(
                exact_string(object, "canonical_logical_sha256", &path)?,
                64,
                "tensor.canonical_logical_sha256",
            )?,
            logical_bytes,
            quantization,
            data,
            scale: parse_mapping(
                value_at(generic, "scale", &format!("{path}/generic"))?,
                &path,
                "scale",
            )?,
            row_sum: parse_mapping(
                value_at(generic, "row_sum", &format!("{path}/generic"))?,
                &path,
                "row_sum",
            )?,
        });
    }
    Ok(output)
}

fn parse_mapping(
    value: &Value,
    tensor_path: &str,
    mapping_name: &str,
) -> Result<CheckedMapping, FnlpqReadError> {
    let path = format!("{tensor_path}/generic/{mapping_name}");
    let object = exact_object(value, &path, &["length", "offset", "section_ordinal"])?;
    Ok(CheckedMapping {
        len: exact_u64(object, "length", &path)?,
        offset: exact_u64(object, "offset", &path)?,
        section_ordinal: exact_u64(object, "section_ordinal", &path)?,
    })
}

fn parse_packing_sets(value: &Value) -> Result<Vec<CheckedPackingSet>, FnlpqReadError> {
    let array = array_at(value, "packing_sets")?;
    if array.is_empty() || array.len() > 16 {
        return Err(header_error("packing_sets", "length must be 1..=16"));
    }
    let mut previous = None::<String>;
    let mut output = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let path = format!("packing_sets/{index}");
        let object = exact_object(item, &path, &["id", "representations", "target"])?;
        let id = authority(exact_string(object, "id", &path)?, "packing_set.id")?;
        if previous
            .as_ref()
            .is_some_and(|previous| previous.as_bytes() >= id.as_bytes())
        {
            return Err(header_error(
                format!("{path}/id"),
                "IDs must be strictly sorted",
            ));
        }
        previous = Some(id.clone());
        let target = exact_string(object, "target", &path)?.to_owned();
        if !is_known_target(&target) {
            return Err(header_error(format!("{path}/target"), "unknown v1 target"));
        }
        let representation_values = array_at(
            value_at(object, "representations", &path)?,
            &format!("{path}/representations"),
        )?;
        if representation_values.is_empty() || representation_values.len() > 16 {
            return Err(header_error(
                format!("{path}/representations"),
                "length must be 1..=16",
            ));
        }
        let mut representations = Vec::with_capacity(representation_values.len());
        for (representation_index, representation) in representation_values.iter().enumerate() {
            let representation_path = format!("{path}/representations/{representation_index}");
            let representation = exact_object(
                representation,
                &representation_path,
                &["byte_cost", "section_ordinal", "sha256"],
            )?;
            representations.push(CheckedPackingRepresentation {
                byte_cost: exact_u64(representation, "byte_cost", &representation_path)?,
                section_ordinal: exact_u64(
                    representation,
                    "section_ordinal",
                    &representation_path,
                )?,
                sha256: lowercase_hex(
                    exact_string(representation, "sha256", &representation_path)?,
                    64,
                    "packing_representation.sha256",
                )?,
            });
        }
        output.push(CheckedPackingSet {
            id,
            target,
            representations,
        });
    }
    Ok(output)
}

fn parse_directory(
    bytes: &[u8],
    directory_start: usize,
    directory_end: usize,
    prelude: &CheckedPrelude,
    header: &CheckedHeader,
) -> Result<Vec<CheckedSection>, FnlpqReadError> {
    let mut output = Vec::with_capacity(prelude.section_count as usize);
    let mut previous_end = directory_end as u64;
    for ordinal in 0..prelude.section_count as usize {
        let start = directory_start
            .checked_add(
                ordinal
                    .checked_mul(SECTION_DIRECTORY_ENTRY_BYTES)
                    .ok_or_else(|| {
                        directory_error(ordinal, "range", "directory offset overflow")
                    })?,
            )
            .ok_or_else(|| directory_error(ordinal, "range", "directory offset overflow"))?;
        let entry = bytes
            .get(start..start + SECTION_DIRECTORY_ENTRY_BYTES)
            .ok_or_else(|| directory_error(ordinal, "range", "truncated directory entry"))?;
        let kind = section_kind_code(
            u32::from_le_bytes(entry[..4].try_into().expect("fixed entry")),
            ordinal,
        )?;
        let flags = u32::from_le_bytes(entry[4..8].try_into().expect("fixed entry"));
        if flags != 0 {
            return Err(directory_error(ordinal, "flags", "unknown required flags"));
        }
        let name_index = u64::from_le_bytes(entry[8..16].try_into().expect("fixed entry"));
        if name_index != ordinal as u64 {
            return Err(directory_error(
                ordinal,
                "name_index",
                "must equal header section ordinal",
            ));
        }
        let file_offset = u64::from_le_bytes(entry[16..24].try_into().expect("fixed entry"));
        let stored_len = u64::from_le_bytes(entry[24..32].try_into().expect("fixed entry"));
        let logical_len = u64::from_le_bytes(entry[32..40].try_into().expect("fixed entry"));
        if logical_len != stored_len {
            return Err(directory_error(
                ordinal,
                "logical_len",
                "compression is not supported in v1",
            ));
        }
        if stored_len > section_cap(kind) {
            return Err(directory_error(
                ordinal,
                "stored_len",
                "section length exceeds its v1 cap",
            ));
        }
        let alignment = u64::from_le_bytes(entry[40..48].try_into().expect("fixed entry"));
        if !valid_alignment(alignment) {
            return Err(directory_error(
                ordinal,
                "alignment",
                "must be a power of two in 1..=4096",
            ));
        }
        if file_offset % alignment != 0 {
            return Err(directory_error(
                ordinal,
                "file_offset",
                "does not meet declared alignment",
            ));
        }
        let expected_offset = align_up(previous_end, alignment)
            .map_err(|reason| directory_error(ordinal, "file_offset", reason))?;
        if file_offset != expected_offset {
            return Err(directory_error(
                ordinal,
                "file_offset",
                format!("expected minimum aligned offset {expected_offset}, found {file_offset}"),
            ));
        }
        let file_end = file_offset
            .checked_add(stored_len)
            .ok_or_else(|| directory_error(ordinal, "file_offset/stored_len", "range overflow"))?;
        if file_end > prelude.file_len {
            return Err(directory_error(
                ordinal,
                "file_offset/stored_len",
                "range exceeds prelude.file_len",
            ));
        }
        let gap_start = usize_from_u64(previous_end, "directory gap start")?;
        let gap_end = usize_from_u64(file_offset, "directory gap end")?;
        if !bytes
            .get(gap_start..gap_end)
            .ok_or_else(|| directory_error(ordinal, "gap", "gap outside file"))?
            .iter()
            .all(|byte| *byte == 0)
        {
            return Err(directory_error(
                ordinal,
                "gap",
                format!("nonzero alignment gap [{previous_end},{file_offset})"),
            ));
        }
        let payload_start = usize_from_u64(file_offset, "section file_offset")?;
        let payload_end = usize_from_u64(file_end, "section file_end")?;
        let payload = bytes
            .get(payload_start..payload_end)
            .ok_or_else(|| directory_error(ordinal, "range", "payload outside file"))?;
        let mut stored_sha256 = [0_u8; 32];
        stored_sha256.copy_from_slice(&entry[48..80]);
        let header_section = header.sections.get(ordinal).ok_or_else(|| {
            directory_error(ordinal, "name_index", "header section ordinal missing")
        })?;
        if header_section.kind != kind {
            return Err(directory_error(
                ordinal,
                "kind",
                format!(
                    "disagrees with header kind {}",
                    header_section.kind.header_name()
                ),
            ));
        }
        let observed_sha256 = framed_sha256(
            digest_domain::SECTION,
            &[header_section.name.as_bytes(), payload],
        )
        .map_err(|error| directory_error(ordinal, "stored_sha256", error.to_string()))?;
        if observed_sha256 != stored_sha256 {
            return Err(directory_error(
                ordinal,
                "stored_sha256",
                format!(
                    "mismatch expected={} actual={}",
                    hex_lower(&stored_sha256),
                    hex_lower(&observed_sha256)
                ),
            ));
        }
        output.push(CheckedSection {
            ordinal: ordinal as u64,
            name: header_section.name.clone(),
            kind,
            file_offset,
            stored_len,
            alignment,
            stored_sha256,
        });
        previous_end = file_end;
    }
    if previous_end != prelude.file_len {
        return Err(FnlpqReadError::Directory {
            ordinal: prelude.section_count as usize - 1,
            field: "trailing_padding",
            reason: format!(
                "section end {previous_end} differs from file_len {}",
                prelude.file_len
            ),
        });
    }
    Ok(output)
}

fn parse_directory_metadata(
    directory: &[u8],
    metadata_end: u64,
    prelude: &CheckedPrelude,
    header: &CheckedHeader,
) -> Result<Vec<CheckedSection>, FnlpqReadError> {
    let expected_len = prelude.section_count
        .checked_mul(SECTION_DIRECTORY_ENTRY_BYTES as u64)
        .ok_or_else(|| header_error("section_count", "directory length overflow"))?;
    if directory.len() as u64 != expected_len {
        return Err(header_error("directory", "bounded directory length mismatch"));
    }
    let mut output = Vec::with_capacity(prelude.section_count as usize);
    let mut previous_end = metadata_end;
    for (ordinal, entry) in directory.chunks_exact(SECTION_DIRECTORY_ENTRY_BYTES).enumerate() {
        let kind = section_kind_code(u32::from_le_bytes(entry[..4].try_into().expect("fixed entry")), ordinal)?;
        let flags = u32::from_le_bytes(entry[4..8].try_into().expect("fixed entry"));
        if flags != 0 { return Err(directory_error(ordinal, "flags", "unknown required flags")); }
        let name_index = u64::from_le_bytes(entry[8..16].try_into().expect("fixed entry"));
        if name_index != ordinal as u64 { return Err(directory_error(ordinal, "name_index", "must equal header section ordinal")); }
        let file_offset = u64::from_le_bytes(entry[16..24].try_into().expect("fixed entry"));
        let stored_len = u64::from_le_bytes(entry[24..32].try_into().expect("fixed entry"));
        let logical_len = u64::from_le_bytes(entry[32..40].try_into().expect("fixed entry"));
        if logical_len != stored_len { return Err(directory_error(ordinal, "logical_len", "compression is not supported in v1")); }
        if stored_len > section_cap(kind) { return Err(directory_error(ordinal, "stored_len", "section length exceeds its v1 cap")); }
        let alignment = u64::from_le_bytes(entry[40..48].try_into().expect("fixed entry"));
        if !valid_alignment(alignment) { return Err(directory_error(ordinal, "alignment", "must be a power of two in 1..=4096")); }
        let expected_offset = align_up(previous_end, alignment).map_err(|reason| directory_error(ordinal, "file_offset", reason))?;
        if file_offset != expected_offset { return Err(directory_error(ordinal, "file_offset", format!("expected minimum aligned offset {expected_offset}, found {file_offset}"))); }
        let file_end = file_offset.checked_add(stored_len).ok_or_else(|| directory_error(ordinal, "file_offset/stored_len", "range overflow"))?;
        if file_end > prelude.file_len { return Err(directory_error(ordinal, "file_offset/stored_len", "range exceeds prelude.file_len")); }
        let header_section = header.sections.get(ordinal).ok_or_else(|| directory_error(ordinal, "name_index", "header section ordinal missing"))?;
        if header_section.kind != kind { return Err(directory_error(ordinal, "kind", format!("disagrees with header kind {}", header_section.kind.header_name()))); }
        let mut stored_sha256 = [0_u8; 32];
        stored_sha256.copy_from_slice(&entry[48..80]);
        output.push(CheckedSection {
            ordinal: ordinal as u64, name: header_section.name.clone(), kind,
            file_offset, stored_len, alignment, stored_sha256,
        });
        previous_end = file_end;
    }
    if previous_end != prelude.file_len {
        return Err(directory_error(prelude.section_count as usize - 1, "trailing_padding",
            format!("section end {previous_end} differs from file_len {}", prelude.file_len)));
    }
    Ok(output)
}

fn validate_zero_alignment_gaps(
    file: &mut File,
    metadata_end: u64,
    sections: &[CheckedSection],
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), FnlpqReadError> {
    let mut previous_end = metadata_end;
    let mut scratch = [0_u8; MAX_ALIGNMENT as usize];
    for section in sections {
        read_checkpoint(checkpoint)?;
        let gap = section.file_offset.checked_sub(previous_end)
            .ok_or_else(|| section_error(section, "section begins before previous range ends"))?;
        if gap > MAX_ALIGNMENT {
            return Err(section_error(section, "alignment gap exceeds maximum alignment"));
        }
        if gap != 0 {
            file.seek(SeekFrom::Start(previous_end)).map_err(|error| FnlpqReadError::Io {
                operation: "seek alignment gap", detail: error.to_string(),
            })?;
            let count = usize_from_u64(gap, "alignment gap")?;
            read_exact_with_checkpoint(file, &mut scratch[..count], "read alignment gap", checkpoint)?;
            if scratch[..count].iter().any(|&byte| byte != 0) {
                return Err(section_error(section, format!("nonzero alignment gap [{previous_end},{})", section.file_offset)));
            }
        }
        previous_end = section.file_offset + section.stored_len;
    }
    Ok(())
}

fn validate_header_relationships_metadata(
    header: &CheckedHeader,
    sections: &[CheckedSection],
) -> Result<(), FnlpqReadError> {
    for source in &header.sources {
        let section = section_for(sections, source.section_ordinal, "materialized source")?;
        let expected_kind = match source.name.as_str() {
            "model_config" => SectionKind::ModelConfig,
            "tokenizer_model" => SectionKind::TokenizerModel,
            "tokenizer_config" => SectionKind::TokenizerConfig,
            "chat_template" => SectionKind::ChatTemplate,
            _ => unreachable!("parse_sources validates the closed source name set"),
        };
        if section.kind != expected_kind || source.sha256 != hex_lower(&section.stored_sha256) {
            return Err(section_error(section, format!("materialized source {} disagrees with directory", source.name)));
        }
    }
    let mut ranges: BTreeMap<u64, Vec<(&str, u64, u64)>> = BTreeMap::new();
    for tensor in &header.tensors {
        for (mapping_name, mapping, expected_kind) in [
            ("data", &tensor.data, SectionKind::GenericTensorPayload),
            ("scale", &tensor.scale, SectionKind::GenericTensorScales),
            ("row_sum", &tensor.row_sum, SectionKind::GenericTensorRowSums),
        ] {
            let section = section_for(sections, mapping.section_ordinal, mapping_name)?;
            if section.kind != expected_kind {
                return Err(section_error(section, format!("tensor {} {mapping_name} mapping targets wrong section kind", tensor.name)));
            }
            let end = mapping.offset.checked_add(mapping.len)
                .ok_or_else(|| section_error(section, format!("tensor {} {mapping_name} range overflow", tensor.name)))?;
            if end > section.stored_len {
                return Err(section_error(section, format!("tensor {} {mapping_name} range exceeds section length {}", tensor.name, section.stored_len)));
            }
            if mapping.len != 0 { ranges.entry(mapping.section_ordinal).or_default().push((tensor.name.as_str(), mapping.offset, end)); }
        }
        validate_generic_sidecar_cardinality(&tensor.name, tensor.scale.len, tensor.row_sum.len)
            .map_err(|error| header_error(format!("{}/generic", tensor.name), error.to_string()))?;
    }
    for (ordinal, mut claimed) in ranges {
        claimed.sort_by_key(|(_, start, _)| *start);
        for pair in claimed.windows(2) {
            if pair[0].2 > pair[1].1 {
                let section = section_for(sections, ordinal, "tensor overlap")?;
                return Err(section_error(section, format!("tensor mappings overlap: {} and {}", pair[0].0, pair[1].0)));
            }
        }
    }
    validate_packing_sets(header, sections)?;
    validate_nanbeige42_census(header)
}

fn validate_header_relationships(
    bytes: &[u8],
    header: &CheckedHeader,
    sections: &[CheckedSection],
) -> Result<(), FnlpqReadError> {
    for source in &header.sources {
        let section = section_for(sections, source.section_ordinal, "materialized source")?;
        let expected_kind = match source.name.as_str() {
            "model_config" => SectionKind::ModelConfig,
            "tokenizer_model" => SectionKind::TokenizerModel,
            "tokenizer_config" => SectionKind::TokenizerConfig,
            "chat_template" => SectionKind::ChatTemplate,
            _ => unreachable!("parse_sources validates the closed source name set"),
        };
        if section.kind != expected_kind {
            return Err(section_error(
                section,
                format!("materialized source {} points to wrong kind", source.name),
            ));
        }
        if source.sha256 != hex_lower(&section.stored_sha256) {
            return Err(section_error(
                section,
                format!(
                    "materialized source {} digest differs from directory",
                    source.name
                ),
            ));
        }
    }
    let mut ranges: BTreeMap<u64, Vec<(&str, u64, u64)>> = BTreeMap::new();
    for tensor in &header.tensors {
        let mappings = [
            ("data", &tensor.data, SectionKind::GenericTensorPayload),
            ("scale", &tensor.scale, SectionKind::GenericTensorScales),
            (
                "row_sum",
                &tensor.row_sum,
                SectionKind::GenericTensorRowSums,
            ),
        ];
        for (mapping_name, mapping, expected_kind) in mappings {
            let section = section_for(sections, mapping.section_ordinal, mapping_name)?;
            if section.kind != expected_kind {
                return Err(section_error(
                    section,
                    format!(
                        "tensor {} {mapping_name} mapping targets wrong section kind",
                        tensor.name
                    ),
                ));
            }
            let end = mapping.offset.checked_add(mapping.len).ok_or_else(|| {
                section_error(
                    section,
                    format!("tensor {} {mapping_name} range overflow", tensor.name),
                )
            })?;
            if end > section.stored_len {
                return Err(section_error(
                    section,
                    format!(
                        "tensor {} {mapping_name} range [{}, {end}) exceeds section length {}",
                        tensor.name, mapping.offset, section.stored_len
                    ),
                ));
            }
            if mapping.len > 0 {
                ranges.entry(mapping.section_ordinal).or_default().push((
                    tensor.name.as_str(),
                    mapping.offset,
                    end,
                ));
            }
            if mapping_name == "scale" {
                validate_scale_range(bytes, section, mapping, &tensor.name)?;
            }
        }
        validate_generic_sidecar_cardinality(&tensor.name, tensor.scale.len, tensor.row_sum.len)
            .map_err(|error| header_error(format!("{}/generic", tensor.name), error.to_string()))?;
    }
    for (ordinal, mut claimed) in ranges {
        claimed.sort_by_key(|(_, start, _)| *start);
        for pair in claimed.windows(2) {
            if pair[0].2 > pair[1].1 {
                let section = section_for(sections, ordinal, "tensor overlap")?;
                return Err(section_error(
                    section,
                    format!(
                        "tensor mappings overlap: {} [{}, {}) and {} [{}, {})",
                        pair[0].0, pair[0].1, pair[0].2, pair[1].0, pair[1].1, pair[1].2
                    ),
                ));
            }
        }
    }
    validate_packing_sets(header, sections)?;
    validate_nanbeige42_census(header)?;
    validate_header_identities(bytes, header, sections)
}

fn validate_nanbeige42_census(header: &CheckedHeader) -> Result<(), FnlpqReadError> {
    if header.model_id != "Nanbeige4.2-3B" {
        return Ok(());
    }
    let expected = expected_nanbeige42_census();
    let expected_by_name: BTreeMap<_, _> = expected
        .iter()
        .map(|entry| (entry.name.as_str(), entry))
        .collect();
    let actual_by_name: BTreeMap<_, _> = header
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    for expected in &expected {
        let Some(actual) = actual_by_name.get(expected.name.as_str()) else {
            return Err(FnlpqReadError::Census {
                tensor: expected.name.clone(),
                reason: "missing expected tensor".to_owned(),
            });
        };
        let expected_shape = expected
            .shape
            .iter()
            .map(|dimension| u32::try_from(*dimension))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| FnlpqReadError::Census {
                tensor: expected.name.clone(),
                reason: "frozen expected shape exceeds v1 u32 dimension cap".to_owned(),
            })?;
        if actual.canonical_dtype != "bf16" || actual.shape != expected_shape {
            return Err(FnlpqReadError::Census {
                tensor: expected.name.clone(),
                reason: format!(
                    "expected dtype=bf16 shape={expected_shape:?}, observed dtype={} shape={:?}",
                    actual.canonical_dtype, actual.shape
                ),
            });
        }
    }
    if let Some(extra) = header
        .tensors
        .iter()
        .find(|tensor| !expected_by_name.contains_key(tensor.name.as_str()))
    {
        return Err(FnlpqReadError::Census {
            tensor: extra.name.clone(),
            reason: "unexpected tensor absent from the frozen 201-name census".to_owned(),
        });
    }
    Ok(())
}

fn validate_scale_range(
    bytes: &[u8],
    section: &CheckedSection,
    mapping: &CheckedMapping,
    tensor_name: &str,
) -> Result<(), FnlpqReadError> {
    let start = section
        .file_offset
        .checked_add(mapping.offset)
        .ok_or_else(|| section_error(section, "scale absolute offset overflow"))?;
    let end = start
        .checked_add(mapping.len)
        .ok_or_else(|| section_error(section, "scale absolute end overflow"))?;
    let values = bytes
        .get(usize_from_u64(start, "scale start")?..usize_from_u64(end, "scale end")?)
        .ok_or_else(|| section_error(section, "scale range outside owned bytes"))?;
    validate_f32_scale_bytes(values).map_err(|error| {
        section_error(
            section,
            format!("tensor {tensor_name} scale encoding: {error}"),
        )
    })
}

fn validate_packing_sets(
    header: &CheckedHeader,
    sections: &[CheckedSection],
) -> Result<(), FnlpqReadError> {
    let generic = header
        .packing_sets
        .iter()
        .find(|set| set.id == "generic")
        .ok_or_else(|| header_error("packing_sets", "mandatory generic packing set is absent"))?;
    if generic.target != "generic" {
        return Err(header_error(
            "packing_sets/generic/target",
            "must be generic",
        ));
    }
    let mut native_seen = BTreeSet::new();
    for set in &header.packing_sets {
        let mut seen = BTreeSet::new();
        for representation in &set.representations {
            if !seen.insert(representation.section_ordinal) {
                return Err(header_error(
                    format!("packing_sets/{}/representations", set.id),
                    "duplicate section ordinal",
                ));
            }
            let section = section_for(
                sections,
                representation.section_ordinal,
                "packing representation",
            )?;
            if representation.byte_cost != section.stored_len {
                return Err(section_error(
                    section,
                    "packing byte_cost differs from stored_len",
                ));
            }
            if representation.sha256 != hex_lower(&section.stored_sha256) {
                return Err(section_error(
                    section,
                    "packing digest differs from directory digest",
                ));
            }
            if set.id == "generic" {
                if !matches!(
                    section.kind,
                    SectionKind::GenericTensorPayload
                        | SectionKind::GenericTensorScales
                        | SectionKind::GenericTensorRowSums
                ) {
                    return Err(section_error(
                        section,
                        "generic set references a non-generic section",
                    ));
                }
            } else if section.kind != SectionKind::NativePackingPayload {
                return Err(section_error(
                    section,
                    "native set references a non-native section",
                ));
            } else if !native_seen.insert(section.ordinal) {
                return Err(section_error(
                    section,
                    "native payload must occur in exactly one packing representation",
                ));
            }
        }
    }
    let generic_kinds: BTreeSet<_> = generic
        .representations
        .iter()
        .map(|representation| {
            section_for(
                sections,
                representation.section_ordinal,
                "generic representation",
            )
            .map(|section| section.kind)
        })
        .collect::<Result<_, _>>()?;
    let expected: BTreeSet<_> = [
        SectionKind::GenericTensorPayload,
        SectionKind::GenericTensorScales,
        SectionKind::GenericTensorRowSums,
    ]
    .into_iter()
    .collect();
    if generic_kinds != expected {
        return Err(header_error(
            "packing_sets/generic/representations",
            "must bind exactly generic payload, scales, and row sums",
        ));
    }
    for section in sections
        .iter()
        .filter(|section| section.kind == SectionKind::NativePackingPayload)
    {
        if !native_seen.contains(&section.ordinal) {
            return Err(section_error(
                section,
                "native payload is not declared by a packing set",
            ));
        }
    }
    Ok(())
}

fn validate_header_identities(
    bytes: &[u8],
    header: &CheckedHeader,
    sections: &[CheckedSection],
) -> Result<(), FnlpqReadError> {
    let license = sections
        .iter()
        .find(|section| section.kind == SectionKind::LicenseBundle)
        .expect("required singleton kind was checked before identity validation");
    let license_bytes = stored_bytes(bytes, license)?;
    let observed_license = framed_sha256(digest_domain::LICENSE_BUNDLE, &[license_bytes])
        .map_err(|error| section_error(license, error.to_string()))?;
    if hex_lower(&observed_license) != header.license_bundle_sha256 {
        return Err(section_error(
            license,
            "license_bundle_sha256 does not bind exact license bytes",
        ));
    }

    validate_packing_set_identity(header, sections)?;
    let tensor_digests = header
        .tensors
        .iter()
        .map(|tensor| {
            let data = mapping_bytes(bytes, sections, &tensor.data, &tensor.name, "data")?;
            let scale = mapping_bytes(bytes, sections, &tensor.scale, &tensor.name, "scale")?;
            let row_sum = mapping_bytes(bytes, sections, &tensor.row_sum, &tensor.name, "row_sum")?;
            let observed = logical_tensor_sha256(
                &tensor.name,
                &tensor.canonical_dtype,
                &tensor.shape,
                &tensor.quantization,
                data,
                scale,
                row_sum,
            )
            .map_err(|error| header_error("logical tensor identity", error.to_string()))?;
            let actual = hex_lower(&observed);
            if actual != tensor.canonical_logical_sha256 {
                return Err(header_error(
                    format!("tensors/{}/canonical_logical_sha256", tensor.name),
                    format!(
                        "first divergent logical record expected={} actual={actual}",
                        tensor.canonical_logical_sha256
                    ),
                ));
            }
            Ok(observed)
        })
        .collect::<Result<Vec<_>, FnlpqReadError>>()?;
    let materialized_sources = header
        .sources
        .iter()
        .map(|source| {
            let section = section_for(
                sections,
                source.section_ordinal,
                "logical materialized source",
            )?;
            Ok((source.name.as_str(), stored_bytes(bytes, section)?))
        })
        .collect::<Result<Vec<_>, FnlpqReadError>>()?;
    let observed_logical_model = logical_model_sha256(
        &header.model_id,
        &header.revision,
        &tensor_digests,
        &materialized_sources,
    )
    .map_err(|error| header_error("logical_model_sha256", error.to_string()))?;
    let actual_logical_model = hex_lower(&observed_logical_model);
    if actual_logical_model != header.logical_model_sha256 {
        return Err(header_error(
            "logical_model_sha256",
            format!(
                "first divergent logical record expected={} actual={actual_logical_model}",
                header.logical_model_sha256
            ),
        ));
    }
    Ok(())
}

fn validate_packing_set_identity(
    header: &CheckedHeader,
    sections: &[CheckedSection],
) -> Result<(), FnlpqReadError> {
    let digest_view: Vec<_> = header
        .packing_sets
        .iter()
        .map(|set| {
            let mut representations: Vec<_> = set
                .representations
                .iter()
                .map(|representation| {
                    let section = section_for(
                        sections,
                        representation.section_ordinal,
                        "packing digest representation",
                    )?;
                    Ok(PackingDigestRepresentation {
                        byte_cost: representation.byte_cost,
                        section_name: section.name.as_str(),
                        stored_sha256: representation.sha256.as_str(),
                    })
                })
                .collect::<Result<_, FnlpqReadError>>()?;
            representations.sort_by(|left, right| {
                left.section_name
                    .as_bytes()
                    .cmp(right.section_name.as_bytes())
            });
            Ok(PackingDigestSet {
                id: set.id.as_str(),
                representations,
                target: set.target.as_str(),
            })
        })
        .collect::<Result<_, FnlpqReadError>>()?;
    let canonical = canonjson::canonical_bytes(&digest_view)
        .map_err(|error| header_error("packing_set_sha256", error.to_string()))?;
    let observed_packing = framed_sha256(
        digest_domain::PACKING_SET,
        &[header.recipe_id.as_bytes(), &canonical],
    )
    .map_err(|error| header_error("packing_set_sha256", error.to_string()))?;
    if hex_lower(&observed_packing) != header.packing_set_sha256 {
        return Err(header_error(
            "packing_set_sha256",
            "does not bind declared targets, byte costs, and section digests",
        ));
    }
    Ok(())
}

/// Check the same semantic identities as the owned reader without retaining
/// tensor images or auxiliary-section payloads. Stored-section hashes alone
/// cannot authenticate the header's logical model, packing or license claims.
fn validate_header_identities_streaming(
    file: &mut (impl Read + Seek),
    header: &CheckedHeader,
    sections: &[CheckedSection],
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<(), FnlpqReadError> {
    read_checkpoint(checkpoint)?;
    let license = sections.iter().find(|section| section.kind == SectionKind::LicenseBundle)
        .ok_or_else(|| header_error("license_bundle_sha256", "required license section is absent"))?;
    let observed_license = stream_section_identity(
        file, license, digest_domain::LICENSE_BUNDLE, &[], checkpoint,
    )?;
    if hex_lower(&observed_license) != header.license_bundle_sha256 {
        return Err(section_error(license, "license_bundle_sha256 does not bind exact license bytes"));
    }
    read_checkpoint(checkpoint)?;
    validate_packing_set_identity(header, sections)?;
    read_checkpoint(checkpoint)?;

    let mut tensor_digests = Vec::new();
    tensor_digests.try_reserve_exact(header.tensors.len())
        .map_err(|error| header_error("logical tensor identity", format!("digest allocation refused: {error}")))?;
    for tensor in &header.tensors {
        read_checkpoint(checkpoint)?;
        let observed = stream_tensor_identity(file, tensor, sections, checkpoint)?;
        let actual = hex_lower(&observed);
        if actual != tensor.canonical_logical_sha256 {
            return Err(header_error(
                format!("tensors/{}/canonical_logical_sha256", tensor.name),
                format!("first divergent logical record expected={} actual={actual}", tensor.canonical_logical_sha256),
            ));
        }
        tensor_digests.push(observed);
    }
    let mut source_digests = Vec::new();
    source_digests.try_reserve_exact(header.sources.len())
        .map_err(|error| header_error("logical materialized source", format!("digest allocation refused: {error}")))?;
    for source in &header.sources {
        read_checkpoint(checkpoint)?;
        let section = section_for(sections, source.section_ordinal, "logical materialized source")?;
        source_digests.push(stream_section_identity(
            file, section, digest_domain::MATERIALIZED_SOURCE, &[source.name.as_bytes()], checkpoint,
        )?);
    }
    read_checkpoint(checkpoint)?;
    let observed = logical_model_sha256_from_source_digests(
        &header.model_id, &header.revision, &tensor_digests, &source_digests,
    ).map_err(|error| header_error("logical_model_sha256", error.to_string()))?;
    let actual = hex_lower(&observed);
    if actual != header.logical_model_sha256 {
        return Err(header_error(
            "logical_model_sha256",
            format!("first divergent logical record expected={} actual={actual}", header.logical_model_sha256),
        ));
    }
    read_checkpoint(checkpoint)
}

fn stream_tensor_identity(
    file: &mut (impl Read + Seek),
    tensor: &CheckedTensor,
    sections: &[CheckedSection],
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<[u8; 32], FnlpqReadError> {
    let mut hasher = LogicalTensorStreamingHasher::new(
        &tensor.name, &tensor.canonical_dtype, &tensor.shape, &tensor.quantization,
        tensor.data.len, tensor.scale.len, tensor.row_sum.len,
    ).map_err(|error| header_error("logical tensor identity", error.to_string()))?;
    for (mapping_name, mapping) in [
        ("data", &tensor.data), ("scale", &tensor.scale), ("row_sum", &tensor.row_sum),
    ] {
        let section = section_for(sections, mapping.section_ordinal, mapping_name)?;
        visit_section_range(file, section, mapping.offset, mapping.len, checkpoint, |bytes| {
            let written = match mapping_name {
                "data" => hasher.write_data(bytes),
                "scale" => {
                    // Metadata checked f32 alignment, and the fixed read chunk
                    // is a multiple of four, so no scale word crosses callbacks.
                    validate_f32_scale_bytes(bytes).map_err(|error| section_error(
                        section, format!("tensor {} scale encoding: {error}", tensor.name),
                    ))?;
                    hasher.write_scale(bytes)
                }
                _ => hasher.write_row_sum(bytes),
            };
            written.map_err(|error| header_error(
                format!("tensors/{}/{}", tensor.name, mapping_name), error.to_string(),
            ))
        })?;
    }
    hasher.finish().map_err(|error| header_error("logical tensor identity", error.to_string()))
}

/// The shared format framing prefixes each field with its full declared
/// length. Only the final field is streamed; preceding fields are bounded
/// canonical metadata. No section-sized allocation is required.
fn stream_section_identity(
    file: &mut (impl Read + Seek),
    section: &CheckedSection,
    domain: &str,
    preceding: &[&[u8]],
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
) -> Result<[u8; 32], FnlpqReadError> {
    read_checkpoint(checkpoint)?;
    let fields = u64::try_from(preceding.len()).ok().and_then(|n| n.checked_add(1))
        .ok_or_else(|| section_error(section, "identity field-count overflow"))?;
    let mut hasher = framed_stream_hasher(domain, fields);
    for field in preceding {
        let len = u64::try_from(field.len())
            .map_err(|_| section_error(section, "identity field length does not fit u64"))?;
        framed_stream_field_prefix(&mut hasher, len);
        hasher.update(field);
    }
    framed_stream_field_prefix(&mut hasher, section.stored_len);
    visit_section_range(file, section, 0, section.stored_len, checkpoint, |bytes| {
        hasher.update(bytes);
        Ok(())
    })?;
    Ok(hasher.finalize().into())
}

/// Range admission is repeated at the read seam. Every read and hash update
/// consumes at most one fixed chunk before the caller's next checkpoint.
fn visit_section_range(
    file: &mut (impl Read + Seek),
    section: &CheckedSection,
    offset: u64,
    len: u64,
    checkpoint: &mut dyn FnMut() -> Option<DecodeCancellationKind>,
    mut visit: impl FnMut(&[u8]) -> Result<(), FnlpqReadError>,
) -> Result<(), FnlpqReadError> {
    read_checkpoint(checkpoint)?;
    let end = offset.checked_add(len)
        .filter(|&end| end <= section.stored_len)
        .ok_or_else(|| section_error(section, "semantic mapping exceeds checked section range"))?;
    let absolute = section.file_offset.checked_add(offset)
        .ok_or_else(|| section_error(section, "semantic mapping absolute offset overflow"))?;
    section.file_offset.checked_add(end)
        .ok_or_else(|| section_error(section, "semantic mapping absolute end overflow"))?;
    file.seek(SeekFrom::Start(absolute)).map_err(|error| FnlpqReadError::Io {
        operation: "seek semantic identity range", detail: error.to_string(),
    })?;
    let mut scratch = [0_u8; RANGE_READ_CHUNK_BYTES];
    let mut remaining = len;
    while remaining != 0 {
        read_checkpoint(checkpoint)?;
        let take = usize::try_from(remaining.min(RANGE_READ_CHUNK_BYTES as u64))
            .map_err(|_| section_error(section, "semantic identity chunk does not fit host usize"))?;
        file.read_exact(&mut scratch[..take]).map_err(|error| FnlpqReadError::Io {
            operation: "read semantic identity range", detail: error.to_string(),
        })?;
        visit(&scratch[..take])?;
        remaining -= take as u64;
    }
    read_checkpoint(checkpoint)
}

fn mapping_bytes<'a>(
    bytes: &'a [u8],
    sections: &'a [CheckedSection],
    mapping: &CheckedMapping,
    tensor_name: &str,
    mapping_name: &str,
) -> Result<&'a [u8], FnlpqReadError> {
    let section = section_for(sections, mapping.section_ordinal, mapping_name)?;
    let stored = stored_bytes(bytes, section)?;
    let start = usize::try_from(mapping.offset)
        .map_err(|_| section_error(section, "mapping offset exceeds host usize"))?;
    let len = usize::try_from(mapping.len)
        .map_err(|_| section_error(section, "mapping length exceeds host usize"))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| section_error(section, "mapping end overflows host usize"))?;
    stored.get(start..end).ok_or_else(|| {
        section_error(
            section,
            format!("tensor {tensor_name} {mapping_name} range is outside checked section bytes"),
        )
    })
}

fn stored_bytes<'a>(bytes: &'a [u8], section: &CheckedSection) -> Result<&'a [u8], FnlpqReadError> {
    let start = usize_from_u64(section.file_offset, "section stored start")?;
    let end = start
        .checked_add(usize_from_u64(section.stored_len, "section stored length")?)
        .ok_or_else(|| section_error(section, "stored-byte end overflow"))?;
    bytes
        .get(start..end)
        .ok_or_else(|| section_error(section, "stored bytes outside owned buffer"))
}

fn section_for<'a>(
    sections: &'a [CheckedSection],
    ordinal: u64,
    context: &str,
) -> Result<&'a CheckedSection, FnlpqReadError> {
    usize::try_from(ordinal).ok()
        .and_then(|index| sections.get(index))
        .ok_or_else(|| FnlpqReadError::Header {
            field: context.to_owned(),
            reason: format!("section ordinal {ordinal} is absent"),
        })
}

fn exact_object<'a>(
    value: &'a Value,
    path: &str,
    expected_keys: &[&str],
) -> Result<&'a Map<String, Value>, FnlpqReadError> {
    let object = value
        .as_object()
        .ok_or_else(|| header_error(path, "must be an object"))?;
    for key in expected_keys {
        if !object.contains_key(*key) {
            return Err(header_error(path, format!("missing required member {key}")));
        }
    }
    for key in object.keys() {
        if !expected_keys.contains(&key.as_str()) {
            return Err(header_error(path, format!("unknown member {key}")));
        }
    }
    if object.len() != expected_keys.len() {
        return Err(header_error(
            path,
            "duplicate or unknown members are forbidden",
        ));
    }
    Ok(object)
}

fn value_at<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<&'a Value, FnlpqReadError> {
    object
        .get(key)
        .ok_or_else(|| header_error(path, format!("missing required member {key}")))
}

fn array_at<'a>(value: &'a Value, path: &str) -> Result<&'a Vec<Value>, FnlpqReadError> {
    value
        .as_array()
        .ok_or_else(|| header_error(path, "must be an array"))
}

fn exact_string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<&'a str, FnlpqReadError> {
    value_at(object, key, path)?
        .as_str()
        .ok_or_else(|| header_error(format!("{path}/{key}"), "must be a string"))
}

fn exact_u64(object: &Map<String, Value>, key: &str, path: &str) -> Result<u64, FnlpqReadError> {
    value_at(object, key, path)?
        .as_u64()
        .ok_or_else(|| header_error(format!("{path}/{key}"), "must be an unsigned integer"))
}

fn exact_bool(object: &Map<String, Value>, key: &str, path: &str) -> Result<bool, FnlpqReadError> {
    value_at(object, key, path)?
        .as_bool()
        .ok_or_else(|| header_error(format!("{path}/{key}"), "must be a boolean"))
}

fn ensure_exact(value: &str, expected: &str, field: &str) -> Result<(), FnlpqReadError> {
    if value == expected {
        Ok(())
    } else {
        Err(header_error(
            field,
            format!("expected {expected:?}, found {value:?}"),
        ))
    }
}

fn authority(value: &str, field: &str) -> Result<String, FnlpqReadError> {
    let mut bytes = value.bytes();
    let first = bytes.next();
    if value.len() > 128
        || !matches!(first, Some(byte) if byte.is_ascii_alphanumeric())
        || !bytes.all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'+' | b'-')
        })
    {
        return Err(header_error(
            field,
            "must be a printable ASCII authority ID",
        ));
    }
    Ok(value.to_owned())
}

fn lowercase_hex(value: &str, width: usize, field: &str) -> Result<String, FnlpqReadError> {
    if value.len() != width
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(header_error(
            field,
            format!("must be lowercase hexadecimal with width {width}"),
        ));
    }
    Ok(value.to_owned())
}

fn section_kind_name(value: &str, path: &str) -> Result<SectionKind, FnlpqReadError> {
    match value {
        "GENERIC_TENSOR_PAYLOAD" => Ok(SectionKind::GenericTensorPayload),
        "GENERIC_TENSOR_SCALES" => Ok(SectionKind::GenericTensorScales),
        "GENERIC_TENSOR_ROW_SUMS" => Ok(SectionKind::GenericTensorRowSums),
        "TOKENIZER_MODEL" => Ok(SectionKind::TokenizerModel),
        "MODEL_CONFIG" => Ok(SectionKind::ModelConfig),
        "TOKENIZER_CONFIG" => Ok(SectionKind::TokenizerConfig),
        "CHAT_TEMPLATE" => Ok(SectionKind::ChatTemplate),
        "LICENSE_BUNDLE" => Ok(SectionKind::LicenseBundle),
        "NATIVE_PACKING_PAYLOAD" => Ok(SectionKind::NativePackingPayload),
        _ => Err(header_error(
            format!("{path}/kind"),
            "unknown v1 section kind",
        )),
    }
}

fn section_kind_code(value: u32, ordinal: usize) -> Result<SectionKind, FnlpqReadError> {
    match value {
        1 => Ok(SectionKind::GenericTensorPayload),
        2 => Ok(SectionKind::GenericTensorScales),
        3 => Ok(SectionKind::GenericTensorRowSums),
        4 => Ok(SectionKind::TokenizerModel),
        5 => Ok(SectionKind::ModelConfig),
        6 => Ok(SectionKind::TokenizerConfig),
        7 => Ok(SectionKind::ChatTemplate),
        8 => Ok(SectionKind::LicenseBundle),
        9 => Ok(SectionKind::NativePackingPayload),
        _ => Err(directory_error(ordinal, "kind", "unknown v1 section kind")),
    }
}

fn required_singleton(kind: SectionKind) -> bool {
    kind != SectionKind::NativePackingPayload
}

fn section_cap(kind: SectionKind) -> u64 {
    match kind {
        SectionKind::TokenizerModel => 64 * 1024 * 1024,
        SectionKind::ModelConfig | SectionKind::TokenizerConfig => 16 * 1024 * 1024,
        SectionKind::ChatTemplate => 8 * 1024 * 1024,
        SectionKind::LicenseBundle => 1024 * 1024,
        _ => MAX_FILE_BYTES,
    }
}

fn is_known_target(value: &str) -> bool {
    matches!(
        value,
        "generic" | "aarch64-sdot" | "aarch64-i8mm" | "x86-vnni-256" | "x86-vnni-512" | "x86-avx2"
    )
}

fn valid_alignment(value: u64) -> bool {
    value != 0 && value <= MAX_ALIGNMENT && value.is_power_of_two()
}

fn align_up(value: u64, alignment: u64) -> Result<u64, String> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or_else(|| "alignment addition overflow".to_owned())
    }
}

fn usize_from_u64(value: u64, field: &str) -> Result<usize, FnlpqReadError> {
    usize::try_from(value).map_err(|_| FnlpqReadError::Prelude {
        field: "usize conversion",
        reason: format!("{field}={value} is not addressable on this host"),
    })
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn header_error(field: impl Into<String>, reason: impl Into<String>) -> FnlpqReadError {
    FnlpqReadError::Header {
        field: field.into(),
        reason: reason.into(),
    }
}

fn directory_error(
    ordinal: usize,
    field: &'static str,
    reason: impl Into<String>,
) -> FnlpqReadError {
    FnlpqReadError::Directory {
        ordinal,
        field,
        reason: reason.into(),
    }
}

fn section_error(section: &CheckedSection, reason: impl Into<String>) -> FnlpqReadError {
    FnlpqReadError::Section {
        ordinal: section.ordinal as usize,
        name: section.name.clone(),
        reason: reason.into(),
    }
}

#[derive(Serialize)]
struct PackingDigestSet<'a> {
    id: &'a str,
    representations: Vec<PackingDigestRepresentation<'a>>,
    target: &'a str,
}

#[derive(Serialize)]
struct PackingDigestRepresentation<'a> {
    byte_cost: u64,
    section_name: &'a str,
    stored_sha256: &'a str,
}

#[cfg(test)]
mod cancellation_tests {
    use std::io::Cursor;

    use super::*;

    struct UnreachablePath;

    impl AsRef<Path> for UnreachablePath {
        fn as_ref(&self) -> &Path {
            panic!("cancelled preflight must not inspect the artifact path")
        }
    }

    #[test]
    fn cancelled_preflight_preserves_every_cause_before_touching_the_path() {
        for cause in [
            DecodeCancellationKind::User,
            DecodeCancellationKind::Timeout,
            DecodeCancellationKind::Deadline,
            DecodeCancellationKind::PollQuota,
            DecodeCancellationKind::CostBudget,
            DecodeCancellationKind::FailFast,
            DecodeCancellationKind::RaceLost,
            DecodeCancellationKind::ParentCancelled,
            DecodeCancellationKind::ResourceUnavailable,
            DecodeCancellationKind::Shutdown,
            DecodeCancellationKind::LinkedExit,
        ] {
            let error = FnlpqRangeReader::open_with_checkpoint(UnreachablePath, || Some(cause))
                .err()
                .expect("pre-cancelled input is rejected before filesystem access");
            assert_eq!(error, FnlpqReadError::Cancelled(cause));
        }
    }

    #[test]
    fn metadata_read_stops_before_the_next_bounded_chunk() {
        let bytes = vec![0x5a_u8; RANGE_READ_CHUNK_BYTES * 3 + 7];
        let mut reader = Cursor::new(bytes.as_slice());
        let mut output = vec![0_u8; bytes.len()];
        let mut checkpoints = 0;
        let error = read_exact_with_checkpoint(
            &mut reader,
            &mut output,
            "test metadata",
            &mut || {
                checkpoints += 1;
                (checkpoints == 3).then_some(DecodeCancellationKind::Deadline)
            },
        ).unwrap_err();
        assert_eq!(error, FnlpqReadError::Cancelled(DecodeCancellationKind::Deadline));
        assert_eq!(reader.position(), (RANGE_READ_CHUNK_BYTES * 2) as u64);
        assert!(output[RANGE_READ_CHUNK_BYTES * 2..].iter().all(|&byte| byte == 0));
    }

    fn section(bytes: &[u8]) -> CheckedSection {
        let name = "cancel-test-payload";
        let mut hash = StreamingSectionHasher::new(name, bytes.len() as u64).unwrap();
        hash.write(bytes).unwrap();
        CheckedSection {
            ordinal: 0,
            name: name.to_owned(),
            kind: SectionKind::GenericTensorPayload,
            file_offset: 0,
            stored_len: bytes.len() as u64,
            alignment: 1,
            stored_sha256: hash.finish().unwrap(),
        }
    }

    #[test]
    fn section_authentication_stops_between_bounded_hash_chunks() {
        let bytes = vec![0x5a_u8; RANGE_READ_CHUNK_BYTES * 3 + 7];
        let section = section(&bytes);
        let mut reader = Cursor::new(bytes.as_slice());
        let mut checkpoints = 0;
        let error = verify_section_locked(&mut reader, &section, &mut || {
            checkpoints += 1;
            (checkpoints == 4).then_some(DecodeCancellationKind::User)
        }).unwrap_err();
        assert_eq!(error, FnlpqReadError::Cancelled(DecodeCancellationKind::User));
        assert_eq!(reader.position(), (RANGE_READ_CHUNK_BYTES * 2) as u64);
    }

    #[test]
    fn section_authentication_keeps_the_same_digest_when_control_continues() {
        let bytes = vec![0xa5_u8; RANGE_READ_CHUNK_BYTES * 3 + 7];
        let section = section(&bytes);
        let mut reader = Cursor::new(bytes.as_slice());
        let mut checkpoints = 0;
        verify_section_locked(&mut reader, &section, &mut || {
            checkpoints += 1;
            None
        }).expect("checkpoints must not alter the framed stored-section digest");
        assert_eq!(reader.position(), bytes.len() as u64);
        assert!(checkpoints >= 5);
    }
}

#[cfg(test)]
mod semantic_range_tests {
    use super::*;
    use std::io::Cursor;

    struct BoundedReader {
        inner: Cursor<Vec<u8>>,
        largest_read: usize,
    }
    impl Read for BoundedReader {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            assert!(output.len() <= RANGE_READ_CHUNK_BYTES, "semantic verification must stay bounded");
            self.largest_read = self.largest_read.max(output.len());
            self.inner.read(output)
        }
    }
    impl Seek for BoundedReader {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(position)
        }
    }
    struct UnreachableReader;
    impl Read for UnreachableReader {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("refused semantic range must not read")
        }
    }
    impl Seek for UnreachableReader {
        fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
            panic!("refused semantic range must not seek")
        }
    }
    fn section(ordinal: u64, name: &str, kind: SectionKind, offset: u64, len: u64) -> CheckedSection {
        CheckedSection { ordinal, name: name.to_owned(), kind, file_offset: offset,
            stored_len: len, alignment: 1, stored_sha256: [0; 32] }
    }
    fn tensor_fixture() -> (Vec<u8>, Vec<CheckedSection>, CheckedTensor) {
        let data_len = RANGE_READ_CHUNK_BYTES * 2 + 6;
        let sidecar_len = RANGE_READ_CHUNK_BYTES + 4;
        let mut bytes = vec![0x3f; data_len];
        for _ in 0..sidecar_len / 4 { bytes.extend_from_slice(&0.5_f32.to_le_bytes()); }
        bytes.resize(data_len + 2 * sidecar_len, 0);
        let sections = vec![
            section(0, "data", SectionKind::GenericTensorPayload, 0, data_len as u64),
            section(1, "scales", SectionKind::GenericTensorScales, data_len as u64, sidecar_len as u64),
            section(2, "rows", SectionKind::GenericTensorRowSums, (data_len + sidecar_len) as u64, sidecar_len as u64),
        ];
        let tensor = CheckedTensor {
            name: "fixture.weight".to_owned(), canonical_dtype: "bf16".to_owned(),
            shape: vec![(data_len / 2) as u32], canonical_logical_sha256: String::new(),
            logical_bytes: data_len as u64, quantization: BF16_VERBATIM_V1.to_owned(),
            data: CheckedMapping { section_ordinal: 0, offset: 0, len: data_len as u64 },
            scale: CheckedMapping { section_ordinal: 1, offset: 0, len: sidecar_len as u64 },
            row_sum: CheckedMapping { section_ordinal: 2, offset: 0, len: sidecar_len as u64 },
        };
        (bytes, sections, tensor)
    }

    #[test]
    fn tensor_identity_matches_owned_formula_with_bounded_data_and_sidecar_reads() {
        let (bytes, sections, tensor) = tensor_fixture();
        let data_end = tensor.data.len as usize;
        let scale_end = data_end + tensor.scale.len as usize;
        let expected = logical_tensor_sha256(&tensor.name, &tensor.canonical_dtype, &tensor.shape,
            &tensor.quantization, &bytes[..data_end], &bytes[data_end..scale_end], &bytes[scale_end..]).unwrap();
        let mut reader = BoundedReader { inner: Cursor::new(bytes), largest_read: 0 };
        let observed = stream_tensor_identity(&mut reader, &tensor, &sections, &mut || None).unwrap();
        assert_eq!(observed, expected);
        assert_eq!(reader.largest_read, RANGE_READ_CHUNK_BYTES);
    }

    #[test]
    fn auxiliary_identities_match_owned_framing_without_retaining_sections() {
        let bytes = vec![0x57; RANGE_READ_CHUNK_BYTES * 3 + 7];
        let expected_source = framed_sha256(digest_domain::MATERIALIZED_SOURCE, &[b"tokenizer_model", &bytes]).unwrap();
        let expected_license = framed_sha256(digest_domain::LICENSE_BUNDLE, &[&bytes]).unwrap();
        let section = section(0, "auxiliary", SectionKind::TokenizerModel, 0, bytes.len() as u64);
        let mut reader = BoundedReader { inner: Cursor::new(bytes), largest_read: 0 };
        assert_eq!(stream_section_identity(&mut reader, &section, digest_domain::MATERIALIZED_SOURCE,
            &[b"tokenizer_model"], &mut || None).unwrap(), expected_source);
        assert_eq!(stream_section_identity(&mut reader, &section, digest_domain::LICENSE_BUNDLE,
            &[], &mut || None).unwrap(), expected_license);
        assert_eq!(reader.largest_read, RANGE_READ_CHUNK_BYTES);
    }

    #[test]
    fn every_nonpositive_or_nonfinite_scale_is_rejected_after_a_chunk_boundary() {
        for invalid in [0.0_f32, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let (mut bytes, sections, tensor) = tensor_fixture();
            let offset = tensor.data.len as usize + RANGE_READ_CHUNK_BYTES;
            bytes[offset..offset + 4].copy_from_slice(&invalid.to_le_bytes());
            let error = stream_tensor_identity(&mut Cursor::new(bytes), &tensor, &sections, &mut || None).unwrap_err();
            assert!(matches!(error, FnlpqReadError::Section { ref reason, .. } if reason.contains("scale encoding")));
        }
    }

    #[test]
    fn semantic_hash_cancellation_stops_before_the_next_read_and_keeps_its_cause() {
        for cause in [DecodeCancellationKind::PollQuota, DecodeCancellationKind::CostBudget,
            DecodeCancellationKind::User, DecodeCancellationKind::Deadline] {
            let (bytes, sections, tensor) = tensor_fixture();
            let mut reader = BoundedReader { inner: Cursor::new(bytes), largest_read: 0 };
            let mut polls = 0;
            let error = stream_tensor_identity(&mut reader, &tensor, &sections, &mut || {
                polls += 1;
                (polls == 4).then_some(cause)
            }).unwrap_err();
            assert_eq!(error, FnlpqReadError::Cancelled(cause));
            assert_eq!(reader.inner.position(), (2 * RANGE_READ_CHUNK_BYTES) as u64);
        }
    }

    #[test]
    fn precancelled_auxiliary_hash_and_invalid_ranges_do_not_touch_io() {
        let section = section(0, "auxiliary", SectionKind::LicenseBundle, 0, 8);
        let error = stream_section_identity(&mut UnreachableReader, &section, digest_domain::LICENSE_BUNDLE,
            &[], &mut || Some(DecodeCancellationKind::Shutdown)).unwrap_err();
        assert_eq!(error, FnlpqReadError::Cancelled(DecodeCancellationKind::Shutdown));
        for (offset, len) in [(0, 9), (8, 1), (u64::MAX, 1)] {
            assert!(visit_section_range(&mut UnreachableReader, &section, offset, len, &mut || None,
                |_| panic!("invalid range must not reach visitor")).is_err());
        }
        let overflow = CheckedSection { file_offset: u64::MAX - 2, ..section };
        assert!(visit_section_range(&mut UnreachableReader, &overflow, 0, 8, &mut || None,
            |_| panic!("overflow must not reach visitor")).is_err());
    }
}
