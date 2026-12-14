//! Bounded native packing for real, file-backed Generic roots. File ownership
//! and publication stay with the caller. This confers no activation authority.

use std::cell::{Cell, RefCell};
use std::fs::File;
use std::io::{self, Read, Seek, Write};

use super::{
    NATIVE_PAYLOAD_ALIGNMENT, NATIVE_PAYLOAD_MAGIC, NativeCacheAddress, NativePackingTarget,
    PackingError, TILE_TABLE_VERSION_V1, canonical_dtype, checked_sum, hex_lower, push_bytes,
    reader_error,
};
use crate::artifact::{
    format::{
        ArchTarget, FnlpqStreamingInput, FnlpqWriteError, MAX_FILE_BYTES, PackingSetInput,
        SectionKind, SectionRange, StreamedFnlpq, StreamingSection, StreamingSectionHasher,
        TensorInput, write_streaming,
    },
    reader::{CheckedMapping, CheckedTensorMapping, FnlpqRangeReader, VerifiedMappingReader},
};
use crate::native_engine::decode::{DecodeCancellationKind, DecodeStepControl};

const CHUNK: usize = 64 * 1024;

/// One cancellation owner for an entire prepare, write, verify and publish
/// operation. Reuse this value across phases so the first terminal cause can
/// never be renewed or replaced by a later callback result.
///
/// Checkpoints bound streaming work to 64-KiB chunks. Filesystem calls and the
/// capped metadata parser are synchronous; a blocked OS call is not preempted.
pub struct NativeDerivationControl<'a> {
    control: RefCell<&'a mut dyn DecodeStepControl>,
    cancelled: Cell<Option<DecodeCancellationKind>>,
}

impl<'a> NativeDerivationControl<'a> {
    /// Borrow the invocation's existing deadline/budget owner without resetting it.
    pub fn new(control: &'a mut dyn DecodeStepControl) -> Self {
        Self { control: RefCell::new(control), cancelled: Cell::new(None) }
    }

    /// Return the first observed cause without polling or changing the owner.
    pub fn cancelled(&self) -> Option<DecodeCancellationKind> {
        self.cancelled.get()
    }

    /// Poll once unless cancellation is already terminal. The mutable control
    /// borrow ends before any caller-owned IO or callback runs.
    pub fn checkpoint(&self) -> Option<DecodeCancellationKind> {
        if let Some(cause) = self.cancelled.get() { return Some(cause); }
        let cause = self.control.borrow_mut().checkpoint(0);
        self.cancelled.set(cause);
        cause
    }

    /// Guard caller-owned file operations, including the publication boundary.
    pub fn check(&self) -> Result<(), PackingError> {
        self.checkpoint().map_or(Ok(()), |cause| Err(PackingError::Cancelled(cause)))
    }

    fn check_io(&self) -> io::Result<()> {
        // Interrupted would cause write_all/read_exact to retry a terminal
        // cancellation forever. Keep the typed cause in this operation owner.
        self.check().map_err(io::Error::other)
    }

    fn complete<T>(&self, result: Result<T, PackingError>) -> Result<T, PackingError> {
        self.check()?;
        result
    }
}

struct Uncontrolled;

impl DecodeStepControl for Uncontrolled {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}

/// Canonical metadata, padding, payload writes and read-only comparison all
/// pass this boundary, including writes initiated by the container writer.
struct ControlledWriter<'a, 'control, W: Write + ?Sized> {
    output: &'a mut W,
    checks: &'a NativeDerivationControl<'control>,
}

impl<W: Write + ?Sized> Write for ControlledWriter<'_, '_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.checks.check_io()?;
        let result = self.output.write(&bytes[..bytes.len().min(CHUNK)]);
        self.checks.check_io()?;
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        self.checks.check_io()?;
        let result = self.output.flush();
        self.checks.check_io()?;
        result
    }
}

/// The v1 layout is a bounded list of metadata and references into the
/// authenticated Generic file. No tensor payload is retained in this plan.
enum Part {
    Bytes(Vec<u8>),
    Mapping(usize, CheckedTensorMapping, u64),
}

/// A single-target derivation bound to a held, checked Generic descriptor.
/// Keep the source immutable until verification completes.
pub struct NativeDerivation {
    source: FnlpqRangeReader,
    address: NativeCacheAddress,
    layout: Vec<Part>,
    input: FnlpqStreamingInput,
}

fn invalid(detail: &str) -> PackingError {
    PackingError::NativePayload {
        detail: detail.to_owned(),
    }
}

fn io_error(error: io::Error) -> PackingError {
    PackingError::Reader(error.to_string())
}

fn copy_range(
    mut cursor: VerifiedMappingReader<'_>,
    checks: &NativeDerivationControl<'_>,
    emit: &mut impl FnMut(&[u8]) -> Result<(), PackingError>,
) -> Result<(), PackingError> {
    let mut scratch = [0; CHUNK];
    while cursor.remaining() != 0 {
        checks.check()?;
        let count = checks.complete(cursor.read_chunk(&mut scratch).map_err(reader_error))?;
        checks.complete(emit(&scratch[..count]))?;
    }
    checks.check()
}

fn visit_native(
    source: &FnlpqRangeReader,
    layout: &[Part],
    checks: &NativeDerivationControl<'_>,
    mut emit: impl FnMut(&[u8]) -> Result<(), PackingError>,
) -> Result<(), PackingError> {
    for part in layout {
        checks.check()?;
        match part {
            Part::Bytes(header) => checks.complete(emit(header))?,
            Part::Mapping(index, which, len) => {
                checks.complete(emit(&len.to_le_bytes()))?;
                let cursor = checks.complete(source
                    .open_mapping(&source.tensors()[*index].name, *which)
                    .map_err(reader_error))?;
                copy_range(cursor, checks, &mut emit)?;
            }
        }
        checks.check()?;
    }
    Ok(())
}

fn native_layout(
    source: &FnlpqRangeReader,
    target: NativePackingTarget,
    address: &NativeCacheAddress,
    checks: &NativeDerivationControl<'_>,
) -> Result<(Vec<Part>, StreamingSection), PackingError> {
    checks.check()?;
    let mut header = NATIVE_PAYLOAD_MAGIC.to_vec();
    push_bytes(&mut header, target.cli_name().as_bytes())?;
    push_bytes(&mut header, address.packing_id.as_bytes())?;
    push_bytes(&mut header, address.tile_table_version.as_bytes())?;
    let count = u32::try_from(source.tensors().len()).map_err(|_| invalid("tensor count"))?;
    header.extend_from_slice(&count.to_le_bytes());
    let mut len = header.len() as u64;
    let mut parts = vec![Part::Bytes(header)];
    for (index, tensor) in source.tensors().iter().enumerate() {
        checks.check()?;
        let mut metadata = Vec::new();
        push_bytes(&mut metadata, tensor.name.as_bytes())?;
        push_bytes(&mut metadata, tensor.canonical_dtype.as_bytes())?;
        let rank = u32::try_from(tensor.shape.len()).map_err(|_| invalid("tensor rank"))?;
        metadata.extend_from_slice(&rank.to_le_bytes());
        for dimension in &tensor.shape {
            metadata.extend_from_slice(&dimension.to_le_bytes());
        }
        push_bytes(&mut metadata, tensor.quantization.as_bytes())?;
        len = checked_sum(&[len, metadata.len() as u64], "native metadata")?;
        parts.push(Part::Bytes(metadata));
        for (which, mapping) in [
            (CheckedTensorMapping::Data, &tensor.data),
            (CheckedTensorMapping::Scale, &tensor.scale),
            (CheckedTensorMapping::RowSum, &tensor.row_sum),
        ] {
            len = checked_sum(&[len, 8, mapping.len], "native mapping")?;
            parts.push(Part::Mapping(index, which, mapping.len));
        }
    }
    if len > MAX_FILE_BYTES {
        return Err(invalid("native payload exceeds file limit"));
    }
    let name = format!("native-{}", target.cli_name());
    let mut hasher = StreamingSectionHasher::new(&name, len).map_err(PackingError::Format)?;
    visit_native(source, &parts, checks, |bytes| {
        hasher.write(bytes).map_err(PackingError::Format)
    })?;
    Ok((
        parts,
        StreamingSection {
            name,
            kind: SectionKind::NativePackingPayload,
            alignment: NATIVE_PAYLOAD_ALIGNMENT,
            stored_len: len,
            stored_sha256: hasher.finish().map_err(PackingError::Format)?,
        },
    ))
}

impl NativeDerivation {
    /// Authenticate a Generic root and plan the implemented row-order table.
    /// A new layout must get a distinct implementation and table identity.
    pub fn prepare(file: File, target: NativePackingTarget) -> Result<Self, PackingError> {
        let mut control = Uncontrolled;
        Self::prepare_with_control(file, target, &NativeDerivationControl::new(&mut control))
    }

    /// Authenticate, digest and scan the native layout under one existing
    /// invocation control. No source payload is retained in memory.
    pub fn prepare_with_control(
        file: File,
        target: NativePackingTarget,
        checks: &NativeDerivationControl<'_>,
    ) -> Result<Self, PackingError> {
        checks.check()?;
        let source = checks.complete(
            FnlpqRangeReader::from_file_with_checkpoint(file, || checks.checkpoint())
                .map_err(reader_error),
        )?;
        if source
            .sections()
            .iter()
            .any(|s| s.kind == SectionKind::NativePackingPayload)
        {
            return Err(PackingError::GenericRoot {
                detail: "root already contains a native packing payload".to_owned(),
            });
        }
        source
            .select_packing(ArchTarget::Generic)
            .map_err(reader_error)?;
        let digest = checks.complete(source
            .file_digests_with_checkpoint(|| checks.checkpoint())
            .map_err(reader_error))?;
        let address = NativeCacheAddress::for_target(
            hex_lower(&digest.fnlpq_file_sha256),
            target,
            TILE_TABLE_VERSION_V1.to_owned(),
        )?;
        let mut sections = Vec::new();
        let mut generic_names = Vec::new();
        for section in source.sections() {
            checks.check()?;
            if matches!(
                section.kind,
                SectionKind::GenericTensorPayload
                    | SectionKind::GenericTensorScales
                    | SectionKind::GenericTensorRowSums
            ) {
                generic_names.push(section.name.clone());
            }
            sections.push(StreamingSection {
                name: section.name.clone(),
                kind: section.kind,
                alignment: section.alignment,
                stored_len: section.stored_len,
                stored_sha256: section.stored_sha256,
            });
        }
        let range = |mapping: &CheckedMapping| -> Result<SectionRange, PackingError> {
            let section = source
                .sections()
                .get(mapping.section_ordinal as usize)
                .ok_or_else(|| invalid("unknown Generic section"))?;
            Ok(SectionRange::new(
                section.name.clone(),
                mapping.offset,
                mapping.len,
            ))
        };
        let mut tensors = Vec::new();
        for tensor in source.tensors() {
            checks.check()?;
            tensors.push(TensorInput {
                name: tensor.name.clone(),
                canonical_dtype: canonical_dtype(&tensor.canonical_dtype)?,
                shape: tensor.shape.clone(),
                canonical_logical_sha256: tensor.canonical_logical_sha256.clone(),
                quantization: tensor.quantization.clone(),
                data: range(&tensor.data)?,
                scale: range(&tensor.scale)?,
                row_sum: range(&tensor.row_sum)?,
            });
        }
        let (layout, native) = native_layout(&source, target, &address, checks)?;
        let native_name = native.name.clone();
        sections.push(native);
        let mut license = [0; 32];
        for (dst, pair) in license
            .iter_mut()
            .zip(source.license_bundle_sha256().as_bytes().chunks_exact(2))
        {
            *dst = std::str::from_utf8(pair)
                .ok()
                .and_then(|s| u8::from_str_radix(s, 16).ok())
                .ok_or_else(|| invalid("license digest"))?;
        }
        let input = FnlpqStreamingInput {
            model_id: source.model_id().to_owned(),
            revision: source.revision().to_owned(),
            recipe_id: source.recipe_id().to_owned(),
            source_root_sha256: source.source_root_sha256().to_owned(),
            logical_model_sha256: source.logical_model_sha256().to_owned(),
            license_bundle_sha256: license,
            sections,
            tensors,
            packing_sets: vec![
                PackingSetInput {
                    id: "generic".to_owned(),
                    target: ArchTarget::Generic,
                    section_names: generic_names,
                },
                PackingSetInput {
                    id: address.packing_id.clone(),
                    target: target.arch_target(),
                    section_names: vec![native_name],
                },
            ],
        };
        checks.complete(Ok(Self {
            source,
            address,
            layout,
            input,
        }))
    }

    /// The content address binds the complete Generic bytes and target/table pair.
    pub fn address(&self) -> &NativeCacheAddress {
        &self.address
    }

    /// Emit a fresh candidate to a private sink. The caller must discard a
    /// failed write and verify successful output before publication.
    pub fn write_to(&self, output: &mut impl Write) -> Result<StreamedFnlpq, PackingError> {
        let mut control = Uncontrolled;
        self.write_to_with_control(output, &NativeDerivationControl::new(&mut control))
    }

    /// Emit every envelope byte under the same control used for preparation.
    /// Cancellation is terminal even if a sink reports success after it fires.
    pub fn write_to_with_control(
        &self,
        output: &mut impl Write,
        checks: &NativeDerivationControl<'_>,
    ) -> Result<StreamedFnlpq, PackingError> {
        checks.check()?;
        let result = write_streaming(&self.input, &mut ControlledWriter { output, checks }, |section, writer| {
            let mut emit = |bytes: &[u8]| writer.write_all(bytes).map_err(io_error);
            let result = if section.kind == SectionKind::NativePackingPayload {
                visit_native(&self.source, &self.layout, checks, emit)
            } else {
                let original = self
                    .source
                    .sections()
                    .iter()
                    .find(|s| s.name == section.name)
                    .ok_or_else(|| FnlpqWriteError::Missing {
                        field: "Generic section",
                        value: section.name.clone(),
                    })?;
                checks.check().and_then(|()| {
                    self.source
                        .open_section(original.ordinal)
                        .map_err(reader_error)
                        .and_then(|cursor| copy_range(cursor, checks, &mut emit))
                })
            };
            result.map_err(|e| FnlpqWriteError::Io {
                operation: "stream native derivation",
                detail: e.to_string(),
            })
        })
        .map_err(PackingError::Format);
        // The canonical writer's IO error is deliberately not the authority
        // for cancellation: recover the exact latched cause at this boundary.
        checks.complete(result)
    }

    /// Reopen a held candidate, validate the complete envelope, then replay
    /// the canonical derivation against *every* byte. This also verifies a
    /// retained output without trusting any digest supplied alongside it.
    pub fn verify(&self, file: File) -> Result<StreamedFnlpq, PackingError> {
        let mut control = Uncontrolled;
        self.verify_with_control(file, &NativeDerivationControl::new(&mut control))
    }

    /// Authenticate, replay and rehash through the invocation's existing
    /// owner. A retained candidate is always read-only, including on failure.
    pub fn verify_with_control(
        &self,
        mut file: File,
        checks: &NativeDerivationControl<'_>,
    ) -> Result<StreamedFnlpq, PackingError> {
        checks.check()?;
        let candidate = checks.complete(file.try_clone().map_err(io_error))?;
        let checked = checks.complete(FnlpqRangeReader::from_file_with_checkpoint(
            candidate,
            || checks.checkpoint(),
        )
        .map_err(reader_error))?;
        if checked.logical_model_sha256() != self.source.logical_model_sha256() {
            return Err(invalid("logical model mismatch"));
        }
        let length = checked.prelude().file_len;
        drop(checked);
        checks.check()?;
        checks.complete(file.rewind().map_err(io_error))?;
        let mut comparison = CompareFile {
            file,
            buffer: [0; CHUNK],
        };
        let result = self.write_to_with_control(&mut comparison, checks)?;
        checks.check()?;
        let trailing = checks.complete(comparison.file.read(&mut [0]).map_err(io_error))?;
        if result.file_len != length || trailing != 0 {
            return Err(invalid("derived length mismatch"));
        }
        let digest = checks.complete(self
            .source
            .file_digests_with_checkpoint(|| checks.checkpoint())
            .map_err(reader_error))?;
        if hex_lower(&digest.fnlpq_file_sha256) != self.address.whole_artifact_sha256 {
            return Err(invalid("Generic root changed during derivation"));
        }
        checks.complete(Ok(result))
    }
}

struct CompareFile {
    file: File,
    buffer: [u8; CHUNK],
}

impl Write for CompareFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = bytes.len().min(self.buffer.len());
        self.file.read_exact(&mut self.buffer[..n])?;
        if self.buffer[..n] != bytes[..n] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "native differential mismatch",
            ));
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
