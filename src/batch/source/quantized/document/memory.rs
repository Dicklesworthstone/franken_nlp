//! Complete simultaneous source-document ownership before private IO. This is
//! a checked payload/reserve quote, not an execution permit or an RSS claim.
use super::Int8SourceDocumentBatchConfig;
use crate::{batch::{BatchCode, BatchFault, BatchLimits},
    native_engine::strict_int8::Int8MemoryRequirement};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceDocumentMemoryLimits {
    pub context_tokens: usize,
    pub allocator_reserve_bytes: u64,
    pub preparation_reserve_bytes: u64,
    pub io_reserve_bytes: u64,
    pub reduction_reserve_bytes: u64,
    pub encoding_workspace_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceDocumentMemoryRequirement {
    pub native: Int8MemoryRequirement,
    pub workspace_bytes: u64,
    /// NDJSON/parser/ID/output staging and explicit preparation/IO reserves.
    pub input_bytes: u64,
    /// All original-source, native-result, identity and reducer owners.
    pub document_workspace_bytes: u64,
    pub encoding_workspace_bytes: u64,
    pub output_reservation_bytes: u64,
    pub max_output_bytes: u64,
    pub max_output_tokens: u64,
}
impl Int8SourceDocumentMemoryRequirement {
    pub fn total_bytes(self) -> Result<u64, BatchFault> {
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.input_bytes,
            self.document_workspace_bytes, self.encoding_workspace_bytes, self.output_reservation_bytes])
    }
}
impl Int8SourceDocumentMemoryLimits {
    pub fn requirements(self, config: &Int8SourceDocumentBatchConfig, transport: BatchLimits)
        -> Result<Int8SourceDocumentMemoryRequirement, BatchFault> {
        config.validate()?;
        transport.validate()?;
        if self.allocator_reserve_bytes == 0 || self.preparation_reserve_bytes == 0
            || self.io_reserve_bytes == 0 || self.reduction_reserve_bytes == 0
            || self.context_tokens != config.planning.max_context_tokens
            || transport.max_document_bytes > config.mapping.chunks.max_input_bytes
            || config.mapping.reduction.max_result_bytes > transport.max_output_line_bytes {
            return Err(BatchCode::InvalidLimits.into());
        }
        let native = Int8MemoryRequirement::for_context(self.context_tokens)
            .map_err(|_| BatchCode::InvalidLimits)?;
        if native.kv_bytes != config.budget.max_kv_bytes { return Err(BatchCode::Admission.into()); }
        let max_output_bytes = config.mapping.reduction.max_result_bytes as u64;
        let max_output_tokens = config.max_output_tokens()?;
        let quote = Int8SourceDocumentMemoryRequirement {
            native,
            workspace_bytes: sum(&[native.rope_bytes, native.scratch_payload_bound, self.allocator_reserve_bytes])?,
            input_bytes: sum(&[mul(transport.max_line_bytes as u64, 8)?,
                mul(transport.max_output_line_bytes as u64, 4)?, mul(transport.max_epoch_ids as u64, 128)?,
                transport.max_epoch_id_bytes as u64, self.preparation_reserve_bytes, self.io_reserve_bytes])?,
            document_workspace_bytes: config.workspace_bytes(self.reduction_reserve_bytes)?,
            encoding_workspace_bytes: self.encoding_workspace_bytes,
            output_reservation_bytes: sum(&[mul(max_output_bytes, 4)?, mul(max_output_tokens, 8)?, 4096])?,
            max_output_bytes, max_output_tokens,
        };
        quote.total_bytes()?;
        Ok(quote)
    }
}
fn sum(values: &[u64]) -> Result<u64, BatchFault> {
    values.iter().try_fold(0_u64, |total, value| total.checked_add(*value)
        .ok_or_else(|| BatchCode::InvalidLimits.into()))
}
fn mul(left: u64, right: u64) -> Result<u64, BatchFault> {
    left.checked_mul(right).ok_or_else(|| BatchCode::InvalidLimits.into())
}
