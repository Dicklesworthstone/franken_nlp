//! Pure simultaneous-ownership quote shared by summary hosts and CLI before
//! private IO. This prices modeled payloads and explicit caller reserves; it
//! grants no execution permit and is not an observed process RSS ceiling.
use super::{Int8SummaryDocumentBatchConfig, SUMMARY_DOCUMENT_CHUNK_METADATA_BYTES};
use crate::{
    batch::BatchLimits,
    corpus::summarize::CorpusBullet,
    native_engine::strict_int8::Int8MemoryRequirement,
    tasks::{summarize::SourceCitation, source_planning::quantized::long::Int8SourceMapError},
    validation::grounded_fields::{SourceFieldEvidence, VerifiedSourceSpan},
};

/// Complete scalar/document ownership plus the separately bounded discovery
/// window. The document native fields already contain the sequential phase
/// peak, so callers must not add cohort.native to them a second time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentCohortMemoryRequirement {
    pub document: Int8SummaryDocumentMemoryRequirement,
    pub cohort: crate::tasks::source_planning::quantized::long::cohort::Int8SourceMapCohortRequirement,
}
impl Int8SummaryDocumentCohortMemoryRequirement {
    pub fn cohort_budget(self, context_limit: usize)
        -> crate::tasks::source_planning::quantized::long::cohort::Int8SourceMapCohortBudget {
        super::cohort::budget_for(self.cohort, context_limit)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentMemoryLimits {
    pub context_tokens: usize,
    pub allocator_reserve_bytes: u64,
    pub preparation_reserve_bytes: u64,
    pub io_reserve_bytes: u64,
    pub reduction_reserve_bytes: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentMemoryRequirement {
    pub native: Int8MemoryRequirement,
    pub workspace_bytes: u64,
    /// Transport, original source, all encoding rails and simultaneous frozen,
    /// reconstructed and admitted discovery/continuation identity owners.
    pub input_bytes: u64,
    /// Complete map frontier, exact reducer/evidence payload, native source
    /// validation and all retained hierarchy passes and level witnesses.
    pub document_workspace_bytes: u64,
    pub output_reservation_bytes: u64,
    pub max_output_bytes: u64,
    /// Composed summaries retain discovery and continuation native token IDs.
    /// Exact summary aggregation retains semantic text/citations only.
    pub max_output_tokens: u64,
}
impl Int8SummaryDocumentMemoryLimits {
    /// Quote every live native row, mask/cursor/result envelope and the original
    /// complete evidence frontier before any population record is consumed.
    /// Only one final cohort envelope is added to the externally visible cap.
    pub fn cohort_requirements(self, config: Int8SummaryDocumentBatchConfig, transport: BatchLimits,
        selected: crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits)
        -> Result<Int8SummaryDocumentCohortMemoryRequirement, Int8SourceMapError> {
        use crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES;
        let mut document = self.requirements(config, transport)?;
        let cohort = super::cohort::native_requirements(config, selected)?;
        document.native = cohort.native;
        document.workspace_bytes = sum(&[cohort.native.rope_bytes,
            cohort.native.scratch_payload_bound, self.allocator_reserve_bytes])?;
        // Exact aggregation may materialize every candidate and every source
        // occurrence before top-k. Its independent quote is never reduced by
        // the number of final bullets or by a small serialized result limit.
        let reducer = if config.synthesis.is_none() {
            config.aggregation.cohort_reduction_workspace_bytes()
                .map_err(|_| Int8SourceMapError::InvalidLimits)?
        } else { 0 };
        document.document_workspace_bytes = sum(&[document.document_workspace_bytes,
            cohort.workspace_bytes, reducer])?;
        document.max_output_bytes = sum(&[document.max_output_bytes, COHORT_ENVELOPE_BYTES])?;
        if document.max_output_bytes > transport.max_output_line_bytes as u64 {
            return Err(Int8SourceMapError::InvalidLimits);
        }
        document.output_reservation_bytes = sum(&[document.output_reservation_bytes,
            mul(COHORT_ENVELOPE_BYTES, 4)?])?;
        sum(&[document.native.kv_bytes, document.workspace_bytes, document.input_bytes,
            document.document_workspace_bytes, document.output_reservation_bytes])?;
        Ok(Int8SummaryDocumentCohortMemoryRequirement { document, cohort })
    }

    pub fn requirements(self, config: Int8SummaryDocumentBatchConfig, transport: BatchLimits)
        -> Result<Int8SummaryDocumentMemoryRequirement, Int8SourceMapError> {
        config.validate().map_err(|_| Int8SourceMapError::InvalidLimits)?;
        transport.validate().map_err(|_| Int8SourceMapError::InvalidLimits)?;
        if self.allocator_reserve_bytes == 0 || self.preparation_reserve_bytes == 0
            || self.io_reserve_bytes == 0 || self.reduction_reserve_bytes == 0
            || self.context_tokens != config.planning.max_context_tokens
            || self.context_tokens != config.mapping.chunks.context_tokens
            || config.mapping.chunks.max_input_bytes > transport.max_document_bytes
            || config.max_result_bytes() > transport.max_output_line_bytes as u64 {
            return Err(Int8SourceMapError::InvalidLimits);
        }
        let native = Int8MemoryRequirement::for_context(self.context_tokens)
            .map_err(|_| Int8SourceMapError::InvalidLimits)?;
        if native.kv_bytes != config.budget.max_kv_bytes { return Err(Int8SourceMapError::Admission); }
        let chunks = config.mapping.chunks.max_chunks as u64;
        let passes = config.continuation_passes() as u64;
        // Common CorpusLimits transport quote, allowing the host to add the
        // document delta without charging its existing transport owner twice.
        let transport_bytes = sum(&[mul(transport.max_line_bytes as u64, 8)?,
            mul(transport.max_output_line_bytes as u64, 4)?, mul(transport.max_epoch_ids as u64, 128)?,
            transport.max_epoch_id_bytes as u64, self.preparation_reserve_bytes, self.io_reserve_bytes])?;
        let input_bytes = sum(&[transport_bytes, mul(config.mapping.chunks.max_input_bytes as u64, 64)?,
            mul(sum(&[chunks, passes])?, SUMMARY_DOCUMENT_CHUNK_METADATA_BYTES)?])?;

        // No intermediate top-k is assumed. Native map receipts coexist with
        // the entire live reduction frontier before serialized caps are checked.
        let staged = mul(sum(&[mul(config.budget.max_output_bytes, chunks)?,
            config.mapping.reduction.max_live_value_bytes as u64])?, 4)?;
        let map_tokens = mul(mul(u64::from(config.budget.max_output_tokens), chunks)?, 8)?;
        // One native verifier may coexist with all retained map/reducer data.
        // Its authority is separately reserved for every possible native call.
        let source = config.planning.source.verification;
        let source_fields = mul(source.max_fields as u64, std::mem::size_of::<SourceFieldEvidence>() as u64)?;
        let source_spans = mul(source.max_matches as u64, mul(std::mem::size_of::<VerifiedSourceSpan>() as u64, 2)?)?;
        let common = sum(&[staged, map_tokens, source_fields, source_spans, self.reduction_reserve_bytes])?;
        let document_workspace_bytes = match (config.synthesis, config.hierarchy) {
            (None, None) => {
                let limits = config.aggregation.aggregation;
                sum(&[common,
                    mul(limits.max_unique_bullets as u64, std::mem::size_of::<CorpusBullet>() as u64)?,
                    mul(limits.max_citations as u64, std::mem::size_of::<SourceCitation>() as u64)?,
                    mul(limits.max_evidence_spans as u64, mul(std::mem::size_of::<VerifiedSourceSpan>() as u64, 2)?)?])?
            }
            (Some(limits), hierarchy) => {
                // Joined quotes, original coordinate fanout, prefix tables and
                // two frontier generations share this complete evidence bound.
                // The independent verification pool is never multiplied by levels.
                let evidence = sum(&[mul(limits.max_evidence_bytes as u64, 64)?,
                    mul(limits.max_evidence_segments as u64, 128)?,
                    mul(limits.verification.max_matches as u64, 128)?,
                    mul(limits.verification.max_fields as u64, 128)?])?;
                let per_pass = sum(&[mul(config.budget.max_output_bytes, 4)?,
                    mul(u64::from(config.budget.max_output_tokens), 8)?])?;
                let witnesses = match hierarchy {
                    Some(hierarchy) => sum(&[mul(hierarchy.max_passes as u64, 256)?,
                        mul(hierarchy.max_levels as u64, 128)?])?,
                    None => 0,
                };
                sum(&[common, evidence, mul(per_pass, passes)?, witnesses])?
            }
            (None, Some(_)) => return Err(Int8SourceMapError::InvalidLimits),
        };
        let max_output_bytes = config.max_result_bytes();
        let max_output_tokens = config.retained_output_tokens().map_err(|_| Int8SourceMapError::InvalidLimits)?;
        let required = Int8SummaryDocumentMemoryRequirement {
            native, workspace_bytes: sum(&[native.rope_bytes, native.scratch_payload_bound, self.allocator_reserve_bytes])?,
            input_bytes, document_workspace_bytes,
            output_reservation_bytes: sum(&[mul(max_output_bytes, 4)?, mul(max_output_tokens, 8)?, 4096])?,
            max_output_bytes, max_output_tokens,
        };
        sum(&[required.native.kv_bytes, required.workspace_bytes, required.input_bytes,
            required.document_workspace_bytes, required.output_reservation_bytes])?;
        Ok(required)
    }
}
fn sum(values: &[u64]) -> Result<u64, Int8SourceMapError> {
    values.iter().try_fold(0_u64, |n, value| n.checked_add(*value).ok_or(Int8SourceMapError::InvalidLimits))
}
fn mul(left: u64, right: u64) -> Result<u64, Int8SourceMapError> {
    left.checked_mul(right).ok_or(Int8SourceMapError::InvalidLimits)
}

#[cfg(test)] mod tests;
