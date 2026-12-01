//! Exact union of typed surface proposals from an authenticated native document map.
//! Occurrences are scoped to the chunks which proposed that surface/type. Two
//! equal surfaces can name different people; this reducer does no coreference.
use super::*;
use crate::tasks::source_planning::entity_reduction::{Union, UnionError};
pub use crate::tasks::source_planning::entity_reduction::{
    DocumentEntityLimits as Int8EntityLimits, DocumentEntity, EntityChunkEvidence, ENTITY_REDUCTION_POLICY,
};

pub const INT8_ENTITY_REDUCTION_EXECUTION: &str = "portable-int8-ner-document-union-v1";

impl Int8EntityLimits {
    pub fn workspace_bytes(self) -> Result<u64, Int8SourceMapError> {
        self.required_workspace_bytes().ok_or(Int8SourceMapError::InvalidLimits)
    }
    pub fn validate(self, mapping: Int8SourceMapLimits) -> Result<(), Int8SourceMapError> {
        self.workspace_bytes()?;
        if self.max_result_bytes > mapping.reduction.max_result_bytes {
            return Err(Int8SourceMapError::InvalidLimits);
        }
        Ok(())
    }
}

#[derive(Serialize)]
pub struct Int8DocumentEntityRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub reduction_policy: &'static str,
    pub numerics_profile: &'static str,
    pub source_span: VerifiedSourceSpan,
    pub mapped_chunks: usize,
    pub planned_model_work: Int8Work,
    pub model_work: Int8Work,
    pub reserved_mask_node_visits: u64,
    pub mask_node_visit_charge: u64,
    pub proposal_count: usize,
    pub evidence_span_count: usize,
    pub verification_scan_work: u64,
    pub entities: Vec<DocumentEntity>,
}

impl PreparedInt8SourceMap<'_> {
    pub fn check_entities(&self, limits: Int8EntityLimits) -> Result<(), Int8SourceMapError> {
        limits.validate(self.limits)?;
        if self.expected.task != BuiltInTask::Ner { return Err(Int8SourceMapError::InvalidLimits); }
        Ok(())
    }
}
impl Int8SourceMapPreflight {
    pub fn reduce_entities_with_control<C: DecodeStepControl>(&self, map: &Int8SourceMapRun,
        limits: Int8EntityLimits, control: &mut C) -> Result<Int8DocumentEntityRun, Int8SourceMapError> {
        checkpoint(control)?;
        limits.workspace_bytes()?;
        if self.task != BuiltInTask::Ner || limits.max_result_bytes as u64 > self.max_result_bytes {
            return Err(Int8SourceMapError::InvalidLimits);
        }
        // This checks the private request and entire map payload commitment.
        // The bound native map already compared every local slice with the
        // original UTF-8 bytes and verified both scalar endpoints when lifting.
        self.verify_completed_with_control(map, control)?;
        let mut union = Union::new(limits);
        for chunk in map.mapped.root().value().chunks() {
            checkpoint(control)?;
            let SourceTaskResult::Ner(ner) = &chunk.native.result else { return Err(Int8SourceError::InvalidResult.into()); };
            let fields = chunk.original_spans.iter().map(|field| match field.field {
                SourceMapField::Entity { index } => Some((index, field.spans.as_slice())),
                _ => None,
            });
            union.add_chunk(chunk.chunk_id, chunk.source_span, &ner.entities, fields, control).map_err(union_error)?;
        }
        let union = union.finish(control).map_err(union_error)?;
        let result = Int8DocumentEntityRun { schema_version: 1, execution: INT8_ENTITY_REDUCTION_EXECUTION,
            reduction_policy: ENTITY_REDUCTION_POLICY, numerics_profile: STRICT_INT8_PROFILE,
            source_span: self.source_span, mapped_chunks: self.chunks, planned_model_work: map.planned_model_work,
            model_work: map.model_work, reserved_mask_node_visits: map.reserved_mask_node_visits,
            mask_node_visit_charge: map.mask_node_visit_charge, proposal_count: union.proposals,
            evidence_span_count: union.spans, verification_scan_work: union.work, entities: union.entities };
        // Stream the final JSON through the same checked writer used by the
        // map. No serialized document-sized buffer is needed to enforce the cap.
        question::binding::composed_result(b"fnlp-int8-entity-document-result-v1", self.request_binding,
            &[map.result_binding], &result, limits.max_result_bytes as u64, control)?;
        Ok(result)
    }
}

fn union_error(error: UnionError) -> Int8SourceMapError {
    match error {
        UnionError::InvalidEvidence => Int8SourceError::InvalidResult.into(),
        UnionError::WorkLimit => Int8SourceMapError::WorkLimit,
        UnionError::Allocation => Int8SourceMapError::Allocation,
        UnionError::Cancelled(cause) => Int8SourceError::Cancelled(cause).into(),
    }
}

#[cfg(test)] mod tests;
