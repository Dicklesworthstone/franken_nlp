//! Document-wide typed entities and original-coordinate evidence from a completed INT4 NER map.
use super::*;
use crate::tasks::source_planning::entity_reduction::{Union, UnionError};
pub use crate::tasks::source_planning::entity_reduction::{
    DocumentEntityLimits as Int4EntityLimits, DocumentEntity, EntityChunkEvidence, ENTITY_REDUCTION_POLICY,
};

pub const INT4_ENTITY_REDUCTION_EXECUTION: &str = "grouped-int4-ner-document-union-v1";

#[derive(Serialize)]
pub struct Int4DocumentEntityRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub reduction_policy: &'static str,
    pub numerics_profile: &'static str,
    pub group_width: usize,
    pub source_span: VerifiedSourceSpan,
    pub mapped_chunks: usize,
    pub planned_model_work: Int4Work,
    pub model_work: Int4Work,
    pub reserved_mask_node_visits: u64,
    pub mask_node_visit_charge: u64,
    pub proposal_count: usize,
    pub evidence_span_count: usize,
    pub verification_scan_work: u64,
    pub entities: Vec<DocumentEntity>,
}

impl Int4SourceMapPreflight {
    pub fn reduce_entities_with_control<C: DecodeStepControl>(&self, map: &Int4SourceMapRun,
        limits: Int4EntityLimits, control: &mut C) -> Result<Int4DocumentEntityRun, Int4SourceMapError> {
        checkpoint(control)?;
        limits.required_workspace_bytes().ok_or(Int4SourceMapError::InvalidLimits)?;
        if self.task_spec != NER_TASK_VERSION || limits.max_result_bytes as u64 > self.max_result_bytes {
            return Err(Int4SourceMapError::InvalidLimits);
        }
        // This checks the private request and entire map payload commitment.
        // The bound native map already compared every local slice with the
        // original UTF-8 bytes and verified both scalar endpoints when lifting.
        self.verify_completed_with_control(map, control)?;
        let mut union = Union::new(limits);
        for chunk in map.mapped.root().value().chunks() {
            checkpoint(control)?;
            let SourceTaskResult::Ner(ner) = &chunk.native.result else { return Err(Int4SourceError::InvalidResult.into()); };
            let fields = chunk.original_spans.iter().map(|field| match field.field {
                SourceMapField::Entity { index } => Some((index, field.spans.as_slice())),
                _ => None,
            });
            union.add_chunk(chunk.chunk_id, chunk.source_span, &ner.entities, fields, control).map_err(union_error)?;
        }
        let union = union.finish(control).map_err(union_error)?;
        let result = Int4DocumentEntityRun { schema_version: 1, execution: INT4_ENTITY_REDUCTION_EXECUTION,
            reduction_policy: ENTITY_REDUCTION_POLICY, numerics_profile: STRICT_INT4_PROFILE,
            group_width: self.group_width, source_span: self.source_span, mapped_chunks: self.chunks, planned_model_work: map.planned_model_work,
            model_work: map.model_work, reserved_mask_node_visits: map.reserved_mask_node_visits,
            mask_node_visit_charge: map.mask_node_visit_charge, proposal_count: union.proposals,
            evidence_span_count: union.spans, verification_scan_work: union.work, entities: union.entities };
        // Stream the final JSON through the same checked writer used by the
        // map. No serialized document-sized buffer is needed to enforce the cap.
        completion_binding::result(b"fnlp-int4-entity-document-result-v1", self.request_binding,
            map.request_binding, map.result_binding, &result, limits.max_result_bytes as u64, control)?;
        Ok(result)
    }
}

fn union_error(error: UnionError) -> Int4SourceMapError {
    match error {
        UnionError::InvalidEvidence => Int4SourceError::InvalidResult.into(),
        UnionError::WorkLimit => Int4SourceMapError::WorkLimit,
        UnionError::Allocation => Int4SourceMapError::Allocation,
        UnionError::Cancelled(cause) => Int4SourceError::Cancelled(cause).into(),
    }
}
