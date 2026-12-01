//! Exact typed-mention union shared by complete native NER maps.
use std::collections::BTreeMap;
use serde::Serialize;
use crate::{
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
    tasks::ner::{EntityType, NamedEntity},
    validation::grounded_fields::{SourceOccurrence, VerifiedSourceSpan},
};
pub const ENTITY_REDUCTION_POLICY: &str = "exact-surface-type-contributing-chunks-v1";

#[derive(Clone, Copy, Debug, Serialize)]
pub struct DocumentEntityLimits {
    pub max_proposals: usize,
    pub max_evidence_spans: usize,
    pub max_scan_work: u64,
    pub max_result_bytes: usize,
}
impl Default for DocumentEntityLimits {
    fn default() -> Self {
        Self { max_proposals: 16_384, max_evidence_spans: 65_536,
            max_scan_work: 64 * 1024 * 1024, max_result_bytes: 4 * 1024 * 1024 }
    }
}
impl DocumentEntityLimits {
    /// Both map verification and the subsequent exact union debit the stream's
    /// original-source verification allowance before native execution.
    pub fn combined_verification(self, map: crate::validation::grounded_fields::GroundingBudget)
        -> Option<crate::validation::grounded_fields::GroundingBudget> {
        use crate::validation::grounded_fields::GroundingBudget;
        Some(GroundingBudget {
            max_fields: map.max_fields.checked_add(self.max_proposals)?,
            max_matches: map.max_matches.checked_add(self.max_evidence_spans)?,
            max_scan_steps: map.max_scan_steps.checked_add(self.max_scan_work)?,
        })
    }

    /// Additional modeled storage alongside the already charged complete map.
    pub fn required_workspace_bytes(self) -> Option<u64> {
        if !(1..=65_536).contains(&self.max_proposals)
            || !(1..=1_048_576).contains(&self.max_evidence_spans)
            || !(1..=1_000_000_000_000).contains(&self.max_scan_work)
            || !(1..=64 * 1024 * 1024).contains(&self.max_result_bytes) {
            return None;
        }
        Some(self.max_proposals as u64 * 512 + self.max_evidence_spans as u64 * 64
            + self.max_result_bytes as u64)
    }
}

#[derive(Serialize)]
pub struct EntityChunkEvidence {
    pub chunk_id: usize,
    /// Ambiguity applies to this native proposal in its own source chunk.
    pub occurrence: SourceOccurrence,
    /// All matching occurrences in this chunk, in original document coordinates.
    pub spans: Vec<VerifiedSourceSpan>,
}
#[derive(Serialize)]
pub struct DocumentEntity {
    pub text: String,
    pub entity_type: EntityType,
    pub contributing_chunks: Vec<EntityChunkEvidence>,
}

#[derive(Debug)]
pub(super) enum UnionError { InvalidEvidence, WorkLimit, Allocation, Cancelled(DecodeCancellationKind) }

fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), UnionError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(UnionError::Cancelled(cause)),
        None => Ok(()),
    }
}

pub(super) struct FinishedUnion {
    pub(super) proposals: usize,
    pub(super) spans: usize,
    pub(super) work: u64,
    pub(super) entities: Vec<DocumentEntity>,
}
pub(super) struct Union<'a> {
    limits: DocumentEntityLimits,
    rows: BTreeMap<(EntityType, &'a str), Vec<EntityChunkEvidence>>,
    proposals: usize,
    spans: usize,
    work: u64,
    text_bytes: usize,
}
impl<'a> Union<'a> {
    pub(super) fn new(limits: DocumentEntityLimits) -> Self {
        Self { limits, rows: BTreeMap::new(), proposals: 0, spans: 0, work: 0, text_bytes: 0 }
    }
    pub(super) fn add_chunk<'s, C: DecodeStepControl>(&mut self, chunk_id: usize, span: VerifiedSourceSpan,
        entities: &'a [NamedEntity], fields: impl ExactSizeIterator<Item = Option<(usize, &'s [VerifiedSourceSpan])>>,
        control: &mut C) -> Result<(), UnionError> {
        checkpoint(control)?;
        if entities.len() != fields.len() { return Err(UnionError::InvalidEvidence); }
        for (index, (entity, field)) in entities.iter().zip(fields).enumerate() {
            let (field_index, spans) = field.ok_or(UnionError::InvalidEvidence)?;
            if index != field_index { return Err(UnionError::InvalidEvidence); }
            self.add(chunk_id, span, entity, spans, control)?;
        }
        Ok(())
    }

    pub(super) fn finish(self, control: &mut impl DecodeStepControl) -> Result<FinishedUnion, UnionError> {
        let mut entities = Vec::new();
        entities.try_reserve_exact(self.rows.len()).map_err(|_| UnionError::Allocation)?;
        for ((entity_type, text), contributing_chunks) in self.rows {
            checkpoint(control)?;
            let mut owned = String::new();
            owned.try_reserve_exact(text.len()).map_err(|_| UnionError::Allocation)?;
            owned.push_str(text);
            entities.push(DocumentEntity { text: owned, entity_type, contributing_chunks });
        }
        Ok(FinishedUnion { proposals: self.proposals, spans: self.spans, work: self.work, entities })
    }

    fn add<C: DecodeStepControl>(&mut self, chunk_id: usize, chunk: VerifiedSourceSpan,
        entity: &'a NamedEntity, original: &[VerifiedSourceSpan], control: &mut C) -> Result<(), UnionError> {
        checkpoint(control)?;
        if self.proposals == self.limits.max_proposals { return Err(UnionError::WorkLimit); }
        self.proposals += 1;
        self.work = self.work.checked_add(entity.text.len() as u64)
            .and_then(|n| n.checked_add(original.len() as u64)).filter(|&n| n <= self.limits.max_scan_work)
            .ok_or(UnionError::WorkLimit)?;
        let occurrence = if original.len() == 1 { SourceOccurrence::Anchored } else { SourceOccurrence::Ambiguous };
        if entity.text.is_empty() || original.is_empty() || entity.spans.len() != original.len()
            || entity.occurrence != occurrence { return Err(UnionError::InvalidEvidence); }

        let key = (entity.entity_type, entity.text.as_str());
        let row = self.rows.entry(key).or_default();
        if row.is_empty() {
            self.text_bytes = self.text_bytes.checked_add(entity.text.len())
                .filter(|&n| n <= self.limits.max_result_bytes).ok_or(UnionError::WorkLimit)?;
        }
        let repeated = row.last().filter(|last| last.chunk_id == chunk_id);
        if repeated.is_some_and(|last| last.spans.len() != original.len()) { return Err(UnionError::InvalidEvidence); }
        if repeated.is_none() {
            self.spans = self.spans.checked_add(original.len())
                .filter(|&n| n <= self.limits.max_evidence_spans).ok_or(UnionError::WorkLimit)?;
        }
        for (i, (local, global)) in entity.spans.iter().zip(original).enumerate() {
            checkpoint(control)?;
            if local.byte_end.checked_sub(local.byte_start) != Some(entity.text.len())
                || global.scalar_end <= global.scalar_start || global.byte_end > chunk.byte_end
                || global.scalar_end > chunk.scalar_end
                || chunk.byte_start.checked_add(local.byte_start) != Some(global.byte_start)
                || chunk.byte_start.checked_add(local.byte_end) != Some(global.byte_end)
                || chunk.scalar_start.checked_add(local.scalar_start) != Some(global.scalar_start)
                || chunk.scalar_start.checked_add(local.scalar_end) != Some(global.scalar_end)
                || (i > 0 && original[i - 1].byte_start >= global.byte_start)
                || repeated.is_some_and(|last| last.spans[i] != *global) {
                return Err(UnionError::InvalidEvidence);
            }
        }
        if repeated.is_none() {
            let mut spans = Vec::new();
            spans.try_reserve_exact(original.len()).map_err(|_| UnionError::Allocation)?;
            for page in original.chunks(1024) {
                checkpoint(control)?;
                spans.extend_from_slice(page);
            }
            row.try_reserve(1).map_err(|_| UnionError::Allocation)?;
            row.push(EntityChunkEvidence { chunk_id, occurrence, spans });
        }
        Ok(())
    }
}
