//! Genuine native chunk cohorts followed by one exact root-object reducer.
//!
//! The complete partial map is independently sealed before reconciliation.
//! Original required properties, exact decimals and all source occurrences
//! retain their authority through the final privately bound cohort envelope.
use super::*;
use super::super::cohort::{Int8ExtractionMapCohortBudget, Int8ExtractionMapCohortRequirement,
    Int8ExtractionMapCohortRun, Int8ExtractionMapCohortStats, COHORT_ENVELOPE_BYTES};
use crate::native_engine::{artifact_bridge::ArtifactIdentity, portable_int8::batch::MAX_BATCH_ROWS,
    simd::Int8Kernel, strict_int8::CurrentCandidateInt8Model};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub const INT8_OBJECT_MAP_COHORT_EXECUTION: &str = "portable-int8-selected-row-partial-root-object-document-cohorts-v1";

#[derive(Serialize)]
pub struct Int8ObjectExtractionMapCohortRun {
    pub schema_version: u32,
    pub execution: &'static str,
    /// Unchanged complete partial map and original-schema reconciliation.
    pub document: Int8ObjectExtractionMapRun,
    pub cohorts: Int8ExtractionMapCohortStats,
    #[serde(skip)]
    completion_binding: [u8; 32],
}

impl Int8ObjectExtractionMapPreflight {
    pub fn cohort_execution_version(&self) -> &'static str { INT8_OBJECT_MAP_COHORT_EXECUTION }
    pub fn verify_completed_cohorts(&self, run: &Int8ObjectExtractionMapCohortRun)
        -> Result<(), Int8ObjectExtractionMapError> {
        self.verify_completed_cohorts_with_control(run, &mut VerificationOnly)
    }
    /// The original map/object seals and actual ordered row work independently
    /// check the grouping receipt. Public counters are never their own proof.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8ObjectExtractionMapCohortRun, control: &mut C)
        -> Result<(), Int8ObjectExtractionMapError> {
        poll(control)?;
        self.verify_completed_with_control(&run.document, control)?;
        let width = self.mapped.map_batch_chunks;
        let cap = self.max_result_bytes.checked_add(COHORT_ENVELOPE_BYTES)
            .ok_or(Int8ObjectExtractionMapError::Admission)?;
        if self.selected_rows().is_none() || !(1..=MAX_BATCH_ROWS).contains(&width)
            || run.schema_version != 1 || run.execution != INT8_OBJECT_MAP_COHORT_EXECUTION
            || run.cohorts.chunks != self.chunk_count() as u64
            || run.cohorts.cohorts != self.chunk_count().div_ceil(width) as u64
            || run.cohorts.cohorts != run.document.partial_map.mapped.map_batches() as u64
            || run.cohorts.planned_work != self.planned_work()
            || run.cohorts.model_work != run.document.partial_map.model_work
            || run.completion_binding != cohort_binding(run, cap, control)? {
            return Err(Int8ObjectExtractionMapError::Admission);
        }
        let mut steps = 0_u64;
        let mut longest = 0_u64;
        for (index, chunk) in run.document.partial_map.mapped.root().value().chunks().enumerate() {
            poll(control)?;
            longest = longest.max(chunk.native.model_work.forward_positions);
            if (index + 1) % width == 0 || index + 1 == self.chunk_count() {
                steps = steps.checked_add(longest).ok_or(Int8ObjectExtractionMapError::Admission)?;
                longest = 0;
            }
        }
        if steps == 0 || steps != run.cohorts.group_steps { return Err(Int8ObjectExtractionMapError::Admission); }
        poll(control)?;
        Ok(())
    }
}

impl PreparedInt8ObjectExtractionMap<'_> {
    /// Native peak over every real window, additional to both schemas, the
    /// complete retained map, reconciliation workspace and final output.
    pub fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8ExtractionMapCohortRequirement, Int8ObjectExtractionMapError> {
        self.limits.reconciliation_workspace_bytes()?;
        Ok(self.mapped.cohort_requirements(context_limit)?)
    }
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, vocabulary: &ExtractionVocabulary,
        budget: Int8ExtractionMapCohortBudget, control: &mut C)
        -> Result<(), Int8ObjectExtractionMapError> {
        poll(control)?;
        self.limits.reconciliation_workspace_bytes()?;
        Ok(self.mapped.preflight_cohorts_with_control(admitted, model, vocabulary, budget, control)?)
    }
    /// Every partial chunk uses the existing exact-schema native cohort engine.
    /// Only a complete verified map reaches the original-schema reconciler;
    /// conflicts, missing properties or later cancellation return no result.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8ExtractionMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8ObjectExtractionMapCohortRun, Int8ObjectExtractionMapError> {
        let Self { source, schema, mapped, limits, expected, .. } = self;
        let partial = mapped.execute_cohorts_with_control(admitted, model, vocabulary, budget, kernel, control)?;
        finish_cohorts(source, schema, limits, expected, partial, control)
    }
    /// One host-owned fixed team survives every chunk and final reconciliation.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], model: &CurrentCandidateInt8Model,
        vocabulary: &ExtractionVocabulary, budget: Int8ExtractionMapCohortBudget,
        kernel: Int8Kernel, executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8ObjectExtractionMapCohortRun, Int8ObjectExtractionMapError> {
        let Self { source, schema, mapped, limits, expected, .. } = self;
        let partial = mapped.execute_cohorts_with_executor_control(admitted, model, vocabulary,
            budget, kernel, executor, control)?;
        finish_cohorts(source, schema, limits, expected, partial, control)
    }
}

fn finish_cohorts<C: DecodeStepControl>(source: &str, schema: RootObjectSchema,
    limits: Int8ObjectExtractionMapLimits, expected: Int8ObjectExtractionMapPreflight,
    partial: Int8ExtractionMapCohortRun, control: &mut C)
    -> Result<Int8ObjectExtractionMapCohortRun, Int8ObjectExtractionMapError> {
    // Verify the original native cohort seal before consuming its document.
    // The final object seal then retains the private map association as well.
    expected.mapped.verify_completed_cohorts_with_control(&partial, control)?;
    let cohorts = partial.cohorts;
    let document = finish(source, schema, limits, expected, partial.document, control)?;
    let mut run = Int8ObjectExtractionMapCohortRun { schema_version: 1,
        execution: INT8_OBJECT_MAP_COHORT_EXECUTION, document, cohorts, completion_binding: [0; 32] };
    let cap = expected.max_result_bytes.checked_add(COHORT_ENVELOPE_BYTES)
        .ok_or(Int8ObjectExtractionMapError::Admission)?;
    run.completion_binding = cohort_binding(&run, cap, control)?;
    expected.verify_completed_cohorts_with_control(&run, control)?;
    poll(control)?;
    Ok(run)
}

fn cohort_binding<C: DecodeStepControl>(run: &Int8ObjectExtractionMapCohortRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8ObjectExtractionMapError> {
    let mut writer = PrivateDigest::new(b"fnlp-int8-root-object-cohort-completion-v1", cap, control)?;
    writer.hash.update(run.document.completion_binding);
    writer.value(run)?;
    Ok(writer.finish()?)
}

#[cfg(test)] mod tests;
