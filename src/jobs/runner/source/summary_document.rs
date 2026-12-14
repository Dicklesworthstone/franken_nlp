//! Durable complete-source INT8 summaries with fixed aggregation or synthesis.
//! The resident factory remains the sole native plan/execution authority.
//! Authenticated original envelopes bind the source; no chunk is a journal item.
use super::*;
use std::sync::Arc;
use crate::{
    batch::source::quantized::summary::{Int8SummaryDocumentBatchConfig, Int8SummaryDocumentBatchPlanner,
        Int8SummaryDocumentBatchAdmission, Int8SummaryDocumentRun, NativeInt8SummaryDocumentBatch,
        PreparedInt8SummaryDocument, encoding::EncodingRecipe},
    corpus::summarize::{CorpusSummaryLimits, SUMMARY_REDUCTION_POLICY},
    jobs::{JobLimits, summary_document::check_limits},
    tasks::{summarize::SummaryOptions, mapreduce::{CHUNK_PROFILE, ChunkLimits, ExecutionLimits},
        source_planning::quantized::long::{Int8SourceMapLimits,
            summary::{INT8_CORPUS_SUMMARY_EXECUTION, Int8SummaryLimits,
                synthesis::{INT8_SUMMARY_SYNTHESIS_EXECUTION, SummarySynthesisLimits,
                    hierarchy::{INT8_SUMMARY_HIERARCHY_EXECUTION, SummaryHierarchyLimits}}}}},
    validation::grounded_fields::GroundingBudget,
};
pub use crate::batch::source::quantized::summary::SummaryDocumentArgs;
pub mod cohort;
pub mod memory {
    pub use crate::jobs::summary_document::{Int8SummaryDocumentJobMemoryLimits,
        Int8SummaryDocumentJobMemoryRequirement, Int8SummaryDocumentCohortJobMemoryRequirement};
}
const RECIPE_BYTES: usize = 1024 * 1024 - 1024;

/// Fixed policy only; private source bytes occur exclusively in authenticated
/// original item envelopes. No deserializable task or result authority.
#[derive(Serialize)]
pub struct Int8SummaryDocumentJobRecipe {
    version: u32,
    dependency_scope: &'static str,
    input_policy: &'static str,
    execution: &'static str,
    chunk_profile: &'static str,
    reservation_policy: &'static str,
    summary_reduction_policy: &'static str,
    source: Int8SourceJobRecipe,
    options: SummaryOptions,
    synthesis_options: SummaryOptions,
    mapping: MappingRecipe,
    aggregation: AggregationRecipe,
    #[serde(skip_serializing_if = "Option::is_none")]
    synthesis: Option<SynthesisRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hierarchy: Option<SummaryHierarchyLimits>,
    max_verification: GroundingBudget,
    max_synthesis_verification: GroundingBudget,
    max_summary_scan_steps: u64,
    max_attempts: u64,
    max_stored_result_bytes: u64,
    max_output_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill: Option<PrefillRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<EncodingRecipe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    discovery_cohorts: Option<DiscoveryCohortsRecipe>,
}
#[derive(Serialize)]
struct MappingRecipe {
    chunks: ChunkLimits, reduction: ExecutionLimits, max_model_work: Int8Work,
    max_trie_node_visits: usize, checkpoint_interval_nodes: usize,
    mask_visits_per_chunk: u64, max_mask_visits: u64,
}
#[derive(Serialize)]
struct AggregationRecipe { aggregation: CorpusSummaryLimits, max_bullets: usize, max_result_bytes: usize }
#[derive(Serialize)]
struct SynthesisRecipe { max_evidence_segments: usize, max_evidence_bytes: usize, verification: GroundingBudget }
#[derive(Serialize)]
struct PrefillRecipe { max_batch_rows: usize, max_extra_scratch_bytes: u64 }
#[derive(Serialize)]
struct DiscoveryCohortsRecipe {
    execution: &'static str,
    max_chunks: usize,
    max_rows_per_step: usize,
}
impl Int8SummaryDocumentJobRecipe {
    fn new(compiler: &Int8SummaryDocumentBatchPlanner, limits: JobLimits, prefill: Option<Int8PrefillLimits>)
        -> Result<Self, BatchFault> {
        // Exhaustive projections force future policy fields into resume
        // authority instead of accidentally ignoring a new mutable setting.
        let Int8SummaryDocumentBatchConfig { options, synthesis_options, budget, planning, mapping,
            aggregation, synthesis, hierarchy, max_model_work, max_mask_visits, max_verification,
            max_synthesis_verification, max_summary_scan_steps } = *compiler.config();
        let Int8SourceMapLimits { chunks, reduction, max_model_work: per_document_work,
            mask_limits, mask_visits_per_chunk, max_mask_visits: per_document_masks } = mapping;
        let MaskWorkLimits { max_trie_node_visits, checkpoint_interval_nodes } = mask_limits;
        let Int8SummaryLimits { aggregation, max_bullets, max_result_bytes } = aggregation;
        let CorpusSummaryLimits { max_unique_bullets, max_citations, max_evidence_spans,
            max_value_bytes, max_scan_steps } = aggregation;
        let aggregation = AggregationRecipe { aggregation: CorpusSummaryLimits {
            max_unique_bullets, max_citations, max_evidence_spans, max_value_bytes, max_scan_steps },
            max_bullets, max_result_bytes };
        let native = Int8SourceBatchLimits { max_model_work, masks: SourceMaskBudget {
            per_mask: mask_limits, max_visits_per_item: per_document_masks, max_visits_per_run: max_mask_visits } };
        let source = Int8SourceJobRecipe::new(budget, planning, native, None);
        let synthesis = synthesis.map(|SummarySynthesisLimits { max_evidence_segments,
            max_evidence_bytes, verification }| SynthesisRecipe {
                max_evidence_segments, max_evidence_bytes, verification });
        let hierarchy = hierarchy.map(|SummaryHierarchyLimits { max_levels, max_passes,
            max_tokenizer_calls, max_tokenizer_bytes }| SummaryHierarchyLimits {
                max_levels, max_passes, max_tokenizer_calls, max_tokenizer_bytes });
        let execution = if hierarchy.is_some() { INT8_SUMMARY_HIERARCHY_EXECUTION }
            else if synthesis.is_some() { INT8_SUMMARY_SYNTHESIS_EXECUTION }
            else { INT8_CORPUS_SUMMARY_EXECUTION };
        let prefill = prefill.map(|limits| {
            limits.validate().map_err(|_| BatchCode::InvalidLimits)?;
            Ok::<_, BatchFault>(PrefillRecipe { max_batch_rows: limits.max_batch_rows,
                max_extra_scratch_bytes: limits.max_extra_scratch_bytes })
        }).transpose()?;
        let recipe = Self { version: 1, dependency_scope: "item-local-complete-source-summary",
            input_policy: "original-source-fixed-summary-policy-v1", execution,
            chunk_profile: CHUNK_PROFILE,
            reservation_policy: "exact-five-axis-mask-source-verification-summary-reduction-durable-attempts-v1",
            summary_reduction_policy: SUMMARY_REDUCTION_POLICY,
            source, options, synthesis_options,
            mapping: MappingRecipe { chunks, reduction, max_model_work: per_document_work,
                max_trie_node_visits, checkpoint_interval_nodes, mask_visits_per_chunk, max_mask_visits: per_document_masks },
            aggregation, synthesis, hierarchy, max_verification, max_synthesis_verification,
            max_summary_scan_steps, max_attempts: limits.max_attempts,
            max_stored_result_bytes: compiler.max_result_bytes(), max_output_tokens: compiler.max_output_tokens(),
            prefill, input_encoding: compiler.encoding_recipe()?, discovery_cohorts: None };
        bounded_json(&recipe, RECIPE_BYTES).map_err(|_| BatchCode::InvalidLimits)?;
        Ok(recipe)
    }
}

pub struct Int8SummaryDocumentJobPlanner {
    compiler: Int8SummaryDocumentBatchPlanner, recipe: Int8SummaryDocumentJobRecipe,
    limits: JobLimits, prefill: Option<Int8PrefillLimits>,
}
impl Int8SummaryDocumentJobPlanner {
    pub fn new(compiler: Int8SummaryDocumentBatchPlanner, limits: JobLimits) -> Result<Self, BatchFault> {
        check_limits(*compiler.config(), limits)?;
        let recipe = Int8SummaryDocumentJobRecipe::new(&compiler, limits, None)?;
        Ok(Self { compiler, recipe, limits, prefill: None })
    }
    /// One retained operation pays prepare and reconstruction for each pending
    /// original document. Tokenizer work is invocation-local, not a journal counter.
    pub fn with_map_document_encoding(mut self, policy: UntrustedEncoding, complete: SafeBpeWorkLimits)
        -> Result<Self, BatchFault> {
        self.compiler = self.compiler.with_map_document_encoding(policy, complete)?;
        self.recipe = Int8SummaryDocumentJobRecipe::new(&self.compiler, self.limits, self.prefill)?;
        Ok(self)
    }
    /// Bind prompt morsels and their complete separate workspace into resume
    /// policy. Changing schedule invalidates every previously prepared owner.
    pub fn with_layer_major_prefill(mut self, prefill: Int8PrefillLimits) -> Result<Self, BatchFault> {
        prefill.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.compiler.reset_preparation_owner(); self.prefill = Some(prefill);
        self.recipe = Int8SummaryDocumentJobRecipe::new(&self.compiler, self.limits, self.prefill)?;
        Ok(self)
    }
    pub fn prefill_limits(&self) -> Option<Int8PrefillLimits> { self.prefill }
    pub fn batch_planner(&self) -> &Int8SummaryDocumentBatchPlanner { &self.compiler }
    pub fn retained_owners(&self) -> Arc<SourceTaskPlanner> { self.compiler.retained_owners() }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.compiler.execution_identity() }
    pub fn config(&self) -> &Int8SummaryDocumentBatchConfig { self.compiler.config() }
    pub fn job_limits(&self) -> JobLimits { self.limits }
    pub fn job_recipe(&self) -> &Int8SummaryDocumentJobRecipe { &self.recipe }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.compiler.document_encoding() }
    pub fn map_document_encoding_limits(&self) -> Option<SafeBpeWorkLimits> { self.compiler.map_document_encoding_limits() }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> { self.compiler.encoding_workspace_bytes() }
    pub fn task_budget(&self) -> TaskBudget { self.config().budget }
    pub fn planning_limits(&self) -> SourcePlanningLimits { self.config().planning }
    pub fn document_limits(&self) -> Int8SourceMapLimits { self.config().mapping }
    pub fn max_result_bytes(&self) -> u64 { self.compiler.max_result_bytes() }
    pub fn max_output_tokens(&self) -> u64 { self.compiler.max_output_tokens() }
    pub fn retained_defaults_bytes(&self) -> Result<u64, BatchFault> { Ok(0) }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        if limits != self.limits { return Err(BatchCode::InvalidLimits.into()); }
        check_limits(*self.config(), limits)
    }
    pub fn prepare_with_control<C: DecodeStepControl>(&self, document: BatchDocument<SummaryDocumentArgs>, control: &mut C)
        -> Result<PreparedInt8SummaryDocument, BatchItemFailure> {
        if let Some(cause) = control.prefill_checkpoint(0) {
            return Err(BatchItemFailure::fatal(BatchFault::cancelled(cause)));
        }
        let document = self.checked_document(document)?;
        self.compiler.prepare_with_control(document.text, document.task_args.unwrap_or_default(), control)
    }
    fn checked_document(&self, document: BatchDocument<SummaryDocumentArgs>)
        -> Result<BatchDocument<SummaryDocumentArgs>, BatchItemFailure> {
        if document.text.len() > self.limits.max_input_bytes_per_item {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        Ok(document)
    }
    fn durable_work(&self, prepared: &PreparedInt8SummaryDocument) -> Result<JobWork, BatchItemFailure> {
        self.compiler.owns(prepared)?;
        let work = JobWork { model: prepared.planned_work(), mask_node_visits: prepared.reserved_mask_visits() };
        if !work.fits(self.limits.max_work) { return Err(BatchItemFailure::fatal(BatchCode::WorkLimit)); }
        Ok(work)
    }
}

/// Actual native corpus execution supplies all preparation, exact replan,
/// finalizer and cancellation behavior; only durable recipe/debit seams differ.
pub struct Int8SummaryDocumentJobProcessor<'p, 'e, 'w, 'v, A: Int8SummaryDocumentBatchAdmission> {
    planner: &'p Int8SummaryDocumentJobPlanner,
    native: NativeInt8SummaryDocumentBatch<'p, 'e, 'w, 'v, A>,
}
impl<'p, 'e, 'w, 'v, A: Int8SummaryDocumentBatchAdmission> Int8SummaryDocumentJobProcessor<'p, 'e, 'w, 'v, A> {
    pub fn new(planner: &'p Int8SummaryDocumentJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        planner.check_job_limits(planner.limits)?;
        let native = match planner.prefill {
            Some(prefill) => NativeInt8SummaryDocumentBatch::new_layer_major(&planner.compiler, engine, vocabulary, admission, prefill),
            None => NativeInt8SummaryDocumentBatch::new(&planner.compiler, engine, vocabulary, admission),
        }?;
        Ok(Self { planner, native })
    }
}
impl<A: Int8SummaryDocumentBatchAdmission> BatchProcessor for Int8SummaryDocumentJobProcessor<'_, '_, '_, '_, A> {
    type Args = SummaryDocumentArgs;
    type Prepared = PreparedInt8SummaryDocument;
    type Output = GuardedOutput<Int8SummaryDocumentRun, A::Guard>;
    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare(self.planner.checked_document(document)?)
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare_with_control(self.planner.checked_document(document)?, control)
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork { self.native.planned_work(prepared) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute(prepared, control) }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, context: BatchRequestContext, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute_with_context(prepared, context, control) }
}
impl<A: Int8SummaryDocumentBatchAdmission> DurableBatchProcessor for Int8SummaryDocumentJobProcessor<'_, '_, '_, '_, A> {
    type Recipe = Int8SummaryDocumentJobRecipe;
    fn execution_identity(&self) -> &ExecutionIdentity { self.planner.execution_identity() }
    fn job_recipe(&self) -> &Self::Recipe { self.planner.job_recipe() }
    fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.planner.check_job_limits(limits) }
    fn durable_work(&self, prepared: &Self::Prepared) -> Result<JobWork, BatchItemFailure> {
        if self.native.is_poisoned() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        self.planner.durable_work(prepared)
    }
    fn max_result_bytes(&self, _: &Self::Prepared) -> u64 { self.planner.max_result_bytes() }
}

#[cfg(test)] mod tests;
