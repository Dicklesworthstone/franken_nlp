//! Authenticated whole-document INT8 extraction and complete-source review.
//! One durable item is the original document, never an individual chunk or
//! claim. The resident processor is the sole execution path; its complete
//! output guard survives serialization, spool sync and journal acknowledgement.

use std::sync::Arc;
use serde::{Serialize, Serializer};
use super::{CompilerRecipe, JudgeRecipe, check_judge_limits, encoding_workspace};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork,
        extract::{ExtractionBatchArgs, GuardedOutput,
            quantized::{Int8ExtractionBatchPlanner, long::{Int8ExtractionMapLimits,
                object::{Int8ObjectExtractionMapLimits, Int8ObjectExtractionPlanner, ROOT_OBJECT_MAP_PROMPT},
                stream::ExtractionDocumentArgs}},
            semantic::int8::document::{Int8SemanticObjectDocumentBatchAdmission,
                Int8SemanticObjectDocumentBatchLimits, Int8SemanticObjectDocumentBatchPlanner,
                NativeInt8SemanticObjectDocumentBatch, PreparedInt8SemanticObjectBatchDocument}}},
    execution_identity::ExecutionIdentity,
    grammar::{CompileLimits, mask::MaskWorkLimits,
        runtime::{SourceRuntimeLimits, JSON_RUNTIME_VERSION, SOURCE_JSON_RUNTIME_VERSION}},
    jobs::{JobLimits, JobWork, manifest::bounded_json, runner::DurableBatchProcessor},
    native_engine::{decode::DecodeStepControl,
        strict_int8::{Int8Work, StrictInt8Engine, prefill::Int8PrefillLimits}},
    tasks::{extract::{ExtractionVocabulary, object_reconcile::{RootObjectLimits,
            ROOT_OBJECT_DERIVATION, ROOT_OBJECT_RECONCILIATION},
            semantic::{CLAIM_RENDER_VERSION, SEMANTIC_VERIFICATION_VERSION,
                int8::{Int8SemanticOptions, document::{Int8SemanticObjectDocumentRun,
                    INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION, SEMANTIC_OBJECT_DOCUMENT_SCOPE}}}},
        judge::{JudgeLimits, JudgePlanner, FaithfulnessAggregationPolicy, FAITHFULNESS_VERSION,
            JUDGE_PROMPT_VERSION, FAITHFULNESS_AGGREGATION_PROFILE,
            quantized::{INT8_JUDGE_EXECUTION,
                faithfulness_map::{Int8FaithfulnessMapLimits, INT8_FAITHFULNESS_MAP_EXECUTION}}},
        mapreduce::{ChunkLimits, ExecutionLimits, CHUNK_PROFILE},
        source_planning::quantized::long::Int8SourceMapLimits},
    tokenizer::{specials::TemplateControlIds, untrusted::{SafeBpeWorkLimits, UntrustedEncoding}},
    validation::grounded_fields::GroundingBudget,
};

pub const SEMANTIC_OBJECT_JOB_RECIPE_BYTES: usize = 1024 * 1024 - 1024;
const INPUT_POLICY: &str = "fixed-original-object-schema-and-complete-source-review-v1";
const RESERVATION: &str = "full-combined-declaration-per-durable-attempt-v1";
const ENCODING_SCOPE: &str = "one-invocation-all-document-attempts-chunks-claims-and-review-heads-v1";

/// Exact private task settings. Physical prompt/team widths are separate and
/// may change on resume without changing the authenticated semantic recipe.
#[derive(Clone)]
pub struct Int8SemanticObjectDocumentJobConfig {
    pub extraction: ExtractionBatchArgs,
    pub compiler_limits: CompileLimits,
    pub source_limits: SourceRuntimeLimits,
    pub options: Int8SemanticOptions,
    pub judge_planning: JudgeLimits,
    pub encoding: UntrustedEncoding,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
    pub extraction_limits: Int8ObjectExtractionMapLimits,
    pub review_limits: Int8FaithfulnessMapLimits,
    pub work: Int8SemanticObjectDocumentBatchLimits,
}

/// Native work, masks and attempts are durably spent. Grounding has no journal
/// axis, so fund its complete declaration for every permitted attempt. The
/// separately authenticated tokenizer allowance is per invocation, exactly as
/// on other INT8 jobs; resume cannot renew any persisted native allowance.
pub(crate) fn check_job_limits(config: &Int8SemanticObjectDocumentJobConfig, limits: JobLimits)
    -> Result<(), BatchFault> {
    limits.validate().map_err(|_| BatchCode::InvalidLimits)?;
    config.options.validate().map_err(|_| BatchCode::InvalidLimits)?;
    config.work.validate_document(config.options.max_model_work, config.extraction_limits)?;
    if limits.max_work != (JobWork { model: config.work.max_model_work,
        mask_node_visits: config.work.max_mask_node_visits })
        || config.options.limits.max_output_bytes > limits.max_result_bytes as u64
        || limits.max_input_bytes_per_item > config.extraction_limits.mapping.mapping.chunks.max_input_bytes {
        return Err(BatchCode::InvalidLimits.into());
    }
    let per = config.extraction_limits.mapping.verification;
    let cap = config.work.max_verification;
    let every = |n: u64| n.checked_mul(limits.max_attempts).ok_or(BatchCode::InvalidLimits);
    if every(per.max_fields as u64)? > cap.max_fields as u64
        || every(per.max_matches as u64)? > cap.max_matches as u64
        || every(per.max_scan_steps)? > cap.max_scan_steps {
        return Err(BatchCode::InvalidLimits.into());
    }
    Ok(())
}

#[derive(Serialize)]
struct MappingRecipe {
    chunks: ChunkLimits,
    reduction: ExecutionLimits,
    max_model_work: Int8Work,
    max_trie_node_visits: usize,
    checkpoint_interval_nodes: usize,
    mask_visits_per_chunk: u64,
    max_mask_visits: u64,
    verification: GroundingBudget,
    reconciliation: RootObjectLimits,
}
impl From<Int8ObjectExtractionMapLimits> for MappingRecipe {
    fn from(limits: Int8ObjectExtractionMapLimits) -> Self {
        let Int8ObjectExtractionMapLimits { mapping, reconciliation } = limits;
        let Int8ExtractionMapLimits { mapping, verification } = mapping;
        let Int8SourceMapLimits { chunks, reduction, max_model_work, mask_limits,
            mask_visits_per_chunk, max_mask_visits } = mapping;
        let MaskWorkLimits { max_trie_node_visits, checkpoint_interval_nodes } = mask_limits;
        Self { chunks, reduction, max_model_work, max_trie_node_visits,
            checkpoint_interval_nodes, mask_visits_per_chunk, max_mask_visits,
            verification, reconciliation }
    }
}
#[derive(Serialize)]
struct ReviewRecipe {
    chunks: ChunkLimits,
    max_model_work: Int8Work,
    max_retained_result_bytes: u64,
    max_result_bytes: u64,
    aggregation: FaithfulnessAggregationPolicy,
}
impl From<Int8FaithfulnessMapLimits> for ReviewRecipe {
    fn from(limits: Int8FaithfulnessMapLimits) -> Self {
        let Int8FaithfulnessMapLimits { chunks, max_model_work, max_retained_result_bytes,
            max_result_bytes, aggregation } = limits;
        Self { chunks, max_model_work, max_retained_result_bytes, max_result_bytes, aggregation }
    }
}
#[derive(Serialize)]
struct WorkRecipe {
    max_model_work: Int8Work,
    max_mask_node_visits: u64,
    max_verification: GroundingBudget,
}
#[derive(Serialize)]
struct Settings<'a> {
    extraction: &'a ExtractionBatchArgs,
    compiler: CompilerRecipe,
    source: SourceRuntimeLimits,
    options: &'a Int8SemanticOptions,
    judge_planning: JudgeRecipe,
    encoding: &'a UntrustedEncoding,
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    extraction_map: MappingRecipe,
    review_map: ReviewRecipe,
    work: WorkRecipe,
}
impl<'a> From<&'a Int8SemanticObjectDocumentJobConfig> for Settings<'a> {
    fn from(config: &'a Int8SemanticObjectDocumentJobConfig) -> Self {
        // Exhaustive projections bind new declaration fields at compile time;
        // exact schema bytes and claim templates never become public metadata.
        let CompileLimits { max_schema_bytes, max_string_bytes, max_array_items,
            max_output_bytes, max_states, max_transitions, max_mask_bytes } = config.compiler_limits;
        let Int8SemanticObjectDocumentBatchLimits { max_model_work, max_mask_node_visits,
            max_verification } = config.work;
        Self { extraction: &config.extraction,
            compiler: CompilerRecipe { max_schema_bytes, max_string_bytes, max_array_items,
                max_output_bytes, max_states, max_transitions, max_mask_bytes },
            source: config.source_limits, options: &config.options,
            judge_planning: config.judge_planning.into(), encoding: &config.encoding,
            invocation_encoding_work_limits: config.encoding_work_limits,
            extraction_map: config.extraction_limits.into(), review_map: config.review_limits.into(),
            work: WorkRecipe { max_model_work, max_mask_node_visits, max_verification } }
    }
}

pub struct Int8SemanticObjectDocumentJobRecipe {
    config: Int8SemanticObjectDocumentJobConfig,
    extraction_identity: ExecutionIdentity,
    judge_identity: ExecutionIdentity,
}
#[derive(Serialize)]
struct RecipeView<'a> {
    version: u32,
    dependency_scope: &'static str,
    input_policy: &'static str,
    reservation_policy: &'static str,
    execution: &'static str,
    semantic_scope: &'static str,
    extraction_prompt: &'static str,
    schema_derivation: &'static str,
    reconciliation: &'static str,
    chunk_profile: &'static str,
    json_runtime: &'static str,
    source_runtime: &'static str,
    semantic_verification: &'static str,
    claim_rendering: &'static str,
    judge_execution: &'static str,
    judge_prompt: &'static str,
    faithfulness: &'static str,
    faithfulness_map: &'static str,
    faithfulness_aggregation: &'static str,
    encoding_scope: &'static str,
    extraction_identity: &'a ExecutionIdentity,
    judge_identity: &'a ExecutionIdentity,
    settings: Settings<'a>,
}
impl Serialize for Int8SemanticObjectDocumentJobRecipe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RecipeView { version: 1, dependency_scope: "item-local-complete-document",
            input_policy: INPUT_POLICY, reservation_policy: RESERVATION,
            execution: INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION,
            semantic_scope: SEMANTIC_OBJECT_DOCUMENT_SCOPE, extraction_prompt: ROOT_OBJECT_MAP_PROMPT,
            schema_derivation: ROOT_OBJECT_DERIVATION, reconciliation: ROOT_OBJECT_RECONCILIATION,
            chunk_profile: CHUNK_PROFILE, json_runtime: JSON_RUNTIME_VERSION,
            source_runtime: SOURCE_JSON_RUNTIME_VERSION, semantic_verification: SEMANTIC_VERIFICATION_VERSION,
            claim_rendering: CLAIM_RENDER_VERSION, judge_execution: INT8_JUDGE_EXECUTION,
            judge_prompt: JUDGE_PROMPT_VERSION, faithfulness: FAITHFULNESS_VERSION,
            faithfulness_map: INT8_FAITHFULNESS_MAP_EXECUTION,
            faithfulness_aggregation: FAITHFULNESS_AGGREGATION_PROFILE, encoding_scope: ENCODING_SCOPE,
            extraction_identity: &self.extraction_identity, judge_identity: &self.judge_identity,
            settings: (&self.config).into() }.serialize(serializer)
    }
}

/// Pinned immutable compilers are reconstructed from the authenticated exact
/// settings before storage is opened. No serialized result can replace them.
pub struct Int8SemanticObjectDocumentJobPlanner {
    compiler: Arc<Int8SemanticObjectDocumentBatchPlanner>,
    recipe: Arc<Int8SemanticObjectDocumentJobRecipe>,
}
impl Int8SemanticObjectDocumentJobPlanner {
    pub fn pinned(controls: &TemplateControlIds, eos: u32, identity: ExecutionIdentity,
        config: Int8SemanticObjectDocumentJobConfig) -> Result<Self, BatchFault> {
        config.extraction.budget.validate().map_err(|_| BatchCode::InvalidLimits)?;
        // The private recipe retains this original allocation beside the
        // resident compiler's cloned schema; both owners must fit the quote.
        // Bounded CLI reads retain one extra byte for EOF detection; the
        // recipe quote explicitly includes that sentinel allocation.
        let schema_capacity = config.compiler_limits.max_schema_bytes.checked_add(1)
            .ok_or(BatchCode::InvalidLimits)?;
        if config.extraction.schema.capacity() > schema_capacity {
            return Err(BatchCode::InvalidLimits.into());
        }
        config.options.validate().map_err(|_| BatchCode::InvalidLimits)?;
        config.work.validate_document(config.options.max_model_work, config.extraction_limits)?;
        check_judge_limits(config.judge_planning)?;
        encoding_workspace(&config.encoding, config.encoding_work_limits)?;
        bounded_json(&Settings::from(&config), SEMANTIC_OBJECT_JOB_RECIPE_BYTES)
            .map_err(|_| BatchCode::InvalidLimits)?;
        let base = Int8ExtractionBatchPlanner::pinned(controls, eos, identity, config.extraction.budget,
            config.compiler_limits, config.source_limits, None)?;
        let mut extraction = Int8ObjectExtractionPlanner::new(base).map_err(|_| BatchCode::InvalidLimits)?;
        if let Some(total) = config.encoding_work_limits {
            extraction = extraction.with_map_document_encoding(config.encoding.clone(), total)?;
        }
        let judge = Arc::new(JudgePlanner::pinned(controls, eos)
            .and_then(|planner| planner.with_document_encoding(config.encoding.clone()))
            .map_err(|_| BatchCode::Admission)?);
        let mut judge_identity = extraction.base_execution_identity().clone();
        judge_identity.task_spec = "judge-v1".to_owned();
        judge_identity.tokenizer_digest = judge.tokenizer_digest();
        judge_identity.template_digest = *judge.template_digest();
        let compiler = Arc::new(Int8SemanticObjectDocumentBatchPlanner::new(extraction,
            config.extraction.clone(), judge, judge_identity, config.judge_planning,
            config.options.clone(), config.extraction_limits, config.review_limits, config.work)?);
        let recipe = Int8SemanticObjectDocumentJobRecipe { config,
            extraction_identity: compiler.base_execution_identity().clone(),
            judge_identity: compiler.judge_identity().clone() };
        bounded_json(&recipe, SEMANTIC_OBJECT_JOB_RECIPE_BYTES).map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { compiler, recipe: Arc::new(recipe) })
    }
    pub fn config(&self) -> &Int8SemanticObjectDocumentJobConfig { &self.recipe.config }
    pub fn job_recipe(&self) -> &Int8SemanticObjectDocumentJobRecipe { &self.recipe }
    pub fn execution_identity(&self) -> &ExecutionIdentity { &self.recipe.extraction_identity }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.recipe.judge_identity }
    pub fn max_result_bytes(&self) -> u64 { self.recipe.config.options.limits.max_output_bytes }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.compiler.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.compiler.encoding_work_limits() }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        check_job_limits(self.config(), limits)
    }
    pub(crate) fn retain_compiler(&self) -> Arc<Int8SemanticObjectDocumentBatchPlanner> { Arc::clone(&self.compiler) }
    pub(crate) fn retain_recipe(&self) -> Arc<Int8SemanticObjectDocumentJobRecipe> { Arc::clone(&self.recipe) }
}

pub struct Int8SemanticObjectDocumentJobProcessor<'e, 'w, 'v, A: Int8SemanticObjectDocumentBatchAdmission> {
    native: NativeInt8SemanticObjectDocumentBatch<'e, 'w, 'v, A>,
    recipe: Arc<Int8SemanticObjectDocumentJobRecipe>,
}
impl<'e, 'w, 'v, A: Int8SemanticObjectDocumentBatchAdmission> Int8SemanticObjectDocumentJobProcessor<'e, 'w, 'v, A> {
    pub fn new(planner: Int8SemanticObjectDocumentJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::new_scheduled(planner, engine, vocabulary, admission, None)
    }
    pub fn new_scheduled(planner: Int8SemanticObjectDocumentJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>)
        -> Result<Self, BatchFault> {
        let Int8SemanticObjectDocumentJobPlanner { compiler, recipe } = planner;
        let native = NativeInt8SemanticObjectDocumentBatch::new_shared_scheduled(
            compiler, engine, vocabulary, admission, prefill)?;
        Ok(Self { native, recipe })
    }
}
impl<A: Int8SemanticObjectDocumentBatchAdmission> BatchProcessor for Int8SemanticObjectDocumentJobProcessor<'_, '_, '_, A> {
    type Args = ();
    type Prepared = PreparedInt8SemanticObjectBatchDocument;
    type Output = GuardedOutput<Int8SemanticObjectDocumentRun, A::Guard>;
    fn prepare(&mut self, input: BatchDocument<()>) -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare(shared_document(input)?)
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, input: BatchDocument<()>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare_with_control(shared_document(input)?, control)
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork { self.native.planned_work(prepared) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute(prepared, control) }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.native.execute_with_context(prepared, context, control)
    }
}
impl<A: Int8SemanticObjectDocumentBatchAdmission> DurableBatchProcessor for Int8SemanticObjectDocumentJobProcessor<'_, '_, '_, A> {
    type Recipe = Int8SemanticObjectDocumentJobRecipe;
    fn execution_identity(&self) -> &ExecutionIdentity { &self.recipe.extraction_identity }
    fn job_recipe(&self) -> &Self::Recipe { &self.recipe }
    fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        check_job_limits(&self.recipe.config, limits)
    }
    fn durable_work(&self, prepared: &Self::Prepared) -> Result<JobWork, BatchItemFailure> {
        self.native.verify_prepared(prepared)?;
        let config = &self.recipe.config;
        if prepared.model_work() != config.options.max_model_work
            || prepared.mask_node_visits() != config.extraction_limits.mapping.mapping.max_mask_visits
            || prepared.verification_budget() != config.extraction_limits.mapping.verification
            || prepared.max_result_bytes() != config.options.limits.max_output_bytes {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(JobWork { model: prepared.model_work(), mask_node_visits: prepared.mask_node_visits() })
    }
    fn max_result_bytes(&self, prepared: &Self::Prepared) -> u64 { prepared.max_result_bytes() }
}
fn shared_document(document: BatchDocument<()>) -> Result<BatchDocument<ExtractionDocumentArgs>, BatchItemFailure> {
    if document.task_args.is_some() { return Err(BatchItemFailure::fatal(BatchCode::InvalidEnvelope)); }
    Ok(BatchDocument { id: document.id, text: document.text, task_args: None })
}

#[cfg(test)] mod tests;
