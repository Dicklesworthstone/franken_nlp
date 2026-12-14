//! Authenticated complete-document summaries and synthesized answers with
//! full-original-source review. Only the actual resident native processor can
//! produce a result; one durable attempt owns generation and every final review.
use super::{CompilerRecipe, JudgeRecipe, PlanningRecipe};
use std::sync::Arc;
use serde::{Serialize, Serializer};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, generation::GuardedOutput,
        source::grouped_int4::document::{Int4SourceDocumentBatchLimits, Int4SourceDocumentLifetime,
            Int4SourceDocumentTask, SourceDocumentArgs,
            semantic::{Int4SemanticSourceDocumentRun, PreparedInt4SemanticSourceDocument,
                INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION, SEMANTIC_SOURCE_DOCUMENT_SCOPE,
                corpus::{Int4SemanticSourceDocumentBatchAdmission, Int4SemanticSourceDocumentBatchLimits,
                    Int4SemanticSourceDocumentBatchPlanner, NativeInt4SemanticSourceDocumentBatch,
                    INT4_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION,
                    SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING}}}},
    execution_identity::ExecutionIdentity,
    grammar::{CompileLimits, mask::MaskWorkLimits,
        runtime::{JSON_RUNTIME_VERSION, SOURCE_JSON_RUNTIME_VERSION}},
    jobs::{JobLimits, JobWork, manifest::bounded_json, runner::DurableBatchProcessor},
    native_engine::{decode::DecodeStepControl, strict_int4::{Int4Work, StrictInt4Engine}},
    tasks::{answer::ANSWER_PASSAGE_LAYOUT_VERSION, extract::ExtractionVocabulary, ir::TaskBudget,
        judge::{FaithfulnessAggregationPolicy, FAITHFULNESS_VERSION, FAITHFULNESS_AGGREGATION_PROFILE,
            JUDGE_PROMPT_VERSION, grouped_int4::{INT4_JUDGE_EXECUTION,
                faithfulness_map::{Int4FaithfulnessMapLimits, INT4_FAITHFULNESS_MAP_EXECUTION}}},
        mapreduce::{ChunkLimits, ExecutionLimits, CHUNK_PROFILE},
        source_planning::{SourcePlanningLimits, SOURCE_PROMPT_VERSION,
            grouped_int4::{INT4_SOURCE_EXECUTION, long::Int4SourceMapLimits,
                semantic::{Int4SourceSemanticOptions, SOURCE_SEMANTIC_VERSION,
                    SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_CALIBRATION}}}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};
use crate::jobs::runner::source::grouped_int4::document::recipe::serialize_task;

/// Each private serialized/canonical recipe buffer has this admitted ceiling.
pub const INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_RECIPE_BYTES: usize = 1024 * 1024 - 1024;
pub const INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION: &str =
    "grouped-int4-durable-complete-source-generation-and-review-v1";
const INPUT_POLICY: &str = "complete-original-source-fixed-shared-question-and-final-review-v1";
const RESERVATION_POLICY: &str = "complete-combined-native-and-source-mask-debit-per-durable-attempt-v1";
const AUXILIARY_POLICY: &str = "source-verification-and-reducer-grants-for-every-lifetime-attempt-v1";
const ENCODING_SCOPE: &str = "one-invocation-complete-document-reservations-including-failed-preparation-v1";

/// Native and mask axes are journal authority. Source verification and
/// reduction have no journal columns, so fund every allowed durable attempt.
/// Tokenizer preparation keeps its separately authenticated invocation ceiling.
pub(crate) fn check_job_limits(compiler: &Int4SemanticSourceDocumentBatchPlanner,
    limits: JobLimits) -> Result<(), BatchFault> {
    let factory = compiler.factory();
    check_declaration(factory.task(), factory.document_limits(), factory.run_limits(), compiler.options(),
        compiler.document_encoding(), compiler.encoding_work_limits(), compiler.limits(), limits)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_declaration(task: &Int4SourceDocumentTask, mapping: Int4SourceMapLimits,
    run: Int4SourceDocumentBatchLimits, options: &Int4SourceSemanticOptions,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    work: Int4SemanticSourceDocumentBatchLimits, limits: JobLimits) -> Result<(), BatchFault> {
    limits.validate().map_err(|_| BatchCode::InvalidLimits)?;
    work.validate_document(options, encoding, encoding_limits)?;
    if run.max_model_work != work.max_model_work
        || limits.max_work != JobWork::from_int4(work.max_model_work, run.max_mask_visits)
        || limits.max_id_bytes > 256
        || mapping.chunks.max_input_bytes > limits.max_input_bytes_per_item
        || options.limits.max_output_bytes > limits.max_result_bytes as u64 {
        return Err(BatchCode::InvalidLimits.into());
    }
    task.verify_lifetime(mapping, Int4SourceDocumentLifetime {
        verification: run.max_verification, summary_scan_steps: run.max_summary_scan_steps,
    }, limits.max_attempts)
}

#[derive(Serialize)]
struct MappingRecipe {
    chunks: ChunkLimits,
    reduction: ExecutionLimits,
    max_model_work: Int4Work,
    max_trie_node_visits: usize,
    checkpoint_interval_nodes: usize,
    mask_visits_per_chunk: u64,
    max_mask_visits: u64,
    verification: GroundingBudget,
}
impl From<Int4SourceMapLimits> for MappingRecipe {
    fn from(value: Int4SourceMapLimits) -> Self {
        let Int4SourceMapLimits { chunks, reduction, max_model_work, mask_limits,
            mask_visits_per_chunk, max_mask_visits, verification } = value;
        let MaskWorkLimits { max_trie_node_visits, checkpoint_interval_nodes } = mask_limits;
        Self { chunks, reduction, max_model_work, max_trie_node_visits, checkpoint_interval_nodes,
            mask_visits_per_chunk, max_mask_visits, verification }
    }
}
#[derive(Serialize)]
struct GenerationWork {
    max_model_work: Int4Work,
    max_mask_visits: u64,
    max_verification: GroundingBudget,
    max_summary_scan_steps: u64,
    max_keyphrase_scan_work: u64,
}
impl From<Int4SourceDocumentBatchLimits> for GenerationWork {
    fn from(value: Int4SourceDocumentBatchLimits) -> Self {
        let Int4SourceDocumentBatchLimits { max_model_work, max_mask_visits, max_verification,
            max_summary_scan_steps, max_keyphrase_scan_work } = value;
        Self { max_model_work, max_mask_visits, max_verification,
            max_summary_scan_steps, max_keyphrase_scan_work }
    }
}
#[derive(Serialize)]
pub(super) struct ReviewRecipe {
    chunks: ChunkLimits,
    max_model_work: Int4Work,
    max_retained_result_bytes: u64,
    max_result_bytes: u64,
    aggregation: FaithfulnessAggregationPolicy,
}
impl From<Int4FaithfulnessMapLimits> for ReviewRecipe {
    fn from(value: Int4FaithfulnessMapLimits) -> Self {
        let Int4FaithfulnessMapLimits { chunks, max_model_work, max_retained_result_bytes,
            max_result_bytes, aggregation } = value;
        Self { chunks, max_model_work, max_retained_result_bytes, max_result_bytes, aggregation }
    }
}
fn planning(value: SourcePlanningLimits) -> PlanningRecipe {
    let SourcePlanningLimits { max_input_bytes, max_context_tokens, max_passages, compiler, source } = value;
    let CompileLimits { max_schema_bytes, max_string_bytes, max_array_items, max_output_bytes,
        max_states, max_transitions, max_mask_bytes } = compiler;
    PlanningRecipe { max_input_bytes, max_context_tokens, max_passages, source,
        compiler: CompilerRecipe { max_schema_bytes, max_string_bytes, max_array_items,
            max_output_bytes, max_states, max_transitions, max_mask_bytes } }
}
#[derive(Serialize)]
struct Settings<'a> {
    #[serde(serialize_with = "serialize_task")]
    task: &'a Int4SourceDocumentTask,
    generation_execution: &'static str,
    budget: TaskBudget,
    planning: PlanningRecipe,
    mapping: MappingRecipe,
    generation_work: GenerationWork,
    options: &'a Int4SourceSemanticOptions,
    judge_planning: JudgeRecipe,
    review: ReviewRecipe,
    input_encoding: &'a UntrustedEncoding,
    document_encoding_work_limits: Option<SafeBpeWorkLimits>,
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    max_model_work: Int4Work,
}
impl<'a> From<&'a Int4SemanticSourceDocumentBatchPlanner> for Settings<'a> {
    fn from(compiler: &'a Int4SemanticSourceDocumentBatchPlanner) -> Self {
        let factory = compiler.factory();
        let Int4SemanticSourceDocumentBatchLimits { max_model_work, max_encoding_work } = compiler.limits();
        Self { task: factory.task(), generation_execution: factory.task().execution(),
            budget: factory.task_budget(), planning: planning(factory.planning_limits()),
            mapping: factory.document_limits().into(), generation_work: factory.run_limits().into(),
            options: compiler.options(), judge_planning: compiler.judge_planning_limits().into(),
            review: compiler.review_limits().into(), input_encoding: compiler.document_encoding(),
            document_encoding_work_limits: compiler.encoding_work_limits(),
            invocation_encoding_work_limits: max_encoding_work, max_model_work }
    }
}

/// No caller-supplied executable recipe or public private-input digest. The
/// actual shared immutable compilers serialize; transient current input does not.
pub struct Int4SemanticSourceDocumentJobRecipe {
    compiler: Arc<Int4SemanticSourceDocumentBatchPlanner>,
    limits: JobLimits,
}
#[derive(Serialize)]
struct RecipeView<'a> {
    version: u32,
    dependency_scope: &'static str,
    input_policy: &'static str,
    execution: &'static str,
    resident_execution: &'static str,
    semantic_document_execution: &'static str,
    semantic_scope: &'static str,
    source_execution: &'static str,
    source_prompt: &'static str,
    chunk_profile: &'static str,
    answer_passage_layout: &'static str,
    json_runtime: &'static str,
    source_runtime: &'static str,
    semantic_verification: &'static str,
    claim_rendering: &'static str,
    semantic_calibration: &'static str,
    judge_execution: &'static str,
    judge_prompt: &'static str,
    faithfulness: &'static str,
    faithfulness_map_execution: &'static str,
    faithfulness_aggregation: &'static str,
    reservation_policy: &'static str,
    auxiliary_policy: &'static str,
    encoding_scope: &'static str,
    encoding_accounting: &'static str,
    group_width: usize,
    source_identity: &'a ExecutionIdentity,
    judge_identity: &'a ExecutionIdentity,
    settings: Settings<'a>,
    job: JobLimits,
}
impl Serialize for Int4SemanticSourceDocumentJobRecipe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RecipeView { version: 1, dependency_scope: "item-local-complete-source-generation-and-review",
            input_policy: INPUT_POLICY, execution: INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION,
            resident_execution: INT4_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION,
            semantic_document_execution: INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION,
            semantic_scope: SEMANTIC_SOURCE_DOCUMENT_SCOPE, source_execution: INT4_SOURCE_EXECUTION,
            source_prompt: SOURCE_PROMPT_VERSION, chunk_profile: CHUNK_PROFILE,
            answer_passage_layout: ANSWER_PASSAGE_LAYOUT_VERSION, json_runtime: JSON_RUNTIME_VERSION,
            source_runtime: SOURCE_JSON_RUNTIME_VERSION, semantic_verification: SOURCE_SEMANTIC_VERSION,
            claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION, semantic_calibration: SOURCE_SEMANTIC_CALIBRATION,
            judge_execution: INT4_JUDGE_EXECUTION, judge_prompt: JUDGE_PROMPT_VERSION,
            faithfulness: FAITHFULNESS_VERSION, faithfulness_map_execution: INT4_FAITHFULNESS_MAP_EXECUTION,
            faithfulness_aggregation: FAITHFULNESS_AGGREGATION_PROFILE,
            reservation_policy: RESERVATION_POLICY, auxiliary_policy: AUXILIARY_POLICY,
            encoding_scope: ENCODING_SCOPE, encoding_accounting: SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING,
            group_width: self.compiler.factory().group_width(),
            source_identity: self.compiler.base_execution_identity(), judge_identity: self.compiler.judge_identity(),
            settings: self.compiler.as_ref().into(), job: self.limits }.serialize(serializer)
    }
}
impl Int4SemanticSourceDocumentJobRecipe {
    fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        if limits != self.limits { return Err(BatchCode::InvalidLimits.into()); }
        check_job_limits(&self.compiler, limits)
    }
    fn durable_work(&self, prepared: &PreparedInt4SemanticSourceDocument) -> Result<JobWork, BatchItemFailure> {
        self.compiler.verify_prepared(prepared)?;
        if prepared.options().max_model_work != self.compiler.options().max_model_work
            || prepared.max_result_bytes() != self.compiler.max_result_bytes() {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        let work = JobWork::from_int4(prepared.options().max_model_work, prepared.reserved_mask_visits());
        if !work.fits(self.limits.max_work) { return Err(BatchItemFailure::fatal(BatchCode::WorkLimit)); }
        Ok(work)
    }
}

/// Freeze the genuine complete-document factory before private population or
/// storage IO. A resumed invocation constructs a fresh factory with exactly the
/// same authenticated settings, retaining every journal debit and attempt.
pub struct Int4SemanticSourceDocumentJobPlanner {
    recipe: Arc<Int4SemanticSourceDocumentJobRecipe>,
}
impl Int4SemanticSourceDocumentJobPlanner {
    pub fn new(compiler: Arc<Int4SemanticSourceDocumentBatchPlanner>, limits: JobLimits) -> Result<Self, BatchFault> {
        let recipe = Int4SemanticSourceDocumentJobRecipe { compiler, limits };
        recipe.check_job_limits(limits)?;
        bounded_json(&recipe, INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_RECIPE_BYTES)
            .map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { recipe: Arc::new(recipe) })
    }
    pub fn batch_planner(&self) -> &Int4SemanticSourceDocumentBatchPlanner { &self.recipe.compiler }
    pub fn job_recipe(&self) -> &Int4SemanticSourceDocumentJobRecipe { &self.recipe }
    pub fn job_limits(&self) -> JobLimits { self.recipe.limits }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.base_execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.judge_identity() }
    pub fn max_result_bytes(&self) -> u64 { self.recipe.compiler.max_result_bytes() }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.recipe.check_job_limits(limits) }
    pub(crate) fn retain_compiler(&self) -> Arc<Int4SemanticSourceDocumentBatchPlanner> {
        Arc::clone(&self.recipe.compiler)
    }
    pub(crate) fn retain_recipe(&self) -> Arc<Int4SemanticSourceDocumentJobRecipe> { Arc::clone(&self.recipe) }
}

/// Preserve resident preparation ownership, one invocation, terminal
/// cancellation and complete result seals through the durable acknowledgement.
pub struct Int4SemanticSourceDocumentJobProcessor<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission> {
    native: NativeInt4SemanticSourceDocumentBatch<'e, 'w, 'v, A>,
    recipe: Arc<Int4SemanticSourceDocumentJobRecipe>,
}
impl<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission>
    Int4SemanticSourceDocumentJobProcessor<'e, 'w, 'v, A> {
    pub fn new(planner: Int4SemanticSourceDocumentJobPlanner, engine: &'e mut StrictInt4Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        planner.check_job_limits(planner.job_limits())?;
        let recipe = planner.recipe;
        let native = NativeInt4SemanticSourceDocumentBatch::new_shared(
            Arc::clone(&recipe.compiler), engine, vocabulary, admission)?;
        Ok(Self { native, recipe })
    }
}
impl<A: Int4SemanticSourceDocumentBatchAdmission> BatchProcessor
    for Int4SemanticSourceDocumentJobProcessor<'_, '_, '_, A> {
    type Args = SourceDocumentArgs;
    type Prepared = Arc<PreparedInt4SemanticSourceDocument>;
    type Output = GuardedOutput<Int4SemanticSourceDocumentRun, A::Guard>;
    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare(document)
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> { self.native.prepare_with_control(document, control) }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork { self.native.planned_work(prepared) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute(prepared, control) }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.native.execute_with_context(prepared, context, control)
    }
}
impl<A: Int4SemanticSourceDocumentBatchAdmission> DurableBatchProcessor
    for Int4SemanticSourceDocumentJobProcessor<'_, '_, '_, A> {
    type Recipe = Int4SemanticSourceDocumentJobRecipe;
    fn execution_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.base_execution_identity() }
    fn job_recipe(&self) -> &Self::Recipe { &self.recipe }
    fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.recipe.check_job_limits(limits) }
    fn durable_work(&self, prepared: &Self::Prepared) -> Result<JobWork, BatchItemFailure> {
        if self.native.is_poisoned() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        self.recipe.durable_work(prepared)
    }
    fn max_result_bytes(&self, prepared: &Self::Prepared) -> u64 { prepared.max_result_bytes() }
}

#[cfg(test)] pub(crate) mod tests;
