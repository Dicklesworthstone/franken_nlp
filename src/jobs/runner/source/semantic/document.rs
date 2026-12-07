//! Durable complete-document summaries and synthesized answers with full-source
//! semantic review. The actual resident factory supplies every native plan,
//! original owner, seal and complete result; only the authenticated job boundary
//! adds lifetime debits and persistence. No generation-only result may commit.
use std::sync::Arc;
use serde::{Serialize, Serializer};
use super::{CompilerRecipe, JudgeRecipe, PlanningRecipe};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, generation::GuardedOutput,
        source::quantized::{
            summary::{Int8SummaryDocumentBatchConfig,
                semantic::{INT8_SEMANTIC_SUMMARY_DOCUMENT_EXECUTION, SEMANTIC_SUMMARY_DOCUMENT_SCOPE}},
            question::{Int8QuestionDocumentBatchConfig,
                semantic::{INT8_SEMANTIC_QUESTION_DOCUMENT_EXECUTION, SEMANTIC_QUESTION_DOCUMENT_SCOPE}},
            semantic::document::{Int8SemanticSourceDocumentBatchPlanner,
                Int8SemanticSourceDocumentConfig, Int8SemanticSourceDocumentBatchLimits,
                Int8SemanticSourceDocumentBatchAdmission, NativeInt8SemanticSourceDocumentBatch,
                PreparedInt8SemanticSourceDocument, SemanticSourceDocumentArgs, Int8SemanticSourceDocumentRun,
                INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION,
                SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING}}},
    corpus::summarize::{CorpusSummaryLimits, SUMMARY_REDUCTION_POLICY},
    execution_identity::ExecutionIdentity,
    grammar::{CompileLimits, mask::MaskWorkLimits,
        runtime::{JSON_RUNTIME_VERSION, SOURCE_JSON_RUNTIME_VERSION}},
    jobs::{JobLimits, JobWork, manifest::bounded_json, runner::DurableBatchProcessor},
    native_engine::{decode::DecodeStepControl,
        strict_int8::{Int8Work, StrictInt8Engine, prefill::Int8PrefillLimits}},
    tasks::{answer::{AnswerOptions, ANSWER_PASSAGE_LAYOUT_VERSION},
        extract::ExtractionVocabulary, ir::TaskBudget,
        judge::{JudgeLimits, FaithfulnessAggregationPolicy, FAITHFULNESS_VERSION,
            FAITHFULNESS_AGGREGATION_PROFILE, JUDGE_PROMPT_VERSION,
            quantized::{INT8_JUDGE_EXECUTION,
                faithfulness_map::{Int8FaithfulnessMapLimits, INT8_FAITHFULNESS_MAP_EXECUTION}}},
        mapreduce::{CHUNK_PROFILE, ChunkLimits, ExecutionLimits},
        summarize::SummaryOptions,
        source_planning::{SourcePlanningLimits, SOURCE_PROMPT_VERSION,
            quantized::{INT8_SOURCE_EXECUTION,
                semantic::{Int8SourceSemanticOptions, SOURCE_SEMANTIC_VERSION,
                    SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_CALIBRATION},
                long::{Int8SourceMapLimits,
                    summary::{Int8SummaryLimits, INT8_CORPUS_SUMMARY_EXECUTION,
                        synthesis::{SummarySynthesisLimits, INT8_SUMMARY_SYNTHESIS_EXECUTION,
                            hierarchy::{SummaryHierarchyLimits, INT8_SUMMARY_HIERARCHY_EXECUTION}}},
                    question::synthesis::{QuestionSynthesisLimits, INT8_QUESTION_SYNTHESIS_EXECUTION,
                            hierarchy::{QuestionHierarchyLimits, INT8_QUESTION_HIERARCHY_EXECUTION}}}}}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

/// Both bounded serialization buffers coexist with the actual retained factory.
pub const SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES: usize = 1024 * 1024 - 1024;
pub const INT8_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION: &str =
    "portable-int8-durable-complete-source-generation-and-review-v1";
const INPUT_POLICY: &str = "original-complete-source-fixed-policy-private-question-per-item-v1";
const RESERVATION_POLICY: &str = "complete-combined-native-and-source-mask-debit-per-durable-attempt-v1";
const AUXILIARY_POLICY: &str = "source-synthesis-verification-and-reducer-grants-for-every-lifetime-attempt-v1";
const ENCODING_SCOPE: &str = "one-invocation-complete-document-reservations-including-failed-preparation-v1";

/// The journal persists combined native work and generation masks. Its native
/// ceiling also bounds source-only work, whose tighter per-document map limit
/// remains independent. Auxiliary counters have no journal columns: immutable
/// attempts must conservatively fund their full declarations across restarts.
/// Compact preparation is explicitly invocation-local, including failed probes.
pub(crate) fn check_job_limits(config: Int8SemanticSourceDocumentConfig,
    options: &Int8SourceSemanticOptions, encoding: &UntrustedEncoding,
    document_encoding: Option<SafeBpeWorkLimits>, work: Int8SemanticSourceDocumentBatchLimits,
    limits: JobLimits) -> Result<(), BatchFault> {
    limits.validate().map_err(|_| BatchCode::InvalidLimits)?;
    work.validate_document(config, options, encoding, document_encoding)?;
    let input_bytes = config.source_bytes().checked_add(config.question_bytes()).ok_or(BatchCode::InvalidLimits)?;
    if config.max_source_model_work() != work.max_model_work
        || limits.max_work != (JobWork { model: work.max_model_work, mask_node_visits: config.max_mask_visits() })
        || limits.max_id_bytes > 256 || input_bytes > limits.max_input_bytes_per_item
        || options.limits.max_output_bytes > limits.max_result_bytes as u64 {
        return Err(BatchCode::InvalidLimits.into());
    }
    match config {
        Int8SemanticSourceDocumentConfig::Summary(config) => {
            verification_lifetime(config.source_verification_reservation()?, config.max_verification, limits.max_attempts)?;
            verification_lifetime(config.synthesis_verification_reservation(),
                config.max_synthesis_verification, limits.max_attempts)?;
            if config.summary_scan_reservation().checked_mul(limits.max_attempts)
                .is_none_or(|steps| steps > config.max_summary_scan_steps) {
                return Err(BatchCode::InvalidLimits.into());
            }
        }
        Int8SemanticSourceDocumentConfig::Question(config) => {
            if config.synthesis.is_none() { return Err(BatchCode::InvalidLimits.into()); }
            verification_lifetime(config.verification, config.max_verification, limits.max_attempts)?;
        }
    }
    Ok(())
}
fn verification_lifetime(per: GroundingBudget, cap: GroundingBudget, attempts: u64) -> Result<(), BatchFault> {
    let count = usize::try_from(attempts).map_err(|_| BatchCode::InvalidLimits)?;
    if count == 0 || per.max_fields.checked_mul(count).is_none_or(|n| n > cap.max_fields)
        || per.max_matches.checked_mul(count).is_none_or(|n| n > cap.max_matches)
        || per.max_scan_steps.checked_mul(attempts).is_none_or(|n| n > cap.max_scan_steps) {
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
}
impl From<Int8SourceMapLimits> for MappingRecipe {
    fn from(limits: Int8SourceMapLimits) -> Self {
        let Int8SourceMapLimits { chunks, reduction, max_model_work, mask_limits,
            mask_visits_per_chunk, max_mask_visits } = limits;
        let MaskWorkLimits { max_trie_node_visits, checkpoint_interval_nodes } = mask_limits;
        Self { chunks, reduction, max_model_work, max_trie_node_visits,
            checkpoint_interval_nodes, mask_visits_per_chunk, max_mask_visits }
    }
}
fn planning(limits: SourcePlanningLimits) -> PlanningRecipe {
    let SourcePlanningLimits { max_input_bytes, max_context_tokens, max_passages, compiler, source } = limits;
    let CompileLimits { max_schema_bytes, max_string_bytes, max_array_items, max_output_bytes,
        max_states, max_transitions, max_mask_bytes } = compiler;
    PlanningRecipe { max_input_bytes, max_context_tokens, max_passages,
        compiler: CompilerRecipe { max_schema_bytes, max_string_bytes, max_array_items,
            max_output_bytes, max_states, max_transitions, max_mask_bytes }, source }
}
#[derive(Serialize)]
struct AggregationRecipe {
    aggregation: CorpusSummaryLimits,
    max_bullets: usize,
    max_result_bytes: usize,
}
#[derive(Serialize)]
struct SummarySynthesisRecipe {
    max_evidence_segments: usize,
    max_evidence_bytes: usize,
    verification: GroundingBudget,
}
#[derive(Serialize)]
struct QuestionSynthesisRecipe { max_evidence_passages: usize, max_evidence_bytes: usize }
#[derive(Serialize)]
#[serde(tag = "task", rename_all = "snake_case")]
enum GenerationRecipe {
    Summary {
        execution: &'static str,
        reduction_policy: &'static str,
        options: SummaryOptions,
        synthesis_options: SummaryOptions,
        budget: TaskBudget,
        planning: PlanningRecipe,
        mapping: MappingRecipe,
        aggregation: AggregationRecipe,
        synthesis: Option<SummarySynthesisRecipe>,
        hierarchy: Option<SummaryHierarchyLimits>,
        max_model_work: Int8Work,
        max_mask_visits: u64,
        max_verification: GroundingBudget,
        max_synthesis_verification: GroundingBudget,
        max_summary_scan_steps: u64,
    },
    Question {
        execution: &'static str,
        options: AnswerOptions,
        budget: TaskBudget,
        planning: PlanningRecipe,
        mapping: MappingRecipe,
        verification: GroundingBudget,
        synthesis: Option<QuestionSynthesisRecipe>,
        hierarchy: Option<QuestionHierarchyLimits>,
        max_question_bytes: usize,
        max_model_work: Int8Work,
        max_mask_visits: u64,
        max_verification: GroundingBudget,
    },
}
impl From<Int8SemanticSourceDocumentConfig> for GenerationRecipe {
    fn from(config: Int8SemanticSourceDocumentConfig) -> Self {
        match config {
            Int8SemanticSourceDocumentConfig::Summary(config) => {
                let Int8SummaryDocumentBatchConfig { options, synthesis_options, budget, planning: source_planning,
                    mapping, aggregation, synthesis, hierarchy, max_model_work, max_mask_visits,
                    max_verification, max_synthesis_verification, max_summary_scan_steps } = config;
                let Int8SummaryLimits { aggregation, max_bullets, max_result_bytes } = aggregation;
                let CorpusSummaryLimits { max_unique_bullets, max_citations, max_evidence_spans,
                    max_value_bytes, max_scan_steps } = aggregation;
                let aggregation = AggregationRecipe { aggregation: CorpusSummaryLimits {
                    max_unique_bullets, max_citations, max_evidence_spans, max_value_bytes, max_scan_steps },
                    max_bullets, max_result_bytes };
                let synthesis = synthesis.map(|SummarySynthesisLimits { max_evidence_segments,
                    max_evidence_bytes, verification }| SummarySynthesisRecipe {
                        max_evidence_segments, max_evidence_bytes, verification });
                let hierarchy = hierarchy.map(|SummaryHierarchyLimits { max_levels, max_passes,
                    max_tokenizer_calls, max_tokenizer_bytes }| SummaryHierarchyLimits {
                        max_levels, max_passes, max_tokenizer_calls, max_tokenizer_bytes });
                let execution = if hierarchy.is_some() { INT8_SUMMARY_HIERARCHY_EXECUTION }
                    else if synthesis.is_some() { INT8_SUMMARY_SYNTHESIS_EXECUTION }
                    else { INT8_CORPUS_SUMMARY_EXECUTION };
                Self::Summary { execution, reduction_policy: SUMMARY_REDUCTION_POLICY,
                    options, synthesis_options, budget, planning: planning(source_planning),
                    mapping: mapping.into(), aggregation, synthesis, hierarchy, max_model_work,
                    max_mask_visits, max_verification, max_synthesis_verification, max_summary_scan_steps }
            }
            Int8SemanticSourceDocumentConfig::Question(config) => {
                let Int8QuestionDocumentBatchConfig { options, budget, planning: source_planning,
                    mapping, verification, synthesis, hierarchy, max_question_bytes, max_model_work,
                    max_mask_visits, max_verification } = config;
                let synthesis = synthesis.map(|QuestionSynthesisLimits { max_evidence_passages,
                    max_evidence_bytes }| QuestionSynthesisRecipe { max_evidence_passages, max_evidence_bytes });
                let hierarchy = hierarchy.map(|QuestionHierarchyLimits { max_levels, max_passes,
                    max_tokenizer_calls, max_tokenizer_bytes }| QuestionHierarchyLimits {
                        max_levels, max_passes, max_tokenizer_calls, max_tokenizer_bytes });
                let execution = if hierarchy.is_some() { INT8_QUESTION_HIERARCHY_EXECUTION }
                    else { INT8_QUESTION_SYNTHESIS_EXECUTION };
                Self::Question { execution, options, budget, planning: planning(source_planning),
                    mapping: mapping.into(), verification, synthesis, hierarchy, max_question_bytes,
                    max_model_work, max_mask_visits, max_verification }
            }
        }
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
struct Settings<'a> {
    generation: GenerationRecipe,
    options: &'a Int8SourceSemanticOptions,
    judge_planning: JudgeRecipe,
    review: ReviewRecipe,
    input_encoding: &'a UntrustedEncoding,
    document_encoding_work_limits: Option<SafeBpeWorkLimits>,
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    max_model_work: Int8Work,
}
impl<'a> Settings<'a> {
    #[allow(clippy::too_many_arguments)]
    fn declaration(config: Int8SemanticSourceDocumentConfig, options: &'a Int8SourceSemanticOptions,
        judge_planning: JudgeLimits, review: Int8FaithfulnessMapLimits, encoding: &'a UntrustedEncoding,
        document_encoding: Option<SafeBpeWorkLimits>, work: Int8SemanticSourceDocumentBatchLimits) -> Self {
        let Int8SemanticSourceDocumentBatchLimits { max_model_work, max_encoding_work } = work;
        Self { generation: config.into(), options, judge_planning: judge_planning.into(), review: review.into(),
            input_encoding: encoding, document_encoding_work_limits: document_encoding,
            invocation_encoding_work_limits: max_encoding_work, max_model_work }
    }
}
impl<'a> From<&'a Int8SemanticSourceDocumentBatchPlanner> for Settings<'a> {
    fn from(compiler: &'a Int8SemanticSourceDocumentBatchPlanner) -> Self {
        Self::declaration(compiler.config(), compiler.options(), compiler.judge_planning_limits(),
            compiler.review_limits(), compiler.document_encoding(), compiler.encoding_work_limits(), compiler.limits())
    }
}

/// No Debug, Deserialize or caller-supplied recipe. Only immutable settings and
/// the real source/judge identities serialize; the factory's current private
/// document, claimed state and native completion capabilities never serialize.
pub struct Int8SemanticSourceDocumentJobRecipe {
    compiler: Arc<Int8SemanticSourceDocumentBatchPlanner>,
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
    source_identity: &'a ExecutionIdentity,
    judge_identity: &'a ExecutionIdentity,
    settings: Settings<'a>,
    job: JobLimits,
}
impl Serialize for Int8SemanticSourceDocumentJobRecipe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (semantic_document_execution, semantic_scope) = match self.compiler.config() {
            Int8SemanticSourceDocumentConfig::Summary(_) =>
                (INT8_SEMANTIC_SUMMARY_DOCUMENT_EXECUTION, SEMANTIC_SUMMARY_DOCUMENT_SCOPE),
            Int8SemanticSourceDocumentConfig::Question(_) =>
                (INT8_SEMANTIC_QUESTION_DOCUMENT_EXECUTION, SEMANTIC_QUESTION_DOCUMENT_SCOPE),
        };
        RecipeView { version: 1, dependency_scope: "item-local-complete-source-generation-and-review",
            input_policy: INPUT_POLICY, execution: INT8_SEMANTIC_SOURCE_DOCUMENT_JOB_EXECUTION,
            resident_execution: INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION,
            semantic_document_execution, semantic_scope, source_execution: INT8_SOURCE_EXECUTION,
            source_prompt: SOURCE_PROMPT_VERSION, chunk_profile: CHUNK_PROFILE,
            answer_passage_layout: ANSWER_PASSAGE_LAYOUT_VERSION, json_runtime: JSON_RUNTIME_VERSION,
            source_runtime: SOURCE_JSON_RUNTIME_VERSION, semantic_verification: SOURCE_SEMANTIC_VERSION,
            claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION, semantic_calibration: SOURCE_SEMANTIC_CALIBRATION,
            judge_execution: INT8_JUDGE_EXECUTION, judge_prompt: JUDGE_PROMPT_VERSION,
            faithfulness: FAITHFULNESS_VERSION, faithfulness_map_execution: INT8_FAITHFULNESS_MAP_EXECUTION,
            faithfulness_aggregation: FAITHFULNESS_AGGREGATION_PROFILE,
            reservation_policy: RESERVATION_POLICY, auxiliary_policy: AUXILIARY_POLICY,
            encoding_scope: ENCODING_SCOPE, encoding_accounting: SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING,
            source_identity: self.compiler.base_execution_identity(), judge_identity: self.compiler.judge_identity(),
            settings: self.compiler.as_ref().into(), job: self.limits }.serialize(serializer)
    }
}
impl Int8SemanticSourceDocumentJobRecipe {
    fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        if limits != self.limits { return Err(BatchCode::InvalidLimits.into()); }
        let compiler = &self.compiler;
        check_job_limits(compiler.config(), compiler.options(), compiler.document_encoding(),
            compiler.encoding_work_limits(), compiler.limits(), limits)
    }
    fn durable_work(&self, prepared: &PreparedInt8SemanticSourceDocument) -> Result<JobWork, BatchItemFailure> {
        self.compiler.verify_prepared(prepared)?;
        if prepared.model_work() != self.compiler.options().max_model_work
            || prepared.max_result_bytes() != self.compiler.max_result_bytes() {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        let work = JobWork { model: prepared.model_work(), mask_node_visits: prepared.reserved_mask_visits() };
        if !work.fits(self.limits.max_work) { return Err(BatchItemFailure::fatal(BatchCode::WorkLimit)); }
        Ok(work)
    }
}

/// Freeze an actual complete-document factory before private population or
/// storage IO. The factory permits one native invocation; a fresh resumed
/// factory must reproduce the same immutable keyed recipe.
pub struct Int8SemanticSourceDocumentJobPlanner {
    recipe: Arc<Int8SemanticSourceDocumentJobRecipe>,
}
impl Int8SemanticSourceDocumentJobPlanner {
    pub fn new(compiler: Arc<Int8SemanticSourceDocumentBatchPlanner>, limits: JobLimits) -> Result<Self, BatchFault> {
        let recipe = Int8SemanticSourceDocumentJobRecipe { compiler, limits };
        recipe.check_job_limits(limits)?;
        bounded_json(&recipe, SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES).map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { recipe: Arc::new(recipe) })
    }
    pub fn batch_planner(&self) -> &Int8SemanticSourceDocumentBatchPlanner { &self.recipe.compiler }
    pub fn job_recipe(&self) -> &Int8SemanticSourceDocumentJobRecipe { &self.recipe }
    pub fn job_limits(&self) -> JobLimits { self.recipe.limits }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.base_execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.judge_identity() }
    pub fn max_result_bytes(&self) -> u64 { self.recipe.compiler.max_result_bytes() }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.recipe.check_job_limits(limits) }
    /// Compare every declared semantic setting with the actual immutable
    /// compiler using the same exhaustive projection as authenticated resume.
    /// Equal memory geometry alone cannot authorize a changed task policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matches_declaration(&self, config: Int8SemanticSourceDocumentConfig,
        options: &Int8SourceSemanticOptions, judge_planning: JudgeLimits, review: Int8FaithfulnessMapLimits,
        encoding: &UntrustedEncoding, document_encoding: Option<SafeBpeWorkLimits>,
        work: Int8SemanticSourceDocumentBatchLimits) -> Result<bool, BatchFault> {
        check_job_limits(config, options, encoding, document_encoding, work, self.job_limits())?;
        let declared = Settings::declaration(config, options, judge_planning, review, encoding, document_encoding, work);
        let actual = Settings::from(self.batch_planner());
        let declared = bounded_json(&declared, SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES)
            .map_err(|_| BatchCode::InvalidLimits)?;
        let actual = bounded_json(&actual, SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES)
            .map_err(|_| BatchCode::InvalidLimits)?;
        Ok(declared == actual)
    }
    pub(crate) fn retain_compiler(&self) -> Arc<Int8SemanticSourceDocumentBatchPlanner> {
        Arc::clone(&self.recipe.compiler)
    }
    pub(crate) fn retain_recipe(&self) -> Arc<Int8SemanticSourceDocumentJobRecipe> { Arc::clone(&self.recipe) }
}

/// Delegation preserves the resident preparation ledger, single invocation,
/// original-input owner, complete-result seals and native cancellation policy.
pub struct Int8SemanticSourceDocumentJobProcessor<'e, 'w, 'v, A: Int8SemanticSourceDocumentBatchAdmission> {
    native: NativeInt8SemanticSourceDocumentBatch<'e, 'w, 'v, A>,
    recipe: Arc<Int8SemanticSourceDocumentJobRecipe>,
}
impl<'e, 'w, 'v, A: Int8SemanticSourceDocumentBatchAdmission>
    Int8SemanticSourceDocumentJobProcessor<'e, 'w, 'v, A> {
    pub fn new(planner: Int8SemanticSourceDocumentJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::new_scheduled(planner, engine, vocabulary, admission, None)
    }
    pub fn new_scheduled(planner: Int8SemanticSourceDocumentJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>)
        -> Result<Self, BatchFault> {
        planner.check_job_limits(planner.job_limits())?;
        let recipe = planner.recipe;
        let native = NativeInt8SemanticSourceDocumentBatch::new_shared_scheduled(
            Arc::clone(&recipe.compiler), engine, vocabulary, admission, prefill)?;
        Ok(Self { native, recipe })
    }
}
impl<A: Int8SemanticSourceDocumentBatchAdmission> BatchProcessor
    for Int8SemanticSourceDocumentJobProcessor<'_, '_, '_, A> {
    type Args = SemanticSourceDocumentArgs;
    type Prepared = Arc<PreparedInt8SemanticSourceDocument>;
    type Output = GuardedOutput<Int8SemanticSourceDocumentRun, A::Guard>;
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
impl<A: Int8SemanticSourceDocumentBatchAdmission> DurableBatchProcessor
    for Int8SemanticSourceDocumentJobProcessor<'_, '_, '_, A> {
    type Recipe = Int8SemanticSourceDocumentJobRecipe;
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
