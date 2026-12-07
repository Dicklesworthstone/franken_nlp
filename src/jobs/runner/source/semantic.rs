//! Authenticated retained INT8 summaries and passage answers with complete
//! correlated source review. One durable item owns generation and all reader
//! results; a failed review never commits the source result by itself.

pub mod document;

use std::sync::Arc;
use serde::{Serialize, Serializer};
use super::{CompilerRecipe, PlanningRecipe};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, extract::{ExtractionMaskBudget, GuardedOutput,
            semantic::int8::{check_judge_limits, encoding_workspace}},
        source::quantized::semantic::{Int8SemanticSourceBatchAdmission, Int8SemanticSourceBatchArgs,
            Int8SemanticSourceBatchLimits, Int8SemanticSourceBatchPlanner, Int8SemanticSourceBatchTask,
            NativeInt8SemanticSourceBatch, PreparedInt8SemanticBatchSource}},
    execution_identity::ExecutionIdentity,
    grammar::{CompileLimits, mask::MaskWorkLimits,
        runtime::{JSON_RUNTIME_VERSION, SOURCE_JSON_RUNTIME_VERSION}},
    jobs::{JobLimits, JobWork, manifest::bounded_json, runner::DurableBatchProcessor},
    native_engine::{decode::DecodeStepControl, lmhead::scoring::ScoringLimits,
        strict_int8::{Int8Work, StrictInt8Engine, prefill::Int8PrefillLimits}},
    tasks::{answer::{AnswerInputLimits, ANSWER_PASSAGE_LAYOUT_VERSION},
        extract::ExtractionVocabulary, ir::TaskBudget,
        judge::{JudgeLimits, JudgePlanner, FAITHFULNESS_VERSION, JUDGE_PROMPT_VERSION,
            quantized::INT8_JUDGE_EXECUTION},
        source_planning::{SourcePlanningLimits, SourceTaskPlanner, SOURCE_PROMPT_VERSION,
            quantized::{INT8_SOURCE_EXECUTION, semantic::{Int8SourceSemanticOptions,
                Int8SourceSemanticRun, INT8_SOURCE_SEMANTIC_EXECUTION, SOURCE_SEMANTIC_VERSION,
                SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_SCOPE, SOURCE_SEMANTIC_CALIBRATION}}}},
    tokenizer::{specials::TemplateControlIds, untrusted::{SafeBpeWorkLimits, UntrustedEncoding}},
};

/// The exact private recipe and each of its serialization buffers have this
/// ceiling. Hosts admit both buffers beside the actual retained configuration.
pub const SOURCE_SEMANTIC_JOB_RECIPE_BYTES: usize = 1024 * 1024 - 1024;
const INPUT_POLICY: &str = "fixed-summary-or-answer-complete-original-source-and-review-v1";
const DOCUMENT_ENCODING_SCOPE: &str = "one-source-or-question-manifest-passages-and-all-statement-reviews-v1";
const ENCODING_SCOPE: &str = "one-invocation-across-all-document-attempts-v1";
const RESERVATION_POLICY: &str = "complete-source-generation-and-review-ceiling-per-durable-attempt-v1";

/// Fixed task and complete-statement review policy. Original records provide
/// only documents or questions plus ordered passages. The source task ceiling
/// is exactly task.budget(); records cannot enlarge or replace it.
/// No Debug/Deserialize: settings remain one private immutable owner.
#[derive(Clone)]
pub struct Int8SemanticSourceJobConfig {
    pub task: Int8SemanticSourceBatchTask,
    pub planning: SourcePlanningLimits,
    pub options: Int8SourceSemanticOptions,
    pub judge_planning: JudgeLimits,
    pub encoding: UntrustedEncoding,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
    /// Exactly the journal's five native axes plus mask visits. Each admitted
    /// attempt spends options.max_model_work and masks.max_visits_per_item.
    pub work: Int8SemanticSourceBatchLimits,
}

/// Non-deserializable recipe whose keyed commitment authenticates both actual
/// compilers and all fixed settings. Physical team/prefill widths are separate
/// scheduling choices; they cannot renew persisted attempts or work.
pub struct Int8SemanticSourceJobRecipe {
    config: Int8SemanticSourceJobConfig,
    source_identity: ExecutionIdentity,
    judge_identity: ExecutionIdentity,
}

#[derive(Serialize)]
struct ScorerRecipe {
    max_candidates: usize, max_total_tokens: usize, max_nodes: usize,
    max_depth: usize, max_candidate_id_bytes: usize, max_projected_logits: u64,
}
#[derive(Serialize)]
struct JudgeRecipe {
    per_head: ScorerRecipe, max_total_prompt_tokens: usize,
    max_total_candidate_tokens: usize, max_total_projected_logits: u64,
    max_output_bytes: u64,
}
impl From<JudgeLimits> for JudgeRecipe {
    fn from(limits: JudgeLimits) -> Self {
        let JudgeLimits { per_head, max_total_prompt_tokens, max_total_candidate_tokens,
            max_total_projected_logits, max_output_bytes } = limits;
        let ScoringLimits { max_candidates, max_total_tokens, max_nodes,
            max_depth, max_candidate_id_bytes, max_projected_logits } = per_head;
        Self { per_head: ScorerRecipe { max_candidates, max_total_tokens, max_nodes,
            max_depth, max_candidate_id_bytes, max_projected_logits }, max_total_prompt_tokens,
            max_total_candidate_tokens, max_total_projected_logits, max_output_bytes }
    }
}
#[derive(Serialize)]
struct WorkRecipe {
    max_model_work: Int8Work,
    max_trie_node_visits: usize,
    checkpoint_interval_nodes: usize,
    max_visits_per_item: u64,
    max_visits_per_run: u64,
}
#[derive(Serialize)]
struct Settings<'a> {
    task: Int8SemanticSourceBatchTask,
    task_ceiling: TaskBudget,
    planning: PlanningRecipe,
    /// Question, exact canonical passage manifest and joined original source
    /// share this one aggregate bound before any of their tokenization.
    answer_input: Option<AnswerInputLimits>,
    options: &'a Int8SourceSemanticOptions,
    judge_planning: JudgeRecipe,
    input_encoding: &'a UntrustedEncoding,
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    work: WorkRecipe,
}
impl<'a> From<&'a Int8SemanticSourceJobConfig> for Settings<'a> {
    fn from(config: &'a Int8SemanticSourceJobConfig) -> Self {
        // Exhaustive projections make future compiler, scorer, source and
        // mask axes explicit recipe changes instead of unbound resume knobs.
        let SourcePlanningLimits { max_input_bytes, max_context_tokens, max_passages, compiler, source } = config.planning;
        let CompileLimits { max_schema_bytes, max_string_bytes, max_array_items, max_output_bytes,
            max_states, max_transitions, max_mask_bytes } = compiler;
        let Int8SemanticSourceBatchLimits { max_model_work, masks } = config.work;
        let ExtractionMaskBudget { per_mask, max_visits_per_item, max_visits_per_run } = masks;
        let MaskWorkLimits { max_trie_node_visits, checkpoint_interval_nodes } = per_mask;
        let answer_input = matches!(config.task, Int8SemanticSourceBatchTask::Answer { .. }).then_some(
            AnswerInputLimits { max_passages, max_input_bytes,
                max_input_tokens: config.task.budget().max_input_tokens as usize });
        Self { task: config.task, task_ceiling: config.task.budget(),
            planning: PlanningRecipe { max_input_bytes, max_context_tokens, max_passages,
                compiler: CompilerRecipe { max_schema_bytes, max_string_bytes, max_array_items,
                    max_output_bytes, max_states, max_transitions, max_mask_bytes }, source },
            answer_input, options: &config.options, judge_planning: config.judge_planning.into(),
            input_encoding: &config.encoding, invocation_encoding_work_limits: config.encoding_work_limits,
            work: WorkRecipe { max_model_work, max_trie_node_visits, checkpoint_interval_nodes,
                max_visits_per_item, max_visits_per_run } }
    }
}
#[derive(Serialize)]
struct RecipeView<'a> {
    version: u32,
    dependency_scope: &'static str,
    input_policy: &'static str,
    reservation_policy: &'static str,
    execution: &'static str,
    source_execution: &'static str,
    source_prompt: &'static str,
    answer_passage_layout: &'static str,
    json_runtime: &'static str,
    source_runtime: &'static str,
    semantic_verification: &'static str,
    claim_rendering: &'static str,
    semantic_scope: &'static str,
    semantic_calibration: &'static str,
    judge_execution: &'static str,
    judge_prompt: &'static str,
    faithfulness: &'static str,
    document_encoding_scope: &'static str,
    encoding_scope: &'static str,
    source_identity: &'a ExecutionIdentity,
    judge_identity: &'a ExecutionIdentity,
    settings: Settings<'a>,
}
impl Serialize for Int8SemanticSourceJobRecipe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RecipeView { version: 1, dependency_scope: "item-local", input_policy: INPUT_POLICY,
            reservation_policy: RESERVATION_POLICY, execution: INT8_SOURCE_SEMANTIC_EXECUTION,
            source_execution: INT8_SOURCE_EXECUTION, source_prompt: SOURCE_PROMPT_VERSION,
            answer_passage_layout: ANSWER_PASSAGE_LAYOUT_VERSION, json_runtime: JSON_RUNTIME_VERSION,
            source_runtime: SOURCE_JSON_RUNTIME_VERSION, semantic_verification: SOURCE_SEMANTIC_VERSION,
            claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION, semantic_scope: SOURCE_SEMANTIC_SCOPE,
            semantic_calibration: SOURCE_SEMANTIC_CALIBRATION, judge_execution: INT8_JUDGE_EXECUTION,
            judge_prompt: JUDGE_PROMPT_VERSION, faithfulness: FAITHFULNESS_VERSION,
            document_encoding_scope: DOCUMENT_ENCODING_SCOPE, encoding_scope: ENCODING_SCOPE,
            source_identity: &self.source_identity, judge_identity: &self.judge_identity,
            settings: (&self.config).into() }.serialize(serializer)
    }
}
impl Int8SemanticSourceJobRecipe {
    fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        limits.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let config = &self.config;
        config.work.validate_item(config.options.max_model_work)?;
        let lifetime = JobWork { model: config.work.max_model_work,
            mask_node_visits: config.work.masks.max_visits_per_run };
        if limits.max_work != lifetime || limits.max_id_bytes > 256
            || config.planning.max_input_bytes != limits.max_input_bytes_per_item
            || config.options.limits.max_output_bytes > limits.max_result_bytes as u64 {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(())
    }
}

/// Builds real pinned source and judge compilers before opening job storage.
/// Their declared encoding remains exact while each native processor narrows
/// actual work to the one invocation ledger. All native/mask attempts remain
/// durably spent after interruption and resume, including failed reviews.
pub struct Int8SemanticSourceJobPlanner {
    compiler: Arc<Int8SemanticSourceBatchPlanner>,
    recipe: Arc<Int8SemanticSourceJobRecipe>,
}
impl Int8SemanticSourceJobPlanner {
    pub fn pinned(controls: &TemplateControlIds, eos: u32, mut identity: ExecutionIdentity,
        config: Int8SemanticSourceJobConfig) -> Result<Self, BatchFault> {
        config.task.validate_semantic(&config.options)?;
        config.planning.validate().map_err(|_| BatchCode::InvalidLimits)?;
        config.work.validate_item(config.options.max_model_work)?;
        check_judge_limits(config.judge_planning)?;
        encoding_workspace(&config.encoding, config.encoding_work_limits)?;
        if let Some(answer) = Settings::from(&config).answer_input {
            answer.validate().map_err(|_| BatchCode::InvalidLimits)?;
        }
        bounded_json(&Settings::from(&config), SOURCE_SEMANTIC_JOB_RECIPE_BYTES)
            .map_err(|_| BatchCode::InvalidLimits)?;
        let source = Arc::new(SourceTaskPlanner::pinned(controls, eos)
            .and_then(|planner| planner.with_document_encoding(config.encoding.clone()))
            .map_err(|_| BatchCode::Admission)?);
        identity.task_spec = config.task.built_in().spec().identity();
        identity.tokenizer_digest = source.tokenizer_digest();
        identity.template_digest = *source.template_digest();
        let judge = Arc::new(JudgePlanner::pinned(controls, eos)
            .and_then(|planner| planner.with_document_encoding(config.encoding.clone()))
            .map_err(|_| BatchCode::Admission)?);
        let mut judge_identity = identity.clone();
        judge_identity.task_spec = "judge-v1".to_owned();
        judge_identity.tokenizer_digest = judge.tokenizer_digest();
        judge_identity.template_digest = *judge.template_digest();
        let compiler = Arc::new(Int8SemanticSourceBatchPlanner::new(source, identity,
            config.task.budget(), config.planning, config.task, judge, judge_identity,
            config.judge_planning, config.options.clone(), config.work, config.encoding_work_limits)?);
        let recipe = Int8SemanticSourceJobRecipe { config,
            source_identity: compiler.base_execution_identity().clone(),
            judge_identity: compiler.judge_identity().clone() };
        bounded_json(&recipe, SOURCE_SEMANTIC_JOB_RECIPE_BYTES).map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { compiler, recipe: Arc::new(recipe) })
    }
    /// Genuine compilers and the original configuration survive consuming the
    /// factory, including failed task formation and physical worker unwind.
    pub(crate) fn retain_compiler(&self) -> Arc<Int8SemanticSourceBatchPlanner> { Arc::clone(&self.compiler) }
    pub(crate) fn retain_recipe(&self) -> Arc<Int8SemanticSourceJobRecipe> { Arc::clone(&self.recipe) }
    pub fn config(&self) -> &Int8SemanticSourceJobConfig { &self.recipe.config }
    pub fn job_recipe(&self) -> &Int8SemanticSourceJobRecipe { &self.recipe }
    pub fn execution_identity(&self) -> &ExecutionIdentity { &self.recipe.source_identity }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.recipe.judge_identity }
    pub fn max_result_bytes(&self) -> u64 { self.recipe.config.options.limits.max_output_bytes }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.compiler.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.compiler.encoding_work_limits() }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> { self.compiler.encoding_workspace_bytes() }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.recipe.check_job_limits(limits) }
}

/// One consuming native source-plus-review adapter is the only executable.
/// Its guard remains inside the complete result through spool sync and durable
/// acknowledgement. No deserialized result or arbitrary model callback enters.
pub struct Int8SemanticSourceJobProcessor<'e, 'w, 'v, A: Int8SemanticSourceBatchAdmission> {
    native: NativeInt8SemanticSourceBatch<'e, 'w, 'v, A>,
    recipe: Arc<Int8SemanticSourceJobRecipe>,
}
impl<'e, 'w, 'v, A: Int8SemanticSourceBatchAdmission> Int8SemanticSourceJobProcessor<'e, 'w, 'v, A> {
    pub fn new(planner: Int8SemanticSourceJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::scheduled(planner, engine, vocabulary, admission, None)
    }
    pub fn new_layer_major(planner: Int8SemanticSourceJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Int8PrefillLimits) -> Result<Self, BatchFault> {
        Self::scheduled(planner, engine, vocabulary, admission, Some(prefill))
    }
    fn scheduled(planner: Int8SemanticSourceJobPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>)
        -> Result<Self, BatchFault> {
        let Int8SemanticSourceJobPlanner { compiler, recipe } = planner;
        let native = match prefill {
            None => NativeInt8SemanticSourceBatch::new_shared(compiler, engine, vocabulary, admission),
            Some(prefill) => NativeInt8SemanticSourceBatch::new_shared_layer_major(compiler, engine,
                vocabulary, admission, prefill),
        }?;
        Ok(Self { native, recipe })
    }
}
impl<A: Int8SemanticSourceBatchAdmission> BatchProcessor for Int8SemanticSourceJobProcessor<'_, '_, '_, A> {
    type Args = Int8SemanticSourceBatchArgs;
    type Prepared = PreparedInt8SemanticBatchSource;
    type Output = GuardedOutput<Int8SourceSemanticRun, A::Guard>;
    fn prepare(&mut self, input: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.native.prepare(input)
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, input: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> { self.native.prepare_with_control(input, control) }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork { self.native.planned_work(prepared) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute(prepared, control) }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.native.execute_with_context(prepared, context, control)
    }
}
impl<A: Int8SemanticSourceBatchAdmission> DurableBatchProcessor for Int8SemanticSourceJobProcessor<'_, '_, '_, A> {
    type Recipe = Int8SemanticSourceJobRecipe;
    fn execution_identity(&self) -> &ExecutionIdentity { &self.recipe.source_identity }
    fn job_recipe(&self) -> &Self::Recipe { &self.recipe }
    fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.recipe.check_job_limits(limits) }
    fn durable_work(&self, prepared: &Self::Prepared) -> Result<JobWork, BatchItemFailure> {
        // Verify this invocation's seal BEFORE JobRunner durably debits work.
        // A previous processor's prepared source cannot transfer paid tokens.
        self.native.verify_prepared(prepared)?;
        let config = &self.recipe.config;
        if prepared.model_work() != config.options.max_model_work
            || prepared.max_result_bytes() != config.options.limits.max_output_bytes {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        Ok(JobWork { model: prepared.model_work(), mask_node_visits: config.work.masks.max_visits_per_item })
    }
    fn max_result_bytes(&self, prepared: &Self::Prepared) -> u64 { prepared.max_result_bytes() }
}

#[cfg(test)] mod tests;
