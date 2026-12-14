//! Authenticated complete-source QA with one private question per item.
//! The existing native semantic population owns generation and final review;
//! this adapter adds one immutable recipe and journal work authority.
use super::JudgeRecipe;
use super::document::ReviewRecipe;
use std::sync::Arc;
use serde::{Serialize, Serializer};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, generation::GuardedOutput,
        source::grouped_int4::{
            question::{Int4QuestionDocumentBatchConfig, QuestionDocumentArgs,
                semantic::{Int4SemanticQuestionDocumentBatchPlanner, NativeInt4SemanticQuestionDocumentBatch,
                    INT4_SEMANTIC_QUESTION_DOCUMENT_CORPUS_EXECUTION}},
            document::semantic::{Int4SemanticSourceDocumentRun, PreparedInt4SemanticSourceDocument,
                INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION, SEMANTIC_SOURCE_DOCUMENT_SCOPE,
                corpus::{Int4SemanticSourceDocumentBatchAdmission, Int4SemanticSourceDocumentBatchLimits,
                    SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING}}}},
    execution_identity::ExecutionIdentity,
    grammar::runtime::{JSON_RUNTIME_VERSION, SOURCE_JSON_RUNTIME_VERSION},
    jobs::{JobLimits, JobWork, manifest::bounded_json, runner::DurableBatchProcessor,
        runner::source::grouped_int4::question_document::{Int4QuestionDocumentJobRecipe, check_limits}},
    native_engine::{decode::DecodeStepControl, strict_int4::{Int4Work, StrictInt4Engine}},
    tasks::{answer::ANSWER_PASSAGE_LAYOUT_VERSION, extract::ExtractionVocabulary,
        judge::{FAITHFULNESS_VERSION, FAITHFULNESS_AGGREGATION_PROFILE, JUDGE_PROMPT_VERSION,
            grouped_int4::{INT4_JUDGE_EXECUTION,
                faithfulness_map::INT4_FAITHFULNESS_MAP_EXECUTION}},
        mapreduce::CHUNK_PROFILE,
        source_planning::{SOURCE_PROMPT_VERSION, grouped_int4::{INT4_SOURCE_EXECUTION,
            semantic::{Int4SourceSemanticOptions, SOURCE_SEMANTIC_VERSION,
                SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_CALIBRATION}}}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

/// One serialized/canonical recipe buffer and the conservatively admitted
/// owned generation recipe each fit this bound.
pub const INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_RECIPE_BYTES: usize = 1024 * 1024 - 1024;
pub const INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_EXECUTION: &str =
    "grouped-int4-durable-per-record-question-complete-source-review-v1";
const INPUT_POLICY: &str = "complete-original-source-private-question-per-item-final-review-v1";
const RESERVATION_POLICY: &str = "complete-combined-native-and-source-mask-debit-per-durable-attempt-v1";
const AUXILIARY_POLICY: &str = "both-question-verification-pools-funded-for-every-lifetime-attempt-v1";
const ENCODING_SCOPE: &str = "one-invocation-complete-question-document-reservations-including-failed-preparation-v1";

/// Pure pre-IO check. Journal native/mask authority is exact, and both
/// non-journal verification pools fund every allowed attempt across resumes.
pub(crate) fn check_job_limits(compiler: &Int4SemanticQuestionDocumentBatchPlanner,
    limits: JobLimits) -> Result<(), BatchFault> {
    check_declaration(*compiler.config(), compiler.options(), compiler.document_encoding(),
        compiler.encoding_work_limits(), compiler.limits(), limits)
}
pub(crate) fn check_declaration(config: Int4QuestionDocumentBatchConfig,
    options: &Int4SourceSemanticOptions, encoding: &UntrustedEncoding,
    encoding_limits: Option<SafeBpeWorkLimits>, work: Int4SemanticSourceDocumentBatchLimits,
    limits: JobLimits) -> Result<(), BatchFault> {
    check_limits(config, limits)?;
    work.validate_document(options, encoding, encoding_limits)?;
    if config.synthesis.is_none() || config.max_model_work != work.max_model_work
        || limits.max_work != JobWork::from_int4(work.max_model_work, config.max_mask_visits)
        || limits.max_id_bytes > 256
        || config.mapping.chunks.max_input_bytes.checked_add(config.max_question_bytes)
            .is_none_or(|bytes| bytes > limits.max_input_bytes_per_item)
        || config.max_question_bytes > options.limits.max_claim_bytes
        || config.max_question_bytes > options.limits.max_total_claim_bytes
        || options.limits.max_output_bytes > limits.max_result_bytes as u64 {
        return Err(BatchCode::InvalidLimits.into());
    }
    Ok(())
}

/// Questions are authenticated in original item envelopes. The recipe stores
/// only the real compiler's fixed policy, identities and complete authority.
pub struct Int4SemanticQuestionDocumentJobRecipe {
    compiler: Arc<Int4SemanticQuestionDocumentBatchPlanner>,
    generation: Int4QuestionDocumentJobRecipe,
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
    generation: &'a Int4QuestionDocumentJobRecipe,
    options: &'a Int4SourceSemanticOptions,
    judge_planning: JudgeRecipe,
    review: ReviewRecipe,
    input_encoding: &'a UntrustedEncoding,
    document_encoding_work_limits: Option<SafeBpeWorkLimits>,
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
    max_model_work: Int4Work,
    job: JobLimits,
}
impl Serialize for Int4SemanticQuestionDocumentJobRecipe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Int4SemanticSourceDocumentBatchLimits { max_model_work, max_encoding_work } = self.compiler.limits();
        RecipeView { version: 1, dependency_scope: "item-local-complete-source-question-and-review",
            input_policy: INPUT_POLICY, execution: INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_EXECUTION,
            resident_execution: INT4_SEMANTIC_QUESTION_DOCUMENT_CORPUS_EXECUTION,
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
            group_width: self.compiler.group_width(), source_identity: self.compiler.base_execution_identity(),
            judge_identity: self.compiler.judge_identity(), generation: &self.generation,
            options: self.compiler.options(), judge_planning: self.compiler.judge_planning_limits().into(),
            review: self.compiler.review_limits().into(), input_encoding: self.compiler.document_encoding(),
            document_encoding_work_limits: self.compiler.encoding_work_limits(),
            invocation_encoding_work_limits: max_encoding_work, max_model_work, job: self.limits }.serialize(serializer)
    }
}
impl Int4SemanticQuestionDocumentJobRecipe {
    fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> {
        if limits != self.limits { return Err(BatchCode::InvalidLimits.into()); }
        check_job_limits(&self.compiler, limits)
    }
    fn checked_document(&self, document: BatchDocument<QuestionDocumentArgs>)
        -> Result<BatchDocument<QuestionDocumentArgs>, BatchItemFailure> {
        let args = document.task_args.as_ref().ok_or_else(|| BatchItemFailure::reject(BatchCode::Planning))?;
        if document.text.len().checked_add(args.question.len())
            .is_none_or(|bytes| bytes > self.limits.max_input_bytes_per_item) {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        Ok(document)
    }
    fn durable_work(&self, prepared: &PreparedInt4SemanticSourceDocument) -> Result<JobWork, BatchItemFailure> {
        self.compiler.verify_prepared(prepared)?;
        if prepared.options().max_model_work != self.compiler.options().max_model_work
            || prepared.max_result_bytes() != self.compiler.max_result_bytes()
            || prepared.question_bytes() == 0 || prepared.question_bytes() > self.compiler.config().max_question_bytes
            || prepared.source_bytes().checked_add(prepared.question_bytes())
                .is_none_or(|bytes| bytes > self.limits.max_input_bytes_per_item) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        let work = JobWork::from_int4(prepared.options().max_model_work, prepared.reserved_mask_visits());
        if !work.fits(self.limits.max_work) { return Err(BatchItemFailure::fatal(BatchCode::WorkLimit)); }
        Ok(work)
    }
}

pub struct Int4SemanticQuestionDocumentJobPlanner {
    recipe: Arc<Int4SemanticQuestionDocumentJobRecipe>,
}
impl Int4SemanticQuestionDocumentJobPlanner {
    pub fn new(compiler: Arc<Int4SemanticQuestionDocumentBatchPlanner>, limits: JobLimits) -> Result<Self, BatchFault> {
        check_job_limits(&compiler, limits)?;
        let generation = Int4QuestionDocumentJobRecipe::new(compiler.factory(), limits)?;
        let recipe = Int4SemanticQuestionDocumentJobRecipe { compiler, generation, limits };
        bounded_json(&recipe, INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_RECIPE_BYTES)
            .map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { recipe: Arc::new(recipe) })
    }
    pub fn batch_planner(&self) -> &Int4SemanticQuestionDocumentBatchPlanner { &self.recipe.compiler }
    pub fn job_recipe(&self) -> &Int4SemanticQuestionDocumentJobRecipe { &self.recipe }
    pub fn job_limits(&self) -> JobLimits { self.recipe.limits }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.base_execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { self.recipe.compiler.judge_identity() }
    pub fn max_result_bytes(&self) -> u64 { self.recipe.compiler.max_result_bytes() }
    pub fn check_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.recipe.check_job_limits(limits) }
    pub(crate) fn retain_compiler(&self) -> Arc<Int4SemanticQuestionDocumentBatchPlanner> {
        Arc::clone(&self.recipe.compiler)
    }
    pub(crate) fn retain_recipe(&self) -> Arc<Int4SemanticQuestionDocumentJobRecipe> { Arc::clone(&self.recipe) }
}

/// One genuine native population processor is used by original and retained
/// input replay. Failed review cannot commit a generation-only result.
pub struct Int4SemanticQuestionDocumentJobProcessor<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission> {
    native: NativeInt4SemanticQuestionDocumentBatch<'e, 'w, 'v, A>,
    recipe: Arc<Int4SemanticQuestionDocumentJobRecipe>,
}
impl<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission>
    Int4SemanticQuestionDocumentJobProcessor<'e, 'w, 'v, A> {
    pub fn new(planner: Int4SemanticQuestionDocumentJobPlanner, engine: &'e mut StrictInt4Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        planner.check_job_limits(planner.job_limits())?;
        let recipe = planner.recipe;
        let native = NativeInt4SemanticQuestionDocumentBatch::new_shared(
            Arc::clone(&recipe.compiler), engine, vocabulary, admission)?;
        Ok(Self { native, recipe })
    }
}
impl<A: Int4SemanticSourceDocumentBatchAdmission> BatchProcessor
    for Int4SemanticQuestionDocumentJobProcessor<'_, '_, '_, A> {
    type Args = QuestionDocumentArgs;
    type Prepared = Arc<PreparedInt4SemanticSourceDocument>;
    type Output = GuardedOutput<Int4SemanticSourceDocumentRun, A::Guard>;
    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        let document = self.recipe.checked_document(document)?;
        self.native.prepare(document)
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        let document = self.recipe.checked_document(document)?;
        self.native.prepare_with_control(document, control)
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork { self.native.planned_work(prepared) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> { self.native.execute(prepared, control) }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.native.execute_with_context(prepared, context, control)
    }
}
impl<A: Int4SemanticSourceDocumentBatchAdmission> DurableBatchProcessor
    for Int4SemanticQuestionDocumentJobProcessor<'_, '_, '_, A> {
    type Recipe = Int4SemanticQuestionDocumentJobRecipe;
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
