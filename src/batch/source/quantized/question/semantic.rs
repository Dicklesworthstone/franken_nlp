//! Complete-document QA followed by review against the complete original source.
//!
//! Flat or hierarchical synthesis supplies one unchanged final answer. Its
//! question-specific claim is reviewed against every original-source chunk,
//! including evidence not selected for synthesis. This is an uncalibrated,
//! correlated second reader; a failed review publishes no partial answer.
use super::*;
use std::{error::Error, sync::{Mutex, atomic::{AtomicBool, Ordering}}};
use crate::{
    batch::source::quantized::summary::semantic::{self as shared, ControlledDigest, ReviewCounts},
    native_engine::{decode::DecodeCancellationKind, strict_int8::{Int8RunBudget,
        scoring::Int8ScoringBudget}},
    tasks::{judge::{FaithfulnessPolicy, JudgeLimits, JudgePlanner, JudgeRequest,
            quantized::faithfulness_map::{Int8FaithfulnessMapError, Int8FaithfulnessMapLimits,
                Int8FaithfulnessMapPreflight, Int8FaithfulnessMapRun, PreparedInt8FaithfulnessMap,
                INT8_FAITHFULNESS_MAP_EXECUTION}},
        source_planning::quantized::{semantic::{Int8SourceSemanticError, Int8SourceSemanticOptions,
            SourceSemanticEvidenceLayout, SourceSemanticLimits, SourceSemanticNoCheck,
            SourceSemanticStatus, SourceSemanticTarget, SOURCE_SEMANTIC_CALIBRATION,
            SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_VERSION},
            long::question::synthesis::{SynthesisStatus, hierarchy::QuestionHierarchyStatus}}},
    validation::grounded_fields::VerifiedSourceSpan,
};

pub const INT8_SEMANTIC_QUESTION_DOCUMENT_EXECUTION: &str =
    "portable-int8-complete-question-complete-source-review-v1";
pub const SEMANTIC_QUESTION_DOCUMENT_SCOPE: &str =
    "complete-original-source-independent-chunks-not-selected-quotes-or-single-context-equivalent-v1";
const ENCODING_SCOPE: &str =
    "one-original-question-document-prepare-reconstruct-hierarchy-and-final-answer-review-v1";

pub enum Int8SemanticQuestionDocumentError {
    Contract, WorkBudget, ClaimBudget, Accounting, Allocation, OutputBudget, Serialization, AlreadyExecuted,
    Cancelled(DecodeCancellationKind),
    Source(BatchFault), Semantic(Int8SourceSemanticError), Judge(Int8FaithfulnessMapError),
}
impl fmt::Display for Int8SemanticQuestionDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "INT8 semantic question document configuration refused",
            Self::WorkBudget => "INT8 semantic question complete work allowance exceeded",
            Self::ClaimBudget => "INT8 semantic question complete claim allowance exceeded",
            Self::Accounting => "INT8 semantic question original completion differs",
            Self::Allocation => "INT8 semantic question allocation refused",
            Self::OutputBudget => "INT8 semantic question complete output exceeds its limit",
            Self::Serialization => "INT8 semantic question binding serialization refused",
            Self::AlreadyExecuted => "INT8 semantic question document was already attempted",
            Self::Cancelled(_) => "INT8 semantic question document cancelled",
            Self::Source(_) => "INT8 semantic question generation or source preparation failed",
            Self::Semantic(_) => "INT8 semantic question review policy refused",
            Self::Judge(_) => "INT8 semantic question complete-source review failed",
        })
    }
}
impl fmt::Debug for Int8SemanticQuestionDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8SemanticQuestionDocumentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> { match self {
        Self::Source(error) => Some(error), Self::Semantic(error) => Some(error),
        Self::Judge(error) => Some(error), _ => None,
    } }
}
impl From<BatchFault> for Int8SemanticQuestionDocumentError {
    fn from(error: BatchFault) -> Self { Self::Source(error) }
}
impl From<BatchItemFailure> for Int8SemanticQuestionDocumentError {
    fn from(error: BatchItemFailure) -> Self { Self::Source(error.fault) }
}
impl From<Int8SourceSemanticError> for Int8SemanticQuestionDocumentError {
    fn from(error: Int8SourceSemanticError) -> Self { Self::Semantic(error) }
}
impl From<Int8FaithfulnessMapError> for Int8SemanticQuestionDocumentError {
    fn from(error: Int8FaithfulnessMapError) -> Self { Self::Judge(error) }
}
impl From<shared::Int8SemanticSummaryDocumentError> for Int8SemanticQuestionDocumentError {
    fn from(error: shared::Int8SemanticSummaryDocumentError) -> Self {
        use shared::Int8SemanticSummaryDocumentError as E;
        match error {
            E::Contract => Self::Contract, E::WorkBudget => Self::WorkBudget,
            E::ClaimBudget => Self::ClaimBudget, E::Accounting => Self::Accounting,
            E::Allocation => Self::Allocation, E::OutputBudget => Self::OutputBudget,
            E::Serialization => Self::Serialization, E::AlreadyExecuted => Self::AlreadyExecuted,
            E::Cancelled(cause) => Self::Cancelled(cause), E::Source(error) => Self::Source(error),
            E::Semantic(error) => Self::Semantic(error), E::Judge(error) => Self::Judge(error),
        }
    }
}
impl Int8SemanticQuestionDocumentError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> { match self {
        Self::Cancelled(cause) => Some(*cause), Self::Source(error) => error.cancellation,
        Self::Semantic(error) => error.cancellation(), Self::Judge(error) => error.cancellation(),
        _ => None,
    } }
}

/// Retains the exact source/question Strings, immutable factories and the
/// original nonrenewable tokenizer operation through physical worker drain.
pub struct PreparedInt8SemanticQuestionDocument {
    factory: Arc<Int8QuestionDocumentBatchPlanner>,
    source: PreparedInt8QuestionDocument,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SourceSemanticOptions,
    review: Int8FaithfulnessMapLimits,
    expected: Int8SemanticQuestionDocumentPreflight,
    attempted: AtomicBool,
    review_encoding_work: Mutex<SafeBpeWork>,
}
impl PreparedInt8SemanticQuestionDocument {
    #[allow(clippy::too_many_arguments)]
    pub fn new<C: DecodeStepControl>(factory: Arc<Int8QuestionDocumentBatchPlanner>, source: String,
        question: String, judge: Arc<JudgePlanner>, judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SourceSemanticOptions, review: Int8FaithfulnessMapLimits, control: &mut C)
        -> Result<Self, Int8SemanticQuestionDocumentError> {
        let result = (|| {
            poll_question(control)?;
            check_configuration(&factory, &judge, &judge_identity, judge_limits, &options, review)?;
            if source.is_empty() || source.len() > options.limits.max_source_bytes
                || question.trim().is_empty() || question.len() > options.limits.max_claim_bytes
                || source.len().checked_add(options.limits.max_claim_bytes)
                    .is_none_or(|bytes| bytes > review.chunks.max_input_bytes) {
                return Err(Int8SemanticQuestionDocumentError::Contract);
            }
            let prepared = factory.prepare_with_control(source, QuestionDocumentArgs { question }, control)?;
            check_source_authority(factory.config(), prepared.expected)?;
            shared::reserve_combined(prepared.planned_work(), Int8Work::default(), options.max_model_work)?;
            let initial_encoding_work = prepared.map_document_encoding_work()?.unwrap_or_default();
            shared::check_encoding_work(factory.document_encoding(), factory.map_document_encoding_limits(),
                initial_encoding_work)?;
            let policy_digest = policy_binding(&judge, &judge_identity, judge_limits, &options, review, control)?;
            let request_binding = request_binding(&prepared, policy_digest, control)?;
            let expected = Int8SemanticQuestionDocumentPreflight {
                source: prepared.expected, question: Arc::from(shared::copy(&prepared.question)?.into_boxed_str()),
                request_binding, policy_digest, encoding: factory.document_encoding().clone(),
                encoding_limits: factory.map_document_encoding_limits(), initial_encoding_work,
                limits: options.limits, max_model_work: options.max_model_work, judge_policy: options.judge_policy,
            };
            poll_question(control)?;
            Ok(Self { factory, source: prepared, judge, judge_identity, judge_limits, options, review,
                expected, attempted: AtomicBool::new(false), review_encoding_work: Mutex::new(SafeBpeWork::default()) })
        })();
        terminal(result, control)
    }
    pub fn execution_identities(&self) -> &[ExecutionIdentity] { &self.source.identities }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn generation_config(&self) -> &Int8QuestionDocumentBatchConfig { self.factory.config() }
    pub fn options(&self) -> &Int8SourceSemanticOptions { &self.options }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn judge_mapping_limits(&self) -> Int8FaithfulnessMapLimits { self.review }
    pub fn source_bytes(&self) -> usize { self.source.source.len() }
    pub fn source_capacity_bytes(&self) -> usize { self.source.source.capacity() }
    pub fn question_bytes(&self) -> usize { self.source.question.len() }
    pub fn question_capacity_bytes(&self) -> usize { self.source.question.capacity() }
    pub fn source_reserved_work(&self) -> Int8Work { self.source.planned_work() }
    pub fn reserved_mask_visits(&self) -> u64 { self.source.reserved_mask_visits() }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn input_encoding(&self) -> &UntrustedEncoding { self.factory.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.factory.map_document_encoding_limits() }
    pub fn input_encoding_work(&self) -> Result<Option<SafeBpeWork>, Int8SemanticQuestionDocumentError> {
        let source = self.source.map_document_encoding_work()?;
        let review = *self.review_encoding_work.try_lock().map_err(|_| Int8SemanticQuestionDocumentError::Accounting)?;
        let work = source.unwrap_or_default().checked_add(review).ok_or(Int8SemanticQuestionDocumentError::WorkBudget)?;
        shared::check_encoding_work(self.input_encoding(), self.encoding_work_limits(), work)?;
        Ok(source.map(|_| work))
    }
    pub fn preflight_metadata(&self) -> Int8SemanticQuestionDocumentPreflight { self.expected.clone() }
    pub fn preflight_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &StrictInt8Engine<'_>, control: &mut C) -> Result<(), Int8SemanticQuestionDocumentError> {
        poll_question(control)?;
        self.factory.owns(&self.source)?;
        check_source_authority(self.factory.config(), self.source.expected)?;
        if admitted != self.execution_identities() {
            return Err(Int8SemanticQuestionDocumentError::Contract);
        }
        capacity(&self.factory, engine)?;
        check_model(&self.judge_identity, engine.artifact_identity())?;
        if self.review.chunks.context_tokens != engine.kv_cache().capacity_positions()
            || self.options.judge_budget.max_kv_bytes != self.factory.config.budget.max_kv_bytes {
            return Err(Int8SemanticQuestionDocumentError::Contract);
        }
        for identity in admitted { poll_question(control)?; check_model(identity, engine.artifact_identity())?; }
        self.input_encoding_work()?;
        poll_question(control)
    }
    pub fn execute_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int8SemanticQuestionDocumentRun, Int8SemanticQuestionDocumentError> {
        self.execute_retained_with_control(admitted, engine, vocabulary, None, control)
    }
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, prefill: Int8PrefillLimits,
        control: &mut C) -> Result<Int8SemanticQuestionDocumentRun, Int8SemanticQuestionDocumentError> {
        self.execute_retained_with_control(admitted, engine, vocabulary, Some(prefill), control)
    }
    /// The owner stays borrowed until the hosted physical callback joins.
    /// Failed execution never permits a replay or a renewed work allowance.
    pub(crate) fn execute_retained_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Option<Int8PrefillLimits>, control: &mut C)
        -> Result<Int8SemanticQuestionDocumentRun, Int8SemanticQuestionDocumentError> {
        let result = (|| {
            self.claim_attempt()?;
            poll_question(control)?;
            if let Some(limits) = prefill {
                limits.validate().map_err(|_| Int8SemanticQuestionDocumentError::Contract)?;
            }
            self.preflight_with_control(admitted, engine, control)?;
            let plan = self.factory.plan(&self.source.source, &self.source.question,
                &self.source.operation, control, true)?;
            self.factory.compare(&plan, &self.source, control)?;
            plan.preflight(admitted, engine, control)?;
            let answer = plan.execute(admitted, &self.source.operation, engine, vocabulary, prefill, control)?;
            self.source.expected.verify_completed_with_control(&answer, control)?;
            capacity(&self.factory, engine)?;
            let claim = prepare_claim(&answer, &self.expected, control)?;
            let request = self.review_request(claim.as_deref(), control)?;
            let review = self.prepare_review(request.as_ref(), control)?;
            let output = if let Some(plan) = &review {
                let identities = plan.identities()?;
                let budget = Int8ScoringBudget { native: Int8RunBudget::exact(plan.planned_work()),
                    max_kv_bytes: self.options.judge_budget.max_kv_bytes };
                // Preflight every original-source chunk before any review forward.
                plan.preflight_with_control(&identities, engine, budget, control)?;
                let output = match prefill {
                    None => plan.execute_with_control(&identities, engine, budget, control),
                    Some(prefill) => plan.execute_layer_major_with_control(&identities, engine, budget, prefill, control),
                }?;
                plan.preflight_metadata().verify_completed_with_control(&output, control)?;
                Some(output)
            } else { None };
            capacity(&self.factory, engine)?;
            self.finish(answer, claim, review.as_ref(), output, control)
        })();
        terminal(result, control)
    }
    fn claim_attempt(&self) -> Result<(), Int8SemanticQuestionDocumentError> {
        self.attempted.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ()).map_err(|_| Int8SemanticQuestionDocumentError::AlreadyExecuted)
    }
    fn review_request<C: DecodeStepControl>(&self, claim: Option<&str>, control: &mut C)
        -> Result<Option<JudgeRequest>, Int8SemanticQuestionDocumentError> {
        poll_question(control)?;
        Ok(match claim {
            Some(claim) => Some(JudgeRequest::Faithfulness {
                source: shared::copy(&self.source.source)?, claim: shared::copy(claim)?,
                policy: self.options.judge_policy, budget: self.options.judge_budget }),
            None => None,
        })
    }
    fn prepare_review<'a, C: DecodeStepControl>(&self, request: Option<&'a JudgeRequest>, control: &mut C)
        -> Result<Option<PreparedInt8FaithfulnessMap<'a>>, Int8SemanticQuestionDocumentError> {
        poll_question(control)?;
        let Some(request) = request else { return Ok(None); };
        let context = PlanContext::new(&self.judge_identity, self.options.judge_budget)
            .map_err(|_| Int8SemanticQuestionDocumentError::Contract)?;
        let effective = match (self.input_encoding(), self.encoding_work_limits()) {
            (UntrustedEncoding::ByteFallback, None) => UntrustedEncoding::ByteFallback,
            (UntrustedEncoding::SafeBpeV1(call), Some(total)) => UntrustedEncoding::SafeBpeV1(
                total.remaining_call(self.input_encoding_work()?.ok_or(Int8SemanticQuestionDocumentError::Accounting)?,
                    *call).map_err(|_| Int8SemanticQuestionDocumentError::WorkBudget)?),
            _ => return Err(Int8SemanticQuestionDocumentError::Contract),
        };
        let mut delta = SafeBpeWork::default();
        let result = self.judge.plan_int8_faithfulness_document_with_encoding_budget(request,
            &context, self.judge_limits, self.review, control, &effective, &mut delta);
        // Retain completed work even if this planning pass failed or cancelled.
        // Cancellation keeps its original cause even when the debit also fails.
        let debit = self.debit_review(delta);
        let plan = match result {
            Err(error) if error.cancellation().is_some() => return Err(error.into()),
            result => { debit?; result? }
        };
        if plan.preflight_metadata().source_span() != self.source.expected.discovery().source_span() {
            return Err(Int8SemanticQuestionDocumentError::Accounting);
        }
        shared::reserve_combined(self.source_reserved_work(), plan.planned_work(), self.options.max_model_work)?;
        if plan.total_prompt_tokens()? > self.options.limits.max_total_prompt_tokens
            || plan.planned_work().projected_logits > self.options.limits.max_total_projected_logits {
            return Err(Int8SemanticQuestionDocumentError::WorkBudget);
        }
        poll_question(control)?;
        Ok(Some(plan))
    }
    fn debit_review(&self, delta: SafeBpeWork) -> Result<(), Int8SemanticQuestionDocumentError> {
        let mut review = self.review_encoding_work.try_lock().map_err(|_| Int8SemanticQuestionDocumentError::Accounting)?;
        *review = review.checked_add(delta).ok_or(Int8SemanticQuestionDocumentError::WorkBudget)?;
        let source = self.source.map_document_encoding_work()?.unwrap_or_default();
        let total = source.checked_add(*review).ok_or(Int8SemanticQuestionDocumentError::WorkBudget)?;
        shared::check_encoding_work(self.input_encoding(), self.encoding_work_limits(), total)?;
        Ok(())
    }
    fn finish<C: DecodeStepControl>(&self, answer: Int8QuestionDocumentRun, claim: Option<String>,
        review: Option<&PreparedInt8FaithfulnessMap<'_>>, output: Option<Int8FaithfulnessMapRun>, control: &mut C)
        -> Result<Int8SemanticQuestionDocumentRun, Int8SemanticQuestionDocumentError> {
        poll_question(control)?;
        self.source.expected.verify_completed_with_control(&answer, control)?;
        if claim != prepare_claim(&answer, &self.expected, control)? {
            return Err(Int8SemanticQuestionDocumentError::Accounting);
        }
        let mut counts = ReviewCounts::default();
        let (expected, prompt_tokens, status, not_checked) = match (&claim, review, &output) {
            (Some(_), Some(plan), Some(run)) => {
                let expected = plan.preflight_metadata();
                let status = shared::review_status(run);
                let prompt_tokens = plan.total_prompt_tokens()?;
                counts.add(run, expected, prompt_tokens, status, control)?;
                (Some(expected), prompt_tokens, status, None)
            }
            (None, None, None) => (None, 0, SourceSemanticStatus::NotChecked, Some(SourceSemanticNoCheck::AnswerAbstained)),
            _ => return Err(Int8SemanticQuestionDocumentError::Accounting),
        };
        let mut statements = shared::vector(1)?;
        statements.push(SemanticQuestionDocumentStatement {
            target: SourceSemanticTarget::Answer, claim, status, not_checked, prompt_tokens, review: output, expected });
        let generation_work = self.source.map_document_encoding_work()?.unwrap_or_default();
        let review_work = *self.review_encoding_work.try_lock().map_err(|_| Int8SemanticQuestionDocumentError::Accounting)?;
        let input_encoding = encoding_receipt(self.input_encoding(), self.encoding_work_limits(), generation_work, review_work)?;
        let mut result = Int8SemanticQuestionDocumentRun {
            schema_version: 1, execution: INT8_SEMANTIC_QUESTION_DOCUMENT_EXECUTION, numerics_profile: STRICT_INT8_PROFILE,
            source_reserved_work: self.source_reserved_work(), semantic_model_work: counts.work,
            reserved_model_work: shared::reserve_combined(self.source_reserved_work(), counts.work, self.options.max_model_work)?,
            model_work: shared::add(answer_work(&answer), counts.work)?,
            reserved_mask_node_visits: self.reserved_mask_visits(), mask_node_visit_charge: answer_masks(&answer),
            review_prompt_tokens: counts.prompts, judge_head_count: counts.heads, rewound_positions: counts.rewound,
            answer, input_encoding,
            semantic: SemanticQuestionDocumentReceipt {
                schema_version: 1, algorithm: SOURCE_SEMANTIC_VERSION, claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION,
                evidence_scope: SEMANTIC_QUESTION_DOCUMENT_SCOPE, judge_algorithm: INT8_FAITHFULNESS_MAP_EXECUTION,
                calibration: SOURCE_SEMANTIC_CALIBRATION, same_model_correlated: true, single_context_equivalence: false,
                policy_digest: self.expected.policy_digest, policy: self.options.judge_policy,
                evidence_layout: SourceSemanticEvidenceLayout::Document { span: self.expected.source_span() },
                attempted_statements: counts.attempted, decided_statements: counts.decided,
                abstained_statements: counts.attempted - counts.decided,
                not_checked_statements: 1 - counts.attempted, statements,
            },
            request_binding: self.expected.request_binding, result_binding: [0; 32],
        };
        result.result_binding = result_binding(&result, self.max_result_bytes(), control)?;
        self.expected.verify_completed_with_control(&result, control)?;
        Ok(result)
    }
}

pub(crate) fn check_configuration(factory: &Int8QuestionDocumentBatchPlanner, judge: &JudgePlanner,
    judge_identity: &ExecutionIdentity, planning: JudgeLimits, options: &Int8SourceSemanticOptions,
    review: Int8FaithfulnessMapLimits) -> Result<(), Int8SemanticQuestionDocumentError> {
    factory.config.validate()?; options.validate()?; review.validate(options.judge_budget)?;
    factory.encoding_workspace_bytes()?;
    let config = factory.config();
    let head = planning.per_head;
    if config.synthesis.is_none() || options.limits.max_statements < 1
        || config.mapping.chunks.max_input_bytes > options.limits.max_source_bytes
        || config.max_question_bytes > options.limits.max_claim_bytes
        || config.max_question_bytes > options.limits.max_total_claim_bytes
        || factory.max_result_bytes() > options.limits.max_output_bytes
        || review.max_result_bytes > options.limits.max_output_bytes
        || config.budget.max_kv_bytes != options.judge_budget.max_kv_bytes
        || review.chunks.context_tokens != config.planning.max_context_tokens
        || !fits(config.mapping.max_model_work, options.max_model_work)
        || judge.document_encoding() != factory.document_encoding()
        || judge_identity.task_spec != "judge-v1"
        || judge_identity.template_digest != *judge.template_digest()
        || judge_identity.tokenizer_digest != judge.tokenizer_digest()
        || planning.max_total_prompt_tokens == 0 || planning.max_total_candidate_tokens == 0
        || planning.max_total_projected_logits == 0 || planning.max_output_bytes == 0
        || head.max_candidates < 3 || head.max_total_tokens == 0 || head.max_nodes == 0
        || head.max_depth == 0 || head.max_candidate_id_bytes == 0 || head.max_projected_logits == 0 {
        return Err(Int8SemanticQuestionDocumentError::Contract);
    }
    crate::tasks::source_planning::quantized::semantic::same_model(factory.execution_identity(), judge_identity)?;
    judge_identity.validate().map_err(|_| Int8SemanticQuestionDocumentError::Contract)?;
    Ok(())
}
/// This composition bypasses the resident batch ledger. Reassert its original
/// one-document generation authority before admitting any semantic extension.
fn check_source_authority(config: &Int8QuestionDocumentBatchConfig, expected: Expected)
    -> Result<(), Int8SemanticQuestionDocumentError> {
    config.validate()?;
    if !fits(expected.work, config.mapping.max_model_work) || !fits(expected.work, config.max_model_work)
        || expected.masks > config.mapping.max_mask_visits || expected.masks > config.max_mask_visits
        || !verification_fits(config.verification, config.max_verification) {
        return Err(Int8SemanticQuestionDocumentError::WorkBudget);
    }
    Ok(())
}
fn prepare_claim<C: DecodeStepControl>(answer: &Int8QuestionDocumentRun,
    expected: &Int8SemanticQuestionDocumentPreflight, control: &mut C)
    -> Result<Option<String>, Int8SemanticQuestionDocumentError> {
    expected.source.verify_completed_with_control(answer, control)?;
    poll_question(control)?;
    let text = match answer {
        Int8QuestionDocumentRun::Independent(_) => return Err(Int8SemanticQuestionDocumentError::Contract),
        Int8QuestionDocumentRun::Synthesized(run) => match run.synthesis.status {
            SynthesisStatus::Answered => Some(run.synthesis.answer.as_deref()
                .ok_or(Int8SemanticQuestionDocumentError::Accounting)?),
            SynthesisStatus::NoEvidenceCollected | SynthesisStatus::Abstained => None,
        },
        Int8QuestionDocumentRun::Hierarchical(run) => match run.status {
            QuestionHierarchyStatus::Answered => Some(run.answer()
                .filter(|answer| answer.status == SynthesisStatus::Answered)
                .and_then(|answer| answer.answer.as_deref()).ok_or(Int8SemanticQuestionDocumentError::Accounting)?),
            QuestionHierarchyStatus::NoEvidenceCollected | QuestionHierarchyStatus::EvidenceExhausted
                | QuestionHierarchyStatus::Abstained => None,
        },
    };
    match text {
        Some(text) if !text.trim().is_empty() => Ok(Some(answer_claim(&expected.question, text,
            expected.limits.max_claim_bytes.min(expected.limits.max_total_claim_bytes), control)?)),
        Some(_) => Err(Int8SemanticQuestionDocumentError::ClaimBudget),
        None => Ok(None),
    }
}
/// Exact canonical rendering shared with single-context QA semantics. Measure
/// JSON escaping under cancellation and the claim cap before allocating it.
fn answer_claim<C: DecodeStepControl>(question: &str, answer: &str, cap: usize, control: &mut C)
    -> Result<String, Int8SemanticQuestionDocumentError> {
    #[derive(Serialize)]
    struct Claim<'a> { question: &'a str, answer: &'a str }
    const PREFIX: &str = "The proposed answer to this question is supported by the source: ";
    let body = Claim { question, answer };
    let body_cap = cap.checked_sub(PREFIX.len()).ok_or(Int8SemanticQuestionDocumentError::ClaimBudget)?;
    let mut size = ControlledDigest::new(b"fnlp-int8-semantic-question-claim-size-v1", body_cap as u64, control);
    match size.value(&body) {
        Err(shared::Int8SemanticSummaryDocumentError::OutputBudget) => return Err(Int8SemanticQuestionDocumentError::ClaimBudget),
        result => result?,
    }
    size.checkpoint()?;
    drop(size);
    let json = crate::canonjson::canonical_string(&body).map_err(|_| Int8SemanticQuestionDocumentError::Serialization)?;
    let bytes = PREFIX.len().checked_add(json.len()).filter(|&n| n <= cap)
        .ok_or(Int8SemanticQuestionDocumentError::ClaimBudget)?;
    let mut claim = String::new();
    claim.try_reserve_exact(bytes).map_err(|_| Int8SemanticQuestionDocumentError::Allocation)?;
    claim.push_str(PREFIX); claim.push_str(&json);
    poll_question(control)?;
    Ok(claim)
}
fn answer_work(answer: &Int8QuestionDocumentRun) -> Int8Work {
    match answer {
        Int8QuestionDocumentRun::Independent(run) => run.model_work,
        Int8QuestionDocumentRun::Synthesized(run) => run.model_work,
        Int8QuestionDocumentRun::Hierarchical(run) => run.model_work,
    }
}
fn answer_masks(answer: &Int8QuestionDocumentRun) -> u64 {
    match answer {
        Int8QuestionDocumentRun::Independent(run) => run.mask_node_visit_charge,
        Int8QuestionDocumentRun::Synthesized(run) => run.mask_node_visit_charge,
        Int8QuestionDocumentRun::Hierarchical(run) => run.mask_node_visit_charge,
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Int8SemanticQuestionDocumentEncoding {
    pub scope: &'static str,
    pub policy: UntrustedEncoding,
    pub limits: SafeBpeWorkLimits,
    pub generation_work: SafeBpeWork,
    pub review_work: SafeBpeWork,
    pub work: SafeBpeWork,
}
#[derive(Serialize)]
pub struct SemanticQuestionDocumentStatement {
    pub target: SourceSemanticTarget,
    pub claim: Option<String>,
    pub status: SourceSemanticStatus,
    pub not_checked: Option<SourceSemanticNoCheck>,
    pub prompt_tokens: usize,
    pub review: Option<Int8FaithfulnessMapRun>,
    #[serde(skip)]
    expected: Option<Int8FaithfulnessMapPreflight>,
}
#[derive(Serialize)]
pub struct SemanticQuestionDocumentReceipt {
    pub schema_version: u32,
    pub algorithm: &'static str,
    pub claim_rendering: &'static str,
    pub evidence_scope: &'static str,
    pub judge_algorithm: &'static str,
    pub calibration: &'static str,
    pub same_model_correlated: bool,
    pub single_context_equivalence: bool,
    pub policy_digest: Sha256Digest,
    pub policy: FaithfulnessPolicy,
    pub evidence_layout: SourceSemanticEvidenceLayout,
    pub attempted_statements: usize,
    pub decided_statements: usize,
    pub abstained_statements: usize,
    pub not_checked_statements: usize,
    pub statements: Vec<SemanticQuestionDocumentStatement>,
}
#[derive(Serialize)]
pub struct Int8SemanticQuestionDocumentRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub numerics_profile: &'static str,
    pub source_reserved_work: Int8Work,
    pub semantic_model_work: Int8Work,
    pub reserved_model_work: Int8Work,
    pub model_work: Int8Work,
    pub reserved_mask_node_visits: u64,
    pub mask_node_visit_charge: u64,
    pub review_prompt_tokens: usize,
    pub judge_head_count: usize,
    pub rewound_positions: u64,
    /// Unchanged discovery, synthesis and every original hierarchy pass.
    pub answer: Int8QuestionDocumentRun,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding: Option<Int8SemanticQuestionDocumentEncoding>,
    pub semantic: SemanticQuestionDocumentReceipt,
    #[serde(skip)]
    request_binding: [u8; 32],
    #[serde(skip)]
    result_binding: [u8; 32],
}

/// Opaque source/question completion authority. The private original question
/// is retained to verify the exact final claim; Debug never exposes that text.
#[derive(Clone, Eq, PartialEq)]
pub struct Int8SemanticQuestionDocumentPreflight {
    source: Expected,
    question: Arc<str>,
    request_binding: [u8; 32],
    policy_digest: Sha256Digest,
    encoding: UntrustedEncoding,
    encoding_limits: Option<SafeBpeWorkLimits>,
    initial_encoding_work: SafeBpeWork,
    limits: SourceSemanticLimits,
    max_model_work: Int8Work,
    judge_policy: FaithfulnessPolicy,
}
impl fmt::Debug for Int8SemanticQuestionDocumentPreflight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8SemanticQuestionDocumentPreflight")
            .field("source_span", &self.source_span()).field("chunk_count", &self.chunk_count())
            .field("source_reserved_work", &self.source.work).field("max_model_work", &self.max_model_work)
            .finish_non_exhaustive()
    }
}
impl Int8SemanticQuestionDocumentPreflight {
    pub fn source_span(&self) -> VerifiedSourceSpan { self.source.discovery().source_span() }
    pub fn chunk_count(&self) -> usize { self.source.discovery().chunk_count() }
    pub fn native_chunks(&self) -> usize { self.source.discovery().native_chunks() }
    pub fn source_reserved_work(&self) -> Int8Work { self.source.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.source.masks }
    pub fn verify_completed_with_control<C: DecodeStepControl>(&self, run: &Int8SemanticQuestionDocumentRun,
        control: &mut C) -> Result<(), Int8SemanticQuestionDocumentError> {
        poll_question(control)?;
        if run.request_binding != self.request_binding
            || run.result_binding != result_binding(run, self.limits.max_output_bytes, control)?
            || run.semantic.statements.len() != 1 {
            return Err(Int8SemanticQuestionDocumentError::Accounting);
        }
        let claim = prepare_claim(&run.answer, self, control)?;
        let field = &run.semantic.statements[0];
        if field.target != SourceSemanticTarget::Answer || field.claim != claim {
            return Err(Int8SemanticQuestionDocumentError::Accounting);
        }
        let mut counts = ReviewCounts::default();
        let review_work = match (&field.review, field.expected, &claim) {
            (Some(review), Some(expected), Some(_)) => {
                expected.verify_completed_with_control(review, control)?;
                if expected.source_span() != self.source_span() || field.prompt_tokens == 0
                    || field.status != shared::review_status(review) || field.not_checked.is_some() {
                    return Err(Int8SemanticQuestionDocumentError::Accounting);
                }
                counts.add(review, expected, field.prompt_tokens, field.status, control)?;
                review.input_encoding.as_ref().map(|row| row.work).unwrap_or_default()
            }
            (None, None, None) => {
                if field.status != SourceSemanticStatus::NotChecked
                    || field.not_checked != Some(SourceSemanticNoCheck::AnswerAbstained) || field.prompt_tokens != 0 {
                    return Err(Int8SemanticQuestionDocumentError::Accounting);
                }
                SafeBpeWork::default()
            }
            _ => return Err(Int8SemanticQuestionDocumentError::Accounting),
        };
        let generation_encoding = run.input_encoding.as_ref().map(|row| row.generation_work).unwrap_or_default();
        if !shared::encoding_at_least(generation_encoding, self.initial_encoding_work)
            || encoding_receipt(&self.encoding, self.encoding_limits, generation_encoding, review_work)? != run.input_encoding {
            return Err(Int8SemanticQuestionDocumentError::Accounting);
        }
        let semantic = &run.semantic;
        let reserved = shared::reserve_combined(self.source.work, counts.work, self.max_model_work)?;
        let actual = shared::add(answer_work(&run.answer), counts.work)?;
        if run.schema_version != 1 || run.execution != INT8_SEMANTIC_QUESTION_DOCUMENT_EXECUTION
            || run.numerics_profile != STRICT_INT8_PROFILE
            || run.source_reserved_work != self.source.work || run.semantic_model_work != counts.work
            || run.reserved_model_work != reserved || run.model_work != actual || !fits(actual, reserved)
            || run.reserved_mask_node_visits != self.source.masks
            || run.mask_node_visit_charge != answer_masks(&run.answer) || run.mask_node_visit_charge > self.source.masks
            || run.review_prompt_tokens != counts.prompts || counts.prompts > self.limits.max_total_prompt_tokens
            || counts.work.projected_logits > self.limits.max_total_projected_logits
            || run.judge_head_count != counts.heads || run.rewound_positions != counts.rewound
            || semantic.schema_version != 1 || semantic.algorithm != SOURCE_SEMANTIC_VERSION
            || semantic.claim_rendering != SOURCE_SEMANTIC_CLAIM_VERSION
            || semantic.evidence_scope != SEMANTIC_QUESTION_DOCUMENT_SCOPE
            || semantic.judge_algorithm != INT8_FAITHFULNESS_MAP_EXECUTION
            || semantic.calibration != SOURCE_SEMANTIC_CALIBRATION
            || !semantic.same_model_correlated || semantic.single_context_equivalence
            || semantic.policy_digest != self.policy_digest || semantic.policy != self.judge_policy
            || semantic.evidence_layout != (SourceSemanticEvidenceLayout::Document { span: self.source_span() })
            || semantic.attempted_statements != counts.attempted || semantic.decided_statements != counts.decided
            || semantic.abstained_statements != counts.attempted - counts.decided
            || semantic.not_checked_statements != 1 - counts.attempted {
            return Err(Int8SemanticQuestionDocumentError::Accounting);
        }
        poll_question(control)
    }
}

fn encoding_receipt(policy: &UntrustedEncoding, limits: Option<SafeBpeWorkLimits>,
    generation_work: SafeBpeWork, review_work: SafeBpeWork)
    -> Result<Option<Int8SemanticQuestionDocumentEncoding>, Int8SemanticQuestionDocumentError> {
    let work = generation_work.checked_add(review_work).ok_or(Int8SemanticQuestionDocumentError::WorkBudget)?;
    shared::check_encoding_work(policy, limits, work)?;
    Ok(limits.map(|limits| Int8SemanticQuestionDocumentEncoding {
        scope: ENCODING_SCOPE, policy: policy.clone(), limits, generation_work, review_work, work,
    }))
}
fn policy_binding<C: DecodeStepControl>(judge: &JudgePlanner, identity: &ExecutionIdentity,
    planning: JudgeLimits, options: &Int8SourceSemanticOptions, mapping: Int8FaithfulnessMapLimits,
    control: &mut C) -> Result<Sha256Digest, Int8SemanticQuestionDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-question-document-policy-v1", u64::MAX, control);
    hash.value(&(INT8_SEMANTIC_QUESTION_DOCUMENT_EXECUTION, SEMANTIC_QUESTION_DOCUMENT_SCOPE,
        SOURCE_SEMANTIC_VERSION, SOURCE_SEMANTIC_CLAIM_VERSION, ENCODING_SCOPE, identity, options))?;
    hash.value(&(mapping.chunks, mapping.max_model_work, mapping.max_retained_result_bytes,
        mapping.max_result_bytes, mapping.aggregation))?;
    let head = planning.per_head;
    hash.value(&(planning.max_total_prompt_tokens, planning.max_total_candidate_tokens,
        planning.max_total_projected_logits, planning.max_output_bytes))?;
    hash.value(&(head.max_candidates, head.max_total_tokens, head.max_nodes, head.max_depth,
        head.max_candidate_id_bytes, head.max_projected_logits, judge.document_encoding()))?;
    hash.checkpoint()?;
    Ok(Sha256Digest::of_bytes(&hash.finish()))
}
fn request_binding<C: DecodeStepControl>(source: &PreparedInt8QuestionDocument,
    policy: Sha256Digest, control: &mut C) -> Result<[u8; 32], Int8SemanticQuestionDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-question-document-request-v1", u64::MAX, control);
    hash.value(&(source.source.as_str(), source.question.as_str(), &source.identities, policy,
        source.planned_work(), source.reserved_mask_visits(), source.operation.map_document_encoding_limits()))?;
    hash.checkpoint()?; Ok(hash.finish())
}
fn result_binding<C: DecodeStepControl>(run: &Int8SemanticQuestionDocumentRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8SemanticQuestionDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-question-document-result-v1", cap, control);
    hash.seal(&run.request_binding);
    for statement in &run.semantic.statements {
        hash.checkpoint()?;
        if let Some(review) = &statement.review {
            let (request, result) = review.completion_binding(); hash.seal(&request); hash.seal(&result);
        }
    }
    hash.value(run)?; hash.checkpoint()?; Ok(hash.finish())
}
fn poll_question(control: &mut impl DecodeStepControl) -> Result<(), Int8SemanticQuestionDocumentError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(Int8SemanticQuestionDocumentError::Cancelled(cause)), None => Ok(()),
    }
}
fn terminal<T>(result: Result<T, Int8SemanticQuestionDocumentError>, control: &mut impl DecodeStepControl)
    -> Result<T, Int8SemanticQuestionDocumentError> {
    if result.as_ref().err().and_then(Int8SemanticQuestionDocumentError::cancellation).is_some() { return result; }
    poll_question(control)?; result
}

#[cfg(test)] pub(crate) mod tests;
