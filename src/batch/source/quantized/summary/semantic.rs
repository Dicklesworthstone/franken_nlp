//! Complete-document cited summaries followed by complete-original-source review.
//!
//! The genuine aggregate, synthesis or hierarchy remains unchanged. Every
//! final bullet is reviewed against all original source chunks under one
//! nonrenewable native/tokenizer allowance. No public API attaches diagnostics
//! to caller-supplied JSON, and a failed review publishes no partial summary.
use super::*;
use std::{error::Error, sync::{Mutex, atomic::{AtomicBool, Ordering}}};
use sha2::{Digest, Sha256};
use crate::{
    native_engine::{decode::DecodeCancellationKind, strict_int8::{Int8RunBudget,
        scoring::Int8ScoringBudget}},
    tasks::{judge::{FaithfulnessPolicy, FaithfulnessRelation, JudgeLimits, JudgePlanner, JudgeRequest,
            quantized::faithfulness_map::{Int8FaithfulnessMapError, Int8FaithfulnessMapLimits,
                Int8FaithfulnessMapPreflight, Int8FaithfulnessMapRun, PreparedInt8FaithfulnessMap,
                INT8_FAITHFULNESS_MAP_EXECUTION}},
        source_planning::quantized::semantic::{Int8SourceSemanticError, Int8SourceSemanticOptions,
            SourceSemanticEvidenceLayout, SourceSemanticLimits, SourceSemanticNoCheck,
            SourceSemanticStatus, SourceSemanticTarget, SOURCE_SEMANTIC_CALIBRATION,
            SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_VERSION}},
};

pub const INT8_SEMANTIC_SUMMARY_DOCUMENT_EXECUTION: &str =
    "portable-int8-complete-summary-complete-source-reviews-v1";
pub const SEMANTIC_SUMMARY_DOCUMENT_SCOPE: &str =
    "complete-original-source-independent-chunks-not-citation-only-or-single-context-equivalent-v1";
const ENCODING_SCOPE: &str =
    "one-original-document-prepare-reconstruct-summary-hierarchy-and-all-bullet-reviews-v1";

pub enum Int8SemanticSummaryDocumentError {
    Contract, WorkBudget, ClaimBudget, Accounting, Allocation, OutputBudget, Serialization, AlreadyExecuted,
    Cancelled(DecodeCancellationKind),
    Source(BatchFault), Semantic(Int8SourceSemanticError), Judge(Int8FaithfulnessMapError),
}
impl fmt::Display for Int8SemanticSummaryDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "INT8 semantic summary document configuration refused",
            Self::WorkBudget => "INT8 semantic summary complete work allowance exceeded",
            Self::ClaimBudget => "INT8 semantic summary complete claim allowance exceeded",
            Self::Accounting => "INT8 semantic summary original completion differs",
            Self::Allocation => "INT8 semantic summary allocation refused",
            Self::OutputBudget => "INT8 semantic summary complete output exceeds its limit",
            Self::Serialization => "INT8 semantic summary binding serialization refused",
            Self::AlreadyExecuted => "INT8 semantic summary document was already attempted",
            Self::Cancelled(_) => "INT8 semantic summary document cancelled",
            Self::Source(_) => "INT8 semantic summary generation or source preparation failed",
            Self::Semantic(_) => "INT8 semantic summary review policy refused",
            Self::Judge(_) => "INT8 semantic summary complete-source review failed",
        })
    }
}
impl fmt::Debug for Int8SemanticSummaryDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8SemanticSummaryDocumentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> { match self {
        Self::Source(error) => Some(error), Self::Semantic(error) => Some(error),
        Self::Judge(error) => Some(error), _ => None,
    } }
}
impl From<BatchFault> for Int8SemanticSummaryDocumentError {
    fn from(error: BatchFault) -> Self { Self::Source(error) }
}
impl From<BatchItemFailure> for Int8SemanticSummaryDocumentError {
    fn from(error: BatchItemFailure) -> Self { Self::Source(error.fault) }
}
impl From<Int8SourceSemanticError> for Int8SemanticSummaryDocumentError {
    fn from(error: Int8SourceSemanticError) -> Self { Self::Semantic(error) }
}
impl From<Int8FaithfulnessMapError> for Int8SemanticSummaryDocumentError {
    fn from(error: Int8FaithfulnessMapError) -> Self { Self::Judge(error) }
}
impl Int8SemanticSummaryDocumentError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> { match self {
        Self::Cancelled(cause) => Some(*cause), Self::Source(error) => error.cancellation,
        Self::Semantic(error) => error.cancellation(), Self::Judge(error) => error.cancellation(),
        _ => None,
    } }
}

/// The exact original String, immutable factories and actual source-operation
/// ledger remain owned here. A hosted caller retains this owner outside its
/// scoped CPU callback until the physical team joins, including on error.
pub struct PreparedInt8SemanticSummaryDocument {
    factory: Arc<Int8SummaryDocumentBatchPlanner>,
    source: PreparedInt8SummaryDocument,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SourceSemanticOptions,
    review: Int8FaithfulnessMapLimits,
    expected: Int8SemanticSummaryDocumentPreflight,
    attempted: AtomicBool,
    // Source preparation/reconstruction/hierarchy already debit source.operation.
    // Review deltas are retained here, and every call is tightened by the SUM
    // of these counters. Failed/cancelled planning is debited before returning.
    review_encoding_work: Mutex<SafeBpeWork>,
}
impl PreparedInt8SemanticSummaryDocument {
    #[allow(clippy::too_many_arguments)]
    pub fn new<C: DecodeStepControl>(factory: Arc<Int8SummaryDocumentBatchPlanner>, source: String,
        judge: Arc<JudgePlanner>, judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SourceSemanticOptions, review: Int8FaithfulnessMapLimits, control: &mut C)
        -> Result<Self, Int8SemanticSummaryDocumentError> {
        let result = (|| {
            poll_summary(control)?;
            check_configuration(&factory, &judge, &judge_identity, judge_limits, &options, review)?;
            if source.is_empty() || source.len() > options.limits.max_source_bytes
                || source.len().checked_add(options.limits.max_claim_bytes)
                    .is_none_or(|bytes| bytes > review.chunks.max_input_bytes) {
                return Err(Int8SemanticSummaryDocumentError::Contract);
            }
            let prepared = factory.prepare_with_control(source, SummaryDocumentArgs::default(), control)?;
            check_source_authority(factory.config(), prepared.expected)?;
            reserve_combined(prepared.planned_work(), Int8Work::default(), options.max_model_work)?;
            let initial_encoding_work = prepared.map_document_encoding_work()?.unwrap_or_default();
            check_encoding_work(factory.document_encoding(), factory.map_document_encoding_limits(),
                initial_encoding_work)?;
            let policy_digest = policy_binding(&judge, &judge_identity, judge_limits, &options, review, control)?;
            let request_binding = request_binding(&prepared, policy_digest, control)?;
            let expected = Int8SemanticSummaryDocumentPreflight {
                source: prepared.expected, request_binding, policy_digest,
                encoding: factory.document_encoding().clone(),
                encoding_limits: factory.map_document_encoding_limits(), initial_encoding_work,
                limits: options.limits, max_model_work: options.max_model_work,
                judge_policy: options.judge_policy,
            };
            poll_summary(control)?;
            Ok(Self { factory, source: prepared, judge, judge_identity, judge_limits, options, review,
                expected, attempted: AtomicBool::new(false), review_encoding_work: Mutex::new(SafeBpeWork::default()) })
        })();
        terminal(result, control)
    }
    pub fn execution_identities(&self) -> &[ExecutionIdentity] { &self.source.identities }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn generation_config(&self) -> &Int8SummaryDocumentBatchConfig { self.factory.config() }
    pub fn options(&self) -> &Int8SourceSemanticOptions { &self.options }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn judge_mapping_limits(&self) -> Int8FaithfulnessMapLimits { self.review }
    pub fn source_bytes(&self) -> usize { self.source.source.len() }
    pub fn source_capacity_bytes(&self) -> usize { self.source.source.capacity() }
    pub fn source_reserved_work(&self) -> Int8Work { self.source.planned_work() }
    pub fn reserved_mask_visits(&self) -> u64 { self.source.reserved_mask_visits() }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn input_encoding(&self) -> &UntrustedEncoding { self.factory.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.factory.map_document_encoding_limits() }
    pub fn input_encoding_work(&self) -> Result<Option<SafeBpeWork>, Int8SemanticSummaryDocumentError> {
        let source = self.source.map_document_encoding_work()?;
        let review = *self.review_encoding_work.try_lock().map_err(|_| Int8SemanticSummaryDocumentError::Accounting)?;
        let work = source.unwrap_or_default().checked_add(review).ok_or(Int8SemanticSummaryDocumentError::WorkBudget)?;
        check_encoding_work(self.input_encoding(), self.encoding_work_limits(), work)?;
        Ok(source.map(|_| work))
    }
    pub fn preflight_metadata(&self) -> Int8SemanticSummaryDocumentPreflight { self.expected.clone() }
    pub fn preflight_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &StrictInt8Engine<'_>, control: &mut C) -> Result<(), Int8SemanticSummaryDocumentError> {
        poll_summary(control)?;
        self.factory.owns(&self.source)?;
        check_source_authority(self.factory.config(), self.source.expected)?;
        if admitted != self.execution_identities() {
            return Err(Int8SemanticSummaryDocumentError::Contract);
        }
        capacity(&self.factory, engine)?;
        check_model(&self.judge_identity, engine.artifact_identity())?;
        let positions = engine.kv_cache().capacity_positions();
        if self.review.chunks.context_tokens != positions
            || self.options.judge_budget.max_kv_bytes != self.factory.config.budget.max_kv_bytes {
            return Err(Int8SemanticSummaryDocumentError::Contract);
        }
        for identity in admitted { poll_summary(control)?; check_model(identity, engine.artifact_identity())?; }
        self.input_encoding_work()?;
        poll_summary(control)
    }
    pub fn execute_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int8SemanticSummaryDocumentRun, Int8SemanticSummaryDocumentError> {
        self.execute_retained_with_control(admitted, engine, vocabulary, None, control)
    }
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, prefill: Int8PrefillLimits,
        control: &mut C) -> Result<Int8SemanticSummaryDocumentRun, Int8SemanticSummaryDocumentError> {
        self.execute_retained_with_control(admitted, engine, vocabulary, Some(prefill), control)
    }
    /// Borrow the exact owner through physical drain. The attempt flag forbids
    /// replay or a new tokenizer/native allowance after any execution failure.
    pub(crate) fn execute_retained_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Option<Int8PrefillLimits>, control: &mut C)
        -> Result<Int8SemanticSummaryDocumentRun, Int8SemanticSummaryDocumentError> {
        let result = (|| {
            self.claim_attempt()?;
            poll_summary(control)?;
            if let Some(limits) = prefill {
                limits.validate().map_err(|_| Int8SemanticSummaryDocumentError::Contract)?;
            }
            self.preflight_with_control(admitted, engine, control)?;
            let plan = self.factory.plan(&self.source.source, &self.source.operation, control, true)?;
            self.factory.compare(&plan, &self.source, control)?;
            plan.preflight(admitted, engine, control)?;
            let summary = plan.execute(admitted, &self.source.operation, engine, vocabulary, prefill, control)?;
            self.source.expected.verify_completed_with_control(&summary, control)?;
            capacity(&self.factory, engine)?;
            let statements = prepare_statements(&summary, &self.expected, control)?;
            let requests = self.review_requests(&statements, control)?;
            let reviews = self.prepare_reviews(&requests, control)?;
            // Every final bullet and every original-source chunk is planned
            // and preflighted before the first second-reader model forward.
            reviews.preflight(engine, self.options.judge_budget.max_kv_bytes, control)?;
            let mut outputs = vector(reviews.maps.len())?;
            for plan in &reviews.maps {
                poll_summary(control)?;
                let identities = plan.identities()?;
                let budget = Int8ScoringBudget { native: Int8RunBudget::exact(plan.planned_work()),
                    max_kv_bytes: self.options.judge_budget.max_kv_bytes };
                let output = match prefill {
                    None => plan.execute_with_control(&identities, engine, budget, control),
                    Some(prefill) => plan.execute_layer_major_with_control(&identities, engine, budget, prefill, control),
                }?;
                plan.preflight_metadata().verify_completed_with_control(&output, control)?;
                outputs.push(output);
            }
            capacity(&self.factory, engine)?;
            self.finish(summary, statements, &reviews, outputs, control)
        })();
        terminal(result, control)
    }
    fn claim_attempt(&self) -> Result<(), Int8SemanticSummaryDocumentError> {
        self.attempted.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ()).map_err(|_| Int8SemanticSummaryDocumentError::AlreadyExecuted)
    }
    fn review_requests<C: DecodeStepControl>(&self, statements: &[Statement], control: &mut C)
        -> Result<Vec<JudgeRequest>, Int8SemanticSummaryDocumentError> {
        let mut requests = vector(statements.iter().filter(|row| row.claim.is_some()).count())?;
        for statement in statements {
            poll_summary(control)?;
            if let Some(claim) = &statement.claim {
                requests.push(JudgeRequest::Faithfulness { source: copy(&self.source.source)?, claim: copy(claim)?,
                    policy: self.options.judge_policy, budget: self.options.judge_budget });
            }
        }
        Ok(requests)
    }
    fn prepare_reviews<'a, C: DecodeStepControl>(&self, requests: &'a [JudgeRequest], control: &mut C)
        -> Result<PreparedReviews<'a>, Int8SemanticSummaryDocumentError> {
        let context = PlanContext::new(&self.judge_identity, self.options.judge_budget)
            .map_err(|_| Int8SemanticSummaryDocumentError::Contract)?;
        let mut review = PreparedReviews { maps: vector(requests.len())?, work: Int8Work::default(), prompt_tokens: 0 };
        for request in requests {
            poll_summary(control)?;
            let effective = match (self.input_encoding(), self.encoding_work_limits()) {
                (UntrustedEncoding::ByteFallback, None) => UntrustedEncoding::ByteFallback,
                (UntrustedEncoding::SafeBpeV1(call), Some(total)) => UntrustedEncoding::SafeBpeV1(
                    total.remaining_call(self.input_encoding_work()?.ok_or(Int8SemanticSummaryDocumentError::Accounting)?,
                        *call).map_err(|_| Int8SemanticSummaryDocumentError::WorkBudget)?),
                _ => return Err(Int8SemanticSummaryDocumentError::Contract),
            };
            let mut delta = SafeBpeWork::default();
            let result = self.judge.plan_int8_faithfulness_document_with_encoding_budget(request,
                &context, self.judge_limits, self.review, control, &effective, &mut delta);
            // Commit actual work even when a tokenizer call or later planner
            // check failed. Do not replace its original terminal cause.
            let debit = self.debit_review(delta);
            let plan = match result {
                Err(error) if error.cancellation().is_some() => return Err(error.into()),
                result => { debit?; result? }
            };
            if plan.preflight_metadata().source_span() != self.source.expected.source_span() {
                return Err(Int8SemanticSummaryDocumentError::Accounting);
            }
            review.work = add(review.work, plan.planned_work())?;
            reserve_combined(self.source_reserved_work(), review.work, self.options.max_model_work)?;
            review.prompt_tokens = review.prompt_tokens.checked_add(plan.total_prompt_tokens()?)
                .ok_or(Int8SemanticSummaryDocumentError::WorkBudget)?;
            if review.prompt_tokens > self.options.limits.max_total_prompt_tokens
                || review.work.projected_logits > self.options.limits.max_total_projected_logits {
                return Err(Int8SemanticSummaryDocumentError::WorkBudget);
            }
            review.maps.push(plan);
        }
        poll_summary(control)?;
        Ok(review)
    }
    fn debit_review(&self, delta: SafeBpeWork) -> Result<(), Int8SemanticSummaryDocumentError> {
        let mut review = self.review_encoding_work.try_lock().map_err(|_| Int8SemanticSummaryDocumentError::Accounting)?;
        // Install the completed debit before testing the envelope. An error
        // cannot manufacture a refund through an abandoned temporary counter.
        *review = review.checked_add(delta).ok_or(Int8SemanticSummaryDocumentError::WorkBudget)?;
        let source = self.source.map_document_encoding_work()?.unwrap_or_default();
        let total = source.checked_add(*review).ok_or(Int8SemanticSummaryDocumentError::WorkBudget)?;
        check_encoding_work(self.input_encoding(), self.encoding_work_limits(), total)
    }
    fn finish<C: DecodeStepControl>(&self, summary: Int8SummaryDocumentRun, statements: Vec<Statement>,
        reviews: &PreparedReviews<'_>, results: Vec<Int8FaithfulnessMapRun>, control: &mut C)
        -> Result<Int8SemanticSummaryDocumentRun, Int8SemanticSummaryDocumentError> {
        poll_summary(control)?;
        self.source.expected.verify_completed_with_control(&summary, control)?;
        if results.len() != reviews.maps.len()
            || statements.iter().filter(|row| row.claim.is_some()).count() != results.len() {
            return Err(Int8SemanticSummaryDocumentError::Accounting);
        }
        let mut results = reviews.maps.iter().zip(results);
        let mut rows = vector(statements.len())?;
        let mut counts = ReviewCounts::default();
        for statement in statements {
            poll_summary(control)?;
            let (review, expected, prompt_tokens, status) = if statement.claim.is_some() {
                let (plan, output) = results.next().ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
                let authority = plan.preflight_metadata();
                authority.verify_completed_with_control(&output, control)?;
                let status = review_status(&output);
                let prompt_tokens = plan.total_prompt_tokens()?;
                counts.add(&output, authority, prompt_tokens, status, control)?;
                (Some(output), Some(authority), prompt_tokens, status)
            } else { (None, None, 0, SourceSemanticStatus::NotChecked) };
            rows.push(SemanticSummaryDocumentStatement { target: statement.target, claim: statement.claim, status,
                not_checked: statement.not_checked, prompt_tokens, review, expected });
        }
        if results.next().is_some() { return Err(Int8SemanticSummaryDocumentError::Accounting); }
        if counts.work != reviews.work || counts.prompts != reviews.prompt_tokens {
            return Err(Int8SemanticSummaryDocumentError::Accounting);
        }
        let source_work = self.source.map_document_encoding_work()?.unwrap_or_default();
        let review_work = *self.review_encoding_work.try_lock().map_err(|_| Int8SemanticSummaryDocumentError::Accounting)?;
        let input_encoding = encoding_receipt(self.input_encoding(), self.encoding_work_limits(), source_work, review_work)?;
        let mut result = Int8SemanticSummaryDocumentRun {
            schema_version: 1, execution: INT8_SEMANTIC_SUMMARY_DOCUMENT_EXECUTION, numerics_profile: STRICT_INT8_PROFILE,
            source_reserved_work: self.source_reserved_work(), semantic_model_work: counts.work,
            reserved_model_work: reserve_combined(self.source_reserved_work(), counts.work, self.options.max_model_work)?,
            model_work: add(summary_work(&summary), counts.work)?,
            reserved_mask_node_visits: self.reserved_mask_visits(),
            mask_node_visit_charge: summary_masks(&summary), review_prompt_tokens: counts.prompts,
            judge_head_count: counts.heads, rewound_positions: counts.rewound, summary, input_encoding,
            semantic: SemanticSummaryDocumentReceipt {
                schema_version: 1, algorithm: SOURCE_SEMANTIC_VERSION, claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION,
                evidence_scope: SEMANTIC_SUMMARY_DOCUMENT_SCOPE, judge_algorithm: INT8_FAITHFULNESS_MAP_EXECUTION,
                calibration: SOURCE_SEMANTIC_CALIBRATION, same_model_correlated: true, single_context_equivalence: false,
                policy_digest: self.expected.policy_digest, policy: self.options.judge_policy,
                evidence_layout: SourceSemanticEvidenceLayout::Document { span: self.source.expected.source_span() },
                attempted_statements: counts.attempted, decided_statements: counts.decided,
                abstained_statements: counts.attempted - counts.decided,
                not_checked_statements: rows.len() - counts.attempted, statements: rows,
            },
            request_binding: self.expected.request_binding, result_binding: [0; 32],
        };
        result.result_binding = result_binding(&result, self.max_result_bytes(), control)?;
        self.expected.verify_completed_with_control(&result, control)?;
        Ok(result)
    }
}

pub(crate) fn check_configuration(factory: &Int8SummaryDocumentBatchPlanner, judge: &JudgePlanner,
    judge_identity: &ExecutionIdentity, planning: JudgeLimits, options: &Int8SourceSemanticOptions,
    review: Int8FaithfulnessMapLimits) -> Result<(), Int8SemanticSummaryDocumentError> {
    factory.config.validate()?; options.validate()?; review.validate(options.judge_budget)?;
    factory.encoding_workspace_bytes()?;
    let config = factory.config();
    let final_bullets = if config.synthesis.is_none() { config.aggregation.max_bullets } else { config.synthesis_options.max_bullets };
    let head = planning.per_head;
    if final_bullets > options.limits.max_statements
        || config.mapping.chunks.max_input_bytes > options.limits.max_source_bytes
        || config.max_result_bytes() > options.limits.max_output_bytes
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
        return Err(Int8SemanticSummaryDocumentError::Contract);
    }
    crate::tasks::source_planning::quantized::semantic::same_model(factory.execution_identity(), judge_identity)?;
    judge_identity.validate().map_err(|_| Int8SemanticSummaryDocumentError::Contract)?;
    Ok(())
}

/// The composition reuses the native document planner without its resident
/// BatchProcessor ledger. Reassert every one-document declaration here: no
/// larger semantic ceiling grants the generation stage extra authority.
fn check_source_authority(config: &Int8SummaryDocumentBatchConfig, expected: Expected)
    -> Result<(), Int8SemanticSummaryDocumentError> {
    config.validate()?;
    if !fits(expected.work, config.mapping.max_model_work)
        || !fits(expected.work, config.max_model_work)
        || expected.masks > config.mapping.max_mask_visits || expected.masks > config.max_mask_visits
        || !verification_fits(config.source_verification_reservation()?, config.max_verification)
        || !verification_fits(config.synthesis_verification_reservation(), config.max_synthesis_verification)
        || config.summary_scan_reservation() > config.max_summary_scan_steps {
        return Err(Int8SemanticSummaryDocumentError::WorkBudget);
    }
    Ok(())
}

struct Statement {
    target: SourceSemanticTarget, claim: Option<String>, not_checked: Option<SourceSemanticNoCheck>,
}
fn prepare_statements<C: DecodeStepControl>(summary: &Int8SummaryDocumentRun,
    expected: &Int8SemanticSummaryDocumentPreflight, control: &mut C)
    -> Result<Vec<Statement>, Int8SemanticSummaryDocumentError> {
    expected.source.verify_completed_with_control(summary, control)?;
    let count = bullet_count(summary);
    if count > expected.limits.max_statements { return Err(Int8SemanticSummaryDocumentError::ClaimBudget); }
    let mut statements = vector(count.max(1))?;
    let mut total = 0_usize;
    for index in 0..count {
        poll_summary(control)?;
        let text = bullet_text(summary, index).ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
        total = total.checked_add(text.len()).ok_or(Int8SemanticSummaryDocumentError::ClaimBudget)?;
        if text.trim().is_empty() || text.len() > expected.limits.max_claim_bytes
            || total > expected.limits.max_total_claim_bytes {
            return Err(Int8SemanticSummaryDocumentError::ClaimBudget);
        }
        statements.push(Statement { target: SourceSemanticTarget::SummaryBullet { index },
            claim: Some(copy(text)?), not_checked: None });
    }
    if statements.is_empty() {
        statements.push(Statement { target: SourceSemanticTarget::EmptySummary,
            claim: None, not_checked: Some(SourceSemanticNoCheck::EmptySummary) });
    }
    poll_summary(control)?;
    Ok(statements)
}
fn bullet_count(summary: &Int8SummaryDocumentRun) -> usize {
    match summary { Int8SummaryDocumentRun::Aggregated(run) => run.summary.bullets.len(),
        Int8SummaryDocumentRun::Synthesized(run) => run.bullets.len(),
        Int8SummaryDocumentRun::Hierarchical(run) => run.bullets().len() }
}
fn bullet_text(summary: &Int8SummaryDocumentRun, index: usize) -> Option<&str> {
    match summary { Int8SummaryDocumentRun::Aggregated(run) => run.summary.bullets.get(index).map(|row| row.text.as_str()),
        Int8SummaryDocumentRun::Synthesized(run) => run.bullets.get(index).map(|row| row.text.as_str()),
        Int8SummaryDocumentRun::Hierarchical(run) => run.bullets().get(index).map(|row| row.text.as_str()) }
}
fn summary_work(summary: &Int8SummaryDocumentRun) -> Int8Work {
    match summary { Int8SummaryDocumentRun::Aggregated(run) => run.model_work,
        Int8SummaryDocumentRun::Synthesized(run) => run.model_work,
        Int8SummaryDocumentRun::Hierarchical(run) => run.model_work }
}
fn summary_masks(summary: &Int8SummaryDocumentRun) -> u64 {
    match summary { Int8SummaryDocumentRun::Aggregated(run) => run.mask_node_visit_charge,
        Int8SummaryDocumentRun::Synthesized(run) => run.mask_node_visit_charge,
        Int8SummaryDocumentRun::Hierarchical(run) => run.mask_node_visit_charge }
}
struct PreparedReviews<'a> {
    maps: Vec<PreparedInt8FaithfulnessMap<'a>>, work: Int8Work, prompt_tokens: usize,
}
impl PreparedReviews<'_> {
    fn preflight<C: DecodeStepControl>(&self, engine: &StrictInt8Engine<'_>, kv: u64, control: &mut C)
        -> Result<(), Int8SemanticSummaryDocumentError> {
        for plan in &self.maps {
            poll_summary(control)?;
            plan.preflight_with_control(&plan.identities()?, engine, Int8ScoringBudget {
                native: Int8RunBudget::exact(plan.planned_work()), max_kv_bytes: kv,
            }, control)?;
        }
        poll_summary(control)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Int8SemanticSummaryDocumentEncoding {
    pub scope: &'static str,
    pub policy: UntrustedEncoding,
    pub limits: SafeBpeWorkLimits,
    pub generation_work: SafeBpeWork,
    pub review_work: SafeBpeWork,
    pub work: SafeBpeWork,
}
#[derive(Serialize)]
pub struct SemanticSummaryDocumentStatement {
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
pub struct SemanticSummaryDocumentReceipt {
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
    pub statements: Vec<SemanticSummaryDocumentStatement>,
}
#[derive(Serialize)]
pub struct Int8SemanticSummaryDocumentRun {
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
    /// Unchanged genuine aggregate, native synthesis or every hierarchy pass.
    pub summary: Int8SummaryDocumentRun,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding: Option<Int8SemanticSummaryDocumentEncoding>,
    pub semantic: SemanticSummaryDocumentReceipt,
    #[serde(skip)]
    request_binding: [u8; 32],
    #[serde(skip)]
    result_binding: [u8; 32],
}

/// Opaque original-source completion authority. Private fingerprints are never
/// serialized or exposed by Debug. A wire summary cannot fabricate this seal.
#[derive(Clone, Eq, PartialEq)]
pub struct Int8SemanticSummaryDocumentPreflight {
    source: Expected,
    request_binding: [u8; 32],
    policy_digest: Sha256Digest,
    encoding: UntrustedEncoding,
    encoding_limits: Option<SafeBpeWorkLimits>,
    initial_encoding_work: SafeBpeWork,
    limits: SourceSemanticLimits,
    max_model_work: Int8Work,
    judge_policy: FaithfulnessPolicy,
}
impl fmt::Debug for Int8SemanticSummaryDocumentPreflight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8SemanticSummaryDocumentPreflight")
            .field("source_span", &self.source.source_span()).field("chunk_count", &self.source.chunk_count())
            .field("source_reserved_work", &self.source.work).field("max_model_work", &self.max_model_work)
            .finish_non_exhaustive()
    }
}
impl Int8SemanticSummaryDocumentPreflight {
    pub fn source_span(&self) -> VerifiedSourceSpan { self.source.source_span() }
    pub fn chunk_count(&self) -> usize { self.source.chunk_count() }
    pub fn source_reserved_work(&self) -> Int8Work { self.source.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.source.masks }
    pub fn verify_completed_with_control<C: DecodeStepControl>(&self, run: &Int8SemanticSummaryDocumentRun,
        control: &mut C) -> Result<(), Int8SemanticSummaryDocumentError> {
        poll_summary(control)?;
        if run.request_binding != self.request_binding
            || run.result_binding != result_binding(run, self.limits.max_output_bytes, control)? {
            return Err(Int8SemanticSummaryDocumentError::Accounting);
        }
        let expected_statements = prepare_statements(&run.summary, self, control)?;
        if expected_statements.len() != run.semantic.statements.len() {
            return Err(Int8SemanticSummaryDocumentError::Accounting);
        }
        let mut counts = ReviewCounts::default();
        let mut review_work = SafeBpeWork::default();
        for (field, statement) in run.semantic.statements.iter().zip(expected_statements) {
            poll_summary(control)?;
            if field.target != statement.target || field.claim != statement.claim || field.not_checked != statement.not_checked {
                return Err(Int8SemanticSummaryDocumentError::Accounting);
            }
            match (&field.review, field.expected, &field.claim) {
                (Some(review), Some(expected), Some(_)) => {
                    expected.verify_completed_with_control(review, control)?;
                    if expected.source_span() != self.source.source_span() || field.prompt_tokens == 0
                        || field.status != review_status(review) || field.not_checked.is_some() {
                        return Err(Int8SemanticSummaryDocumentError::Accounting);
                    }
                    counts.add(review, expected, field.prompt_tokens, field.status, control)?;
                    review_work = review_work.checked_add(review.input_encoding.as_ref().map(|row| row.work).unwrap_or_default())
                        .ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
                }
                (None, None, None) => {
                    if field.status != SourceSemanticStatus::NotChecked
                        || field.not_checked != Some(SourceSemanticNoCheck::EmptySummary) || field.prompt_tokens != 0 {
                        return Err(Int8SemanticSummaryDocumentError::Accounting);
                    }
                }
                _ => return Err(Int8SemanticSummaryDocumentError::Accounting),
            }
        }
        let generation_encoding = run.input_encoding.as_ref().map(|row| row.generation_work).unwrap_or_default();
        if !encoding_at_least(generation_encoding, self.initial_encoding_work)
            || encoding_receipt(&self.encoding, self.encoding_limits, generation_encoding, review_work)? != run.input_encoding {
            return Err(Int8SemanticSummaryDocumentError::Accounting);
        }
        let semantic = &run.semantic;
        let reserved = reserve_combined(self.source.work, counts.work, self.max_model_work)?;
        let actual = add(summary_work(&run.summary), counts.work)?;
        if run.schema_version != 1 || run.execution != INT8_SEMANTIC_SUMMARY_DOCUMENT_EXECUTION
            || run.numerics_profile != STRICT_INT8_PROFILE
            || run.source_reserved_work != self.source.work || run.semantic_model_work != counts.work
            || run.reserved_model_work != reserved || run.model_work != actual || !fits(actual, reserved)
            || run.reserved_mask_node_visits != self.source.masks
            || run.mask_node_visit_charge != summary_masks(&run.summary)
            || run.mask_node_visit_charge > self.source.masks
            || run.review_prompt_tokens != counts.prompts || counts.prompts > self.limits.max_total_prompt_tokens
            || counts.work.projected_logits > self.limits.max_total_projected_logits
            || run.judge_head_count != counts.heads || run.rewound_positions != counts.rewound
            || semantic.schema_version != 1 || semantic.algorithm != SOURCE_SEMANTIC_VERSION
            || semantic.claim_rendering != SOURCE_SEMANTIC_CLAIM_VERSION
            || semantic.evidence_scope != SEMANTIC_SUMMARY_DOCUMENT_SCOPE
            || semantic.judge_algorithm != INT8_FAITHFULNESS_MAP_EXECUTION
            || semantic.calibration != SOURCE_SEMANTIC_CALIBRATION
            || !semantic.same_model_correlated || semantic.single_context_equivalence
            || semantic.policy_digest != self.policy_digest || semantic.policy != self.judge_policy
            || semantic.evidence_layout != (SourceSemanticEvidenceLayout::Document { span: self.source.source_span() })
            || semantic.attempted_statements != counts.attempted || semantic.decided_statements != counts.decided
            || semantic.abstained_statements != counts.attempted - counts.decided
            || semantic.not_checked_statements != semantic.statements.len() - counts.attempted {
            return Err(Int8SemanticSummaryDocumentError::Accounting);
        }
        poll_summary(control)
    }
}
#[derive(Default)]
pub(crate) struct ReviewCounts {
    pub(crate) attempted: usize, pub(crate) decided: usize, pub(crate) work: Int8Work,
    pub(crate) prompts: usize, pub(crate) heads: usize, pub(crate) rewound: u64,
}
impl ReviewCounts {
    pub(crate) fn add<C: DecodeStepControl>(&mut self, run: &Int8FaithfulnessMapRun, expected: Int8FaithfulnessMapPreflight,
        prompts: usize, status: SourceSemanticStatus, control: &mut C)
        -> Result<(), Int8SemanticSummaryDocumentError> {
        expected.verify_completed_with_control(run, control)?;
        self.attempted = self.attempted.checked_add(1).ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
        self.decided += usize::from(status != SourceSemanticStatus::JudgeAbstained);
        self.work = add(self.work, run.model_work)?;
        self.prompts = self.prompts.checked_add(prompts).ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
        self.heads = self.heads.checked_add(expected.head_count()).ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
        for chunk in &run.chunks {
            poll_summary(control)?;
            self.rewound = self.rewound.checked_add(chunk.run.rewound_positions)
                .ok_or(Int8SemanticSummaryDocumentError::Accounting)?;
        }
        Ok(())
    }
}
pub(crate) fn review_status(run: &Int8FaithfulnessMapRun) -> SourceSemanticStatus {
    match run.aggregate.relation {
        Some(FaithfulnessRelation::Entailed) => SourceSemanticStatus::Entailed,
        Some(FaithfulnessRelation::Contradicted) => SourceSemanticStatus::Contradicted,
        Some(FaithfulnessRelation::Unsupported) => SourceSemanticStatus::Unsupported,
        None => SourceSemanticStatus::JudgeAbstained,
    }
}
pub(crate) fn encoding_at_least(a: SafeBpeWork, b: SafeBpeWork) -> bool {
    a.input_bytes() >= b.input_bytes() && a.output_tokens() >= b.output_tokens()
        && a.pair_checks() >= b.pair_checks() && a.pair_bytes() >= b.pair_bytes()
}
pub(crate) fn check_encoding_work(policy: &UntrustedEncoding, limits: Option<SafeBpeWorkLimits>, work: SafeBpeWork)
    -> Result<(), Int8SemanticSummaryDocumentError> {
    match (policy, limits) {
        (UntrustedEncoding::ByteFallback, None) if work == SafeBpeWork::default() => Ok(()),
        (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
            call.validate().map_err(|_| Int8SemanticSummaryDocumentError::Contract)?;
            total.validate().map_err(|_| Int8SemanticSummaryDocumentError::Contract)?;
            if work.input_bytes() as u64 > total.max_input_bytes || work.output_tokens() as u64 > total.max_output_tokens
                || work.pair_checks() > total.max_pair_checks || work.pair_bytes() > total.max_pair_bytes {
                return Err(Int8SemanticSummaryDocumentError::WorkBudget);
            }
            Ok(())
        }
        _ => Err(Int8SemanticSummaryDocumentError::Contract),
    }
}
fn encoding_receipt(policy: &UntrustedEncoding, limits: Option<SafeBpeWorkLimits>,
    generation_work: SafeBpeWork, review_work: SafeBpeWork)
    -> Result<Option<Int8SemanticSummaryDocumentEncoding>, Int8SemanticSummaryDocumentError> {
    let work = generation_work.checked_add(review_work).ok_or(Int8SemanticSummaryDocumentError::WorkBudget)?;
    check_encoding_work(policy, limits, work)?;
    Ok(limits.map(|limits| Int8SemanticSummaryDocumentEncoding {
        scope: ENCODING_SCOPE, policy: policy.clone(), limits, generation_work, review_work, work,
    }))
}
pub(crate) fn add(a: Int8Work, b: Int8Work) -> Result<Int8Work, Int8SemanticSummaryDocumentError> {
    a.checked_add(b).map_err(|_| Int8SemanticSummaryDocumentError::WorkBudget)
}
pub(crate) fn reserve_combined(source: Int8Work, review: Int8Work, cap: Int8Work)
    -> Result<Int8Work, Int8SemanticSummaryDocumentError> {
    let total = add(source, review)?;
    if !fits(total, cap) { return Err(Int8SemanticSummaryDocumentError::WorkBudget); }
    Ok(total)
}
pub(crate) fn vector<T>(size: usize) -> Result<Vec<T>, Int8SemanticSummaryDocumentError> {
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(|_| Int8SemanticSummaryDocumentError::Allocation)?;
    Ok(out)
}
pub(crate) fn copy(text: &str) -> Result<String, Int8SemanticSummaryDocumentError> {
    let mut out = String::new();
    out.try_reserve_exact(text.len()).map_err(|_| Int8SemanticSummaryDocumentError::Allocation)?;
    out.push_str(text); Ok(out)
}
fn policy_binding<C: DecodeStepControl>(judge: &JudgePlanner, identity: &ExecutionIdentity,
    planning: JudgeLimits, options: &Int8SourceSemanticOptions, mapping: Int8FaithfulnessMapLimits,
    control: &mut C) -> Result<Sha256Digest, Int8SemanticSummaryDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-summary-document-policy-v1", u64::MAX, control);
    // Bind the complete numerical identity; omit private source and prompt bytes.
    hash.value(&(INT8_SEMANTIC_SUMMARY_DOCUMENT_EXECUTION, SEMANTIC_SUMMARY_DOCUMENT_SCOPE,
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
fn request_binding<C: DecodeStepControl>(source: &PreparedInt8SummaryDocument,
    policy: Sha256Digest, control: &mut C) -> Result<[u8; 32], Int8SemanticSummaryDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-summary-document-request-v1", u64::MAX, control);
    hash.value(&(source.source.as_str(), &source.identities, policy, source.planned_work(),
        source.reserved_mask_visits(), source.operation.map_document_encoding_limits()))?;
    hash.checkpoint()?; Ok(hash.finish())
}
fn result_binding<C: DecodeStepControl>(run: &Int8SemanticSummaryDocumentRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8SemanticSummaryDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-summary-document-result-v1", cap, control);
    hash.seal(&run.request_binding);
    for statement in &run.semantic.statements {
        hash.checkpoint()?;
        if let Some(review) = &statement.review {
            let (request, result) = review.completion_binding(); hash.seal(&request); hash.seal(&result);
        }
    }
    hash.value(run)?; hash.checkpoint()?; Ok(hash.finish())
}
fn poll_summary(control: &mut impl DecodeStepControl) -> Result<(), Int8SemanticSummaryDocumentError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(Int8SemanticSummaryDocumentError::Cancelled(cause)), None => Ok(()),
    }
}
fn terminal<T>(result: Result<T, Int8SemanticSummaryDocumentError>, control: &mut impl DecodeStepControl)
    -> Result<T, Int8SemanticSummaryDocumentError> {
    if result.as_ref().err().and_then(Int8SemanticSummaryDocumentError::cancellation).is_some() { return result; }
    poll_summary(control)?; result
}
pub(crate) struct ControlledDigest<'a, C> {
    hash: Sha256, remaining: u64, until_checkpoint: usize, control: &'a mut C,
    exceeded: bool, cancelled: Option<DecodeCancellationKind>,
}
impl<'a, C: DecodeStepControl> ControlledDigest<'a, C> {
    pub(crate) fn new(domain: &[u8], cap: u64, control: &'a mut C) -> Self {
        let mut hash = Sha256::new(); hash.update(domain); hash.update([0]);
        Self { hash, remaining: cap, until_checkpoint: 0, control, exceeded: false, cancelled: None }
    }
    pub(crate) fn seal(&mut self, bytes: &[u8; 32]) { self.hash.update(bytes); self.hash.update([0]); }
    pub(crate) fn checkpoint(&mut self) -> Result<(), Int8SemanticSummaryDocumentError> {
        if self.cancelled.is_none() { self.cancelled = self.control.prefill_checkpoint(0); }
        if let Some(cause) = self.cancelled { return Err(Int8SemanticSummaryDocumentError::Cancelled(cause)); }
        self.until_checkpoint = 64 * 1024; Ok(())
    }
    pub(crate) fn value(&mut self, value: &(impl Serialize + ?Sized)) -> Result<(), Int8SemanticSummaryDocumentError> {
        if serde_json::to_writer(&mut *self, value).is_err() {
            if let Some(cause) = self.cancelled { return Err(Int8SemanticSummaryDocumentError::Cancelled(cause)); }
            return Err(if self.exceeded { Int8SemanticSummaryDocumentError::OutputBudget }
                else { Int8SemanticSummaryDocumentError::Serialization });
        }
        self.hash.update([0]); Ok(())
    }
    pub(crate) fn finish(self) -> [u8; 32] { self.hash.finalize().into() }
}
impl<C: DecodeStepControl> std::io::Write for ControlledDigest<'_, C> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let mut offset = 0;
        while offset < bytes.len() {
            if self.until_checkpoint == 0 {
                self.checkpoint().map_err(|_| std::io::Error::other("INT8 semantic summary binding cancelled"))?;
            }
            let count = self.until_checkpoint.min(bytes.len() - offset);
            let Some(remaining) = self.remaining.checked_sub(count as u64) else {
                self.exceeded = true;
                return Err(std::io::Error::other("INT8 semantic summary binding limit"));
            };
            self.remaining = remaining; self.hash.update(&bytes[offset..offset + count]);
            self.until_checkpoint -= count; offset += count;
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

#[cfg(test)] pub(crate) mod tests;

