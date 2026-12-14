//! Complete original-source summaries and synthesized answers with correlated
//! full-source review. Every generation receipt stays unchanged. Native plans
//! and private request/completion seals, never caller-supplied JSON, authorize
//! the complete result. One retained owner spans preparation and physical drain.
use super::*;
use std::{error::Error, sync::{Mutex, atomic::{AtomicBool, Ordering}}};
use sha2::{Digest, Sha256};
use crate::{
    native_engine::{decode::DecodeCancellationKind,
        strict_int4::{Int4RunBudget, scoring::Int4ScoringBudget, STRICT_INT4_PROFILE}},
    tasks::{judge::{FaithfulnessPolicy, FaithfulnessRelation, JudgeLimits, JudgeRequest,
            grouped_int4::{Int4JudgePlanner, faithfulness_map::{Int4FaithfulnessMapError,
                Int4FaithfulnessMapLimits, Int4FaithfulnessMapPreflight, Int4FaithfulnessMapRun,
                PreparedInt4FaithfulnessMap, INT4_FAITHFULNESS_MAP_EXECUTION}}},
        source_planning::grouped_int4::{semantic::{Int4SourceSemanticError, Int4SourceSemanticOptions,
            SourceSemanticEvidenceLayout, SourceSemanticLimits, SourceSemanticNoCheck,
            SourceSemanticStatus, SourceSemanticTarget, SOURCE_SEMANTIC_VERSION,
            SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_CALIBRATION, same_model},
            long::question::synthesis::{SynthesisStatus, hierarchy::QuestionHierarchyStatus}}},
    tokenizer::untrusted::SafeBpeWork,
    validation::grounded_fields::VerifiedSourceSpan,
};

pub mod corpus;

pub const INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION: &str =
    "grouped-int4-complete-source-generation-and-full-source-review-v1";
pub const SEMANTIC_SOURCE_DOCUMENT_SCOPE: &str =
    "complete-original-source-independent-chunks-not-citation-only-or-single-context-equivalent-v1";
const ENCODING_SCOPE: &str =
    "one-original-document-prepare-reconstruct-synthesis-hierarchy-and-all-statement-reviews-v1";

pub enum Int4SemanticSourceDocumentError {
    Contract, Accounting, WorkBudget, ClaimBudget, Allocation, OutputBudget, Serialization, AlreadyExecuted,
    Cancelled(DecodeCancellationKind),
    Source(BatchFault), Semantic(Int4SourceSemanticError), Judge(Int4FaithfulnessMapError),
}
impl fmt::Display for Int4SemanticSourceDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "INT4 semantic document configuration refused",
            Self::Accounting => "INT4 semantic document original completion differs",
            Self::WorkBudget => "INT4 semantic document complete work allowance exceeded",
            Self::ClaimBudget => "INT4 semantic document complete claim allowance exceeded",
            Self::Allocation => "INT4 semantic document allocation refused",
            Self::OutputBudget => "INT4 semantic document complete output exceeds its limit",
            Self::Serialization => "INT4 semantic document binding serialization refused",
            Self::AlreadyExecuted => "INT4 semantic document was already attempted",
            Self::Cancelled(_) => "INT4 semantic document cancelled",
            Self::Source(_) => "INT4 semantic document generation or preparation failed",
            Self::Semantic(_) => "INT4 semantic document review policy refused",
            Self::Judge(_) => "INT4 semantic document complete-source review failed",
        })
    }
}
impl fmt::Debug for Int4SemanticSourceDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int4SemanticSourceDocumentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> { match self {
        Self::Source(error) => Some(error), Self::Semantic(error) => Some(error), Self::Judge(error) => Some(error),
        _ => None,
    } }
}
impl From<BatchFault> for Int4SemanticSourceDocumentError {
    fn from(error: BatchFault) -> Self { Self::Source(error) }
}
impl From<BatchItemFailure> for Int4SemanticSourceDocumentError {
    fn from(error: BatchItemFailure) -> Self { Self::Source(error.fault) }
}
impl From<Int4SourceSemanticError> for Int4SemanticSourceDocumentError {
    fn from(error: Int4SourceSemanticError) -> Self { Self::Semantic(error) }
}
impl From<Int4FaithfulnessMapError> for Int4SemanticSourceDocumentError {
    fn from(error: Int4FaithfulnessMapError) -> Self { Self::Judge(error) }
}
impl Int4SemanticSourceDocumentError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> { match self {
        Self::Cancelled(cause) => Some(*cause), Self::Source(error) => error.cancellation,
        Self::Semantic(error) => error.cancellation(), Self::Judge(error) => error.cancellation(), _ => None,
    } }
}

/// No borrowed private input escapes this owner. Both the actual source
/// allocation and the factory's private question survive a borrowed execution.
pub struct PreparedInt4SemanticSourceDocument {
    factory: Arc<Int4SourceDocumentBatchPlanner>,
    source: PreparedInt4SourceDocumentBatch,
    judge: Arc<Int4JudgePlanner>,
    options: Int4SourceSemanticOptions,
    review: Int4FaithfulnessMapLimits,
    expected: Int4SemanticSourceDocumentPreflight,
    attempted: AtomicBool,
    review_encoding_work: Mutex<SafeBpeWork>,
}
impl PreparedInt4SemanticSourceDocument {
    pub fn new<C: DecodeStepControl>(factory: Arc<Int4SourceDocumentBatchPlanner>, source: String,
        judge: Arc<Int4JudgePlanner>, options: Int4SourceSemanticOptions,
        review: Int4FaithfulnessMapLimits, control: &mut C)
        -> Result<Self, Int4SemanticSourceDocumentError> {
        let result = (|| {
            poll_document(control)?;
            check_factory(&factory, &judge, &options, review)?;
            if source.is_empty() || source.len() > options.limits.max_source_bytes {
                return Err(Int4SemanticSourceDocumentError::Contract);
            }
            let prepared = factory.prepare_with_control(BatchDocument {
                id: String::new(), text: source, task_args: None }, control)?;
            check_source_authority(&factory, &prepared)?;
            reserve_combined(prepared.planned_work(), Int4Work::default(), options.max_model_work)?;
            let initial_encoding_work = prepared.map_document_encoding_work()?.unwrap_or_default();
            check_encoding_work(factory.document_encoding(), factory.map_document_encoding_limits(), initial_encoding_work)?;
            let policy_digest = policy_binding(&judge, &options, review, control)?;
            let request_binding = request_binding(&factory, &prepared, policy_digest, control)?;
            let span = source_span(prepared.expected())?;
            let expected = Int4SemanticSourceDocumentPreflight {
                factory: Arc::clone(&factory), source: prepared.expected(), span,
                source_work: prepared.planned_work(), masks: prepared.reserved_mask_visits(),
                request_binding, policy_digest, encoding: factory.document_encoding().clone(),
                encoding_limits: factory.map_document_encoding_limits(), initial_encoding_work,
                limits: options.limits, max_model_work: options.max_model_work, judge_policy: options.judge_policy,
            };
            poll_document(control)?;
            Ok(Self { factory, source: prepared, judge, options, review, expected,
                attempted: AtomicBool::new(false), review_encoding_work: Mutex::new(SafeBpeWork::default()) })
        })();
        terminal(result, control)
    }
    pub fn factory(&self) -> &Int4SourceDocumentBatchPlanner { &self.factory }
    pub fn execution_identities(&self) -> &[ExecutionIdentity] { self.source.execution_identities() }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { self.judge.execution_identity() }
    pub fn group_width(&self) -> usize { self.factory.group_width() }
    pub fn options(&self) -> &Int4SourceSemanticOptions { &self.options }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge.semantic_configuration().1 }
    pub fn judge_mapping_limits(&self) -> Int4FaithfulnessMapLimits { self.review }
    pub fn source_bytes(&self) -> usize { self.source.original_source().len() }
    pub fn source_capacity_bytes(&self) -> usize { self.source.source_capacity_bytes() }
    pub fn question_bytes(&self) -> usize { question(self.factory.task()).map_or(0, str::len) }
    pub fn source_reserved_work(&self) -> Int4Work { self.source.planned_work() }
    pub fn reserved_mask_visits(&self) -> u64 { self.source.reserved_mask_visits() }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn input_encoding(&self) -> &UntrustedEncoding { self.factory.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.factory.map_document_encoding_limits() }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, Int4SemanticSourceDocumentError> {
        self.factory.encoding_workspace_bytes().map_err(Into::into)
    }
    pub fn input_encoding_work(&self) -> Result<Option<SafeBpeWork>, Int4SemanticSourceDocumentError> {
        let generation = self.source.map_document_encoding_work()?;
        let review = *self.review_encoding_work.try_lock().map_err(|_| Int4SemanticSourceDocumentError::Accounting)?;
        let total = generation.unwrap_or_default().checked_add(review).ok_or(Int4SemanticSourceDocumentError::WorkBudget)?;
        check_encoding_work(self.input_encoding(), self.encoding_work_limits(), total)?;
        Ok(generation.map(|_| total))
    }
    pub fn preflight_metadata(&self) -> Int4SemanticSourceDocumentPreflight { self.expected.clone() }
    pub fn preflight_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &StrictInt4Engine<'_>, control: &mut C) -> Result<(), Int4SemanticSourceDocumentError> {
        poll_document(control)?;
        self.factory.owns(&self.source)?;
        check_source_authority(&self.factory, &self.source)?;
        if admitted != self.execution_identities() { return Err(Int4SemanticSourceDocumentError::Contract); }
        check_engine(self, engine)?;
        for identity in admitted.iter().chain(std::iter::once(self.judge_identity())) {
            poll_document(control)?;
            constrained_int4::check_model(identity, engine.model_identity())
                .map_err(|_| Int4SemanticSourceDocumentError::Contract)?;
        }
        self.input_encoding_work()?;
        poll_document(control)
    }
    pub fn execute_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt4Engine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int4SemanticSourceDocumentRun, Int4SemanticSourceDocumentError> {
        self.execute_retained_with_control(admitted, engine, vocabulary, control)
    }
    /// The host keeps this owner outside its CPU callback until physical join,
    /// including callback discard, refusal, cancellation and panic.
    pub(crate) fn execute_retained_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt4Engine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int4SemanticSourceDocumentRun, Int4SemanticSourceDocumentError> {
        let result = (|| {
            self.claim_attempt()?;
            self.preflight_with_control(admitted, engine, control)?;
            let mut config = self.factory.configuration(); config.planner = self.source.operation();
            let plan = config.plan(self.source.original_source(), control)?;
            plan.compare_receipt(self.source.expected(), DocumentWork {
                model: self.source_reserved_work(), mask_node_visits: self.reserved_mask_visits() },
                self.execution_identities(), control)?;
            plan.preflight(admitted, engine, control)?;
            let generation = plan.execute(admitted, config.planner, engine, vocabulary, control)?;
            self.source.expected().verify(&generation, self.factory.task())?;
            check_engine(self, engine)?;
            let statements = prepare_statements(&generation, &self.expected, control)?;
            let requests = self.review_requests(&statements, control)?;
            let reviews = self.prepare_reviews(&requests, control)?;
            reviews.preflight(engine, self.options.judge_budget.max_kv_bytes, control)?;
            let mut outputs = vector(reviews.maps.len())?;
            for plan in &reviews.maps {
                poll_document(control)?;
                let identities = plan.identities()?;
                let output = plan.execute_with_control(&identities, engine, Int4ScoringBudget {
                    native: Int4RunBudget::exact(plan.planned_work()),
                    max_kv_bytes: self.options.judge_budget.max_kv_bytes }, control)?;
                plan.preflight_metadata().verify_completed_with_control(&output, control)?;
                outputs.push(output);
            }
            check_engine(self, engine)?;
            self.finish(generation, statements, &reviews, outputs, control)
        })();
        terminal(result, control)
    }
    fn claim_attempt(&self) -> Result<(), Int4SemanticSourceDocumentError> {
        self.attempted.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ()).map_err(|_| Int4SemanticSourceDocumentError::AlreadyExecuted)
    }
    fn review_requests<C: DecodeStepControl>(&self, statements: &[Statement], control: &mut C)
        -> Result<Vec<JudgeRequest>, Int4SemanticSourceDocumentError> {
        let mut requests = vector(statements.iter().filter(|s| s.claim.is_some()).count())?;
        for statement in statements {
            poll_document(control)?;
            if let Some(claim) = &statement.claim {
                requests.push(JudgeRequest::Faithfulness { source: copy(self.source.original_source())?,
                    claim: copy(claim)?, policy: self.options.judge_policy, budget: self.options.judge_budget });
            }
        }
        Ok(requests)
    }
    fn prepare_reviews<'a, C: DecodeStepControl>(&self, requests: &'a [JudgeRequest], control: &mut C)
        -> Result<PreparedReviews<'a>, Int4SemanticSourceDocumentError> {
        let mut reviews = PreparedReviews { maps: vector(requests.len())? };
        let mut work = Int4Work::default(); let mut prompts = 0_usize;
        for request in requests {
            poll_document(control)?;
            let effective = match (self.input_encoding(), self.encoding_work_limits()) {
                (UntrustedEncoding::ByteFallback, None) => UntrustedEncoding::ByteFallback,
                (UntrustedEncoding::SafeBpeV1(call), Some(total)) => UntrustedEncoding::SafeBpeV1(
                    total.remaining_call(self.input_encoding_work()?.ok_or(Int4SemanticSourceDocumentError::Accounting)?,
                        *call).map_err(|_| Int4SemanticSourceDocumentError::WorkBudget)?),
                _ => return Err(Int4SemanticSourceDocumentError::Contract),
            };
            let mut delta = SafeBpeWork::default();
            let planned = self.judge.plan_faithfulness_document_with_encoding_budget(
                request, self.review, control, &effective, &mut delta);
            // Install actual deltas even on failed/cancelled planning, while
            // retaining the original typed cancellation as the terminal cause.
            let debit = self.debit_review(delta);
            let plan = match planned {
                Err(error) if error.cancellation().is_some() => return Err(error.into()),
                result => { debit?; result? }
            };
            if plan.group_width() != self.group_width() || plan.preflight_metadata().source_span() != self.expected.span {
                return Err(Int4SemanticSourceDocumentError::Accounting);
            }
            work = add(work, plan.planned_work())?;
            reserve_combined(self.source_reserved_work(), work, self.options.max_model_work)?;
            prompts = prompts.checked_add(plan.total_prompt_tokens()?).ok_or(Int4SemanticSourceDocumentError::WorkBudget)?;
            if prompts > self.options.limits.max_total_prompt_tokens
                || work.projected_logits > self.options.limits.max_total_projected_logits {
                return Err(Int4SemanticSourceDocumentError::WorkBudget);
            }
            reviews.maps.push(plan);
        }
        poll_document(control)?;
        Ok(reviews)
    }
    fn debit_review(&self, delta: SafeBpeWork) -> Result<(), Int4SemanticSourceDocumentError> {
        let mut review = self.review_encoding_work.try_lock().map_err(|_| Int4SemanticSourceDocumentError::Accounting)?;
        *review = review.checked_add(delta).ok_or(Int4SemanticSourceDocumentError::WorkBudget)?;
        let generation = self.source.map_document_encoding_work()?.unwrap_or_default();
        let total = generation.checked_add(*review).ok_or(Int4SemanticSourceDocumentError::WorkBudget)?;
        check_encoding_work(self.input_encoding(), self.encoding_work_limits(), total)
    }
    fn finish<C: DecodeStepControl>(&self, generation: Int4SourceDocumentRun, statements: Vec<Statement>,
        reviews: &PreparedReviews<'_>, outputs: Vec<Int4FaithfulnessMapRun>, control: &mut C)
        -> Result<Int4SemanticSourceDocumentRun, Int4SemanticSourceDocumentError> {
        poll_document(control)?;
        if outputs.len() != reviews.maps.len()
            || statements.iter().filter(|s| s.claim.is_some()).count() != outputs.len() {
            return Err(Int4SemanticSourceDocumentError::Accounting);
        }
        let mut pairs = reviews.maps.iter().zip(outputs);
        let mut rows = vector(statements.len())?; let mut counts = ReviewCounts::default();
        for statement in statements {
            poll_document(control)?;
            let (review, expected, prompts, status) = if statement.claim.is_some() {
                let (plan, output) = pairs.next().ok_or(Int4SemanticSourceDocumentError::Accounting)?;
                let expected = plan.preflight_metadata(); let prompts = plan.total_prompt_tokens()?;
                let status = review_status(&output);
                counts.add(&output, expected, prompts, status, control)?;
                (Some(output), Some(expected), prompts, status)
            } else { (None, None, 0, SourceSemanticStatus::NotChecked) };
            rows.push(SemanticSourceDocumentStatement { target: statement.target, claim: statement.claim,
                status, not_checked: statement.not_checked, prompt_tokens: prompts, review, expected });
        }
        let (source_work, source_masks) = generation_work(&generation)?;
        let generation_encoding = self.source.map_document_encoding_work()?.unwrap_or_default();
        let review_encoding = *self.review_encoding_work.try_lock().map_err(|_| Int4SemanticSourceDocumentError::Accounting)?;
        let mut run = Int4SemanticSourceDocumentRun {
            schema_version: 1, execution: INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION,
            numerics_profile: STRICT_INT4_PROFILE, group_width: self.group_width(),
            source_reserved_work: self.source_reserved_work(), semantic_model_work: counts.work,
            reserved_model_work: reserve_combined(self.source_reserved_work(), counts.work, self.options.max_model_work)?,
            model_work: add(source_work, counts.work)?, reserved_mask_node_visits: self.reserved_mask_visits(),
            mask_node_visit_charge: source_masks, review_prompt_tokens: counts.prompts,
            judge_head_count: counts.heads, rewound_positions: counts.rewound, generation,
            input_encoding: encoding_receipt(self.input_encoding(), self.encoding_work_limits(),
                generation_encoding, review_encoding)?,
            semantic: SemanticSourceDocumentReceipt {
                schema_version: 1, algorithm: SOURCE_SEMANTIC_VERSION, claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION,
                evidence_scope: SEMANTIC_SOURCE_DOCUMENT_SCOPE, judge_algorithm: INT4_FAITHFULNESS_MAP_EXECUTION,
                calibration: SOURCE_SEMANTIC_CALIBRATION, same_model_correlated: true, single_context_equivalence: false,
                policy_digest: self.expected.policy_digest, policy: self.options.judge_policy,
                evidence_layout: SourceSemanticEvidenceLayout::Document { span: self.expected.span },
                attempted_statements: counts.attempted, decided_statements: counts.decided,
                abstained_statements: counts.attempted - counts.decided,
                not_checked_statements: rows.len() - counts.attempted, statements: rows,
            }, request_binding: self.expected.request_binding, result_binding: [0; 32],
        };
        run.result_binding = result_binding(&run, self.max_result_bytes(), control)?;
        self.expected.verify_completed_with_control(&run, control)?;
        poll_document(control)?;
        Ok(run)
    }
}

/// Complete declaration admission after bounded fixed options/question input
/// and before complete source or model IO. The actual immutable factory is
/// additionally checked for its model, schedule and owner.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_configuration(task: &Int4SourceDocumentTask, budget: TaskBudget,
    planning: SourcePlanningLimits, mapping: Int4SourceMapLimits, group_width: usize,
    options: &Int4SourceSemanticOptions, judge_limits: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>)
    -> Result<(), Int4SemanticSourceDocumentError> {
    validate_mapping(mapping, budget, planning)?;
    task.validate(planning, mapping)?;
    options.validate()?;
    review.validate(options.judge_budget)?;
    check_encoding_work(encoding, encoding_limits, SafeBpeWork::default())?;
    let statements = match task {
        Int4SourceDocumentTask::Summary { limits, .. } => limits.max_bullets,
        Int4SourceDocumentTask::SummarySynthesis(request)
            | Int4SourceDocumentTask::SummaryHierarchy { request, .. } => request.synthesis_options.max_bullets,
        Int4SourceDocumentTask::QuestionSynthesis(_) | Int4SourceDocumentTask::QuestionHierarchy { .. } => 1,
        _ => return Err(Int4SemanticSourceDocumentError::Contract),
    };
    check_policy_limits(statements, task.max_result_bytes(mapping), budget, planning,
        mapping, group_width, options, judge_limits, review, encoding, encoding_limits)?;
    if let Some(question) = question(task) {
        if question.trim().is_empty() || question.len() > options.limits.max_claim_bytes
            || question.len() > options.limits.max_total_claim_bytes {
            return Err(Int4SemanticSourceDocumentError::Contract);
        }
    }
    Ok(())
}
/// Shared declaration checks for fixed tasks and per-record question policies.
/// No placeholder private question is constructed to obtain admission.
#[allow(clippy::too_many_arguments)]
pub(in crate::batch::source::grouped_int4) fn check_policy_limits(statements: usize,
    result_bytes: u64, budget: TaskBudget, planning: SourcePlanningLimits,
    mapping: Int4SourceMapLimits, group_width: usize, options: &Int4SourceSemanticOptions,
    judge_limits: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>)
    -> Result<(), Int4SemanticSourceDocumentError> {
    validate_mapping(mapping, budget, planning)?;
    options.validate()?;
    review.validate(options.judge_budget)?;
    check_encoding_work(encoding, encoding_limits, SafeBpeWork::default())?;
    let h = judge_limits.per_head;
    let native = Int4MemoryRequirement::for_context(planning.max_context_tokens, group_width)
        .map_err(|_| Int4SemanticSourceDocumentError::Contract)?;
    if statements > options.limits.max_statements
        || mapping.chunks.max_input_bytes > options.limits.max_source_bytes
        || mapping.chunks.max_input_bytes.checked_add(options.limits.max_claim_bytes)
            .is_none_or(|bytes| bytes > review.chunks.max_input_bytes)
        || result_bytes > options.limits.max_output_bytes
        || review.max_result_bytes > options.limits.max_output_bytes
        || budget.max_kv_bytes != options.judge_budget.max_kv_bytes || native.kv_bytes != budget.max_kv_bytes
        || review.chunks.context_tokens != planning.max_context_tokens
        || !fits(mapping.max_model_work, options.max_model_work)
        || judge_limits.max_total_prompt_tokens == 0 || judge_limits.max_total_candidate_tokens == 0
        || judge_limits.max_total_projected_logits == 0 || judge_limits.max_output_bytes == 0
        || h.max_candidates < 3 || h.max_total_tokens == 0 || h.max_nodes == 0 || h.max_depth == 0
        || h.max_candidate_id_bytes == 0 || h.max_projected_logits == 0 {
        return Err(Int4SemanticSourceDocumentError::Contract);
    }
    Ok(())
}
fn check_factory(factory: &Int4SourceDocumentBatchPlanner, judge: &Int4JudgePlanner,
    options: &Int4SourceSemanticOptions, review: Int4FaithfulnessMapLimits)
    -> Result<(), Int4SemanticSourceDocumentError> {
    let (ceiling, limits) = judge.semantic_configuration();
    check_configuration(factory.task(), factory.task_budget(), factory.planning_limits(), factory.document_limits(),
        factory.group_width(), options, limits, review, factory.document_encoding(), factory.map_document_encoding_limits())?;
    validate_limits(factory.task(), factory.task_budget(), factory.planning_limits(),
        factory.document_limits(), factory.run_limits())?;
    factory.encoding_workspace_bytes()?;
    if factory.uses_native_cohorts() || factory.entity_reduction_limits().is_some()
        || judge.group_width() != factory.group_width() || ceiling != options.judge_budget
        || judge.document_encoding() != factory.document_encoding()
        || judge.execution_identity().task_spec != "judge-v1" {
        return Err(Int4SemanticSourceDocumentError::Contract);
    }
    same_model(factory.execution_identity(), judge.execution_identity())?;
    Ok(())
}
fn check_source_authority(factory: &Int4SourceDocumentBatchPlanner, prepared: &PreparedInt4SourceDocumentBatch)
    -> Result<(), Int4SemanticSourceDocumentError> {
    factory.owns(prepared)?;
    validate_limits(factory.task(), factory.task_budget(), factory.planning_limits(),
        factory.document_limits(), factory.run_limits())?;
    if factory.uses_native_cohorts()
        || !fits(prepared.planned_work(), factory.document_limits().max_model_work)
        || !fits(prepared.planned_work(), factory.run_limits().max_model_work)
        || prepared.reserved_mask_visits() > factory.document_limits().max_mask_visits
        || prepared.reserved_mask_visits() > factory.run_limits().max_mask_visits {
        return Err(Int4SemanticSourceDocumentError::WorkBudget);
    }
    Ok(())
}
fn check_engine(prepared: &PreparedInt4SemanticSourceDocument, engine: &StrictInt4Engine<'_>)
    -> Result<(), Int4SemanticSourceDocumentError> {
    if engine.profile() != STRICT_INT4_PROFILE || engine.model_identity().group_width() != prepared.group_width()
        || engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0)
        || engine.kv_cache().capacity_positions() != prepared.factory.planning_limits().max_context_tokens {
        return Err(Int4SemanticSourceDocumentError::Contract);
    }
    Ok(())
}
fn question(task: &Int4SourceDocumentTask) -> Option<&str> {
    match task {
        Int4SourceDocumentTask::QuestionSynthesis(request)
            | Int4SourceDocumentTask::QuestionHierarchy { request, .. } => Some(&request.question.question),
        _ => None,
    }
}
fn source_span(expected: planning::Expected) -> Result<VerifiedSourceSpan, Int4SemanticSourceDocumentError> {
    use planning::Expected;
    Ok(match expected {
        Expected::Summary(p) => p.source_span(),
        Expected::SummarySynthesis(p) => p.source_span(),
        Expected::SummaryHierarchy(p) => p.source_span(),
        Expected::QuestionSynthesis(p) => p.discovery().source_span(),
        Expected::QuestionHierarchy(p) => p.discovery().source_span(),
        _ => return Err(Int4SemanticSourceDocumentError::Contract),
    })
}
fn generation_work(run: &Int4SourceDocumentRun) -> Result<(Int4Work, u64), Int4SemanticSourceDocumentError> {
    Ok(match run {
        Int4SourceDocumentRun::Summary(run) => (run.model_work, run.mask_node_visit_charge),
        Int4SourceDocumentRun::SummarySynthesis(run) => (run.model_work, run.mask_node_visit_charge),
        Int4SourceDocumentRun::SummaryHierarchy(run) => (run.model_work, run.mask_node_visit_charge),
        Int4SourceDocumentRun::QuestionSynthesis(run) => (run.model_work, run.mask_node_visit_charge),
        Int4SourceDocumentRun::QuestionHierarchy(run) => (run.model_work, run.mask_node_visit_charge),
        _ => return Err(Int4SemanticSourceDocumentError::Accounting),
    })
}
struct Statement {
    target: SourceSemanticTarget, claim: Option<String>, not_checked: Option<SourceSemanticNoCheck>,
}
fn prepare_statements<C: DecodeStepControl>(generation: &Int4SourceDocumentRun,
    expected: &Int4SemanticSourceDocumentPreflight, control: &mut C)
    -> Result<Vec<Statement>, Int4SemanticSourceDocumentError> {
    poll_document(control)?;
    expected.source.verify(generation, expected.factory.task())?;
    let mut statements = vector(expected.limits.max_statements)?;
    let mut total = 0_usize;
    match generation {
        Int4SourceDocumentRun::Summary(run) => {
            for bullet in &run.summary.bullets { push_bullet(&mut statements, &mut total, &bullet.text, expected.limits, control)?; }
        }
        Int4SourceDocumentRun::SummarySynthesis(run) => {
            for bullet in &run.bullets { push_bullet(&mut statements, &mut total, &bullet.text, expected.limits, control)?; }
        }
        Int4SourceDocumentRun::SummaryHierarchy(run) => {
            for bullet in run.bullets() { push_bullet(&mut statements, &mut total, &bullet.text, expected.limits, control)?; }
        }
        Int4SourceDocumentRun::QuestionSynthesis(run) => {
            let text = match run.synthesis.status {
                SynthesisStatus::Answered => Some(run.synthesis.answer.as_deref().ok_or(Int4SemanticSourceDocumentError::Accounting)?),
                SynthesisStatus::NoEvidenceCollected | SynthesisStatus::Abstained => None,
            };
            push_answer(&mut statements, text, expected, control)?;
        }
        Int4SourceDocumentRun::QuestionHierarchy(run) => {
            let text = match run.status {
                QuestionHierarchyStatus::Answered => Some(run.answer()
                    .filter(|answer| answer.status == SynthesisStatus::Answered)
                    .and_then(|answer| answer.answer.as_deref()).ok_or(Int4SemanticSourceDocumentError::Accounting)?),
                QuestionHierarchyStatus::NoEvidenceCollected | QuestionHierarchyStatus::EvidenceExhausted
                    | QuestionHierarchyStatus::Abstained => None,
            };
            push_answer(&mut statements, text, expected, control)?;
        }
        _ => return Err(Int4SemanticSourceDocumentError::Accounting),
    }
    if statements.is_empty() {
        statements.push(Statement { target: SourceSemanticTarget::EmptySummary, claim: None,
            not_checked: Some(SourceSemanticNoCheck::EmptySummary) });
    }
    poll_document(control)?;
    Ok(statements)
}
fn push_bullet<C: DecodeStepControl>(rows: &mut Vec<Statement>, total: &mut usize, text: &str,
    limits: SourceSemanticLimits, control: &mut C) -> Result<(), Int4SemanticSourceDocumentError> {
    poll_document(control)?;
    *total = total.checked_add(text.len()).ok_or(Int4SemanticSourceDocumentError::ClaimBudget)?;
    if text.trim().is_empty() || text.len() > limits.max_claim_bytes || *total > limits.max_total_claim_bytes
        || rows.len() >= limits.max_statements { return Err(Int4SemanticSourceDocumentError::ClaimBudget); }
    rows.try_reserve(1).map_err(|_| Int4SemanticSourceDocumentError::Allocation)?;
    rows.push(Statement { target: SourceSemanticTarget::SummaryBullet { index: rows.len() },
        claim: Some(copy(text)?), not_checked: None });
    Ok(())
}
fn push_answer<C: DecodeStepControl>(rows: &mut Vec<Statement>, answer: Option<&str>,
    expected: &Int4SemanticSourceDocumentPreflight, control: &mut C) -> Result<(), Int4SemanticSourceDocumentError> {
    let question = question(expected.factory.task()).ok_or(Int4SemanticSourceDocumentError::Accounting)?;
    let claim = match answer {
        Some(text) if !text.trim().is_empty() => Some(answer_claim(question, text,
            expected.limits.max_claim_bytes.min(expected.limits.max_total_claim_bytes), control)?),
        Some(_) => return Err(Int4SemanticSourceDocumentError::ClaimBudget), None => None,
    };
    rows.try_reserve(1).map_err(|_| Int4SemanticSourceDocumentError::Allocation)?;
    let not_checked = claim.is_none().then_some(SourceSemanticNoCheck::AnswerAbstained);
    rows.push(Statement { target: SourceSemanticTarget::Answer, claim, not_checked });
    Ok(())
}
fn answer_claim<C: DecodeStepControl>(question: &str, answer: &str, cap: usize, control: &mut C)
    -> Result<String, Int4SemanticSourceDocumentError> {
    #[derive(Serialize)] struct Claim<'a> { question: &'a str, answer: &'a str }
    const PREFIX: &str = "The proposed answer to this question is supported by the source: ";
    let body = Claim { question, answer };
    let body_cap = cap.checked_sub(PREFIX.len()).ok_or(Int4SemanticSourceDocumentError::ClaimBudget)?;
    let mut size = ControlledDigest::new(b"fnlp-int4-semantic-document-claim-size-v1", body_cap as u64, control);
    match size.value(&body) {
        Err(Int4SemanticSourceDocumentError::OutputBudget) => return Err(Int4SemanticSourceDocumentError::ClaimBudget),
        result => result?,
    }
    size.checkpoint()?; drop(size);
    let json = crate::canonjson::canonical_string(&body).map_err(|_| Int4SemanticSourceDocumentError::Serialization)?;
    let bytes = PREFIX.len().checked_add(json.len()).filter(|&n| n <= cap)
        .ok_or(Int4SemanticSourceDocumentError::ClaimBudget)?;
    let mut claim = String::new(); claim.try_reserve_exact(bytes).map_err(|_| Int4SemanticSourceDocumentError::Allocation)?;
    claim.push_str(PREFIX); claim.push_str(&json); poll_document(control)?;
    Ok(claim)
}
struct PreparedReviews<'a> { maps: Vec<PreparedInt4FaithfulnessMap<'a>> }
impl PreparedReviews<'_> {
    fn preflight<C: DecodeStepControl>(&self, engine: &StrictInt4Engine<'_>, kv: u64, control: &mut C)
        -> Result<(), Int4SemanticSourceDocumentError> {
        for plan in &self.maps {
            poll_document(control)?;
            plan.preflight_with_control(&plan.identities()?, engine, Int4ScoringBudget {
                native: Int4RunBudget::exact(plan.planned_work()), max_kv_bytes: kv }, control)?;
        }
        poll_document(control)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Int4SemanticSourceDocumentEncoding {
    pub scope: &'static str, pub policy: UntrustedEncoding, pub limits: SafeBpeWorkLimits,
    pub generation_work: SafeBpeWork, pub review_work: SafeBpeWork, pub work: SafeBpeWork,
}
#[derive(Serialize)]
pub struct SemanticSourceDocumentStatement {
    pub target: SourceSemanticTarget, pub claim: Option<String>, pub status: SourceSemanticStatus,
    pub not_checked: Option<SourceSemanticNoCheck>, pub prompt_tokens: usize,
    pub review: Option<Int4FaithfulnessMapRun>,
    #[serde(skip)] expected: Option<Int4FaithfulnessMapPreflight>,
}
#[derive(Serialize)]
pub struct SemanticSourceDocumentReceipt {
    pub schema_version: u32, pub algorithm: &'static str, pub claim_rendering: &'static str,
    pub evidence_scope: &'static str, pub judge_algorithm: &'static str, pub calibration: &'static str,
    pub same_model_correlated: bool, pub single_context_equivalence: bool,
    pub policy_digest: Sha256Digest, pub policy: FaithfulnessPolicy,
    pub evidence_layout: SourceSemanticEvidenceLayout, pub attempted_statements: usize,
    pub decided_statements: usize, pub abstained_statements: usize, pub not_checked_statements: usize,
    pub statements: Vec<SemanticSourceDocumentStatement>,
}
#[derive(Serialize)]
pub struct Int4SemanticSourceDocumentRun {
    pub schema_version: u32, pub execution: &'static str, pub numerics_profile: &'static str, pub group_width: usize,
    pub source_reserved_work: Int4Work, pub semantic_model_work: Int4Work,
    pub reserved_model_work: Int4Work, pub model_work: Int4Work,
    pub reserved_mask_node_visits: u64, pub mask_node_visit_charge: u64,
    pub review_prompt_tokens: usize, pub judge_head_count: usize, pub rewound_positions: u64,
    /// Genuine complete generation, including all discovery and hierarchy
    /// receipts. Its structural citations and support labels are unchanged.
    pub generation: Int4SourceDocumentRun,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding: Option<Int4SemanticSourceDocumentEncoding>,
    pub semantic: SemanticSourceDocumentReceipt,
    #[serde(skip)] request_binding: [u8; 32],
    #[serde(skip)] result_binding: [u8; 32],
}

/// Opaque complete request authority. The actual immutable factory keeps the
/// private QA question available for exact claim checks without copying it.
#[derive(Clone)]
pub struct Int4SemanticSourceDocumentPreflight {
    factory: Arc<Int4SourceDocumentBatchPlanner>, source: planning::Expected,
    span: VerifiedSourceSpan, source_work: Int4Work, masks: u64,
    request_binding: [u8; 32], policy_digest: Sha256Digest,
    encoding: UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>, initial_encoding_work: SafeBpeWork,
    limits: SourceSemanticLimits, max_model_work: Int4Work, judge_policy: FaithfulnessPolicy,
}
impl fmt::Debug for Int4SemanticSourceDocumentPreflight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int4SemanticSourceDocumentPreflight").field("source_span", &self.span)
            .field("source_reserved_work", &self.source_work).field("max_model_work", &self.max_model_work)
            .finish_non_exhaustive()
    }
}
impl Int4SemanticSourceDocumentPreflight {
    pub fn source_span(&self) -> VerifiedSourceSpan { self.span }
    pub fn chunk_count(&self) -> usize { self.source.chunk_count() }
    pub fn source_reserved_work(&self) -> Int4Work { self.source_work }
    pub fn reserved_mask_visits(&self) -> u64 { self.masks }
    pub fn verify_completed_with_control<C: DecodeStepControl>(&self, run: &Int4SemanticSourceDocumentRun,
        control: &mut C) -> Result<(), Int4SemanticSourceDocumentError> {
        poll_document(control)?;
        if run.request_binding != self.request_binding
            || run.result_binding != result_binding(run, self.limits.max_output_bytes, control)? {
            return Err(Int4SemanticSourceDocumentError::Accounting);
        }
        let statements = prepare_statements(&run.generation, self, control)?;
        if statements.len() != run.semantic.statements.len() { return Err(Int4SemanticSourceDocumentError::Accounting); }
        let mut counts = ReviewCounts::default(); let mut review_work = SafeBpeWork::default();
        for (row, statement) in run.semantic.statements.iter().zip(statements) {
            poll_document(control)?;
            if row.target != statement.target || row.claim != statement.claim || row.not_checked != statement.not_checked {
                return Err(Int4SemanticSourceDocumentError::Accounting);
            }
            match (&row.review, row.expected, &row.claim) {
                (Some(review), Some(expected), Some(_)) => {
                    if expected.source_span() != self.span || row.prompt_tokens == 0
                        || row.status != review_status(review) || row.not_checked.is_some() {
                        return Err(Int4SemanticSourceDocumentError::Accounting);
                    }
                    counts.add(review, expected, row.prompt_tokens, row.status, control)?;
                    review_work = review_work.checked_add(review.input_encoding.as_ref().map(|r| r.work).unwrap_or_default())
                        .ok_or(Int4SemanticSourceDocumentError::Accounting)?;
                }
                (None, None, None) if row.status == SourceSemanticStatus::NotChecked
                    && row.not_checked.is_some() && row.prompt_tokens == 0 => {},
                _ => return Err(Int4SemanticSourceDocumentError::Accounting),
            }
        }
        let generation_encoding = run.input_encoding.as_ref().map(|r| r.generation_work).unwrap_or_default();
        if !encoding_at_least(generation_encoding, self.initial_encoding_work)
            || encoding_receipt(&self.encoding, self.encoding_limits, generation_encoding, review_work)? != run.input_encoding {
            return Err(Int4SemanticSourceDocumentError::Accounting);
        }
        let (source_work, source_masks) = generation_work(&run.generation)?;
        let reserved = reserve_combined(self.source_work, counts.work, self.max_model_work)?;
        let actual = add(source_work, counts.work)?;
        let semantic = &run.semantic;
        if run.schema_version != 1 || run.execution != INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION
            || run.numerics_profile != STRICT_INT4_PROFILE || run.group_width != self.factory.group_width()
            || run.source_reserved_work != self.source_work || run.semantic_model_work != counts.work
            || run.reserved_model_work != reserved || run.model_work != actual || !fits(actual, reserved)
            || run.reserved_mask_node_visits != self.masks || run.mask_node_visit_charge != source_masks || source_masks > self.masks
            || run.review_prompt_tokens != counts.prompts || counts.prompts > self.limits.max_total_prompt_tokens
            || counts.work.projected_logits > self.limits.max_total_projected_logits
            || run.judge_head_count != counts.heads || run.rewound_positions != counts.rewound
            || semantic.schema_version != 1 || semantic.algorithm != SOURCE_SEMANTIC_VERSION
            || semantic.claim_rendering != SOURCE_SEMANTIC_CLAIM_VERSION || semantic.evidence_scope != SEMANTIC_SOURCE_DOCUMENT_SCOPE
            || semantic.judge_algorithm != INT4_FAITHFULNESS_MAP_EXECUTION || semantic.calibration != SOURCE_SEMANTIC_CALIBRATION
            || !semantic.same_model_correlated || semantic.single_context_equivalence || semantic.policy_digest != self.policy_digest
            || semantic.policy != self.judge_policy || semantic.evidence_layout != (SourceSemanticEvidenceLayout::Document { span: self.span })
            || semantic.attempted_statements != counts.attempted || semantic.decided_statements != counts.decided
            || semantic.abstained_statements != counts.attempted - counts.decided
            || semantic.not_checked_statements != semantic.statements.len() - counts.attempted {
            return Err(Int4SemanticSourceDocumentError::Accounting);
        }
        poll_document(control)
    }
}

#[derive(Default)]
struct ReviewCounts {
    attempted: usize, decided: usize, work: Int4Work, prompts: usize, heads: usize, rewound: u64,
}
impl ReviewCounts {
    fn add<C: DecodeStepControl>(&mut self, run: &Int4FaithfulnessMapRun, expected: Int4FaithfulnessMapPreflight,
        prompts: usize, status: SourceSemanticStatus, control: &mut C) -> Result<(), Int4SemanticSourceDocumentError> {
        expected.verify_completed_with_control(run, control)?;
        self.attempted = self.attempted.checked_add(1).ok_or(Int4SemanticSourceDocumentError::Accounting)?;
        self.decided += usize::from(status != SourceSemanticStatus::JudgeAbstained);
        self.work = add(self.work, run.model_work)?;
        self.prompts = self.prompts.checked_add(prompts).ok_or(Int4SemanticSourceDocumentError::Accounting)?;
        self.heads = self.heads.checked_add(expected.head_count()).ok_or(Int4SemanticSourceDocumentError::Accounting)?;
        for chunk in &run.chunks {
            poll_document(control)?;
            self.rewound = self.rewound.checked_add(chunk.run.rewound_positions)
                .ok_or(Int4SemanticSourceDocumentError::Accounting)?;
        }
        Ok(())
    }
}
fn review_status(run: &Int4FaithfulnessMapRun) -> SourceSemanticStatus {
    match run.aggregate.relation {
        Some(FaithfulnessRelation::Entailed) => SourceSemanticStatus::Entailed,
        Some(FaithfulnessRelation::Contradicted) => SourceSemanticStatus::Contradicted,
        Some(FaithfulnessRelation::Unsupported) => SourceSemanticStatus::Unsupported,
        None => SourceSemanticStatus::JudgeAbstained,
    }
}
fn check_encoding_work(policy: &UntrustedEncoding, limits: Option<SafeBpeWorkLimits>, work: SafeBpeWork)
    -> Result<(), Int4SemanticSourceDocumentError> {
    match (policy, limits) {
        (UntrustedEncoding::ByteFallback, None) if work == SafeBpeWork::default() => Ok(()),
        (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
            call.validate().map_err(|_| Int4SemanticSourceDocumentError::Contract)?;
            total.validate().map_err(|_| Int4SemanticSourceDocumentError::Contract)?;
            if work.input_bytes() as u64 > total.max_input_bytes || work.output_tokens() as u64 > total.max_output_tokens
                || work.pair_checks() > total.max_pair_checks || work.pair_bytes() > total.max_pair_bytes {
                return Err(Int4SemanticSourceDocumentError::WorkBudget);
            }
            Ok(())
        }
        _ => Err(Int4SemanticSourceDocumentError::Contract),
    }
}
fn encoding_at_least(a: SafeBpeWork, b: SafeBpeWork) -> bool {
    a.input_bytes() >= b.input_bytes() && a.output_tokens() >= b.output_tokens()
        && a.pair_checks() >= b.pair_checks() && a.pair_bytes() >= b.pair_bytes()
}
fn encoding_receipt(policy: &UntrustedEncoding, limits: Option<SafeBpeWorkLimits>,
    generation_work: SafeBpeWork, review_work: SafeBpeWork)
    -> Result<Option<Int4SemanticSourceDocumentEncoding>, Int4SemanticSourceDocumentError> {
    let work = generation_work.checked_add(review_work).ok_or(Int4SemanticSourceDocumentError::WorkBudget)?;
    check_encoding_work(policy, limits, work)?;
    Ok(limits.map(|limits| Int4SemanticSourceDocumentEncoding {
        scope: ENCODING_SCOPE, policy: policy.clone(), limits, generation_work, review_work, work,
    }))
}
fn add(a: Int4Work, b: Int4Work) -> Result<Int4Work, Int4SemanticSourceDocumentError> {
    a.checked_add(b).map_err(|_| Int4SemanticSourceDocumentError::WorkBudget)
}
fn reserve_combined(source: Int4Work, review: Int4Work, cap: Int4Work)
    -> Result<Int4Work, Int4SemanticSourceDocumentError> {
    let total = add(source, review)?;
    if !fits(total, cap) { return Err(Int4SemanticSourceDocumentError::WorkBudget); }
    Ok(total)
}
fn vector<T>(count: usize) -> Result<Vec<T>, Int4SemanticSourceDocumentError> {
    let mut out = Vec::new(); out.try_reserve_exact(count).map_err(|_| Int4SemanticSourceDocumentError::Allocation)?;
    Ok(out)
}
fn copy(text: &str) -> Result<String, Int4SemanticSourceDocumentError> {
    let mut out = String::new(); out.try_reserve_exact(text.len()).map_err(|_| Int4SemanticSourceDocumentError::Allocation)?;
    out.push_str(text); Ok(out)
}
fn policy_binding<C: DecodeStepControl>(judge: &Int4JudgePlanner, options: &Int4SourceSemanticOptions,
    mapping: Int4FaithfulnessMapLimits, control: &mut C) -> Result<Sha256Digest, Int4SemanticSourceDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int4-semantic-source-document-policy-v1", u64::MAX, control);
    hash.value(&(INT4_SEMANTIC_SOURCE_DOCUMENT_EXECUTION, SEMANTIC_SOURCE_DOCUMENT_SCOPE,
        SOURCE_SEMANTIC_VERSION, SOURCE_SEMANTIC_CLAIM_VERSION, ENCODING_SCOPE, judge.execution_identity(), options))?;
    hash.value(&(mapping.chunks, mapping.max_model_work, mapping.max_retained_result_bytes,
        mapping.max_result_bytes, mapping.aggregation))?;
    let (ceiling, planning) = judge.semantic_configuration(); let head = planning.per_head;
    hash.value(&(ceiling, planning.max_total_prompt_tokens, planning.max_total_candidate_tokens,
        planning.max_total_projected_logits, planning.max_output_bytes))?;
    hash.value(&(head.max_candidates, head.max_total_tokens, head.max_nodes, head.max_depth,
        head.max_candidate_id_bytes, head.max_projected_logits, judge.document_encoding()))?;
    hash.checkpoint()?;
    Ok(Sha256Digest::of_bytes(&hash.finish()))
}
fn request_binding<C: DecodeStepControl>(factory: &Int4SourceDocumentBatchPlanner,
    prepared: &PreparedInt4SourceDocumentBatch, policy: Sha256Digest, control: &mut C)
    -> Result<[u8; 32], Int4SemanticSourceDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int4-semantic-source-document-request-v1", u64::MAX, control);
    hash.value(&(prepared.original_source(), question(factory.task()), prepared.execution_identities(),
        policy, prepared.planned_work(), prepared.reserved_mask_visits(), factory.map_document_encoding_limits()))?;
    hash.checkpoint()?; Ok(hash.finish())
}
fn result_binding<C: DecodeStepControl>(run: &Int4SemanticSourceDocumentRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int4SemanticSourceDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int4-semantic-source-document-result-v1", cap, control);
    hash.seal(&run.request_binding);
    for statement in &run.semantic.statements {
        hash.checkpoint()?;
        if let Some(review) = &statement.review {
            let (request, result) = review.completion_binding(); hash.seal(&request); hash.seal(&result);
        }
    }
    hash.value(run)?; hash.checkpoint()?; Ok(hash.finish())
}
fn poll_document(control: &mut impl DecodeStepControl) -> Result<(), Int4SemanticSourceDocumentError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(Int4SemanticSourceDocumentError::Cancelled(cause)), None => Ok(()),
    }
}
fn terminal<T>(result: Result<T, Int4SemanticSourceDocumentError>, control: &mut impl DecodeStepControl)
    -> Result<T, Int4SemanticSourceDocumentError> {
    if result.as_ref().err().and_then(Int4SemanticSourceDocumentError::cancellation).is_some() { return result; }
    poll_document(control)?; result
}
struct ControlledDigest<'a, C> {
    hash: Sha256, remaining: u64, until_checkpoint: usize, control: &'a mut C,
    exceeded: bool, cancelled: Option<DecodeCancellationKind>,
}
impl<'a, C: DecodeStepControl> ControlledDigest<'a, C> {
    fn new(domain: &[u8], cap: u64, control: &'a mut C) -> Self {
        let mut hash = Sha256::new(); hash.update(domain); hash.update([0]);
        Self { hash, remaining: cap, until_checkpoint: 0, control, exceeded: false, cancelled: None }
    }
    fn seal(&mut self, bytes: &[u8; 32]) { self.hash.update(bytes); self.hash.update([0]); }
    fn checkpoint(&mut self) -> Result<(), Int4SemanticSourceDocumentError> {
        if self.cancelled.is_none() { self.cancelled = self.control.prefill_checkpoint(0); }
        if let Some(cause) = self.cancelled { return Err(Int4SemanticSourceDocumentError::Cancelled(cause)); }
        self.until_checkpoint = 64 * 1024; Ok(())
    }
    fn value(&mut self, value: &(impl Serialize + ?Sized)) -> Result<(), Int4SemanticSourceDocumentError> {
        if serde_json::to_writer(&mut *self, value).is_err() {
            if let Some(cause) = self.cancelled { return Err(Int4SemanticSourceDocumentError::Cancelled(cause)); }
            return Err(if self.exceeded { Int4SemanticSourceDocumentError::OutputBudget }
                else { Int4SemanticSourceDocumentError::Serialization });
        }
        self.hash.update([0]); Ok(())
    }
    fn finish(self) -> [u8; 32] { self.hash.finalize().into() }
}
impl<C: DecodeStepControl> std::io::Write for ControlledDigest<'_, C> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let mut offset = 0;
        while offset < bytes.len() {
            if self.until_checkpoint == 0 {
                self.checkpoint().map_err(|_| std::io::Error::other("INT4 semantic document binding cancelled"))?;
            }
            let count = self.until_checkpoint.min(bytes.len() - offset);
            let Some(remaining) = self.remaining.checked_sub(count as u64) else {
                self.exceeded = true; return Err(std::io::Error::other("INT4 semantic document binding limit"));
            };
            self.remaining = remaining; self.hash.update(&bytes[offset..offset + count]);
            self.until_checkpoint -= count; offset += count;
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

#[cfg(test)] pub(crate) mod tests;
