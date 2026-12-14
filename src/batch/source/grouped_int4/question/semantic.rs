//! Complete-document QA with a private question per record and final review
//! against the complete original source. Each record derives an immutable
//! question-bound generation factory; one outer ledger owns the whole run.
use super::*;
use std::sync::{Mutex, atomic::{AtomicBool, Ordering}};
use crate::{
    batch::source::grouped_int4::document::{Int4SourceDocumentBatchLimits,
        Int4SourceDocumentBatchPlanner, Int4SourceDocumentTask,
        semantic::{check_policy_limits, PreparedInt4SemanticSourceDocument,
            Int4SemanticSourceDocumentRun, corpus::{Int4SemanticSourceDocumentBatchLimits,
                Int4SemanticDocumentEncodingReservation, Int4SemanticSourceDocumentAdmission,
                Int4SemanticSourceDocumentBatchAdmission, original_capacity_bound, semantic_failure}}},
    native_engine::strict_int4::STRICT_INT4_PROFILE,
    tasks::judge::{JudgeLimits, grouped_int4::{Int4JudgePlanner,
        faithfulness_map::Int4FaithfulnessMapLimits}},
    tasks::source_planning::grouped_int4::semantic::{Int4SourceSemanticOptions, same_model},
};

pub const INT4_SEMANTIC_QUESTION_DOCUMENT_CORPUS_EXECUTION: &str =
    "grouped-int4-resident-per-record-question-complete-source-review-v1";

/// Validate the complete public declaration before private population or model
/// IO. Both discovery and synthesis verification pools remain distinct.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_configuration(config: Int4QuestionDocumentBatchConfig, width: usize,
    options: &Int4SourceSemanticOptions, judge_planning: JudgeLimits,
    review: Int4FaithfulnessMapLimits, encoding: &UntrustedEncoding,
    encoding_limits: Option<SafeBpeWorkLimits>, work: Int4SemanticSourceDocumentBatchLimits)
    -> Result<(), BatchFault> {
    config.validate()?;
    work.validate_document(options, encoding, encoding_limits)?;
    if config.synthesis.is_none() || config.max_question_bytes > options.limits.max_claim_bytes
        || config.max_question_bytes > options.limits.max_total_claim_bytes {
        return Err(BatchCode::InvalidLimits.into());
    }
    check_policy_limits(1, config.mapping.reduction.max_result_bytes as u64,
        config.budget, config.planning, config.mapping, width, options, judge_planning,
        review, encoding, encoding_limits).map_err(|_| BatchCode::InvalidLimits)?;
    original_capacity_bound(config.mapping.chunks.max_input_bytes)?;
    original_capacity_bound(config.max_question_bytes)?;
    Ok(())
}

struct Original { source: String, question: String }
enum Retained {
    Original(Arc<Original>),
    Prepared { original: Arc<Original>, prepared: Arc<PreparedInt4SemanticSourceDocument> },
}

/// Genuine immutable question and judge compilers. No question is a default
/// and no per-item preparation creates a fresh population execution ledger.
/// The host retains this owner through physical worker join on every path.
pub struct Int4SemanticQuestionDocumentBatchPlanner {
    factory: Arc<Int4QuestionDocumentBatchPlanner>,
    judge: Arc<Int4JudgePlanner>,
    options: Int4SourceSemanticOptions,
    review: Int4FaithfulnessMapLimits,
    limits: Int4SemanticSourceDocumentBatchLimits,
    claimed: AtomicBool,
    current: Mutex<Option<Retained>>,
}
impl Int4SemanticQuestionDocumentBatchPlanner {
    pub fn new(factory: Arc<Int4QuestionDocumentBatchPlanner>, judge: Arc<Int4JudgePlanner>,
        options: Int4SourceSemanticOptions, review: Int4FaithfulnessMapLimits,
        limits: Int4SemanticSourceDocumentBatchLimits) -> Result<Self, BatchFault> {
        let (budget, judge_planning) = judge.semantic_configuration();
        check_configuration(*factory.config(), factory.group_width(), &options, judge_planning,
            review, factory.document_encoding(), factory.map_document_encoding_limits(), limits)?;
        if factory.uses_native_cohorts() || budget != options.judge_budget
            || judge.group_width() != factory.group_width()
            || judge.document_encoding() != factory.document_encoding()
            || judge.execution_identity().task_spec != "judge-v1" {
            return Err(BatchCode::Admission.into());
        }
        same_model(factory.base_execution_identity(), judge.execution_identity())
            .map_err(|_| BatchCode::Admission)?;
        factory.encoding_workspace_bytes()?;
        Ok(Self { factory, judge, options, review, limits,
            claimed: AtomicBool::new(false), current: Mutex::new(None) })
    }
    pub fn factory(&self) -> &Int4QuestionDocumentBatchPlanner { &self.factory }
    pub fn config(&self) -> &Int4QuestionDocumentBatchConfig { self.factory.config() }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.factory.base_execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { self.judge.execution_identity() }
    pub fn group_width(&self) -> usize { self.factory.group_width() }
    pub fn options(&self) -> &Int4SourceSemanticOptions { &self.options }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge.semantic_configuration().1 }
    pub fn review_limits(&self) -> Int4FaithfulnessMapLimits { self.review }
    pub fn limits(&self) -> Int4SemanticSourceDocumentBatchLimits { self.limits }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.factory.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.factory.map_document_encoding_limits() }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    fn claim_invocation(&self) -> Result<(), BatchFault> {
        self.claimed.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ()).map_err(|_| BatchCode::Admission.into())
    }
    fn bound_factory(&self, question: String) -> Result<Arc<Int4SourceDocumentBatchPlanner>, BatchFault> {
        let c = self.config();
        let request = SourceQuestionSynthesis {
            question: SourceQuestion { question, options: c.options, verification: c.verification },
            limits: c.synthesis.ok_or(BatchCode::InvalidLimits)?,
        };
        let task = match c.hierarchy {
            Some(limits) => Int4SourceDocumentTask::QuestionHierarchy { request, limits },
            None => Int4SourceDocumentTask::QuestionSynthesis(request),
        };
        // The underlying question factory already checked the actual model.
        // Derivation preserves its exact identity, compact compiler and task
        // limits. Only the private question moves into this immutable owner.
        Int4SourceDocumentBatchPlanner::configured_document_encoding(
            Arc::clone(&self.factory.planner), self.factory.identity.clone(), self.group_width(),
            task, c.budget, c.planning, c.mapping, Int4SourceDocumentBatchLimits {
                max_model_work: c.max_model_work, max_mask_visits: c.max_mask_visits,
                max_verification: c.max_verification, max_summary_scan_steps: 0, max_keyphrase_scan_work: 0,
            }).map(Arc::new)
    }
    fn prepare<C: DecodeStepControl>(&self, document: BatchDocument<QuestionDocumentArgs>, control: &mut C)
        -> Result<Arc<PreparedInt4SemanticSourceDocument>, BatchItemFailure> {
        poll(control)?;
        let c = self.config();
        let question = document.task_args.ok_or_else(|| BatchItemFailure::reject(BatchCode::Planning))?.question;
        let source_capacity = original_capacity_bound(c.mapping.chunks.max_input_bytes).map_err(BatchItemFailure::fatal)?;
        let question_capacity = original_capacity_bound(c.max_question_bytes).map_err(BatchItemFailure::fatal)?;
        if document.text.is_empty() || document.text.len() > c.mapping.chunks.max_input_bytes
            || document.text.capacity() > source_capacity || question.trim().is_empty()
            || question.len() > c.max_question_bytes || question.capacity() > question_capacity {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        let original = Arc::new(Original { source: document.text, question });
        *self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? =
            Some(Retained::Original(Arc::clone(&original)));
        // Retain the exact input allocations even when copying, construction,
        // cancellation or native execution fails. Never hold the owner lock
        // across a callback or a consuming preparation.
        let factory = self.bound_factory(copy(&original.question)?).map_err(BatchItemFailure::fatal)?;
        let prepared = Arc::new(PreparedInt4SemanticSourceDocument::new(factory, copy(&original.source)?,
            Arc::clone(&self.judge), self.options.clone(), self.review, control)
            .map_err(|error| semantic_failure(error, false))?);
        if prepared.source_capacity_bytes() > source_capacity
            || prepared.factory().retained_defaults_bytes().map_err(BatchItemFailure::fatal)? > question_capacity as u64 {
            return Err(BatchItemFailure::fatal(BatchCode::Allocation));
        }
        *self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? =
            Some(Retained::Prepared { original, prepared: Arc::clone(&prepared) });
        poll(control)?;
        Ok(prepared)
    }
    pub(crate) fn verify_prepared(&self, prepared: &PreparedInt4SemanticSourceDocument)
        -> Result<(), BatchItemFailure> {
        let current = self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        if !matches!(&*current, Some(Retained::Prepared { prepared: actual, .. })
            if std::ptr::eq(actual.as_ref(), prepared)) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
    /// Physical private input capacities, including the preserved originals
    /// and active copies. No private content or content digest is returned.
    pub fn retained_input_capacity_bytes(&self) -> Result<u64, BatchFault> {
        let current = self.current.try_lock().map_err(|_| BatchCode::Admission)?;
        let (original, prepared) = match &*current {
            Some(Retained::Original(original)) => (original, 0),
            Some(Retained::Prepared { original, prepared }) => (original,
                (prepared.source_capacity_bytes() as u64)
                    .checked_add(prepared.factory().retained_defaults_bytes()?).ok_or(BatchCode::InvalidLimits)?),
            None => return Ok(0),
        };
        (original.source.capacity() as u64).checked_add(original.question.capacity() as u64)
            .and_then(|bytes| bytes.checked_add(prepared)).ok_or_else(|| BatchCode::InvalidLimits.into())
    }
}

/// All records share the same genuine native context and optional numerical
/// team. Only a complete sealed generation-plus-review result can publish.
pub struct NativeInt4SemanticQuestionDocumentBatch<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission> {
    planner: Arc<Int4SemanticQuestionDocumentBatchPlanner>,
    engine: &'e mut StrictInt4Engine<'w>,
    vocabulary: &'v ExtractionVocabulary,
    admission: A,
    ledger: Ledger,
}
impl<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission>
    NativeInt4SemanticQuestionDocumentBatch<'e, 'w, 'v, A> {
    pub fn new_shared(planner: Arc<Int4SemanticQuestionDocumentBatchPlanner>,
        engine: &'e mut StrictInt4Engine<'w>, vocabulary: &'v ExtractionVocabulary, admission: A)
        -> Result<Self, BatchFault> {
        capacity(&planner, engine).map_err(|error| error.fault)?;
        planner.claim_invocation()?;
        Ok(Self { planner, engine, vocabulary, admission, ledger: Ledger::default() })
    }
    pub fn reserved_model_work(&self) -> Int4Work { self.ledger.work }
    pub fn reserved_source_model_work(&self) -> Int4Work { self.ledger.source }
    pub fn reserved_mask_visits(&self) -> u64 { self.ledger.masks }
    pub fn reserved_map_verification(&self) -> GroundingBudget { self.ledger.map_verification }
    pub fn reserved_verification(&self) -> GroundingBudget { self.ledger.verification }
    pub fn reserved_encoding_work(&self) -> Int4SemanticDocumentEncodingReservation { self.ledger.encoding }
    pub fn is_poisoned(&self) -> bool { self.ledger.failed || !clean(self.engine) }
}
impl<A: Int4SemanticSourceDocumentBatchAdmission> BatchProcessor
    for NativeInt4SemanticQuestionDocumentBatch<'_, '_, '_, A> {
    type Args = QuestionDocumentArgs;
    type Prepared = Arc<PreparedInt4SemanticSourceDocument>;
    type Output = GuardedOutput<Int4SemanticSourceDocumentRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.failed = true;
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.ready()?;
        self.ledger.failed = true;
        let result = (|| {
            poll(control)?;
            capacity(&self.planner, self.engine)?;
            self.ledger.reserve_encoding(self.planner.encoding_work_limits(), self.planner.limits.max_encoding_work)?;
            let prepared = self.planner.prepare(document, control)?;
            prepared.preflight_with_control(prepared.execution_identities(), self.engine, control)
                .map_err(|error| semantic_failure(error, true))?;
            Ok(prepared)
        })();
        if !result.as_ref().is_err_and(|error: &BatchItemFailure| error.stop) && clean(self.engine) {
            self.ledger.failed = false;
        }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.options().max_model_work;
        BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, _: &mut C)
        -> Result<Self::Output, BatchItemFailure> {
        self.ledger.failed = true;
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        if let Err(error) = self.planner.verify_prepared(&prepared) { self.ledger.failed = true; return Err(error); }
        self.ledger.begin(*self.planner.config(), self.planner.limits.max_model_work,
            prepared.options().max_model_work, prepared.source_reserved_work(), prepared.reserved_mask_visits(), context)?;
        let result = (|| {
            poll(control)?;
            let kv = capacity(&self.planner, self.engine)?;
            prepared.preflight_with_control(prepared.execution_identities(), self.engine, control)
                .map_err(|error| semantic_failure(error, true))?;
            let (identities, guard) = self.admission.admit(Int4SemanticSourceDocumentAdmission {
                prepared: &prepared, kv_reservation_bytes: kv,
            })?;
            if identities != prepared.execution_identities() {
                return Err(BatchItemFailure::fatal(BatchCode::Admission));
            }
            poll(control)?;
            let expected = prepared.preflight_metadata();
            let output = prepared.execute_retained_with_control(&identities, self.engine, self.vocabulary, control)
                .map_err(|error| semantic_failure(error, true))?;
            expected.verify_completed_with_control(&output, control).map_err(|error| semantic_failure(error, true))?;
            capacity(&self.planner, self.engine)?;
            poll(control)?;
            Ok(GuardedOutput::new(output, guard))
        })();
        match result {
            Ok(output) => { self.ledger.failed = false; Ok(output) }
            Err(mut error) => { error.stop = true; Err(error) }
        }
    }
}

struct Ledger {
    work: Int4Work, source: Int4Work, masks: u64,
    map_verification: GroundingBudget, verification: GroundingBudget,
    encoding: Int4SemanticDocumentEncodingReservation,
    sequence: u64, epoch: u64, line: u64, failed: bool,
}
impl Default for Ledger {
    fn default() -> Self {
        let zero = GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 };
        Self { work: Int4Work::default(), source: Int4Work::default(), masks: 0,
            map_verification: zero, verification: zero, encoding: Int4SemanticDocumentEncodingReservation::default(),
            sequence: 0, epoch: 0, line: 0, failed: false }
    }
}
impl Ledger {
    fn ready(&self) -> Result<(), BatchItemFailure> {
        if self.failed { Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)) } else { Ok(()) }
    }
    fn reserve_encoding(&mut self, document: Option<SafeBpeWorkLimits>, population: Option<SafeBpeWorkLimits>)
        -> Result<(), BatchItemFailure> {
        match (document, population) {
            (None, None) => Ok(()),
            (Some(document), Some(cap)) => {
                self.encoding = self.encoding.add(document, cap)
                    .ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
                Ok(())
            }
            _ => Err(BatchItemFailure::fatal(BatchCode::Admission)),
        }
    }
    fn begin(&mut self, config: Int4QuestionDocumentBatchConfig, cap: Int4Work,
        combined: Int4Work, source: Int4Work, masks: u64, context: BatchRequestContext)
        -> Result<(), BatchItemFailure> {
        self.ready()?;
        self.failed = true;
        if context.request_seq <= self.sequence || context.epoch == 0 || context.epoch < self.epoch
            || context.input_line <= self.line {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let exhausted = || BatchItemFailure::fatal(BatchCode::WorkLimit);
        let work = self.work.checked_add(combined).ok().filter(|&w| fits(w, cap)).ok_or_else(exhausted)?;
        let source = self.source.checked_add(source).ok()
            .filter(|&w| fits(w, config.max_model_work)).ok_or_else(exhausted)?;
        let masks = self.masks.checked_add(masks).filter(|&n| n <= config.max_mask_visits).ok_or_else(exhausted)?;
        let map_verification = add_verification(self.map_verification, config.mapping.verification)
            .filter(|&v| verification_fits(v, config.max_map_verification)).ok_or_else(exhausted)?;
        let verification = add_verification(self.verification, config.verification)
            .filter(|&v| verification_fits(v, config.max_verification)).ok_or_else(exhausted)?;
        // Commit every axis together, before admission/native work. No record,
        // failure, cancellation, writer refusal or flush refunds this grant.
        self.work = work; self.source = source; self.masks = masks;
        self.map_verification = map_verification; self.verification = verification;
        self.sequence = context.request_seq; self.epoch = context.epoch; self.line = context.input_line;
        Ok(())
    }
}
fn add_verification(a: GroundingBudget, b: GroundingBudget) -> Option<GroundingBudget> {
    Some(GroundingBudget { max_fields: a.max_fields.checked_add(b.max_fields)?,
        max_matches: a.max_matches.checked_add(b.max_matches)?,
        max_scan_steps: a.max_scan_steps.checked_add(b.max_scan_steps)? })
}
fn clean(engine: &StrictInt4Engine<'_>) -> bool {
    !engine.is_poisoned() && engine.kv_cache().all_slots_have_len(0)
}
fn capacity(planner: &Int4SemanticQuestionDocumentBatchPlanner, engine: &StrictInt4Engine<'_>)
    -> Result<u64, BatchItemFailure> {
    for identity in [planner.base_execution_identity(), planner.judge_identity()] {
        constrained_int4::check_model(identity, engine.model_identity())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        constrained_int4::check_profile(identity, planner.group_width())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
    }
    if !clean(engine) || engine.profile() != STRICT_INT4_PROFILE
        || engine.model_identity().group_width() != planner.group_width()
        || engine.kv_cache().capacity_positions() != planner.config().planning.max_context_tokens {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    Ok(planner.config().budget.max_kv_bytes)
}
fn copy(text: &str) -> Result<String, BatchItemFailure> {
    let mut value = String::new();
    value.try_reserve_exact(text.len()).map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
    value.push_str(text);
    Ok(value)
}

#[cfg(test)] pub(crate) mod tests;
