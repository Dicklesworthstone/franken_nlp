//! One resident population of complete-document generation and original-source
//! review. The fixed source factory retains the private shared question. Each
//! complete tokenizer allowance is spent before preparation, and every native
//! attempt spends all source and combined generation/review allowances.
use super::*;
use crate::batch::{BatchProcessor, BatchRequestContext, BatchWork, generation::GuardedOutput};

pub const INT4_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION: &str =
    "grouped-int4-resident-complete-source-generation-and-review-v1";
pub const SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING: &str =
    "nonrefundable-complete-document-tokenizer-reservations-before-preparation-v1";

/// The existing source factory owns generation, mask, verification and reducer
/// population ceilings. This additional ceiling covers generation AND every
/// final-statement review; it is never multiplied by a record count.
#[derive(Clone, Copy, Debug)]
pub struct Int4SemanticSourceDocumentBatchLimits {
    pub max_model_work: Int4Work,
    pub max_encoding_work: Option<SafeBpeWorkLimits>,
}
impl Int4SemanticSourceDocumentBatchLimits {
    pub fn validate_document(self, options: &Int4SourceSemanticOptions,
        encoding: &UntrustedEncoding, document_encoding: Option<SafeBpeWorkLimits>)
        -> Result<(), BatchFault> {
        options.validate().map_err(|_| BatchCode::InvalidLimits)?;
        encoding.validate().map_err(|_| BatchCode::InvalidLimits)?;
        if !nonzero(self.max_model_work) || !fits(options.max_model_work, self.max_model_work) {
            return Err(BatchCode::InvalidLimits.into());
        }
        match (encoding, document_encoding, self.max_encoding_work) {
            (UntrustedEncoding::ByteFallback, None, None) => {}
            (UntrustedEncoding::SafeBpeV1(_), Some(document), Some(population)) => {
                document.validate().map_err(|_| BatchCode::InvalidLimits)?;
                population.validate().map_err(|_| BatchCode::InvalidLimits)?;
                if !encoding_fits(document, population) { return Err(BatchCode::InvalidLimits.into()); }
            }
            _ => return Err(BatchCode::InvalidLimits.into()),
        }
        Ok(())
    }
}

/// Reservations, not observed tokenizer work. The unchanged sealed result
/// retains actual work for its original document and all its reviews.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Int4SemanticDocumentEncodingReservation {
    pub input_bytes: u64,
    pub output_tokens: u64,
    pub pair_checks: u64,
    pub pair_bytes: u64,
}
impl Int4SemanticDocumentEncodingReservation {
    pub(in crate::batch::source::grouped_int4) fn add(self, document: SafeBpeWorkLimits, cap: SafeBpeWorkLimits) -> Option<Self> {
        let next = Self {
            input_bytes: self.input_bytes.checked_add(document.max_input_bytes)?,
            output_tokens: self.output_tokens.checked_add(document.max_output_tokens)?,
            pair_checks: self.pair_checks.checked_add(document.max_pair_checks)?,
            pair_bytes: self.pair_bytes.checked_add(document.max_pair_bytes)?,
        };
        (next.input_bytes <= cap.max_input_bytes && next.output_tokens <= cap.max_output_tokens
            && next.pair_checks <= cap.max_pair_checks && next.pair_bytes <= cap.max_pair_bytes).then_some(next)
    }
}

enum Retained {
    Original(Arc<String>),
    Prepared(Arc<PreparedInt4SemanticSourceDocument>),
}

/// Immutable source/judge policy and a single invocation claim. The host keeps
/// this owner outside the CPU callback until physical completion, including
/// failed preparation, cancelled execution and unwinding.
pub struct Int4SemanticSourceDocumentBatchPlanner {
    factory: Arc<Int4SourceDocumentBatchPlanner>,
    judge: Arc<Int4JudgePlanner>,
    options: Int4SourceSemanticOptions,
    review: Int4FaithfulnessMapLimits,
    limits: Int4SemanticSourceDocumentBatchLimits,
    claimed: AtomicBool,
    current: Mutex<Option<Retained>>,
}
impl Int4SemanticSourceDocumentBatchPlanner {
    pub fn new(factory: Arc<Int4SourceDocumentBatchPlanner>, judge: Arc<Int4JudgePlanner>,
        options: Int4SourceSemanticOptions, review: Int4FaithfulnessMapLimits,
        limits: Int4SemanticSourceDocumentBatchLimits) -> Result<Self, BatchFault> {
        check_factory(&factory, &judge, &options, review).map_err(|_| BatchCode::InvalidLimits)?;
        limits.validate_document(&options, factory.document_encoding(), factory.map_document_encoding_limits())?;
        original_capacity_bound(factory.document_limits().chunks.max_input_bytes)?;
        Ok(Self { factory, judge, options, review, limits,
            claimed: AtomicBool::new(false), current: Mutex::new(None) })
    }
    pub fn factory(&self) -> &Int4SourceDocumentBatchPlanner { &self.factory }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { self.judge.execution_identity() }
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
    fn prepare<C: DecodeStepControl>(&self, document: BatchDocument<SourceDocumentArgs>, control: &mut C)
        -> Result<Arc<PreparedInt4SemanticSourceDocument>, BatchItemFailure> {
        poll(control)?;
        let bytes = self.factory.document_limits().chunks.max_input_bytes;
        let capacity = original_capacity_bound(bytes).map_err(BatchItemFailure::fatal)?;
        if document.text.is_empty() || document.text.len() > bytes || document.text.capacity() > capacity {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        let original = Arc::new(document.text);
        *self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? =
            Some(Retained::Original(Arc::clone(&original)));
        // Keep the original even if a consuming constructor refuses or
        // unwinds. Planning never holds the owner's mutex across a callback.
        let source = copy(&original)?;
        let prepared = Arc::new(PreparedInt4SemanticSourceDocument::new(Arc::clone(&self.factory),
            source, Arc::clone(&self.judge), self.options.clone(), self.review, control)
            .map_err(|error| semantic_failure(error, false))?);
        if prepared.source_capacity_bytes() > capacity {
            return Err(BatchItemFailure::fatal(BatchCode::Allocation));
        }
        *self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? =
            Some(Retained::Prepared(Arc::clone(&prepared)));
        poll(control)?;
        Ok(prepared)
    }
    pub(crate) fn verify_prepared(&self, prepared: &PreparedInt4SemanticSourceDocument)
        -> Result<(), BatchItemFailure> {
        let current = self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        if !matches!(&*current, Some(Retained::Prepared(actual)) if std::ptr::eq(actual.as_ref(), prepared)) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
    /// Physical private input capacity, including the shared question's actual
    /// allocation. No source or question content is exposed by this accessor.
    pub fn retained_input_capacity_bytes(&self) -> Result<u64, BatchFault> {
        let current = self.current.try_lock().map_err(|_| BatchCode::Admission)?;
        let source = match &*current {
            Some(Retained::Original(original)) => original.capacity(),
            Some(Retained::Prepared(prepared)) => prepared.source_capacity_bytes(),
            None => 0,
        };
        (source as u64).checked_add(self.factory.retained_defaults_bytes()?)
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
}

pub struct Int4SemanticSourceDocumentAdmission<'a> {
    pub prepared: &'a PreparedInt4SemanticSourceDocument,
    pub kv_reservation_bytes: u64,
}
pub trait Int4SemanticSourceDocumentBatchAdmission {
    type Guard;
    fn admit(&mut self, request: Int4SemanticSourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure>;
}

/// Source generation and every full-original-source review use the same
/// native context and optional host-owned persistent numerical team.
pub struct NativeInt4SemanticSourceDocumentBatch<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission> {
    planner: Arc<Int4SemanticSourceDocumentBatchPlanner>,
    engine: &'e mut StrictInt4Engine<'w>,
    vocabulary: &'v ExtractionVocabulary,
    admission: A,
    ledger: Ledger,
}
impl<'e, 'w, 'v, A: Int4SemanticSourceDocumentBatchAdmission>
    NativeInt4SemanticSourceDocumentBatch<'e, 'w, 'v, A> {
    pub fn new_shared(planner: Arc<Int4SemanticSourceDocumentBatchPlanner>,
        engine: &'e mut StrictInt4Engine<'w>, vocabulary: &'v ExtractionVocabulary, admission: A)
        -> Result<Self, BatchFault> {
        capacity(&planner, engine).map_err(|error| error.fault)?;
        planner.claim_invocation()?;
        Ok(Self { planner, engine, vocabulary, admission, ledger: Ledger::default() })
    }
    pub fn reserved_model_work(&self) -> Int4Work { self.ledger.work }
    pub fn reserved_source_model_work(&self) -> Int4Work { self.ledger.source }
    pub fn reserved_mask_visits(&self) -> u64 { self.ledger.masks }
    pub fn reserved_verification(&self) -> GroundingBudget { self.ledger.verification }
    pub fn reserved_summary_scan_steps(&self) -> u64 { self.ledger.summary_scan_steps }
    pub fn reserved_encoding_work(&self) -> Int4SemanticDocumentEncodingReservation { self.ledger.encoding }
    pub fn is_poisoned(&self) -> bool { self.ledger.failed || !clean(self.engine) }
}
impl<A: Int4SemanticSourceDocumentBatchAdmission> BatchProcessor
    for NativeInt4SemanticSourceDocumentBatch<'_, '_, '_, A> {
    type Args = SourceDocumentArgs;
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
        let factory = self.planner.factory();
        self.ledger.begin(factory.run_limits(), factory.verification_charge().map_err(BatchItemFailure::fatal)?,
            factory.task().summary_scan_steps(), self.planner.limits.max_model_work,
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
            expected.verify_completed_with_control(&output, control)
                .map_err(|error| semantic_failure(error, true))?;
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
    work: Int4Work,
    source: Int4Work,
    masks: u64,
    verification: GroundingBudget,
    summary_scan_steps: u64,
    encoding: Int4SemanticDocumentEncodingReservation,
    sequence: u64,
    epoch: u64,
    line: u64,
    failed: bool,
}
impl Default for Ledger {
    fn default() -> Self {
        Self { work: Int4Work::default(), source: Int4Work::default(), masks: 0,
            verification: GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 },
            summary_scan_steps: 0, encoding: Int4SemanticDocumentEncodingReservation::default(),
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
    #[allow(clippy::too_many_arguments)]
    fn begin(&mut self, source_limits: Int4SourceDocumentBatchLimits, verification: GroundingBudget,
        summary_scan_steps: u64, combined_limit: Int4Work, combined: Int4Work, source: Int4Work,
        masks: u64, context: BatchRequestContext) -> Result<(), BatchItemFailure> {
        self.ready()?;
        self.failed = true;
        if context.request_seq <= self.sequence || context.epoch == 0 || context.epoch < self.epoch
            || context.input_line <= self.line {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let exhausted = || BatchItemFailure::fatal(BatchCode::WorkLimit);
        let work = self.work.checked_add(combined).ok().filter(|&w| fits(w, combined_limit)).ok_or_else(exhausted)?;
        let source = self.source.checked_add(source).ok()
            .filter(|&w| fits(w, source_limits.max_model_work)).ok_or_else(exhausted)?;
        let masks = self.masks.checked_add(masks).filter(|&n| n <= source_limits.max_mask_visits).ok_or_else(exhausted)?;
        let verification = add_verification(self.verification, verification)
            .filter(|&v| verification_fits(v, source_limits.max_verification)).ok_or_else(exhausted)?;
        let summary_scan_steps = self.summary_scan_steps.checked_add(summary_scan_steps)
            .filter(|&n| n <= source_limits.max_summary_scan_steps).ok_or_else(exhausted)?;
        // Commit together, before admission or native execution. A failed
        // stage, cancellation, writer refusal or flush cannot refund authority.
        self.work = work; self.source = source; self.masks = masks;
        self.verification = verification; self.summary_scan_steps = summary_scan_steps;
        self.sequence = context.request_seq; self.epoch = context.epoch; self.line = context.input_line;
        Ok(())
    }
}
fn clean(engine: &StrictInt4Engine<'_>) -> bool {
    !engine.is_poisoned() && engine.kv_cache().all_slots_have_len(0)
}
fn capacity(planner: &Int4SemanticSourceDocumentBatchPlanner, engine: &StrictInt4Engine<'_>)
    -> Result<u64, BatchItemFailure> {
    for identity in [planner.base_execution_identity(), planner.judge_identity()] {
        constrained_int4::check_model(identity, engine.model_identity())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        constrained_int4::check_profile(identity, planner.factory.group_width())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
    }
    if !clean(engine) || engine.profile() != STRICT_INT4_PROFILE
        || engine.model_identity().group_width() != planner.factory.group_width()
        || engine.kv_cache().capacity_positions() != planner.factory.planning_limits().max_context_tokens {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    Ok(planner.factory.task_budget().max_kv_bytes)
}
pub(crate) fn original_capacity_bound(bytes: usize) -> Result<usize, BatchFault> {
    if bytes == 0 { return Ok(0); }
    bytes.checked_mul(2).map(|capacity| capacity.max(8)).ok_or_else(|| BatchCode::InvalidLimits.into())
}
fn copy(text: &str) -> Result<String, BatchItemFailure> {
    let mut result = String::new();
    result.try_reserve_exact(text.len()).map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
    result.push_str(text);
    Ok(result)
}
fn nonzero(work: Int4Work) -> bool {
    work.forward_positions != 0 && work.projected_logits != 0 && work.attention_pairs != 0
        && work.projections.dot_products != 0 && work.projections.multiply_accumulates != 0
}
fn encoding_fits(a: SafeBpeWorkLimits, b: SafeBpeWorkLimits) -> bool {
    a.max_input_bytes <= b.max_input_bytes && a.max_output_tokens <= b.max_output_tokens
        && a.max_pair_checks <= b.max_pair_checks && a.max_pair_bytes <= b.max_pair_bytes
}
fn add_verification(a: GroundingBudget, b: GroundingBudget) -> Option<GroundingBudget> {
    Some(GroundingBudget { max_fields: a.max_fields.checked_add(b.max_fields)?,
        max_matches: a.max_matches.checked_add(b.max_matches)?,
        max_scan_steps: a.max_scan_steps.checked_add(b.max_scan_steps)? })
}
pub(in crate::batch::source::grouped_int4) fn semantic_failure(error: Int4SemanticSourceDocumentError, fatal: bool) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int4SemanticSourceDocumentError::Source(error) => {
            let reject = matches!(error.code, BatchCode::DocumentLimit | BatchCode::Planning | BatchCode::WorkLimit);
            if fatal || !reject { BatchItemFailure::fatal(error) } else { BatchItemFailure::reject(error) }
        }
        Int4SemanticSourceDocumentError::Contract if !fatal => BatchItemFailure::reject(BatchCode::Planning),
        Int4SemanticSourceDocumentError::WorkBudget | Int4SemanticSourceDocumentError::ClaimBudget if !fatal =>
            BatchItemFailure::reject(BatchCode::WorkLimit),
        Int4SemanticSourceDocumentError::Allocation => BatchItemFailure::fatal(BatchCode::Allocation),
        Int4SemanticSourceDocumentError::WorkBudget | Int4SemanticSourceDocumentError::ClaimBudget =>
            BatchItemFailure::fatal(BatchCode::WorkLimit),
        Int4SemanticSourceDocumentError::OutputBudget => BatchItemFailure::fatal(BatchCode::OutputLineLimit),
        Int4SemanticSourceDocumentError::Accounting | Int4SemanticSourceDocumentError::AlreadyExecuted
            | Int4SemanticSourceDocumentError::Contract => BatchItemFailure::fatal(BatchCode::InvalidExecution),
        _ => BatchItemFailure::fatal(BatchCode::Execution),
    }
}

#[cfg(test)] pub(crate) mod tests;
