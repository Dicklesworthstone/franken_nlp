//! Resident complete-document INT8 object reconciliation and source review.
//! Original source ownership, exact private completion proofs and one actual
//! tokenizer ledger span preparation, reconstruction and every field review.
use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, extract::{ExtractionBatchArgs, ExtractionBatchGrounding,
            GuardedOutput, quantized::long::{object::{Int8ObjectExtractionMapError,
                Int8ObjectExtractionMapLimits, Int8ObjectExtractionPlanner},
                stream::{ExtractionDocumentArgs, ExtractionDocumentBatchConfig}}}},
    execution_identity::ExecutionIdentity,
    grammar::{CompileLimits, mask::MaskWorkLimits},
    native_engine::{constrained_int8, decode::{DecodeCancellationKind, DecodeStepControl},
        strict_int8::{Int8MemoryRequirement, Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE,
            prefill::Int8PrefillLimits}},
    tasks::{ir::TaskBudget, extract::{ExtractionVocabulary,
        object_reconcile::RootObjectSchema, semantic::{SemanticLimits,
            int8::{Int8SemanticEncoding, Int8SemanticOptions, document::{Int8SemanticObjectDocumentError,
                Int8SemanticObjectDocumentPreflight, Int8SemanticObjectDocumentRun,
                PreparedInt8SemanticObjectDocument}}}},
        judge::{JudgeLimits, JudgePlanner, quantized::faithfulness_map::Int8FaithfulnessMapLimits}},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

#[derive(Clone, Copy, Debug)]
pub struct Int8SemanticObjectDocumentBatchLimits {
    pub max_model_work: Int8Work,
    pub max_mask_node_visits: u64,
    pub max_verification: GroundingBudget,
}
impl Int8SemanticObjectDocumentBatchLimits {
    pub fn validate(self) -> Result<(), BatchFault> {
        if !super::nonzero(self.max_model_work) || self.max_mask_node_visits == 0
            || self.max_verification.max_fields == 0 || self.max_verification.max_matches == 0
            || self.max_verification.max_scan_steps == 0 { return Err(BatchCode::InvalidLimits.into()); }
        Ok(())
    }
    pub fn validate_document(self, work: Int8Work, extraction: Int8ObjectExtractionMapLimits)
        -> Result<(), BatchFault> {
        self.validate()?;
        let m = extraction.mapping.mapping;
        if !super::nonzero(work) || !super::fits(work, self.max_model_work)
            || m.max_mask_visits == 0 || m.max_mask_visits > self.max_mask_node_visits
            || !verification_fits(extraction.mapping.verification, self.max_verification) {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(())
    }
}

pub struct Int8SemanticObjectDocumentBatchPlanner {
    extraction: Int8ObjectExtractionPlanner,
    request: ExtractionBatchArgs,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SemanticOptions,
    extraction_limits: Int8ObjectExtractionMapLimits,
    review_limits: Int8FaithfulnessMapLimits,
    limits: Int8SemanticObjectDocumentBatchLimits,
    seal: Arc<()>,
    claimed: AtomicBool,
    // Bounded to one original record. A sequential next-record preparation
    // replaces only a completed prior record; the last/failed original stays
    // with the host-retained factory through physical team drain.
    original: Mutex<Option<Arc<String>>>,
}
impl Int8SemanticObjectDocumentBatchPlanner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(extraction: Int8ObjectExtractionPlanner, request: ExtractionBatchArgs,
        judge: Arc<JudgePlanner>, judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SemanticOptions, extraction_limits: Int8ObjectExtractionMapLimits,
        review_limits: Int8FaithfulnessMapLimits, limits: Int8SemanticObjectDocumentBatchLimits)
        -> Result<Self, BatchFault> {
        options.validate().map_err(|_| BatchCode::InvalidLimits)?;
        limits.validate_document(options.max_model_work, extraction_limits)?;
        extraction.map_document_encoding_workspace_bytes()?;
        extraction_limits.reconciliation_workspace_bytes().map_err(|_| BatchCode::InvalidLimits)?;
        review_limits.validate(options.specification.judge_budget).map_err(|_| BatchCode::InvalidLimits)?;
        let config = ExtractionDocumentBatchConfig { request, limits: extraction_limits.mapping,
            max_model_work: extraction_limits.mapping.mapping.max_model_work,
            max_mask_visits: limits.max_mask_node_visits, max_verification: limits.max_verification };
        config.validate()?;
        let request = config.request;
        let m = extraction_limits.mapping.mapping;
        if m.reduction.map_batch_chunks != 1 || extraction.document_encoding() != judge.document_encoding()
            || extraction.base_execution_identity().task_spec != "extract-v1" || judge_identity.task_spec != "judge-v1"
            || m.reduction.max_result_bytes as u64 > options.limits.max_output_bytes
            || extraction_limits.reconciliation.max_json_bytes > options.limits.max_input_json_bytes
            || review_limits.max_result_bytes > options.limits.max_output_bytes
            || review_limits.chunks.context_tokens > m.chunks.context_tokens
            || m.chunks.max_input_bytes.checked_add(options.limits.max_claim_bytes)
                .is_none_or(|bytes| bytes > review_limits.chunks.max_input_bytes) {
            return Err(BatchCode::InvalidLimits.into());
        }
        judge_identity.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let schema = RootObjectSchema::derive(&request.schema, extraction.compiler_limits(),
            extraction_limits.reconciliation, &mut Continue).map_err(|_| BatchCode::Planning)?;
        if schema.requires_source() != (request.grounding == ExtractionBatchGrounding::SourceMembership) {
            return Err(BatchCode::Planning.into());
        }
        options.validate_schema(schema.original_schema()).map_err(|_| BatchCode::Planning)?;
        Ok(Self { extraction, request, judge, judge_identity, judge_limits, options,
            extraction_limits, review_limits, limits, seal: Arc::new(()), claimed: AtomicBool::new(false),
            original: Mutex::new(None) })
    }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { self.extraction.base_execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn request(&self) -> &ExtractionBatchArgs { &self.request }
    pub fn extraction_budget(&self) -> TaskBudget { self.request.budget }
    pub fn judge_budget(&self) -> TaskBudget { self.options.specification.judge_budget }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn compiler_limits(&self) -> CompileLimits { self.extraction.compiler_limits() }
    pub fn source_limits(&self) -> crate::grammar::runtime::SourceRuntimeLimits { self.extraction.source_limits() }
    pub fn source_bytes_limit(&self) -> usize { self.extraction_limits.mapping.mapping.chunks.max_input_bytes }
    pub fn extraction_limits(&self) -> Int8ObjectExtractionMapLimits { self.extraction_limits }
    pub fn review_limits(&self) -> Int8FaithfulnessMapLimits { self.review_limits }
    pub fn semantic_limits(&self) -> SemanticLimits { self.options.limits }
    pub fn options(&self) -> &Int8SemanticOptions { &self.options }
    pub fn limits(&self) -> Int8SemanticObjectDocumentBatchLimits { self.limits }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.extraction.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.extraction.map_document_encoding_limits() }
    pub fn encoding_work(&self) -> Result<Option<SafeBpeWork>, BatchFault> { self.extraction.map_document_encoding_work() }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> { self.extraction.map_document_encoding_workspace_bytes() }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn retained_defaults_bytes(&self) -> Result<u64, BatchFault> {
        (self.request.schema.capacity() as u64).checked_add(std::mem::size_of::<ExtractionBatchArgs>() as u64)
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
    // One factory owns one invocation. A second processor must not refresh
    // native allowances or replace the source retained by a worker still joining.
    fn claim_invocation(&self) -> Result<(), BatchFault> {
        self.claimed.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ()).map_err(|_| BatchCode::Admission.into())
    }
    fn plan<'s, C: DecodeStepControl>(&self, source: &'s str, control: &mut C, fatal: bool)
        -> Result<PreparedInt8SemanticObjectDocument<'s>, BatchItemFailure> {
        checkpoint(control)?;
        if source.is_empty() || source.len() > self.source_bytes_limit() {
            return Err(refusal(BatchCode::DocumentLimit, fatal));
        }
        let extraction = self.extraction.plan_document_with_control(source, &self.request,
            self.extraction_limits, control).map_err(|e| document_failure(e.into(), fatal))?;
        PreparedInt8SemanticObjectDocument::new(extraction, Arc::clone(&self.judge), self.judge_identity.clone(),
            self.judge_limits, self.options.clone(), self.review_limits, control)
            .map_err(|e| document_failure(e, fatal))
    }
    fn prepare<C: DecodeStepControl>(&self, document: BatchDocument<ExtractionDocumentArgs>, control: &mut C)
        -> Result<PreparedInt8SemanticObjectBatchDocument, BatchItemFailure> {
        checkpoint(control)?;
        if document.task_args.is_some() { return Err(BatchItemFailure::reject(BatchCode::InvalidEnvelope)); }
        if document.text.is_empty() || document.text.len() > self.source_bytes_limit() {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        let source = Arc::new(document.text);
        *self.original.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? = Some(Arc::clone(&source));
        let plan = self.plan(&source, control, false)?;
        let expected = plan.preflight_metadata();
        let mut identities = Vec::new();
        identities.try_reserve_exact(plan.execution_identities().len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        for identity in plan.execution_identities() { checkpoint(control)?; identities.push(identity.clone()); }
        let extraction_work = plan.extraction_preflight().planned_work();
        let encoding_work = plan.input_encoding_work().unwrap_or_default();
        if identities.is_empty() || identities.len() > self.extraction_limits.mapping.mapping.chunks.max_chunks
            || plan.source_bytes() != source.len() || plan.extraction_budget() != self.extraction_budget()
            || plan.judge_budget() != self.judge_budget() || plan.input_encoding() != self.document_encoding()
            || plan.max_model_work() != self.options.max_model_work || plan.max_result_bytes() != self.max_result_bytes() {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        drop(plan);
        checkpoint(control)?;
        Ok(PreparedInt8SemanticObjectBatchDocument { source, expected, identities, encoding_work, extraction_work,
            model_work: self.options.max_model_work, max_result_bytes: self.max_result_bytes(),
            mask_node_visits: self.extraction_limits.mapping.mapping.max_mask_visits,
            verification: self.extraction_limits.mapping.verification, seal: Arc::clone(&self.seal) })
    }
    fn verify_prepared(&self, prepared: &PreparedInt8SemanticObjectBatchDocument) -> Result<(), BatchItemFailure> {
        let original = self.original.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        if !Arc::ptr_eq(&self.seal, &prepared.seal)
            || !original.as_ref().is_some_and(|source| Arc::ptr_eq(source, &prepared.source)) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
    fn compare(&self, prepared: &PreparedInt8SemanticObjectBatchDocument,
        plan: &PreparedInt8SemanticObjectDocument<'_>) -> Result<(), BatchItemFailure> {
        self.verify_prepared(prepared)?;
        if plan.preflight_metadata() != prepared.expected
            || plan.execution_identities().len() != prepared.identities.len()
            || plan.execution_identities().zip(&prepared.identities).any(|(a, b)| a != b)
            || plan.max_model_work() != prepared.model_work || plan.max_result_bytes() != prepared.max_result_bytes
            || plan.input_encoding_work().unwrap_or_default() != prepared.encoding_work {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
}

/// Opaque exact preparation; original text is shared, never cloned or decoded
/// again from a caller-controlled saved result.
pub struct PreparedInt8SemanticObjectBatchDocument {
    source: Arc<String>, expected: Int8SemanticObjectDocumentPreflight,
    identities: Vec<ExecutionIdentity>, encoding_work: SafeBpeWork, extraction_work: Int8Work,
    model_work: Int8Work, max_result_bytes: u64, mask_node_visits: u64,
    verification: GroundingBudget, seal: Arc<()>,
}
impl PreparedInt8SemanticObjectBatchDocument {
    pub fn model_work(&self) -> Int8Work { self.model_work }
    pub fn max_result_bytes(&self) -> u64 { self.max_result_bytes }
    pub fn mask_node_visits(&self) -> u64 { self.mask_node_visits }
    pub fn verification_budget(&self) -> GroundingBudget { self.verification }
    pub fn chunk_count(&self) -> usize { self.identities.len() }
    pub fn execution_identities(&self) -> &[ExecutionIdentity] { &self.identities }
}
pub struct Int8SemanticObjectDocumentAdmission<'a> {
    pub identities: &'a [ExecutionIdentity], pub judge_identity: &'a ExecutionIdentity,
    pub model_work: Int8Work, pub extraction_reserved_work: Int8Work,
    pub mask_node_visits: u64, pub mask_limits: MaskWorkLimits, pub verification_budget: GroundingBudget,
    pub kv_reservation_bytes: u64, pub max_result_bytes: u64, pub max_output_tokens: u64,
    pub chunk_count: usize, pub source_bytes: usize, pub extraction_budget: TaskBudget, pub judge_budget: TaskBudget,
    pub extraction_limits: Int8ObjectExtractionMapLimits, pub review_limits: Int8FaithfulnessMapLimits,
    pub semantic_limits: SemanticLimits, pub judge_planning_limits: JudgeLimits,
    pub input_encoding: &'a UntrustedEncoding, pub encoding_work_limits: Option<SafeBpeWorkLimits>,
}
pub trait Int8SemanticObjectDocumentBatchAdmission {
    type Guard;
    fn admit(&mut self, request: Int8SemanticObjectDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure>;
}

pub struct NativeInt8SemanticObjectDocumentBatch<'e, 'w, 'v, A: Int8SemanticObjectDocumentBatchAdmission> {
    compiler: Arc<Int8SemanticObjectDocumentBatchPlanner>, engine: &'e mut StrictInt8Engine<'w>,
    vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>, ledger: Ledger,
}
impl<'e, 'w, 'v, A: Int8SemanticObjectDocumentBatchAdmission> NativeInt8SemanticObjectDocumentBatch<'e, 'w, 'v, A> {
    pub fn new(compiler: Int8SemanticObjectDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::new_shared(Arc::new(compiler), engine, vocabulary, admission)
    }
    pub fn new_shared(compiler: Arc<Int8SemanticObjectDocumentBatchPlanner>, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::new_shared_scheduled(compiler, engine, vocabulary, admission, None)
    }
    pub fn new_shared_scheduled(compiler: Arc<Int8SemanticObjectDocumentBatchPlanner>, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>) -> Result<Self, BatchFault> {
        if let Some(prefill) = prefill { prefill.validate().map_err(|_| BatchCode::InvalidLimits)?; }
        compiler.limits.validate_document(compiler.options.max_model_work, compiler.extraction_limits)?;
        capacity(&compiler, engine).map_err(|failure| failure.fault)?;
        compiler.claim_invocation()?;
        Ok(Self { compiler, engine, vocabulary, admission, prefill, ledger: Ledger::default() })
    }
    pub fn reserved_model_work(&self) -> Int8Work { self.ledger.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.ledger.masks }
    pub fn reserved_verification(&self) -> GroundingBudget { self.ledger.verification }
    pub fn encoding_work(&self) -> Result<Option<SafeBpeWork>, BatchFault> { self.compiler.encoding_work() }
    pub fn is_poisoned(&self) -> bool { self.ledger.failed || !clean(self.engine) }
    pub(crate) fn verify_prepared(&self, prepared: &PreparedInt8SemanticObjectBatchDocument) -> Result<(), BatchItemFailure> {
        self.ledger.ready()?; capacity(&self.compiler, self.engine)?; self.compiler.verify_prepared(prepared)
    }
}
impl<A: Int8SemanticObjectDocumentBatchAdmission> BatchProcessor for NativeInt8SemanticObjectDocumentBatch<'_, '_, '_, A> {
    type Args = ExtractionDocumentArgs;
    type Prepared = PreparedInt8SemanticObjectBatchDocument;
    type Output = GuardedOutput<Int8SemanticObjectDocumentRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.ready()?; self.ledger.failed = true;
        let result = (|| {
            checkpoint(control)?; capacity(&self.compiler, self.engine)?;
            self.ledger.totals(&self.compiler)?;
            let prepared = self.compiler.prepare(document, control)?;
            checkpoint(control)?; Ok(prepared)
        })();
        if clean(self.engine) && !result.as_ref().is_err_and(|e: &BatchItemFailure| e.stop) { self.ledger.failed = false; }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.model_work(); BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.ledger.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        if let Err(error) = self.verify_prepared(&prepared) { self.ledger.failed = true; return Err(error); }
        self.ledger.begin(&self.compiler, context)?;
        let result = (|| {
            checkpoint(control)?;
            let kv = capacity(&self.compiler, self.engine)?;
            let doubled = prepared.encoding_work.checked_add(prepared.encoding_work)
                .ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
            Int8SemanticEncoding::from_work(self.compiler.document_encoding(), doubled)
                .map_err(|_| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
            let plan = self.compiler.plan(&prepared.source, control, true)?;
            self.compiler.compare(&prepared, &plan)?;
            let plan = plan.with_prior_preparation_encoding_work(prepared.encoding_work)
                .map_err(|e| document_failure(e, true))?;
            let expected = plan.preflight_metadata();
            plan.preflight_with_control(&prepared.identities, self.engine, control).map_err(|e| document_failure(e, true))?;
            let tokens = (prepared.chunk_count() as u64).checked_mul(u64::from(self.compiler.extraction_budget().max_output_tokens))
                .ok_or_else(|| BatchItemFailure::fatal(BatchCode::Admission))?;
            let (admitted, guard) = self.admission.admit(Int8SemanticObjectDocumentAdmission {
                identities: &prepared.identities, judge_identity: self.compiler.judge_identity(), model_work: prepared.model_work,
                extraction_reserved_work: prepared.extraction_work, mask_node_visits: prepared.mask_node_visits,
                mask_limits: self.compiler.extraction_limits.mapping.mapping.mask_limits, verification_budget: prepared.verification,
                kv_reservation_bytes: kv, max_result_bytes: prepared.max_result_bytes, max_output_tokens: tokens,
                chunk_count: prepared.chunk_count(), source_bytes: prepared.source.len(), extraction_budget: self.compiler.extraction_budget(),
                judge_budget: self.compiler.judge_budget(), extraction_limits: self.compiler.extraction_limits,
                review_limits: self.compiler.review_limits, semantic_limits: self.compiler.semantic_limits(),
                judge_planning_limits: self.compiler.judge_planning_limits(), input_encoding: self.compiler.document_encoding(),
                encoding_work_limits: self.compiler.encoding_work_limits(),
            })?;
            checkpoint(control)?;
            if admitted != prepared.identities { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
            let result = self.compiler.extraction.base_planner().with_map_document_encoding_work(|used, total|
                plan.execute_with_invocation_encoding_work(&admitted, self.engine, self.vocabulary,
                    self.prefill, used, total, control)).map_err(BatchItemFailure::fatal)?;
            let output = result.map_err(|e| document_failure(e, true))?;
            expected.verify_completed_with_control(&output, control).map_err(|e| document_failure(e, true))?;
            capacity(&self.compiler, self.engine)?; checkpoint(control)?;
            Ok(GuardedOutput::new(output, guard))
        })();
        match result { Ok(output) => { self.ledger.failed = false; Ok(output) }, Err(mut error) => { error.stop = true; Err(error) } }
    }
}

struct Ledger { work: Int8Work, masks: u64, verification: GroundingBudget, sequence: u64, failed: bool }
impl Default for Ledger {
    fn default() -> Self { Self { work: Int8Work::default(), masks: 0, sequence: 0, failed: false,
        verification: GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 } } }
}
impl Ledger {
    fn ready(&self) -> Result<(), BatchItemFailure> {
        if self.failed { Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)) } else { Ok(()) }
    }
    fn totals(&self, compiler: &Int8SemanticObjectDocumentBatchPlanner) -> Result<(Int8Work, u64, GroundingBudget), BatchItemFailure> {
        let fail = || BatchItemFailure::fatal(BatchCode::WorkLimit);
        let work = self.work.checked_add(compiler.options.max_model_work).ok()
            .filter(|&w| super::fits(w, compiler.limits.max_model_work)).ok_or_else(fail)?;
        let masks = self.masks.checked_add(compiler.extraction_limits.mapping.mapping.max_mask_visits)
            .filter(|&n| n <= compiler.limits.max_mask_node_visits).ok_or_else(fail)?;
        let verification = add_verification(self.verification, compiler.extraction_limits.mapping.verification)
            .filter(|&v| verification_fits(v, compiler.limits.max_verification)).ok_or_else(fail)?;
        Ok((work, masks, verification))
    }
    fn begin(&mut self, compiler: &Int8SemanticObjectDocumentBatchPlanner, context: BatchRequestContext) -> Result<(), BatchItemFailure> {
        self.ready()?; self.failed = true;
        if context.request_seq <= self.sequence || context.epoch == 0 || context.input_line == 0 {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let (work, masks, verification) = self.totals(compiler)?;
        self.work = work; self.masks = masks; self.verification = verification; self.sequence = context.request_seq; Ok(())
    }
}
fn capacity(compiler: &Int8SemanticObjectDocumentBatchPlanner, engine: &StrictInt8Engine<'_>) -> Result<u64, BatchItemFailure> {
    let fail = || BatchItemFailure::fatal(BatchCode::Admission);
    if !clean(engine) || engine.profile() != STRICT_INT8_PROFILE
        || engine.kv_cache().capacity_positions() < compiler.extraction_limits.mapping.mapping.chunks.context_tokens
        || engine.kv_cache().capacity_positions() < compiler.review_limits.chunks.context_tokens { return Err(fail()); }
    for identity in [compiler.base_execution_identity(), compiler.judge_identity()] {
        constrained_int8::check_profile(identity).map_err(|_| fail())?;
        constrained_int8::check_model(identity, engine.artifact_identity()).map_err(|_| fail())?;
    }
    let memory = Int8MemoryRequirement::for_context(engine.kv_cache().capacity_positions()).map_err(|_| fail())?;
    if memory.kv_bytes > compiler.extraction_budget().max_kv_bytes || memory.kv_bytes > compiler.judge_budget().max_kv_bytes { return Err(fail()); }
    Ok(memory.kv_bytes)
}
fn clean(engine: &StrictInt8Engine<'_>) -> bool { !engine.is_poisoned() && engine.kv_cache().all_slots_have_len(0) }
fn verification_fits(a: GroundingBudget, b: GroundingBudget) -> bool {
    a.max_fields <= b.max_fields && a.max_matches <= b.max_matches && a.max_scan_steps <= b.max_scan_steps
}
fn add_verification(a: GroundingBudget, b: GroundingBudget) -> Option<GroundingBudget> {
    Some(GroundingBudget { max_fields: a.max_fields.checked_add(b.max_fields)?,
        max_matches: a.max_matches.checked_add(b.max_matches)?, max_scan_steps: a.max_scan_steps.checked_add(b.max_scan_steps)? })
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), BatchItemFailure> {
    control.prefill_checkpoint(0).map_or(Ok(()), |cause| Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))))
}
struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
fn refusal(code: BatchCode, fatal: bool) -> BatchItemFailure { if fatal { BatchItemFailure::fatal(code) } else { BatchItemFailure::reject(code) } }
fn document_failure(error: Int8SemanticObjectDocumentError, fatal: bool) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    use crate::tasks::{extract::{object_reconcile::RootObjectError as Root,
        semantic::{SemanticError, int8::Int8SemanticError as Semantic}},
        judge::quantized::faithfulness_map::Int8FaithfulnessMapError as Review};
    use Int8SemanticObjectDocumentError as E;
    let code = match error {
        E::Contract => BatchCode::Planning,
        E::WorkBudget | E::OutputBudget => BatchCode::WorkLimit,
        E::Accounting => BatchCode::InvalidExecution, E::Serialization => BatchCode::Serialization,
        E::Extraction(Int8ObjectExtractionMapError::Map(error)) => source_map_code(error),
        E::Extraction(Int8ObjectExtractionMapError::Admission) => BatchCode::Admission,
        E::Extraction(Int8ObjectExtractionMapError::Reconciliation(error)) => match error {
            Root::InvalidLimits => BatchCode::InvalidLimits, Root::Schema => BatchCode::Planning,
            Root::Limit => BatchCode::WorkLimit, Root::Allocation => BatchCode::Allocation,
            Root::Serialization => BatchCode::Serialization, _ => BatchCode::Execution,
        },
        E::Semantic(error) => match error {
            Semantic::Contract => BatchCode::Planning, Semantic::WorkBudget => BatchCode::WorkLimit,
            Semantic::Accounting => BatchCode::InvalidExecution,
            Semantic::Extraction(error) => extraction_code(error),
            Semantic::Judge(error) => judge_code(error),
            Semantic::Semantic(SemanticError::Limit(_)) => BatchCode::WorkLimit,
            Semantic::Semantic(SemanticError::AllocationRefused) => BatchCode::Allocation,
            Semantic::Semantic(SemanticError::Serialization) => BatchCode::Serialization,
            Semantic::Semantic(SemanticError::Contract(_)) => BatchCode::Planning,
            Semantic::Semantic(SemanticError::Extraction(error)) => raw_extraction_code(error),
            Semantic::Semantic(SemanticError::Judge(error)) => judge_code(error.into()),
            Semantic::Cancelled(_) => BatchCode::InvalidExecution,
        },
        E::JudgeMap(error) => match error {
            Review::Limits => BatchCode::InvalidLimits, Review::EmptySource => BatchCode::DocumentLimit,
            Review::Work | Review::Output => BatchCode::WorkLimit, Review::Admission => BatchCode::Admission,
            Review::Allocation => BatchCode::Allocation, Review::Serialization => BatchCode::Serialization,
            Review::Chunk(error) => chunk_code(error), Review::Judge(error) => judge_code(error),
            Review::Aggregation(_) => BatchCode::Execution,
        },
        E::Cancelled(_) => BatchCode::InvalidExecution,
    };
    refusal(code, fatal || matches!(code, BatchCode::InvalidLimits | BatchCode::InvalidExecution
        | BatchCode::Admission | BatchCode::Allocation | BatchCode::Serialization))
}
fn chunk_code(error: crate::tasks::mapreduce::MapReduceError) -> BatchCode {
    use crate::tasks::mapreduce::MapReduceError as E;
    match error {
        E::InputBudget => BatchCode::DocumentLimit,
        E::ChunkBudget | E::TokenBudget | E::TokenizerBudget => BatchCode::WorkLimit,
        E::AllocationRefused => BatchCode::Allocation, E::InvalidLimits => BatchCode::InvalidLimits,
        E::Tokenizer => BatchCode::Planning, _ => BatchCode::InvalidExecution,
    }
}
fn source_map_code(error: crate::tasks::source_planning::quantized::long::Int8SourceMapError) -> BatchCode {
    use crate::tasks::{mapreduce::ExecutionError as Reduction,
        source_planning::quantized::long::Int8SourceMapError as E};
    match error {
        E::InvalidLimits => BatchCode::InvalidLimits, E::EmptySource => BatchCode::DocumentLimit,
        E::WorkLimit => BatchCode::WorkLimit, E::Admission => BatchCode::Admission,
        E::Allocation => BatchCode::Allocation, E::Chunk(error) => chunk_code(error),
        E::Source(error) | E::Reduction(Reduction::Task { source: error, .. }) => source_code(error),
        E::Reduction(error) => match error {
            Reduction::WorkBudget | Reduction::ValueBudget | Reduction::LiveValueBudget
                | Reduction::TotalValueBudget | Reduction::ResultBudget => BatchCode::WorkLimit,
            Reduction::AllocationRefused => BatchCode::Allocation,
            Reduction::InvalidLimits | Reduction::InvalidPolicy => BatchCode::InvalidLimits,
            Reduction::EmptySource => BatchCode::DocumentLimit,
            Reduction::Serialization => BatchCode::Serialization,
            Reduction::Checkpoint(error) => chunk_code(error), _ => BatchCode::InvalidExecution,
        },
    }
}
fn source_code(error: crate::tasks::source_planning::quantized::Int8SourceError) -> BatchCode {
    use crate::tasks::source_planning::{SourcePlanningError as Planning, quantized::Int8SourceError as E};
    match error {
        E::Planning(Planning::InputBudget) => BatchCode::DocumentLimit,
        E::Planning(Planning::ContextBudget | Planning::OutputBudget) => BatchCode::WorkLimit,
        E::Planning(Planning::AllocationRefused) => BatchCode::Allocation,
        E::Planning(Planning::Serialization) => BatchCode::Serialization,
        E::Planning(Planning::Extraction(error)) => raw_extraction_code(error),
        E::Planning(_) => BatchCode::Planning, E::Extraction(error) => extraction_code(error),
        E::Cancelled(_) | E::InvalidResult => BatchCode::InvalidExecution,
    }
}
fn extraction_code(error: crate::tasks::extract::quantized::Int8ExtractError) -> BatchCode {
    use crate::tasks::extract::quantized::Int8ExtractError as E;
    use crate::native_engine::constrained_int8::Int8JsonError as Native;
    match error { E::Extraction(error) => raw_extraction_code(error),
        E::Identity | E::Native(Native::ModelIdentity) => BatchCode::Admission,
        E::Native(Native::Decode(error)) => decode_code(error),
        E::Native(Native::Native(error)) => native_code(error),
        E::Native(Native::WorkMismatch) => BatchCode::InvalidExecution }
}
fn raw_extraction_code(error: crate::tasks::extract::ExtractError) -> BatchCode {
    use crate::tasks::extract::ExtractError as E;
    match error {
        E::Contract("source encoding work budget exceeded" | "source encoding byte budget exceeded"
            | "source token budget exceeded") | E::OutputBudgetExceeded => BatchCode::WorkLimit,
        E::AllocationRefused => BatchCode::Allocation, E::Serialization => BatchCode::Serialization,
        E::Contract(_) | E::Schema(_) => BatchCode::Planning,
        E::Tokenizer | E::InvalidResult => BatchCode::InvalidExecution, E::Decode(error) => decode_code(error),
    }
}
fn judge_code(error: crate::tasks::judge::quantized::Int8JudgeError) -> BatchCode {
    use crate::{tasks::judge::{JudgeError as Planning, quantized::Int8JudgeError as E},
        native_engine::strict_int8::scoring::Int8ScoringError as Scoring};
    match error {
        E::WorkBudget | E::Task(Planning::Limit(_)) => BatchCode::WorkLimit,
        E::Task(Planning::AllocationRefused) => BatchCode::Allocation,
        E::Task(Planning::Serialization) => BatchCode::Serialization,
        E::Task(Planning::Contract(_)) => BatchCode::Planning, E::Identity => BatchCode::Admission,
        E::Accounting | E::Cancelled(_) => BatchCode::InvalidExecution,
        E::Native(error) | E::Scoring(Scoring::Native(error)) => native_code(error),
        E::Scoring(Scoring::OutputBudget) => BatchCode::WorkLimit,
        E::Scoring(Scoring::Allocation) => BatchCode::Allocation, _ => BatchCode::Execution,
    }
}
fn native_code(error: crate::native_engine::strict_int8::StrictInt8Error) -> BatchCode {
    use crate::native_engine::strict_int8::StrictInt8Error as E;
    match error {
        E::Context | E::Work => BatchCode::WorkLimit, E::Memory => BatchCode::Admission,
        E::Allocation => BatchCode::Allocation, _ => BatchCode::Execution,
    }
}
fn decode_code(error: crate::native_engine::constrained::JsonDecodeError) -> BatchCode {
    use crate::{native_engine::constrained::JsonDecodeError as E, grammar::mask::MaskOracleError as Mask};
    match error {
        E::BudgetExceeded(_) | E::Mask(Mask::WorkCounterOverflow | Mask::WorkBudgetExceeded { .. }) => BatchCode::WorkLimit,
        E::AllocationRefused | E::Mask(Mask::AllocationRefused) => BatchCode::Allocation,
        E::EngineAlreadyPrimed | E::IllegalTransition => BatchCode::InvalidExecution,
        _ => BatchCode::Execution,
    }
}

#[cfg(test)] mod tests;
