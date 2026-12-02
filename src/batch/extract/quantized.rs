//! Raw-schema/source extraction on the resident native INT8 NDJSON path.
//!
//! The existing task compiler and constrained decoder own grammar validity,
//! exact decimal JSON and source-occurrence evidence. This adapter owns only
//! corpus admission/lifetime: no new sampler, model loader, runtime or retry.
//! Artifact activation and model-quality certification remain host obligations.

use super::*;
use crate::{
    native_engine::{
        constrained_int8::{self, Int8JsonBudget, Int8JsonError},
        strict_int8::{Int8RunBudget, Int8Work, StrictInt8Engine, StrictInt8Error, STRICT_INT8_PROFILE,
            prefill::Int8PrefillLimits},
    },
    tasks::extract::quantized::{Int8ExtractError, Int8ExtractPlan, Int8ExtractRun, INT8_EXTRACT_VERSION},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

/// Complete-document schema extraction with shared native and reduction budgets.
pub mod long;

/// Owns the shared prompt compiler privately; no eager planner/plan conversion
/// or Deref can route a quantized identity through BF16 execution.
pub struct Int8ExtractionBatchPlanner {
    compiler: ExtractionBatchPlanner,
    document_encoding: UntrustedEncoding,
    map_encoding: Option<long::MapEncoding>,
}
pub struct PreparedInt8BatchExtraction {
    plan: Int8ExtractPlan,
    task: TaskPlan,
    source: SourceDocument,
}
impl Int8ExtractionBatchPlanner {
    /// Template/tokenizer-bound factory identity, not a prepared item identity.
    /// Durable hosts freeze this actual compiler binding along with its recipe.
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { &self.compiler.identity }
    /// Fixed defaults are inspected before a resident semantic factory accepts
    /// private input. Its wrapper owns and rejects every per-record override.
    pub(crate) fn shared_default_budget(&self) -> Result<TaskBudget, BatchFault> {
        let budget = self.compiler.defaults.as_ref().ok_or(BatchCode::InvalidLimits)?.budget;
        budget.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let ceiling = self.compiler.ceiling;
        if budget.max_input_tokens > ceiling.max_input_tokens
            || budget.max_output_tokens > ceiling.max_output_tokens
            || budget.max_output_bytes > ceiling.max_output_bytes
            || budget.max_grammar_states > ceiling.max_grammar_states
            || budget.max_kv_bytes > ceiling.max_kv_bytes {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(budget)
    }
    pub(crate) fn shared_default_schema(&self) -> Result<(&str, CompileLimits, ExtractionBatchGrounding), BatchFault> {
        self.compiler.defaults.as_ref().map(|defaults|
            (defaults.schema.as_str(), self.compiler.compiler_limits, defaults.grounding))
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
    pub fn pinned(controls: &TemplateControlIds, eos: u32, identity: ExecutionIdentity,
        ceiling: TaskBudget, compiler_limits: CompileLimits, source_limits: SourceRuntimeLimits,
        defaults: Option<ExtractionBatchArgs>) -> Result<Self, BatchFault> {
        Ok(Self { compiler: ExtractionBatchPlanner::pinned_for_backend(controls, eos, identity,
            ceiling, compiler_limits, source_limits, defaults, ExtractionBackend::Int8)?,
            document_encoding: UntrustedEncoding::ByteFallback, map_encoding: None })
    }
    /// Fix one schema/source encoding for an ordered resident stream. Every
    /// record spends one allowance across BOTH untrusted segments. The host
    /// admits its transient workspace before reading or preparing any record.
    /// Complete-document chunk planners additionally require an explicitly
    /// admitted invocation ledger through `with_map_document_encoding`.
    pub fn with_document_encoding(mut self, policy: UntrustedEncoding) -> Result<Self, BatchFault> {
        policy.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.require_byte_encoding()?;
        self.document_encoding = policy;
        Ok(self)
    }
    pub fn document_encoding(&self) -> &UntrustedEncoding { &self.document_encoding }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> {
        match &self.document_encoding {
            UntrustedEncoding::ByteFallback => Ok(0),
            UntrustedEncoding::SafeBpeV1(limits) => limits.requirements()
                .map(|required| required.workspace_bytes).map_err(|_| BatchCode::InvalidLimits.into()),
        }
    }
    pub(crate) fn require_byte_encoding(&self) -> Result<(), BatchFault> {
        if self.document_encoding != UntrustedEncoding::ByteFallback {
            return Err(BatchCode::Admission.into());
        }
        Ok(())
    }
    /// Observe the caller's SAME control before and after bounded schema/source
    /// preparation, through encoding and source-index construction. No fresh
    /// quota/deadline or no-op control is constructed.
    pub fn prepare_with_control<C: DecodeStepControl>(&self, document: BatchDocument<ExtractionBatchArgs>,
        control: &mut C) -> Result<PreparedInt8BatchExtraction, BatchItemFailure> {
        self.prepare_with_document_encoding(document, &self.document_encoding, control)
    }
    pub fn prepare(&self, document: BatchDocument<ExtractionBatchArgs>) -> Result<PreparedInt8BatchExtraction, BatchItemFailure> {
        self.require_byte_encoding().map_err(BatchItemFailure::reject)?;
        let input = self.compiler.prepare_input(document).map_err(planning_fault)?;
        self.prepare_from_input(input, &mut || None)
    }
    /// Explicit one-request encoding; schema and document spend one cumulative
    /// tokenizer allowance and actual tokens determine the native work bound.
    /// The caller admits the policy's workspace before preparation. A configured
    /// stream cannot substitute another policy or renew budgets between segments.
    pub fn prepare_with_document_encoding<C: DecodeStepControl>(&self,
        document: BatchDocument<ExtractionBatchArgs>, policy: &UntrustedEncoding, control: &mut C,
    ) -> Result<PreparedInt8BatchExtraction, BatchItemFailure> {
        preparation_checkpoint(control)?;
        if self.map_encoding.is_some()
            || (self.document_encoding != UntrustedEncoding::ByteFallback && policy != self.document_encoding()) {
            return Err(BatchItemFailure::reject(BatchCode::Admission));
        }
        let input = self.compiler.prepare_input_with_encoding(document, policy,
            &mut || control.prefill_checkpoint(0)).map_err(planning_fault)?;
        let result = self.prepare_from_input(input, &mut || control.prefill_checkpoint(0))?;
        preparation_checkpoint(control)?;
        Ok(result)
    }
    /// Retained execution owns one invocation ledger across all preparation,
    /// including rejected records and reconstruction. Tightened remaining work
    /// governs admission without changing the fixed policy in successful plans.
    pub(crate) fn prepare_with_invocation_encoding_work<C: DecodeStepControl>(&self,
        document: BatchDocument<ExtractionBatchArgs>, used: &mut SafeBpeWork,
        total: Option<SafeBpeWorkLimits>, control: &mut C,
    ) -> Result<PreparedInt8BatchExtraction, BatchItemFailure> {
        let effective = match (self.document_encoding(), total) {
            (UntrustedEncoding::ByteFallback, None) if *used == SafeBpeWork::default() =>
                return self.prepare_with_control(document, control),
            (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
                preparation_checkpoint(control)?;
                UntrustedEncoding::SafeBpeV1(total.remaining_call(*used, *call)
                    .map_err(|_| BatchItemFailure::fatal(BatchCode::WorkLimit))?)
            }
            _ => return Err(BatchItemFailure::fatal(BatchCode::Admission)),
        };
        let mut work = SafeBpeWork::default();
        let input = self.compiler.prepare_input_with_encoding_budget(document,
            self.document_encoding(), &effective, &mut work, &mut || control.prefill_checkpoint(0));
        // Failed/cancelled preparation still consumes every completed unit.
        *used = used.checked_add(work).ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
        let input = input.map_err(planning_fault)?;
        let result = self.prepare_from_input(input, &mut || control.prefill_checkpoint(0))?;
        preparation_checkpoint(control)?;
        Ok(result)
    }
    fn prepare_from_input<F: FnMut() -> Option<DecodeCancellationKind>>(&self,
        input: ExtractionInput, checkpoint: &mut F) -> Result<PreparedInt8BatchExtraction, BatchItemFailure> {
        let ExtractionInput { task, source, schema, options, grounded, encoding, .. } = input;
        let c = &self.compiler;
        let plan = Int8ExtractPlan::from_builtin_with_encoding_control(&task, &schema, options, c.compiler_limits,
            &c.controls, grounded.then_some((&source, c.source_limits)), "extract-v1", c.identity.clone(),
            &encoding, checkpoint)
            .map_err(planning_failure)?;
        Ok(PreparedInt8BatchExtraction { plan, task, source })
    }
}
impl PreparedInt8BatchExtraction {
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.plan.execution_identity() }
    pub fn extraction_plan(&self) -> &Int8ExtractPlan { &self.plan }
    /// Select the complete legal-row head before admission while retaining the
    /// exact original task/schema/source for later correlated field reviews.
    /// The executable seals the strategy and row ceiling into its identity;
    /// an existing full-head admission can never authorize this preparation.
    pub fn with_selected_rows(mut self,
        limits: crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits)
        -> Result<Self, Int8ExtractError> {
        self.plan = self.plan.with_selected_rows(limits)?;
        Ok(self)
    }
    /// Transfer the exact sealed executable to a single-request host without
    /// copying tokens, recompiling a grammar or changing admission identity.
    /// The plan owns its source binding; the extra inspection copies can drop.
    pub fn into_extraction_plan(self) -> Int8ExtractPlan { self.plan }
    pub fn task_plan(&self) -> &TaskPlan { &self.task }
    pub fn source(&self) -> &SourceDocument { &self.source }
    pub fn planned_work(&self) -> Int8Work { self.plan.planned_work() }
    pub fn verify_identity(&self, admitted: &ExecutionIdentity) -> Result<(), Int8ExtractError> {
        self.plan.verify_identity(admitted)
    }
    fn budget(&self, masks: ExtractionMaskBudget) -> Int8JsonBudget {
        let work = self.planned_work();
        Int8JsonBudget { native: Int8RunBudget::exact(work), json: JsonWorkBudget {
            max_forward_positions: work.forward_positions, max_projected_logits: work.projected_logits,
            max_kv_bytes: self.task.ir().budget().max_kv_bytes,
            max_total_mask_node_visits: masks.max_visits_per_item, mask_limits: masks.per_mask,
        } }
    }
}

/// The host additionally admits resident weights, RoPE/activation/logit rails,
/// vocabulary, source/grammar plans, allocator slack and batch-event staging.
/// These quantities are reservation inputs, never an observed RSS assertion.
pub struct Int8ExtractionAdmission<'a> {
    pub identity: &'a ExecutionIdentity,
    pub model_work: Int8Work,
    pub mask_node_visits: u64,
    pub mask_limits: MaskWorkLimits,
    pub kv_reservation_bytes: u64,
    /// The complete Int8ExtractRun, including all source-occurrence evidence.
    pub max_result_bytes: u64,
}
pub trait Int8ExtractionBatchAdmission {
    type Guard;
    fn admit(&mut self, request: Int8ExtractionAdmission<'_>)
        -> Result<(ExecutionIdentity, Self::Guard), BatchItemFailure>;
}
#[derive(Clone, Copy, Debug)]
pub struct Int8ExtractionBatchLimits {
    pub max_model_work: Int8Work,
    pub masks: ExtractionMaskBudget,
}
impl Int8ExtractionBatchLimits {
    pub(crate) fn validate(self) -> Result<(), BatchFault> {
        let w = self.max_model_work; let m = self.masks;
        if w.forward_positions == 0 || w.projected_logits == 0 || w.attention_pairs == 0
            || w.projections.dot_products == 0 || w.projections.multiply_accumulates == 0
            || m.per_mask.max_trie_node_visits == 0 || m.per_mask.checkpoint_interval_nodes == 0
            || m.max_visits_per_item == 0 || m.max_visits_per_run < m.max_visits_per_item {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(())
    }
}

pub struct NativeInt8ExtractionBatch<'e, 'weights, 'v, A: Int8ExtractionBatchAdmission> {
    compiler: Int8ExtractionBatchPlanner,
    driver: NativeDriver<'e, 'weights, 'v>,
    admission: A,
    run: RunState,
}
impl<'e, 'weights, 'v, A: Int8ExtractionBatchAdmission> NativeInt8ExtractionBatch<'e, 'weights, 'v, A> {
    pub fn new(compiler: Int8ExtractionBatchPlanner, engine: &'e mut StrictInt8Engine<'weights>,
        vocabulary: &'v ExtractionVocabulary, admission: A, limits: Int8ExtractionBatchLimits) -> Result<Self, BatchFault> {
        limits.validate()?;
        if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) {
            return Err(BatchCode::InvalidExecution.into());
        }
        Ok(Self { compiler, driver: NativeDriver { engine, vocabulary, prefill: None }, admission, run: RunState::new(limits) })
    }
    /// Bound prompt morsels without changing exact schema/source finalization
    /// or renewing any native and grammar-mask work at record boundaries.
    pub fn new_layer_major(compiler: Int8ExtractionBatchPlanner, engine: &'e mut StrictInt8Engine<'weights>,
        vocabulary: &'v ExtractionVocabulary, admission: A, limits: Int8ExtractionBatchLimits,
        prefill: Int8PrefillLimits) -> Result<Self, BatchFault> {
        prefill.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let mut processor = Self::new(compiler, engine, vocabulary, admission, limits)?;
        processor.driver.prefill = Some(prefill);
        Ok(processor)
    }
    pub fn reserved_model_work(&self) -> Int8Work { self.run.reserved }
    pub fn reserved_mask_visits(&self) -> u64 { self.run.mask_visits }
    pub fn is_poisoned(&self) -> bool { self.run.failed || !self.driver.clean() }
    pub(crate) fn prepare_with_invocation_encoding_work<C: DecodeStepControl>(&mut self,
        document: BatchDocument<ExtractionBatchArgs>, used: &mut SafeBpeWork,
        total: Option<SafeBpeWorkLimits>, control: &mut C,
    ) -> Result<PreparedInt8BatchExtraction, BatchItemFailure> {
        self.run.ready()?;
        self.run.failed = true;
        let result = (|| {
            let prepared = self.compiler.prepare_with_invocation_encoding_work(document, used, total, control)?;
            preflight(&prepared, &self.driver)?;
            Ok(prepared)
        })();
        if !result.as_ref().is_err_and(|e: &BatchItemFailure| e.stop) { self.run.failed = false; }
        result
    }
}
impl<A: Int8ExtractionBatchAdmission> BatchProcessor for NativeInt8ExtractionBatch<'_, '_, '_, A> {
    type Args = ExtractionBatchArgs;
    type Prepared = PreparedInt8BatchExtraction;
    type Output = GuardedOutput<Int8ExtractRun, A::Guard>;
    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.run.ready()?;
        // An unwind even during source/grammar compilation closes this adapter.
        self.run.failed = true;
        let result = (|| {
            let prepared = self.compiler.prepare(document)?;
            preflight(&prepared, &self.driver)?;
            Ok(prepared)
        })();
        if !result.as_ref().is_err_and(|e: &BatchItemFailure| e.stop) { self.run.failed = false; }
        result
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>,
        control: &mut C) -> Result<Self::Prepared, BatchItemFailure> {
        self.run.ready()?;
        self.run.failed = true;
        let result = (|| {
            let prepared = self.compiler.prepare_with_control(document, control)?;
            preflight(&prepared, &self.driver)?;
            Ok(prepared)
        })();
        if !result.as_ref().is_err_and(|e: &BatchItemFailure| e.stop) { self.run.failed = false; }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let w = prepared.planned_work();
        BatchWork { forward_positions: w.forward_positions, projected_logits: w.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.run.failed = true;
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        execute_admitted(prepared, &mut self.driver, &mut self.admission, &mut self.run, context, control)
    }
}

// Atomic, checked and nonrefundable model+mask reservations. Epoch changes
// never reset the whole-run ceiling. No public reset or mutable ledger view.
struct RunState {
    limits: Int8ExtractionBatchLimits, reserved: Int8Work, mask_visits: u64,
    last_sequence: u64, failed: bool,
}
impl RunState {
    fn new(limits: Int8ExtractionBatchLimits) -> Self {
        Self { limits, reserved: Int8Work::default(), mask_visits: 0, last_sequence: 0, failed: false }
    }
    fn ready(&self) -> Result<(), BatchItemFailure> {
        if self.failed { Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)) } else { Ok(()) }
    }
    fn begin(&mut self, work: Int8Work, context: BatchRequestContext) -> Result<(), BatchItemFailure> {
        self.ready()?; self.failed = true;
        if context.request_seq <= self.last_sequence || context.epoch == 0 || context.input_line == 0 {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let sum = add_work(self.reserved, work).filter(|sum| fits(*sum, self.limits.max_model_work))
            .ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
        let masks = self.mask_visits.checked_add(self.limits.masks.max_visits_per_item)
            .filter(|&sum| sum <= self.limits.masks.max_visits_per_run)
            .ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
        self.reserved = sum; self.mask_visits = masks; self.last_sequence = context.request_seq;
        Ok(())
    }
}
fn add_work(a: Int8Work, b: Int8Work) -> Option<Int8Work> {
    Some(Int8Work { forward_positions: a.forward_positions.checked_add(b.forward_positions)?,
        projected_logits: a.projected_logits.checked_add(b.projected_logits)?,
        attention_pairs: a.attention_pairs.checked_add(b.attention_pairs)?,
        projections: a.projections.checked_add(b.projections).ok()? })
}
fn fits(work: Int8Work, ceiling: Int8Work) -> bool {
    work.forward_positions <= ceiling.forward_positions && work.projected_logits <= ceiling.projected_logits
        && work.attention_pairs <= ceiling.attention_pairs && work.projections.fits(ceiling.projections)
}

// Private lifecycle seam for fault injection, not a public fake-native driver.
trait Driver {
    fn capacity(&self) -> usize;
    fn clean(&self) -> bool;
    fn execute<C: DecodeStepControl>(&mut self, prepared: &PreparedInt8BatchExtraction,
        identity: &ExecutionIdentity, budget: Int8JsonBudget, control: &mut C) -> Result<Int8ExtractRun, Int8ExtractError>;
}
struct NativeDriver<'e, 'weights, 'v> {
    engine: &'e mut StrictInt8Engine<'weights>, vocabulary: &'v ExtractionVocabulary,
    prefill: Option<Int8PrefillLimits>,
}
impl Driver for NativeDriver<'_, '_, '_> {
    fn capacity(&self) -> usize { self.engine.kv_cache().capacity_positions() }
    fn clean(&self) -> bool { !self.engine.is_poisoned() && self.engine.kv_cache().all_slots_have_len(0) }
    fn execute<C: DecodeStepControl>(&mut self, prepared: &PreparedInt8BatchExtraction,
        identity: &ExecutionIdentity, budget: Int8JsonBudget, control: &mut C) -> Result<Int8ExtractRun, Int8ExtractError> {
        // This rechecks the actual materialized model and vocabulary BEFORE
        // opening the native session. Finalization and its last cancellation
        // checkpoint happen inside that same session's lifetime.
        match self.prefill {
            Some(prefill) => prepared.plan.execute_layer_major(
                self.engine, identity, self.vocabulary, budget, prefill, control),
            None => prepared.plan.execute(self.engine, identity, self.vocabulary, budget, control),
        }
    }
}
fn preflight(prepared: &PreparedInt8BatchExtraction, driver: &impl Driver) -> Result<u64, BatchItemFailure> {
    if !driver.clean() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
    let capacity = u64::try_from(driver.capacity()).map_err(|_| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
    let bytes = capacity.checked_mul(KV_BYTES_PER_TOKEN as u64)
        .ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
    if prepared.planned_work().forward_positions > capacity || bytes > prepared.task.ir().budget().max_kv_bytes {
        return Err(BatchItemFailure::reject(BatchCode::Admission));
    }
    Ok(bytes)
}
fn execute_admitted<D: Driver, A: Int8ExtractionBatchAdmission, C: DecodeStepControl>(
    prepared: PreparedInt8BatchExtraction, driver: &mut D, admission: &mut A,
    run: &mut RunState, context: BatchRequestContext, control: &mut C,
) -> Result<GuardedOutput<Int8ExtractRun, A::Guard>, BatchItemFailure> {
    let work = prepared.planned_work(); run.begin(work, context)?;
    let outcome = (|| {
        if let Some(cause) = control.checkpoint(0) { return Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))); }
        let kv_reservation_bytes = preflight(&prepared, driver)?;
        let masks = run.limits.masks;
        let (identity, guard) = admission.admit(Int8ExtractionAdmission {
            identity: prepared.execution_identity(), model_work: work,
            mask_node_visits: masks.max_visits_per_item, mask_limits: masks.per_mask,
            kv_reservation_bytes, max_result_bytes: prepared.plan.max_result_bytes(),
        })?;
        prepared.verify_identity(&identity).map_err(execution_failure)?;
        if let Some(cause) = control.checkpoint(0) { return Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))); }
        let result = driver.execute(&prepared, &identity, prepared.budget(masks), control).map_err(execution_failure)?;
        if !valid_result(&prepared, &result, masks.max_visits_per_item) {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        if let Some(cause) = control.checkpoint(result.result.output.token_ids.len()) {
            return Err(BatchItemFailure::fatal(BatchFault::cancelled(cause)));
        }
        Ok(GuardedOutput::new(result, guard))
    })();
    match outcome {
        Ok(output) if driver.clean() => { run.failed = false; Ok(output) }
        Ok(_) => Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)),
        Err(mut failure) => {
            // Native mask/schema/validation failure may poison the engine even
            // when its error is normally a recoverable per-item refusal.
            if !driver.clean() { failure.stop = true; }
            if !failure.stop { run.failed = false; }
            Err(failure)
        }
    }
}
fn valid_result(prepared: &PreparedInt8BatchExtraction, result: &Int8ExtractRun, masks: u64) -> bool {
    let out = &result.result.output;
    let expected = constrained_int8::planned_work(prepared.plan.prompt_tokens(), out.token_ids.len()).ok();
    result.schema_version == 1 && result.execution == INT8_EXTRACT_VERSION
        && out.schema_version == 1 && out.numerics_profile == STRICT_INT8_PROFILE
        && result.result.task_spec_version == prepared.task.task_spec_identity()
        && out.token_ids.len() <= prepared.plan.options().max_new_tokens
        && expected == Some(result.model_work) && fits(result.model_work, prepared.planned_work())
        && out.forward_positions == result.model_work.forward_positions
        && out.projected_logits == result.model_work.projected_logits && out.mask_node_visit_charge <= masks
}
fn preparation_checkpoint<C: DecodeStepControl>(control: &mut C) -> Result<(), BatchItemFailure> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))),
        None => Ok(()),
    }
}
fn planning_fault(fault: BatchFault) -> BatchItemFailure {
    if matches!(fault.code, BatchCode::Cancelled | BatchCode::Allocation | BatchCode::InvalidExecution | BatchCode::Admission | BatchCode::Serialization) {
        BatchItemFailure::fatal(fault)
    } else { BatchItemFailure::reject(fault) }
}
fn planning_failure(error: Int8ExtractError) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8ExtractError::Identity | Int8ExtractError::Native(Int8JsonError::ModelIdentity) => BatchItemFailure::fatal(BatchCode::Admission),
        Int8ExtractError::Extraction(ExtractError::AllocationRefused)
            | Int8ExtractError::Native(Int8JsonError::Native(StrictInt8Error::Allocation)) => BatchItemFailure::fatal(BatchCode::Allocation),
        Int8ExtractError::Extraction(ExtractError::Serialization) => BatchItemFailure::fatal(BatchCode::Serialization),
        Int8ExtractError::Native(Int8JsonError::Native(StrictInt8Error::Context)) => BatchItemFailure::reject(BatchCode::Admission),
        _ => BatchItemFailure::reject(BatchCode::Planning),
    }
}
fn execution_failure(error: Int8ExtractError) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8ExtractError::Extraction(error) => super::execution_failure(error),
        Int8ExtractError::Native(Int8JsonError::Decode(error)) => super::execution_failure(ExtractError::Decode(error)),
        Int8ExtractError::Identity | Int8ExtractError::Native(Int8JsonError::ModelIdentity) => BatchItemFailure::fatal(BatchCode::Admission),
        Int8ExtractError::Native(Int8JsonError::WorkMismatch) => BatchItemFailure::fatal(BatchCode::InvalidExecution),
        Int8ExtractError::Native(Int8JsonError::Native(error)) => match error {
            StrictInt8Error::Context | StrictInt8Error::Memory => BatchItemFailure::reject(BatchCode::Admission),
            StrictInt8Error::Work => BatchItemFailure::reject(BatchCode::WorkLimit),
            StrictInt8Error::Allocation => BatchItemFailure::fatal(BatchCode::Allocation),
            _ => BatchItemFailure::fatal(BatchCode::Execution),
        },
    }
}

#[cfg(test)] mod tests;
