//! Storage-neutral complete-document NER/keyphrase streams. Every successful
//! record covers the original source; a chunk, failure or flush renews nothing.
pub mod memory;
use std::sync::Arc;
use serde::Serialize;
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, generation::GuardedOutput},
    execution_identity::ExecutionIdentity,
    native_engine::{constrained_int8, decode::DecodeStepControl, kv::KV_BYTES_PER_TOKEN,
        strict_int8::{Int8MemoryRequirement, Int8Work, StrictInt8Engine, prefill::Int8PrefillLimits}},
    tasks::{extract::ExtractionVocabulary, ir::{PlanContext, TaskBudget}, mapreduce::MapReduceError,
        source_planning::{SourcePlanningError, SourcePlanningLimits, SourceTaskPlanner,
            quantized::{Int8SourceError, long::{
            Int8SourceMapError, Int8SourceMapLimits, Int8SourceMapPreflight, Int8SourceMapRun,
            PreparedInt8SourceMap, SourceMapTask,
            entity_reduction::{Int8DocumentEntityRun, Int8EntityLimits},
            keyphrase_reduction::{Int8CorpusKeyphraseError, Int8CorpusKeyphraseRun, Int8KeyphraseLimits}}}}},
    validation::grounded_fields::GroundingBudget,
};
pub use crate::batch::extract::quantized::long::stream::{
    ExtractionDocumentAdmission as SourceDocumentAdmission,
    ExtractionDocumentBatchAdmission as SourceDocumentBatchAdmission,
    ExtractionDocumentArgs as SourceDocumentArgs,
};

const IDENTITY_BYTES: usize = 8192;
pub const SOURCE_DOCUMENT_IDENTITY_BYTES: u64 = 4 * IDENTITY_BYTES as u64;

/// Exact finite postprocessing. Independent mode retains every native chunk.
/// Entity union does no alias resolution; keyphrase top-k is applied only to
/// the complete union, never to an intermediate reduction frontier.
#[derive(Clone, Copy, Debug)]
pub enum SourceDocumentReduction {
    Independent,
    Entities(Int8EntityLimits),
    Keyphrases(Int8KeyphraseLimits),
}
impl SourceDocumentReduction {
    pub fn scan_reservation(self) -> u64 {
        match self { Self::Independent => 0, Self::Entities(limits) => limits.max_scan_work,
            Self::Keyphrases(limits) => limits.aggregation.max_scan_work }
    }
    pub fn workspace_bytes(self) -> Result<u64, BatchFault> {
        match self {
            Self::Independent => Ok(0),
            Self::Entities(limits) => limits.workspace_bytes().map_err(|_| BatchCode::InvalidLimits.into()),
            Self::Keyphrases(limits) => {
                limits.aggregation.validate().map_err(|_| BatchCode::InvalidLimits)?;
                let a = limits.aggregation;
                (a.max_unique_phrases as u64).checked_mul(512)
                    .and_then(|n| n.checked_add((a.max_evidence_spans as u64).checked_mul(128)?))
                    .and_then(|n| n.checked_add((a.max_value_bytes as u64).checked_mul(4)?))
                    .ok_or_else(|| BatchCode::InvalidLimits.into())
            }
        }
    }
}

#[derive(Clone)]
pub struct Int8SourceDocumentBatchConfig {
    pub task: SourceMapTask,
    pub budget: TaskBudget,
    pub planning: SourcePlanningLimits,
    pub mapping: Int8SourceMapLimits,
    pub reduction: SourceDocumentReduction,
    /// All five native axes and masks are invocation-wide, including failures.
    pub max_model_work: Int8Work,
    pub max_mask_visits: u64,
    /// Conservative sum of complete chunk-verifier allowances. Reserving the
    /// maximum document allowance before execution avoids per-chunk renewal.
    pub max_verification: GroundingBudget,
    pub max_reduction_scan_work: u64,
}
impl Int8SourceDocumentBatchConfig {
    pub fn validate(&self) -> Result<(), BatchFault> {
        self.budget.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.planning.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.mapping.validate(self.budget, self.planning).map_err(|_| BatchCode::InvalidLimits)?;
        let schema = match &self.task {
            SourceMapTask::Ner(options) => options.schema_source().map_err(|_| BatchCode::InvalidLimits)?,
            SourceMapTask::Keyphrases(options) => options.schema_source().map_err(|_| BatchCode::InvalidLimits)?,
            SourceMapTask::Summarize(_) => return Err(BatchCode::InvalidLimits.into()),
        };
        if schema.len() > self.planning.compiler.max_schema_bytes || !self.mapping.reduction.validate()
            || !(1..=256).contains(&self.mapping.chunks.max_chunks)
            || !(1..=64 * 1024 * 1024).contains(&self.mapping.chunks.max_input_bytes)
            || self.mapping.chunks.context_tokens != self.planning.max_context_tokens
            || self.mapping.chunks.max_input_bytes > self.planning.max_input_bytes
            || self.budget.max_output_bytes > self.mapping.reduction.max_value_bytes as u64
            || !fits(self.mapping.max_model_work, self.max_model_work)
            || self.mapping.max_mask_visits > self.max_mask_visits
            || !verification_fits(self.verification_reservation()?, self.max_verification)
            || self.reduction.scan_reservation() > self.max_reduction_scan_work {
            return Err(BatchCode::InvalidLimits.into());
        }
        super::validate_limits(super::Int8SourceBatchLimits {
            max_model_work: self.mapping.max_model_work,
            masks: super::SourceMaskBudget { per_mask: self.mapping.mask_limits,
                max_visits_per_item: self.mapping.mask_visits_per_chunk,
                max_visits_per_run: self.mapping.max_mask_visits },
        })?;
        match (&self.task, self.reduction) {
            (_, SourceDocumentReduction::Independent) => {},
            (SourceMapTask::Ner(_), SourceDocumentReduction::Entities(limits)) =>
                limits.validate(self.mapping).map_err(|_| BatchCode::InvalidLimits)?,
            (SourceMapTask::Keyphrases(_), SourceDocumentReduction::Keyphrases(limits)) =>
                limits.validate(self.mapping).map_err(|_| BatchCode::InvalidLimits)?,
            _ => return Err(BatchCode::InvalidLimits.into()),
        }
        let native = Int8MemoryRequirement::for_context(self.planning.max_context_tokens)
            .map_err(|_| BatchCode::InvalidLimits)?;
        if native.kv_bytes != self.budget.max_kv_bytes { return Err(BatchCode::Admission.into()); }
        self.reduction.workspace_bytes()?;
        Ok(())
    }
    pub fn task_spec(&self) -> &'static str {
        match self.task { SourceMapTask::Ner(_) => "ner-v1", SourceMapTask::Keyphrases(_) => "keyphrases-v1",
            SourceMapTask::Summarize(_) => "summarize-v1" }
    }
    pub fn verification_reservation(&self) -> Result<GroundingBudget, BatchFault> {
        scale_verification(self.planning.source.verification, self.mapping.chunks.max_chunks)
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
    pub fn max_output_tokens(&self) -> Result<u64, BatchFault> {
        (self.mapping.chunks.max_chunks as u64).checked_mul(u64::from(self.budget.max_output_tokens))
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
    pub fn verification_workspace_bytes(&self) -> Result<u64, BatchFault> {
        verification_workspace_bytes(self.planning.source.verification)
    }
    /// Simultaneous source, identity, native-result and reduction owners, in
    /// addition to caller-priced compilation, encoder, transport and native KV.
    pub fn workspace_bytes(&self, reduction_reserve: u64) -> Result<u64, BatchFault> {
        self.validate()?;
        if reduction_reserve == 0 { return Err(BatchCode::InvalidLimits.into()); }
        let chunks = self.mapping.chunks.max_chunks as u64;
        self.budget.max_output_bytes.checked_mul(chunks)
            .and_then(|n| n.checked_add(self.mapping.reduction.max_live_value_bytes as u64))
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(self.max_output_tokens().ok()?.checked_mul(8)?))
            .and_then(|n| n.checked_add(chunks.checked_mul(SOURCE_DOCUMENT_IDENTITY_BYTES)?))
            .and_then(|n| n.checked_add((self.mapping.chunks.max_input_bytes as u64).checked_mul(2)?))
            .and_then(|n| n.checked_add(self.reduction.workspace_bytes().ok()?))
            .and_then(|n| n.checked_add(self.verification_workspace_bytes().ok()?))
            .and_then(|n| n.checked_add(reduction_reserve))
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
}

/// Immutable, storage-neutral compiler. No journal, retention or JobLimits are
/// needed to execute a stream. One compact encoder ledger belongs to this
/// factory and survives discarded probes, reconstruction and record boundaries.
pub struct Int8SourceDocumentBatchPlanner {
    planner: Arc<SourceTaskPlanner>, identity: ExecutionIdentity,
    config: Int8SourceDocumentBatchConfig, owner: Arc<()>,
}
impl Int8SourceDocumentBatchPlanner {
    pub fn new(planner: Arc<SourceTaskPlanner>, identity: ExecutionIdentity,
        config: Int8SourceDocumentBatchConfig) -> Result<Self, BatchFault> {
        config.validate()?;
        super::check_configuration(&planner, &identity, config.budget, config.planning, None)?;
        check_identity(&identity)?;
        if identity.task_spec != config.task_spec() { return Err(BatchCode::Admission.into()); }
        planner.map_document_encoding_workspace_bytes().map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { planner, identity, config, owner: Arc::new(()) })
    }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { &self.identity }
    pub fn config(&self) -> &Int8SourceDocumentBatchConfig { &self.config }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> {
        self.planner.map_document_encoding_workspace_bytes().map_err(|_| BatchCode::InvalidLimits.into())
    }
    fn plan<'s, C: DecodeStepControl>(&self, source: &'s str, control: &mut C)
        -> Result<PreparedInt8SourceMap<'s>, BatchItemFailure> {
        self.plan_with_mode(source, control, false)
    }
    fn plan_with_mode<'s, C: DecodeStepControl>(&self, source: &'s str, control: &mut C, fatal: bool)
        -> Result<PreparedInt8SourceMap<'s>, BatchItemFailure> {
        poll(control)?;
        let c = &self.config;
        let context = PlanContext::new(&self.identity, c.budget)
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        let capacity = self.planner.int8_map_capacity_with_control(&c.task, c.budget,
            &context, c.planning, control).map_err(|e| map_failure(e.into(), fatal))?;
        let mut mapping = c.mapping;
        mapping.chunks = capacity.constrain_chunks(mapping.chunks).map_err(|e| map_failure(e.into(), fatal))?;
        let plan = self.planner.plan_int8_map_with_control(source, &c.task, c.budget,
            &context, c.planning, mapping, control).map_err(|e| map_failure(e, fatal))?;
        match c.reduction {
            SourceDocumentReduction::Independent => {},
            SourceDocumentReduction::Entities(limits) => plan.check_entities(limits).map_err(failure)?,
            SourceDocumentReduction::Keyphrases(limits) => plan.check_keyphrases(limits).map_err(keyphrase_failure)?,
        }
        poll(control)?;
        Ok(plan)
    }
    pub fn prepare_with_control<C: DecodeStepControl>(&self, document: BatchDocument<SourceDocumentArgs>,
        control: &mut C) -> Result<PreparedSourceDocument, BatchItemFailure> {
        let plan = self.plan(&document.text, control)?;
        let expected = plan.preflight_metadata();
        let mut identities = Vec::new();
        identities.try_reserve_exact(plan.chunk_count()).map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        for identity in plan.execution_identities() {
            poll(control)?;
            check_identity(identity).map_err(BatchItemFailure::fatal)?;
            identities.push(identity.clone());
        }
        drop(plan);
        poll(control)?;
        Ok(PreparedSourceDocument { source: document.text, expected, identities, owner: Arc::clone(&self.owner) })
    }
    fn compare(&self, plan: &PreparedInt8SourceMap<'_>, prepared: &PreparedSourceDocument)
        -> Result<(), BatchItemFailure> {
        if !Arc::ptr_eq(&self.owner, &prepared.owner) || plan.preflight_metadata() != prepared.expected
            || !plan.execution_identities().eq(prepared.identities.iter()) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
}

pub struct PreparedSourceDocument {
    source: String, expected: Int8SourceMapPreflight,
    identities: Vec<ExecutionIdentity>, owner: Arc<()>,
}
impl PreparedSourceDocument {
    pub fn chunk_count(&self) -> usize { self.expected.chunk_count() }
    pub fn planned_work(&self) -> Int8Work { self.expected.planned_work() }
    pub fn reserved_mask_visits(&self) -> u64 { self.expected.reserved_mask_visits() }
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum Int8SourceDocumentRun {
    Independent(Int8SourceMapRun), Entities(Int8DocumentEntityRun), Keyphrases(Int8CorpusKeyphraseRun),
}

pub struct NativeInt8SourceDocumentBatch<'p, 'e, 'w, 'v, A: SourceDocumentBatchAdmission> {
    planner: &'p Int8SourceDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
    vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>, ledger: Ledger,
}
impl<'p, 'e, 'w, 'v, A: SourceDocumentBatchAdmission> NativeInt8SourceDocumentBatch<'p, 'e, 'w, 'v, A> {
    pub fn new(planner: &'p Int8SourceDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        check_capacity(planner, engine).map_err(|e| e.fault)?;
        Ok(Self { planner, engine, vocabulary, admission, prefill: None, ledger: Ledger::default() })
    }
    pub fn new_layer_major(planner: &'p Int8SourceDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Int8PrefillLimits) -> Result<Self, BatchFault> {
        prefill.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let mut result = Self::new(planner, engine, vocabulary, admission)?;
        result.prefill = Some(prefill); Ok(result)
    }
}
impl<A: SourceDocumentBatchAdmission> BatchProcessor for NativeInt8SourceDocumentBatch<'_, '_, '_, '_, A> {
    type Args = SourceDocumentArgs;
    type Prepared = PreparedSourceDocument;
    type Output = GuardedOutput<Int8SourceDocumentRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.ready()?;
        check_capacity(self.planner, self.engine)?;
        self.planner.prepare_with_control(document, control)
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.planned_work();
        BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.ledger.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.ledger.begin(&self.planner.config, &prepared, context)?;
        poll(control)?;
        if !Arc::ptr_eq(&self.planner.owner, &prepared.owner) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        let kv = check_capacity(self.planner, self.engine)?;
        let plan = self.planner.plan_with_mode(&prepared.source, control, true)?;
        self.planner.compare(&plan, &prepared)?;
        plan.preflight(&prepared.identities, self.engine).map_err(failure)?;
        let (admitted, guard) = self.admission.admit(SourceDocumentAdmission {
            identities: &prepared.identities, model_work: prepared.planned_work(),
            mask_node_visits: prepared.reserved_mask_visits(), mask_limits: self.planner.config.mapping.mask_limits,
            kv_reservation_bytes: kv, max_result_bytes: plan.max_result_bytes(),
        })?;
        poll(control)?;
        let output = match self.planner.config.reduction {
            SourceDocumentReduction::Keyphrases(limits) => {
                let proof = prepared.expected.keyphrases_with_control(limits, control).map_err(keyphrase_failure)?;
                let result = match self.prefill {
                    None => plan.execute_keyphrases_with_control(&admitted, self.engine, self.vocabulary, limits, control),
                    Some(prefill) => plan.execute_keyphrases_layer_major_with_control(&admitted,
                        self.engine, self.vocabulary, limits, prefill, control),
                }.map_err(keyphrase_failure)?;
                proof.verify_completed_with_control(&result, control).map_err(keyphrase_failure)?;
                Int8SourceDocumentRun::Keyphrases(result)
            }
            reduction => {
                let result = match self.prefill {
                    None => plan.execute_with_control(&admitted, self.engine, self.vocabulary, control),
                    Some(prefill) => plan.execute_layer_major_with_control(&admitted, self.engine,
                        self.vocabulary, prefill, control),
                }.map_err(failure)?;
                prepared.expected.verify_completed_with_control(&result, control).map_err(failure)?;
                match reduction {
                    SourceDocumentReduction::Entities(limits) => Int8SourceDocumentRun::Entities(
                        prepared.expected.reduce_entities_with_control(&result, limits, control).map_err(failure)?),
                    _ => Int8SourceDocumentRun::Independent(result),
                }
            }
        };
        check_capacity(self.planner, self.engine)?;
        poll(control)?;
        self.ledger.failed = false;
        Ok(GuardedOutput::new(output, guard))
    }
}

#[derive(Default)]
struct Ledger { model: Int8Work, masks: u64, fields: usize, matches: usize, scans: u64,
    reduction_scans: u64, sequence: u64, epoch: u64, line: u64, failed: bool }
impl Ledger {
    fn ready(&self) -> Result<(), BatchItemFailure> {
        if self.failed { Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)) } else { Ok(()) }
    }
    fn begin(&mut self, config: &Int8SourceDocumentBatchConfig, prepared: &PreparedSourceDocument,
        context: BatchRequestContext) -> Result<(), BatchItemFailure> {
        self.ready()?; self.failed = true;
        if context.request_seq <= self.sequence || context.epoch == 0 || context.epoch < self.epoch
            || context.input_line <= self.line {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let refusal = || BatchItemFailure::fatal(BatchCode::WorkLimit);
        let v = config.verification_reservation().map_err(BatchItemFailure::fatal)?;
        let model = self.model.checked_add(prepared.planned_work()).ok()
            .filter(|&work| fits(work, config.max_model_work)).ok_or_else(refusal)?;
        let masks = self.masks.checked_add(prepared.reserved_mask_visits())
            .filter(|&n| n <= config.max_mask_visits).ok_or_else(refusal)?;
        let fields = self.fields.checked_add(v.max_fields).filter(|&n| n <= config.max_verification.max_fields).ok_or_else(refusal)?;
        let matches = self.matches.checked_add(v.max_matches).filter(|&n| n <= config.max_verification.max_matches).ok_or_else(refusal)?;
        let scans = self.scans.checked_add(v.max_scan_steps).filter(|&n| n <= config.max_verification.max_scan_steps).ok_or_else(refusal)?;
        let reduction_scans = self.reduction_scans.checked_add(config.reduction.scan_reservation())
            .filter(|&n| n <= config.max_reduction_scan_work).ok_or_else(refusal)?;
        self.model = model; self.masks = masks; self.fields = fields; self.matches = matches;
        self.scans = scans; self.reduction_scans = reduction_scans; self.sequence = context.request_seq;
        self.epoch = context.epoch; self.line = context.input_line;
        Ok(())
    }
}
fn check_capacity(planner: &Int8SourceDocumentBatchPlanner, engine: &StrictInt8Engine<'_>)
    -> Result<u64, BatchItemFailure> {
    let capacity = engine.kv_cache().capacity_positions();
    let bytes = (capacity as u64).checked_mul(KV_BYTES_PER_TOKEN as u64)
        .ok_or_else(|| BatchItemFailure::fatal(BatchCode::Admission))?;
    if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0)
        || capacity != planner.config.planning.max_context_tokens || bytes != planner.config.budget.max_kv_bytes {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    Ok(bytes)
}
fn check_identity(identity: &ExecutionIdentity) -> Result<(), BatchFault> {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.checked_sub(bytes.len()).ok_or_else(|| std::io::Error::other("identity bound"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    identity.validate().map_err(|_| BatchCode::Admission)?;
    constrained_int8::check_profile(identity).map_err(|_| BatchCode::Admission)?;
    serde_json::to_writer(Counter(IDENTITY_BYTES), identity).map_err(|_| BatchCode::Admission.into())
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), BatchItemFailure> {
    match control.prefill_checkpoint(0) { Some(c) => Err(BatchItemFailure::fatal(BatchFault::cancelled(c))), None => Ok(()) }
}
fn failure(error: Int8SourceMapError) -> BatchItemFailure {
    map_failure(error, true)
}
fn map_failure(error: Int8SourceMapError, fatal: bool) -> BatchItemFailure {
    if let Some(c) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(c)); }
    let (code, stop) = match error {
        Int8SourceMapError::InvalidLimits => (BatchCode::InvalidLimits, true),
        Int8SourceMapError::EmptySource => (BatchCode::DocumentLimit, fatal),
        Int8SourceMapError::WorkLimit => (BatchCode::WorkLimit, fatal),
        Int8SourceMapError::Admission => (BatchCode::Admission, true),
        Int8SourceMapError::Allocation | Int8SourceMapError::Chunk(MapReduceError::AllocationRefused) => (BatchCode::Allocation, true),
        Int8SourceMapError::Chunk(MapReduceError::InvalidLimits) => (BatchCode::InvalidLimits, true),
        Int8SourceMapError::Chunk(_) => (BatchCode::Planning, fatal),
        Int8SourceMapError::Source(Int8SourceError::Planning(SourcePlanningError::InputBudget)) => (BatchCode::DocumentLimit, fatal),
        Int8SourceMapError::Source(Int8SourceError::Planning(SourcePlanningError::ContextBudget)) => (BatchCode::WorkLimit, fatal),
        Int8SourceMapError::Source(_) | Int8SourceMapError::Reduction(_) => (BatchCode::InvalidExecution, true),
    };
    if stop { BatchItemFailure::fatal(code) } else { BatchItemFailure::reject(code) }
}
fn keyphrase_failure(error: Int8CorpusKeyphraseError) -> BatchItemFailure {
    if let Some(c) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(c)); }
    BatchItemFailure::fatal(BatchCode::InvalidExecution)
}
fn fits(work: Int8Work, ceiling: Int8Work) -> bool {
    work.forward_positions <= ceiling.forward_positions && work.projected_logits <= ceiling.projected_logits
        && work.attention_pairs <= ceiling.attention_pairs && work.projections.fits(ceiling.projections)
}
pub(crate) fn scale_verification(v: GroundingBudget, count: usize) -> Option<GroundingBudget> {
    if count == 0 || v.max_fields == 0 || v.max_matches == 0 || v.max_scan_steps == 0 { return None; }
    Some(GroundingBudget { max_fields: v.max_fields.checked_mul(count)?, max_matches: v.max_matches.checked_mul(count)?,
        max_scan_steps: v.max_scan_steps.checked_mul(count as u64)? })
}
fn verification_fits(v: GroundingBudget, ceiling: GroundingBudget) -> bool {
    v.max_fields <= ceiling.max_fields && v.max_matches <= ceiling.max_matches && v.max_scan_steps <= ceiling.max_scan_steps
}
pub(crate) fn verification_workspace_bytes(v: GroundingBudget) -> Result<u64, BatchFault> {
    let fields = (v.max_fields as u64).checked_mul(
        std::mem::size_of::<crate::validation::grounded_fields::SourceFieldEvidence>() as u64);
    (v.max_matches as u64).checked_mul(2 * std::mem::size_of::<crate::validation::grounded_fields::VerifiedSourceSpan>() as u64)
        .and_then(|n| n.checked_add(fields?)).ok_or_else(|| BatchCode::InvalidLimits.into())
}

#[cfg(test)] mod tests;
