//! Resident complete-document summaries and answers with original-source review.
//! Every record uses the genuine sealed aggregate/synthesis/hierarchy task.
//! Native attempts retain their entire combined allowance. Compact preparation
//! reserves its complete document allowance before any tokenizer work; failed
//! probes, rejected records and flushes never return that population authority.
use std::{fmt, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}};
use serde::{Deserialize, Serialize};
use super::{checkpoint, fits, nonzero};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, generation::GuardedOutput,
        source::quantized::{
            summary::{Int8SummaryDocumentBatchConfig, Int8SummaryDocumentBatchPlanner,
                semantic::{self as summary, PreparedInt8SemanticSummaryDocument,
                    Int8SemanticSummaryDocumentError, Int8SemanticSummaryDocumentRun}},
            question::{Int8QuestionDocumentBatchConfig, Int8QuestionDocumentBatchPlanner,
                semantic::{self as question, PreparedInt8SemanticQuestionDocument,
                    Int8SemanticQuestionDocumentError, Int8SemanticQuestionDocumentRun}}}},
    execution_identity::{ExecutionIdentity, Sha256Digest},
    native_engine::{constrained_int8, decode::DecodeStepControl,
        strict_int8::{Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE, prefill::Int8PrefillLimits}},
    tasks::{extract::ExtractionVocabulary, ir::TaskBudget, judge::{JudgeLimits, JudgePlanner,
            quantized::faithfulness_map::Int8FaithfulnessMapLimits},
        source_planning::quantized::semantic::Int8SourceSemanticOptions},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

pub const INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION: &str =
    "portable-int8-resident-complete-source-generation-and-review-v1";
pub const SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING: &str =
    "nonrefundable-complete-document-tokenizer-reservations-before-preparation-v1";

/// Generation declarations keep their existing per-document and invocation
/// ceilings. The additional combined ceiling covers generation AND all reviews.
#[derive(Clone, Copy)]
pub enum Int8SemanticSourceDocumentConfig {
    Summary(Int8SummaryDocumentBatchConfig),
    Question(Int8QuestionDocumentBatchConfig),
}
impl Int8SemanticSourceDocumentConfig {
    pub fn source_bytes(self) -> usize { match self {
        Self::Summary(c) => c.mapping.chunks.max_input_bytes,
        Self::Question(c) => c.mapping.chunks.max_input_bytes,
    } }
    pub fn question_bytes(self) -> usize { match self {
        Self::Summary(_) => 0, Self::Question(c) => c.max_question_bytes,
    } }
    pub fn budget(self) -> TaskBudget { match self {
        Self::Summary(c) => c.budget, Self::Question(c) => c.budget,
    } }
    pub fn context_tokens(self) -> usize { match self {
        Self::Summary(c) => c.planning.max_context_tokens,
        Self::Question(c) => c.planning.max_context_tokens,
    } }
    pub fn max_source_model_work(self) -> Int8Work { match self {
        Self::Summary(c) => c.max_model_work, Self::Question(c) => c.max_model_work,
    } }
    pub fn max_mask_visits(self) -> u64 { match self {
        Self::Summary(c) => c.max_mask_visits, Self::Question(c) => c.max_mask_visits,
    } }
    fn validate(self) -> Result<(), BatchFault> { match self {
        Self::Summary(c) => c.validate(), Self::Question(c) => c.validate(),
    } }
    fn verification(self) -> Result<GroundingBudget, BatchFault> { match self {
        Self::Summary(c) => c.source_verification_reservation(), Self::Question(c) => Ok(c.verification),
    } }
    fn max_verification(self) -> GroundingBudget { match self {
        Self::Summary(c) => c.max_verification, Self::Question(c) => c.max_verification,
    } }
    fn synthesis_verification(self) -> GroundingBudget { match self {
        Self::Summary(c) => c.synthesis_verification_reservation(), Self::Question(_) => zero_verification(),
    } }
    fn max_synthesis_verification(self) -> GroundingBudget { match self {
        Self::Summary(c) => c.max_synthesis_verification, Self::Question(_) => zero_verification(),
    } }
    fn summary_scan_steps(self) -> u64 { match self {
        Self::Summary(c) => c.summary_scan_reservation(), Self::Question(_) => 0,
    } }
    fn max_summary_scan_steps(self) -> u64 { match self {
        Self::Summary(c) => c.max_summary_scan_steps, Self::Question(_) => 0,
    } }
}

/// No count multiplier or implicit budget renewal. Compact mode requires a
/// separate population ceiling for full per-document tokenizer reservations.
#[derive(Clone, Copy, Debug)]
pub struct Int8SemanticSourceDocumentBatchLimits {
    pub max_model_work: Int8Work,
    pub max_encoding_work: Option<SafeBpeWorkLimits>,
}
impl Int8SemanticSourceDocumentBatchLimits {
    pub fn validate_document(self, config: Int8SemanticSourceDocumentConfig,
        options: &Int8SourceSemanticOptions, encoding: &UntrustedEncoding,
        document_encoding: Option<SafeBpeWorkLimits>) -> Result<(), BatchFault> {
        config.validate()?;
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
                // The existing document operation tightens every individual
                // call to its remaining allowance. Keep that policy unchanged.
                if !encoding_fits(document, population) {
                    return Err(BatchCode::InvalidLimits.into());
                }
            }
            _ => return Err(BatchCode::InvalidLimits.into()),
        }
        Ok(())
    }
}

/// These are RESERVED allowances, not observed tokenizer work. Actual complete
/// generation/review work remains in each unchanged sealed document receipt.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct SemanticDocumentEncodingReservation {
    pub input_bytes: u64,
    pub output_tokens: u64,
    pub pair_checks: u64,
    pub pair_bytes: u64,
}
impl SemanticDocumentEncodingReservation {
    fn add(self, document: SafeBpeWorkLimits, cap: SafeBpeWorkLimits) -> Option<Self> {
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

/// A strict object can supply only the question. Summaries accept missing/null
/// task_args or an empty object; answers require exactly one nonempty question.
#[derive(Default)]
pub struct SemanticSourceDocumentArgs { pub question: Option<String> }
impl<'de> Deserialize<'de> for SemanticSourceDocumentArgs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Arguments;
        impl<'de> serde::de::Visitor<'de> for Arguments {
            type Value = SemanticSourceDocumentArgs;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with only an optional question string")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut question = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key != "question" { return Err(serde::de::Error::unknown_field(&key, &["question"])); }
                    if question.is_some() { return Err(serde::de::Error::duplicate_field("question")); }
                    question = Some(map.next_value::<String>()?);
                }
                Ok(SemanticSourceDocumentArgs { question })
            }
        }
        deserializer.deserialize_map(Arguments)
    }
}

enum Factory {
    Summary(Arc<Int8SummaryDocumentBatchPlanner>),
    Question(Arc<Int8QuestionDocumentBatchPlanner>),
}
struct Original { source: String, question: Option<String> }
enum Retained {
    Original(Arc<Original>),
    Prepared(Arc<PreparedInt8SemanticSourceDocument>),
}

/// One immutable factory owns one resident invocation. Its current original
/// record or real prepared task stays reachable from the host's outer owner
/// through cancellation, panic and physical worker join.
pub struct Int8SemanticSourceDocumentBatchPlanner {
    factory: Factory,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SourceSemanticOptions,
    review: Int8FaithfulnessMapLimits,
    limits: Int8SemanticSourceDocumentBatchLimits,
    seal: Arc<()>,
    claimed: AtomicBool,
    current: Mutex<Option<Retained>>,
}
impl Int8SemanticSourceDocumentBatchPlanner {
    #[allow(clippy::too_many_arguments)]
    pub fn summary(factory: Arc<Int8SummaryDocumentBatchPlanner>, judge: Arc<JudgePlanner>,
        judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SourceSemanticOptions, review: Int8FaithfulnessMapLimits,
        limits: Int8SemanticSourceDocumentBatchLimits) -> Result<Self, BatchFault> {
        summary::check_configuration(&factory, &judge, &judge_identity, judge_limits, &options, review)
            .map_err(|_| BatchCode::InvalidLimits)?;
        Self::configured(Factory::Summary(factory), judge, judge_identity, judge_limits, options, review, limits)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn question(factory: Arc<Int8QuestionDocumentBatchPlanner>, judge: Arc<JudgePlanner>,
        judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SourceSemanticOptions, review: Int8FaithfulnessMapLimits,
        limits: Int8SemanticSourceDocumentBatchLimits) -> Result<Self, BatchFault> {
        question::check_configuration(&factory, &judge, &judge_identity, judge_limits, &options, review)
            .map_err(|_| BatchCode::InvalidLimits)?;
        Self::configured(Factory::Question(factory), judge, judge_identity, judge_limits, options, review, limits)
    }
    #[allow(clippy::too_many_arguments)]
    fn configured(factory: Factory, judge: Arc<JudgePlanner>, judge_identity: ExecutionIdentity,
        judge_limits: JudgeLimits, options: Int8SourceSemanticOptions, review: Int8FaithfulnessMapLimits,
        limits: Int8SemanticSourceDocumentBatchLimits) -> Result<Self, BatchFault> {
        let planner = Self { factory, judge, judge_identity, judge_limits, options, review, limits,
            seal: Arc::new(()), claimed: AtomicBool::new(false), current: Mutex::new(None) };
        limits.validate_document(planner.config(), planner.options(), planner.document_encoding(),
            planner.encoding_work_limits())?;
        if planner.config().source_bytes().checked_add(planner.options.limits.max_claim_bytes)
            .is_none_or(|bytes| bytes > review.chunks.max_input_bytes) {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(planner)
    }
    pub fn config(&self) -> Int8SemanticSourceDocumentConfig { match &self.factory {
        Factory::Summary(f) => Int8SemanticSourceDocumentConfig::Summary(*f.config()),
        Factory::Question(f) => Int8SemanticSourceDocumentConfig::Question(*f.config()),
    } }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { match &self.factory {
        Factory::Summary(f) => f.base_execution_identity(), Factory::Question(f) => f.base_execution_identity(),
    } }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn options(&self) -> &Int8SourceSemanticOptions { &self.options }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn review_limits(&self) -> Int8FaithfulnessMapLimits { self.review }
    pub fn limits(&self) -> Int8SemanticSourceDocumentBatchLimits { self.limits }
    pub fn document_encoding(&self) -> &UntrustedEncoding { match &self.factory {
        Factory::Summary(f) => f.document_encoding(), Factory::Question(f) => f.document_encoding(),
    } }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { match &self.factory {
        Factory::Summary(f) => f.map_document_encoding_limits(), Factory::Question(f) => f.map_document_encoding_limits(),
    } }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    fn claim_invocation(&self) -> Result<(), BatchFault> {
        self.claimed.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ()).map_err(|_| BatchCode::Admission.into())
    }
    fn prepare<C: DecodeStepControl>(&self, document: BatchDocument<SemanticSourceDocumentArgs>, control: &mut C)
        -> Result<Arc<PreparedInt8SemanticSourceDocument>, BatchItemFailure> {
        checkpoint(control)?;
        let question = document.task_args.unwrap_or_default().question;
        let config = self.config();
        let source_capacity = original_capacity_bound(config.source_bytes()).map_err(BatchItemFailure::fatal)?;
        let question_capacity = original_capacity_bound(config.question_bytes()).map_err(BatchItemFailure::fatal)?;
        if document.text.is_empty() || document.text.len() > config.source_bytes()
            || document.text.capacity() > source_capacity {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        match (&self.factory, &question) {
            (Factory::Summary(_), None) => {}
            (Factory::Question(_), Some(question)) if !question.is_empty()
                && question.len() <= config.question_bytes()
                && question.capacity() <= question_capacity
                && question.chars().any(|c| !c.is_whitespace()) => {}
            _ => return Err(BatchItemFailure::reject(BatchCode::Planning)),
        }
        let original = Arc::new(Original { source: document.text, question });
        *self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? =
            Some(Retained::Original(Arc::clone(&original)));
        // Retain a bounded original even if the consuming constructor fails.
        // Release the lock before planning; callback unwind cannot poison it.
        let source = copy(&original.source)?;
        let inner = match &self.factory {
            Factory::Summary(factory) => Prepared::Summary(PreparedInt8SemanticSummaryDocument::new(
                Arc::clone(factory), source, Arc::clone(&self.judge), self.judge_identity.clone(),
                self.judge_limits, self.options.clone(), self.review, control).map_err(|e| summary_failure(e, false))?),
            Factory::Question(factory) => Prepared::Question(PreparedInt8SemanticQuestionDocument::new(
                Arc::clone(factory), source, copy(original.question.as_deref()
                    .ok_or_else(|| BatchItemFailure::fatal(BatchCode::Admission))?)?,
                Arc::clone(&self.judge), self.judge_identity.clone(), self.judge_limits,
                self.options.clone(), self.review, control).map_err(|e| question_failure(e, false))?),
        };
        let prepared = Arc::new(PreparedInt8SemanticSourceDocument { inner, seal: Arc::clone(&self.seal) });
        if prepared.source_capacity_bytes() > source_capacity
            || prepared.question_capacity_bytes() > question_capacity {
            return Err(BatchItemFailure::fatal(BatchCode::Allocation));
        }
        *self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))? =
            Some(Retained::Prepared(Arc::clone(&prepared)));
        checkpoint(control)?;
        Ok(prepared)
    }
    pub(crate) fn verify_prepared(&self, prepared: &PreparedInt8SemanticSourceDocument)
        -> Result<(), BatchItemFailure> {
        let current = self.current.try_lock().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        if !Arc::ptr_eq(&self.seal, &prepared.seal)
            || !matches!(&*current, Some(Retained::Prepared(actual)) if std::ptr::eq(actual.as_ref(), prepared)) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
    /// Current input is retained even when preparation never produces a task.
    /// This also makes the bounded ownership rail inspectable without content.
    pub fn retained_input_capacity_bytes(&self) -> Result<u64, BatchFault> {
        let current = self.current.try_lock().map_err(|_| BatchCode::Admission)?;
        let (source, question) = match &*current {
            Some(Retained::Original(original)) => (original.source.capacity(),
                original.question.as_ref().map_or(0, String::capacity)),
            Some(Retained::Prepared(prepared)) => (prepared.source_capacity_bytes(), prepared.question_capacity_bytes()),
            None => (0, 0),
        };
        (source as u64).checked_add(question as u64).ok_or_else(|| BatchCode::InvalidLimits.into())
    }
}

enum Prepared {
    Summary(PreparedInt8SemanticSummaryDocument),
    Question(PreparedInt8SemanticQuestionDocument),
}
pub struct PreparedInt8SemanticSourceDocument {
    inner: Prepared,
    seal: Arc<()>,
}
impl PreparedInt8SemanticSourceDocument {
    pub fn execution_identities(&self) -> &[ExecutionIdentity] { match &self.inner {
        Prepared::Summary(p) => p.execution_identities(), Prepared::Question(p) => p.execution_identities(),
    } }
    pub fn judge_identity(&self) -> &ExecutionIdentity { match &self.inner {
        Prepared::Summary(p) => p.judge_identity(), Prepared::Question(p) => p.judge_identity(),
    } }
    pub fn source_reserved_work(&self) -> Int8Work { match &self.inner {
        Prepared::Summary(p) => p.source_reserved_work(), Prepared::Question(p) => p.source_reserved_work(),
    } }
    pub fn model_work(&self) -> Int8Work { match &self.inner {
        Prepared::Summary(p) => p.options().max_model_work, Prepared::Question(p) => p.options().max_model_work,
    } }
    pub fn reserved_mask_visits(&self) -> u64 { match &self.inner {
        Prepared::Summary(p) => p.reserved_mask_visits(), Prepared::Question(p) => p.reserved_mask_visits(),
    } }
    pub fn max_result_bytes(&self) -> u64 { match &self.inner {
        Prepared::Summary(p) => p.max_result_bytes(), Prepared::Question(p) => p.max_result_bytes(),
    } }
    pub fn source_bytes(&self) -> usize { match &self.inner {
        Prepared::Summary(p) => p.source_bytes(), Prepared::Question(p) => p.source_bytes(),
    } }
    pub fn source_capacity_bytes(&self) -> usize { match &self.inner {
        Prepared::Summary(p) => p.source_capacity_bytes(), Prepared::Question(p) => p.source_capacity_bytes(),
    } }
    pub fn question_bytes(&self) -> usize { match &self.inner {
        Prepared::Summary(_) => 0, Prepared::Question(p) => p.question_bytes(),
    } }
    pub fn question_capacity_bytes(&self) -> usize { match &self.inner {
        Prepared::Summary(_) => 0, Prepared::Question(p) => p.question_capacity_bytes(),
    } }
    pub fn input_encoding_work(&self) -> Result<Option<SafeBpeWork>, BatchItemFailure> { match &self.inner {
        Prepared::Summary(p) => p.input_encoding_work().map_err(|e| summary_failure(e, true)),
        Prepared::Question(p) => p.input_encoding_work().map_err(|e| question_failure(e, true)),
    } }
    fn preflight<C: DecodeStepControl>(&self, engine: &StrictInt8Engine<'_>, control: &mut C)
        -> Result<(), BatchItemFailure> { match &self.inner {
        Prepared::Summary(p) => p.preflight_with_control(p.execution_identities(), engine, control)
            .map_err(|e| summary_failure(e, true)),
        Prepared::Question(p) => p.preflight_with_control(p.execution_identities(), engine, control)
            .map_err(|e| question_failure(e, true)),
    } }
    fn execute<C: DecodeStepControl>(&self, identities: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Option<Int8PrefillLimits>, control: &mut C)
        -> Result<Int8SemanticSourceDocumentRun, BatchItemFailure> { match &self.inner {
        Prepared::Summary(p) => p.execute_retained_with_control(identities, engine, vocabulary, prefill, control)
            .map(Int8SemanticSourceDocumentRun::Summary).map_err(|e| summary_failure(e, true)),
        Prepared::Question(p) => p.execute_retained_with_control(identities, engine, vocabulary, prefill, control)
            .map(Int8SemanticSourceDocumentRun::Question).map_err(|e| question_failure(e, true)),
    } }
    fn verify_completed<C: DecodeStepControl>(&self, output: &Int8SemanticSourceDocumentRun, control: &mut C)
        -> Result<(), BatchItemFailure> { match (&self.inner, output) {
        (Prepared::Summary(p), Int8SemanticSourceDocumentRun::Summary(run)) =>
            p.preflight_metadata().verify_completed_with_control(run, control).map_err(|e| summary_failure(e, true)),
        (Prepared::Question(p), Int8SemanticSourceDocumentRun::Question(run)) =>
            p.preflight_metadata().verify_completed_with_control(run, control).map_err(|e| question_failure(e, true)),
        _ => Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)),
    } }
}

/// Serialization preserves the genuine one-document result without adding a
/// second task schema or changing its private completion/encoding identity.
#[derive(Serialize)]
#[serde(untagged)]
pub enum Int8SemanticSourceDocumentRun {
    Summary(Int8SemanticSummaryDocumentRun),
    Question(Int8SemanticQuestionDocumentRun),
}
pub struct Int8SemanticSourceDocumentAdmission<'a> {
    pub prepared: &'a PreparedInt8SemanticSourceDocument,
    pub kv_reservation_bytes: u64,
}
pub trait Int8SemanticSourceDocumentBatchAdmission {
    type Guard;
    fn admit(&mut self, request: Int8SemanticSourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure>;
}

/// The current prepared owner also lives in the shared planner. A failure or
/// panic cannot release it while the host's numerical team is still joining.
pub struct NativeInt8SemanticSourceDocumentBatch<'e, 'w, 'v, A: Int8SemanticSourceDocumentBatchAdmission> {
    planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
    engine: &'e mut StrictInt8Engine<'w>,
    vocabulary: &'v ExtractionVocabulary,
    admission: A,
    ledger: Ledger,
    prefill: Option<Int8PrefillLimits>,
}
impl<'e, 'w, 'v, A: Int8SemanticSourceDocumentBatchAdmission>
    NativeInt8SemanticSourceDocumentBatch<'e, 'w, 'v, A> {
    pub fn new_shared(planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
        engine: &'e mut StrictInt8Engine<'w>, vocabulary: &'v ExtractionVocabulary, admission: A)
        -> Result<Self, BatchFault> {
        Self::new_shared_scheduled(planner, engine, vocabulary, admission, None)
    }
    pub fn new_shared_scheduled(planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
        engine: &'e mut StrictInt8Engine<'w>, vocabulary: &'v ExtractionVocabulary,
        admission: A, prefill: Option<Int8PrefillLimits>) -> Result<Self, BatchFault> {
        if let Some(prefill) = prefill { prefill.validate().map_err(|_| BatchCode::InvalidLimits)?; }
        capacity(&planner, engine).map_err(|error| error.fault)?;
        planner.claim_invocation()?;
        Ok(Self { planner, engine, vocabulary, admission, ledger: Ledger::default(), prefill })
    }
    pub fn reserved_model_work(&self) -> Int8Work { self.ledger.work }
    pub fn reserved_source_model_work(&self) -> Int8Work { self.ledger.source }
    pub fn reserved_mask_visits(&self) -> u64 { self.ledger.masks }
    pub fn reserved_verification(&self) -> GroundingBudget { self.ledger.verification }
    pub fn reserved_synthesis_verification(&self) -> GroundingBudget { self.ledger.synthesis_verification }
    pub fn reserved_summary_scan_steps(&self) -> u64 { self.ledger.summary_scan_steps }
    pub fn reserved_encoding_work(&self) -> SemanticDocumentEncodingReservation { self.ledger.encoding }
    pub fn is_poisoned(&self) -> bool { self.ledger.failed || !clean(self.engine) }
}
impl<A: Int8SemanticSourceDocumentBatchAdmission> BatchProcessor
    for NativeInt8SemanticSourceDocumentBatch<'_, '_, '_, A> {
    type Args = SemanticSourceDocumentArgs;
    type Prepared = Arc<PreparedInt8SemanticSourceDocument>;
    type Output = GuardedOutput<Int8SemanticSourceDocumentRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.failed = true;
        Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>,
        control: &mut C) -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.ready()?;
        self.ledger.failed = true;
        let result = (|| {
            checkpoint(control)?;
            capacity(&self.planner, self.engine)?;
            // Commit the whole allowance before entering any consuming
            // constructor, including one which later rejects or is cancelled.
            self.ledger.reserve_encoding(self.planner.encoding_work_limits(),
                self.planner.limits.max_encoding_work)?;
            let prepared = self.planner.prepare(document, control)?;
            prepared.preflight(self.engine, control)?;
            Ok(prepared)
        })();
        if !result.as_ref().is_err_and(|error: &BatchItemFailure| error.stop) && clean(self.engine) {
            self.ledger.failed = false;
        }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.model_work();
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
        self.ledger.begin(self.planner.config(), self.planner.limits,
            prepared.model_work(), prepared.source_reserved_work(), prepared.reserved_mask_visits(), context)?;
        let result = (|| {
            checkpoint(control)?;
            let kv = capacity(&self.planner, self.engine)?;
            prepared.preflight(self.engine, control)?;
            let (identities, guard) = self.admission.admit(Int8SemanticSourceDocumentAdmission {
                prepared: &prepared, kv_reservation_bytes: kv,
            })?;
            if identities != prepared.execution_identities() {
                return Err(BatchItemFailure::fatal(BatchCode::Admission));
            }
            checkpoint(control)?;
            let output = prepared.execute(&identities, self.engine, self.vocabulary, self.prefill, control)?;
            prepared.verify_completed(&output, control)?;
            capacity(&self.planner, self.engine)?;
            checkpoint(control)?;
            Ok(GuardedOutput::new(output, guard))
        })();
        match result {
            Ok(output) => { self.ledger.failed = false; Ok(output) }
            Err(mut error) => { error.stop = true; Err(error) }
        }
    }
}

struct Ledger {
    work: Int8Work,
    source: Int8Work,
    masks: u64,
    verification: GroundingBudget,
    synthesis_verification: GroundingBudget,
    summary_scan_steps: u64,
    encoding: SemanticDocumentEncodingReservation,
    sequence: u64,
    epoch: u64,
    line: u64,
    failed: bool,
}
impl Default for Ledger {
    fn default() -> Self {
        Self { work: Int8Work::default(), source: Int8Work::default(), masks: 0,
            verification: zero_verification(), synthesis_verification: zero_verification(),
            summary_scan_steps: 0, encoding: SemanticDocumentEncodingReservation::default(),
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
    fn begin(&mut self, config: Int8SemanticSourceDocumentConfig, limits: Int8SemanticSourceDocumentBatchLimits,
        combined: Int8Work, source: Int8Work, masks: u64, context: BatchRequestContext)
        -> Result<(), BatchItemFailure> {
        self.ready()?;
        self.failed = true;
        if context.request_seq <= self.sequence || context.epoch == 0 || context.epoch < self.epoch
            || context.input_line <= self.line {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let exhausted = || BatchItemFailure::fatal(BatchCode::WorkLimit);
        let work = self.work.checked_add(combined).ok().filter(|&w| fits(w, limits.max_model_work)).ok_or_else(exhausted)?;
        let source = self.source.checked_add(source).ok()
            .filter(|&w| fits(w, config.max_source_model_work())).ok_or_else(exhausted)?;
        let masks = self.masks.checked_add(masks).filter(|&n| n <= config.max_mask_visits()).ok_or_else(exhausted)?;
        let verification = add_verification(self.verification, config.verification().map_err(BatchItemFailure::fatal)?)
            .filter(|&v| verification_fits(v, config.max_verification())).ok_or_else(exhausted)?;
        let synthesis_verification = add_verification(self.synthesis_verification, config.synthesis_verification())
            .filter(|&v| verification_fits(v, config.max_synthesis_verification())).ok_or_else(exhausted)?;
        let summary_scan_steps = self.summary_scan_steps.checked_add(config.summary_scan_steps())
            .filter(|&n| n <= config.max_summary_scan_steps()).ok_or_else(exhausted)?;
        self.work = work; self.source = source; self.masks = masks;
        self.verification = verification; self.synthesis_verification = synthesis_verification;
        self.summary_scan_steps = summary_scan_steps;
        self.sequence = context.request_seq; self.epoch = context.epoch; self.line = context.input_line;
        Ok(())
    }
}
fn clean(engine: &StrictInt8Engine<'_>) -> bool {
    !engine.is_poisoned() && engine.kv_cache().all_slots_have_len(0)
}
fn capacity(planner: &Int8SemanticSourceDocumentBatchPlanner, engine: &StrictInt8Engine<'_>)
    -> Result<u64, BatchItemFailure> {
    for identity in [planner.base_execution_identity(), planner.judge_identity()] {
        constrained_int8::check_profile(identity).map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        let model = engine.artifact_identity();
        if model.model_id != "Nanbeige4.2-3B" || model.revision != identity.source_revision
            || model.recipe_id != identity.quant_recipe
            || Sha256Digest::from_hex(&model.logical_model_sha256).ok() != Some(identity.logical_model_digest) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
    }
    if !clean(engine) || engine.profile() != STRICT_INT8_PROFILE
        || engine.kv_cache().capacity_positions() != planner.config().context_tokens() {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    Ok(planner.config().budget().max_kv_bytes)
}
/// String's small growth allocation is still admitted when the declared text
/// is only one byte. Zero denotes an absent question and owns no allocation.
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
fn encoding_fits(a: SafeBpeWorkLimits, b: SafeBpeWorkLimits) -> bool {
    a.max_input_bytes <= b.max_input_bytes && a.max_output_tokens <= b.max_output_tokens
        && a.max_pair_checks <= b.max_pair_checks && a.max_pair_bytes <= b.max_pair_bytes
}
fn zero_verification() -> GroundingBudget {
    GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 }
}
fn verification_fits(a: GroundingBudget, b: GroundingBudget) -> bool {
    a.max_fields <= b.max_fields && a.max_matches <= b.max_matches && a.max_scan_steps <= b.max_scan_steps
}
fn add_verification(a: GroundingBudget, b: GroundingBudget) -> Option<GroundingBudget> {
    Some(GroundingBudget { max_fields: a.max_fields.checked_add(b.max_fields)?,
        max_matches: a.max_matches.checked_add(b.max_matches)?,
        max_scan_steps: a.max_scan_steps.checked_add(b.max_scan_steps)? })
}
fn source_failure(error: BatchFault, fatal: bool) -> BatchItemFailure {
    if error.cancellation.is_some() { return BatchItemFailure::fatal(error); }
    let reject = matches!(error.code, BatchCode::DocumentLimit | BatchCode::Planning | BatchCode::WorkLimit);
    if fatal || !reject { BatchItemFailure::fatal(error) } else { BatchItemFailure::reject(error) }
}
fn summary_failure(error: Int8SemanticSummaryDocumentError, fatal: bool) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8SemanticSummaryDocumentError::Source(error) => source_failure(error, fatal),
        Int8SemanticSummaryDocumentError::Contract if !fatal => BatchItemFailure::reject(BatchCode::Planning),
        Int8SemanticSummaryDocumentError::WorkBudget | Int8SemanticSummaryDocumentError::ClaimBudget if !fatal =>
            BatchItemFailure::reject(BatchCode::WorkLimit),
        Int8SemanticSummaryDocumentError::Allocation => BatchItemFailure::fatal(BatchCode::Allocation),
        Int8SemanticSummaryDocumentError::WorkBudget | Int8SemanticSummaryDocumentError::ClaimBudget =>
            BatchItemFailure::fatal(BatchCode::WorkLimit),
        Int8SemanticSummaryDocumentError::Accounting | Int8SemanticSummaryDocumentError::AlreadyExecuted
            | Int8SemanticSummaryDocumentError::Contract => BatchItemFailure::fatal(BatchCode::InvalidExecution),
        _ => BatchItemFailure::fatal(BatchCode::Execution),
    }
}
fn question_failure(error: Int8SemanticQuestionDocumentError, fatal: bool) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8SemanticQuestionDocumentError::Source(error) => source_failure(error, fatal),
        Int8SemanticQuestionDocumentError::Contract if !fatal => BatchItemFailure::reject(BatchCode::Planning),
        Int8SemanticQuestionDocumentError::WorkBudget | Int8SemanticQuestionDocumentError::ClaimBudget if !fatal =>
            BatchItemFailure::reject(BatchCode::WorkLimit),
        Int8SemanticQuestionDocumentError::Allocation => BatchItemFailure::fatal(BatchCode::Allocation),
        Int8SemanticQuestionDocumentError::WorkBudget | Int8SemanticQuestionDocumentError::ClaimBudget =>
            BatchItemFailure::fatal(BatchCode::WorkLimit),
        Int8SemanticQuestionDocumentError::Accounting | Int8SemanticQuestionDocumentError::AlreadyExecuted
            | Int8SemanticQuestionDocumentError::Contract => BatchItemFailure::fatal(BatchCode::InvalidExecution),
        _ => BatchItemFailure::fatal(BatchCode::Execution),
    }
}

#[cfg(test)] pub(crate) mod tests;
