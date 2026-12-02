//! Source-backed NER, keyphrases, cited summaries and passage QA on INT8.
//!
//! Shares the pinned prompt/source compiler and existing semantic finalizers.
//! No BF16 executable is constructed or relabeled. Source grammar, task result,
//! complete envelope and late cancellation all finish inside the native session.

use super::*;
use crate::tokenizer::untrusted::SafeBpeWork;
use crate::{
    native_engine::{
        constrained_int8::{self, Int8JsonBudget, Int8JsonError},
        decode::DecodeCancellationKind,
        strict_int8::{Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE},
    },
    tasks::{
        answer::{Int8AnswerFinalizer, ANSWER_TASK_VERSION},
        extract::{ExtractResult, quantized::{self as extract_int8, Int8ExtractPlan, Int8ExtractRun,
            Int8ExtractError}},
        keyphrases::{self, KEYPHRASES_TASK_VERSION},
        ner::{self, NER_TASK_VERSION},
        summarize::{self, SUMMARIZE_TASK_VERSION},
    },
};
#[cfg(test)] use crate::tasks::extract::quantized::INT8_EXTRACT_VERSION;

pub mod long;
pub mod capacity;
pub mod cohort;
pub mod semantic;
mod selected;
pub use selected::INT8_SPARSE_SOURCE_EXECUTION;

pub const INT8_SOURCE_EXECUTION: &str = "portable-int8-source-portfolio-v1";

/// Debug/Display redact nested source/compiler content. Typed causes remain
/// available for explicit diagnostic handling, not default prompt logging.
pub enum Int8SourceError {
    Planning(SourcePlanningError),
    Extraction(Int8ExtractError),
    Cancelled(DecodeCancellationKind),
    InvalidResult,
}
impl fmt::Display for Int8SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Planning(_) => "int8 source task planning or finalization refused",
            Self::Extraction(_) => "int8 source task constrained execution failed",
            Self::Cancelled(_) => "int8 source task cancelled",
            Self::InvalidResult => "int8 source task complete-result contract diverged",
        })
    }
}
impl fmt::Debug for Int8SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8SourceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Planning(e) => Some(e), Self::Extraction(e) => Some(e), _ => None }
    }
}
impl From<SourcePlanningError> for Int8SourceError { fn from(e: SourcePlanningError) -> Self { Self::Planning(e) } }
impl From<Int8ExtractError> for Int8SourceError { fn from(e: Int8ExtractError) -> Self { Self::Extraction(e) } }
impl From<Int8JsonError> for Int8SourceError { fn from(e: Int8JsonError) -> Self { Self::Extraction(e.into()) } }
impl From<ExtractError> for Int8SourceError { fn from(e: ExtractError) -> Self { Self::Extraction(e.into()) } }
impl From<NerError> for Int8SourceError { fn from(e: NerError) -> Self { Self::Planning(e.into()) } }
impl From<KeyphraseError> for Int8SourceError { fn from(e: KeyphraseError) -> Self { Self::Planning(e.into()) } }
impl From<SummaryError> for Int8SourceError { fn from(e: SummaryError) -> Self { Self::Planning(e.into()) } }
impl From<AnswerError> for Int8SourceError { fn from(e: AnswerError) -> Self { Self::Planning(e.into()) } }
impl Int8SourceError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> {
        match self { Self::Cancelled(c) => Some(*c), Self::Extraction(e) => e.cancellation(),
            Self::Planning(e) => e.cancellation(), Self::InvalidResult => None }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Int8SourceTaskRun {
    pub schema_version: u32,
    pub execution: String,
    pub result: SourceTaskResult,
    pub model_work: Int8Work,
}

enum Finalizer {
    Ner(NerOptions),
    Keyphrases(KeyphraseOptions),
    Summarize(SummaryOptions),
    Answer(Int8AnswerFinalizer, AnswerOptions),
}
impl Finalizer {
    fn task_spec(&self) -> &'static str {
        match self { Self::Ner(_) => NER_TASK_VERSION, Self::Keyphrases(_) => KEYPHRASES_TASK_VERSION,
            Self::Summarize(_) => SUMMARIZE_TASK_VERSION, Self::Answer(..) => ANSWER_TASK_VERSION }
    }
    fn finish(&self, raw: ExtractResult, cap: u64) -> Result<SourceTaskResult, Int8SourceError> {
        if raw.output.schema_version != 1 || raw.output.numerics_profile != STRICT_INT8_PROFILE
            || raw.task_spec_version != self.task_spec() { return Err(Int8SourceError::InvalidResult); }
        Ok(match self {
            Self::Ner(options) => SourceTaskResult::Ner(ner::finalize(raw, options, cap)?),
            Self::Keyphrases(options) => SourceTaskResult::Keyphrases(keyphrases::finalize(raw, *options, cap)?),
            Self::Summarize(options) => SourceTaskResult::Summarize(summarize::finalize(raw, *options, cap)?),
            Self::Answer(passages, options) => SourceTaskResult::Answer(passages.finish(raw, *options, cap)?),
        })
    }
}

/// Exact, non-deserializable executable; no Deref or conversion exposes the
/// shared extraction core or a plan that could enter the eager backend.
pub struct PreparedInt8SourceTask {
    extraction: Int8ExtractPlan,
    finalizer: Finalizer,
    budget: TaskBudget,
    request_digest: Sha256Digest,
    input_encoding: UntrustedEncoding,
    input_encoding_work: Option<SafeBpeWork>,
}
impl SourceTaskPlanner {
    /// The supplied context must ALREADY name the strict INT8 profile/backend.
    /// Encoding and source-index construction poll the same request control.
    pub fn plan_int8_with_control<C: DecodeStepControl>(&self, request: &SourceTaskRequest,
        context: &PlanContext<'_>, limits: SourcePlanningLimits, control: &mut C)
        -> Result<PreparedInt8SourceTask, Int8SourceError> {
        self.plan_int8_inner(request, context, limits, None, &mut SafeBpeWork::default(), control)
    }
    /// The resident source adapter owns this counter. A narrower invocation
    /// allowance governs actual work without replacing the source policy or
    /// changing successful prompt/task identities. Failed work stays charged.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_int8_with_encoding_budget<C: DecodeStepControl>(&self,
        request: &SourceTaskRequest, context: &PlanContext<'_>, limits: SourcePlanningLimits,
        effective: &UntrustedEncoding, work: &mut SafeBpeWork, control: &mut C)
        -> Result<PreparedInt8SourceTask, Int8SourceError> {
        if self.map_document_encoding_limits().is_some() {
            return Err(SourcePlanningError::Contract("source invocation cannot bypass an admitted map ledger").into());
        }
        self.plan_int8_inner(request, context, limits, Some(effective), work, control)
    }
    fn plan_int8_inner<C: DecodeStepControl>(&self, request: &SourceTaskRequest,
        context: &PlanContext<'_>, limits: SourcePlanningLimits, effective: Option<&UntrustedEncoding>,
        work: &mut SafeBpeWork, control: &mut C) -> Result<PreparedInt8SourceTask, Int8SourceError> {
        checkpoint(control)?;
        constrained_int8::check_profile(context.execution_identity())?;
        let kind = request.task(); let budget = request.budget();
        self.check_one_off_context_for_profile(kind, context, budget, limits, NumericsProfile::StrictQuantized { version: 1 })?;
        let task_spec = match kind {
            BuiltInTask::Ner => NER_TASK_VERSION, BuiltInTask::Keyphrases => KEYPHRASES_TASK_VERSION,
            BuiltInTask::Summarize => SUMMARIZE_TASK_VERSION, BuiltInTask::Answer => ANSWER_TASK_VERSION,
            _ => return Err(SourcePlanningError::Contract("unsupported int8 source task").into()),
        };
        let encode = |text: &str, work: &mut SafeBpeWork, control: &mut C| match effective {
            None => self.encoder.encode_with_control(text, limits.max_input_bytes,
                budget.max_input_tokens as usize, &mut || control.prefill_checkpoint(0)),
            Some(policy) => self.encoder.encode_with_context_budget(text, &[], limits.max_input_bytes,
                budget.max_input_tokens as usize, policy, work, &mut || control.prefill_checkpoint(0)),
        };
        let compile = |document: &SourceDocument, schema: &str, control: &mut C|
            -> Result<(Int8ExtractPlan, UntrustedEncoding, Option<SafeBpeWork>), Int8SourceError> {
            checkpoint(control)?;
            let task = self.task(kind, document, schema, context, budget, limits)?;
            let decode = JsonDecodeOptions { max_new_tokens: budget.max_output_tokens as usize,
                eos_token_id: self.eos, excluded_token_ids: Default::default() };
            let extraction = Int8ExtractPlan::from_builtin_with_encoding_control(
                &task, schema, decode, limits.compiler, &self.controls, Some((document, limits.source)),
                task_spec, context.execution_identity().clone(), document.document_encoding(),
                &mut || control.prefill_checkpoint(0),
            )?
                .with_finalizer_version(INT8_SOURCE_EXECUTION)?;
            checkpoint(control)?;
            Ok((extraction, document.document_encoding().clone(), document.input_encoding_work()))
        };
        let ((extraction, input_encoding, input_encoding_work), finalizer) = match request {
            SourceTaskRequest::Ner { document, options, .. } => {
                let schema = options.schema_source()?; let source = encode(document, work, control)?;
                (compile(&source, &schema, control)?, Finalizer::Ner(options.clone()))
            }
            SourceTaskRequest::Keyphrases { document, options, .. } => {
                let schema = options.schema_source()?; let source = encode(document, work, control)?;
                (compile(&source, &schema, control)?, Finalizer::Keyphrases(*options))
            }
            SourceTaskRequest::Summarize { document, options, .. } => {
                let schema = options.schema_source()?; let source = encode(document, work, control)?;
                (compile(&source, &schema, control)?, Finalizer::Summarize(*options))
            }
            SourceTaskRequest::Answer { question, passages, options, .. } => {
                let schema = options.schema_source()?;
                let input = AnswerInputLimits {
                    max_passages: limits.max_passages, max_input_bytes: limits.max_input_bytes,
                    max_input_tokens: budget.max_input_tokens as usize,
                };
                let answer = match effective {
                    None => AnswerContext::encode_with_control(&self.encoder, question, passages,
                        input, &mut || control.prefill_checkpoint(0)),
                    Some(policy) => AnswerContext::encode_with_encoding_budget(&self.encoder,
                        question, passages, input, policy, work, &mut || control.prefill_checkpoint(0)),
                }?;
                let extraction = compile(answer.document(), &schema, control)?;
                (extraction, Finalizer::Answer(answer.into_int8_finalizer(), *options))
            }
        };
        checkpoint(control)?;
        let request_digest = Sha256Digest::of_bytes(&canonjson::canonical_bytes(request)
            .map_err(|_| SourcePlanningError::Serialization)?);
        checkpoint(control)?;
        Ok(PreparedInt8SourceTask { extraction, finalizer, budget, request_digest,
            input_encoding, input_encoding_work })
    }
}
impl PreparedInt8SourceTask {
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.extraction.execution_identity() }
    pub fn planned_work(&self) -> Int8Work { self.extraction.planned_work() }
    pub fn prompt_tokens(&self) -> usize { self.extraction.prompt_tokens() }
    pub fn max_result_bytes(&self) -> u64 { self.extraction.max_result_bytes() }
    pub fn task_budget(&self) -> TaskBudget { self.budget }
    /// Preserve the actual original source/question encoding through dependent
    /// task composition. A review cannot acquire a fresh tokenizer allowance.
    pub fn input_encoding(&self) -> &UntrustedEncoding { &self.input_encoding }
    pub fn input_encoding_work(&self) -> Option<SafeBpeWork> { self.input_encoding_work }
    /// Private association of every original request field, including passage
    /// IDs/order and options that need not alter the resulting prompt tokens.
    pub(crate) fn request_digest(&self) -> Sha256Digest { self.request_digest }
    pub(crate) fn require_full_projection(&self) -> Result<(), Int8SourceError> {
        if self.selected_rows().is_some() {
            return Err(SourcePlanningError::Contract("source workflow requires full-vocabulary projection").into());
        }
        Ok(())
    }
    /// Internal complete-result check for the sealed generation strategy.
    /// Public execution still obtains results only from the native decoder;
    /// selected rows keep the same EOS/control checks and exact native axes.
    pub(crate) fn verify_completion_work(&self, tokens: &[u32], work: Int8Work) -> Result<(), Int8SourceError> {
        let options = self.extraction.options();
        let Some((&last, body)) = tokens.split_last() else { return Err(Int8SourceError::InvalidResult); };
        if tokens.len() > options.max_new_tokens || last != options.eos_token_id
            || body.iter().any(|&id| id == options.eos_token_id
                || id as usize >= crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE
                || options.excluded_token_ids.contains(&id))
            || self.extraction.completed_work(tokens.len(), work.projected_logits)? != work {
            return Err(Int8SourceError::InvalidResult);
        }
        Ok(())
    }
    pub fn verify_identity(&self, admitted: &ExecutionIdentity) -> Result<(), Int8SourceError> {
        self.extraction.verify_identity(admitted).map_err(Into::into)
    }
    pub fn execute_with_control<C: DecodeStepControl>(&self, admitted: &ExecutionIdentity,
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        work: Int8JsonBudget, control: &mut C) -> Result<Int8SourceTaskRun, Int8SourceError> {
        checkpoint(control)?;
        self.extraction.execute_with(engine, admitted, vocabulary, work, control, |raw| self.finish(raw))
    }
    /// The same source/task finalizer runs inside the grouped native session.
    /// Full and selected-row head policies both compose with this scheduling
    /// option. Extra workspace must be held by the embedding admission owner.
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(&self, admitted: &ExecutionIdentity,
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, work: Int8JsonBudget,
        prefill: crate::native_engine::strict_int8::prefill::Int8PrefillLimits,
        control: &mut C) -> Result<Int8SourceTaskRun, Int8SourceError> {
        checkpoint(control)?;
        self.extraction.execute_layer_major_with(engine, admitted, vocabulary, work, prefill, control, |raw| self.finish(raw))
    }
    fn finish(&self, raw: Int8ExtractRun) -> Result<Int8SourceTaskRun, Int8SourceError> {
        if raw.schema_version != 1 || raw.execution != self.extraction.execution_version() {
            return Err(Int8SourceError::InvalidResult);
        }
        let result = self.finalizer.finish(raw.result, self.max_result_bytes())?;
        let run = Int8SourceTaskRun { schema_version: 1, execution: self.execution_version().to_owned(),
            result, model_work: raw.model_work };
        extract_int8::check_size(&run, self.max_result_bytes())?;
        Ok(run)
    }
}
fn checkpoint<C: DecodeStepControl>(control: &mut C) -> Result<(), Int8SourceError> {
    match control.prefill_checkpoint(0) { Some(cause) => Err(Int8SourceError::Cancelled(cause)), None => Ok(()) }
}

#[cfg(test)] mod tests;
