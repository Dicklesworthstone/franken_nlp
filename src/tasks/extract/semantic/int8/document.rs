//! Exact root-object reconciliation followed by complete-source INT8 reviews.
//!
//! Every field is checked against lossless chunks of the original document,
//! never only the chunk that supplied its value. The original object, partial
//! JSON and provenance remain unchanged. Correlated model diagnostics cannot
//! repair a value, authorize acceptance or imply single-context equivalence.
use super::*;
use sha2::{Digest, Sha256};
use crate::{
    batch::extract::quantized::long::object::{Int8ObjectExtractionMapError,
        Int8ObjectExtractionMapLimits, Int8ObjectExtractionMapPreflight,
        Int8ObjectExtractionMapRun, PreparedInt8ObjectExtractionMap},
    tasks::{extract::object_reconcile::RootObjectSchema,
        judge::quantized::faithfulness_map::{Int8FaithfulnessMapError,
            Int8FaithfulnessMapLimits, Int8FaithfulnessMapPreflight,
            Int8FaithfulnessMapRun, PreparedInt8FaithfulnessMap,
            INT8_FAITHFULNESS_MAP_EXECUTION}},
};

pub const INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION: &str =
    "portable-int8-reconciled-object-complete-source-reviews-v1";
pub const SEMANTIC_OBJECT_DOCUMENT_SCOPE: &str =
    "complete-original-source-independent-chunks-not-single-context-equivalent-v1";
const CALIBRATION: &str = "experimental_uncalibrated_diagnostic_only";

pub enum Int8SemanticObjectDocumentError {
    Contract, WorkBudget, Accounting, OutputBudget, Serialization,
    Cancelled(DecodeCancellationKind),
    Extraction(Int8ObjectExtractionMapError),
    Semantic(Int8SemanticError),
    JudgeMap(Int8FaithfulnessMapError),
}
impl fmt::Display for Int8SemanticObjectDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "INT8 semantic object document contract refused",
            Self::WorkBudget => "INT8 semantic object document complete allowance exceeded",
            Self::Accounting => "INT8 semantic object document completion mismatch",
            Self::OutputBudget => "INT8 semantic object document complete output exceeds its limit",
            Self::Serialization => "INT8 semantic object document binding serialization failed",
            Self::Cancelled(_) => "INT8 semantic object document cancelled",
            Self::Extraction(_) => "INT8 semantic object document extraction or reconciliation failed",
            Self::Semantic(_) => "INT8 semantic object document claims refused",
            Self::JudgeMap(_) => "INT8 semantic object document complete-source review failed",
        })
    }
}
impl fmt::Debug for Int8SemanticObjectDocumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8SemanticObjectDocumentError {
    fn source(&self) -> Option<&(dyn Error + 'static)> { match self {
        Self::Extraction(error) => Some(error), Self::Semantic(error) => Some(error),
        Self::JudgeMap(error) => Some(error), _ => None,
    } }
}
impl From<Int8ObjectExtractionMapError> for Int8SemanticObjectDocumentError {
    fn from(error: Int8ObjectExtractionMapError) -> Self { Self::Extraction(error) }
}
impl From<Int8SemanticError> for Int8SemanticObjectDocumentError {
    fn from(error: Int8SemanticError) -> Self { Self::Semantic(error) }
}
impl From<SemanticError> for Int8SemanticObjectDocumentError {
    fn from(error: SemanticError) -> Self { Self::Semantic(error.into()) }
}
impl From<Int8FaithfulnessMapError> for Int8SemanticObjectDocumentError {
    fn from(error: Int8FaithfulnessMapError) -> Self { Self::JudgeMap(error) }
}
impl Int8SemanticObjectDocumentError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> { match self {
        Self::Cancelled(cause) => Some(*cause),
        Self::Extraction(error) => error.cancellation(),
        Self::Semantic(error) => error.cancellation(),
        Self::JudgeMap(error) => error.cancellation(), _ => None,
    } }
}

/// Construction consumes a genuine original-schema map. No public entrypoint
/// accepts an externally supplied extraction, schema replacement or review.
pub struct PreparedInt8SemanticObjectDocument<'s> {
    extraction: PreparedInt8ObjectExtractionMap<'s>,
    source: &'s str,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SemanticOptions,
    judge_mapping: Int8FaithfulnessMapLimits,
    extraction_budget: TaskBudget,
    extraction_limits: Int8ObjectExtractionMapLimits,
    expected: Int8SemanticObjectDocumentPreflight,
}
impl<'s> PreparedInt8SemanticObjectDocument<'s> {
    #[allow(clippy::too_many_arguments)]
    pub fn new<C: DecodeStepControl>(extraction: PreparedInt8ObjectExtractionMap<'s>,
        judge: Arc<JudgePlanner>, judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SemanticOptions, judge_mapping: Int8FaithfulnessMapLimits, control: &mut C)
        -> Result<Self, Int8SemanticObjectDocumentError> {
        poll_document(control)?;
        options.validate_schema(extraction.original_schema())?;
        judge_mapping.validate(options.specification.judge_budget)?;
        check_judge_configuration(judge_limits)?;
        let original = extraction.preflight_metadata();
        let source = extraction.original_source();
        let extraction_budget = extraction.task_budget().ok_or(Int8SemanticObjectDocumentError::Contract)?;
        let extraction_limits = extraction.limits();
        let encoding = extraction.document_encoding().clone();
        let initial_encoding_work = extraction.input_encoding_work().unwrap_or_default();
        Int8SemanticEncoding::from_work(&encoding, initial_encoding_work)?;
        if source.is_empty() || source.len() > judge_mapping.chunks.max_input_bytes
            || original.chunk_count() == 0 || judge.document_encoding() != &encoding
            || matches!(encoding, UntrustedEncoding::SafeBpeV1(_)) != extraction.input_encoding_work().is_some()
            || extraction.max_result_bytes() > options.limits.max_output_bytes
            || judge_mapping.max_result_bytes > options.limits.max_output_bytes {
            return Err(Int8SemanticObjectDocumentError::Contract);
        }
        for identity in extraction.execution_identities() {
            poll_document(control)?;
            check_judge_binding(identity, &judge, &judge_identity)?;
        }
        reserve_combined(original.planned_work(), Int8Work::default(), options.max_model_work)?;
        let request_binding = request_binding(source, &judge, &judge_identity, judge_limits,
            &options, judge_mapping, control)?;
        let expected = Int8SemanticObjectDocumentPreflight {
            extraction: original, request_binding, encoding, initial_encoding_work,
            limits: options.limits, max_model_work: options.max_model_work,
        };
        poll_document(control)?;
        Ok(Self { extraction, source, judge, judge_identity, judge_limits, options,
            judge_mapping, extraction_budget, extraction_limits, expected })
    }
    pub fn execution_identities(&self) -> impl ExactSizeIterator<Item = &ExecutionIdentity> {
        self.extraction.execution_identities()
    }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn source_bytes(&self) -> usize { self.source.len() }
    pub fn extraction_budget(&self) -> TaskBudget { self.extraction_budget }
    pub fn judge_budget(&self) -> TaskBudget { self.options.specification.judge_budget }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn extraction_limits(&self) -> Int8ObjectExtractionMapLimits { self.extraction_limits }
    pub fn judge_mapping_limits(&self) -> Int8FaithfulnessMapLimits { self.judge_mapping }
    pub fn semantic_limits(&self) -> SemanticLimits { self.options.limits }
    pub fn max_model_work(&self) -> Int8Work { self.options.max_model_work }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn input_encoding(&self) -> &UntrustedEncoding { &self.expected.encoding }
    /// Actual schema, source and sizing-probe work, including any explicitly
    /// transferred prior preparation. The shared policy bounds the whole task.
    pub fn input_encoding_work(&self) -> Option<SafeBpeWork> {
        matches!(self.expected.encoding, UntrustedEncoding::SafeBpeV1(_))
            .then_some(self.expected.initial_encoding_work)
    }
    /// Charge actual work from an earlier preparation of this same operation.
    /// Reconstructing borrowed programs must not renew the complete allowance;
    /// this method only adds work and refuses totals outside the input policy.
    pub fn with_prior_preparation_encoding_work(mut self, prior: SafeBpeWork)
        -> Result<Self, Int8SemanticObjectDocumentError> {
        let combined = self.expected.initial_encoding_work.checked_add(prior)
            .ok_or(Int8SemanticObjectDocumentError::WorkBudget)?;
        Int8SemanticEncoding::from_work(&self.expected.encoding, combined)?;
        self.expected.initial_encoding_work = combined;
        Ok(self)
    }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, Int8SemanticObjectDocumentError> {
        self.judge.document_encoding_workspace_bytes().map_err(SemanticError::from).map_err(Into::into)
    }
    pub fn extraction_preflight(&self) -> Int8ObjectExtractionMapPreflight { self.expected.extraction }
    pub fn preflight_metadata(&self) -> Int8SemanticObjectDocumentPreflight { self.expected.clone() }

    /// All extraction identities and the real native cache are checked before
    /// extraction. All dynamically rendered field maps are checked together
    /// after extraction and BEFORE any reviewer forward.
    pub fn preflight_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        engine: &StrictInt8Engine<'_>, control: &mut C) -> Result<(), Int8SemanticObjectDocumentError> {
        poll_document(control)?;
        if admitted.len() != self.extraction.execution_identities().len()
            || admitted.iter().zip(self.extraction.execution_identities()).any(|(a, b)| a != b) {
            return Err(Int8SemanticObjectDocumentError::Contract);
        }
        check_engine(engine, self.extraction_budget.max_kv_bytes.min(self.judge_budget().max_kv_bytes))?;
        for identity in self.execution_identities().chain(std::iter::once(self.judge_identity())) {
            poll_document(control)?;
            crate::native_engine::constrained_int8::check_model(identity, engine.artifact_identity())
                .map_err(|_| Int8SemanticObjectDocumentError::Contract)?;
        }
        let positions = engine.kv_cache().capacity_positions();
        if self.extraction_limits.mapping.mapping.chunks.context_tokens > positions
            || self.judge_mapping.chunks.context_tokens > positions {
            return Err(Int8SemanticObjectDocumentError::Contract);
        }
        poll_document(control)
    }
    pub fn execute_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int8SemanticObjectDocumentRun, Int8SemanticObjectDocumentError> {
        self.execute_with_prefill(admitted, engine, vocabulary, None, None, control)
    }
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Int8PrefillLimits, control: &mut C)
        -> Result<Int8SemanticObjectDocumentRun, Int8SemanticObjectDocumentError> {
        self.execute_with_prefill(admitted, engine, vocabulary, Some(prefill), None, control)
    }
    /// The resident factory retains the actual map ledger through all later
    /// review planning. Already charged preparation is not debited again;
    /// failed or cancelled review work remains spent by the original run.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_with_invocation_encoding_work<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, prefill: Option<Int8PrefillLimits>,
        used: &mut SafeBpeWork, total: Option<SafeBpeWorkLimits>, control: &mut C)
        -> Result<Int8SemanticObjectDocumentRun, Int8SemanticObjectDocumentError> {
        poll_document(control)?;
        let invocation = InvocationEncoding::new(self.input_encoding(),
            self.input_encoding_work().unwrap_or_default(), used, total)?;
        self.execute_with_prefill(admitted, engine, vocabulary, prefill, invocation, control)
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_with_prefill<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Option<Int8PrefillLimits>, invocation: Option<InvocationEncoding<'_>>, control: &mut C)
        -> Result<Int8SemanticObjectDocumentRun, Int8SemanticObjectDocumentError> {
        poll_document(control)?;
        if let Some(limits) = prefill {
            limits.validate().map_err(|_| Int8SemanticObjectDocumentError::Contract)?;
        }
        self.preflight_with_control(admitted, engine, control)?;
        let Self { extraction, source, judge, judge_identity, judge_limits,
            options, judge_mapping, expected, .. } = self;
        let (extraction, schema) = extraction.execute_with_original_schema(
            admitted, engine, vocabulary, prefill, control)?;
        let fields = prepare_fields(&schema, &extraction, &expected, &options, control)?;
        let requests = review_requests(source, &fields, &options, control)?;
        let reviews = prepare_reviews_with_invocation(&judge, &judge_identity, judge_limits, &requests,
            &expected, &options, judge_mapping, invocation, control)?;
        reviews.preflight(engine, options.specification.judge_budget.max_kv_bytes, control)?;
        let mut outputs = vector(reviews.maps.len())?;
        for plan in &reviews.maps {
            poll_document(control)?;
            let identities = plan.identities()?;
            let budget = Int8ScoringBudget { native: Int8RunBudget::exact(plan.planned_work()),
                max_kv_bytes: options.specification.judge_budget.max_kv_bytes };
            let output = match prefill {
                None => plan.execute_with_control(&identities, engine, budget, control),
                Some(prefill) => plan.execute_layer_major_with_control(&identities, engine, budget, prefill, control),
            }?;
            plan.preflight_metadata().verify_completed_with_control(&output, control)?;
            outputs.push(output);
        }
        check_engine(engine, options.specification.judge_budget.max_kv_bytes)?;
        finish_combined(extraction, fields, &reviews, outputs, expected, &options, control)
    }
}

fn check_judge_configuration(limits: JudgeLimits) -> Result<(), Int8SemanticObjectDocumentError> {
    let head = limits.per_head;
    if limits.max_total_prompt_tokens == 0 || limits.max_total_candidate_tokens == 0
        || limits.max_total_projected_logits == 0 || limits.max_output_bytes == 0
        || head.max_candidates == 0 || head.max_total_tokens == 0 || head.max_nodes == 0
        || head.max_depth == 0 || head.max_candidate_id_bytes == 0 || head.max_projected_logits == 0 {
        return Err(Int8SemanticObjectDocumentError::Contract);
    }
    Ok(())
}
fn check_engine(engine: &StrictInt8Engine<'_>, kv_cap: u64) -> Result<(), Int8SemanticObjectDocumentError> {
    let bytes = (engine.kv_cache().capacity_positions() as u64).checked_mul(KV_BYTES_PER_TOKEN as u64)
        .ok_or(Int8SemanticObjectDocumentError::Contract)?;
    if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) || bytes == 0 || bytes > kv_cap {
        return Err(Int8SemanticObjectDocumentError::Contract);
    }
    Ok(())
}
fn prepare_fields<C: DecodeStepControl>(schema: &RootObjectSchema, extraction: &Int8ObjectExtractionMapRun,
    expected: &Int8SemanticObjectDocumentPreflight, options: &Int8SemanticOptions, control: &mut C)
    -> Result<Vec<RenderedField>, Int8SemanticObjectDocumentError> {
    poll_document(control)?;
    expected.extraction.verify_completed_with_control(extraction, control)?;
    let limits = options.limits;
    let value = parse_json_with_limits(extraction.object.json(), JsonLimits {
        max_input_bytes: limits.max_input_json_bytes, max_string_lexeme_bytes: limits.max_input_json_bytes,
        max_container_entries: limits.max_walk_nodes, ..JsonLimits::default()
    }).map_err(|_| Int8SemanticObjectDocumentError::Contract)?;
    let fields = claims::render_fields(schema.original_schema(), &value, &options.specification.claims, limits)?;
    poll_document(control)?;
    Ok(fields)
}
fn review_requests<C: DecodeStepControl>(source: &str, fields: &[RenderedField],
    options: &Int8SemanticOptions, control: &mut C) -> Result<Vec<JudgeRequest>, Int8SemanticObjectDocumentError> {
    let mut requests = vector(fields.iter().filter(|field| field.claim.is_some()).count())?;
    for field in fields {
        poll_document(control)?;
        if let Some(claim) = &field.claim {
            requests.push(JudgeRequest::Faithfulness { source: copy(source)?, claim: copy(claim)?,
                policy: options.specification.judge_policy, budget: options.specification.judge_budget });
        }
    }
    Ok(requests)
}
struct PreparedReviews<'a> {
    maps: Vec<PreparedInt8FaithfulnessMap<'a>>,
    work: Int8Work,
    prompt_tokens: usize,
    encoding_work: SafeBpeWork,
}
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn prepare_reviews<'a, C: DecodeStepControl>(judge: &JudgePlanner, identity: &ExecutionIdentity,
    planning: JudgeLimits, requests: &'a [JudgeRequest], expected: &Int8SemanticObjectDocumentPreflight,
    options: &Int8SemanticOptions, mapping: Int8FaithfulnessMapLimits, control: &mut C)
    -> Result<PreparedReviews<'a>, Int8SemanticObjectDocumentError> {
    prepare_reviews_with_invocation(judge, identity, planning, requests, expected, options,
        mapping, None, control)
}
#[allow(clippy::too_many_arguments)]
fn prepare_reviews_with_invocation<'a, C: DecodeStepControl>(judge: &JudgePlanner, identity: &ExecutionIdentity,
    planning: JudgeLimits, requests: &'a [JudgeRequest], expected: &Int8SemanticObjectDocumentPreflight,
    options: &Int8SemanticOptions, mapping: Int8FaithfulnessMapLimits,
    mut invocation: Option<InvocationEncoding<'_>>, control: &mut C)
    -> Result<PreparedReviews<'a>, Int8SemanticObjectDocumentError> {
    let context = PlanContext::new(identity, options.specification.judge_budget)
        .map_err(|_| Int8SemanticObjectDocumentError::Contract)?;
    let mut review = PreparedReviews { maps: vector(requests.len())?, work: Int8Work::default(),
        prompt_tokens: 0, encoding_work: expected.initial_encoding_work };
    for request in requests {
        poll_document(control)?;
        let plan = match invocation.as_mut() {
            None => judge.plan_int8_faithfulness_document_with_encoding_work(request,
                &context, planning, mapping, control, &mut review.encoding_work),
            Some(invocation) => {
                let effective = invocation.remaining_policy(&expected.encoding, review.encoding_work)?;
                let mut delta = SafeBpeWork::default();
                let result = judge.plan_int8_faithfulness_document_with_encoding_budget(request,
                    &context, planning, mapping, control, &effective, &mut delta);
                invocation.debit(&mut review.encoding_work, delta)?;
                result
            }
        }?;
        if plan.preflight_metadata().source_span() != expected.extraction.source_span() {
            return Err(Int8SemanticObjectDocumentError::Accounting);
        }
        review.work = plus(review.work, plan.planned_work())?;
        reserve_combined(expected.extraction.planned_work(), review.work, options.max_model_work)?;
        review.prompt_tokens = review.prompt_tokens.checked_add(plan.total_prompt_tokens()?)
            .ok_or(Int8SemanticObjectDocumentError::WorkBudget)?;
        if review.prompt_tokens > options.limits.max_total_prompt_tokens
            || review.work.projected_logits > options.limits.max_total_projected_logits {
            return Err(Int8SemanticObjectDocumentError::WorkBudget);
        }
        Int8SemanticEncoding::from_work(&expected.encoding, review.encoding_work)?;
        review.maps.push(plan);
    }
    poll_document(control)?;
    Ok(review)
}
impl PreparedReviews<'_> {
    fn preflight<C: DecodeStepControl>(&self, engine: &StrictInt8Engine<'_>, kv: u64, control: &mut C)
        -> Result<(), Int8SemanticObjectDocumentError> {
        for plan in &self.maps {
            poll_document(control)?;
            plan.preflight_with_control(&plan.identities()?, engine, Int8ScoringBudget {
                native: Int8RunBudget::exact(plan.planned_work()), max_kv_bytes: kv,
            }, control)?;
        }
        poll_document(control)
    }
}

/// This records whether the review produced an aggregate. The actual relation,
/// conflicts and coverage abstention remain inside the complete source review.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticObjectFieldStatus { Reviewed, NotChecked }
#[derive(Serialize)]
pub struct SemanticObjectFieldResult {
    pub json_pointer: String,
    pub status: SemanticObjectFieldStatus,
    pub not_checked: Option<SemanticNotChecked>,
    pub claim_rule_id: Option<String>,
    pub rendered_claim: Option<String>,
    pub same_model_correlated: Option<bool>,
    pub prompt_tokens: usize,
    pub review: Option<Int8FaithfulnessMapRun>,
    #[serde(skip)]
    expected: Option<Int8FaithfulnessMapPreflight>,
}
#[derive(Serialize)]
pub struct SemanticObjectDocumentReceipt {
    pub schema_version: u32,
    pub algorithm: &'static str,
    pub claim_rendering: &'static str,
    pub judge_algorithm: &'static str,
    pub scope: &'static str,
    pub specification_revision: String,
    pub calibration: &'static str,
    pub same_model_correlated: bool,
    pub single_context_equivalence: bool,
    pub attempted_fields: usize,
    pub checked_fields: usize,
    pub not_checked_fields: usize,
    pub fields: Vec<SemanticObjectFieldResult>,
}
#[derive(Serialize)]
pub struct Int8SemanticObjectDocumentRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub numerics_profile: &'static str,
    pub extraction_reserved_work: Int8Work,
    pub semantic_model_work: Int8Work,
    pub reserved_model_work: Int8Work,
    pub model_work: Int8Work,
    pub reserved_mask_node_visits: u64,
    pub mask_node_visit_charge: u64,
    pub review_prompt_tokens: usize,
    pub judge_head_count: usize,
    pub rewound_positions: u64,
    /// Unchanged complete partial map, reconciled object and original evidence.
    pub extraction: Int8ObjectExtractionMapRun,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding: Option<Int8SemanticEncoding>,
    pub semantic: SemanticObjectDocumentReceipt,
    #[serde(skip)]
    request_binding: [u8; 32],
    #[serde(skip)]
    result_binding: [u8; 32],
}

/// Sealed association with the original source, exact schema and review policy.
/// Private fingerprints are never exported or included in diagnostic formatting.
#[derive(Clone, Eq, PartialEq)]
pub struct Int8SemanticObjectDocumentPreflight {
    extraction: Int8ObjectExtractionMapPreflight,
    request_binding: [u8; 32],
    encoding: UntrustedEncoding,
    initial_encoding_work: SafeBpeWork,
    limits: SemanticLimits,
    max_model_work: Int8Work,
}
impl fmt::Debug for Int8SemanticObjectDocumentPreflight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8SemanticObjectDocumentPreflight")
            .field("extraction", &self.extraction).field("limits", &self.limits)
            .field("max_model_work", &self.max_model_work).finish_non_exhaustive()
    }
}
impl Int8SemanticObjectDocumentPreflight {
    pub fn verify_completed_with_control<C: DecodeStepControl>(&self, run: &Int8SemanticObjectDocumentRun,
        control: &mut C) -> Result<(), Int8SemanticObjectDocumentError> {
        poll_document(control)?;
        if run.request_binding != self.request_binding
            || run.result_binding != result_binding(run, self.limits.max_output_bytes, control)? {
            return Err(Int8SemanticObjectDocumentError::Accounting);
        }
        self.extraction.verify_completed_with_control(&run.extraction, control)?;
        let mut work = Int8Work::default(); let mut prompts = 0_usize; let mut heads = 0_usize;
        let mut rewound = 0_u64; let mut attempted = 0_usize; let mut checked = 0_usize;
        let mut encoding_work = self.initial_encoding_work;
        for field in &run.semantic.fields {
            poll_document(control)?;
            match (&field.review, field.expected) {
                (Some(review), Some(expected)) => {
                    expected.verify_completed_with_control(review, control)?;
                    if expected.source_span() != self.extraction.source_span() || field.prompt_tokens == 0
                        || field.claim_rule_id.is_none() || field.rendered_claim.is_none()
                        || field.same_model_correlated != Some(true) {
                        return Err(Int8SemanticObjectDocumentError::Accounting);
                    }
                    let (status, reason) = review_status(review);
                    if field.status != status || field.not_checked != reason {
                        return Err(Int8SemanticObjectDocumentError::Accounting);
                    }
                    work = plus(work, review.model_work)?;
                    prompts = prompts.checked_add(field.prompt_tokens).ok_or(Int8SemanticObjectDocumentError::Accounting)?;
                    heads = heads.checked_add(expected.head_count()).ok_or(Int8SemanticObjectDocumentError::Accounting)?;
                    for chunk in &review.chunks {
                        poll_document(control)?;
                        rewound = rewound.checked_add(chunk.run.rewound_positions).ok_or(Int8SemanticObjectDocumentError::Accounting)?;
                    }
                    encoding_work = encoding_work.checked_add(review.input_encoding.as_ref().map(|e| e.work).unwrap_or_default())
                        .ok_or(Int8SemanticObjectDocumentError::Accounting)?;
                    attempted += 1;
                    checked += usize::from(status == SemanticObjectFieldStatus::Reviewed);
                }
                (None, None) => {
                    if field.status != SemanticObjectFieldStatus::NotChecked || field.not_checked.is_none()
                        || field.not_checked == Some(SemanticNotChecked::JudgeAbstained)
                        || field.claim_rule_id.is_some() || field.rendered_claim.is_some()
                        || field.same_model_correlated.is_some() || field.prompt_tokens != 0 {
                        return Err(Int8SemanticObjectDocumentError::Accounting);
                    }
                }
                _ => return Err(Int8SemanticObjectDocumentError::Accounting),
            }
        }
        let reserved = reserve_combined(self.extraction.planned_work(), work, self.max_model_work)?;
        let actual = plus(run.extraction.partial_map.model_work, work)?;
        let encoding = Int8SemanticEncoding::from_work(&self.encoding, encoding_work)?;
        let semantic = &run.semantic;
        if run.schema_version != 1 || run.execution != INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION
            || run.numerics_profile != STRICT_INT8_PROFILE
            || run.extraction_reserved_work != self.extraction.planned_work()
            || run.semantic_model_work != work || run.reserved_model_work != reserved || run.model_work != actual
            || !fits(actual, reserved) || run.input_encoding != encoding
            || run.reserved_mask_node_visits != self.extraction.reserved_mask_visits()
            || run.mask_node_visit_charge != run.extraction.partial_map.mask_node_visit_charge
            || run.mask_node_visit_charge > run.reserved_mask_node_visits
            || run.review_prompt_tokens != prompts || prompts > self.limits.max_total_prompt_tokens
            || work.projected_logits > self.limits.max_total_projected_logits
            || run.judge_head_count != heads || run.rewound_positions != rewound
            || semantic.schema_version != 1 || semantic.algorithm != SEMANTIC_VERIFICATION_VERSION
            || semantic.claim_rendering != CLAIM_RENDER_VERSION || semantic.judge_algorithm != INT8_FAITHFULNESS_MAP_EXECUTION
            || semantic.scope != SEMANTIC_OBJECT_DOCUMENT_SCOPE || semantic.calibration != CALIBRATION
            || !semantic.same_model_correlated || semantic.single_context_equivalence || semantic.fields.len() > self.limits.max_fields
            || semantic.attempted_fields != attempted || semantic.checked_fields != checked
            || semantic.not_checked_fields != semantic.fields.len().checked_sub(checked)
                .ok_or(Int8SemanticObjectDocumentError::Accounting)? {
            return Err(Int8SemanticObjectDocumentError::Accounting);
        }
        poll_document(control)
    }
}
fn review_status(run: &Int8FaithfulnessMapRun) -> (SemanticObjectFieldStatus, Option<SemanticNotChecked>) {
    if run.aggregate.relation.is_some() { (SemanticObjectFieldStatus::Reviewed, None) }
    else { (SemanticObjectFieldStatus::NotChecked, Some(SemanticNotChecked::JudgeAbstained)) }
}
#[allow(clippy::too_many_arguments)]
fn finish_combined<C: DecodeStepControl>(extraction: Int8ObjectExtractionMapRun, fields: Vec<RenderedField>,
    reviews: &PreparedReviews<'_>, results: Vec<Int8FaithfulnessMapRun>,
    expected: Int8SemanticObjectDocumentPreflight, options: &Int8SemanticOptions, control: &mut C)
    -> Result<Int8SemanticObjectDocumentRun, Int8SemanticObjectDocumentError> {
    poll_document(control)?;
    expected.extraction.verify_completed_with_control(&extraction, control)?;
    if results.len() != reviews.maps.len() || fields.iter().filter(|f| f.claim.is_some()).count() != results.len() {
        return Err(Int8SemanticObjectDocumentError::Accounting);
    }
    let mut results = reviews.maps.iter().zip(results);
    let mut output = vector(fields.len())?;
    let mut checked = 0_usize; let mut heads = 0_usize; let mut rewound = 0_u64;
    for field in fields {
        poll_document(control)?;
        let (review, authority, prompts, status, not_checked) = if field.claim.is_some() {
            let (plan, review) = results.next().ok_or(Int8SemanticObjectDocumentError::Accounting)?;
            let authority = plan.preflight_metadata();
            authority.verify_completed_with_control(&review, control)?;
            let (status, reason) = review_status(&review);
            checked += usize::from(status == SemanticObjectFieldStatus::Reviewed);
            heads = heads.checked_add(plan.head_count()).ok_or(Int8SemanticObjectDocumentError::Accounting)?;
            for chunk in &review.chunks {
                poll_document(control)?;
                rewound = rewound.checked_add(chunk.run.rewound_positions).ok_or(Int8SemanticObjectDocumentError::Accounting)?;
            }
            (Some(review), Some(authority), plan.total_prompt_tokens()?, status, reason)
        } else { (None, None, 0, SemanticObjectFieldStatus::NotChecked, field.not_checked) };
        output.push(SemanticObjectFieldResult { json_pointer: field.pointer, status, not_checked,
            claim_rule_id: field.rule_id, rendered_claim: field.claim, same_model_correlated: review.as_ref().map(|_| true),
            prompt_tokens: prompts, review, expected: authority });
    }
    if results.next().is_some() { return Err(Int8SemanticObjectDocumentError::Accounting); }
    let not_checked_fields = output.len() - checked;
    let mut result = Int8SemanticObjectDocumentRun {
        schema_version: 1, execution: INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION, numerics_profile: STRICT_INT8_PROFILE,
        extraction_reserved_work: expected.extraction.planned_work(), semantic_model_work: reviews.work,
        reserved_model_work: reserve_combined(expected.extraction.planned_work(), reviews.work, options.max_model_work)?,
        model_work: plus(extraction.partial_map.model_work, reviews.work)?,
        reserved_mask_node_visits: expected.extraction.reserved_mask_visits(),
        mask_node_visit_charge: extraction.partial_map.mask_node_visit_charge,
        review_prompt_tokens: reviews.prompt_tokens, judge_head_count: heads, rewound_positions: rewound,
        input_encoding: Int8SemanticEncoding::from_work(&expected.encoding, reviews.encoding_work)?, extraction,
        semantic: SemanticObjectDocumentReceipt { schema_version: 1, algorithm: SEMANTIC_VERIFICATION_VERSION,
            claim_rendering: CLAIM_RENDER_VERSION, judge_algorithm: INT8_FAITHFULNESS_MAP_EXECUTION,
            scope: SEMANTIC_OBJECT_DOCUMENT_SCOPE, specification_revision: copy(&options.specification.revision)?,
            calibration: CALIBRATION, same_model_correlated: true, single_context_equivalence: false,
            attempted_fields: reviews.maps.len(), checked_fields: checked, not_checked_fields, fields: output },
        request_binding: expected.request_binding, result_binding: [0; 32],
    };
    result.result_binding = result_binding(&result, options.limits.max_output_bytes, control)?;
    expected.verify_completed_with_control(&result, control)?;
    Ok(result)
}
fn reserve_combined(extraction: Int8Work, semantic: Int8Work, ceiling: Int8Work)
    -> Result<Int8Work, Int8SemanticObjectDocumentError> {
    let reserved = plus(extraction, semantic)?;
    if !fits(reserved, ceiling) { return Err(Int8SemanticObjectDocumentError::WorkBudget); }
    Ok(reserved)
}
#[allow(clippy::too_many_arguments)]
fn request_binding<C: DecodeStepControl>(source: &str, judge: &JudgePlanner,
    identity: &ExecutionIdentity, planning: JudgeLimits, options: &Int8SemanticOptions,
    mapping: Int8FaithfulnessMapLimits, control: &mut C) -> Result<[u8; 32], Int8SemanticObjectDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-object-document-request-v1", u64::MAX, control);
    hash.value(&(INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION, SEMANTIC_OBJECT_DOCUMENT_SCOPE,
        source, identity, options))?;
    hash.value(&(mapping.chunks, mapping.max_model_work, mapping.max_retained_result_bytes,
        mapping.max_result_bytes, mapping.aggregation))?;
    let head = planning.per_head;
    hash.value(&(planning.max_total_prompt_tokens, planning.max_total_candidate_tokens,
        planning.max_total_projected_logits, planning.max_output_bytes))?;
    hash.value(&(head.max_candidates, head.max_total_tokens, head.max_nodes, head.max_depth,
        head.max_candidate_id_bytes, head.max_projected_logits, judge.document_encoding()))?;
    hash.checkpoint()?;
    Ok(hash.finish())
}
fn result_binding<C: DecodeStepControl>(run: &Int8SemanticObjectDocumentRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8SemanticObjectDocumentError> {
    let mut hash = ControlledDigest::new(b"fnlp-int8-semantic-object-document-result-v1", cap, control);
    hash.seal(&run.request_binding);
    // Public result bytes alone do not bind an exact source/claim association.
    for field in &run.semantic.fields {
        hash.checkpoint()?;
        if let Some(review) = &field.review {
            let (request, result) = review.completion_binding();
            hash.seal(&request); hash.seal(&result);
        }
    }
    hash.value(run)?; hash.checkpoint()?;
    Ok(hash.finish())
}
fn poll_document(control: &mut impl DecodeStepControl) -> Result<(), Int8SemanticObjectDocumentError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(Int8SemanticObjectDocumentError::Cancelled(cause)), None => Ok(()),
    }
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
    fn checkpoint(&mut self) -> Result<(), Int8SemanticObjectDocumentError> {
        if self.cancelled.is_none() { self.cancelled = self.control.prefill_checkpoint(0); }
        if let Some(cause) = self.cancelled { return Err(Int8SemanticObjectDocumentError::Cancelled(cause)); }
        self.until_checkpoint = 64 * 1024; Ok(())
    }
    fn value(&mut self, value: &(impl Serialize + ?Sized)) -> Result<(), Int8SemanticObjectDocumentError> {
        if serde_json::to_writer(&mut *self, value).is_err() {
            if let Some(cause) = self.cancelled { return Err(Int8SemanticObjectDocumentError::Cancelled(cause)); }
            return Err(if self.exceeded { Int8SemanticObjectDocumentError::OutputBudget }
                else { Int8SemanticObjectDocumentError::Serialization });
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
                self.checkpoint().map_err(|_| std::io::Error::other("INT8 semantic object binding cancelled"))?;
            }
            let count = self.until_checkpoint.min(bytes.len() - offset);
            let Some(remaining) = self.remaining.checked_sub(count as u64) else {
                self.exceeded = true; return Err(std::io::Error::other("INT8 semantic object binding limit"));
            };
            self.remaining = remaining; self.hash.update(&bytes[offset..offset + count]);
            self.until_checkpoint -= count; offset += count;
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

#[cfg(test)]
pub(crate) mod tests;
