//! Native INT8 extraction followed by the existing full-source faithfulness judge.
//! One consumed plan and engine, exact scalar claims, no rewritten extraction,
//! no model-receipt injection and no automatic acceptance or field repair.
use super::*;
use std::sync::Arc;
use crate::{
    batch::extract::quantized::PreparedInt8BatchExtraction,
    native_engine::{constrained::JsonWorkBudget, constrained_int8::Int8JsonBudget,
        decode::{DecodeCancellationKind, DecodeStepControl}, kv::KV_BYTES_PER_TOKEN,
        strict_int8::{Int8RunBudget, Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE,
            scoring::Int8ScoringBudget, prefill::Int8PrefillLimits}},
    tasks::{extract::{ExtractionVocabulary, quantized::{Int8ExtractError, Int8ExtractRun, check_size}},
        judge::{partition_evidence, quantized::{Int8JudgeError, Int8JudgeRun, PreparedInt8Judge, INT8_JUDGE_EXECUTION}}},
    grammar::mask::MaskWorkLimits,
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
};

pub const INT8_SEMANTIC_EXECUTION: &str = "portable-int8-extraction-correlated-second-reader-v1";

/// Reconciled original-schema objects with complete-source field diagnostics.
pub mod document;

/// Explicit, closed configuration; the complete native ceiling covers BOTH
/// stages. The original extraction reservation is never refunded after EOS.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Int8SemanticOptions {
    pub specification: SemanticVerificationSpec,
    pub limits: SemanticLimits,
    pub max_model_work: Int8Work,
}
impl Int8SemanticOptions {
    pub fn validate(&self) -> Result<(), Int8SemanticError> {
        let s = &self.specification; let l = self.limits; let w = self.max_model_work;
        if s.schema_version != 1 || !s.experimental_opt_in { return Err(Int8SemanticError::Contract); }
        claims::check_id(&s.revision)?;
        s.judge_policy.validate().map_err(SemanticError::from)?;
        s.judge_budget.validate().map_err(|_| Int8SemanticError::Contract)?;
        if !(1..=4096).contains(&l.max_fields) || !(1..=1_048_576).contains(&l.max_claim_bytes)
            || !(1..=64 * 1024 * 1024).contains(&l.max_total_claim_bytes)
            || !(1..=1024 * 1024).contains(&l.max_template_bytes)
            || !(1..=1_000_000).contains(&l.max_walk_nodes)
            || !(1..=64 * 1024 * 1024).contains(&l.max_input_json_bytes)
            || !(1..=16_777_216).contains(&l.max_total_prompt_tokens)
            || l.max_total_projected_logits == 0 || !(1..=64 * 1024 * 1024).contains(&l.max_output_bytes)
            || w.forward_positions == 0 || w.projected_logits == 0 || w.attention_pairs == 0
            || w.projections.dot_products == 0 || w.projections.multiply_accumulates == 0 {
            return Err(Int8SemanticError::Contract);
        }
        check_size(s, 1024 * 1024)?;
        Ok(())
    }

    /// Pure bounded preflight before model IO. Execution repeats this check
    /// against the consumed extraction's own sealed schema and original source.
    pub fn validate_source_schema(&self, schema: &crate::grammar::SchemaNode, source: &str)
        -> Result<(), Int8SemanticError> {
        self.validate_schema(schema)?;
        partition_evidence(source, self.specification.judge_policy).map_err(SemanticError::from)?;
        Ok(())
    }

    /// Check fixed claim rules without reading a source or loading weights.
    pub fn validate_schema(&self, schema: &crate::grammar::SchemaNode)
        -> Result<(), Int8SemanticError> {
        self.validate()?;
        claims::validate_rules(schema, &self.specification.claims, self.limits)?;
        Ok(())
    }
}

pub enum Int8SemanticError {
    Contract, WorkBudget, Accounting, Cancelled(DecodeCancellationKind),
    Extraction(Int8ExtractError), Semantic(SemanticError), Judge(Int8JudgeError),
}
impl fmt::Display for Int8SemanticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "int8 semantic extraction contract refused",
            Self::WorkBudget => "int8 semantic extraction whole-request work exceeded",
            Self::Accounting => "int8 semantic extraction completion mismatch",
            Self::Cancelled(_) => "int8 semantic extraction cancelled",
            Self::Extraction(_) => "int8 semantic extraction native extraction failed",
            Self::Semantic(_) => "int8 semantic extraction claim or result refused",
            Self::Judge(_) => "int8 semantic extraction complete judgment failed",
        })
    }
}
impl fmt::Debug for Int8SemanticError { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) } }
impl Error for Int8SemanticError {}
impl From<Int8ExtractError> for Int8SemanticError { fn from(e: Int8ExtractError) -> Self { Self::Extraction(e) } }
impl From<ExtractError> for Int8SemanticError { fn from(e: ExtractError) -> Self { Self::Extraction(e.into()) } }
impl From<SemanticError> for Int8SemanticError { fn from(e: SemanticError) -> Self { Self::Semantic(e) } }
impl From<Int8JudgeError> for Int8SemanticError { fn from(e: Int8JudgeError) -> Self { Self::Judge(e) } }
impl Int8SemanticError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> {
        match self { Self::Cancelled(c) => Some(*c), Self::Extraction(e) => e.cancellation(),
            Self::Judge(e) => e.cancellation(), _ => None }
    }
}

/// The exact input policy and cumulative preparation work across the original
/// schema/source and every correlated claim/evidence prompt. Byte-default
/// output omits this extension; compact input remains an explicit candidate.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Int8SemanticEncoding {
    pub policy: UntrustedEncoding,
    pub work: SafeBpeWork,
}
impl Int8SemanticEncoding {
    pub(crate) fn from_work(policy: &UntrustedEncoding, work: SafeBpeWork)
        -> Result<Option<Self>, Int8SemanticError> {
        policy.validate().map_err(|_| Int8SemanticError::Contract)?;
        match policy {
            UntrustedEncoding::ByteFallback => {
                if work != SafeBpeWork::default() { return Err(Int8SemanticError::Accounting); }
                Ok(None)
            }
            UntrustedEncoding::SafeBpeV1(limits) => {
                if work.input_bytes() > limits.max_input_bytes || work.output_tokens() > limits.max_output_tokens
                    || work.pair_checks() > limits.max_pair_checks || work.pair_bytes() > limits.max_pair_bytes {
                    return Err(Int8SemanticError::WorkBudget);
                }
                Ok(Some(Self { policy: policy.clone(), work }))
            }
        }
    }
}

/// Construct from the real pinned extraction factory, not a saved JSON result.
/// The exact original source and schema stay attached throughout both stages.
pub struct PreparedInt8SemanticExtraction {
    extraction: PreparedInt8BatchExtraction,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SemanticOptions,
}
impl PreparedInt8SemanticExtraction {
    pub fn new<C: DecodeStepControl>(extraction: PreparedInt8BatchExtraction, judge: Arc<JudgePlanner>,
        judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SemanticOptions, control: &mut C) -> Result<Self, Int8SemanticError> {
        poll(control)?;
        options.validate()?;
        let source = extraction.source();
        if source.document_encoding() != judge.document_encoding()
            || matches!(source.document_encoding(), UntrustedEncoding::SafeBpeV1(_))
                != source.input_encoding_work().is_some() {
            return Err(Int8SemanticError::Contract);
        }
        Int8SemanticEncoding::from_work(source.document_encoding(),
            source.input_encoding_work().unwrap_or_default())?;
        check_judge_binding(extraction.execution_identity(), &judge, &judge_identity)?;
        let schema = extraction.extraction_plan().semantic_schema(extraction.task_plan(), extraction.source())?;
        claims::validate_rules(schema, &options.specification.claims, options.limits)?;
        // Refuse source/evidence-policy mismatch BEFORE extraction. Claims and
        // their dynamic prompts do not exist yet; do not invent placeholder ones.
        partition_evidence(extraction.source().text(), options.specification.judge_policy)
            .map_err(SemanticError::from)?;
        if !fits(extraction.planned_work(), options.max_model_work) { return Err(Int8SemanticError::WorkBudget); }
        check_size(&judge_identity, 16 * 1024)?;
        poll(control)?;
        Ok(Self { extraction, judge, judge_identity, judge_limits, options })
    }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.extraction.execution_identity() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn extraction_reserved_work(&self) -> Int8Work { self.extraction.planned_work() }
    pub fn extraction_selected_rows(&self) -> Option<crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits> {
        self.extraction.extraction_plan().selected_rows()
    }
    pub fn max_model_work(&self) -> Int8Work { self.options.max_model_work }
    pub fn extraction_budget(&self) -> TaskBudget { *self.extraction.task_plan().ir().budget() }
    pub fn judge_budget(&self) -> TaskBudget { self.options.specification.judge_budget }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn source_bytes(&self) -> usize { self.extraction.source().text().len() }
    pub fn input_encoding(&self) -> &UntrustedEncoding {
        self.extraction.source().document_encoding()
    }
    /// Includes the original schema and source, never a fresh review allowance.
    pub fn input_encoding_work(&self) -> Option<SafeBpeWork> {
        self.extraction.source().input_encoding_work()
    }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, Int8SemanticError> {
        self.judge.document_encoding_workspace_bytes().map_err(SemanticError::from).map_err(Into::into)
    }
    pub fn semantic_limits(&self) -> SemanticLimits { self.options.limits }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }

    /// The caller owns native/preparation/output admission. All actual judge
    /// prompts are compiled and preflighted BEFORE the first second-reader
    /// forward. Any field failure returns no combined result, never Unsupported.
    pub fn execute_with_control<C: DecodeStepControl>(self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64, control: &mut C)
        -> Result<Int8SemanticExtractionRun, Int8SemanticError> {
        self.execute_retained_with_control(engine, vocabulary, masks, mask_visits, None, control)
    }

    /// Reuse bounded layer-major prompt scratch across extraction and every
    /// complete judge head. Full-vocabulary scoring and the all-judges
    /// preflight barrier are identical to sequential prompt execution.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64,
        prefill: Int8PrefillLimits, control: &mut C)
        -> Result<Int8SemanticExtractionRun, Int8SemanticError> {
        self.execute_retained_with_control(engine, vocabulary, masks, mask_visits, Some(prefill), control)
    }

    /// The admitted host keeps the original schema, source and judge planner
    /// outside the scoped callback until all persistent workers have joined.
    /// Public execution still consumes the preparation exactly once; this
    /// borrowing seam cannot renew its native or tokenizer work allowances.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_retained_with_control<C: DecodeStepControl>(&self,
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        masks: MaskWorkLimits, mask_visits: u64, prefill: Option<Int8PrefillLimits>, control: &mut C)
        -> Result<Int8SemanticExtractionRun, Int8SemanticError> {
        self.execute_with_prefill(engine, vocabulary, masks, mask_visits, prefill, None, control)
    }

    /// Resident adapters own this nonrenewable invocation ledger. The original
    /// extraction preparation has already debited it exactly once; only actual
    /// review deltas are added here, including failed or cancelled planning.
    /// Every record still obeys its original complete-document policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_with_invocation_encoding_work<C: DecodeStepControl>(self,
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        masks: MaskWorkLimits, mask_visits: u64, prefill: Option<Int8PrefillLimits>,
        used: &mut SafeBpeWork, total: Option<SafeBpeWorkLimits>, control: &mut C)
        -> Result<Int8SemanticExtractionRun, Int8SemanticError> {
        poll(control)?;
        let invocation = InvocationEncoding::new(self.input_encoding(),
            self.input_encoding_work().unwrap_or_default(), used, total)?;
        self.execute_with_prefill(engine, vocabulary, masks, mask_visits, prefill, invocation, control)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_with_prefill<C: DecodeStepControl>(&self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64,
        prefill: Option<Int8PrefillLimits>, invocation: Option<InvocationEncoding<'_>>, control: &mut C)
        -> Result<Int8SemanticExtractionRun, Int8SemanticError> {
        poll(control)?;
        if let Some(limits) = prefill { limits.validate().map_err(Int8JudgeError::from)?; }
        if masks.max_trie_node_visits == 0 || masks.checkpoint_interval_nodes == 0 || mask_visits == 0 {
            return Err(Int8SemanticError::Contract);
        }
        let kv = self.check_capacity(engine)?;
        let reserved = self.extraction.planned_work();
        let budget = Int8JsonBudget { native: Int8RunBudget::exact(reserved), json: JsonWorkBudget {
            max_forward_positions: reserved.forward_positions, max_projected_logits: reserved.projected_logits,
            max_kv_bytes: kv, max_total_mask_node_visits: mask_visits, mask_limits: masks } };
        let extraction = match prefill {
            None => self.extraction.extraction_plan().execute(engine, self.execution_identity(),
                vocabulary, budget, control),
            Some(prefill) => self.extraction.extraction_plan().execute_layer_major(engine,
                self.execution_identity(), vocabulary, budget, prefill, control),
        }?;
        self.check_capacity(engine)?;
        let review = match invocation {
            None => self.prepare_review(extraction, control),
            Some(invocation) => self.prepare_review_with_invocation(extraction, invocation, control),
        }?;
        for plan in &review.judges {
            poll(control)?;
            plan.preflight(plan.execution_identity(), engine, Int8ScoringBudget {
                native: Int8RunBudget::exact(plan.planned_work()), max_kv_bytes: kv })?;
        }
        let mut results = vector(review.judges.len())?;
        for plan in &review.judges {
            poll(control)?;
            let budget = Int8ScoringBudget { native: Int8RunBudget::exact(plan.planned_work()), max_kv_bytes: kv };
            results.push(match prefill {
                None => plan.execute_with_control(plan.execution_identity(), engine, budget, control),
                Some(prefill) => plan.execute_layer_major_with_control(plan.execution_identity(), engine,
                    budget, prefill, control),
            }?);
            self.check_capacity(engine)?;
        }
        self.finish(review, results, control)
    }
    fn check_capacity(&self, engine: &StrictInt8Engine<'_>) -> Result<u64, Int8SemanticError> {
        let positions = engine.kv_cache().capacity_positions();
        let cap = self.extraction_budget().max_kv_bytes.min(self.judge_budget().max_kv_bytes);
        if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0)
            || self.extraction_reserved_work().forward_positions > positions as u64 {
            return Err(Int8SemanticError::Contract);
        }
        (positions as u64).checked_mul(KV_BYTES_PER_TOKEN as u64).filter(|&n| n != 0 && n <= cap)
            .ok_or(Int8SemanticError::Contract)
    }
    // Private composition seam. Public execution above always obtains this
    // value from the real native extraction, never from caller-supplied output.
    fn prepare_review<C: DecodeStepControl>(&self, extraction: Int8ExtractRun, control: &mut C)
        -> Result<Review, Int8SemanticError> {
        self.prepare_review_inner(extraction, None, control)
    }
    fn prepare_review_with_invocation<C: DecodeStepControl>(&self, extraction: Int8ExtractRun,
        invocation: InvocationEncoding<'_>, control: &mut C) -> Result<Review, Int8SemanticError> {
        self.prepare_review_inner(extraction, Some(invocation), control)
    }
    fn prepare_review_inner<C: DecodeStepControl>(&self, extraction: Int8ExtractRun,
        mut invocation: Option<InvocationEncoding<'_>>, control: &mut C) -> Result<Review, Int8SemanticError> {
        poll(control)?;
        self.extraction.extraction_plan().verify_completed(&extraction)?;
        let l = self.options.limits;
        let value = parse_json_with_limits(&extraction.result.output.json, JsonLimits {
            max_input_bytes: l.max_input_json_bytes, max_string_lexeme_bytes: l.max_input_json_bytes,
            max_container_entries: l.max_walk_nodes, ..JsonLimits::default()
        }).map_err(|_| Int8SemanticError::Contract)?;
        let schema = self.extraction.extraction_plan().semantic_schema(self.extraction.task_plan(), self.extraction.source())?;
        let fields = claims::render_fields(schema, &value, &self.options.specification.claims, l)?;
        poll(control)?;
        let count = fields.iter().filter(|f| f.claim.is_some()).count();
        let mut judges = vector(count)?;
        let mut work = Int8Work::default();
        let mut encoding_work = self.input_encoding_work().unwrap_or_default();
        let s = &self.options.specification;
        let context = PlanContext::new(&self.judge_identity, s.judge_budget).map_err(|_| Int8SemanticError::Contract)?;
        let mut logits_left = l.max_total_projected_logits;
        // Conservative per-field shares bound all retained plans. No prompt
        // tokens or projected-logit allowance is renewed for each field.
        let prompt_share = l.max_total_prompt_tokens / count.max(1);
        for field in &fields {
            let Some(claim) = &field.claim else { continue; };
            poll(control)?;
            let limits = JudgeLimits {
                max_total_prompt_tokens: self.judge_limits.max_total_prompt_tokens.min(prompt_share),
                max_total_projected_logits: self.judge_limits.max_total_projected_logits.min(logits_left),
                ..self.judge_limits };
            let request = JudgeRequest::Faithfulness { source: copy(self.extraction.source().text())?, claim: copy(claim)?,
                policy: s.judge_policy, budget: s.judge_budget };
            let plan = match invocation.as_mut() {
                None => self.judge.plan_int8_with_encoding_work(&request, &context, limits,
                    control, &mut encoding_work),
                Some(invocation) => {
                    let effective = invocation.remaining_policy(self.input_encoding(), encoding_work)?;
                    let mut delta = SafeBpeWork::default();
                    let result = self.judge.plan_int8_with_encoding_budget(&request, &context,
                        limits, control, &effective, &mut delta);
                    // Commit both counters before propagating a failed planner.
                    // A rejected claim never restores already consumed work.
                    invocation.debit(&mut encoding_work, delta)?;
                    result
                }
            }?;
            logits_left = logits_left.checked_sub(plan.planned_work().projected_logits).ok_or(Int8SemanticError::WorkBudget)?;
            work = plus(work, plan.planned_work())?;
            // Charge the original maximum extraction reservation, NOT its
            // smaller early-EOS actual work. No partial set of judges can run.
            if !fits(plus(self.extraction_reserved_work(), work)?, self.options.max_model_work) {
                return Err(Int8SemanticError::WorkBudget);
            }
            judges.push(plan);
        }
        Int8SemanticEncoding::from_work(self.input_encoding(), encoding_work)?;
        poll(control)?;
        Ok(Review { extraction, fields, judges, work, encoding_work })
    }
    fn finish<C: DecodeStepControl>(&self, review: Review, results: Vec<Int8JudgeRun>, control: &mut C)
        -> Result<Int8SemanticExtractionRun, Int8SemanticError> {
        poll(control)?;
        if results.len() != review.judges.len() { return Err(Int8SemanticError::Accounting); }
        let mut work = Int8Work::default(); let mut scoring = ScoringWork { prefix_evaluations: 0, scored_edges: 0, projected_logits: 0 };
        let mut encoding_work = self.input_encoding_work().unwrap_or_default();
        let (mut head_count, mut rewound) = (0_usize, 0_u64);
        let mut verified = vector(results.len())?;
        for (plan, run) in review.judges.iter().zip(results) {
            poll(control)?;
            if run.schema_version != 1 || run.execution != INT8_JUDGE_EXECUTION || run.numerics_profile != STRICT_INT8_PROFILE
                || run.model_work != plan.planned_work() || run.head_count != plan.head_count() {
                return Err(Int8SemanticError::Accounting);
            }
            if plan.input_encoding() != self.input_encoding()
                || plan.input_encoding_work().is_some() != self.input_encoding_work().is_some() {
                return Err(Int8SemanticError::Accounting);
            }
            encoding_work = encoding_work.checked_add(plan.input_encoding_work().unwrap_or_default())
                .ok_or(Int8SemanticError::Accounting)?;
            let JudgeResult::Faithfulness(result) = run.result else { return Err(Int8SemanticError::Accounting); };
            if result.work.projected_logits != run.model_work.projected_logits {
                return Err(Int8SemanticError::Accounting);
            }
            work = plus(work, run.model_work)?;
            scoring = super::add_work(scoring, result.work)?;
            head_count = head_count.checked_add(run.head_count).ok_or(Int8SemanticError::Accounting)?;
            rewound = rewound.checked_add(run.rewound_positions).ok_or(Int8SemanticError::Accounting)?;
            verified.push(result);
        }
        if work != review.work || encoding_work != review.encoding_work {
            return Err(Int8SemanticError::Accounting);
        }
        let attempted = verified.len(); let mut verified = verified.into_iter(); let mut fields = vector(review.fields.len())?;
        let mut checked = 0;
        for field in review.fields {
            poll(control)?;
            let judge = if field.claim.is_some() { Some(verified.next().ok_or(Int8SemanticError::Accounting)?) } else { None };
            let status = match judge.as_ref().and_then(|j| j.relation) {
                Some(FaithfulnessRelation::Entailed) => SemanticFieldStatus::Entailed,
                Some(FaithfulnessRelation::Contradicted) => SemanticFieldStatus::Contradicted,
                Some(FaithfulnessRelation::Unsupported) => SemanticFieldStatus::Unsupported,
                None => SemanticFieldStatus::NotChecked,
            };
            if status != SemanticFieldStatus::NotChecked { checked += 1; }
            let not_checked = if judge.is_some() && status == SemanticFieldStatus::NotChecked {
                Some(SemanticNotChecked::JudgeAbstained) } else { field.not_checked };
            fields.push(SemanticFieldResult { json_pointer: field.pointer, status, not_checked,
                claim_rule_id: field.rule_id, rendered_claim: field.claim,
                same_model_correlated: judge.as_ref().map(|_| true), judge });
        }
        if verified.next().is_some() { return Err(Int8SemanticError::Accounting); }
        let reserved = plus(self.extraction_reserved_work(), work)?;
        let actual = plus(review.extraction.model_work, work)?;
        if !fits(actual, reserved) || !fits(reserved, self.options.max_model_work) { return Err(Int8SemanticError::Accounting); }
        let run = Int8SemanticExtractionRun { schema_version: 1, execution: INT8_SEMANTIC_EXECUTION,
            numerics_profile: STRICT_INT8_PROFILE, extraction_reserved_work: self.extraction_reserved_work(),
            semantic_model_work: work, reserved_model_work: reserved, model_work: actual,
            judge_head_count: head_count, rewound_positions: rewound, extraction: review.extraction,
            input_encoding: Int8SemanticEncoding::from_work(self.input_encoding(), review.encoding_work)?,
            semantic: SemanticVerificationReceipt { schema_version: 1, algorithm: SEMANTIC_VERIFICATION_VERSION.to_owned(),
                claim_rendering: CLAIM_RENDER_VERSION.to_owned(), judge_algorithm: FAITHFULNESS_VERSION.to_owned(),
                specification_revision: self.options.specification.revision.clone(),
                calibration: "experimental_uncalibrated_diagnostic_only".to_owned(), same_model_correlated: true,
                attempted_fields: attempted, checked_fields: checked, not_checked_fields: fields.len() - checked, fields, work: scoring } };
        check_size(&run, self.max_result_bytes())?;
        poll(control)?;
        Ok(run)
    }
}
struct Review {
    extraction: Int8ExtractRun, fields: Vec<RenderedField>, judges: Vec<PreparedInt8Judge>,
    work: Int8Work, encoding_work: SafeBpeWork,
}

/// Borrowed only while a complete document executes; the resident processor
/// remains the sole owner of the invocation counter between records/epochs.
struct InvocationEncoding<'a> {
    used: &'a mut SafeBpeWork,
    limits: SafeBpeWorkLimits,
}
impl<'a> InvocationEncoding<'a> {
    fn new(policy: &UntrustedEncoding, initial: SafeBpeWork, used: &'a mut SafeBpeWork,
        limits: Option<SafeBpeWorkLimits>) -> Result<Option<Self>, Int8SemanticError> {
        Int8SemanticEncoding::from_work(policy, initial)?;
        match (policy, limits) {
            (UntrustedEncoding::ByteFallback, None) if *used == SafeBpeWork::default() => Ok(None),
            (UntrustedEncoding::SafeBpeV1(_), Some(limits)) => {
                limits.validate().map_err(|_| Int8SemanticError::Contract)?;
                if used.checked_sub(initial).is_none() { return Err(Int8SemanticError::Accounting); }
                if !encoding_fits(*used, limits) { return Err(Int8SemanticError::WorkBudget); }
                Ok(Some(Self { used, limits }))
            }
            _ => Err(Int8SemanticError::Contract),
        }
    }
    fn remaining_policy(&self, policy: &UntrustedEncoding, document: SafeBpeWork)
        -> Result<UntrustedEncoding, Int8SemanticError> {
        let UntrustedEncoding::SafeBpeV1(call) = policy else { return Err(Int8SemanticError::Contract); };
        let document_limits = SafeBpeWorkLimits {
            max_input_bytes: call.max_input_bytes as u64, max_output_tokens: call.max_output_tokens as u64,
            max_pair_checks: call.max_pair_checks, max_pair_bytes: call.max_pair_bytes,
        };
        let left = document_limits.remaining_call(document, *call)
            .map_err(|_| Int8SemanticError::WorkBudget)?;
        self.limits.remaining_call(*self.used, left).map(UntrustedEncoding::SafeBpeV1)
            .map_err(|_| Int8SemanticError::WorkBudget)
    }
    fn debit(&mut self, document: &mut SafeBpeWork, delta: SafeBpeWork)
        -> Result<(), Int8SemanticError> {
        let next_document = document.checked_add(delta).ok_or(Int8SemanticError::Accounting)?;
        let next_invocation = self.used.checked_add(delta).ok_or(Int8SemanticError::Accounting)?;
        if !encoding_fits(next_invocation, self.limits) { return Err(Int8SemanticError::Accounting); }
        *document = next_document;
        *self.used = next_invocation;
        Ok(())
    }
}
fn encoding_fits(work: SafeBpeWork, limits: SafeBpeWorkLimits) -> bool {
    work.input_bytes() as u64 <= limits.max_input_bytes
        && work.output_tokens() as u64 <= limits.max_output_tokens
        && work.pair_checks() <= limits.max_pair_checks && work.pair_bytes() <= limits.max_pair_bytes
}

#[derive(Serialize)]
pub struct Int8SemanticExtractionRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub numerics_profile: &'static str,
    pub extraction_reserved_work: Int8Work,
    pub semantic_model_work: Int8Work,
    pub reserved_model_work: Int8Work,
    pub model_work: Int8Work,
    pub judge_head_count: usize,
    pub rewound_positions: u64,
    /// Original JSON and native evidence are never rewritten or replaced.
    pub extraction: Int8ExtractRun,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding: Option<Int8SemanticEncoding>,
    pub semantic: SemanticVerificationReceipt,
}
impl Int8SemanticExtractionRun {
    /// The completed report must retain the admitted policy and every byte,
    /// token and pair operation already spent preparing the original request.
    pub(crate) fn verify_input_encoding(&self, policy: &UntrustedEncoding, initial: SafeBpeWork)
        -> Result<(), Int8SemanticError> {
        let actual = self.input_encoding.as_ref().map(|encoding| encoding.work).unwrap_or_default();
        if actual.checked_sub(initial).is_none()
            || self.input_encoding != Int8SemanticEncoding::from_work(policy, actual)? {
            return Err(Int8SemanticError::Accounting);
        }
        Ok(())
    }
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), Int8SemanticError> {
    match control.prefill_checkpoint(0) { Some(c) => Err(Int8SemanticError::Cancelled(c)), None => Ok(()) }
}
/// Validate the fixed genuine compiler pair without inventing a document.
pub(crate) fn check_judge_binding(extraction: &ExecutionIdentity, judge: &JudgePlanner,
    identity: &ExecutionIdentity) -> Result<(), Int8SemanticError> {
    identity.validate().map_err(|_| Int8SemanticError::Contract)?;
    crate::native_engine::constrained_int8::check_profile(extraction).map_err(Int8ExtractError::from)?;
    crate::native_engine::constrained_int8::check_profile(identity).map_err(Int8ExtractError::from)?;
    if extraction.task_spec != "extract-v1" || identity.task_spec != "judge-v1"
        || identity.tokenizer_digest != judge.tokenizer_digest()
        || identity.template_digest != *judge.template_digest() {
        return Err(Int8SemanticError::Contract);
    }
    same_model(extraction, identity)
}
fn same_model(a: &ExecutionIdentity, b: &ExecutionIdentity) -> Result<(), Int8SemanticError> {
    // Normalize ONLY task-owned identities; all model, host and future fields
    // remain in structural equality. Do not merely compare a short model ID.
    let mut normalized = a.clone();
    normalized.task_spec = b.task_spec.clone(); normalized.template_digest = b.template_digest;
    normalized.taskir_digest = b.taskir_digest; normalized.prompt_digest = b.prompt_digest;
    normalized.schema_digest = b.schema_digest; normalized.grammar_compiler_version = b.grammar_compiler_version.clone();
    normalized.sampler_version = b.sampler_version.clone(); normalized.calibration_digest = b.calibration_digest;
    normalized.decision_policy_digest = b.decision_policy_digest;
    if &normalized != b { return Err(Int8SemanticError::Contract); }
    Ok(())
}
fn fits(a: Int8Work, b: Int8Work) -> bool {
    a.forward_positions <= b.forward_positions && a.projected_logits <= b.projected_logits
        && a.attention_pairs <= b.attention_pairs && a.projections.fits(b.projections)
}
fn plus(a: Int8Work, b: Int8Work) -> Result<Int8Work, Int8SemanticError> {
    a.checked_add(b).map_err(|_| Int8SemanticError::WorkBudget)
}
fn vector<T>(n: usize) -> Result<Vec<T>, Int8SemanticError> {
    let mut out = Vec::new(); out.try_reserve_exact(n).map_err(|_| SemanticError::AllocationRefused)?; Ok(out)
}
fn copy(text: &str) -> Result<String, Int8SemanticError> {
    let mut out = String::new(); out.try_reserve_exact(text.len()).map_err(|_| SemanticError::AllocationRefused)?;
    out.push_str(text); Ok(out)
}

#[cfg(test)] mod tests;
