//! Native INT8 summaries and passage answers with explicit complete-source
//! faithfulness review. The generated result remains unchanged. A second read
//! is a correlated diagnostic, never citation entailment or automatic acceptance.
use super::*;
use std::collections::BTreeSet;
use crate::{
    grammar::mask::MaskWorkLimits,
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
        kv::KV_BYTES_PER_TOKEN, lmhead::scoring::ScoringWork,
        strict_int8::{Int8RunBudget, prefill::Int8PrefillLimits, scoring::Int8ScoringBudget}},
    tasks::{answer::{AnswerStatus, ANSWER_PASSAGE_LAYOUT_VERSION}, ir::ScoreSpace,
        extract::semantic::int8::Int8SemanticEncoding,
        judge::{partition_evidence, FaithfulnessPolicy, FaithfulnessRelation,
            JudgeLimits, JudgePlanner, JudgeRequest, JudgeResult, FAITHFULNESS_VERSION,
            quantized::{Int8JudgeError, Int8JudgeRun, PreparedInt8Judge, INT8_JUDGE_EXECUTION}},
        mapreduce::count_scalars_with_checkpoints,
        summarize::{CitationGuarantee, SummarySemanticSupport}},
    validation::grounded_fields::VerifiedSourceSpan,
    tokenizer::untrusted::SafeBpeWorkLimits,
};

// These declarative scope/layout/diagnostic types have no numerical backend.
// Reusing them keeps the source and claim semantics identical across profiles.
pub use crate::tasks::source_planning::grouped_int4::semantic::{
    SourceSemanticEvidenceLayout, SourceSemanticInputFacts, SourceSemanticLimits,
    SourceSemanticNoCheck, SourceSemanticPassage, SourceSemanticReceipt,
    SourceSemanticStatement, SourceSemanticStatus, SourceSemanticTarget,
    SOURCE_SEMANTIC_CALIBRATION, SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_SCOPE,
    SOURCE_SEMANTIC_VERSION,
};

pub const INT8_SOURCE_SEMANTIC_EXECUTION: &str = "portable-int8-source-correlated-second-reader-v1";
const PASSAGE_JOIN: &str = "\n\n";

/// One explicit policy and five-axis native allowance cover the maximum
/// original generation reservation and every complete second-reader head.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Int8SourceSemanticOptions {
    pub schema_version: u32,
    pub experimental_opt_in: bool,
    pub judge_policy: FaithfulnessPolicy,
    pub judge_budget: TaskBudget,
    pub limits: SourceSemanticLimits,
    pub max_model_work: Int8Work,
}
impl Int8SourceSemanticOptions {
    pub fn validate(&self) -> Result<(), Int8SourceSemanticError> {
        self.limits.validate().map_err(|_| Int8SourceSemanticError::Contract)?;
        self.judge_policy.validate().map_err(Int8JudgeError::from)?;
        self.judge_budget.validate().map_err(|_| Int8SourceSemanticError::Contract)?;
        let w = self.max_model_work;
        if self.schema_version != 1 || !self.experimental_opt_in
            || self.judge_budget.max_output_bytes > self.limits.max_output_bytes
            || w.forward_positions == 0 || w.projected_logits == 0 || w.attention_pairs == 0
            || w.projections.dot_products == 0 || w.projections.multiply_accumulates == 0 {
            return Err(Int8SourceSemanticError::Contract);
        }
        Ok(())
    }
    /// Geometry only. Construction separately binds the complete request to
    /// the sealed native plan; these public facts cannot authorize inference.
    pub fn input_facts(&self, request: &SourceTaskRequest) -> Result<SourceSemanticInputFacts, Int8SourceSemanticError> {
        self.validate()?;
        request.budget().validate().map_err(|_| Int8SourceSemanticError::Contract)?;
        if request.budget().max_output_bytes > self.limits.max_output_bytes {
            return Err(Int8SourceSemanticError::Contract);
        }
        let facts = match request {
            SourceTaskRequest::Summarize { document, options, .. } => {
                options.validate().map_err(Int8SourceError::from)?;
                if options.max_bullets > self.limits.max_statements { return Err(Int8SourceSemanticError::Contract); }
                SourceSemanticInputFacts { source_bytes: document.len(), question_bytes: 0, passage_count: 0 }
            }
            SourceTaskRequest::Answer { question, passages, options, .. } => {
                options.validate().map_err(Int8SourceError::from)?;
                if question.len() > self.limits.max_claim_bytes || question.trim().is_empty()
                    || passages.is_empty() || passages.len() > 1024 {
                    return Err(Int8SourceSemanticError::Contract);
                }
                let mut ids = BTreeSet::new();
                let mut source_bytes = PASSAGE_JOIN.len().checked_mul(passages.len() - 1)
                    .ok_or(Int8SourceSemanticError::Contract)?;
                for passage in passages {
                    source_bytes = source_bytes.checked_add(passage.text.len()).ok_or(Int8SourceSemanticError::Contract)?;
                    if passage.id.is_empty() || passage.id.len() > 128 || !ids.insert(passage.id.as_str())
                        || source_bytes > self.limits.max_source_bytes || passage.text.trim().is_empty() {
                        return Err(Int8SourceSemanticError::Contract);
                    }
                }
                SourceSemanticInputFacts { source_bytes, question_bytes: question.len(), passage_count: passages.len() }
            }
            _ => return Err(Int8SourceSemanticError::Contract),
        };
        if facts.source_bytes == 0 || facts.source_bytes > self.limits.max_source_bytes {
            return Err(Int8SourceSemanticError::Contract);
        }
        Ok(facts)
    }
    pub fn policy_digest(&self) -> Result<Sha256Digest, Int8SourceSemanticError> {
        self.validate()?;
        let bytes = canonjson::canonical_bytes(&(INT8_SOURCE_SEMANTIC_EXECUTION,
            SOURCE_SEMANTIC_VERSION, SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_SCOPE, self))
            .map_err(|_| Int8SourceSemanticError::Serialization)?;
        Ok(Sha256Digest::of_bytes(&bytes))
    }
    /// Refuse an evidence policy that cannot cover the COMPLETE original
    /// source. Question and passage IDs never become factual evidence.
    pub fn validate_evidence_with_control<C: DecodeStepControl>(&self, request: &SourceTaskRequest,
        control: &mut C) -> Result<SourceSemanticInputFacts, Int8SourceSemanticError> {
        poll(control)?;
        let facts = self.input_facts(request)?;
        match request {
            SourceTaskRequest::Summarize { document, .. } => check_evidence(document, self.judge_policy, control)?,
            SourceTaskRequest::Answer { passages, .. } => {
                let (source, _) = join_passages(passages, facts.source_bytes, control)?;
                check_evidence(&source, self.judge_policy, control)?;
            }
            _ => return Err(Int8SourceSemanticError::Contract),
        }
        poll(control)?;
        Ok(facts)
    }
}

pub enum Int8SourceSemanticError {
    Contract, InputMismatch, WorkBudget, ClaimBudget, Accounting, Allocation, Serialization,
    Cancelled(DecodeCancellationKind), Source(Int8SourceError), Judge(Int8JudgeError),
}
impl fmt::Display for Int8SourceSemanticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Contract => "INT8 source review configuration refused",
            Self::InputMismatch => "INT8 source review original request or evidence differs",
            Self::WorkBudget => "INT8 source review whole-request native work exceeded",
            Self::ClaimBudget => "INT8 source review complete statement allowance exceeded",
            Self::Accounting => "INT8 source review complete-result accounting diverged",
            Self::Allocation => "INT8 source review allocation refused",
            Self::Serialization => "INT8 source review serialization refused",
            Self::Cancelled(_) => "INT8 source review cancelled",
            Self::Source(_) => "INT8 source review generation or source validation failed",
            Self::Judge(_) => "INT8 source review complete faithfulness judgment failed",
        })
    }
}
impl fmt::Debug for Int8SourceSemanticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8SourceSemanticError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Source(e) => Some(e), Self::Judge(e) => Some(e), _ => None }
    }
}
impl From<Int8SourceError> for Int8SourceSemanticError { fn from(e: Int8SourceError) -> Self { Self::Source(e) } }
impl From<ExtractError> for Int8SourceSemanticError { fn from(e: ExtractError) -> Self { Self::Source(e.into()) } }
impl From<Int8JudgeError> for Int8SourceSemanticError { fn from(e: Int8JudgeError) -> Self { Self::Judge(e) } }
impl Int8SourceSemanticError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> {
        match self { Self::Cancelled(c) => Some(*c), Self::Source(e) => e.cancellation(),
            Self::Judge(e) => e.cancellation(), _ => None }
    }
}

struct EvidenceContext {
    source: String,
    question: Option<String>,
    layout: SourceSemanticEvidenceLayout,
    facts: SourceSemanticInputFacts,
}
impl EvidenceContext {
    fn new<C: DecodeStepControl>(request: SourceTaskRequest, options: &Int8SourceSemanticOptions,
        control: &mut C) -> Result<Self, Int8SourceSemanticError> {
        poll(control)?;
        let facts = options.input_facts(&request)?;
        let (source, question, layout) = match request {
            SourceTaskRequest::Summarize { document, .. } => {
                let scalars = count_scalars_with_checkpoints(&document, &mut || poll(control))?;
                let span = VerifiedSourceSpan { byte_start: 0, byte_end: document.len(),
                    scalar_start: 0, scalar_end: scalars };
                (document, None, SourceSemanticEvidenceLayout::Document { span })
            }
            SourceTaskRequest::Answer { question, passages, .. } => {
                let (source, layout) = join_passages(&passages, facts.source_bytes, control)?;
                (source, Some(question), SourceSemanticEvidenceLayout::Passages {
                    profile: ANSWER_PASSAGE_LAYOUT_VERSION, passages: layout })
            }
            _ => return Err(Int8SourceSemanticError::Contract),
        };
        check_evidence(&source, options.judge_policy, control)?;
        if source.len() != facts.source_bytes { return Err(Int8SourceSemanticError::InputMismatch); }
        Ok(Self { source, question, layout, facts })
    }

    /// Copy only bounded result metadata. Original evidence, question and
    /// passage IDs stay attached to the admitted request through worker drain.
    fn output_layout<C: DecodeStepControl>(&self, control: &mut C)
        -> Result<SourceSemanticEvidenceLayout, Int8SourceSemanticError> {
        Ok(match &self.layout {
            SourceSemanticEvidenceLayout::Document { span } =>
                SourceSemanticEvidenceLayout::Document { span: *span },
            SourceSemanticEvidenceLayout::Passages { profile, passages } => {
                let mut output = vector(passages.len())?;
                for passage in passages {
                    poll(control)?;
                    output.push(SourceSemanticPassage { passage_id: copy(&passage.passage_id)?, span: passage.span });
                }
                SourceSemanticEvidenceLayout::Passages { profile: *profile, passages: output }
            }
        })
    }
}

/// A consumed original plan plus its exact original request. Neither a saved
/// JSON result nor a substituted document can enter this native composition.
pub struct PreparedInt8SourceSemantic {
    source_task: PreparedInt8SourceTask,
    evidence: EvidenceContext,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_limits: JudgeLimits,
    options: Int8SourceSemanticOptions,
    policy_digest: Sha256Digest,
}
impl PreparedInt8SourceSemantic {
    #[allow(clippy::too_many_arguments)]
    pub fn new<C: DecodeStepControl>(source_task: PreparedInt8SourceTask, request: SourceTaskRequest,
        judge: Arc<JudgePlanner>, judge_identity: ExecutionIdentity, judge_limits: JudgeLimits,
        options: Int8SourceSemanticOptions, control: &mut C) -> Result<Self, Int8SourceSemanticError> {
        poll(control)?;
        check_configuration(&source_task, &request, &judge, &judge_identity, judge_limits, &options)?;
        let evidence = EvidenceContext::new(request, &options, control)?;
        let policy_digest = options.policy_digest()?;
        poll(control)?;
        Ok(Self { source_task, evidence, judge, judge_identity, judge_limits, options, policy_digest })
    }
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.source_task.execution_identity() }
    /// The generation head is fixed before admission; every reviewer still
    /// scores its complete candidates with a full-vocabulary denominator.
    pub fn source_selected_rows(&self) -> Option<Int8JsonSparseLimits> { self.source_task.selected_rows() }
    pub fn source_execution_version(&self) -> &'static str { self.source_task.execution_version() }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn source_reserved_work(&self) -> Int8Work { self.source_task.planned_work() }
    pub fn max_model_work(&self) -> Int8Work { self.options.max_model_work }
    pub fn source_budget(&self) -> TaskBudget { self.source_task.task_budget() }
    pub fn judge_budget(&self) -> TaskBudget { self.options.judge_budget }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_limits }
    pub fn input_facts(&self) -> SourceSemanticInputFacts { self.evidence.facts }
    pub fn semantic_limits(&self) -> SourceSemanticLimits { self.options.limits }
    pub fn policy_digest(&self) -> Sha256Digest { self.policy_digest }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn input_encoding(&self) -> &UntrustedEncoding { self.source_task.input_encoding() }
    pub fn input_encoding_work(&self) -> Option<SafeBpeWork> { self.source_task.input_encoding_work() }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, Int8SourceSemanticError> {
        Ok(self.judge.document_encoding_workspace_bytes().map_err(Int8JudgeError::from)?)
    }

    pub fn execute_with_control<C: DecodeStepControl>(self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64, control: &mut C)
        -> Result<Int8SourceSemanticRun, Int8SourceSemanticError> {
        self.execute_retained_with_control(engine, vocabulary, masks, mask_visits, None, control)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64,
        prefill: Int8PrefillLimits, control: &mut C) -> Result<Int8SourceSemanticRun, Int8SourceSemanticError> {
        self.execute_retained_with_control(engine, vocabulary, masks, mask_visits, Some(prefill), control)
    }
    /// Hosted execution borrows the sealed request from an owner outside the
    /// scoped callback. Public entry points still consume it; no source or
    /// compiler clone substitutes for retaining that original owner until join.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_retained_with_control<C: DecodeStepControl>(&self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64,
        prefill: Option<Int8PrefillLimits>, control: &mut C)
        -> Result<Int8SourceSemanticRun, Int8SourceSemanticError> {
        let result = self.execute_with_prefill(engine, vocabulary, masks, mask_visits, prefill, None, control);
        terminal_result(result, control)
    }
    /// A population owns one actual tokenizer ledger across original source
    /// preparation, every second-reader plan, failed records and flushes.
    /// Source preparation already paid its initial work; add only review work.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_with_invocation_encoding_work<C: DecodeStepControl>(self,
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        masks: MaskWorkLimits, mask_visits: u64, prefill: Option<Int8PrefillLimits>,
        used: &mut SafeBpeWork, total: Option<SafeBpeWorkLimits>, control: &mut C)
        -> Result<Int8SourceSemanticRun, Int8SourceSemanticError> {
        let result = (|| {
            poll(control)?;
            // Population recipes retain their existing full-head contract.
            self.source_task.require_full_projection()?;
            let invocation = InvocationEncoding::new(self.input_encoding(),
                self.input_encoding_work().unwrap_or_default(), used, total)?;
            self.execute_with_prefill(engine, vocabulary, masks, mask_visits, prefill, invocation, control)
        })();
        terminal_result(result, control)
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_with_prefill<C: DecodeStepControl>(&self, engine: &mut StrictInt8Engine<'_>,
        vocabulary: &ExtractionVocabulary, masks: MaskWorkLimits, mask_visits: u64,
        prefill: Option<Int8PrefillLimits>, invocation: Option<InvocationEncoding<'_>>,
        control: &mut C) -> Result<Int8SourceSemanticRun, Int8SourceSemanticError> {
        poll(control)?;
        if let Some(limits) = prefill { limits.validate().map_err(Int8JudgeError::from)?; }
        if masks.max_trie_node_visits == 0 || masks.checkpoint_interval_nodes == 0 || mask_visits == 0 {
            return Err(Int8SourceSemanticError::Contract);
        }
        let kv = self.check_capacity(engine)?;
        let reserved = self.source_reserved_work();
        let budget = Int8JsonBudget { native: Int8RunBudget::exact(reserved), json: JsonWorkBudget {
            max_forward_positions: reserved.forward_positions, max_projected_logits: reserved.projected_logits,
            max_kv_bytes: kv, max_total_mask_node_visits: mask_visits, mask_limits: masks } };
        let source_task = match prefill {
            None => self.source_task.execute_with_control(self.execution_identity(), engine, vocabulary, budget, control),
            Some(prefill) => self.source_task.execute_layer_major_with_control(self.execution_identity(), engine,
                vocabulary, budget, prefill, control),
        }?;
        self.check_capacity(engine)?;
        let review = match invocation {
            None => self.prepare_review(source_task, control),
            Some(invocation) => self.prepare_review_inner(source_task, Some(invocation), control),
        }?;
        // Every dynamic claim and evidence head must be admitted before the
        // first second-reader forward. Never return a partially reviewed value.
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
    fn check_capacity(&self, engine: &StrictInt8Engine<'_>) -> Result<u64, Int8SourceSemanticError> {
        let model = engine.artifact_identity();
        for identity in [self.execution_identity(), self.judge_identity()] {
            if model.model_id != "Nanbeige4.2-3B" || model.revision != identity.source_revision
                || model.recipe_id != identity.quant_recipe
                || Sha256Digest::from_hex(&model.logical_model_sha256).ok() != Some(identity.logical_model_digest) {
                return Err(Int8SourceSemanticError::Contract);
            }
        }
        let positions = engine.kv_cache().capacity_positions();
        let cap = self.source_budget().max_kv_bytes.min(self.judge_budget().max_kv_bytes);
        if engine.profile() != STRICT_INT8_PROFILE || engine.is_poisoned()
            || !engine.kv_cache().all_slots_have_len(0)
            || self.source_reserved_work().forward_positions > positions as u64 {
            return Err(Int8SourceSemanticError::Contract);
        }
        (positions as u64).checked_mul(KV_BYTES_PER_TOKEN as u64).filter(|&n| n != 0 && n <= cap)
            .ok_or(Int8SourceSemanticError::Contract)
    }
    fn prepare_review<C: DecodeStepControl>(&self, source_task: Int8SourceTaskRun, control: &mut C)
        -> Result<Review, Int8SourceSemanticError> {
        self.prepare_review_inner(source_task, None, control)
    }
    fn prepare_review_inner<C: DecodeStepControl>(&self, source_task: Int8SourceTaskRun,
        mut invocation: Option<InvocationEncoding<'_>>, control: &mut C)
        -> Result<Review, Int8SourceSemanticError> {
        let statements = prepare_statements(&self.source_task, &self.evidence, &source_task, self.options.limits, control)?;
        let count = statements.iter().filter(|s| s.claim.is_some()).count();
        let mut judges = vector(count)?;
        let mut work = Int8Work::default();
        let mut encoding_work = self.input_encoding_work().unwrap_or_default();
        let context = PlanContext::new(&self.judge_identity, self.options.judge_budget)
            .map_err(|_| Int8SourceSemanticError::Contract)?;
        let mut logits_left = self.options.limits.max_total_projected_logits;
        let prompt_share = self.options.limits.max_total_prompt_tokens / count.max(1);
        for statement in &statements {
            let Some(claim) = &statement.claim else { continue; };
            poll(control)?;
            let limits = JudgeLimits {
                max_total_prompt_tokens: self.judge_limits.max_total_prompt_tokens.min(prompt_share),
                max_total_projected_logits: self.judge_limits.max_total_projected_logits.min(logits_left),
                ..self.judge_limits };
            let request = JudgeRequest::Faithfulness { source: copy(&self.evidence.source)?, claim: copy(claim)?,
                policy: self.options.judge_policy, budget: self.options.judge_budget };
            let plan = match invocation.as_mut() {
                None => self.judge.plan_int8_with_encoding_work(&request, &context, limits,
                    control, &mut encoding_work),
                Some(invocation) => {
                    let effective = invocation.remaining_policy(self.input_encoding(), encoding_work)?;
                    let mut delta = SafeBpeWork::default();
                    let result = self.judge.plan_int8_with_encoding_budget(&request, &context,
                        limits, control, &effective, &mut delta);
                    // Refused or cancelled claim preparation still consumes
                    // every completed encoding unit before its error escapes.
                    invocation.debit(&mut encoding_work, delta)?;
                    result
                }
            }?;
            same_model(self.execution_identity(), plan.execution_identity())?;
            logits_left = logits_left.checked_sub(plan.planned_work().projected_logits).ok_or(Int8SourceSemanticError::WorkBudget)?;
            work = plus(work, plan.planned_work())?;
            reserve_combined(self.source_reserved_work(), work, self.options.max_model_work)?;
            judges.push(plan);
        }
        Int8SemanticEncoding::from_work(self.input_encoding(), encoding_work)
            .map_err(|_| Int8SourceSemanticError::Accounting)?;
        poll(control)?;
        Ok(Review { source_task, statements, judges, work, encoding_work })
    }
    fn finish<C: DecodeStepControl>(&self, review: Review, results: Vec<Int8JudgeRun>, control: &mut C)
        -> Result<Int8SourceSemanticRun, Int8SourceSemanticError> {
        let (statements, semantic_model_work, scoring, judge_head_count, rewound_positions) =
            finish_statements(&review.statements, &review.judges, results, self.options.judge_policy, control)?;
        let mut encoding_work = self.input_encoding_work().unwrap_or_default();
        for plan in &review.judges {
            if plan.input_encoding() != self.input_encoding()
                || plan.input_encoding_work().is_some() != self.input_encoding_work().is_some() {
                return Err(Int8SourceSemanticError::Accounting);
            }
            encoding_work = encoding_work.checked_add(plan.input_encoding_work().unwrap_or_default())
                .ok_or(Int8SourceSemanticError::Accounting)?;
        }
        if semantic_model_work != review.work || encoding_work != review.encoding_work {
            return Err(Int8SourceSemanticError::Accounting);
        }
        let source_reserved_work = self.source_reserved_work();
        let reserved_model_work = reserve_combined(source_reserved_work, semantic_model_work, self.max_model_work())?;
        let model_work = plus(review.source_task.model_work, semantic_model_work)?;
        if !fits(model_work, reserved_model_work) { return Err(Int8SourceSemanticError::Accounting); }
        let attempted_statements = review.judges.len();
        let decided_statements = statements.iter().filter(|s| matches!(s.status, SourceSemanticStatus::Entailed
            | SourceSemanticStatus::Contradicted | SourceSemanticStatus::Unsupported)).count();
        let abstained_statements = statements.iter().filter(|s| s.status == SourceSemanticStatus::JudgeAbstained).count();
        let not_checked_statements = statements.iter().filter(|s| s.status == SourceSemanticStatus::NotChecked).count();
        if attempted_statements != decided_statements + abstained_statements
            || statements.len() != attempted_statements + not_checked_statements {
            return Err(Int8SourceSemanticError::Accounting);
        }
        let input_encoding = Int8SemanticEncoding::from_work(self.input_encoding(), review.encoding_work)
            .map_err(|_| Int8SourceSemanticError::Accounting)?;
        let cap = self.max_result_bytes();
        let run = Int8SourceSemanticRun { schema_version: 1, execution: INT8_SOURCE_SEMANTIC_EXECUTION,
            numerics_profile: STRICT_INT8_PROFILE, source_reserved_work, semantic_model_work,
            reserved_model_work, model_work, judge_head_count, rewound_positions, source_task: review.source_task,
            semantic: SourceSemanticReceipt { schema_version: 1, algorithm: SOURCE_SEMANTIC_VERSION,
                claim_rendering: SOURCE_SEMANTIC_CLAIM_VERSION, evidence_scope: SOURCE_SEMANTIC_SCOPE,
                judge_algorithm: FAITHFULNESS_VERSION, calibration: SOURCE_SEMANTIC_CALIBRATION,
                same_model_correlated: true, policy_digest: self.policy_digest, policy: self.options.judge_policy,
                evidence_layout: self.evidence.output_layout(control)?, attempted_statements, decided_statements,
                abstained_statements, not_checked_statements, statements, work: scoring },
            untrusted_fields: ["source_task.result", "semantic.evidence_layout", "semantic.statements"], input_encoding };
        poll(control)?;
        let checked = extract_int8::check_size(&run, cap);
        poll(control)?;
        checked?;
        Ok(run)
    }
}

#[derive(Serialize)]
pub struct Int8SourceSemanticRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub numerics_profile: &'static str,
    pub source_reserved_work: Int8Work,
    pub semantic_model_work: Int8Work,
    pub reserved_model_work: Int8Work,
    pub model_work: Int8Work,
    pub judge_head_count: usize,
    pub rewound_positions: u64,
    pub source_task: Int8SourceTaskRun,
    pub semantic: SourceSemanticReceipt,
    pub untrusted_fields: [&'static str; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding: Option<Int8SemanticEncoding>,
}
struct Statement { target: SourceSemanticTarget, claim: Option<String>, not_checked: Option<SourceSemanticNoCheck> }
struct Review {
    source_task: Int8SourceTaskRun, statements: Vec<Statement>, judges: Vec<PreparedInt8Judge>,
    work: Int8Work, encoding_work: SafeBpeWork,
}

/// Borrow only while one sealed document executes. A processor remains the
/// sole owner of this invocation counter between records and numbered epochs.
struct InvocationEncoding<'a> {
    used: &'a mut SafeBpeWork,
    limits: SafeBpeWorkLimits,
}
impl<'a> InvocationEncoding<'a> {
    fn new(policy: &UntrustedEncoding, initial: SafeBpeWork, used: &'a mut SafeBpeWork,
        limits: Option<SafeBpeWorkLimits>) -> Result<Option<Self>, Int8SourceSemanticError> {
        Int8SemanticEncoding::from_work(policy, initial).map_err(|_| Int8SourceSemanticError::Accounting)?;
        match (policy, limits) {
            (UntrustedEncoding::ByteFallback, None) if *used == SafeBpeWork::default() => Ok(None),
            (UntrustedEncoding::SafeBpeV1(_), Some(limits)) => {
                limits.validate().map_err(|_| Int8SourceSemanticError::Contract)?;
                if used.checked_sub(initial).is_none() { return Err(Int8SourceSemanticError::Accounting); }
                if !encoding_fits(*used, limits) { return Err(Int8SourceSemanticError::WorkBudget); }
                Ok(Some(Self { used, limits }))
            }
            _ => Err(Int8SourceSemanticError::Contract),
        }
    }
    fn remaining_policy(&self, policy: &UntrustedEncoding, document: SafeBpeWork)
        -> Result<UntrustedEncoding, Int8SourceSemanticError> {
        let UntrustedEncoding::SafeBpeV1(call) = policy else { return Err(Int8SourceSemanticError::Contract); };
        let document_limits = SafeBpeWorkLimits {
            max_input_bytes: call.max_input_bytes as u64, max_output_tokens: call.max_output_tokens as u64,
            max_pair_checks: call.max_pair_checks, max_pair_bytes: call.max_pair_bytes,
        };
        let left = document_limits.remaining_call(document, *call).map_err(|_| Int8SourceSemanticError::WorkBudget)?;
        self.limits.remaining_call(*self.used, left).map(UntrustedEncoding::SafeBpeV1)
            .map_err(|_| Int8SourceSemanticError::WorkBudget)
    }
    fn debit(&mut self, document: &mut SafeBpeWork, delta: SafeBpeWork)
        -> Result<(), Int8SourceSemanticError> {
        let next_document = document.checked_add(delta).ok_or(Int8SourceSemanticError::Accounting)?;
        let next_invocation = self.used.checked_add(delta).ok_or(Int8SourceSemanticError::Accounting)?;
        if !encoding_fits(next_invocation, self.limits) { return Err(Int8SourceSemanticError::Accounting); }
        *document = next_document;
        *self.used = next_invocation;
        Ok(())
    }
}
fn encoding_fits(work: SafeBpeWork, limits: SafeBpeWorkLimits) -> bool {
    work.input_bytes() as u64 <= limits.max_input_bytes && work.output_tokens() as u64 <= limits.max_output_tokens
        && work.pair_checks() <= limits.max_pair_checks && work.pair_bytes() <= limits.max_pair_bytes
}

impl Int8SourceSemanticRun {
    /// Closed host check after native completion, not wire-result authority.
    pub(crate) fn verify_input_encoding(&self, policy: &UntrustedEncoding, initial: SafeBpeWork)
        -> Result<(), Int8SourceSemanticError> {
        let actual = self.input_encoding.as_ref().map(|encoding| encoding.work).unwrap_or_default();
        let expected = Int8SemanticEncoding::from_work(policy, actual)
            .map_err(|_| Int8SourceSemanticError::Accounting)?;
        if actual.checked_sub(initial).is_none() || self.input_encoding != expected {
            return Err(Int8SourceSemanticError::Accounting);
        }
        Ok(())
    }
}

fn check_configuration(source: &PreparedInt8SourceTask, request: &SourceTaskRequest,
    judge: &JudgePlanner, judge_identity: &ExecutionIdentity, limits: JudgeLimits,
    options: &Int8SourceSemanticOptions) -> Result<(), Int8SourceSemanticError> {
    options.input_facts(request)?;
    let digest = Sha256Digest::of_bytes(&canonjson::canonical_bytes(request)
        .map_err(|_| Int8SourceSemanticError::Serialization)?);
    if digest != source.request_digest() || request.budget() != source.task_budget()
        || request.task().spec().identity() != source.execution_identity().task_spec {
        return Err(Int8SourceSemanticError::InputMismatch);
    }
    for identity in [source.execution_identity(), judge_identity] {
        identity.validate().map_err(|_| Int8SourceSemanticError::Contract)?;
        constrained_int8::check_profile(identity).map_err(Int8SourceError::from)?;
    }
    if judge_identity.task_spec != "judge-v1" || judge_identity.tokenizer_digest != judge.tokenizer_digest()
        || judge_identity.template_digest != *judge.template_digest()
        || source.input_encoding() != judge.document_encoding()
        || matches!(source.input_encoding(), UntrustedEncoding::SafeBpeV1(_)) != source.input_encoding_work().is_some()
        || limits.max_total_prompt_tokens == 0 || limits.max_total_candidate_tokens == 0
        || limits.max_total_projected_logits == 0 || limits.max_output_bytes == 0
        || limits.per_head.max_candidates == 0 || limits.per_head.max_total_tokens == 0
        || limits.per_head.max_nodes == 0 || limits.per_head.max_depth == 0
        || limits.per_head.max_candidate_id_bytes == 0 || limits.per_head.max_projected_logits == 0 {
        return Err(Int8SourceSemanticError::Contract);
    }
    Int8SemanticEncoding::from_work(source.input_encoding(), source.input_encoding_work().unwrap_or_default())
        .map_err(|_| Int8SourceSemanticError::Contract)?;
    same_model(source.execution_identity(), judge_identity)?;
    reserve_combined(source.planned_work(), Int8Work::default(), options.max_model_work)?;
    Ok(())
}

fn join_passages<C: DecodeStepControl>(passages: &[AnswerPassage], bytes: usize, control: &mut C)
    -> Result<(String, Vec<SourceSemanticPassage>), Int8SourceSemanticError> {
    let mut source = String::new();
    source.try_reserve_exact(bytes).map_err(|_| Int8SourceSemanticError::Allocation)?;
    let mut layout = vector(passages.len())?; let mut scalar = 0_usize;
    for (index, passage) in passages.iter().enumerate() {
        poll(control)?;
        if index != 0 { source.push_str(PASSAGE_JOIN); scalar += PASSAGE_JOIN.len(); }
        let byte_start = source.len(); let scalar_start = scalar;
        source.push_str(&passage.text);
        scalar = scalar.checked_add(count_scalars_with_checkpoints(&passage.text, &mut || poll(control))?)
            .ok_or(Int8SourceSemanticError::Accounting)?;
        layout.push(SourceSemanticPassage { passage_id: copy(&passage.id)?, span: VerifiedSourceSpan {
            byte_start, byte_end: source.len(), scalar_start, scalar_end: scalar } });
    }
    if source.len() != bytes { return Err(Int8SourceSemanticError::InputMismatch); }
    poll(control)?;
    Ok((source, layout))
}
fn check_evidence<C: DecodeStepControl>(source: &str, policy: FaithfulnessPolicy, control: &mut C)
    -> Result<(), Int8SourceSemanticError> {
    poll(control)?;
    let result = partition_evidence(source, policy).map_err(Int8JudgeError::from);
    poll(control)?;
    result?;
    Ok(())
}

fn prepare_statements<C: DecodeStepControl>(prepared: &PreparedInt8SourceTask, evidence: &EvidenceContext,
    run: &Int8SourceTaskRun, limits: SourceSemanticLimits, control: &mut C)
    -> Result<Vec<Statement>, Int8SourceSemanticError> {
    poll(control)?;
    if run.schema_version != 1 || run.execution != prepared.execution_version()
        || !fits(run.model_work, prepared.planned_work()) {
        return Err(Int8SourceSemanticError::Accounting);
    }
    let mut statements = vector(limits.max_statements)?;
    match &run.result {
        SourceTaskResult::Summarize(result) => {
            if prepared.execution_identity().task_spec != SUMMARIZE_TASK_VERSION || evidence.question.is_some()
                || result.schema_version != 1 || result.task_spec_version != SUMMARIZE_TASK_VERSION
                || result.numerics_profile != STRICT_INT8_PROFILE || result.score_space != ScoreSpace::NotComputed
                || result.semantic_support != SummarySemanticSupport::NotAssessed
                || result.citation_guarantee != CitationGuarantee::StructuralSourceMembership
                || result.bullets.len() > limits.max_statements
                || result.forward_positions != run.model_work.forward_positions
                || result.projected_logits != run.model_work.projected_logits {
                return Err(Int8SourceSemanticError::Accounting);
            }
            prepared.verify_completion_work(&result.generated_token_ids, run.model_work)?;
            for (index, bullet) in result.bullets.iter().enumerate() {
                poll(control)?;
                if bullet.text.trim().is_empty() || bullet.citations.is_empty() { return Err(Int8SourceSemanticError::Accounting); }
                statements.push(Statement { target: SourceSemanticTarget::SummaryBullet { index },
                    claim: Some(copy(&bullet.text)?), not_checked: None });
            }
            if statements.is_empty() {
                statements.push(Statement { target: SourceSemanticTarget::EmptySummary,
                    claim: None, not_checked: Some(SourceSemanticNoCheck::EmptySummary) });
            }
        }
        SourceTaskResult::Answer(result) => {
            let question = evidence.question.as_deref().ok_or(Int8SourceSemanticError::Accounting)?;
            if prepared.execution_identity().task_spec != ANSWER_TASK_VERSION
                || result.schema_version != 1 || result.task_spec_version != ANSWER_TASK_VERSION
                || result.numerics_profile != STRICT_INT8_PROFILE || result.score_space != ScoreSpace::NotComputed
                || result.semantic_support != SummarySemanticSupport::NotAssessed
                || result.citation_guarantee != CitationGuarantee::StructuralSourceMembership
                || result.forward_positions != run.model_work.forward_positions
                || result.projected_logits != run.model_work.projected_logits {
                return Err(Int8SourceSemanticError::Accounting);
            }
            prepared.verify_completion_work(&result.generated_token_ids, run.model_work)?;
            let (claim, not_checked) = if result.answerable {
                let answer = result.answer.as_deref().filter(|a| !a.trim().is_empty()).ok_or(Int8SourceSemanticError::Accounting)?;
                if result.status != AnswerStatus::Answered || result.citations.is_empty() { return Err(Int8SourceSemanticError::Accounting); }
                (Some(answer_claim(question, answer, limits.max_claim_bytes)?), None)
            } else {
                if result.status != AnswerStatus::Abstained || result.answer.is_some() || !result.citations.is_empty() {
                    return Err(Int8SourceSemanticError::Accounting);
                }
                (None, Some(SourceSemanticNoCheck::AnswerAbstained))
            };
            statements.push(Statement { target: SourceSemanticTarget::Answer, claim, not_checked });
        }
        _ => return Err(Int8SourceSemanticError::Accounting),
    }
    let mut bytes = 0_usize;
    for statement in &statements {
        poll(control)?;
        if let Some(claim) = &statement.claim {
            bytes = bytes.checked_add(claim.len()).ok_or(Int8SourceSemanticError::ClaimBudget)?;
            if claim.len() > limits.max_claim_bytes || bytes > limits.max_total_claim_bytes {
                return Err(Int8SourceSemanticError::ClaimBudget);
            }
        }
    }
    poll(control)?;
    Ok(statements)
}

fn answer_claim(question: &str, answer: &str, cap: usize) -> Result<String, Int8SourceSemanticError> {
    #[derive(Serialize)]
    struct Claim<'a> { question: &'a str, answer: &'a str }
    const PREFIX: &str = "The proposed answer to this question is supported by the source: ";
    let body = Claim { question, answer };
    extract_int8::check_size(&body, cap.checked_sub(PREFIX.len()).ok_or(Int8SourceSemanticError::ClaimBudget)? as u64)?;
    let json = canonjson::canonical_string(&body).map_err(|_| Int8SourceSemanticError::Serialization)?;
    let bytes = PREFIX.len().checked_add(json.len()).filter(|&n| n <= cap).ok_or(Int8SourceSemanticError::ClaimBudget)?;
    let mut claim = String::new(); claim.try_reserve_exact(bytes).map_err(|_| Int8SourceSemanticError::Allocation)?;
    claim.push_str(PREFIX); claim.push_str(&json); Ok(claim)
}

type FinishedStatements = (Vec<SourceSemanticStatement>, Int8Work, ScoringWork, usize, u64);
fn finish_statements<C: DecodeStepControl>(statements: &[Statement], plans: &[PreparedInt8Judge],
    runs: Vec<Int8JudgeRun>, policy: FaithfulnessPolicy, control: &mut C)
    -> Result<FinishedStatements, Int8SourceSemanticError> {
    poll(control)?;
    let count = statements.iter().filter(|s| s.claim.is_some()).count();
    if runs.len() != plans.len() || plans.len() != count { return Err(Int8SourceSemanticError::Accounting); }
    let mut work = Int8Work::default();
    let mut scoring = ScoringWork { prefix_evaluations: 0, scored_edges: 0, projected_logits: 0 };
    let (mut heads, mut rewound) = (0_usize, 0_u64);
    let mut judged = vector(count)?;
    for (plan, run) in plans.iter().zip(runs) {
        poll(control)?;
        if run.schema_version != 1 || run.execution != INT8_JUDGE_EXECUTION || run.numerics_profile != STRICT_INT8_PROFILE
            || run.model_work != plan.planned_work() || run.head_count != plan.head_count() {
            return Err(Int8SourceSemanticError::Accounting);
        }
        let JudgeResult::Faithfulness(result) = run.result else { return Err(Int8SourceSemanticError::Accounting); };
        if result.schema_version != 1 || result.task_spec != "judge-v1" || result.algorithm != FAITHFULNESS_VERSION
            || result.policy != policy || result.work.projected_logits != run.model_work.projected_logits
            || result.relation.is_some() == result.abstention.is_some() {
            return Err(Int8SourceSemanticError::Accounting);
        }
        work = plus(work, run.model_work)?;
        scoring.prefix_evaluations = scoring.prefix_evaluations.checked_add(result.work.prefix_evaluations)
            .ok_or(Int8SourceSemanticError::Accounting)?;
        scoring.scored_edges = scoring.scored_edges.checked_add(result.work.scored_edges).ok_or(Int8SourceSemanticError::Accounting)?;
        scoring.projected_logits = scoring.projected_logits.checked_add(result.work.projected_logits).ok_or(Int8SourceSemanticError::Accounting)?;
        heads = heads.checked_add(run.head_count).ok_or(Int8SourceSemanticError::Accounting)?;
        rewound = rewound.checked_add(run.rewound_positions).ok_or(Int8SourceSemanticError::Accounting)?;
        judged.push(result);
    }
    let mut judged = judged.into_iter(); let mut results = vector(statements.len())?;
    for statement in statements {
        poll(control)?;
        let judge = if statement.claim.is_some() { Some(judged.next().ok_or(Int8SourceSemanticError::Accounting)?) } else { None };
        let status = match judge.as_ref().and_then(|r| r.relation) {
            Some(FaithfulnessRelation::Entailed) => SourceSemanticStatus::Entailed,
            Some(FaithfulnessRelation::Contradicted) => SourceSemanticStatus::Contradicted,
            Some(FaithfulnessRelation::Unsupported) => SourceSemanticStatus::Unsupported,
            None if judge.is_some() => SourceSemanticStatus::JudgeAbstained,
            None => SourceSemanticStatus::NotChecked,
        };
        if statement.not_checked.is_some() != judge.is_none() { return Err(Int8SourceSemanticError::Accounting); }
        results.push(SourceSemanticStatement { target: statement.target.clone(), claim: statement.claim.as_deref().map(copy).transpose()?,
            status, not_checked: statement.not_checked, judge });
    }
    if judged.next().is_some() { return Err(Int8SourceSemanticError::Accounting); }
    poll(control)?;
    Ok((results, work, scoring, heads, rewound))
}
pub(crate) fn same_model(a: &ExecutionIdentity, b: &ExecutionIdentity) -> Result<(), Int8SourceSemanticError> {
    let mut normalized = a.clone();
    normalized.task_spec = b.task_spec.clone(); normalized.template_digest = b.template_digest;
    normalized.taskir_digest = b.taskir_digest; normalized.prompt_digest = b.prompt_digest;
    normalized.schema_digest = b.schema_digest; normalized.grammar_compiler_version = b.grammar_compiler_version.clone();
    normalized.sampler_version = b.sampler_version.clone(); normalized.calibration_digest = b.calibration_digest;
    normalized.decision_policy_digest = b.decision_policy_digest;
    if &normalized != b { return Err(Int8SourceSemanticError::Contract); }
    Ok(())
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), Int8SourceSemanticError> {
    match control.prefill_checkpoint(0) { Some(c) => Err(Int8SourceSemanticError::Cancelled(c)), None => Ok(()) }
}
fn terminal_result<T>(result: Result<T, Int8SourceSemanticError>, control: &mut impl DecodeStepControl)
    -> Result<T, Int8SourceSemanticError> {
    let terminal = poll(control);
    // Generic controls need not latch. Once any native/planning stage reports
    // a cancellation, retain that exact cause while still checking completion.
    if result.as_ref().err().and_then(Int8SourceSemanticError::cancellation).is_some() { return result; }
    terminal?;
    result
}
fn fits(a: Int8Work, b: Int8Work) -> bool {
    a.forward_positions <= b.forward_positions && a.projected_logits <= b.projected_logits
        && a.attention_pairs <= b.attention_pairs && a.projections.fits(b.projections)
}
fn plus(a: Int8Work, b: Int8Work) -> Result<Int8Work, Int8SourceSemanticError> {
    a.checked_add(b).map_err(|_| Int8SourceSemanticError::WorkBudget)
}
fn reserve_combined(source: Int8Work, review: Int8Work, cap: Int8Work) -> Result<Int8Work, Int8SourceSemanticError> {
    let combined = plus(source, review)?;
    if !fits(combined, cap) { return Err(Int8SourceSemanticError::WorkBudget); }
    Ok(combined)
}
fn vector<T>(size: usize) -> Result<Vec<T>, Int8SourceSemanticError> {
    let mut out = Vec::new(); out.try_reserve_exact(size).map_err(|_| Int8SourceSemanticError::Allocation)?; Ok(out)
}
fn copy(text: &str) -> Result<String, Int8SourceSemanticError> {
    let mut out = String::new(); out.try_reserve_exact(text.len()).map_err(|_| Int8SourceSemanticError::Allocation)?;
    out.push_str(text); Ok(out)
}

#[cfg(test)] mod tests;
