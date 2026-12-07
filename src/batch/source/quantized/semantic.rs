//! Resident INT8 source generation followed by complete-source semantic review.
//! A fixed compiler pair and consuming task own the genuine two-stage work.
//! Population admission preserves all native, mask and actual tokenizer debt
//! across records, failed preparation and flushes; partial reviews never succeed.

/// Complete-document summary/answer populations with original-source review.
pub mod document;

use std::sync::Arc;
use serde::{Deserialize, Serialize};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, extract::{ExtractionMaskBudget, GuardedOutput,
            semantic::int8::{encoding_workspace, check_judge_limits}}},
    execution_identity::{ExecutionIdentity, Sha256Digest},
    grammar::{mask::MaskWorkLimits, runtime::JsonValidationSchema},
    native_engine::{constrained_int8, decode::DecodeStepControl, kv::KV_BYTES_PER_TOKEN,
        strict_int8::{Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE, prefill::Int8PrefillLimits}},
    tasks::{BuiltInTask, answer::{AnswerOptions, AnswerPassage},
        extract::ExtractionVocabulary, ir::{PlanContext, TaskBudget},
        judge::{JudgeError, JudgeLimits, JudgePlanner, quantized::Int8JudgeError},
        source_planning::{SourcePlanningLimits, SourceTaskPlanner, SourceTaskRequest, SourceTaskResult,
            quantized::{Int8SourceError, INT8_SOURCE_EXECUTION, semantic::{self as semantic_task,
                Int8SourceSemanticError, Int8SourceSemanticOptions, Int8SourceSemanticRun,
                PreparedInt8SourceSemantic, SourceSemanticInputFacts, SourceSemanticLimits,
                SourceSemanticStatus, INT8_SOURCE_SEMANTIC_EXECUTION, SOURCE_SEMANTIC_VERSION,
                SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_SCOPE, SOURCE_SEMANTIC_CALIBRATION}}},
        summarize::SummaryOptions},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
};

/// The same five native axes and mask ceiling as semantic extraction. Each
/// attempt reserves its complete generation-plus-review ceiling before work.
pub use crate::batch::extract::semantic::int8::Int8SemanticExtractionBatchLimits as Int8SemanticSourceBatchLimits;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "task", rename_all = "snake_case", deny_unknown_fields)]
pub enum Int8SemanticSourceBatchTask {
    Summarize { options: SummaryOptions, budget: TaskBudget },
    Answer { options: AnswerOptions, budget: TaskBudget },
}
impl Int8SemanticSourceBatchTask {
    pub fn built_in(self) -> BuiltInTask {
        match self { Self::Summarize { .. } => BuiltInTask::Summarize, Self::Answer { .. } => BuiltInTask::Answer }
    }
    pub fn budget(self) -> TaskBudget {
        match self { Self::Summarize { budget, .. } | Self::Answer { budget, .. } => budget }
    }
    pub fn validate(self) -> Result<(), BatchFault> {
        self.budget().validate().map_err(|_| BatchCode::InvalidLimits)?;
        match self {
            Self::Summarize { options, .. } => options.validate().map_err(|_| BatchCode::InvalidLimits)?,
            Self::Answer { options, .. } => options.validate().map_err(|_| BatchCode::InvalidLimits)?,
        }
        Ok(())
    }
    pub fn validate_semantic(self, options: &Int8SourceSemanticOptions) -> Result<(), BatchFault> {
        self.validate()?;
        options.validate().map_err(|_| BatchCode::InvalidLimits)?;
        if self.budget().max_output_bytes > options.limits.max_output_bytes
            || matches!(self, Self::Summarize { options: summary, .. }
                if summary.max_bullets > options.limits.max_statements) {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(())
    }
    fn schema_source(self) -> Result<String, BatchFault> {
        match self {
            Self::Summarize { options, .. } => options.schema_source().map_err(|_| BatchCode::InvalidLimits.into()),
            Self::Answer { options, .. } => options.schema_source().map_err(|_| BatchCode::InvalidLimits.into()),
        }
    }
    fn request(self, document: BatchDocument<Int8SemanticSourceBatchArgs>) -> Result<SourceTaskRequest, BatchItemFailure> {
        match (self, document.task_args) {
            (Self::Summarize { options, budget }, None) =>
                Ok(SourceTaskRequest::Summarize { document: document.text, options, budget }),
            (Self::Answer { options, budget }, Some(args)) =>
                Ok(SourceTaskRequest::Answer { question: document.text, passages: args.passages, options, budget }),
            _ => Err(BatchItemFailure::reject(BatchCode::InvalidEnvelope)),
        }
    }
}

/// Answer text is the question; all original passages live here. A summary
/// refuses non-null task_args. Private records cannot override fixed policy.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Int8SemanticSourceBatchArgs { pub passages: Vec<AnswerPassage> }

/// Own both genuine compilers so the host can retain them until physical join.
/// Only the native processor owns mutable invocation counters and plan seals.
pub struct Int8SemanticSourceBatchPlanner {
    planner: Arc<SourceTaskPlanner>,
    identity: ExecutionIdentity,
    ceiling: TaskBudget,
    planning: SourcePlanningLimits,
    task: Int8SemanticSourceBatchTask,
    judge: Arc<JudgePlanner>,
    judge_identity: ExecutionIdentity,
    judge_planning: JudgeLimits,
    options: Int8SourceSemanticOptions,
    limits: Int8SemanticSourceBatchLimits,
    encoding_work_limits: Option<SafeBpeWorkLimits>,
}
impl Int8SemanticSourceBatchPlanner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(planner: Arc<SourceTaskPlanner>, identity: ExecutionIdentity, ceiling: TaskBudget,
        planning: SourcePlanningLimits, task: Int8SemanticSourceBatchTask, judge: Arc<JudgePlanner>,
        judge_identity: ExecutionIdentity, judge_planning: JudgeLimits, options: Int8SourceSemanticOptions,
        limits: Int8SemanticSourceBatchLimits, encoding_work_limits: Option<SafeBpeWorkLimits>)
        -> Result<Self, BatchFault> {
        task.validate_semantic(&options)?;
        limits.validate_item(options.max_model_work)?;
        planning.validate().map_err(|_| BatchCode::InvalidLimits)?;
        check_judge_limits(judge_planning)?;
        super::check_configuration(&planner, &identity, ceiling, planning, None)?;
        encoding_workspace(planner.document_encoding(), encoding_work_limits)?;
        judge_identity.validate().map_err(|_| BatchCode::Admission)?;
        constrained_int8::check_profile(&judge_identity).map_err(|_| BatchCode::Admission)?;
        if planner.map_document_encoding_limits().is_some()
            || planner.document_encoding() != judge.document_encoding()
            || identity.task_spec != task.built_in().spec().identity()
            || judge_identity.task_spec != "judge-v1"
            || judge_identity.template_digest != *judge.template_digest()
            || judge_identity.tokenizer_digest != judge.tokenizer_digest()
            || !budget_fits(task.budget(), ceiling) {
            return Err(BatchCode::InvalidLimits.into());
        }
        semantic_task::same_model(&identity, &judge_identity).map_err(|_| BatchCode::Admission)?;
        JsonValidationSchema::compile(&task.schema_source()?, planning.compiler)
            .map_err(|_| BatchCode::InvalidLimits)?;
        Ok(Self { planner, identity, ceiling, planning, task, judge, judge_identity,
            judge_planning, options, limits, encoding_work_limits })
    }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { &self.identity }
    pub fn judge_identity(&self) -> &ExecutionIdentity { &self.judge_identity }
    pub fn task(&self) -> &Int8SemanticSourceBatchTask { &self.task }
    pub fn source_budget(&self) -> TaskBudget { self.task.budget() }
    pub fn task_ceiling(&self) -> TaskBudget { self.ceiling }
    pub fn planning_limits(&self) -> SourcePlanningLimits { self.planning }
    pub fn judge_budget(&self) -> TaskBudget { self.options.judge_budget }
    pub fn judge_planning_limits(&self) -> JudgeLimits { self.judge_planning }
    pub fn semantic_limits(&self) -> SourceSemanticLimits { self.options.limits }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.planner.document_encoding() }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { self.encoding_work_limits }
    pub fn options(&self) -> &Int8SourceSemanticOptions { &self.options }
    pub fn limits(&self) -> Int8SemanticSourceBatchLimits { self.limits }
    pub fn max_result_bytes(&self) -> u64 { self.options.limits.max_output_bytes }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> {
        encoding_workspace(self.document_encoding(), self.encoding_work_limits)
    }
    fn prepare<C: DecodeStepControl>(&self, document: BatchDocument<Int8SemanticSourceBatchArgs>,
        used: &mut SafeBpeWork, control: &mut C) -> Result<PreparedInt8SourceSemantic, BatchItemFailure> {
        checkpoint(control)?;
        let request = self.task.request(document)?;
        check_input_geometry(&request, self.planning, self.options.limits, control)?;
        self.options.validate_evidence_with_control(&request, control).map_err(preparation_failure)?;
        let context = PlanContext::new(&self.identity, self.ceiling)
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        let source = match (self.document_encoding(), self.encoding_work_limits) {
            (UntrustedEncoding::ByteFallback, None) if *used == SafeBpeWork::default() =>
                self.planner.plan_int8_with_control(&request, &context, self.planning, control),
            (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
                let effective = UntrustedEncoding::SafeBpeV1(total.remaining_call(*used, *call)
                    .map_err(|_| BatchItemFailure::fatal(BatchCode::WorkLimit))?);
                let mut delta = SafeBpeWork::default();
                let result = self.planner.plan_int8_with_encoding_budget(&request, &context,
                    self.planning, &effective, &mut delta, control);
                // Commit actual work before forwarding failure or cancellation.
                *used = used.checked_add(delta).ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
                result
            }
            _ => return Err(BatchItemFailure::fatal(BatchCode::Admission)),
        }.map_err(source_preparation_failure)?;
        PreparedInt8SourceSemantic::new(source, request, Arc::clone(&self.judge),
            self.judge_identity.clone(), self.judge_planning, self.options.clone(), control)
            .map_err(preparation_failure)
    }
}

/// Reject raw QA amplification before joining evidence, copying layout IDs or
/// building a source plan. The native AnswerContext then applies the exact
/// canonical-manifest bound before tokenization. These are separate checks:
/// the preliminary semantic reader must respect the same admitted geometry.
fn check_input_geometry<C: DecodeStepControl>(request: &SourceTaskRequest,
    planning: SourcePlanningLimits, semantic: SourceSemanticLimits, control: &mut C)
    -> Result<(), BatchItemFailure> {
    let refused = || BatchItemFailure::reject(BatchCode::Planning);
    checkpoint(control)?;
    match request {
        SourceTaskRequest::Summarize { document, .. } => {
            if document.len() > planning.max_input_bytes || document.len() > semantic.max_source_bytes {
                return Err(refused());
            }
        }
        SourceTaskRequest::Answer { question, passages, .. } => {
            if passages.is_empty() || passages.len() > planning.max_passages
                || question.len() > planning.max_input_bytes || question.len() > semantic.max_claim_bytes {
                return Err(refused());
            }
            let mut source = (passages.len() - 1).checked_mul(2).ok_or_else(refused)?;
            let mut ids = 0_usize;
            for passage in passages {
                checkpoint(control)?;
                source = source.checked_add(passage.text.len()).ok_or_else(refused)?;
                ids = ids.checked_add(passage.id.len()).ok_or_else(refused)?;
                if source > semantic.max_source_bytes || passage.id.len() > 128
                    || source.checked_add(question.len()).and_then(|n| n.checked_add(ids))
                        .is_none_or(|n| n > planning.max_input_bytes) {
                    return Err(refused());
                }
            }
        }
        _ => return Err(refused()),
    }
    Ok(())
}

pub struct Int8SemanticSourceAdmission<'a> {
    pub identity: &'a ExecutionIdentity,
    pub judge_identity: &'a ExecutionIdentity,
    pub model_work: Int8Work,
    pub source_reserved_work: Int8Work,
    pub mask_node_visits: u64,
    pub mask_limits: MaskWorkLimits,
    pub kv_reservation_bytes: u64,
    pub max_result_bytes: u64,
    pub source_budget: TaskBudget,
    pub judge_budget: TaskBudget,
    pub semantic_limits: SourceSemanticLimits,
    pub judge_planning_limits: JudgeLimits,
    pub input_facts: SourceSemanticInputFacts,
    pub input_encoding: &'a UntrustedEncoding,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
}
pub trait Int8SemanticSourceBatchAdmission {
    type Guard;
    fn admit(&mut self, request: Int8SemanticSourceAdmission<'_>)
        -> Result<(ExecutionIdentity, Self::Guard), BatchItemFailure>;
}

/// Per-invocation ownership prevents a plan prepared by another processor from
/// transferring its paid tokenizer work or bypassing this invocation's debt.
pub struct PreparedInt8SemanticBatchSource { plan: PreparedInt8SourceSemantic, seal: Arc<()> }
impl PreparedInt8SemanticBatchSource {
    pub fn execution_identity(&self) -> &ExecutionIdentity { self.plan.execution_identity() }
    pub fn model_work(&self) -> Int8Work { self.plan.max_model_work() }
    pub fn max_result_bytes(&self) -> u64 { self.plan.max_result_bytes() }
}

pub struct NativeInt8SemanticSourceBatch<'e, 'w, 'v, A: Int8SemanticSourceBatchAdmission> {
    compiler: Arc<Int8SemanticSourceBatchPlanner>,
    driver: NativeDriver<'e, 'w, 'v>,
    admission: A,
    run: RunState,
}
impl<'e, 'w, 'v, A: Int8SemanticSourceBatchAdmission> NativeInt8SemanticSourceBatch<'e, 'w, 'v, A> {
    pub fn new(compiler: Int8SemanticSourceBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::new_shared(Arc::new(compiler), engine, vocabulary, admission)
    }
    pub fn new_shared(compiler: Arc<Int8SemanticSourceBatchPlanner>, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        Self::scheduled(compiler, engine, vocabulary, admission, None)
    }
    pub fn new_shared_layer_major(compiler: Arc<Int8SemanticSourceBatchPlanner>,
        engine: &'e mut StrictInt8Engine<'w>, vocabulary: &'v ExtractionVocabulary, admission: A,
        prefill: Int8PrefillLimits) -> Result<Self, BatchFault> {
        Self::scheduled(compiler, engine, vocabulary, admission, Some(prefill))
    }
    fn scheduled(compiler: Arc<Int8SemanticSourceBatchPlanner>, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Option<Int8PrefillLimits>)
        -> Result<Self, BatchFault> {
        compiler.limits.validate_item(compiler.options.max_model_work)?;
        compiler.encoding_workspace_bytes()?;
        if let Some(prefill) = prefill { prefill.validate().map_err(|_| BatchCode::InvalidLimits)?; }
        if !clean(engine) { return Err(BatchCode::InvalidExecution.into()); }
        for identity in [compiler.base_execution_identity(), compiler.judge_identity()] {
            constrained_int8::check_model(identity, engine.artifact_identity()).map_err(|_| BatchCode::Admission)?;
        }
        let run = RunState::new(compiler.limits, compiler.encoding_work_limits);
        Ok(Self { compiler, driver: NativeDriver { engine, vocabulary, prefill }, admission, run })
    }
    pub fn reserved_model_work(&self) -> Int8Work { self.run.reserved }
    pub fn reserved_mask_visits(&self) -> u64 { self.run.masks }
    pub fn encoding_work(&self) -> Option<SafeBpeWork> {
        self.compiler.encoding_work_limits.map(|_| self.run.encoding)
    }
    pub fn is_poisoned(&self) -> bool { self.run.failed || !self.driver.clean() }
    /// Durable adapters check the invocation owner before recording an attempt.
    /// Already paid source work cannot transfer between native processors.
    pub(crate) fn verify_prepared(&self, prepared: &PreparedInt8SemanticBatchSource)
        -> Result<(), BatchItemFailure> {
        self.run.ready()?;
        if !self.driver.clean() || !Arc::ptr_eq(&prepared.seal, &self.run.seal) {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
}
impl<A: Int8SemanticSourceBatchAdmission> BatchProcessor for NativeInt8SemanticSourceBatch<'_, '_, '_, A> {
    type Args = Int8SemanticSourceBatchArgs;
    type Prepared = PreparedInt8SemanticBatchSource;
    type Output = GuardedOutput<Int8SourceSemanticRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.run.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.run.ready()?;
        self.run.failed = true;
        let result = (|| {
            self.run.check_available(self.compiler.options.max_model_work)?;
            let plan = self.compiler.prepare(document, &mut self.run.encoding, control)?;
            preflight(&plan, &self.driver, self.run.limits, self.run.encoding_limits)?;
            checkpoint(control)?;
            Ok(PreparedInt8SemanticBatchSource { plan, seal: Arc::clone(&self.run.seal) })
        })();
        if !self.driver.clean() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        if !result.as_ref().is_err_and(|failure: &BatchItemFailure| failure.stop) { self.run.failed = false; }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.model_work();
        BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, _: &mut C)
        -> Result<Self::Output, BatchItemFailure> {
        self.run.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        execute(prepared.plan, prepared.seal, &mut self.driver, &mut self.admission, &mut self.run, context, control)
    }
}

struct RunState {
    limits: Int8SemanticSourceBatchLimits, reserved: Int8Work, masks: u64,
    encoding: SafeBpeWork, encoding_limits: Option<SafeBpeWorkLimits>, seal: Arc<()>,
    last_sequence: u64, failed: bool,
}
impl RunState {
    fn new(limits: Int8SemanticSourceBatchLimits, encoding_limits: Option<SafeBpeWorkLimits>) -> Self {
        Self { limits, reserved: Int8Work::default(), masks: 0, encoding: SafeBpeWork::default(),
            encoding_limits, seal: Arc::new(()), last_sequence: 0, failed: false }
    }
    fn ready(&self) -> Result<(), BatchItemFailure> {
        if self.failed { Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)) } else { Ok(()) }
    }
    fn totals(&self, work: Int8Work) -> Result<(Int8Work, u64), BatchItemFailure> {
        let total = self.reserved.checked_add(work).ok().filter(|total| fits(*total, self.limits.max_model_work))
            .ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
        let masks = self.masks.checked_add(self.limits.masks.max_visits_per_item)
            .filter(|&total| total <= self.limits.masks.max_visits_per_run)
            .ok_or_else(|| BatchItemFailure::fatal(BatchCode::WorkLimit))?;
        Ok((total, masks))
    }
    fn check_available(&self, work: Int8Work) -> Result<(), BatchItemFailure> { self.totals(work).map(|_| ()) }
    fn begin(&mut self, work: Int8Work, context: BatchRequestContext) -> Result<(), BatchItemFailure> {
        self.ready()?; self.failed = true;
        if context.request_seq <= self.last_sequence || context.epoch == 0 || context.input_line == 0 {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let (total, masks) = self.totals(work)?;
        self.reserved = total; self.masks = masks; self.last_sequence = context.request_seq;
        Ok(())
    }
}

// Private static seams exercise refusal/drain without admitting a caller's
// substituted logits source, forged plan or saved successful semantic result.
trait Plan {
    type Output;
    type Completion;
    fn admission(&self, kv: u64, masks: ExtractionMaskBudget, total: Option<SafeBpeWorkLimits>)
        -> Int8SemanticSourceAdmission<'_>;
    fn completion(&self) -> Self::Completion;
    fn verify_completion(expected: Self::Completion, output: &Self::Output, masks: u64,
        before: SafeBpeWork, after: SafeBpeWork) -> Result<(), BatchItemFailure>;
}
struct Completion {
    task: String, source: Int8Work, ceiling: Int8Work, policy: Sha256Digest,
    encoding: UntrustedEncoding, initial_work: SafeBpeWork,
}
impl Plan for PreparedInt8SourceSemantic {
    type Output = Int8SourceSemanticRun;
    type Completion = Completion;
    fn admission(&self, kv: u64, masks: ExtractionMaskBudget, total: Option<SafeBpeWorkLimits>)
        -> Int8SemanticSourceAdmission<'_> {
        Int8SemanticSourceAdmission { identity: self.execution_identity(), judge_identity: self.judge_identity(),
            model_work: self.max_model_work(), source_reserved_work: self.source_reserved_work(),
            mask_node_visits: masks.max_visits_per_item, mask_limits: masks.per_mask,
            kv_reservation_bytes: kv, max_result_bytes: self.max_result_bytes(), source_budget: self.source_budget(),
            judge_budget: self.judge_budget(), semantic_limits: self.semantic_limits(),
            judge_planning_limits: self.judge_planning_limits(), input_facts: self.input_facts(),
            input_encoding: self.input_encoding(), encoding_work_limits: total }
    }
    fn completion(&self) -> Completion {
        Completion { task: self.execution_identity().task_spec.clone(), source: self.source_reserved_work(),
            ceiling: self.max_model_work(), policy: self.policy_digest(), encoding: self.input_encoding().clone(),
            initial_work: self.input_encoding_work().unwrap_or_default() }
    }
    fn verify_completion(expected: Completion, run: &Int8SourceSemanticRun, masks: u64,
        before: SafeBpeWork, after: SafeBpeWork) -> Result<(), BatchItemFailure> {
        let invalid = || BatchItemFailure::fatal(BatchCode::InvalidExecution);
        run.verify_input_encoding(&expected.encoding, expected.initial_work).map_err(|_| invalid())?;
        let encoding_work = run.input_encoding.as_ref().map(|report| report.work).unwrap_or_default();
        let delta = encoding_work.checked_sub(expected.initial_work).ok_or_else(invalid)?;
        let reserved = expected.source.checked_add(run.semantic_model_work).map_err(|_| invalid())?;
        let actual = run.source_task.model_work.checked_add(run.semantic_model_work).map_err(|_| invalid())?;
        let task_matches = matches!((&run.source_task.result, expected.task.as_str()),
            (SourceTaskResult::Summarize(_), "summarize-v1") | (SourceTaskResult::Answer(_), "answer-v1"));
        let semantic = &run.semantic;
        if run.schema_version != 1 || run.execution != INT8_SOURCE_SEMANTIC_EXECUTION
            || run.numerics_profile != STRICT_INT8_PROFILE || run.source_task.schema_version != 1
            || run.source_task.execution != INT8_SOURCE_EXECUTION || !task_matches
            || run.source_reserved_work != expected.source || run.reserved_model_work != reserved
            || run.model_work != actual || !fits(run.source_task.model_work, expected.source)
            || !fits(actual, reserved) || !fits(reserved, expected.ceiling)
            || crate::batch::source::observed(&run.source_task.result).mask_visits > masks
            || before.checked_add(delta) != Some(after)
            || !semantic.same_model_correlated || semantic.policy_digest != expected.policy
            || semantic.schema_version != 1 || semantic.algorithm != SOURCE_SEMANTIC_VERSION
            || semantic.claim_rendering != SOURCE_SEMANTIC_CLAIM_VERSION
            || semantic.evidence_scope != SOURCE_SEMANTIC_SCOPE || semantic.calibration != SOURCE_SEMANTIC_CALIBRATION
            || semantic.work.projected_logits != run.semantic_model_work.projected_logits
            || semantic.decided_statements.checked_add(semantic.abstained_statements) != Some(semantic.attempted_statements)
            || semantic.attempted_statements.checked_add(semantic.not_checked_statements) != Some(semantic.statements.len())
            || semantic.statements.iter().filter(|statement| statement.status == SourceSemanticStatus::NotChecked).count()
                != semantic.not_checked_statements {
            return Err(invalid());
        }
        Ok(())
    }
}
trait Driver<P: Plan> {
    fn clean(&self) -> bool;
    fn capacity(&self) -> usize;
    fn execute<C: DecodeStepControl>(&mut self, prepared: P, masks: ExtractionMaskBudget,
        used: &mut SafeBpeWork, total: Option<SafeBpeWorkLimits>, control: &mut C)
        -> Result<P::Output, BatchItemFailure>;
}
struct NativeDriver<'e, 'w, 'v> {
    engine: &'e mut StrictInt8Engine<'w>, vocabulary: &'v ExtractionVocabulary, prefill: Option<Int8PrefillLimits>,
}
impl Driver<PreparedInt8SourceSemantic> for NativeDriver<'_, '_, '_> {
    fn clean(&self) -> bool { clean(self.engine) }
    fn capacity(&self) -> usize { self.engine.kv_cache().capacity_positions() }
    fn execute<C: DecodeStepControl>(&mut self, prepared: PreparedInt8SourceSemantic,
        masks: ExtractionMaskBudget, used: &mut SafeBpeWork, total: Option<SafeBpeWorkLimits>, control: &mut C)
        -> Result<Int8SourceSemanticRun, BatchItemFailure> {
        prepared.execute_with_invocation_encoding_work(self.engine, self.vocabulary, masks.per_mask,
            masks.max_visits_per_item, self.prefill, used, total, control).map_err(execution_failure)
    }
}
fn preflight<P: Plan, D: Driver<P>>(plan: &P, driver: &D,
    limits: Int8SemanticSourceBatchLimits, total: Option<SafeBpeWorkLimits>) -> Result<u64, BatchItemFailure> {
    if !driver.clean() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
    let facts = plan.admission(0, limits.masks, total);
    if !matches!(facts.identity.task_spec.as_str(), "summarize-v1" | "answer-v1")
        || facts.judge_identity.task_spec != "judge-v1" || !nonzero(facts.model_work)
        || !nonzero(facts.source_reserved_work) || !fits(facts.source_reserved_work, facts.model_work)
        || !fits(facts.model_work, limits.max_model_work) || facts.input_facts.source_bytes == 0 || facts.max_result_bytes == 0
        || facts.source_budget.validate().is_err() || facts.judge_budget.validate().is_err()
        || encoding_workspace(facts.input_encoding, total).is_err() {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    let kv = (driver.capacity() as u64).checked_mul(KV_BYTES_PER_TOKEN as u64)
        .filter(|&bytes| bytes != 0).ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
    if facts.source_reserved_work.forward_positions > driver.capacity() as u64
        || kv > facts.source_budget.max_kv_bytes || kv > facts.judge_budget.max_kv_bytes {
        return Err(BatchItemFailure::reject(BatchCode::Admission));
    }
    Ok(kv)
}
fn execute<P: Plan, D: Driver<P>, A: Int8SemanticSourceBatchAdmission, C: DecodeStepControl>(
    plan: P, seal: Arc<()>, driver: &mut D, admission: &mut A,
    run: &mut RunState, context: BatchRequestContext, control: &mut C)
    -> Result<GuardedOutput<P::Output, A::Guard>, BatchItemFailure> {
    run.ready()?;
    if !Arc::ptr_eq(&seal, &run.seal) {
        run.failed = true; return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    let work = plan.admission(0, run.limits.masks, run.encoding_limits).model_work;
    run.begin(work, context)?;
    let result = (|| {
        checkpoint(control)?;
        let kv = preflight(&plan, driver, run.limits, run.encoding_limits)?;
        let facts = plan.admission(kv, run.limits.masks, run.encoding_limits);
        let expected_identity = facts.identity.clone();
        let (identity, guard) = admission.admit(facts)?;
        if identity != expected_identity { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
        checkpoint(control)?;
        let expected = plan.completion();
        let before = run.encoding;
        let output = driver.execute(plan, run.limits.masks, &mut run.encoding, run.encoding_limits, control)?;
        P::verify_completion(expected, &output, run.limits.masks.max_visits_per_item, before, run.encoding)?;
        checkpoint(control)?;
        if !driver.clean() { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        Ok(GuardedOutput::new(output, guard))
    })();
    match result {
        Ok(output) => { run.failed = false; Ok(output) }
        Err(mut failure) => { failure.stop = true; Err(failure) }
    }
}
fn clean(engine: &StrictInt8Engine<'_>) -> bool { !engine.is_poisoned() && engine.kv_cache().all_slots_have_len(0) }
fn fits(work: Int8Work, ceiling: Int8Work) -> bool {
    work.forward_positions <= ceiling.forward_positions && work.projected_logits <= ceiling.projected_logits
        && work.attention_pairs <= ceiling.attention_pairs && work.projections.fits(ceiling.projections)
}
fn nonzero(work: Int8Work) -> bool {
    work.forward_positions > 0 && work.projected_logits > 0 && work.attention_pairs > 0
        && work.projections.dot_products > 0 && work.projections.multiply_accumulates > 0
}
fn budget_fits(budget: TaskBudget, ceiling: TaskBudget) -> bool {
    budget.max_input_tokens <= ceiling.max_input_tokens && budget.max_output_tokens <= ceiling.max_output_tokens
        && budget.max_output_bytes <= ceiling.max_output_bytes && budget.max_grammar_states <= ceiling.max_grammar_states
        && budget.max_kv_bytes <= ceiling.max_kv_bytes
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), BatchItemFailure> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))), None => Ok(()),
    }
}
fn source_preparation_failure(error: Int8SourceError) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8SourceError::Planning(error) => crate::batch::source::preparation_failure(error),
        Int8SourceError::Extraction(crate::tasks::extract::quantized::Int8ExtractError::Extraction(error)) =>
            crate::batch::source::preparation_failure(error.into()),
        _ => BatchItemFailure::fatal(BatchCode::InvalidExecution),
    }
}
fn preparation_failure(error: Int8SourceSemanticError) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8SourceSemanticError::Source(error) => source_preparation_failure(error),
        Int8SourceSemanticError::Contract | Int8SourceSemanticError::Judge(Int8JudgeError::Task(JudgeError::Contract(_))) =>
            BatchItemFailure::reject(BatchCode::Planning),
        Int8SourceSemanticError::WorkBudget | Int8SourceSemanticError::ClaimBudget
            | Int8SourceSemanticError::Judge(Int8JudgeError::WorkBudget | Int8JudgeError::Task(JudgeError::Limit(_))) =>
            BatchItemFailure::reject(BatchCode::WorkLimit),
        Int8SourceSemanticError::Allocation
            | Int8SourceSemanticError::Judge(Int8JudgeError::Task(JudgeError::AllocationRefused)) =>
            BatchItemFailure::fatal(BatchCode::Allocation),
        _ => execution_failure(error),
    }
}
fn execution_failure(error: Int8SourceSemanticError) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    BatchItemFailure::fatal(match error {
        Int8SourceSemanticError::WorkBudget | Int8SourceSemanticError::ClaimBudget => BatchCode::WorkLimit,
        Int8SourceSemanticError::Contract | Int8SourceSemanticError::InputMismatch | Int8SourceSemanticError::Accounting =>
            BatchCode::InvalidExecution,
        Int8SourceSemanticError::Allocation => BatchCode::Allocation,
        _ => BatchCode::Execution,
    })
}

#[cfg(test)] mod tests;
