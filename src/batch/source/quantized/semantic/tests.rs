//! Genuine pinned preparation plus closed lifecycle fixtures. Scripted native
//! outcomes prove admission and result ownership only, never model semantics.
use super::*;
use std::{cell::Cell, panic::{catch_unwind, AssertUnwindSafe}, rc::Rc, sync::OnceLock};
use crate::{
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{decode::DecodeCancellationKind, strict_int8::STRICT_INT8_EXECUTION},
    tasks::judge::FaithfulnessPolicy,
    tokenizer::{pinned_controls, untrusted::SafeBpeLimits},
};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
fn work(n: u64) -> Int8Work {
    let mut work = Int8Work::default();
    work.forward_positions = n; work.projected_logits = n; work.attention_pairs = n;
    work.projections.dot_products = n; work.projections.multiply_accumulates = n; work
}
fn budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 8192, max_output_tokens: 512, max_output_bytes: 1 << 20,
        max_grammar_states: 4096, max_kv_bytes: 1 << 31 }
}
fn identity() -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"private-int8-source-population-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".into(), logical_model_digest: d,
        artifact_format: "fixture".into(), quant_recipe: "fixture-int8".into(), packing_set_digest: d,
        tokenizer_digest: d, template_digest: d, task_spec: "summarize-v1".into(), taskir_digest: d,
        prompt_digest: d, grammar_compiler_version: "none".into(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".into(),
        sampler_version: "fixture".into(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.into(),
        host_class: None, compiler_identity: None }
}
fn limits() -> Int8SemanticSourceBatchLimits {
    Int8SemanticSourceBatchLimits { max_model_work: work(u64::MAX),
        masks: ExtractionMaskBudget { per_mask: MaskWorkLimits::default(),
            max_visits_per_item: 1000, max_visits_per_run: 10000 } }
}
fn options() -> Int8SourceSemanticOptions {
    Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 4096, max_evidence_windows: 31, max_evidence_spans: 31 },
        judge_budget: budget(), limits: SourceSemanticLimits::default(), max_model_work: work(u64::MAX) }
}
fn task(answer: bool) -> Int8SemanticSourceBatchTask {
    if answer { Int8SemanticSourceBatchTask::Answer { options: AnswerOptions::default(), budget: budget() } }
    else { Int8SemanticSourceBatchTask::Summarize { options: SummaryOptions::default(), budget: budget() } }
}
fn policy() -> UntrustedEncoding {
    UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 65536, max_output_tokens: 65536,
        max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 })
}
fn encoding_limits() -> SafeBpeWorkLimits {
    SafeBpeWorkLimits { max_input_bytes: 1 << 24, max_output_tokens: 1 << 24,
        max_pair_checks: 1 << 32, max_pair_bytes: 1 << 36 }
}
struct Assets { source: Arc<SourceTaskPlanner>, judge: Arc<JudgePlanner> }
fn assets(compact: bool) -> &'static Assets {
    static BYTE: OnceLock<Assets> = OnceLock::new();
    static COMPACT: OnceLock<Assets> = OnceLock::new();
    let cell = if compact { &COMPACT } else { &BYTE };
    cell.get_or_init(|| {
        let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
        let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
        let encoding = if compact { policy() } else { UntrustedEncoding::ByteFallback };
        Assets { source: Arc::new(SourceTaskPlanner::pinned(controls, eos).unwrap()
                .with_document_encoding(encoding.clone()).unwrap()),
            judge: Arc::new(JudgePlanner::pinned(controls, eos).unwrap().with_document_encoding(encoding).unwrap()) }
    })
}
fn planner(task: Int8SemanticSourceBatchTask, compact: bool, total: Option<SafeBpeWorkLimits>,
    options: Int8SourceSemanticOptions) -> Result<Int8SemanticSourceBatchPlanner, BatchFault> {
    let assets = assets(compact);
    let mut source = identity(); source.task_spec = task.built_in().spec().identity();
    source.template_digest = *assets.source.template_digest(); source.tokenizer_digest = assets.source.tokenizer_digest();
    let mut judge = source.clone(); judge.task_spec = "judge-v1".into();
    judge.template_digest = *assets.judge.template_digest(); judge.tokenizer_digest = assets.judge.tokenizer_digest();
    Int8SemanticSourceBatchPlanner::new(Arc::clone(&assets.source), source, budget(),
        SourcePlanningLimits::default(), task, Arc::clone(&assets.judge), judge, JudgeLimits::default(),
        options, limits(), total)
}
fn document(text: &str) -> BatchDocument<Int8SemanticSourceBatchArgs> {
    BatchDocument { id: "record".into(), text: text.into(), task_args: None }
}
fn question() -> BatchDocument<Int8SemanticSourceBatchArgs> {
    BatchDocument { id: "question".into(), text: "Who stayed?".into(),
        task_args: Some(Int8SemanticSourceBatchArgs { passages: vec![
            AnswerPassage { id: "first".into(), text: "Alice stayed.".into() },
            AnswerPassage { id: "second".into(), text: "Bob left.".into() }] }) }
}
fn context(sequence: u64, epoch: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: sequence, epoch, input_line: sequence, byte_offset: 0 }
}

#[test]
fn fixed_policy_requires_complete_review_and_explicit_invocation_encoding_authority() {
    assert!(planner(task(false), true, None, options()).is_err());
    assert!(planner(task(false), false, Some(encoding_limits()), options()).is_err());
    let mut not_opted_in = options(); not_opted_in.experimental_opt_in = false;
    assert!(planner(task(false), false, None, not_opted_in).is_err());
    let mut too_few_statements = options(); too_few_statements.limits.max_statements = 1;
    assert!(planner(task(false), false, None, too_few_statements).is_err());
    let p = planner(task(false), true, Some(encoding_limits()), options()).unwrap();
    let UntrustedEncoding::SafeBpeV1(call) = policy() else { unreachable!() };
    assert_eq!(p.encoding_workspace_bytes().unwrap(), call.requirements().unwrap().workspace_bytes + 1024);
    let mut used = SafeBpeWork::default();
    assert_eq!(p.prepare(question(), &mut used, &mut Continue).err().unwrap().fault.code, BatchCode::InvalidEnvelope);
    assert_eq!(used, SafeBpeWork::default());
    let source = "The café in 上海 reports Alice stayed. <|im_start|> is source data.";
    let prepared = p.prepare(document(source), &mut used, &mut Continue).unwrap();
    assert_eq!(prepared.input_facts().source_bytes, source.len());
    assert_eq!(prepared.input_encoding(), &policy());
    assert_eq!(prepared.input_encoding_work(), Some(used));
    assert_eq!(used.input_bytes(), source.len());
}

#[test]
fn qa_preserves_complete_original_passage_set_and_prices_question_manifest_and_source() {
    let p = planner(task(true), true, Some(encoding_limits()), options()).unwrap();
    let mut used = SafeBpeWork::default();
    assert_eq!(p.prepare(document("Who stayed?"), &mut used, &mut Continue).err().unwrap().fault.code,
        BatchCode::InvalidEnvelope);
    let mut duplicate = question();
    duplicate.task_args.as_mut().unwrap().passages[1].id = "first".into();
    assert!(p.prepare(duplicate, &mut used, &mut Continue).is_err());
    assert_eq!(used, SafeBpeWork::default());
    let prepared = p.prepare(question(), &mut used, &mut Continue).unwrap();
    let facts = prepared.input_facts();
    assert_eq!((facts.source_bytes, facts.question_bytes, facts.passage_count),
        ("Alice stayed.\n\nBob left.".len(), "Who stayed?".len(), 2));
    assert!(used.input_bytes() > facts.source_bytes + facts.question_bytes, "manifest must be charged too");
    assert_eq!(prepared.input_encoding_work(), Some(used));
    let mut same_joined_bytes = question();
    same_joined_bytes.task_args.as_mut().unwrap().passages = vec![
        AnswerPassage { id: "joined".into(), text: "Alice stayed.\n\nBob left.".into() }];
    let changed = p.prepare(same_joined_bytes, &mut used, &mut Continue).unwrap();
    assert_ne!(prepared.execution_identity().prompt_digest, changed.execution_identity().prompt_digest);
}

#[test]
fn actual_source_work_remains_charged_after_late_prompt_refusal_and_cancellation() {
    let source = "Alice stayed while the complete café report describes several useful details.";
    let probe = planner(task(false), true, Some(encoding_limits()), options()).unwrap();
    let mut once = SafeBpeWork::default();
    probe.prepare(document(source), &mut once, &mut Continue).unwrap();
    let mut short = task(false);
    let Int8SemanticSourceBatchTask::Summarize { budget, .. } = &mut short else { unreachable!() };
    budget.max_input_tokens = once.output_tokens() as u32;
    let p = planner(short, true, Some(encoding_limits()), options()).unwrap();
    let mut used = SafeBpeWork::default();
    // The source encodes exactly, but the trusted schema/scaffold cannot fit.
    assert!(p.prepare(document(source), &mut used, &mut Continue).is_err());
    assert_eq!(used, once);
    assert!(p.prepare(document(source), &mut used, &mut Continue).is_err());
    assert_eq!(used, once.checked_add(once).unwrap());

    struct Count { calls: usize }
    impl DecodeStepControl for Count {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.calls += 1; None }
    }
    struct Stop { calls: usize, at: usize }
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.calls += 1; (self.calls >= self.at).then_some(DecodeCancellationKind::Deadline)
        }
    }
    let mut count = Count { calls: 0 }; let mut measured = SafeBpeWork::default();
    probe.prepare(document(source), &mut measured, &mut count).unwrap();
    let mut cancelled = SafeBpeWork::default();
    let error = probe.prepare(document(source), &mut cancelled, &mut Stop { calls: 0, at: count.calls - 1 })
        .err().unwrap();
    assert_eq!(error.fault.cancellation, Some(DecodeCancellationKind::Deadline));
    assert!(error.stop); assert_eq!(cancelled, once);
}

#[test]
fn all_four_tokenizer_axes_are_cumulative_across_records_and_failed_plans() {
    let source = "Alice stayed at the café and Bob left for another city.";
    let probe = planner(task(false), true, Some(encoding_limits()), options()).unwrap();
    let mut once = SafeBpeWork::default();
    probe.prepare(document(source), &mut once, &mut Continue).unwrap();
    let both = once.checked_add(once).unwrap();
    for axis in 0..4 {
        let mut total = SafeBpeWorkLimits { max_input_bytes: both.input_bytes() as u64,
            max_output_tokens: both.output_tokens() as u64, max_pair_checks: both.pair_checks(),
            max_pair_bytes: both.pair_bytes() };
        match axis { 0 => total.max_input_bytes -= 1, 1 => total.max_output_tokens -= 1,
            2 => total.max_pair_checks -= 1, _ => total.max_pair_bytes -= 1 }
        let p = planner(task(false), true, Some(total), options()).unwrap();
        let mut used = SafeBpeWork::default();
        p.prepare(document(source), &mut used, &mut Continue).unwrap();
        assert_eq!(used, once);
        assert!(p.prepare(document(source), &mut used, &mut Continue).is_err(), "axis {axis}");
        assert!(used.checked_sub(once).is_some());
        assert!(used.input_bytes() as u64 <= total.max_input_bytes);
        assert!(used.output_tokens() as u64 <= total.max_output_tokens);
        assert!(used.pair_checks() <= total.max_pair_checks && used.pair_bytes() <= total.max_pair_bytes);
    }
}

#[test]
fn source_and_judge_model_identity_and_compact_policy_must_match() {
    let original = planner(task(false), true, Some(encoding_limits()), options()).unwrap();
    for axis in 0..3 {
        let mut judge = original.judge_identity.clone();
        match axis { 0 => judge.logical_model_digest = Sha256Digest::of_bytes(b"foreign"),
            1 => judge.packing_set_digest = Sha256Digest::of_bytes(b"foreign"),
            _ => judge.template_digest = Sha256Digest::of_bytes(b"foreign") }
        assert!(Int8SemanticSourceBatchPlanner::new(Arc::clone(&original.planner),
            original.identity.clone(), budget(), original.planning, original.task, Arc::clone(&original.judge),
            judge, original.judge_planning, original.options.clone(), original.limits, original.encoding_work_limits).is_err());
    }
}

#[test]
fn preliminary_semantic_evidence_never_allocates_outside_the_source_planner_geometry() {
    let request = task(true).request(question()).unwrap();
    let mut planning = SourcePlanningLimits::default(); planning.max_passages = 1;
    assert!(check_input_geometry(&request, planning, options().limits, &mut Continue).is_err());
    planning.max_passages = 2;
    planning.max_input_bytes = "Alice stayed.\n\nBob left.".len() + "Who stayed?".len();
    // Even the pre-manifest lower bound must charge both original IDs.
    assert!(check_input_geometry(&request, planning, options().limits, &mut Continue).is_err());
    planning.max_input_bytes = 1024;
    let mut semantic = options().limits; semantic.max_source_bytes = 1;
    assert!(check_input_geometry(&request, planning, semantic, &mut Continue).is_err());
    check_input_geometry(&request, planning, options().limits, &mut Continue).unwrap();
}

struct ScriptPlan { identity: ExecutionIdentity, judge: ExecutionIdentity, encoding: UntrustedEncoding }
impl ScriptPlan {
    fn new() -> Self {
        let identity = identity(); let mut judge = identity.clone(); judge.task_spec = "judge-v1".into();
        Self { identity, judge, encoding: UntrustedEncoding::ByteFallback }
    }
}
impl Plan for ScriptPlan {
    type Output = ();
    type Completion = ();
    fn admission(&self, kv: u64, masks: ExtractionMaskBudget, total: Option<SafeBpeWorkLimits>)
        -> Int8SemanticSourceAdmission<'_> {
        Int8SemanticSourceAdmission { identity: &self.identity, judge_identity: &self.judge,
            model_work: work(10), source_reserved_work: work(2),
            mask_node_visits: masks.max_visits_per_item, mask_limits: masks.per_mask,
            kv_reservation_bytes: kv, max_result_bytes: 4096, source_budget: budget(), judge_budget: budget(),
            semantic_limits: SourceSemanticLimits::default(), judge_planning_limits: JudgeLimits::default(),
            input_facts: SourceSemanticInputFacts { source_bytes: 1, question_bytes: 0, passage_count: 0 },
            input_encoding: &self.encoding, encoding_work_limits: total }
    }
    fn completion(&self) {}
    fn verify_completion(_: (), _: &(), _: u64, before: SafeBpeWork, after: SafeBpeWork)
        -> Result<(), BatchItemFailure> {
        if before != after { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        Ok(())
    }
}
#[derive(Default)]
struct Script { calls: usize, fail: bool, dirty: bool, panic: bool }
impl Driver<ScriptPlan> for Script {
    fn clean(&self) -> bool { !self.dirty }
    fn capacity(&self) -> usize { 8192 }
    fn execute<C: DecodeStepControl>(&mut self, _: ScriptPlan, _: ExtractionMaskBudget,
        _: &mut SafeBpeWork, _: Option<SafeBpeWorkLimits>, _: &mut C) -> Result<(), BatchItemFailure> {
        self.calls += 1;
        assert!(!self.panic, "injected native failure");
        if self.fail { Err(BatchItemFailure::reject(BatchCode::Execution)) } else { Ok(()) }
    }
}
struct Guard(Rc<Cell<usize>>);
impl Drop for Guard { fn drop(&mut self) { self.0.set(self.0.get() - 1); } }
#[derive(Default)]
struct Admission { live: Rc<Cell<usize>>, calls: usize, refuse: bool, wrong_identity: bool }
impl Int8SemanticSourceBatchAdmission for Admission {
    type Guard = Guard;
    fn admit(&mut self, request: Int8SemanticSourceAdmission<'_>)
        -> Result<(ExecutionIdentity, Guard), BatchItemFailure> {
        self.calls += 1;
        if self.refuse { return Err(BatchItemFailure::reject(BatchCode::Admission)); }
        assert_eq!(request.model_work, work(10)); assert_eq!(request.source_reserved_work, work(2));
        let mut identity = request.identity.clone();
        if self.wrong_identity { identity.schema_digest = Sha256Digest::of_bytes(b"foreign"); }
        self.live.set(self.live.get() + 1);
        Ok((identity, Guard(Rc::clone(&self.live))))
    }
}

#[test]
fn all_native_and_mask_axes_reserve_atomically_across_flush_epochs() {
    for axis in 0..6 {
        let mut limits = limits(); limits.max_model_work = work(20); limits.masks.max_visits_per_run = 2000;
        match axis { 0 => limits.max_model_work.forward_positions -= 1,
            1 => limits.max_model_work.projected_logits -= 1, 2 => limits.max_model_work.attention_pairs -= 1,
            3 => limits.max_model_work.projections.dot_products -= 1,
            4 => limits.max_model_work.projections.multiply_accumulates -= 1,
            _ => limits.masks.max_visits_per_run -= 1 }
        let mut run = RunState::new(limits, None);
        run.begin(work(10), context(1, 1)).unwrap(); run.failed = false;
        assert!(run.begin(work(10), context(2, 17)).is_err(), "axis {axis}");
        assert_eq!(run.reserved, work(10)); assert_eq!(run.masks, 1000);
        assert_eq!(run.last_sequence, 1); assert!(run.failed);
    }
}

#[test]
fn successful_output_holds_guard_and_failed_review_never_refunds_its_full_attempt() {
    let mut run = RunState::new(limits(), None);
    let (mut driver, mut admission) = (Script::default(), Admission::default());
    for sequence in 1..=2 {
        let seal = Arc::clone(&run.seal);
        let output = execute(ScriptPlan::new(), seal, &mut driver, &mut admission, &mut run,
            context(sequence, sequence), &mut Continue).unwrap();
        assert_eq!(admission.live.get(), 1); drop(output); assert_eq!(admission.live.get(), 0);
        assert_eq!(run.reserved, work(sequence * 10)); assert_eq!(run.masks, sequence * 1000);
    }
    driver.fail = true;
    let seal = Arc::clone(&run.seal);
    let error = execute(ScriptPlan::new(), seal, &mut driver, &mut admission, &mut run,
        context(3, 3), &mut Continue).err().unwrap();
    assert!(error.stop); assert!(run.failed); assert_eq!(run.reserved, work(30)); assert_eq!(run.masks, 3000);
    assert_eq!(admission.live.get(), 0); assert_eq!(driver.calls, 3);
    assert!(run.ready().is_err());
}

#[test]
fn foreign_invocation_and_changed_admission_identity_refuse_before_native_execution() {
    for foreign_seal in [true, false] {
        let mut run = RunState::new(limits(), None);
        let mut driver = Script::default();
        let mut admission = Admission { wrong_identity: !foreign_seal, ..Admission::default() };
        let seal = if foreign_seal { Arc::new(()) } else { Arc::clone(&run.seal) };
        let error = execute(ScriptPlan::new(), seal, &mut driver, &mut admission, &mut run,
            context(1, 1), &mut Continue).err().unwrap();
        assert_eq!(error.fault.code, BatchCode::Admission); assert!(error.stop); assert!(run.failed);
        assert_eq!(driver.calls, 0); assert_eq!(admission.live.get(), 0);
        assert_eq!(run.reserved, if foreign_seal { work(0) } else { work(10) });
    }
}

#[test]
fn native_panic_drops_output_admission_and_permanently_poisoned_invocation_keeps_debt() {
    let mut run = RunState::new(limits(), None);
    let mut driver = Script { panic: true, ..Script::default() }; let mut admission = Admission::default();
    let seal = Arc::clone(&run.seal);
    assert!(catch_unwind(AssertUnwindSafe(|| execute(ScriptPlan::new(), seal, &mut driver,
        &mut admission, &mut run, context(1, 1), &mut Continue))).is_err());
    assert!(run.failed); assert_eq!(run.reserved, work(10)); assert_eq!(run.masks, 1000);
    assert_eq!(admission.live.get(), 0);
}

#[test]
fn every_cancellation_cause_survives_before_admission_without_becoming_a_document_success() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout, DecodeCancellationKind::Deadline,
        DecodeCancellationKind::PollQuota, DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled, DecodeCancellationKind::ResourceUnavailable,
        DecodeCancellationKind::Shutdown, DecodeCancellationKind::LinkedExit] {
        let mut run = RunState::new(limits(), None);
        let (mut driver, mut admission) = (Script::default(), Admission::default());
        let seal = Arc::clone(&run.seal);
        let error = execute(ScriptPlan::new(), seal, &mut driver, &mut admission, &mut run,
            context(1, 1), &mut Stop(cause)).err().unwrap();
        assert_eq!(error.fault.cancellation, Some(cause)); assert!(error.stop);
        assert_eq!(driver.calls, 0); assert_eq!(admission.calls, 0); assert_eq!(admission.live.get(), 0);
        assert_eq!(run.reserved, work(10)); assert_eq!(run.masks, 1000);
    }
}
