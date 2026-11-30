//! Real pinned factory and authenticated job contracts. Storage fixtures emit
//! labeled fixture records only; no native inference, task quality, filesystem
//! crash recovery or model equivalence is claimed by these tests.
use super::*;
use crate::{
    canonjson, execution_identity::{NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField},
    native_engine::{decode::DecodeCancellationKind, strict_int8::STRICT_INT8_EXECUTION},
    tasks::{answer::AnswerOptions, judge::FaithfulnessPolicy, summarize::SummaryOptions,
        source_planning::quantized::semantic::SourceSemanticLimits},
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
fn identity() -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"private-int8-source-job-planning-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".into(), logical_model_digest: d,
        artifact_format: "fixture".into(), quant_recipe: "fixture-int8".into(), packing_set_digest: d,
        tokenizer_digest: d, template_digest: d, task_spec: "uncompiled".into(), taskir_digest: d,
        prompt_digest: d, grammar_compiler_version: "none".into(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".into(),
        sampler_version: "fixture".into(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.into(),
        host_class: None, compiler_identity: None }
}
fn budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 8192, max_output_tokens: 128, max_output_bytes: 65536,
        max_grammar_states: 4096, max_kv_bytes: 1 << 31 }
}
fn config(answer: bool) -> Int8SemanticSourceJobConfig {
    Int8SemanticSourceJobConfig {
        task: if answer { Int8SemanticSourceBatchTask::Answer { options: AnswerOptions {
            max_answer_scalars: 128, max_citations: 4, max_quote_scalars: 32 }, budget: budget() } }
        else { Int8SemanticSourceBatchTask::Summarize { options: SummaryOptions { max_bullets: 2,
            max_bullet_scalars: 64, max_citations_per_bullet: 2, max_quote_scalars: 32 }, budget: budget() } },
        planning: SourcePlanningLimits { max_input_bytes: 8192, ..SourcePlanningLimits::default() },
        options: Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
            judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 500_000, minimum_margin_milli: 100,
                evidence_window_bytes: 4096, max_evidence_windows: 8, max_evidence_spans: 8 },
            judge_budget: budget(), limits: SourceSemanticLimits { max_output_bytes: 1 << 20,
                ..SourceSemanticLimits::default() }, max_model_work: work(1 << 56) },
        judge_planning: JudgeLimits::default(), encoding: UntrustedEncoding::ByteFallback,
        encoding_work_limits: None,
        work: Int8SemanticSourceBatchLimits { max_model_work: work(1 << 58),
            masks: ExtractionMaskBudget { per_mask: MaskWorkLimits::default(),
                max_visits_per_item: 1_000_000_000, max_visits_per_run: 4_000_000_000 } },
    }
}
fn compact_config(answer: bool) -> Int8SemanticSourceJobConfig {
    let mut c = config(answer);
    c.encoding = UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
        max_input_bytes: 65536, max_output_tokens: 65536, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    c.encoding_work_limits = Some(SafeBpeWorkLimits { max_input_bytes: 1 << 24, max_output_tokens: 1 << 24,
        max_pair_checks: 1 << 32, max_pair_bytes: 1 << 36 }); c
}
fn factory(config: Int8SemanticSourceJobConfig) -> Result<Int8SemanticSourceJobPlanner, BatchFault> {
    let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
    Int8SemanticSourceJobPlanner::pinned(controls, eos, identity(), config)
}
fn planner(answer: bool) -> Int8SemanticSourceJobPlanner { factory(config(answer)).unwrap() }
fn limits(c: &Int8SemanticSourceJobConfig) -> JobLimits {
    JobLimits { max_items: 2, max_id_bytes: 128, max_input_bytes_per_item: c.planning.max_input_bytes,
        max_snapshot_bytes: 65536, max_result_bytes: c.options.limits.max_output_bytes as usize,
        max_spool_bytes: 8 << 20, max_materialized_bytes: 8 << 20, max_journal_bytes: 1 << 20,
        max_attempts: 4, max_work: JobWork { model: c.work.max_model_work,
            mask_node_visits: c.work.masks.max_visits_per_run } }
}
fn quote(c: &Int8SemanticSourceJobConfig) -> JobWork {
    JobWork { model: c.options.max_model_work, mask_node_visits: c.work.masks.max_visits_per_item }
}
fn inputs(answer: bool) -> [JobInput<'static>; 2] {
    let (a, b): (&[u8], &[u8]) = if answer {
        (br#"{"id":"alpha","text":"Who met Bob?","task_args":{"passages":[{"id":"p1","text":"Alice met Bob."},{"id":"p2","text":"A second original passage."}]}}"#,
         br#"{"id":"beta","text":"Who met Alice?","task_args":{"passages":[{"id":"p2","text":"Bob met Alice."}]}}"#)
    } else {
        (br#"{"id":"alpha","text":"Alice met Bob."}"#,
         br#"{"id":"beta","text":"Bob met Alice.","task_args":null}"#)
    };
    [JobInput { id: "alpha", original: a, normalized: a }, JobInput { id: "beta", original: b, normalized: b }]
}
fn key() -> JobSecret { JobSecret::from_bytes([7; 32]) }
fn freeze(p: &Int8SemanticSourceJobPlanner) -> FrozenManifest {
    let answer = matches!(p.config().task, Int8SemanticSourceBatchTask::Answer { .. });
    FrozenManifest::freeze(&key(), JobContract { job_id: JobId([9; 16]), execution: p.execution_identity(),
        recipe: p.job_recipe(), limits: limits(&config(answer)) }, inputs(answer), &mut Continue).unwrap()
}
fn axis(work: &mut JobWork, n: usize) -> &mut u64 {
    match n { 0 => &mut work.model.forward_positions, 1 => &mut work.model.projected_logits,
        2 => &mut work.model.attention_pairs, 3 => &mut work.model.projections.dot_products,
        4 => &mut work.model.projections.multiply_accumulates, _ => &mut work.mask_node_visits }
}

#[test]
fn recipes_bind_real_compilers_complete_qa_input_and_both_encoding_scopes() {
    for answer in [false, true] {
        let p = planner(answer); let recipe = serde_json::to_value(p.job_recipe()).unwrap();
        assert_eq!(recipe["settings"]["task"], serde_json::to_value(config(answer).task).unwrap());
        assert_eq!(recipe["settings"]["task_ceiling"], serde_json::to_value(budget()).unwrap());
        assert_eq!(recipe["settings"]["options"], serde_json::to_value(config(answer).options).unwrap());
        assert_eq!(recipe["source_identity"], serde_json::to_value(p.execution_identity()).unwrap());
        assert_eq!(recipe["judge_identity"], serde_json::to_value(p.judge_identity()).unwrap());
        assert_eq!(recipe["encoding_scope"], ENCODING_SCOPE);
        assert_eq!(recipe["document_encoding_scope"], DOCUMENT_ENCODING_SCOPE);
        assert_eq!(recipe["reservation_policy"], RESERVATION_POLICY);
        assert_eq!(recipe["answer_passage_layout"], ANSWER_PASSAGE_LAYOUT_VERSION);
        assert_eq!(recipe["semantic_calibration"], SOURCE_SEMANTIC_CALIBRATION);
        assert_eq!(recipe["input_policy"], INPUT_POLICY);
        if answer {
            assert_eq!(recipe["settings"]["answer_input"], serde_json::json!({
                "max_passages": 32, "max_input_bytes": 8192, "max_input_tokens": 8192 }));
        } else { assert!(recipe["settings"]["answer_input"].is_null()); }
        assert_eq!(p.encoding_workspace_bytes().unwrap(), 0);
        assert_eq!(p.execution_identity(), p.compiler.base_execution_identity());
        assert_eq!(p.judge_identity(), p.compiler.judge_identity());
        assert_eq!(p.compiler.task_ceiling(), budget());
        let compact = factory(compact_config(answer)).unwrap();
        let UntrustedEncoding::SafeBpeV1(call) = compact.document_encoding() else { unreachable!() };
        assert_eq!(compact.encoding_workspace_bytes().unwrap(), call.requirements().unwrap().workspace_bytes + 1024);
        let recipe = serde_json::to_value(compact.job_recipe()).unwrap();
        assert_eq!(recipe["settings"]["input_encoding"], serde_json::to_value(compact.document_encoding()).unwrap());
        assert_eq!(recipe["settings"]["invocation_encoding_work_limits"],
            serde_json::to_value(compact.encoding_work_limits()).unwrap());
    }
}

#[test]
fn every_document_or_invocation_tokenizer_axis_is_authenticated_on_resume() {
    let p = factory(compact_config(true)).unwrap(); let frozen = freeze(&p);
    for n in 0..8 {
        let mut c = compact_config(true);
        if n < 4 {
            let UntrustedEncoding::SafeBpeV1(call) = &mut c.encoding else { unreachable!() };
            match n { 0 => call.max_input_bytes -= 1, 1 => call.max_output_tokens -= 1,
                2 => call.max_pair_checks -= 1, _ => call.max_pair_bytes -= 1 }
        } else {
            let total = c.encoding_work_limits.as_mut().unwrap();
            match n { 4 => total.max_input_bytes -= 1, 5 => total.max_output_tokens -= 1,
                6 => total.max_pair_checks -= 1, _ => total.max_pair_bytes -= 1 }
        }
        assert!(frozen.binding.compare(&freeze(&factory(c).unwrap()).binding).is_err(), "encoding axis {n}");
    }
    let resumed = factory(compact_config(true)).unwrap();
    frozen.binding.compare(&freeze(&resumed).binding).unwrap();
    assert_eq!(canonjson::canonical_bytes(p.job_recipe()).unwrap(),
        canonjson::canonical_bytes(resumed.job_recipe()).unwrap());
}

#[test]
fn exhaustive_recipe_projection_authenticates_source_review_and_work_settings() {
    let mut p = planner(false); let frozen = freeze(&p);
    for n in 0..58 {
        // Mutate only the sealed recipe projection in this private fixture.
        // No caller can turn a deserialized recipe into execution authority.
        let recipe = Arc::get_mut(&mut p.recipe).unwrap(); recipe.config = config(false);
        let c = &mut recipe.config;
        match n {
            0 => c.planning.max_input_bytes -= 1,
            1 => c.planning.max_context_tokens -= 1,
            2 => c.planning.max_passages -= 1,
            3 => c.planning.compiler.max_schema_bytes -= 1,
            4 => c.planning.compiler.max_string_bytes -= 1,
            5 => c.planning.compiler.max_array_items -= 1,
            6 => c.planning.compiler.max_output_bytes -= 1,
            7 => c.planning.compiler.max_states -= 1,
            8 => c.planning.compiler.max_transitions -= 1,
            9 => c.planning.compiler.max_mask_bytes -= 1,
            10 => c.planning.source.index.max_source_bytes -= 1,
            11 => c.planning.source.index.max_index_bytes -= 1,
            12 => c.planning.source.index.max_build_steps -= 1,
            13 => c.planning.source.index.max_matches -= 1,
            14 => c.planning.source.verification.max_fields -= 1,
            15 => c.planning.source.verification.max_matches -= 1,
            16 => c.planning.source.verification.max_scan_steps -= 1,
            17 => c.options.judge_policy.minimum_candidate_weight_ppm += 1,
            18 => c.options.judge_policy.minimum_margin_milli += 1,
            19 => c.options.judge_policy.evidence_window_bytes -= 1,
            20 => c.options.judge_policy.max_evidence_windows -= 1,
            21 => c.options.judge_policy.max_evidence_spans -= 1,
            22 => c.options.judge_budget.max_output_bytes -= 1,
            23 => c.options.limits.max_statements -= 1,
            24 => c.options.limits.max_source_bytes -= 1,
            25 => c.options.limits.max_claim_bytes -= 1,
            26 => c.options.limits.max_total_claim_bytes -= 1,
            27 => c.options.limits.max_total_prompt_tokens -= 1,
            28 => c.options.limits.max_total_projected_logits -= 1,
            29 => c.options.limits.max_output_bytes -= 1,
            30 => c.judge_planning.per_head.max_candidates -= 1,
            31 => c.judge_planning.per_head.max_total_tokens -= 1,
            32 => c.judge_planning.per_head.max_nodes -= 1,
            33 => c.judge_planning.per_head.max_depth -= 1,
            34 => c.judge_planning.per_head.max_candidate_id_bytes -= 1,
            35 => c.judge_planning.per_head.max_projected_logits -= 1,
            36 => c.judge_planning.max_total_prompt_tokens -= 1,
            37 => c.judge_planning.max_total_candidate_tokens -= 1,
            38 => c.judge_planning.max_total_projected_logits -= 1,
            39 => c.judge_planning.max_output_bytes -= 1,
            40 => c.work.masks.per_mask.max_trie_node_visits -= 1,
            41 => c.work.masks.per_mask.checkpoint_interval_nodes -= 1,
            42 => c.work.masks.max_visits_per_item -= 1,
            43 => c.work.masks.max_visits_per_run -= 1,
            44..=48 => { let mut value = quote(c); *axis(&mut value, n - 44) -= 1;
                c.options.max_model_work = value.model; },
            49..=53 => { let mut value = limits(c).max_work; *axis(&mut value, n - 49) -= 1;
                c.work.max_model_work = value.model; },
            54 => if let Int8SemanticSourceBatchTask::Summarize { ref mut options, .. } = c.task {
                options.max_bullet_scalars -= 1; },
            55 => if let Int8SemanticSourceBatchTask::Summarize { ref mut budget, .. } = c.task {
                budget.max_input_tokens -= 1; },
            56 => c.encoding = compact_config(false).encoding,
            _ => c.options.experimental_opt_in = false,
        }
        assert_eq!(frozen.binding.compare(&freeze(&p).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)), "setting {n}");
    }
}

#[test]
fn journal_work_and_complete_input_output_limits_cannot_drift_or_multiply_per_item() {
    for answer in [false, true] {
        let p = planner(answer); let exact = limits(p.config()); p.check_job_limits(exact).unwrap();
        for n in 0..6 { for increase in [false, true] {
            let mut changed = exact; let value = axis(&mut changed.max_work, n);
            if increase { *value += 1; } else { *value -= 1; }
            assert_eq!(p.check_job_limits(changed), Err(BatchCode::InvalidLimits.into()));
        } }
        for n in 0..4 {
            let mut changed = exact;
            match n { 0 => changed.max_result_bytes = budget().max_output_bytes as usize,
                1 => changed.max_input_bytes_per_item -= 1, 2 => changed.max_input_bytes_per_item += 1,
                _ => changed.max_id_bytes = 257 }
            assert_eq!(p.check_job_limits(changed), Err(BatchCode::InvalidLimits.into()));
        }
        // Larger population/attempt counts do not mint any native work.
        let mut more = exact; more.max_items = 20; more.max_attempts = 40;
        p.check_job_limits(more).unwrap(); assert_eq!(more.max_work, exact.max_work);
        for n in 0..7 {
            let mut c = config(answer);
            match n { 0 => c.options.experimental_opt_in = false,
                1 => c.options.limits.max_output_bytes = budget().max_output_bytes - 1,
                2 => c.planning.compiler.max_schema_bytes = 1,
                3 => c.judge_planning.max_total_prompt_tokens = 0,
                4 => c.work.max_model_work.forward_positions = c.options.max_model_work.forward_positions - 1,
                5 => c.planning.max_passages = 0,
                _ => c.encoding_work_limits = compact_config(answer).encoding_work_limits }
            assert!(factory(c).is_err(), "contract {n}");
        }
        let mut missing = compact_config(answer); missing.encoding_work_limits = None;
        assert!(factory(missing).is_err());
    }
}

#[test]
fn exact_recipe_and_compiler_owners_survive_consuming_the_factory() {
    fn shareable<T: Send + Sync + 'static>() {}
    shareable::<Int8SemanticSourceJobPlanner>(); shareable::<Int8SemanticSourceJobRecipe>();
    let p = planner(true); let recipe = p.retain_recipe(); let compiler = p.retain_compiler();
    let recipe_weak = Arc::downgrade(&recipe); let compiler_weak = Arc::downgrade(&compiler);
    let expected = canonjson::canonical_bytes(p.job_recipe()).unwrap(); drop(p);
    assert_eq!(canonjson::canonical_bytes(&*recipe).unwrap(), expected);
    assert_eq!(compiler.judge_identity(), &recipe.judge_identity);
    assert!(recipe_weak.upgrade().is_some() && compiler_weak.upgrade().is_some());
    drop(recipe); drop(compiler);
    assert!(recipe_weak.upgrade().is_none() && compiler_weak.upgrade().is_none());
}

#[cfg(unix)]
mod storage {
    use super::*;
    use crate::jobs::{InputRetentionLimits, TailPolicy, population::PopulationReadLimits,
        runner::{JobRunError, JobRunner}};
    use std::{cell::{Cell, RefCell}, fs, io::Cursor, os::unix::fs::DirBuilderExt,
        path::PathBuf, rc::Rc, sync::atomic::{AtomicU64, Ordering}};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Root(PathBuf);
    impl Root {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("fnlp-int8-source-semantic-job-{}-{}",
                std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap(); Self(path)
        }
    }
    impl Drop for Root { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }
    #[derive(Default)]
    struct Events { prepared: RefCell<Vec<String>>, executed: RefCell<Vec<u64>>, held: Cell<bool>,
        held_polls: Cell<usize>, result_dropped: Cell<bool>, released: Cell<usize> }
    struct Guard(Rc<Events>);
    impl Drop for Guard {
        fn drop(&mut self) {
            assert!(self.0.result_dropped.get()); assert!(self.0.held.replace(false));
            self.0.released.set(self.0.released.get() + 1);
        }
    }
    #[derive(Serialize)]
    struct Data { fixture: &'static str, ordinal: u64, input_id: String }
    struct Output { data: Data, events: Rc<Events> }
    impl Serialize for Output {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            assert!(self.events.held.get()); self.data.serialize(serializer)
        }
    }
    impl Drop for Output {
        fn drop(&mut self) { assert!(self.events.held.get()); self.events.result_dropped.set(true); }
    }
    struct Processor { planner: Int8SemanticSourceJobPlanner, events: Rc<Events>, fail: bool }
    impl Processor {
        fn new(planner: Int8SemanticSourceJobPlanner, events: Rc<Events>) -> Self {
            Self { planner, events, fail: false }
        }
    }
    impl BatchProcessor for Processor {
        type Args = Int8SemanticSourceBatchArgs;
        type Prepared = String;
        type Output = GuardedOutput<Output, Guard>;
        fn prepare(&mut self, input: BatchDocument<Self::Args>) -> Result<String, BatchItemFailure> {
            let valid = match (&self.planner.config().task, &input.task_args) {
                (Int8SemanticSourceBatchTask::Summarize { .. }, None) => true,
                (Int8SemanticSourceBatchTask::Answer { .. }, Some(args)) => !args.passages.is_empty(),
                _ => false,
            };
            if !valid { return Err(BatchItemFailure::reject(BatchCode::InvalidEnvelope)); }
            self.events.prepared.borrow_mut().push(input.id.clone()); Ok(input.id)
        }
        fn planned_work(&self, _: &String) -> BatchWork {
            let work = self.planner.config().options.max_model_work;
            BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
        }
        fn execute<C: DecodeStepControl>(&mut self, _: String, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
            Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
        }
        fn execute_with_context<C: DecodeStepControl>(&mut self, input_id: String, context: BatchRequestContext,
            _: &mut C) -> Result<Self::Output, BatchItemFailure> {
            assert_eq!(context.epoch, 1); assert_eq!(context.input_line, context.request_seq);
            self.events.executed.borrow_mut().push(context.request_seq);
            if self.fail { return Err(BatchItemFailure::fatal(BatchCode::Execution)); }
            assert!(!self.events.held.replace(true)); self.events.result_dropped.set(false);
            Ok(GuardedOutput::new(Output { data: Data { fixture: "source-review-storage-only",
                ordinal: context.request_seq, input_id }, events: Rc::clone(&self.events) }, Guard(Rc::clone(&self.events))))
        }
    }
    impl DurableBatchProcessor for Processor {
        type Recipe = Int8SemanticSourceJobRecipe;
        fn execution_identity(&self) -> &ExecutionIdentity { self.planner.execution_identity() }
        fn job_recipe(&self) -> &Self::Recipe { self.planner.job_recipe() }
        fn validate_job_limits(&self, limits: JobLimits) -> Result<(), BatchFault> { self.planner.check_job_limits(limits) }
        fn durable_work(&self, _: &String) -> Result<JobWork, BatchItemFailure> { Ok(quote(self.planner.config())) }
        fn max_result_bytes(&self, _: &String) -> u64 { self.planner.max_result_bytes() }
    }
    fn error<T>(result: Result<T, JobRunError>) -> JobRunError {
        match result { Err(error) => error, Ok(_) => panic!("expected durable refusal") }
    }
    struct CancelAfterSync(Rc<Events>);
    impl DecodeStepControl for CancelAfterSync {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            if !self.0.held.get() { return None; }
            let n = self.0.held_polls.get() + 1; self.0.held_polls.set(n);
            (n == 2).then_some(DecodeCancellationKind::PollQuota)
        }
    }

    #[test]
    fn original_and_retained_resume_skip_committed_items_and_materialize_identical_fixture_bytes() {
        for answer in [false, true] {
            let inputs = inputs(answer); let cap = limits(&config(answer));
            let baseline = Root::new();
            let mut run = JobRunner::create(&baseline.0, key(), JobId([9; 16]), cap, &inputs,
                Processor::new(planner(answer), Rc::new(Events::default())), &mut Continue).unwrap();
            run.run(&mut Continue).unwrap(); run.materialize_ordered(&mut Continue).unwrap(); drop(run);
            let expected = fs::read(baseline.0.join("materialized.ndjson")).unwrap();
            for retained in [false, true] {
                let root = Root::new(); let events = Rc::new(Events::default());
                let processor = Processor::new(planner(answer), Rc::clone(&events));
                let retention = InputRetentionLimits { max_spool_bytes: 1 << 20 };
                let mut run = if retained {
                    let mut ndjson = Vec::new();
                    for input in &inputs { ndjson.extend_from_slice(input.original); ndjson.push(b'\n'); }
                    JobRunner::create_with_retained_ndjson(&root.0, key(), JobId([9; 16]), cap,
                        retention, Cursor::new(ndjson), PopulationReadLimits { max_stream_bytes: 65536,
                            max_lines: 2 }, processor, &mut Continue)
                } else { JobRunner::create(&root.0, key(), JobId([9; 16]), cap, &inputs,
                    processor, &mut Continue) }.unwrap();
                assert_eq!(run.step(&mut Continue).unwrap().unwrap().committed, 1); drop(run);
                let processor = Processor::new(planner(answer), Rc::clone(&events));
                let mut resumed = if retained {
                    JobRunner::resume_with_retained_inputs(&root.0, key(), JobId([9; 16]), cap, retention,
                        processor, TailPolicy::Refuse, &mut Continue)
                } else { JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &inputs,
                    processor, TailPolicy::Refuse, &mut Continue) }.unwrap();
                let progress = resumed.run(&mut Continue).unwrap();
                assert_eq!((progress.committed, progress.attempts), (2, 2));
                assert_eq!(progress.reserved_work, quote(&config(answer)).checked_add(quote(&config(answer))).unwrap());
                resumed.materialize_ordered(&mut Continue).unwrap(); drop(resumed);
                assert_eq!(*events.prepared.borrow(), vec!["alpha", "beta"]);
                assert_eq!(*events.executed.borrow(), vec![1, 2]); assert_eq!(events.released.get(), 2);
                assert_eq!(fs::read(root.0.join("materialized.ndjson")).unwrap(), expected);
            }
        }
    }

    #[test]
    fn failed_complete_attempt_commits_nothing_and_all_six_debits_survive_reopen() {
        for answer in [false, true] { for n in 0..6 {
            let mut c = config(answer); let spent = quote(&c); let mut lifetime = limits(&c).max_work;
            *axis(&mut lifetime, n) = *axis(&mut quote(&c), n);
            c.work.max_model_work = lifetime.model; c.work.masks.max_visits_per_run = lifetime.mask_node_visits;
            let make = || factory(c.clone()).unwrap();
            let root = Root::new(); let inputs = inputs(answer); let events = Rc::new(Events::default());
            let mut processor = Processor::new(make(), Rc::clone(&events)); processor.fail = true;
            let mut run = JobRunner::create(&root.0, key(), JobId([9; 16]), limits(&c), &inputs,
                processor, &mut Continue).unwrap();
            assert_eq!(error(run.step(&mut Continue)), JobRunError::Processor(BatchCode::Execution.into()));
            assert_eq!((run.progress().committed, run.progress().attempts), (0, 1));
            assert_eq!(run.progress().reserved_work, spent); assert!(run.is_stopped()); drop(run);
            let mut resumed = JobRunner::resume(&root.0, key(), JobId([9; 16]), limits(&c), &inputs,
                Processor::new(make(), Rc::clone(&events)), TailPolicy::Refuse, &mut Continue).unwrap();
            assert_eq!(error(resumed.step(&mut Continue)), JobRunError::Storage(JobError::WorkLimit));
            assert_eq!(resumed.progress().reserved_work, spent); assert_eq!(resumed.progress().committed, 0);
            assert_eq!(*events.executed.borrow(), vec![1]); assert_eq!(events.released.get(), 0);
        } }
    }

    #[test]
    fn recipe_question_and_original_passage_drift_refuse_before_any_tail_repair() {
        let root = Root::new(); let inputs = inputs(true); let cap = limits(&config(true));
        let events = Rc::new(Events::default()); let mut control = CancelAfterSync(Rc::clone(&events));
        let mut run = JobRunner::create(&root.0, key(), JobId([9; 16]), cap, &inputs,
            Processor::new(planner(true), Rc::clone(&events)), &mut control).unwrap();
        assert_eq!(error(run.step(&mut control)),
            JobRunError::Storage(JobError::Cancelled(DecodeCancellationKind::PollQuota)));
        assert_eq!(run.progress().committed, 0); assert_eq!(run.progress().reserved_work, quote(&config(true)));
        assert_eq!(events.released.get(), 1); assert!(!events.held.get()); drop(run);
        let prepared = events.prepared.borrow().len();
        for change in 0..2 {
            let mut c = config(true);
            if change == 0 { c.options.judge_policy.minimum_margin_milli += 1; }
            else if let Int8SemanticSourceBatchTask::Answer { ref mut options, .. } = c.task {
                options.max_answer_scalars -= 1;
            }
            assert_eq!(error(JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &inputs,
                Processor::new(factory(c).unwrap(), Rc::clone(&events)), TailPolicy::DiscardUncommitted, &mut Continue)),
                JobRunError::Storage(JobError::Mismatch(MismatchField::Recipe)));
        }
        for change in 0..5 {
            let mut value: serde_json::Value = serde_json::from_slice(inputs[0].original).unwrap();
            match change {
                0 => value["text"] = "Who else met Bob?".into(),
                1 => value["task_args"]["passages"][0]["id"] = "different-id".into(),
                2 => value["task_args"]["passages"][0]["text"] = "Alice stayed.".into(),
                3 => value["task_args"]["passages"].as_array_mut().unwrap().reverse(),
                _ => value["task_args"]["passages"] = serde_json::json!([
                    {"id":"p1","text":"Alice met Bob.\n\nA second original passage."}]),
            }
            let changed = serde_json::to_vec(&value).unwrap();
            let population = [JobInput { id: "alpha", original: &changed, normalized: &changed },
                JobInput { id: "beta", original: inputs[1].original, normalized: inputs[1].normalized }];
            assert_eq!(error(JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &population,
                Processor::new(planner(true), Rc::clone(&events)), TailPolicy::DiscardUncommitted, &mut Continue)),
                JobRunError::Storage(JobError::Mismatch(MismatchField::Population)), "input axis {change}");
        }
        assert_eq!(events.prepared.borrow().len(), prepared);
        // Every mismatched resume must leave the original unauthorized tail.
        assert_eq!(error(JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &inputs,
            Processor::new(planner(true), Rc::clone(&events)), TailPolicy::Refuse, &mut Continue)),
            JobRunError::Storage(JobError::UncommittedTail));
        let mut resumed = JobRunner::resume(&root.0, key(), JobId([9; 16]), cap, &inputs,
            Processor::new(planner(true), Rc::clone(&events)), TailPolicy::DiscardUncommitted, &mut Continue).unwrap();
        let progress = resumed.run(&mut Continue).unwrap();
        assert_eq!((progress.committed, progress.attempts), (2, 3));
        assert_eq!(*events.executed.borrow(), vec![1, 1, 2]); assert_eq!(events.released.get(), 3);
    }

    #[test]
    fn unknown_qa_record_policy_or_duplicate_keys_refuse_before_storage_and_preparation() {
        for record in [
            r#"{"id":"alpha","text":"Who?","task_args":{"passages":[{"id":"p","text":"Alice."}],"options":{}}}"#,
            r#"{"id":"alpha","text":"Who?","task_args":{"passages":[{"id":"p","text":"Alice.","budget":1}]}}"#,
            r#"{"id":"alpha","text":"Who?","task_args":{"passages":[],"passages":[]}}"#,
            r#"{"id":"alpha","text":"Who?","task_args":[]}"#,
        ] {
            let root = Root::new(); let events = Rc::new(Events::default());
            let input = [JobInput { id: "alpha", original: record.as_bytes(), normalized: record.as_bytes() }];
            assert_eq!(error(JobRunner::create(&root.0, key(), JobId([9; 16]), limits(&config(true)), &input,
                Processor::new(planner(true), Rc::clone(&events)), &mut Continue)), JobRunError::InvalidEnvelope);
            assert_eq!(fs::read_dir(&root.0).unwrap().count(), 0); assert!(events.prepared.borrow().is_empty());
        }
    }
}
