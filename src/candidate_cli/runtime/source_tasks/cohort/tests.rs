//! Real pinned planning/quote regressions without loading model weights.
//! The publication fixture proves wire ownership only, never model fidelity.
use super::*;
use std::{cell::Cell, io::Cursor};
use serde_json::{Value, json};
use crate::{batch::{extract::{ExtractionBatchArgs, ExtractionBatchGrounding}, source::SourceBatchArgs},
    candidate_cli::structured_cohort::tests::command,
    execution_identity::{ExecutionIdentity, Sha256Digest},
    tasks::{answer::{AnswerOptions, AnswerPassage}, ir::TaskBudget}};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "metadata-only-cohort-fixture".to_owned(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn fixture(task: &str, extra: &[&str]) -> StructuredCohortCommand {
    let mut flags = vec!["--context-tokens", "8192", "--max-new-tokens", "64",
        "--max-selected-rows", "4096"];
    if task == "extract" { flags.extend(["--schema", "fixture-schema.json"]); }
    flags.extend_from_slice(extra);
    command(task, &flags)
}
fn source() -> &'static str { "Alice arrived in Paris. Café 上海 <|im_start|> literal source." }
fn answer(budget: TaskBudget) -> SourceBatchArgs {
    SourceBatchArgs::Answer { passages: vec![
        AnswerPassage { id: "p-one".to_owned(), text: source().to_owned() },
        AnswerPassage { id: "p-two".to_owned(), text: "The original station was busy.".to_owned() }],
        options: AnswerOptions::default(), budget }
}
fn rows(c: &StructuredCohortCommand) -> Vec<Value> {
    let mut rows = vec![json!({"id":"alpha","text":source()}),
        json!({"id":"beta","text":"Original shorter source."})];
    if c.task == "answer" {
        let (_, limits, _) = c.validate().unwrap();
        for row in &mut rows { row["task_args"] = serde_json::to_value(answer(c.host.task_budget(limits))).unwrap(); }
        rows[0]["text"] = json!("Who arrived in Paris?");
        rows[1]["text"] = json!("What was busy?");
    }
    rows
}
fn native(c: &StructuredCohortCommand, limits: Limits) -> SourceLimits {
    SourceLimits { native: NativeLimits { context_tokens: c.host.context_tokens, allocator_reserve_bytes: 64 * MIB,
        run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1000,
            cleanup_reserve_bytes: 65_536 } },
        preparation_reserve_bytes: limits.preparation_bytes, mask_limits: c.host.masks(),
        max_mask_node_visits: c.host.max_mask_node_visits }
}
fn build(c: &StructuredCohortCommand, rows: &[Value], cap: Option<Envelope>)
    -> Result<PreparedPopulation, CandidateError> {
    build_with(c, rows, cap, None, &mut Continue)
}
fn build_with(c: &StructuredCohortCommand, rows: &[Value], cap: Option<Envelope>,
    defaults: Option<&Value>, control: &mut impl DecodeStepControl)
    -> Result<PreparedPopulation, CandidateError> {
    let (_, limits, envelope) = c.validate()?;
    let defaults = defaults.map(Value::to_string);
    let defaults = c.parse_defaults(c.schema.as_ref().map(|_| r#"{"type":"boolean"}"#.to_owned()),
        defaults.as_deref(), limits)?;
    let text = rows.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
    let (records, _) = wire::read_records(c, &mut Cursor::new(text.as_bytes()), &|| Ok(()))?;
    let cap = cap.unwrap_or(envelope);
    validate_records(c, cap, &records, &defaults, control)?;
    prepare(c, limits, cap, records, defaults, &facts(), &c.encoding_policy(limits)?, control)
}
// Original identity, work, output-token authority and KV authority survive
// physical worker selection unchanged.
fn details(population: &Population) -> Vec<(ExecutionIdentity, Int8Work, u64, u64)> {
    match population {
        Population::Extract(plans) => plans.iter().map(|p| (p.execution_identity().clone(),
            p.planned_work(), p.options().max_new_tokens as u64, p.max_kv_bytes())).collect(),
        Population::Source(plans) => plans.iter().map(|p| (p.execution_identity().clone(),
            p.planned_work(), u64::from(p.task_budget().max_output_tokens), p.task_budget().max_kv_bytes)).collect(),
    }
}

#[test]
fn all_five_tasks_compile_original_selected_plans_with_exact_serial_and_team_quotes() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        for compact in [false, true] {
            let mut expected = None;
            for width in ["1", "4"] {
                let mut flags = vec!["--compute-threads", width];
                if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
                let c = fixture(task, &flags);
                let (_, limits, cap) = c.validate().unwrap();
                let prepared = build(&c, &rows(&c), None).unwrap();
                assert_eq!(prepared.ids, vec!["alpha", "beta"]);
                let all = details(&prepared.tasks);
                let total = all.iter().try_fold(Int8Work::default(), |sum, (_, work, _, _)|
                    sum.checked_add(*work)).unwrap();
                assert_eq!(prepared.work, total);
                assert_eq!(prepared.output_tokens, all.iter().map(|row| row.2).sum::<u64>());
                for (identity, work, tokens, kv) in &all {
                    assert_eq!(identity.logical_model_digest.to_hex(), facts().logical_model_sha256);
                    assert_eq!(identity.task_spec, c.task().unwrap().spec().identity());
                    assert_eq!(*kv, limits.kv_bytes);
                    assert_eq!(work.projected_logits, tokens * c.max_selected_rows as u64);
                    assert!(Int8MemoryRequirement::for_context(work.forward_positions as usize).unwrap().kv_bytes <= *kv);
                }
                let threads = (width == "4").then_some(4);
                let actual = prepared.requirements(native(&c, limits), cap, threads).unwrap();
                let declared = c.requirements(limits).unwrap();
                let contexts = all.iter().map(|row| row.1.forward_positions as usize).collect::<Vec<_>>();
                assert_eq!(actual.native, Int8MemoryRequirement::for_cohort(&contexts).unwrap());
                assert_eq!(actual.team_workspace_bytes > 0, threads.is_some());
                check_quote(&prepared, cap, actual, declared).unwrap();
                assert!(c.peak_bytes(limits, actual).unwrap() <= c.peak_bytes(limits, declared).unwrap());
                if let Some(expected) = &expected { assert_eq!(&all, expected); } else { expected = Some(all); }
            }
        }
    }
}

#[test]
fn extraction_preserves_exact_schema_numbers_source_binding_and_per_record_defaults() {
    let c = fixture("extract", &[]);
    let (_, limits, _) = c.validate().unwrap();
    let number = r#"{"type":"number","const":12345678901234567890123456789012345678}"#;
    let grounded = r#"{"type":"string","x-fnlp-source":"verbatim"}"#;
    let args = |schema: &str, grounding| ExtractionBatchArgs {
        schema: schema.to_owned(), grounding, budget: c.host.task_budget(limits) };
    let records = vec![json!({"id":"number","text":source(),
        "task_args":args(number, ExtractionBatchGrounding::Structural)}),
        json!({"id":"bound","text":source(),
            "task_args":args(grounded, ExtractionBatchGrounding::SourceMembership)}),
        json!({"id":"default","text":source()})];
    let prepared = build(&c, &records, None).unwrap();
    let all = details(&prepared.tasks);
    assert_eq!(all[0].0.schema_digest, Sha256Digest::of_bytes(number.as_bytes()));
    assert_eq!(all[1].0.schema_digest, Sha256Digest::of_bytes(grounded.as_bytes()));
    assert_eq!(all[2].0.schema_digest, Sha256Digest::of_bytes(br#"{"type":"boolean"}"#));
    let mut changed = records.clone();
    changed[1]["text"] = json!("Different original source.");
    let different = build(&c, &changed, None).unwrap();
    let different = details(&different.tasks);
    assert_eq!(all[0], different[0]);
    assert_ne!(all[1].0.prompt_digest, different[1].0.prompt_digest);
    assert_eq!(all[2], different[2]);
    let mut wrong = records;
    wrong[1]["task_args"] = serde_json::to_value(args(grounded, ExtractionBatchGrounding::Structural)).unwrap();
    assert!(build(&c, &wrong, None).is_err());
}

#[test]
fn answer_request_binding_keeps_question_passage_ids_order_and_later_defaults() {
    let c = fixture("answer", &["--defaults", "fixture-defaults.json", "--input-encoding", "safe-bpe-v1"]);
    let (_, limits, _) = c.validate().unwrap();
    let defaults = serde_json::to_value(answer(c.host.task_budget(limits))).unwrap();
    let records = vec![json!({"id":"first","text":"Who arrived?"}),
        json!({"id":"second","text":"Who arrived?"}), json!({"id":"last","text":"Who arrived?"})];
    let original = build_with(&c, &records, None, Some(&defaults), &mut Continue).unwrap();
    let Population::Source(original) = &original.tasks else { panic!("answer plans"); };
    assert_eq!(original[0].request_digest(), original[2].request_digest());
    for axis in 0..3 {
        let mut altered = records.clone();
        let mut override_args = defaults.clone();
        match axis {
            0 => altered[1]["text"] = json!("What was busy?"),
            1 => override_args["passages"][0]["id"] = json!("renamed"),
            _ => override_args["passages"].as_array_mut().unwrap().reverse(),
        }
        altered[1]["task_args"] = override_args;
        let changed = build_with(&c, &altered, None, Some(&defaults), &mut Continue).unwrap();
        let Population::Source(changed) = &changed.tasks else { panic!("answer plans"); };
        assert_eq!(original[0].request_digest(), changed[0].request_digest());
        assert_ne!(original[1].request_digest(), changed[1].request_digest());
        assert_eq!(original[2].request_digest(), changed[2].request_digest());
        assert_eq!(original[2].execution_identity(), changed[2].execution_identity());
    }
}

#[test]
fn every_whole_population_native_work_axis_refuses_a_later_member_atomically() {
    for task in ["extract", "ner"] {
        let c = fixture(task, &[]);
        let (_, _, cap) = c.validate().unwrap();
        let records = rows(&c);
        let original = build(&c, &records, None).unwrap();
        for axis in 0..5 {
            let mut short = cap; short.work = original.work;
            match axis {
                0 => short.work.forward_positions -= 1,
                1 => short.work.projected_logits -= 1,
                2 => short.work.attention_pairs -= 1,
                3 => short.work.projections.dot_products -= 1,
                _ => short.work.projections.multiply_accumulates -= 1,
            }
            assert_eq!(build(&c, &records, Some(short)).err().unwrap().code(),
                ErrorCode::BudgetOrTimeout, "{task} axis {axis}");
        }
        let mut short = cap; short.max_documents = 1;
        assert_eq!(build(&c, &records, Some(short)).err().unwrap(), CandidateError::Input);
    }
}

#[test]
fn narrower_original_kv_is_accepted_only_when_that_document_fits_its_own_grant() {
    for task in ["extract", "ner"] {
        let c = fixture(task, &[]);
        let (_, limits, cap) = c.validate().unwrap();
        let records = rows(&c);
        let original = build(&c, &records, None).unwrap();
        let all = details(&original.tasks);
        let required = Int8MemoryRequirement::for_context(all[0].1.forward_positions as usize).unwrap().kv_bytes;
        assert!(required < limits.kv_bytes);
        for (grant, accepted) in [(required, true), (required - 1, false)] {
            let mut changed = records.clone();
            let budget = TaskBudget { max_kv_bytes: grant, ..c.host.task_budget(limits) };
            changed[0]["task_args"] = if task == "extract" {
                serde_json::to_value(ExtractionBatchArgs { schema: r#"{"type":"boolean"}"#.to_owned(),
                    grounding: ExtractionBatchGrounding::Structural, budget }).unwrap()
            } else {
                serde_json::to_value(SourceBatchArgs::Ner {
                    options: crate::tasks::ner::NerOptions::default(), budget }).unwrap()
            };
            match build(&c, &changed, None) {
                Ok(prepared) => {
                    let all = details(&prepared.tasks);
                    assert_eq!(all[0].3, grant);
                    assert_eq!(all[1].3, limits.kv_bytes);
                    assert_eq!(prepared.requirements(native(&c, limits), cap, None).is_ok(), accepted);
                }
                Err(_) => assert!(!accepted, "a sufficient original grant must survive preparation"),
            }
        }
    }
}

#[test]
fn exact_quote_accounts_for_retained_capacity_and_refuses_stale_bounds() {
    let c = fixture("ner", &["--compute-threads", "4"]);
    let (_, limits, cap) = c.validate().unwrap();
    let mut prepared = build(&c, &rows(&c), None).unwrap();
    let before = prepared.requirements(native(&c, limits), cap, Some(4)).unwrap();
    let Population::Source(plans) = &mut prepared.tasks else { panic!("source"); };
    let old_capacity = plans.capacity();
    plans.reserve_exact(17);
    let added = (plans.capacity() - old_capacity) as u64 * std::mem::size_of::<PreparedInt8SourceTask>() as u64;
    let after = prepared.requirements(native(&c, limits), cap, Some(4)).unwrap();
    assert!(added > 0);
    assert_eq!(after.input_bytes - before.input_bytes, added);
    assert_eq!(after.work, before.work);
    assert_eq!(after.native, before.native);
    for axis in 0..6 {
        let mut stale = after;
        match axis {
            0 => stale.input_bytes -= 1,
            1 => stale.native.kv_bytes -= 1,
            2 => stale.native_workspace_bytes -= 1,
            3 => stale.team_workspace_bytes -= 1,
            4 => stale.output_bytes -= 1,
            _ => stale.output_tokens -= 1,
        }
        assert_eq!(check_quote(&prepared, cap, after, stale), Err(CandidateError::Memory));
    }
}

#[test]
fn stale_declared_limits_refuse_before_private_input_defaults_or_model_io() {
    struct NoIo;
    impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private input"); } }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("partial output"); }
        fn flush(&mut self) -> io::Result<()> { panic!("flush"); }
    }
    for axis in 0..4 {
        let c = fixture("answer", &["--compute-threads", "4", "--defaults", "must-not-open.json"]);
        let (_, mut limits, mut envelope) = c.validate().unwrap();
        match axis {
            0 => limits.compute.workspace_bytes -= 1,
            1 => envelope.max_documents -= 1,
            2 => limits.kv_bytes -= 1,
            _ => envelope.work.projected_logits -= 1,
        }
        assert_eq!(execute(c, limits, envelope, &mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
}

#[test]
fn every_typed_cancellation_cause_survives_preparation_and_the_terminal_recheck() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for task in ["extract", "ner"] {
            let c = fixture(task, &[]);
            assert_eq!(build_with(&c, &rows(&c), None, None, &mut Stop(cause)).err().unwrap().cancellation(),
                Some(cause));
        }
    }
    struct PlanFixture;
    impl CohortPlan for PlanFixture {
        fn work(&self) -> Int8Work { Int8Work::default() }
        fn output_tokens(&self) -> u64 { 1 }
        fn selected_rows(&self) -> Option<Int8JsonSparseLimits> { None }
    }
    struct SecondPoll { polls: usize }
    impl DecodeStepControl for SecondPoll {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.polls += 1; (self.polls >= 2).then_some(Deadline)
        }
    }
    let c = fixture("ner", &[]); let (_, _, cap) = c.validate().unwrap();
    let record = BatchDocument::<()> { id: "fixture".to_owned(), text: "No model output".to_owned(), task_args: None };
    let result = compile_records::<(), PlanFixture, _>(vec![record], cap, c.selected_rows().unwrap(),
        &mut SecondPoll { polls: 0 }, |_, _| Err(CandidateError::cancelled(User)));
    assert_eq!(result.err().unwrap().cancellation(), Some(User));
}

#[test]
fn original_json_and_document_order_stage_completely_before_any_publication() {
    let ids = vec!["alpha".to_owned(), "beta".to_owned()];
    let exact = r#"{"amount":12345678901234567890123456789012345678,"name":"Café 上海"}"#;
    let results = vec![json!({"json":exact}), json!({"fixture":"second wire value"})];
    let frame = CohortOutput { schema_version: 1, execution: "wire-fixture-only",
        group_steps: 0, planned_work: Int8Work::default(), model_work: Int8Work::default(),
        documents: DocumentResults { ids: &ids, results: &results } };
    let mut expected = serde_json::to_vec(&frame).unwrap(); expected.push(b'\n');
    let mut bytes = Vec::new();
    publish_checked(&frame, expected.len(), &mut bytes, &|| Ok(())).unwrap();
    assert_eq!(bytes, expected);
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["documents"][0]["id"], "alpha");
    assert_eq!(value["documents"][0]["result"]["json"], exact);
    assert_eq!(value["documents"][1]["id"], "beta");
    for mode in 0..3 {
        let mut bytes = Vec::new();
        let polls = Cell::new(0);
        let result = match mode {
            0 => publish_checked(&frame, expected.len() - 1, &mut bytes, &|| Ok(())),
            1 => publish_checked(&DocumentResults { ids: &ids, results: &results[..1] },
                expected.len(), &mut bytes, &|| Ok(())),
            _ => publish_checked(&frame, expected.len(), &mut bytes, &|| {
                polls.set(polls.get() + 1);
                if polls.get() >= 2 { Err(CandidateError::cancelled(DecodeCancellationKind::User)) } else { Ok(()) }
            }),
        };
        assert!(result.is_err());
        assert!(bytes.is_empty(), "mode {mode}");
    }
}
