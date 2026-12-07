//! Real pinned compiler/quote and wire-publication regressions. No weights are
//! loaded; JSON fixtures below prove framing only, never native model success.
use super::*;
use std::{cell::Cell, io::Cursor, time::Duration};
use serde_json::{Value, json};
use crate::{candidate_cli::scored_cohort::tests::command,
    execution_identity::ExecutionIdentity,
    hosted::RunLimits,
    native_engine::strict_int8::StrictInt8Error,
    tasks::{classify::{ClassificationMode, quantized::Int8ClassificationError},
        ir::TaskBudget, sentiment::quantized::Int8SentimentError}};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "metadata-only-cohort-fixture".to_owned(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn native(c: &ScoreCohortCommand) -> NativeLimits {
    NativeLimits { context_tokens: c.host.context_tokens, allocator_reserve_bytes: 64 * MIB,
        run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1000,
            cleanup_reserve_bytes: 65_536 } }
}
fn labels() -> Value { json!({"labels":[{"id":"yes"},{"id":"no"}]}) }
fn pairwise() -> Value {
    json!({"mode":"pairwise","criterion":"Exact factual quality","b":"Original comparison B",
        "policy":{"minimum_margin_milli":0,"maximum_order_disagreement_milli":4294967295_u32}})
}
fn rubric() -> Value {
    json!({"mode":"rubric","rubric":{"schema_version":1,"revision":"local-test",
        "declared_origin_digest":"ab".repeat(32),"scale_maximum":2,
        "criteria":[{"id":"accuracy","description":"Exact facts","weight":2},
            {"id":"clarity","description":"Clear wording","weight":1}]},
        "policy":{"minimum_peak_weight_ppm":0,"maximum_normalized_entropy_ppm":1000000}})
}
fn faithful() -> Value {
    json!({"mode":"faithfulness","claim":"Alice arrived in Paris.",
        "policy":{"minimum_candidate_weight_ppm":700000,"minimum_margin_milli":100,
            "evidence_window_bytes":64,"max_evidence_windows":8,"max_evidence_spans":8}})
}
fn source() -> &'static str {
    "Alice arrived in Paris. The station was busy. She stayed near the river. Original evidence continues."
}
fn rows() -> Vec<Value> {
    vec![json!({"id":"alpha","text":source()}), json!({"id":"beta","text":"A shorter exact source."})]
}
fn build(c: &ScoreCohortCommand, defaults: Option<&Value>, rows: &[Value], cap: Option<Envelope>)
    -> Result<PreparedPopulation, CandidateError> {
    let (_, limits, envelope) = c.validate()?;
    let defaults = defaults.map(Value::to_string);
    let defaults = c.parse_defaults(defaults.as_deref(), limits)?;
    let corpus = super::super::batch::configure_scored_with_encoding(
        c.kind()?, &c.host, &facts(), limits, defaults, &c.encoding_policy()?)?;
    let text = rows.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
    let (records, _) = wire::read_records(c, &mut Cursor::new(text.as_bytes()), &|| Ok(()))?;
    prepare(records, corpus, cap.unwrap_or(envelope), &mut Continue)
}
fn details(population: &Population) -> Vec<(ExecutionIdentity, Int8Work, Vec<usize>, TaskBudget)> {
    match population {
        Population::Classify(plans) => plans.iter().map(|p| (p.execution_identity().clone(),
            p.planned_work(), p.cohort_contexts().unwrap(), p.task_budget())).collect(),
        Population::Sentiment(plans) => plans.iter().map(|p| (p.execution_identity().clone(),
            p.planned_work(), p.cohort_contexts().unwrap(), p.task_budget())).collect(),
        Population::Judge(plans) => plans.iter().map(|p| (p.execution_identity().clone(),
            p.planned_work(), p.cohort_contexts().unwrap(), p.task_budget())).collect(),
    }
}

#[test]
fn every_complete_task_shape_uses_real_plans_and_exact_serial_or_team_quotes() {
    let mut multi = labels(); multi["mode"] = json!("multi_label");
    for (task, defaults, expected_per_document) in [
        ("classify", Some(labels()), Some(1)), ("classify", Some(multi), Some(2)),
        ("sentiment", None, Some(4)), ("judge", Some(pairwise()), Some(2)),
        ("judge", Some(rubric()), Some(2)), ("judge", Some(faithful()), None)] {
        for compact in [false, true] {
            let mut expected = None;
            for width in ["1", "4"] {
                let mut flags = vec!["--compute-threads", width];
                if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
                let c = command(task, &flags);
                let (_, limits, envelope) = c.validate().unwrap();
                let prepared = build(&c, defaults.as_ref(), &rows(), None).unwrap();
                assert_eq!(prepared.ids, vec!["alpha", "beta"]);
                let all = details(&prepared.tasks);
                assert_eq!(all.len(), 2);
                if let Some(heads) = expected_per_document {
                    assert!(all.iter().all(|(_, _, rows, _)| rows.len() == heads));
                } else {
                    assert!(all[0].2.len() > 1, "full source plus original evidence heads");
                }
                let contexts = all.iter().flat_map(|(_, _, rows, _)| rows.iter().copied()).collect::<Vec<_>>();
                let total = all.iter().try_fold(Int8Work::default(), |sum, (_, work, _, _)| sum.checked_add(*work)).unwrap();
                assert_eq!(prepared.heads, contexts.len());
                assert_eq!(prepared.work, total);
                for (identity, _, rows, budget) in &all {
                    assert_eq!(identity.logical_model_digest.to_hex(), facts().logical_model_sha256);
                    assert_eq!(budget.max_kv_bytes, limits.kv_bytes);
                    assert!(Int8MemoryRequirement::for_cohort(rows).unwrap().kv_bytes <= budget.max_kv_bytes);
                }
                let threads = (width == "4").then_some(4);
                let actual = prepared.requirements(native(&c), limits.preparation_bytes, envelope, threads).unwrap();
                let declared = c.requirements(limits).unwrap();
                assert_eq!(actual.native, Int8MemoryRequirement::for_cohort(&contexts).unwrap());
                assert_eq!(actual.documents, prepared.ids.len());
                assert_eq!(actual.work, total);
                assert_eq!(actual.team_workspace_bytes > 0, threads.is_some());
                check_quote(&prepared, envelope, actual, declared).unwrap();
                assert!(c.peak_bytes(limits, actual).unwrap() <= c.peak_bytes(limits, declared).unwrap());
                // Physical worker selection changes neither prompt identity,
                // head population, TaskBudget nor planned native work.
                if let Some(expected) = &expected { assert_eq!(&all, expected); } else { expected = Some(all); }
            }
        }
    }
}

#[test]
fn ragged_members_retain_all_heads_and_an_override_never_changes_later_defaults() {
    let c = command("classify", &[]);
    let (_, limits, _) = c.validate().unwrap();
    let crate::candidate_cli::scored_batch::Defaults::Classify(Some(mut different)) = c.parse_defaults(Some(&labels().to_string()), limits).unwrap()
        else { panic!("classification defaults"); };
    different.mode = ClassificationMode::MultiLabel;
    let records = vec![json!({"id":"a","text":"First original"}),
        json!({"id":"b","text":"Second original","task_args":different}),
        json!({"id":"c","text":"Third original"})];
    let prepared = build(&c, Some(&labels()), &records, None).unwrap();
    assert_eq!(details(&prepared.tasks).iter().map(|d| d.2.len()).collect::<Vec<_>>(), vec![1,2,1]);
    assert_eq!(prepared.heads, 4);
    let c = command("sentiment", &[]);
    let (_, limits, _) = c.validate().unwrap();
    let one = json!({"axes":["valence"],"budget":c.host.budget(limits)});
    let records = vec![json!({"id":"a","text":"First original"}),
        json!({"id":"b","text":"Second original","task_args":one}),
        json!({"id":"c","text":"Third original"})];
    let prepared = build(&c, None, &records, None).unwrap();
    assert_eq!(details(&prepared.tasks).iter().map(|d| d.2.len()).collect::<Vec<_>>(), vec![4,1,4]);
    assert_eq!(prepared.heads, 9);
    let c = command("judge", &[]);
    let (_, limits, _) = c.validate().unwrap();
    let mut second = faithful(); second["budget"] = serde_json::to_value(c.host.budget(limits)).unwrap();
    let mut third = rubric(); third["budget"] = serde_json::to_value(c.host.budget(limits)).unwrap();
    let records = vec![json!({"id":"a","text":"First A"}),
        json!({"id":"b","text":source(),"task_args":second}),
        json!({"id":"c","text":"Original rubric document","task_args":third})];
    let prepared = build(&c, Some(&pairwise()), &records, None).unwrap();
    let all = details(&prepared.tasks);
    assert_eq!(all[0].2.len(), 2);
    assert!(all[1].2.len() > 1);
    assert_eq!(all[2].2.len(), 2);
    assert_eq!(prepared.heads, all.iter().map(|d| d.2.len()).sum::<usize>());
}

#[test]
fn every_native_work_axis_and_the_complete_head_count_refuse_a_later_member_atomically() {
    let c = command("sentiment", &[]);
    let (_, _, envelope) = c.validate().unwrap();
    let prepared = build(&c, None, &rows(), None).unwrap();
    for axis in 0..5 {
        let mut cap = envelope;
        cap.work = prepared.work;
        match axis {
            0 => cap.work.forward_positions -= 1,
            1 => cap.work.projected_logits -= 1,
            2 => cap.work.attention_pairs -= 1,
            3 => cap.work.projections.dot_products -= 1,
            _ => cap.work.projections.multiply_accumulates -= 1,
        }
        assert_eq!(build(&c, None, &rows(), Some(cap)).err().unwrap().code(),
            ErrorCode::BudgetOrTimeout, "axis {axis}");
    }
    let mut short = envelope; short.max_heads = prepared.heads - 1;
    assert_eq!(build(&c, None, &rows(), Some(short)).err().unwrap().code(),
        ErrorCode::AdmissionOrResourceLimit);
    let mut wrong = rows();
    wrong[1]["task_args"] = json!({"axes":["valence"],
        "budget":{"max_input_tokens":u32::MAX,"max_output_tokens":16,"max_output_bytes":4096,
            "max_grammar_states":4096,"max_kv_bytes":u64::MAX}});
    assert!(build(&c, None, &wrong, None).is_err());
}

#[test]
fn an_original_documents_shrunken_kv_allowance_cannot_borrow_another_members_budget() {
    let c = command("sentiment", &[]);
    let (_, limits, envelope) = c.validate().unwrap();
    let normal = build(&c, None, &rows(), None).unwrap();
    let all = details(&normal.tasks);
    let contexts = &all[0].2;
    let single = Int8MemoryRequirement::for_context(*contexts.iter().max().unwrap()).unwrap().kv_bytes;
    assert!(single < Int8MemoryRequirement::for_cohort(contexts).unwrap().kv_bytes);
    let mut budget = c.host.budget(limits); budget.max_kv_bytes = single;
    let mut records = rows();
    records[0]["task_args"] = json!({"axes":crate::tasks::sentiment::SentimentAxis::ALL,"budget":budget});
    // Refusal may be at the genuine per-document planner or its exact
    // simultaneous quote. Neither path can spend a different record's grant.
    if let Ok(prepared) = build(&c, None, &records, None) {
        assert!(prepared.requirements(native(&c), limits.preparation_bytes, envelope, None).is_err());
    }
}

#[test]
fn exact_quote_charges_retained_vector_capacity_and_original_result_caps_independently() {
    let c = command("sentiment", &[]);
    let (_, limits, envelope) = c.validate().unwrap();
    let mut prepared = build(&c, None, &rows(), None).unwrap();
    let before = prepared.requirements(native(&c), limits.preparation_bytes, envelope, None).unwrap();
    let Population::Sentiment(plans) = &mut prepared.tasks else { panic!("sentiment"); };
    let old_capacity = plans.capacity();
    plans.reserve_exact(17);
    let delta = (plans.capacity() - old_capacity) as u64 * std::mem::size_of::<PreparedInt8Sentiment>() as u64;
    assert!(delta > 0);
    let after = prepared.requirements(native(&c), limits.preparation_bytes, envelope, None).unwrap();
    assert_eq!(after.input_bytes - before.input_bytes, delta);
    assert_eq!(after.native, before.native);
    assert_eq!(after.work, before.work);
    let mut small = envelope; small.output_bytes = 1;
    let small = prepared.requirements(native(&c), limits.preparation_bytes, small, None).unwrap();
    assert_eq!(after.input_bytes - small.input_bytes, 8 * (envelope.output_bytes - 1));
    assert!(small.input_bytes > limits.preparation_bytes + 8 * c.host.max_result_bytes as u64 * 2);
    assert_eq!(small.output_bytes, 4100);
    let mut stale = after; stale.input_bytes -= 1;
    assert_eq!(check_quote(&prepared, envelope, after, stale), Err(CandidateError::Memory));
}

#[test]
fn stale_head_geometry_or_team_quotes_refuse_before_any_private_io() {
    struct NoIo;
    impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private input"); } }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("partial output"); }
        fn flush(&mut self) -> io::Result<()> { panic!("flush"); }
    }
    for axis in 0..3 {
        let c = command("judge", &["--compute-threads", "4", "--defaults", "must-not-open.json"]);
        let (_, mut limits, mut envelope) = c.validate().unwrap();
        match axis {
            0 => limits.compute.workspace_bytes -= 1,
            1 => envelope.max_heads -= 1,
            _ => limits.kv_bytes -= 1,
        }
        assert_eq!(execute(c, limits, envelope, &mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
}

#[test]
fn all_typed_cancellation_causes_survive_each_original_task_adapter() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for error in [
            HostedError::Classification(Int8ClassificationError::Native(StrictInt8Error::Cancelled(cause))),
            HostedError::Sentiment(Int8SentimentError::Native(StrictInt8Error::Cancelled(cause))),
            HostedError::Judge(Int8JudgeError::Native(StrictInt8Error::Cancelled(cause)))] {
            assert_eq!(host_error(error).cancellation(), Some(cause));
        }
    }
}

#[test]
fn terminal_recheck_cannot_replace_an_original_typed_compiler_cause() {
    struct PlanFixture;
    impl CohortPlan for PlanFixture {
        fn heads(&self) -> usize { 1 }
        fn work(&self) -> Int8Work { Int8Work::default() }
    }
    struct SecondPoll { polls: usize }
    impl DecodeStepControl for SecondPoll {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.polls += 1; (self.polls >= 2).then_some(DecodeCancellationKind::Deadline)
        }
    }
    let c = command("sentiment", &[]); let (_, _, cap) = c.validate().unwrap();
    let records = vec![BatchDocument::<()> { id: "fixture".to_owned(),
        text: "No model result".to_owned(), task_args: None }];
    let result = compile_records::<(), PlanFixture, _>(records, cap, &mut SecondPoll { polls: 0 },
        |_, _, _| Err(CandidateError::cancelled(DecodeCancellationKind::User)));
    assert_eq!(result.err().unwrap().cancellation(), Some(DecodeCancellationKind::User));
}

#[test]
fn complete_ordered_json_stages_before_publication_and_never_fabricates_missing_results() {
    let ids = vec!["alpha".to_owned(), "beta".to_owned()];
    let results = vec![json!({"fixture":"first wire value"}), json!({"fixture":"second wire value"})];
    let frame = CohortOutput { schema_version: 1, execution: "wire-fixture-only",
        group_steps: 0, projection_groups: 0, documents: DocumentResults { ids: &ids, results: &results } };
    let mut expected = serde_json::to_vec(&frame).unwrap(); expected.push(b'\n');
    let mut bytes = Vec::new();
    publish_checked(&frame, expected.len(), &mut bytes, &|| Ok(())).unwrap();
    assert_eq!(bytes, expected);
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["documents"][0]["id"], "alpha");
    assert_eq!(value["documents"][1]["result"], results[1]);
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
