//! Finite wire, exact defaults and pre-IO admission regression definitions.
use super::*;
use std::{cell::Cell, io::Cursor};
use serde_json::json;
use crate::batch::extract::ExtractionBatchGrounding;

pub(in crate::candidate_cli) fn command(task: &str, extra: &[&str]) -> StructuredCohortCommand {
    let mut argv = vec!["structured-cohort", "--task", task, "--model", "must-not-open.fnlpq"];
    for (flag, value) in [("--memory-mib", "65536"), ("--preparation-mib", "1024"),
        ("--max-documents", "4"), ("--max-input-bytes", "4096"), ("--max-result-bytes", "4096"),
        ("--max-line-bytes", "8192"), ("--max-total-input-bytes", "65536"),
        ("--max-total-output-bytes", "1048576")] {
        if !extra.contains(&flag) { argv.extend([flag, value]); }
    }
    argv.extend_from_slice(extra);
    StructuredCohortCommand::from_matches(&definition().try_get_matches_from(argv).unwrap()).unwrap()
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused collection read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused collection published partial output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused collection flushed output"); }
}

#[test]
fn all_five_tasks_have_a_finite_route_without_inheriting_stream_or_job_flags() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        let parsed = crate::candidate_cli::definition().try_get_matches_from(["candidate", "structured-cohort",
            "--task", task, "--model", "m", "--memory-mib", "65536", "--max-documents", "2"]).unwrap();
        let CandidateCommand::StructuredCohort(c) = CandidateCommand::from_matches(&parsed).unwrap()
            else { panic!("finite structured route missing"); };
        assert_eq!(c.task, task);
        command(task, &[]).validate().unwrap();
        for flag in ["--prefill-rows", "--cohort-chunks", "--max-requests", "--seed", "--tools",
            "--store-results", "--selected-rows", "--max-heads", "--max-total-tokenizer-input-bytes"] {
            assert!(definition().try_get_matches_from(["structured-cohort", "--task", task,
                "--model", "m", "--memory-mib", "65536", "--max-documents", "2", flag, "2"]).is_err(),
                "{task} {flag}");
        }
    }
    assert!(definition().try_get_matches_from(["structured-cohort", "--task", "ner",
        "--model", "m", "--memory-mib", "65536"]).is_err());
    assert!(crate::candidate_cli::definition().try_get_matches_from(["candidate", "batch", "--task", "ner",
        "--model", "m", "--memory-mib", "65536", "--max-documents", "2"]).is_err());
}

#[test]
fn exact_sources_and_schema_numbers_survive_the_shared_finite_wire_parser() {
    let c = command("extract", &[]);
    let (_, limits, _) = c.validate().unwrap();
    let schema = " {\"type\":\"number\",\"const\":0.12345678901234567890123456789012345678}\n";
    let args = ExtractionBatchArgs { schema: schema.to_owned(), grounding: ExtractionBatchGrounding::Structural,
        budget: c.host.task_budget(limits) };
    let first = json!({"id":"alpha","text":" Café 上海 \r\n<think> literal.","task_args":args});
    let second = json!({"id":"beta","text":"Original tail","task_args":null});
    let text = format!(" \r\n{first}\r\n{second}");
    let (Records::Extract(records), bytes) = read_records(&c, &mut Cursor::new(text.as_bytes()), &|| Ok(())).unwrap()
        else { panic!("extraction records"); };
    assert_eq!(bytes, text.len() as u64);
    assert_eq!(records.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["alpha", "beta"]);
    assert_eq!(records[0].text, " Café 上海 \r\n<think> literal.");
    assert_eq!(records[0].task_args.as_ref().unwrap().schema.as_bytes(), schema.as_bytes());
    assert!(records[1].task_args.is_none());
    let Defaults::Extract(defaults) = c.parse_defaults(None, None, limits).unwrap()
        else { panic!("extraction defaults"); };
    assert!(defaults.is_none());
}

#[test]
fn malformed_late_members_duplicate_ids_and_flush_controls_refuse_the_whole_population() {
    for task in ["extract", "ner"] {
        let c = command(task, &[]);
        for bad in ["", " \r\n", "[]", "null", r#"{"flush":true}"#,
            r#"{"id":"a","id":"b","text":"x"}"#, r#"{"id":"a","\u0069d":"b","text":"x"}"#,
            r#"{"id":"a","text":"x","identity":{}}"#, r#"{"id":"","text":"x"}"#,
            r#"{"id":"bad\nid","text":"x"}"#, r#"{"id":"a","text":"x","task_args":{"model":"foreign"}}"#,
            "{\"id\":\"a\",\"text\":\"first\"}\n{\"id\":\"a\",\"text\":\"second\"}",
            "{\"id\":\"a\",\"text\":\"first\"}\n{\"id\":\"b\",\"text\":\"second\",\"extra\":true}"] {
            assert!(read_records(&c, &mut Cursor::new(bad.as_bytes()), &|| Ok(())).is_err(), "{task} {bad}");
        }
        assert!(read_records(&c, &mut Cursor::new([0xff, b'\n']), &|| Ok(())).is_err());
        let source = json!({"id":"a","text":"x".repeat(c.host.max_input_bytes + 1)}).to_string();
        assert!(read_records(&c, &mut Cursor::new(source.as_bytes()), &|| Ok(())).is_err());
    }
}

#[test]
fn record_count_and_every_wire_byte_are_bounded_including_blank_lines_and_final_eof() {
    let text = b"{\"id\":\"a\",\"text\":\"x\"}\r\n";
    let mut c = command("ner", &["--max-documents", "1"]);
    c.max_total_input_bytes = text.len() as u64;
    c.max_line_bytes = text.len();
    let (_, bytes) = read_records(&c, &mut Cursor::new(text), &|| Ok(())).unwrap();
    assert_eq!(bytes, text.len() as u64);
    c.max_total_input_bytes -= 1;
    assert!(read_records(&c, &mut Cursor::new(text), &|| Ok(())).is_err());
    c.max_total_input_bytes += 1; c.max_line_bytes -= 1;
    assert!(read_records(&c, &mut Cursor::new(text), &|| Ok(())).is_err());
    c.max_line_bytes += 1;
    let mut padded = text.to_vec(); padded.push(b'\n');
    assert!(read_records(&c, &mut Cursor::new(padded), &|| Ok(())).is_err());
    c.max_total_input_bytes = 1024;
    assert!(read_records(&c, &mut Cursor::new(b"{\"id\":\"a\",\"text\":\"x\"}\n{\"id\":\"b\",\"text\":\"y\"}"),
        &|| Ok(())).is_err());
}

#[test]
fn a_stop_after_parsing_a_record_cannot_return_a_partial_population() {
    let c = command("ner", &[]);
    let calls = Cell::new(0);
    let result = read_records(&c, &mut Cursor::new(b"{\"id\":\"a\",\"text\":\"x\"}\n"), &|| {
        let next = calls.get() + 1; calls.set(next);
        if next == 3 { Err(CandidateError::Timeout) } else { Ok(()) }
    });
    assert!(matches!(result, Err(CandidateError::Timeout)));
    assert_eq!(calls.get(), 3);
}

#[test]
fn finite_width_and_worker_width_preserve_all_five_native_and_original_task_authorities() {
    let one = command("ner", &["--max-documents", "1"]);
    let (_, before, cap) = one.validate().unwrap();
    for extra in [vec!["--max-documents", "4"], vec!["--max-documents", "4", "--compute-threads", "4"]] {
        let c = command("ner", &extra);
        let (_, after, envelope) = c.validate().unwrap();
        assert_eq!(envelope.work, cap.work);
        assert_eq!(envelope.task, cap.task);
        assert_eq!(after.kv_bytes, before.kv_bytes);
        assert_eq!(after.kv_bytes, Int8MemoryRequirement::for_context(c.host.context_tokens).unwrap().kv_bytes);
        assert_eq!(envelope.max_mask_node_visits, c.host.max_mask_node_visits * c.max_documents as u64);
        assert_eq!(envelope.task.max_kv_bytes, after.kv_bytes);
    }
    let c = command("ner", &["--max-documents", "4", "--compute-threads", "4",
        "--max-forward-positions", "11", "--max-projected-logits", "12",
        "--max-attention-pairs", "13", "--max-dot-products", "14", "--max-multiply-accumulates", "15"]);
    let work = c.validate().unwrap().2.work;
    assert_eq!([work.forward_positions, work.projected_logits, work.attention_pairs,
        work.projections.dot_products, work.projections.multiply_accumulates], [11, 12, 13, 14, 15]);
}

#[test]
fn invalid_bounds_and_work_caps_refuse_before_input_schema_or_model_io() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        for extra in [vec!["--max-documents", "0"], vec!["--max-documents", "65"],
            vec!["--max-selected-rows", "0"], vec!["--max-selected-rows", "166145"],
            vec!["--compute-threads", "65"], vec!["--max-total-input-bytes", "0"],
            vec!["--max-total-output-bytes", "67108865"], vec!["--max-line-bytes", "1"],
            vec!["--defaults", "-"], vec!["--defaults", "https://example.invalid/defaults"],
            vec!["--max-forward-positions", "16777217"]] {
            assert!(command(task, &extra).execute(&mut NoIo, &mut NoIo).is_err(), "{task} {extra:?}");
        }
        for flag in ["--max-forward-positions", "--max-projected-logits", "--max-attention-pairs",
            "--max-dot-products", "--max-multiply-accumulates"] {
            assert!(command(task, &[flag, "0"]).execute(&mut NoIo, &mut NoIo).is_err(), "{task} {flag}");
        }
    }
}

#[test]
fn selected_rows_is_a_complete_legal_set_bound_without_a_dense_default_branch() {
    let c = command("extract", &[]);
    assert_eq!(c.selected_rows().unwrap().max_rows_per_step, 166_144);
    for cap in [1, 31, 32, 33, 166_144] {
        let mut c = command("extract", &[]);
        c.max_selected_rows = cap;
        assert_eq!(c.selected_rows().unwrap().max_rows_per_step, cap);
    }
}

#[test]
fn shared_schema_and_defaults_preserve_exact_numbers_and_require_explicit_source_membership() {
    let c = command("extract", &["--defaults", "defaults.json"]);
    let (_, limits, _) = c.validate().unwrap();
    let schema = " {\"type\":\"number\",\"const\":0.12345678901234567890123456789012345678}\n";
    let args = ExtractionBatchArgs { schema: schema.to_owned(), grounding: ExtractionBatchGrounding::Structural,
        budget: c.host.task_budget(limits) };
    let Defaults::Extract(Some(parsed)) = c.parse_defaults(None, Some(&serde_json::to_string(&args).unwrap()), limits).unwrap()
        else { panic!("exact defaults"); };
    assert_eq!(parsed.schema.as_bytes(), schema.as_bytes());
    let c = command("extract", &["--schema", "schema.json", "--source-membership"]);
    let (_, limits, _) = c.validate().unwrap();
    let schema = r#"{"type":"string","const":"Alice","x-fnlp-source":"verbatim"}"#;
    let Defaults::Extract(Some(parsed)) = c.parse_defaults(Some(schema.to_owned()), None, limits).unwrap()
        else { panic!("source defaults"); };
    assert_eq!(parsed.grounding, ExtractionBatchGrounding::SourceMembership);
    assert_eq!(parsed.schema, schema);
    let structural = command("extract", &["--schema", "schema.json"]);
    assert!(structural.parse_defaults(Some(schema.to_owned()), None, limits).is_err());
}

#[test]
fn defaults_cannot_expand_any_task_budget_or_replace_the_schema_with_unknown_configuration() {
    let c = command("extract", &["--defaults", "defaults.json"]);
    let (_, limits, _) = c.validate().unwrap();
    let cap = c.host.task_budget(limits);
    let args = ExtractionBatchArgs { schema: r#"{"type":"string"}"#.to_owned(),
        grounding: ExtractionBatchGrounding::Structural, budget: cap };
    let original = serde_json::to_value(&args).unwrap();
    for field in ["max_input_tokens", "max_output_tokens", "max_output_bytes", "max_grammar_states", "max_kv_bytes"] {
        for bad in [0, u64::MAX] {
            let mut changed = original.clone(); changed["budget"][field] = json!(bad);
            assert!(c.parse_defaults(None, Some(&changed.to_string()), limits).is_err(), "{field}");
        }
    }
    let mut smaller_kv = args.clone(); smaller_kv.budget.max_kv_bytes -= 1;
    assert!(c.parse_defaults(None, Some(&serde_json::to_string(&smaller_kv).unwrap()), limits).is_err());
    let mut injected = original; injected["instruction"] = json!("foreign prompt");
    assert!(c.parse_defaults(None, Some(&injected.to_string()), limits).is_err());
    for schema in [r#"{"type":"string","type":"number"}"#, r#"{"type":"string","\u0074ype":"number"}"#,
        r#"{"$ref":"https://example.invalid/schema"}"#] {
        let mut bad = args.clone(); bad.schema = schema.to_owned();
        assert!(c.parse_defaults(None, Some(&serde_json::to_string(&bad).unwrap()), limits).is_err());
    }
    let mut shorter = args; shorter.budget.max_output_tokens = 16;
    assert!(c.parse_defaults(None, Some(&serde_json::to_string(&shorter).unwrap()), limits).is_ok());
}


#[test]
fn explicit_records_keep_narrower_kv_grants_while_defaults_keep_the_fixed_context_contract() {
    let c = command("extract", &[]);
    let (_, limits, envelope) = c.validate().unwrap();
    let cap = envelope.task;
    for (kv, record_ok, default_ok) in [(cap.max_kv_bytes, true, true),
        (cap.max_kv_bytes / 2, true, false), (0, false, false), (cap.max_kv_bytes + 1, false, false)] {
        let budget = TaskBudget { max_kv_bytes: kv, ..cap };
        let extraction = ExtractionBatchArgs { schema: r#"{"type":"string"}"#.to_owned(),
            grounding: ExtractionBatchGrounding::Structural, budget };
        assert_eq!(batch::extraction::validate_extract_record(&extraction, cap, &c.host).is_ok(), record_ok);
        assert_eq!(batch::extraction::validate_extract_defaults(&extraction, cap, &c.host).is_ok(), default_ok);
        assert_eq!(extraction.budget, budget);
        let source = SourceBatchArgs::Ner { options: crate::tasks::ner::NerOptions::default(), budget };
        assert_eq!(batch::validate_source_record(Kind::Ner, &c.host, &source, cap).is_ok(), record_ok);
        assert_eq!(batch::validate_source_defaults(Kind::Ner, &c.host, &source, cap).is_ok(), default_ok);
        assert!(batch::validate_source_record(Kind::Summarize, &c.host, &source, cap).is_err());
        let SourceBatchArgs::Ner { budget: retained, .. } = source else { panic!("original task"); };
        assert_eq!(retained, budget);
    }
    assert_eq!(c.host.task_budget(limits), cap);
}

#[test]
fn source_defaults_keep_the_selected_task_and_answer_requires_real_passages() {
    for task in ["ner", "keyphrases", "summarize"] {
        let c = command(task, &[]);
        let (_, limits, _) = c.validate().unwrap();
        let Defaults::Source(Some(defaults)) = c.parse_defaults(None, None, limits).unwrap()
            else { panic!("built-in source defaults"); };
        let configured = command(task, &["--defaults", "d.json"]);
        assert!(configured.parse_defaults(None, Some(&serde_json::to_string(&defaults).unwrap()), limits).is_ok());
        assert!(command(task, &["--schema", "schema.json"]).execute(&mut NoIo, &mut NoIo).is_err());
    }
    let c = command("answer", &[]);
    let (_, limits, _) = c.validate().unwrap();
    assert!(matches!(c.parse_defaults(None, None, limits).unwrap(), Defaults::Source(None)));
    let args = SourceBatchArgs::Answer {
        passages: vec![crate::tasks::answer::AnswerPassage { id: "p-one".to_owned(), text: " Café 上海 ".to_owned() }],
        options: crate::tasks::answer::AnswerOptions::default(), budget: c.host.task_budget(limits) };
    let line = json!({"id":"question","text":"What was said?","task_args":&args}).to_string();
    let (Records::Source(records), _) = read_records(&c, &mut Cursor::new(line.as_bytes()), &|| Ok(())).unwrap()
        else { panic!("question records"); };
    assert_eq!(records[0].text, "What was said?");
    let Some(SourceBatchArgs::Answer { passages, .. }) = &records[0].task_args else { panic!("typed passages"); };
    assert_eq!(passages[0].id, "p-one");
    assert_eq!(passages[0].text, " Café 上海 ");
    let defaults = serde_json::to_string(&args).unwrap();
    assert!(command("answer", &["--defaults", "d.json"]).parse_defaults(None, Some(&defaults), limits).is_ok());
    assert!(command("ner", &["--defaults", "d.json"]).parse_defaults(None, Some(&defaults), limits).is_err());
}

#[test]
fn schema_switches_cannot_be_silently_ignored_or_combined_with_other_default_authority() {
    for extra in [vec!["--source-membership"], vec!["--schema", "s", "--defaults", "d"]] {
        let mut argv = vec!["structured-cohort", "--task", "extract", "--model", "m",
            "--memory-mib", "65536", "--max-documents", "2"];
        argv.extend(extra);
        assert!(definition().try_get_matches_from(argv).is_err());
    }
    for path in ["", "-", "https://example.invalid/schema"] {
        let mut c = command("extract", &[]); c.schema = Some(PathBuf::from(path));
        assert!(c.execute(&mut NoIo, &mut NoIo).is_err());
    }
    let mut c = command("extract", &[]); c.source_membership = true;
    assert!(c.execute(&mut NoIo, &mut NoIo).is_err());
}

#[test]
fn compact_encoding_covers_schema_and_source_once_per_document_without_multiplying_policy_caps() {
    let flags = ["--input-encoding", "safe-bpe-v1", "--max-tokenizer-pair-checks", "7777",
        "--max-tokenizer-pair-bytes", "65536"];
    let c = command("extract", &flags);
    let (_, limits, _) = c.validate().unwrap();
    let UntrustedEncoding::SafeBpeV1(policy) = c.encoding_policy(limits).unwrap() else { panic!("compact"); };
    assert_eq!(policy.max_input_bytes, c.host.max_input_bytes + extract::SCHEMA_BYTES);
    assert_eq!(policy.max_output_tokens, limits.max_prompt_tokens);
    assert_eq!(policy.max_pair_checks, 7777);
    assert_eq!(policy.max_pair_bytes, 65536);
    let source = command("ner", &flags);
    let (_, source_limits, _) = source.validate().unwrap();
    let UntrustedEncoding::SafeBpeV1(source_policy) = source.encoding_policy(source_limits).unwrap()
        else { panic!("source compact"); };
    assert_eq!(source_policy.max_input_bytes, source.host.max_input_bytes);
    assert_eq!(source_policy.max_pair_checks, policy.max_pair_checks);
    assert_eq!(source_policy.max_pair_bytes, policy.max_pair_bytes);
    let mut one = c; one.max_documents = 1;
    assert_eq!(one.encoding_policy(limits).unwrap(), UntrustedEncoding::SafeBpeV1(policy));
}

#[test]
fn retained_grammar_and_source_index_reserve_grows_with_every_document_before_io() {
    for task in ["extract", "ner"] {
        let one = command(task, &["--max-documents", "1"]);
        let many = command(task, &["--max-documents", "4"]);
        let one_floor = one.preparation_floor(&UntrustedEncoding::ByteFallback).unwrap();
        let many_floor = many.preparation_floor(&UntrustedEncoding::ByteFallback).unwrap();
        let compiler = if task == "extract" { extract::compiler(&one.host) } else { one.host.planning().compiler };
        assert!(many_floor - one_floor >= 3 * (compiler.max_transitions as u64 * 128
            + compiler.max_states as u64 * 512 + compiler.max_schema_bytes as u64 * 32));
        let mut short = command(task, &["--max-documents", "4"]);
        short.host.preparation_mib = (many_floor - 1) / MIB;
        assert!(short.execute(&mut NoIo, &mut NoIo).is_err());
        let mut exact = command(task, &["--max-documents", "4"]);
        exact.host.preparation_mib = many_floor.div_ceil(MIB).max(512);
        exact.validate().unwrap();
    }
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn whole_cohort_and_worker_admission_refuses_before_private_io_without_widening_task_kv() {
    let c = command("extract", &["--compute-threads", "4"]);
    let (_, limits, cap) = c.validate().unwrap();
    let quote = c.requirements(limits).unwrap();
    assert_eq!(quote.documents, c.max_documents);
    assert_eq!(quote.native.kv_bytes, Int8MemoryRequirement::for_cohort(&[c.host.context_tokens; 4]).unwrap().kv_bytes);
    assert_eq!(cap.task.max_kv_bytes, Int8MemoryRequirement::for_context(c.host.context_tokens).unwrap().kv_bytes);
    assert!(quote.native.kv_bytes > cap.task.max_kv_bytes);
    assert!(quote.team_workspace_bytes > 0);
    assert!(quote.input_bytes > limits.preparation_bytes);
    let minimum = c.peak_bytes(limits, quote).unwrap();
    let mut short = command("extract", &["--compute-threads", "4"]);
    short.host.memory_mib = (minimum - 1) / MIB;
    assert_eq!(short.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Memory));
    let mut exact = command("extract", &["--compute-threads", "4"]);
    exact.host.memory_mib = minimum.div_ceil(MIB);
    exact.validate().unwrap();
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn a_valid_finite_population_is_unavailable_before_io_without_the_hosted_profile() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        assert_eq!(command(task, &[]).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Unavailable));
    }
}
