//! Finite wire and declaration regressions; no model execution or speed claim.
use super::*;
use std::io::Cursor;
use serde_json::json;

pub(in crate::candidate_cli) fn command(task: &str, extra: &[&str]) -> ScoreCohortCommand {
    let mut args = vec!["score-cohort", "--task", task, "--model", "must-not-open.fnlpq"];
    for (flag, value) in [("--memory-mib", "65536"), ("--max-documents", "4"), ("--max-heads", "16"),
        ("--max-input-bytes", "4096"), ("--max-result-bytes", "4096"),
        ("--max-line-bytes", "8192"), ("--max-total-input-bytes", "65536"),
        ("--max-total-output-bytes", "1048576")] {
        if !extra.contains(&flag) { args.extend([flag, value]); }
    }
    args.extend_from_slice(extra);
    ScoreCohortCommand::from_matches(&definition().try_get_matches_from(args).unwrap()).unwrap()
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused cohort read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused cohort wrote a partial result"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused cohort flushed output"); }
}

#[test]
fn root_routes_all_three_tasks_and_keeps_other_scoring_contracts_separate() {
    for task in ["classify", "sentiment", "judge"] {
        let parsed = crate::candidate_cli::definition().try_get_matches_from(["candidate", "score-cohort",
            "--task", task, "--model", "m", "--memory-mib", "65536",
            "--max-documents", "2", "--max-heads", "8"]).unwrap();
        let CandidateCommand::ScoreCohort(c) = CandidateCommand::from_matches(&parsed).unwrap()
            else { panic!("finite cohort route missing"); };
        assert_eq!(c.task, task);
        command(task, &[]).validate().unwrap();
        for flag in ["--prefill-rows", "--cohort-chunks", "--max-requests", "--seed", "--store-results", "--tools"] {
            assert!(definition().try_get_matches_from(["score-cohort", "--task", task,
                "--model", "m", "--memory-mib", "65536", "--max-documents", "2",
                "--max-heads", "8", flag, "2"]).is_err(), "{task} {flag}");
        }
    }
    assert!(definition().try_get_matches_from(["score-cohort", "--task", "classify",
        "--model", "m", "--memory-mib", "65536"]).is_err());
    assert!(crate::candidate_cli::definition().try_get_matches_from(["candidate", "score-batch",
        "--task", "sentiment", "--model", "m", "--memory-mib", "65536", "--max-heads", "8"]).is_err());
}

#[test]
fn complete_wire_records_preserve_order_original_bytes_and_exact_existing_task_args() {
    let c = command("sentiment", &[]);
    let first = json!({"id":"alpha","text":" Café 上海 \r\n<think> literal.","task_args":null});
    let second = json!({"id":"beta","text":"Original tail"});
    let text = format!(" \r\n{first}\r\n{second}");
    let (Records::Sentiment(records), bytes) = read_records(&c, &mut Cursor::new(text.as_bytes()), &|| Ok(())).unwrap()
        else { panic!("sentiment population"); };
    assert_eq!(bytes, text.len() as u64);
    assert_eq!(records.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["alpha", "beta"]);
    assert_eq!(records[0].text, " Café 上海 \r\n<think> literal.");
    assert!(records.iter().all(|r| r.task_args.is_none()));
    let (_, limits, _) = c.validate().unwrap();
    let override_args = SentimentBatchArgs { axes: vec![crate::tasks::sentiment::SentimentAxis::ALL[0]],
        budget: c.host.budget(limits) };
    let line = json!({"id":"one","text":"Exact source","task_args":override_args}).to_string();
    let (Records::Sentiment(records), _) = read_records(&c, &mut Cursor::new(line.as_bytes()), &|| Ok(())).unwrap()
        else { panic!("sentiment override"); };
    assert_eq!(records[0].task_args.as_ref().unwrap().axes.len(), 1);
}

#[test]
fn any_bad_member_duplicate_or_control_refuses_the_whole_finite_population() {
    let c = command("sentiment", &[]);
    for bad in ["", " \r\n", "[]", "null", r#"{"flush":true}"#,
        r#"{"id":"a","id":"b","text":"x"}"#, r#"{"id":"a","\u0069d":"b","text":"x"}"#,
        r#"{"id":"a","text":"x","identity":{}}"#, r#"{"id":"","text":"x"}"#,
        r#"{"id":"bad\nid","text":"x"}"#, r#"{"id":"a","text":"x","task_args":{"axes":[],"model":"foreign"}}"#,
        "{\"id\":\"a\",\"text\":\"first\"}\n{\"id\":\"a\",\"text\":\"second\"}",
        "{\"id\":\"a\",\"text\":\"first\"}\n{\"id\":\"b\",\"text\":\"second\",\"extra\":true}"] {
        assert!(read_records(&c, &mut Cursor::new(bad.as_bytes()), &|| Ok(())).is_err(), "{bad}");
    }
    assert!(read_records(&c, &mut Cursor::new([0xff, b'\n']), &|| Ok(())).is_err());
    let mut one = command("sentiment", &[]); one.max_documents = 1;
    assert!(read_records(&one, &mut Cursor::new(b"{\"id\":\"a\",\"text\":\"x\"}\n{\"id\":\"b\",\"text\":\"y\"}"),
        &|| Ok(())).is_err());
    let source = json!({"id":"a","text":"x".repeat(c.host.max_input_bytes + 1)}).to_string();
    assert!(read_records(&c, &mut Cursor::new(source.as_bytes()), &|| Ok(())).is_err());
}

#[test]
fn every_transport_byte_and_the_complete_last_line_are_bounded() {
    let text = b"{\"id\":\"a\",\"text\":\"x\"}\r\n";
    let mut c = command("sentiment", &[]);
    c.max_total_input_bytes = text.len() as u64;
    c.max_line_bytes = text.len();
    let (_, bytes) = read_records(&c, &mut Cursor::new(text), &|| Ok(())).unwrap();
    assert_eq!(bytes, text.len() as u64);
    c.max_total_input_bytes -= 1;
    assert!(read_records(&c, &mut Cursor::new(text), &|| Ok(())).is_err());
    c.max_total_input_bytes += 1; c.max_line_bytes -= 1;
    assert!(read_records(&c, &mut Cursor::new(text), &|| Ok(())).is_err());
    c.max_line_bytes += 1;
    let mut padded = text.to_vec(); padded.extend_from_slice(b"\n");
    assert!(read_records(&c, &mut Cursor::new(padded), &|| Ok(())).is_err());
}

#[test]
fn membership_and_worker_width_never_multiply_native_authority() {
    let base = command("sentiment", &["--max-documents", "1", "--max-heads", "4"]);
    let (_, before, cap) = base.validate().unwrap();
    for flags in [vec!["--max-documents", "4", "--max-heads", "16"],
        vec!["--max-documents", "4", "--max-heads", "16", "--compute-threads", "4"]] {
        let c = command("sentiment", &flags); let (_, limits, after) = c.validate().unwrap();
        assert_eq!(after.work, cap.work);
        assert_eq!(c.host.work_ceiling(), base.host.work_ceiling());
        assert!(limits.kv_bytes > before.kv_bytes);
        assert_eq!(limits.kv_bytes, Int8MemoryRequirement::for_cohort(&[c.host.context_tokens; 16]).unwrap().kv_bytes);
        assert_eq!(c.host.budget(limits).max_kv_bytes, limits.kv_bytes);
    }
}

#[test]
fn invalid_bounds_and_unsupported_encoding_scope_refuse_before_private_io() {
    for task in ["classify", "sentiment", "judge"] {
        for flags in [vec!["--max-documents", "0"], vec!["--max-heads", "0"],
            vec!["--max-heads", "65"], vec!["--max-documents", "5", "--max-heads", "4"],
            vec!["--max-total-input-bytes", "0"], vec!["--max-total-output-bytes", "67108865"],
            vec!["--compute-threads", "65"], vec!["--defaults", "-"]] {
            assert!(command(task, &flags).execute(&mut NoIo, &mut NoIo).is_err(), "{task} {flags:?}");
        }
    }
    for task in ["classify", "sentiment"] {
        assert!(command(task, &["--input-encoding", "safe-bpe-v1",
            "--max-tokenizer-input-bytes", "4096"]).validate().is_err());
    }
    let compact = command("judge", &["--input-encoding", "safe-bpe-v1",
        "--max-tokenizer-input-bytes", "32768", "--max-tokenizer-output-tokens", "32768"]);
    compact.validate().unwrap();
    assert!(matches!(compact.encoding_policy().unwrap(), UntrustedEncoding::SafeBpeV1(_)));
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn complete_declared_memory_refuses_before_input_and_model_reads() {
    let c = command("sentiment", &["--compute-threads", "4"]);
    let (_, limits, _) = c.validate().unwrap(); let quote = c.requirements(limits).unwrap();
    let minimum = c.peak_bytes(limits, quote).unwrap();
    let mut short = command("sentiment", &["--compute-threads", "4"]);
    short.host.memory_mib = (minimum - 1) / MIB;
    assert_eq!(short.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Memory));
    let mut exact = command("sentiment", &["--compute-threads", "4"]);
    exact.host.memory_mib = minimum.div_ceil(MIB);
    exact.validate().unwrap();
    assert_eq!(quote.heads, c.max_heads);
    assert!(quote.team_workspace_bytes > 0);
    assert!(quote.input_bytes > limits.preparation_bytes);
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_profile_refuses_valid_finite_cohorts_before_io() {
    for task in ["classify", "sentiment", "judge"] {
        assert_eq!(command(task, &[]).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Unavailable));
    }
}
