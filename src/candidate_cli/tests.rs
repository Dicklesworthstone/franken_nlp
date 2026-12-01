//! Model-free command/IO regressions; none simulates a successful native run.
use super::*;

#[test]
fn candidate_failures_use_frozen_process_categories_without_private_payloads() {
    for (error, expected) in [
        (CandidateError::Arguments, ErrorCode::Usage),
        (CandidateError::Input, ErrorCode::InputDecodeOrParse),
        (CandidateError::Memory, ErrorCode::AdmissionOrResourceLimit),
        (CandidateError::Model, ErrorCode::ArtifactIntegrityOrFormatOrVersion),
        (CandidateError::Identity, ErrorCode::ArtifactIntegrityOrFormatOrVersion),
        (CandidateError::Timeout, ErrorCode::BudgetOrTimeout),
        (CandidateError::Execution, ErrorCode::Generic),
        (CandidateError::Output, ErrorCode::Generic),
        (CandidateError::classified(ErrorCode::ModelNotFound), ErrorCode::ModelNotFound),
        (CandidateError::classified(ErrorCode::SchemaOrRecipeCompile), ErrorCode::SchemaOrRecipeCompile),
        (CandidateError::classified(ErrorCode::StructuredTaskNoResult), ErrorCode::StructuredTaskNoResult),
    ] {
        assert_eq!(error.code(), expected);
        assert_eq!(error.exit_code(), expected.as_process_exit());
        let mut diagnostic = Vec::new(); error.write_diagnostic(&mut diagnostic).unwrap();
        let diagnostic = String::from_utf8(diagnostic).unwrap();
        assert!(diagnostic.starts_with("fnlp candidate: "));
        assert!(diagnostic.contains(&format!("exit_code={}", expected.as_u8())));
        assert_eq!(diagnostic.lines().count(), 1);
    }
}

#[test]
fn an_invalid_success_category_cannot_turn_a_failure_into_exit_zero() {
    for error in [CandidateError::classified(ErrorCode::Ok),
        CandidateError::Classified { code: ErrorCode::Ok, cancellation: None },
        CandidateError::Classified { code: ErrorCode::Ok, cancellation: Some(DecodeCancellationKind::User) }] {
        assert_eq!(error.code(), ErrorCode::Generic);
        assert_ne!(error.exit_code(), ExitCode::SUCCESS);
        for failure in [stream::Failure::from(error), semantic::population_failure(error),
            source_semantic::corpus::population_failure(error)] {
            assert_eq!(failure.exit, ErrorCode::Generic);
            assert_eq!(failure.cancellation, error.cancellation());
        }
        assert_eq!(jobs::Failure::from(error).exit, ErrorCode::Generic);
        #[cfg(feature = "asupersync-runtime")]
        for failure in [runtime::summary_corpus::setup_failure(error), runtime::question_corpus::setup_failure(error)] {
            assert_eq!(failure.exit, ErrorCode::Generic);
            assert_eq!(failure.cancellation, error.cancellation());
        }
    }
}

#[test]
fn every_typed_terminal_cause_survives_diagnostics_stream_adaptation_and_publication() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = CandidateError::cancelled(cause);
        let expected = match cause {
            Timeout | Deadline | PollQuota | CostBudget => ErrorCode::BudgetOrTimeout,
            User | ParentCancelled | Shutdown => ErrorCode::Cancelled,
            ResourceUnavailable => ErrorCode::AdmissionOrResourceLimit,
            FailFast | LinkedExit | RaceLost => ErrorCode::Generic,
        };
        assert_eq!(error.code(), expected);
        assert_eq!(error.cancellation(), Some(cause));
        let mut diagnostic = Vec::new(); error.write_diagnostic(&mut diagnostic).unwrap();
        let diagnostic = String::from_utf8(diagnostic).unwrap();
        assert!(diagnostic.contains(&format!("cancellation={}", CandidateError::boundary_kind(cause).as_str())));
        assert_eq!(diagnostic.contains("crashpack_required=true"), cause == RaceLost);
        let streamed = stream::Failure::from(error);
        assert_eq!(streamed.exit, expected);
        assert_eq!(streamed.cancellation, Some(cause));
        for failure in [semantic::population_failure(error), source_semantic::corpus::population_failure(error)] {
            assert_eq!(failure.exit, expected);
            assert_eq!(failure.cancellation, Some(cause));
        }
        let retained = jobs::Failure::from(error);
        assert_eq!(retained.exit, expected);
        assert_eq!(retained.code, CandidateError::boundary_kind(cause).as_str());
        let mut output = Vec::new();
        assert_eq!(publish_checked(&"private-result", 128, &mut output, &|| Err(error)), Err(error));
        assert!(output.is_empty());
    }
    assert_eq!(stream::Failure::from(CandidateError::Timeout).cancellation, Some(Deadline));
}

#[test]
fn classified_cancellation_diagnostic_delivery_failures_are_still_errors() {
    struct Refuses;
    impl Write for Refuses {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { Err(io::Error::other("private-destination")) }
        fn flush(&mut self) -> io::Result<()> { Ok(()) }
    }
    assert!(CandidateError::cancelled(DecodeCancellationKind::User).write_diagnostic(&mut Refuses).is_err());
}
use std::io::Cursor;

pub(super) fn args(extra: &[&str]) -> CandidateArgs {
    let mut argv = vec!["candidate", "generate", "--model", "local-candidate.fnlpq", "--memory-mib", "8192"];
    argv.extend_from_slice(extra);
    let matches = definition().try_get_matches_from(argv).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::Text { args, .. } => args,
        _ => panic!("generation selected a source command"),
    }
}

#[test]
fn both_commands_require_an_explicit_model_and_memory_authority() {
    for task in ["generate", "chat"] {
        assert!(definition().try_get_matches_from(["candidate", task]).is_err());
        assert!(definition().try_get_matches_from(["candidate", task, "--model", "m"]).is_err());
        assert!(definition().try_get_matches_from(["candidate", task, "--memory-mib", "8192"]).is_err());
        let matches = definition().try_get_matches_from([
            "candidate", task, "--model", "m", "--memory-mib", "8192", "input.txt"]).unwrap();
        let CandidateCommand::Text { task: selected, .. } = CandidateCommand::from_matches(&matches).unwrap()
            else { panic!("wrong task family") };
        assert_eq!(selected, if task == "chat" { Task::Chat } else { Task::Generate });
    }
}

#[test]
fn help_does_not_advertise_certified_or_automatic_acquisition() {
    let help = definition().render_long_help().to_string();
    assert!(help.contains("not release activation"));
    assert!(help.contains("asupersync-runtime") || help.contains("current-candidate"));
    assert!(definition().try_get_matches_from(["candidate", "pull"]).is_err());
}

#[test]
fn sampling_requires_a_seed_and_does_not_silently_change_greedy_mode() {
    for flag in ["--temperature-milli", "--top-k", "--top-p-ppm"] {
        assert!(definition().try_get_matches_from([
            "candidate", "generate", "--model", "m", "--memory-mib", "8192", flag, "1"]).is_err());
    }
    assert!(matches!(args(&[]).options(166_101).unwrap().sampling, GenerationSampling::Greedy));
    let seed = "01".repeat(32);
    let args = args(&["--seed", &seed, "--top-k", "10", "--top-p-ppm", "900000"]);
    args.validate().unwrap();
    match args.options(166_101).unwrap().sampling {
        GenerationSampling::Seeded { effective_seed, top_k, top_p_ppm, .. } => {
            assert_eq!(effective_seed, [1; 32]); assert_eq!(top_k, Some(10)); assert_eq!(top_p_ppm, 900_000);
        }
        _ => panic!("seeded request became greedy"),
    }
}

#[test]
fn nanbeige_preset_and_explicit_flags_build_the_same_native_options() {
    let preset = args(&["--sample", "--preset", "nanbeige", "--seed", "42"]).options(166_101).unwrap();
    let seed = crate::native_engine::sampler::Seed256::from_u64(42).to_lower_hex();
    let explicit = args(&["--seed", &seed, "--temperature-milli", "600", "--top-k", "20",
        "--top-p-ppm", "950000"]).options(166_101).unwrap();
    assert!(preset == explicit);

    for flags in [vec!["--preset", "nanbeige"], vec!["--sample"],
        vec!["--seed", "42", "--preset", "nanbeige", "--top-k", "4"],
        vec!["--seed", "42", "--preset", "other"]] {
        let mut argv = vec!["candidate", "generate", "--model", "m", "--memory-mib", "8192"];
        argv.extend(flags);
        assert!(definition().try_get_matches_from(argv).is_err());
    }
}

#[test]
fn seed_parser_rejects_noncanonical_and_multibyte_input_without_slicing_panics() {
    assert_eq!(parse_seed(&"ab".repeat(32)).unwrap(), [0xab; 32]);
    for value in [0, 42, u64::MAX] {
        let seed = crate::native_engine::sampler::Seed256::from_u64(value);
        assert_eq!(parse_seed(&value.to_string()).unwrap(), *seed.as_bytes());
        assert_eq!(parse_seed(&seed.to_lower_hex()).unwrap(), *seed.as_bytes());
    }
    for bad in ["18446744073709551616".to_owned(), "a".repeat(63), "a".repeat(65), "AB".repeat(32), "é".repeat(32), "g".repeat(64)] {
        assert_eq!(parse_seed(&bad), Err(CandidateError::Arguments));
    }
}

#[test]
fn zero_excessive_and_overflowing_limits_fail_before_io() {
    for (flag, value) in [("--max-input-bytes", "0"), ("--max-input-bytes", "1048577"),
        ("--max-output-bytes", "0"), ("--max-output-bytes", "1048577"),
        ("--max-new-tokens", "0"), ("--max-new-tokens", "1025"),
        ("--context-tokens", "1"), ("--timeout-seconds", "0"),
        ("--timeout-seconds", "86401"), ("--max-checkpoints", "1"),
        ("--max-weight-mib", "18446744073709551615"), ("--preparation-mib", "1")] {
        assert!(args(&[flag, value]).validate().is_err(), "{flag}");
    }
}

#[test]
fn prompt_ceiling_reserves_space_for_every_possible_generation_step() {
    let args = args(&[]); let limits = args.validate().unwrap();
    assert_eq!(limits.max_prompt_tokens + args.max_new_tokens - 1, args.context_tokens);
    assert_eq!(limits.kv_bytes, Int8MemoryRequirement::for_context(args.context_tokens).unwrap().kv_bytes);
    assert!(limits.result_bytes > args.max_output_bytes);
}

#[test]
fn text_encoding_is_explicit_and_shared_arguments_do_not_enable_unwired_routes() {
    use crate::tokenizer::untrusted::UntrustedEncoding;
    for task in ["generate", "chat"] {
        let matches = definition().try_get_matches_from(["candidate", task, "--model", "m",
            "--memory-mib", "8192", "--input-encoding", "safe-bpe-v1",
            "--max-tokenizer-pair-checks", "1234", "--max-tokenizer-pair-bytes", "10000"]).unwrap();
        let CandidateCommand::Text { args, .. } = CandidateCommand::from_matches(&matches).unwrap()
            else { panic!("wrong task") };
        let limits = args.validate().unwrap();
        let UntrustedEncoding::SafeBpeV1(policy) = args.input_encoding_policy(limits).unwrap()
            else { panic!("compact policy discarded") };
        assert_eq!(policy.max_input_bytes, args.max_input_bytes);
        assert_eq!(policy.max_output_tokens, limits.max_prompt_tokens);
        assert_eq!((policy.max_pair_checks, policy.max_pair_bytes), (1234, 10000));
        for flag in ["--max-tokenizer-pair-checks", "--max-tokenizer-pair-bytes"] {
            let matches = definition().try_get_matches_from(["candidate", task, "--model", "m",
                "--memory-mib", "8192", flag, "10"]).unwrap();
            assert!(CandidateCommand::from_matches(&matches).is_err());
        }
    }
    // Sharing CandidateArgs must not make a retained job silently accept an
    // encoding whose recipe/admission identity it has not implemented.
    for operation in ["start", "resume"] {
        for task in ["generate", "chat"] {
            let mut argv = vec!["candidate", "text-job", operation, "--task", task,
                "--model", "m", "--memory-mib", "8192", "--store-results",
                "--job-dir", "protected-job", "--job-id", "0123456789abcdef0123456789abcdef",
                "--key-file", "job.key", "--limits", "limits.json"];
            assert!(definition().try_get_matches_from(&argv).is_ok());
            argv.extend(["--input-encoding", "safe-bpe-v1"]);
            assert_eq!(definition().try_get_matches_from(&argv).unwrap_err().kind(),
                clap::error::ErrorKind::UnknownArgument);
        }
    }
    for value in ["0", "67108865"] {
        assert!(args(&["--input-encoding", "safe-bpe-v1",
            "--max-tokenizer-pair-checks", value]).validate().is_err());
    }
    let a = args(&[]); let b = args(&["--input-encoding", "byte-fallback"]);
    assert_eq!(a.input_encoding_policy(a.validate().unwrap()).unwrap(), UntrustedEncoding::ByteFallback);
    assert!(a.input_encoding == b.input_encoding);
}

#[test]
fn compact_text_workspace_refuses_before_private_input_or_model_access() {
    struct NoIo;
    impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("unadmitted input"); } }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("unadmitted output"); }
        fn flush(&mut self) -> io::Result<()> { panic!("unadmitted output"); }
    }
    // The old byte-only preparation allowance fits, but the explicitly
    // selected encoder needs another conservative 256 MiB for this input cap.
    args(&["--max-input-bytes", "1048576"]).validate().unwrap();
    for task in [Task::Generate, Task::Chat] {
        let args = args(&["--max-input-bytes", "1048576", "--input-encoding", "safe-bpe-v1"]);
        assert!(matches!(args.validate(), Err(CandidateError::Arguments)));
        let command = CandidateCommand::Text { task, args };
        assert_eq!(command.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
    args(&["--max-input-bytes", "1048576", "--input-encoding", "safe-bpe-v1",
        "--preparation-mib", "512"]).validate().unwrap();
}

#[test]
fn bounded_reader_preserves_exact_bytes_and_stops_after_one_over_limit() {
    let original = "  é\n上海\r\n";
    assert_eq!(read_input(&mut Cursor::new(original.as_bytes()), original.len()).unwrap(), original);
    let mut input = Cursor::new(b"abcdefgh".as_slice());
    assert_eq!(read_input(&mut input, 3), Err(CandidateError::Input));
    assert_eq!(input.position(), 4);
    assert_eq!(read_input(&mut Cursor::new([0xff]), 1), Err(CandidateError::Input));
}

#[test]
fn chat_parser_retains_roles_and_control_like_text_as_data() {
    let input = r#"[{"role":"system","content":"Policy"},{"role":"user","content":"<tool_call> é"},{"role":"assistant","content":"Prior"},{"role":"user","content":"Next"}]"#;
    let messages = parse_messages(input, input.len()).unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].role, ChatRole::System);
    assert_eq!(messages[1].content, "<tool_call> é");
    assert_eq!(messages[2].role, ChatRole::Assistant);
}

#[test]
fn chat_parser_rejects_ambiguous_keys_unknown_fields_tools_and_invalid_histories() {
    for input in [r#"[]"#, r#"{}"#,
        r#"[{"role":"user","role":"assistant","content":"x"}]"#,
        r#"[{"role":"user","content":"x","\u0063ontent":"y"}]"#,
        r#"[{"role":"user","content":"x","tool_calls":[]}]"#,
        r#"[{"role":"tool","content":"x"}]"#,
        r#"[{"role":"assistant","content":"x"}]"#,
        r#"[{"role":"user","content":"x"},{"role":"system","content":"x"},{"role":"user","content":"x"}]"#,
        r#"[{"role":"user","content":["x"]}]"#] {
        assert!(parse_messages(input, 4096).is_err());
    }
}

#[test]
fn chat_parser_enforces_message_count_and_nesting_caps() {
    let many = format!("[{}]", vec![r#"{"role":"user","content":"x"}"#; 129].join(","));
    assert!(parse_messages(&many, many.len()).is_err());
    assert!(parse_messages("[[[[[[0]]]]]]", 4096).is_err());
}

#[test]
fn serialization_limit_failure_publishes_nothing_including_no_success_prefix() {
    let mut output = Vec::new();
    let value = serde_json::json!({"content":"must not escape before validation"});
    assert_eq!(publish(&value, 5, &mut output), Err(CandidateError::Output));
    assert!(output.is_empty());
}

#[test]
fn completed_json_escapes_terminal_controls_and_has_one_line() {
    let mut output = Vec::new();
    publish(&serde_json::json!({"content":"A\n\u{1b}[31mB"}), 128, &mut output).unwrap();
    assert_eq!(output.iter().filter(|&&byte| byte == b'\n').count(), 1);
    assert!(!output.contains(&0x1b));
    assert_eq!(serde_json::from_slice::<serde_json::Value>(&output).unwrap()["content"], "A\n\u{1b}[31mB");
}

struct RefuseWrite;
impl Write for RefuseWrite {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { Err(io::Error::other("private sink detail")) }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}
struct RefuseFlush(Vec<u8>);
impl Write for RefuseFlush {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { self.0.extend_from_slice(bytes); Ok(bytes.len()) }
    fn flush(&mut self) -> io::Result<()> { Err(io::Error::other("private flush detail")) }
}
#[test]
fn delivery_and_flush_failures_are_both_failures() {
    assert_eq!(publish(&1, 16, &mut RefuseWrite), Err(CandidateError::Output));
    let mut output = RefuseFlush(Vec::new());
    assert_eq!(publish(&1, 16, &mut output), Err(CandidateError::Output));
    assert_eq!(output.0, b"1\n");
}

#[test]
fn checked_publication_preserves_refusals_before_serialization_or_io() {
    struct NoSerialization;
    impl Serialize for NoSerialization {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            panic!("expired publication serialized a result")
        }
    }
    struct NoIo;
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused publication wrote output") }
        fn flush(&mut self) -> io::Result<()> { panic!("refused publication flushed output") }
    }
    for refusal in [CandidateError::Timeout, CandidateError::Execution] {
        assert_eq!(publish_checked(&NoSerialization, 128, &mut NoIo, &|| Err(refusal)), Err(refusal));
    }
}

#[test]
fn serialization_that_exhausts_the_deadline_publishes_no_bytes() {
    use std::cell::Cell;
    struct Expires<'a>(&'a Cell<bool>);
    impl Serialize for Expires<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.0.set(true);
            serializer.serialize_str("complete private output")
        }
    }
    let expired = Cell::new(false);
    let check = || if expired.get() { Err(CandidateError::Timeout) } else { Ok(()) };
    let mut output = Vec::new();
    assert_eq!(publish_checked(&Expires(&expired), 128, &mut output, &check), Err(CandidateError::Timeout));
    assert!(expired.get());
    assert!(output.is_empty());
}

#[test]
fn terminal_refusal_wins_over_serializer_and_framing_failures_without_publishing() {
    use std::cell::Cell;
    struct StoppingSerialization<'a> {
        stopped: &'a Cell<bool>,
        fail_directly: bool,
    }
    impl Serialize for StoppingSerialization<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.stopped.set(true);
            if self.fail_directly {
                return Err(serde::ser::Error::custom("private serialization detail"));
            }
            serializer.serialize_str("private")
        }
    }
    for refusal in [None, Some(CandidateError::Timeout), Some(CandidateError::Execution)] {
        // Direct serialization failure, a body exceeding the cap, and an
        // otherwise complete JSON body with no room for its NDJSON newline.
        for (fail_directly, cap) in [(true, 128), (false, 1), (false, 9)] {
            let stopped = Cell::new(false);
            let check = || if stopped.get() { refusal.map_or(Ok(()), Err) } else { Ok(()) };
            let value = StoppingSerialization { stopped: &stopped, fail_directly };
            let mut output = Vec::new();
            assert_eq!(publish_checked(&value, cap, &mut output, &check),
                Err(refusal.unwrap_or(CandidateError::Output)));
            assert!(stopped.get());
            assert!(output.is_empty());
        }
    }
}

#[test]
fn terminal_refusal_wins_over_failed_write_partial_write_and_flush() {
    use std::cell::Cell;
    #[derive(Clone, Copy)]
    enum Failure { Write, PartialWrite, Flush }
    struct StoppingOutput<'a> {
        stopped: &'a Cell<bool>,
        failure: Failure,
        bytes: Vec<u8>,
        writes: usize,
        flushed: bool,
    }
    impl Write for StoppingOutput<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            match self.failure {
                Failure::Flush => { self.bytes.extend_from_slice(bytes); Ok(bytes.len()) }
                Failure::PartialWrite if self.writes == 1 => {
                    self.bytes.push(bytes[0]);
                    Ok(1)
                }
                _ => {
                    self.stopped.set(true);
                    Err(io::Error::other("private sink detail"))
                }
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushed = true;
            self.stopped.set(true);
            Err(io::Error::other("private flush detail"))
        }
    }
    for refusal in [None, Some(CandidateError::Timeout), Some(CandidateError::Execution)] {
        for failure in [Failure::Write, Failure::PartialWrite, Failure::Flush] {
            let stopped = Cell::new(false);
            let check = || if stopped.get() { refusal.map_or(Ok(()), Err) } else { Ok(()) };
            let mut output = StoppingOutput { stopped: &stopped, failure,
                bytes: Vec::new(), writes: 0, flushed: false };
            let expected = refusal.unwrap_or(CandidateError::Output);
            assert_eq!(publish_checked(&"private", 128, &mut output, &check), Err(expected));
            assert_ne!(expected.exit_code(), ExitCode::SUCCESS);
            assert!(stopped.get());
            // No rollback or retry can undo bytes already accepted by a sink.
            // A partial/full frame therefore remains transport data only;
            // this invocation must return the original non-success result.
            match failure {
                Failure::Write => {
                    assert!(output.bytes.is_empty());
                    assert_eq!(output.writes, 1);
                    assert!(!output.flushed);
                }
                Failure::PartialWrite => {
                    assert_eq!(output.bytes, b"\"");
                    assert_eq!(output.writes, 2);
                    assert!(!output.flushed);
                }
                Failure::Flush => {
                    assert_eq!(output.bytes, b"\"private\"\n");
                    assert_eq!(output.writes, 1);
                    assert!(output.flushed);
                }
            }
        }
    }
}

#[test]
fn deadline_exhausted_during_write_or_flush_cannot_return_success() {
    use std::cell::Cell;
    struct ExpiringOutput<'a> {
        expired: &'a Cell<bool>,
        expire_on_write: bool,
        bytes: Vec<u8>,
        flushed: bool,
    }
    impl Write for ExpiringOutput<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            if self.expire_on_write { self.expired.set(true); }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushed = true;
            if !self.expire_on_write { self.expired.set(true); }
            Ok(())
        }
    }
    for expire_on_write in [true, false] {
        let expired = Cell::new(false);
        let check = || if expired.get() { Err(CandidateError::Timeout) } else { Ok(()) };
        let mut output = ExpiringOutput { expired: &expired, expire_on_write,
            bytes: Vec::new(), flushed: false };
        assert_eq!(publish_checked(&"complete", 128, &mut output, &check), Err(CandidateError::Timeout));
        // Cooperative IO cannot retract already delivered bytes. Only the
        // command's non-success completion tells the caller not to accept them.
        assert_eq!(output.bytes, b"\"complete\"\n");
        assert!(output.flushed);
        assert!(!CandidateError::Timeout.message().contains("no result published"));
    }
}

#[test]
fn checked_publication_preserves_exact_encoding_caps_and_transport_failures() {
    let value = serde_json::json!({"content":"A\n\u{1b}[31mB"});
    let mut expected = Vec::new(); publish(&value, 128, &mut expected).unwrap();
    let mut actual = Vec::new();
    publish_checked(&value, expected.len(), &mut actual, &|| Ok(())).unwrap();
    assert_eq!(actual, expected);
    let mut refused = Vec::new();
    assert_eq!(publish_checked(&value, expected.len() - 1, &mut refused, &|| Ok(())), Err(CandidateError::Output));
    assert!(refused.is_empty());
    assert_eq!(publish_checked(&value, expected.len(), &mut RefuseWrite, &|| Ok(())), Err(CandidateError::Output));
    let mut failed_flush = RefuseFlush(Vec::new());
    assert_eq!(publish_checked(&value, expected.len(), &mut failed_flush, &|| Ok(())), Err(CandidateError::Output));
    assert_eq!(failed_flush.0, expected);
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_build_never_reads_input_or_produces_output() {
    struct NoRead;
    impl Read for NoRead {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("unavailable build read private input") }
    }
    let command = CandidateCommand::Text { task: Task::Generate, args: args(&[]) };
    let mut output = Vec::new();
    assert_eq!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Unavailable));
    assert!(output.is_empty());
}
