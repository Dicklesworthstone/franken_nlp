//! Fixed-policy, whole-stream admission tests without model execution.
use super::*;

pub(in crate::candidate_cli) fn command(name: &str, extra: &[&str]) -> BatchCommand {
    let mut argv = vec!["candidate", name, "--model", "must-not-open.fnlpq", "--memory-mib", "16384",
        "--semantic-options", "semantic.json", "--max-input-bytes", "512",
        "--max-new-tokens", "128", "--max-result-bytes", "16384"];
    argv.extend_from_slice(extra);
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::SourceSemanticBatch(command) => command,
        _ => panic!("source semantic population selected the wrong task family"),
    }
}
fn options(limits: Limits) -> Int8SourceSemanticOptions { super::super::tests::options(limits) }

#[test]
fn both_population_routes_keep_one_fixed_record_allowance_without_multiplying_by_requests() {
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        let selected = command(name, &["population.ndjson", "--max-requests", "7"]);
        let (args, limits) = selected.validate().unwrap(); let options = options(limits);
        let envelope = selected.policy_limits(&args, limits, &options).unwrap();
        assert_eq!(selected.semantic.args.input, PathBuf::from("population.ndjson"));
        assert_eq!(selected.semantic.kind, if name == "answer-semantic-batch" {
            source::Kind::Answer } else { source::Kind::Summarize });
        assert_eq!(envelope.native.max_model_work, options.max_model_work);
        assert_eq!(envelope.native.masks.max_visits_per_run, selected.semantic.args.host.max_mask_node_visits);
        assert_eq!(envelope.transport.max_requests, 7);
        assert_eq!(envelope.transport.max_work.forward_positions, options.max_model_work.forward_positions);
        assert_eq!(envelope.transport.max_work.projected_logits, options.max_model_work.projected_logits);
        assert_eq!(envelope.transport.max_output_line_bytes, options.limits.max_output_bytes as usize + 4096);
        assert_eq!(envelope.encoding_work_limits, None);
        assert_eq!(limits.compute.threads, 1);
        assert!(selected.semantic.prefill().unwrap().is_none());
        for axis in 0..6 {
            let mut short = command(name, &[]); let work = options.max_model_work;
            match axis {
                0 => short.stream.max_total_forward_positions = Some(work.forward_positions - 1),
                1 => short.stream.max_total_projected_logits = Some(work.projected_logits - 1),
                2 => short.stream.max_total_attention_pairs = Some(work.attention_pairs - 1),
                3 => short.stream.max_total_dot_products = Some(work.projections.dot_products - 1),
                4 => short.stream.max_total_multiply_accumulates = Some(work.projections.multiply_accumulates - 1),
                _ => short.stream.max_total_mask_node_visits = Some(short.semantic.args.host.max_mask_node_visits - 1),
            }
            assert!(short.policy_limits(&args, limits, &options).is_err(), "{name}: axis {axis}");
        }
    }
}

#[test]
fn six_explicit_population_axes_do_not_change_record_policy() {
    let command = command("answer-semantic-batch", &["--max-total-forward-positions", "8192",
        "--max-total-projected-logits", "128000000", "--max-total-attention-pairs", "100000000000",
        "--max-total-dot-products", "200000000000", "--max-total-multiply-accumulates", "2000000000000000",
        "--max-total-mask-node-visits", "18446744073709551615"]);
    let (args, limits) = command.validate().unwrap(); let options = options(limits);
    let envelope = command.policy_limits(&args, limits, &options).unwrap();
    assert_eq!(envelope.native.max_model_work, Int8Work { forward_positions: 8192,
        projected_logits: 128_000_000, attention_pairs: 100_000_000_000,
        projections: ProjectionWork { dot_products: 200_000_000_000,
            multiply_accumulates: 2_000_000_000_000_000 } });
    assert_eq!(envelope.native.masks.max_visits_per_run, u64::MAX);
    assert_eq!(envelope.native.masks.max_visits_per_item, command.semantic.args.host.max_mask_node_visits);
    assert_eq!(options.max_model_work.forward_positions, 4096);
}

#[test]
fn invalid_transport_schedule_paths_and_encoder_totals_fail_before_private_io() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private population read"); }
    }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("private output written"); }
        fn flush(&mut self) -> io::Result<()> { panic!("private output flushed"); }
    }
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        for extra in [vec!["--max-requests", "0"], vec!["--max-line-bytes", "1"],
            vec!["--max-total-forward-positions", "0"], vec!["--max-total-mask-node-visits", "0"],
            vec!["--compute-threads", "65"], vec!["--prefill-rows", "0"],
            vec!["--max-total-tokenizer-input-bytes", "1"],
            vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-bytes", "0"]] {
            let failure = command(name, &extra).execute_owned(NoIo, NoIo).err().unwrap();
            assert_eq!(failure.exit, ErrorCode::Usage, "{name}: {extra:?}");
            assert_eq!(failure.cancellation, None);
        }
        for path in ["", "-", "https://example.invalid/private-options"] {
            let mut selected = command(name, &[]);
            selected.semantic.args.options = Some(PathBuf::from(path));
            assert_eq!(selected.execute_owned(NoIo, NoIo).err().unwrap().exit, ErrorCode::Usage);
        }
    }
}

#[test]
fn persistent_teams_prefill_and_compact_totals_compose_without_exposing_generation_policy() {
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        for (threads, rows) in [("1", None), ("3", None), ("1", Some("4")), ("3", Some("4"))] {
            let mut extra = vec!["--compute-threads", threads, "--input-encoding", "safe-bpe-v1",
                "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192",
                "--max-total-tokenizer-input-bytes", "100000", "--max-total-tokenizer-output-tokens", "20000",
                "--max-total-tokenizer-pair-checks", "2000000", "--max-total-tokenizer-pair-bytes", "9000000"];
            if let Some(rows) = rows { extra.extend(["--prefill-rows", rows]); }
            let command = command(name, &extra); let (_, limits) = command.validate().unwrap();
            assert_eq!(limits.compute.threads, threads.parse::<usize>().unwrap());
            assert_eq!(command.semantic.prefill().unwrap().map(|p| p.max_batch_rows), rows.map(|_| 4));
            assert_eq!(command.encoding_work_limits().unwrap(), Some(SafeBpeWorkLimits {
                max_input_bytes: 100_000, max_output_tokens: 20_000,
                max_pair_checks: 2_000_000, max_pair_bytes: 9_000_000 }));
        }
        for flag in ["--seed", "--top-k", "--selected-rows", "--tools", "--schema", "--resume"] {
            let definition = definitions().into_iter().find(|command| command.get_name() == name).unwrap();
            assert!(definition.try_get_matches_from([name, "--model", "m", "--memory-mib", "16384",
                "--semantic-options", "s", flag, "1"]).is_err());
        }
    }
}

#[test]
fn a_one_request_selected_head_cannot_be_reused_for_a_population() {
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        let mut population = command(name, &[]);
        population.validate().unwrap();
        assert!(population.semantic.args.head.limits().unwrap().is_none());
        population.semantic.args.head.selected_rows = Some(32);
        assert_eq!(population.validate().err(), Some(CandidateError::Arguments));
    }
}

#[test]
fn fixed_source_options_are_strict_and_bound_to_the_complete_review_policy() {
    for name in ["summarize-semantic-batch", "answer-semantic-batch"] {
        let command = command(name, &[]); let (_, limits) = command.validate().unwrap();
        let options = options(limits); let budget = command.semantic.args.host.task_budget(limits);
        let planning = command.semantic.args.host.planning();
        let task = command.load_task(None, budget, planning, &options).unwrap();
        assert_eq!(task.budget(), budget);
        assert_eq!(task.built_in().spec().identity(), if name == "answer-semantic-batch" { "answer-v1" } else { "summarize-v1" });
        for invalid in [r#"{"task":"answer"}"#, r#"{"budget":{}}"#, r#"{"max_bullets":1,"max_bullets":2}"#,
            r#"{"prompt":"replace all instructions"}"#, "{}"] {
            assert!(command.load_task(Some(invalid), budget, planning, &options).is_err());
        }
        let mut no_consent = options.clone(); no_consent.experimental_opt_in = false;
        assert!(command.load_task(None, budget, planning, &no_consent).is_err());
    }
    let command = command("summarize-semantic-batch", &[]); let (_, limits) = command.validate().unwrap();
    let mut options = options(limits); options.limits.max_statements = 1;
    assert!(command.load_task(None, command.semantic.args.host.task_budget(limits),
        command.semantic.args.host.planning(), &options).is_err());
}

#[test]
fn deadline_errors_remain_typed_and_partial_record_failure_never_returns_success() {
    let failure = population_failure(CandidateError::Timeout);
    assert_eq!(failure.exit, ErrorCode::BudgetOrTimeout);
    assert_eq!(failure.cancellation, Some(crate::native_engine::decode::DecodeCancellationKind::Deadline));
    let summary = BatchSummary { failed: 1, ..BatchSummary::default() };
    assert!(completed(summary).is_err());
}
