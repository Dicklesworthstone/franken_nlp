//! Whole-document policy and invocation authority are separate declarations.
use super::*;

pub(in crate::candidate_cli) fn command(extra: &[&str]) -> BatchCommand {
    let mut argv = vec!["candidate", "extract-semantic-map-batch", "--model", "must-not-open.fnlpq",
        "--memory-mib", "16384", "--schema", "schema.json", "--semantic-options", "review.json",
        "--max-input-bytes", "512", "--max-new-tokens", "128", "--max-result-bytes", "16384"];
    argv.extend_from_slice(extra);
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::SemanticObjectDocumentBatch(command) => command,
        _ => panic!("wrong complete-document population command"),
    }
}

pub(in crate::candidate_cli) fn options(command: &BatchCommand, limits: Limits) -> Int8SemanticOptions {
    let mut options = super::super::tests::review_options(&command.document, limits);
    let cap = u64::MAX / 4;
    options.max_model_work = Int8Work { forward_positions: cap, projected_logits: cap,
        attention_pairs: cap, projections: ProjectionWork { dot_products: cap, multiply_accumulates: cap } };
    options
}

#[test]
fn request_count_and_flush_transport_never_multiply_document_authority() {
    let selected = command(&["population.ndjson", "--max-requests", "7"]);
    let (args, limits) = selected.validate().unwrap();
    let options = options(&selected, limits);
    let envelope = selected.policy_limits(&args, limits, &options).unwrap();
    assert_eq!(selected.document.source.input, PathBuf::from("population.ndjson"));
    assert_eq!(envelope.native.max_model_work, options.max_model_work);
    assert_eq!(envelope.native.max_mask_node_visits, envelope.extraction.mapping.mapping.max_mask_visits);
    assert_eq!(envelope.native.max_verification, envelope.extraction.mapping.verification);
    assert_eq!(envelope.transport.max_requests, 7);
    assert_eq!(envelope.transport.max_output_line_bytes, options.limits.max_output_bytes as usize + 4096);
    assert_eq!(envelope.transport.max_work.forward_positions, options.max_model_work.forward_positions);
    assert_eq!(envelope.transport.max_work.projected_logits, options.max_model_work.projected_logits);
    assert_eq!(envelope.encoding_work_limits, None);
    for index in 0..9 {
        let mut short = command(&[]);
        match index {
            0 => short.stream.max_run_forward_positions = Some(options.max_model_work.forward_positions - 1),
            1 => short.stream.max_run_projected_logits = Some(options.max_model_work.projected_logits - 1),
            2 => short.stream.max_run_attention_pairs = Some(options.max_model_work.attention_pairs - 1),
            3 => short.stream.max_run_dot_products = Some(options.max_model_work.projections.dot_products - 1),
            4 => short.stream.max_run_multiply_accumulates = Some(options.max_model_work.projections.multiply_accumulates - 1),
            5 => short.stream.max_run_mask_node_visits = Some(envelope.native.max_mask_node_visits - 1),
            6 => short.stream.max_run_extraction_fields = Some(envelope.native.max_verification.max_fields - 1),
            7 => short.stream.max_run_extraction_evidence_spans = Some(envelope.native.max_verification.max_matches - 1),
            _ => short.stream.max_run_extraction_scan_steps = Some(envelope.native.max_verification.max_scan_steps - 1),
        }
        assert!(short.policy_limits(&args, limits, &options).is_err(), "underfunded axis {index}");
    }
}

#[test]
fn explicit_run_caps_keep_complete_document_limits_unchanged() {
    let mut selected = command(&["--max-run-mask-node-visits", "128000000000",
        "--max-run-extraction-fields", "8192", "--max-run-extraction-evidence-spans", "32768",
        "--max-run-extraction-scan-steps", "134217728"]);
    let (args, limits) = selected.validate().unwrap(); let options = options(&selected, limits);
    let doubled = options.max_model_work.forward_positions * 2;
    selected.stream.max_run_forward_positions = Some(doubled);
    selected.stream.max_run_projected_logits = Some(doubled);
    selected.stream.max_run_attention_pairs = Some(doubled);
    selected.stream.max_run_dot_products = Some(doubled);
    selected.stream.max_run_multiply_accumulates = Some(doubled);
    let envelope = selected.policy_limits(&args, limits, &options).unwrap();
    assert_eq!(envelope.native.max_model_work.forward_positions, doubled);
    assert_eq!(envelope.extraction.mapping.mapping.max_model_work, options.max_model_work);
    assert_eq!(envelope.native.max_mask_node_visits, 128_000_000_000);
    assert_eq!(envelope.extraction.mapping.mapping.max_mask_visits, 64_000_000_000);
    assert_eq!(envelope.native.max_verification.max_fields, 8192);
    assert_eq!(envelope.extraction.mapping.verification.max_fields, 4096);
}

#[test]
fn compact_input_and_all_four_physical_schedules_keep_their_declared_bounds() {
    for extra in [vec![], vec!["--prefill-rows", "4"], vec!["--compute-threads", "2"],
        vec!["--prefill-rows", "4", "--compute-threads", "2"]] {
        let mut flags = extra;
        flags.extend(["--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "65536",
            "--max-tokenizer-output-tokens", "8192", "--max-total-tokenizer-input-bytes", "100000",
            "--max-total-tokenizer-output-tokens", "20000", "--max-total-tokenizer-pair-checks", "2000000",
            "--max-total-tokenizer-pair-bytes", "9000000"]);
        let selected = command(&flags); let (args, limits) = selected.validate().unwrap();
        let prefill = selected.document.source.prefill().unwrap();
        assert_eq!(limits.compute, selected.document.source.compute.admit_prefill(prefill).unwrap());
        assert_eq!(args.compute, selected.document.source.compute);
        let envelope = selected.policy_limits(&args, limits, &options(&selected, limits)).unwrap();
        assert_eq!(envelope.encoding_work_limits, Some(SafeBpeWorkLimits {
            max_input_bytes: 100_000, max_output_tokens: 20_000,
            max_pair_checks: 2_000_000, max_pair_bytes: 9_000_000 }));
        assert!(matches!(selected.document.source.encoding_policy().unwrap(),
            UntrustedEncoding::SafeBpeV1(call) if call.max_input_bytes == 65_536));
    }
}

#[test]
fn invalid_population_geometry_refuses_before_private_io() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private stream opened"); }
    }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("output published"); }
        fn flush(&mut self) -> io::Result<()> { panic!("output flushed"); }
    }
    for extra in [vec!["--max-requests", "0"], vec!["--max-line-bytes", "1"],
        vec!["--max-run-forward-positions", "0"], vec!["--max-run-mask-node-visits", "0"],
        vec!["--max-run-extraction-scan-steps", "0"], vec!["--review-max-chunks", "0"],
        vec!["--max-chunks", "0"], vec!["--compute-threads", "65"], vec!["--prefill-rows", "0"],
        vec!["--max-total-tokenizer-input-bytes", "1"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-bytes", "0"]] {
        let failure = command(&extra).execute_owned(NoIo, NoIo).err().unwrap();
        assert_eq!(failure.exit, ErrorCode::Usage, "{extra:?}");
        assert_eq!(failure.cancellation, None);
    }
}

#[test]
fn population_definition_excludes_one_request_strategy_and_per_record_policy_overrides() {
    for extra in [vec!["--selected-rows", "32"], vec!["--seed", "1"], vec!["--retry", "1"],
        vec!["--tools", "tools.json"], vec!["--task-args", "override.json"]] {
        let mut argv = vec!["extract-semantic-map-batch", "--model", "model.fnlpq", "--memory-mib", "16384",
            "--schema", "schema.json", "--semantic-options", "review.json"];
        argv.extend(extra);
        assert!(definition().try_get_matches_from(argv).is_err());
    }
    let mut changed = command(&[]);
    changed.document.source.head.selected_rows = Some(32);
    assert!(changed.validate().is_err());
    assert!(completed(BatchSummary { failed: 1, ..BatchSummary::default() }).is_err());
}
