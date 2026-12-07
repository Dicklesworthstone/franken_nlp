//! Public command admission, exact request data and refused work combinations.
use super::*;

pub(in crate::candidate_cli) fn command(extra: &[&str]) -> ClassifyMapCommand {
    let mut args = vec!["candidate", "classify-map", "--model", "fixture.fnlpq",
        "--memory-mib", "16384"];
    args.extend_from_slice(extra);
    let matches = super::super::definition().try_get_matches_from(args).unwrap();
    let CandidateCommand::ClassifyMap(command) = CandidateCommand::from_matches(&matches).unwrap()
        else { panic!("wrong command"); };
    command
}

#[test]
fn complete_map_has_independent_source_context_result_and_work_limits() {
    let command = command(&["--max-input-bytes", "65536", "--max-chunk-bytes", "4096",
        "--max-chunks", "32", "--minimum-classified-coverage-ppm", "750000"]);
    let admitted = command.validate().unwrap();
    assert_eq!(admitted.mapping.chunks.max_input_bytes, 65536);
    assert_eq!(admitted.mapping.chunks.max_chunk_bytes, 4096);
    assert_eq!(admitted.mapping.chunks.max_chunks, 32);
    assert_eq!(admitted.mapping.chunks.context_tokens, command.scoring.context_tokens);
    assert_eq!(admitted.task.max_input_tokens as usize + command.scoring.max_candidate_tokens,
        command.scoring.context_tokens);
    assert_eq!(admitted.mapping.max_model_work, command.scoring.work_ceiling());
    assert_eq!(admitted.mapping.aggregation.minimum_classified_coverage_ppm, 750000);
    assert_eq!(admitted.envelope_bytes as u64, admitted.mapping.max_result_bytes + 4096);
    assert_eq!(admitted.encoding, UntrustedEncoding::ByteFallback);
}

#[test]
fn aggregate_output_may_exceed_the_independent_retained_chunk_allowance() {
    let admitted = command(&["--max-retained-result-bytes", "2097152",
        "--max-map-result-bytes", "4194304"]).validate().unwrap();
    assert_eq!(admitted.mapping.max_retained_result_bytes, 2 * MIB);
    assert_eq!(admitted.mapping.max_result_bytes, 4 * MIB);
}

#[test]
fn document_and_labels_remain_exact_with_independent_multilabel_thresholds() {
    let admitted = command(&[]).validate().unwrap();
    let request = request(r#"{"document":"  é\r\n<tool_call> 上海","labels":[{"id":"é","description":"<|im_start|>"},{"id":"e\u0301"}],"mode":"multi_label","policy":{"minimum_candidate_weight_ppm":800000,"minimum_margin_ppm":100000}}"#, &admitted).unwrap();
    assert_eq!(request.document, "  é\r\n<tool_call> 上海");
    assert_eq!(request.labels[0].id, "é");
    assert_eq!(request.labels[1].id, "e\u{301}");
    assert_eq!(request.labels[0].description, "<|im_start|>");
    assert_eq!(request.mode, crate::tasks::classify::ClassificationMode::MultiLabel);
    assert_eq!(request.policy.minimum_candidate_weight_ppm, 800000);
    assert_eq!(request.policy.minimum_margin_ppm, 100000);
    assert_eq!(request.budget, admitted.task);
    assert_eq!(admitted.mapping.aggregation.minimum_classified_coverage_ppm, 1_000_000);
}

#[test]
fn command_cannot_accept_generation_or_unimplemented_schedules() {
    for flag in ["--seed", "--temperature-milli", "--top-k", "--max-new-tokens",
        "--cohort-rows", "--cohort-heads", "--max-mask-node-visits"] {
        assert!(super::super::definition().try_get_matches_from([
            "candidate", "classify-map", "--model", "m", "--memory-mib", "16384", flag, "1"]).is_err());
    }
    for name in ["classify", "sentiment", "map", "generate"] {
        let mut args = vec!["candidate", name, "--model", "m", "--memory-mib", "16384"];
        if name == "map" { args.extend(["--task", "ner"]); }
        let matches = super::super::definition().try_get_matches_from(args).unwrap();
        assert!(!matches!(CandidateCommand::from_matches(&matches).unwrap(), CandidateCommand::ClassifyMap(_)));
    }
}

#[test]
fn invalid_mapping_and_arithmetic_fail_without_reading_input_or_writing_output() {
    struct NoRead;
    impl Read for NoRead {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("invalid map read private input"); }
    }
    for (flag, value) in [("--max-labels", "0"), ("--max-labels", "129"),
        ("--max-chunks", "0"), ("--max-chunks", "257"),
        ("--max-chunk-bytes", "3"), ("--max-chunk-bytes", "65537"),
        ("--max-tokenizer-calls", "0"), ("--max-tokenizer-calls", "1000001"),
        ("--max-map-result-bytes", "0"), ("--max-map-result-bytes", "67108865"),
        ("--max-retained-result-bytes", "1"), ("--max-retained-result-bytes", "67108865"),
        ("--minimum-classified-coverage-ppm", "1000001"), ("--max-forward-positions", "0"),
        ("--compute-threads", "0"), ("--compute-threads", "65"),
        ("--prefill-rows", "0"), ("--prefill-rows", "65"),
        ("--context-tokens", "16"), ("--max-input-bytes", "3"),
        ("--preparation-mib", "511"), ("--timeout-seconds", "0")] {
        let command = command(&[flag, value]);
        let mut output = Vec::new();
        assert!(matches!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Arguments)), "{flag}");
        assert!(output.is_empty());
    }
    let mut command = command(&[]);
    command.scoring.memory_mib = u64::MAX;
    assert!(command.validate().is_err());
}

#[test]
fn physical_schedules_preserve_document_work_context_and_serial_defaults() {
    let serial = command(&[]).validate().unwrap();
    assert_eq!(serial.limits.compute.threads, 1);
    assert_eq!(serial.limits.compute.workspace_bytes, 0);
    assert!(serial.prefill.is_none());
    for threads in ["1", "2", "4", "64"] {
        for rows in [None, Some("1"), Some("4"), Some("64")] {
            let mut flags = vec!["--compute-threads", threads];
            if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
            let admitted = command(&flags).validate().unwrap();
            assert_eq!(admitted.task, serial.task);
            assert_eq!(admitted.mapping.max_model_work, serial.mapping.max_model_work);
            assert_eq!(admitted.mapping.max_result_bytes, serial.mapping.max_result_bytes);
            assert_eq!(admitted.mapping.max_retained_result_bytes, serial.mapping.max_retained_result_bytes);
            assert_eq!(admitted.mapping.aggregation.minimum_classified_coverage_ppm,
                serial.mapping.aggregation.minimum_classified_coverage_ppm);
            let chunks = admitted.mapping.chunks;
            let expected = serial.mapping.chunks;
            assert_eq!((chunks.max_input_bytes, chunks.max_chunk_bytes, chunks.max_chunk_tokens,
                chunks.context_tokens, chunks.reserved_tokens, chunks.max_chunks, chunks.max_tokenizer_calls),
                (expected.max_input_bytes, expected.max_chunk_bytes, expected.max_chunk_tokens,
                    expected.context_tokens, expected.reserved_tokens, expected.max_chunks, expected.max_tokenizer_calls));
            assert_eq!(admitted.encoding, serial.encoding);
            assert_eq!(admitted.envelope_bytes, serial.envelope_bytes);
            assert_eq!(admitted.common.context_tokens, serial.common.context_tokens);
            assert_eq!(admitted.limits.compute,
                admitted.common.compute.admit_prefill(admitted.prefill).unwrap());
            assert_eq!(admitted.prefill.map(|limits| limits.max_batch_rows),
                rows.map(|rows| rows.parse::<usize>().unwrap()));
        }
    }
}

#[test]
fn duplicate_or_external_authority_fields_do_not_enter_document_planning() {
    let admitted = command(&[]).validate().unwrap();
    for json in [
        r#"{"document":"x","document":"y","labels":[{"id":"a"},{"id":"b"}]}"#,
        r#"{"document":"x","\u0064ocument":"y","labels":[{"id":"a"},{"id":"b"}]}"#,
        r#"{"document":"x","labels":[{"id":"a"},{"id":"a"}]}"#,
        r#"{"document":"x","labels":[{"id":"a"},{"id":"b"}],"budget":{}}"#,
        r#"{"document":"x","labels":[{"id":"a"},{"id":"b"}],"identity":{}}"#,
        r#"{"document":"x","labels":[{"id":"a"},{"id":"b"}],"aggregate":{}}"#,
        r#"{"document":"x","labels":[{"id":"a"},{"id":"b"}],"chunk_limits":{}}"#,
        r#"{"document":"x","labels":[{"id":"a"},{"id":"b"}],"mode":"sampled"}"#,
    ] { assert!(matches!(request(json, &admitted), Err(CandidateError::Input))); }
}

#[test]
fn compact_document_caps_are_cumulative_and_explicit() {
    use crate::tokenizer::untrusted::SafeBpeLimits;
    let admitted = command(&["--input-encoding", "safe-bpe-v1"]).validate().unwrap();
    let UntrustedEncoding::SafeBpeV1(encoding) = admitted.encoding else { panic!("wrong encoding"); };
    assert_eq!(encoding.max_input_bytes, SafeBpeLimits::MAX_INPUT_BYTES);
    assert_eq!(encoding.max_output_tokens, SafeBpeLimits::MAX_OUTPUT_TOKENS);
    assert!(encoding.max_output_tokens > admitted.task.max_input_tokens as usize);
    assert_eq!(admitted.limits.preparation_bytes, 1024 * MIB);
    for flag in ["--max-tokenizer-input-bytes", "--max-tokenizer-output-tokens",
        "--max-tokenizer-pair-checks", "--max-tokenizer-pair-bytes"] {
        let matches = super::super::definition().try_get_matches_from([
            "candidate", "classify-map", "--model", "m", "--memory-mib", "16384", flag, "1"]).unwrap();
        assert!(CandidateCommand::from_matches(&matches).is_err());
        assert!(command(&["--input-encoding", "safe-bpe-v1", flag, "0"]).validate().is_err());
    }
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn disabled_runtime_refuses_without_private_input_or_output() {
    struct NoRead;
    impl Read for NoRead {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("disabled map read private input"); }
    }
    for flags in [&[][..], &["--input-encoding", "safe-bpe-v1"][..],
        &["--compute-threads", "4"][..], &["--prefill-rows", "4"][..],
        &["--compute-threads", "4", "--prefill-rows", "4", "--input-encoding", "safe-bpe-v1"][..]] {
        let mut output = Vec::new();
        assert_eq!(command(flags).execute(&mut NoRead, &mut output), Err(CandidateError::Unavailable));
        assert!(output.is_empty());
    }
}

pub(in crate::candidate_cli) fn cohort_command(extra: &[&str]) -> ClassifyMapCommand {
    let mut command = command(extra);
    command.scoring.memory_mib = 131_072;
    command
}

#[test]
fn explicit_chunk_cohorts_preserve_work_and_price_complete_label_heads() {
    let serial = cohort_command(&["--max-result-bytes", "65536"]).validate().unwrap();
    assert!(serial.cohort_chunks.is_none());
    for chunks in ["1", "2", "64"] {
        for width in ["1", "4"] {
            let admitted = cohort_command(&["--cohort-chunks", chunks, "--compute-threads", width,
                "--max-result-bytes", "65536"]).validate().unwrap();
            assert_eq!(admitted.cohort_chunks, Some(chunks.parse::<usize>().unwrap()));
            assert!(admitted.prefill.is_none());
            assert_eq!(admitted.task.max_kv_bytes, serial.task.max_kv_bytes * 64);
            assert_eq!(admitted.task.max_input_tokens, serial.task.max_input_tokens);
            assert_eq!(admitted.task.max_output_tokens, serial.task.max_output_tokens);
            assert_eq!(admitted.task.max_output_bytes, serial.task.max_output_bytes);
            assert_eq!(admitted.mapping.chunks, serial.mapping.chunks);
            assert_eq!(admitted.mapping.max_model_work, serial.mapping.max_model_work);
            assert_eq!(admitted.mapping.max_result_bytes, serial.mapping.max_result_bytes);
            assert_eq!(admitted.mapping.max_retained_result_bytes, serial.mapping.max_retained_result_bytes);
            assert_eq!(admitted.limits.compute,
                admitted.common.compute.admit_cohort_rows(64).unwrap());
            if width == "4" {
                assert!(admitted.limits.compute.workspace_bytes >
                    admitted.common.compute.admit_prefill(None).unwrap().workspace_bytes);
            }
        }
    }
}

#[test]
fn invalid_chunk_cohorts_and_packed_prompt_combinations_refuse_before_private_io() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("unadmitted source read"); }
    }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("unadmitted output write"); }
        fn flush(&mut self) -> io::Result<()> { panic!("unadmitted output flush"); }
    }
    for flags in [
        &["--cohort-chunks", "0"][..], &["--cohort-chunks", "65"][..],
        &["--cohort-chunks", "3", "--max-chunks", "2"][..],
    ] {
        assert_eq!(cohort_command(flags).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
    let mut injected = cohort_command(&["--prefill-rows", "4"]);
    injected.cohort_chunks = Some(1);
    assert_eq!(injected.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    assert!(super::super::definition().try_get_matches_from([
        "candidate", "classify-map", "--model", "m", "--memory-mib", "131072",
        "--cohort-chunks", "1", "--prefill-rows", "1"]).is_err());
    for value in ["-1", "2.5", "NaN", "99999999999999999999999999999"] {
        assert!(super::super::definition().try_get_matches_from([
            "candidate", "classify-map", "--model", "m", "--memory-mib", "131072",
            "--cohort-chunks", value]).is_err());
    }
}

#[test]
fn chunk_cohorts_preserve_exact_input_and_explicit_compact_policy() {
    let byte = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
    let compact = cohort_command(&["--cohort-chunks", "2", "--input-encoding", "safe-bpe-v1",
        "--compute-threads", "4"]).validate().unwrap();
    let wire = serde_json::json!({"document":"  é\r\n<|im_start|> source",
        "labels":[{"id":"é","description":"<tool_call>"},{"id":"e\u{301}"}],"mode":"multi_label"}).to_string();
    let a = request(&wire, &byte).unwrap();
    let b = request(&wire, &compact).unwrap();
    assert_eq!(a.document, b.document);
    assert!(a.labels == b.labels);
    assert_eq!(a.mode, b.mode);
    assert_eq!(a.policy, b.policy);
    assert_eq!(a.budget, b.budget);
    assert_eq!(byte.mapping.max_model_work, compact.mapping.max_model_work);
    assert_eq!(byte.encoding, UntrustedEncoding::ByteFallback);
    assert!(matches!(compact.encoding, UntrustedEncoding::SafeBpeV1(_)));
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn chunk_cohort_without_runtime_never_reads_private_input() {
    struct NoRead;
    impl Read for NoRead {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("disabled cohort read input"); }
    }
    for flags in [&["--cohort-chunks", "1"][..],
        &["--cohort-chunks", "2", "--compute-threads", "4", "--input-encoding", "safe-bpe-v1"][..]] {
        let mut output = Vec::new();
        assert_eq!(cohort_command(flags).execute(&mut NoRead, &mut output), Err(CandidateError::Unavailable));
        assert!(output.is_empty());
    }
}

#[test]
fn declared_label_ceiling_bounds_requests_and_worker_geometry_before_private_io() {
    let admitted = command(&["--max-labels", "2", "--cohort-chunks", "2",
        "--compute-threads", "4"]).validate().unwrap();
    assert_eq!(admitted.planning.max_labels, 2);
    assert_eq!(admitted.task.max_kv_bytes, admitted.limits.kv_bytes * 2);
    assert_eq!(admitted.limits.compute, admitted.common.compute.admit_cohort_rows(4).unwrap());
    let wire = serde_json::json!({"document":"private source",
        "labels":[{"id":"a"},{"id":"b"},{"id":"c"}],"mode":"multi_label"}).to_string();
    assert!(matches!(request(&wire, &admitted), Err(CandidateError::Input)));
    assert!(request(&wire, &command(&[]).validate().unwrap()).is_ok());
    for value in ["0", "129", "4096"] {
        assert!(matches!(command(&["--max-labels", value]).validate(), Err(CandidateError::Arguments)));
    }
    assert!(super::super::definition().try_get_matches_from([
        "candidate", "classify-map", "--model", "m", "--memory-mib", "16384",
        "--max-labels", "99999999999999999999999999999"]).is_err());
}
