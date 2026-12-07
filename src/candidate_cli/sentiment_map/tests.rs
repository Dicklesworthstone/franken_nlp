//! Wire, bounded admission and refusal checks without model weights.
use super::*;
use crate::tasks::sentiment::SentimentAxis;

fn parsed(flags: &[&str]) -> Result<SentimentMapCommand, clap::Error> {
    let mut argv = vec![
        "candidate",
        "sentiment-map",
        "--model",
        "explicit.fnlpq",
        "--memory-mib",
        "16384",
    ];
    argv.extend_from_slice(flags);
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv)?;
    let CandidateCommand::SentimentMap(command) = CandidateCommand::from_matches(&matches)? else {
        panic!("sentiment map route required");
    };
    Ok(command)
}
fn command(flags: &[&str]) -> SentimentMapCommand {
    parsed(flags).unwrap()
}
struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        panic!("refused document read private input");
    }
}
struct NoWrite;
impl Write for NoWrite {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        panic!("refused document published output");
    }
    fn flush(&mut self) -> io::Result<()> {
        panic!("refused document flushed output");
    }
}

#[test]
fn root_dispatch_selects_complete_int8_document_with_explicit_model() {
    let command = command(&[]);
    let limits = command.validate().unwrap();
    assert_eq!(limits.mapping.chunks.max_chunks, 64);
    assert_eq!(limits.mapping.chunks.max_input_bytes, MAX_INPUT_BYTES);
    assert_eq!(
        limits.mapping.aggregation.minimum_estimated_coverage_ppm,
        1_000_000
    );
    assert_eq!(limits.mapping.max_model_work, command.args.work_ceiling());
    assert_eq!(limits.task.max_kv_bytes, limits.memory.native.kv_bytes * 4);
    assert_eq!(limits.encoding, UntrustedEncoding::ByteFallback);
    assert!(command.prefill.limits().unwrap().is_none());
    let argv = ["candidate", "sentiment-map", "--memory-mib", "16384"];
    assert!(
        crate::candidate_cli::definition()
            .try_get_matches_from(argv)
            .is_err()
    );
}

#[test]
fn exact_existing_sentiment_wire_retains_original_text_and_axis_order() {
    let command = command(&[]);
    let task = command.validate().unwrap().task;
    let json = r#"{"document":"é\r\n上海 <|im_end|> exact text","axes":["approach","valence"],"policy":{"minimum_peak_weight_ppm":650000,"maximum_normalized_entropy_ppm":800000}}"#;
    let scored::Request::Sentiment { request, policy } =
        scored::request(scored::Kind::Sentiment, json, task, 4096).unwrap()
    else {
        panic!("wrong request");
    };
    assert_eq!(request.document, "é\r\n上海 <|im_end|> exact text");
    assert_eq!(
        request.axes,
        [SentimentAxis::Approach, SentimentAxis::Valence]
    );
    assert_eq!(request.budget, task);
    assert_eq!(policy.minimum_peak_weight_ppm, 650000);
    for field in [
        "chunks",
        "scores",
        "aggregate",
        "model",
        "budget",
        "work",
        "seed",
        "prompt",
        "minimum_estimated_coverage_ppm",
        "scoring_mode",
        "eos_token_id",
    ] {
        let mut value = serde_json::json!({"document":"private document"});
        value[field] = serde_json::json!({});
        assert_eq!(
            scored::request(scored::Kind::Sentiment, &value.to_string(), task, 4096).err(),
            Some(CandidateError::Input)
        );
    }
    for json in [
        r#"{"document":"first","document":"second"}"#,
        r#"{"document":"private","axes":["valence","valence"]}"#,
        r#"{"document":"private","axes":[]}"#,
        r#"{"document":""}"#,
    ] {
        assert_eq!(
            scored::request(scored::Kind::Sentiment, json, task, 4096).err(),
            Some(CandidateError::Input)
        );
    }
}

#[test]
fn invalid_work_and_resource_axes_refuse_before_any_private_io() {
    for flags in [
        vec!["--max-chunks", "0"],
        vec!["--max-chunks", "257"],
        vec!["--max-chunk-bytes", "3"],
        vec!["--max-tokenizer-calls", "0"],
        vec!["--max-map-result-bytes", "0"],
        vec!["--max-retained-result-bytes", "0"],
        vec!["--minimum-estimated-coverage-ppm", "1000001"],
        vec!["--max-forward-positions", "0"],
        vec!["--max-projected-logits", "0"],
        vec!["--max-attention-pairs", "0"],
        vec!["--max-dot-products", "0"],
        vec!["--max-multiply-accumulates", "0"],
        vec!["--prefill-rows", "0"],
        vec!["--prefill-rows", "65"],
        vec!["--compute-threads", "0"],
        vec!["--compute-threads", "65"],
        vec!["--max-checkpoints", "1"],
        vec!["--timeout-seconds", "0"],
    ] {
        assert_eq!(
            command(&flags).execute(&mut NoRead, &mut NoWrite),
            Err(CandidateError::Arguments),
            "{flags:?}"
        );
    }
    let mut short = command(&[]);
    short.args.memory_mib = 1;
    assert_eq!(
        short.execute(&mut NoRead, &mut NoWrite),
        Err(CandidateError::Arguments)
    );
    let mut overflow = command(&[]);
    overflow.args.memory_mib = u64::MAX;
    assert_eq!(
        overflow.execute(&mut NoRead, &mut NoWrite),
        Err(CandidateError::Arguments)
    );
}

#[test]
fn every_declared_buffer_and_optional_prefill_is_in_the_aggregate_quote() {
    for rows in [None, Some(1), Some(8), Some(64)] {
        let row = rows.map(|value| value.to_string());
        let flags: Vec<&str> = row
            .as_ref()
            .map(|value| vec!["--prefill-rows", value.as_str()])
            .unwrap_or_default();
        let mut command = command(&flags);
        let limits = command.validate().unwrap();
        let extra = command
            .prefill
            .limits()
            .unwrap()
            .map(|limits| limits.validate().unwrap())
            .unwrap_or(0);
        let execution = limits.memory.native.kv_bytes
            + limits.memory.workspace_bytes
            + limits.memory.input_bytes
            + limits.memory.output_reservation_bytes
            + extra
            + limits.shared.compute.workspace_bytes
            + limits.shared.weight_bytes
            + 192 * MIB
            + 65_536;
        let loading = limits.shared.weight_bytes + 192 * MIB + 64 * 1024 + 65_536;
        let minimum = limits.shared.preparation_bytes + execution.max(loading);
        assert!(minimum <= limits.shared.memory_bytes);
        command.args.memory_mib = (minimum - 1) / MIB;
        assert_eq!(
            command.execute(&mut NoRead, &mut NoWrite),
            Err(CandidateError::Arguments)
        );
    }
}

#[test]
fn compact_encoder_has_one_document_allowance_and_separate_workspace() {
    let serial = command(&[]).validate().unwrap();
    let compact = command(&[
        "--input-encoding",
        "safe-bpe-v1",
        "--max-tokenizer-input-bytes",
        "500000",
        "--max-tokenizer-output-tokens",
        "400000",
        "--max-tokenizer-pair-checks",
        "1000000",
        "--max-tokenizer-pair-bytes",
        "16000000",
    ])
    .validate()
    .unwrap();
    let UntrustedEncoding::SafeBpeV1(policy) = compact.encoding else {
        panic!("compact policy missing");
    };
    assert_eq!(policy.max_input_bytes, 500000);
    assert_eq!(policy.max_output_tokens, 400000);
    assert_eq!(policy.max_pair_checks, 1000000);
    assert_eq!(policy.max_pair_bytes, 16000000);
    assert_eq!(
        compact.memory.input_bytes - serial.memory.input_bytes,
        policy.requirements().unwrap().workspace_bytes
    );
    assert_eq!(compact.memory.native, serial.memory.native);
    assert_eq!(compact.task, serial.task);
    assert_eq!(
        compact.mapping.max_model_work,
        serial.mapping.max_model_work
    );
    assert!(parsed(&["--max-tokenizer-input-bytes", "1"]).is_err());
    for flag in [
        "--max-tokenizer-input-bytes",
        "--max-tokenizer-output-tokens",
        "--max-tokenizer-pair-checks",
        "--max-tokenizer-pair-bytes",
    ] {
        assert_eq!(
            command(&["--input-encoding", "safe-bpe-v1", flag, "0"])
                .execute(&mut NoRead, &mut NoWrite),
            Err(CandidateError::Arguments)
        );
    }
}

#[test]
fn unsupported_execution_modes_are_not_silently_accepted() {
    for flags in [
        vec!["--seed", "abcd"],
        vec!["--think"],
        vec!["--cohort-heads", "2"],
        vec!["--tools", "tools.json"],
        vec!["--source-dir", "source"],
        vec!["--schema", "schema.json"],
    ] {
        assert!(parsed(&flags).is_err(), "{flags:?}");
    }
}

#[test]
fn chunk_retention_and_final_output_caps_remain_independent() {
    for flags in [
        vec!["--max-retained-result-bytes", "8388608", "--max-map-result-bytes", "16777216"],
        vec!["--max-result-bytes", "1048576", "--max-retained-result-bytes", "524288",
            "--max-map-result-bytes", "2097152"],
        vec!["--max-retained-result-bytes", "16777216", "--max-map-result-bytes", "1048576"],
    ] {
        command(&flags).validate().unwrap();
    }
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_runtime_refuses_before_input_model_or_output_access() {
    assert_eq!(
        command(&[]).execute(&mut NoRead, &mut NoWrite),
        Err(CandidateError::Unavailable)
    );
}


#[test]
fn explicit_document_teams_compose_with_prefill_and_keep_semantic_limits() {
    let ordinary = command(&[]).validate().unwrap();
    assert_eq!(ordinary.shared.compute.threads, 1);
    assert_eq!(ordinary.shared.compute.workspace_bytes, 0);
    assert!(ordinary.prefill.is_none());
    for width in ["1", "2", "4", "64"] {
        for rows in [None, Some("1"), Some("7"), Some("64")] {
            let mut flags = vec!["--compute-threads", width];
            if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
            let command = command(&flags);
            let admitted = command.validate().unwrap();
            assert_eq!(admitted.shared.compute.threads, width.parse::<usize>().unwrap());
            assert_eq!(admitted.shared.compute,
                admitted.common.compute.admit_prefill(admitted.prefill).unwrap());
            assert_eq!(admitted.prefill.map(|p| (p.max_batch_rows, p.max_extra_scratch_bytes)),
                command.prefill.limits().unwrap().map(|p| (p.max_batch_rows, p.max_extra_scratch_bytes)));
            assert_eq!(admitted.task, ordinary.task);
            assert_eq!(admitted.mapping.max_model_work, ordinary.mapping.max_model_work);
            assert_eq!(admitted.memory, ordinary.memory);
            assert_eq!(admitted.mapping.chunks, ordinary.mapping.chunks);
            assert_eq!(admitted.mapping.max_result_bytes, ordinary.mapping.max_result_bytes);
            assert_eq!(admitted.mapping.max_retained_result_bytes, ordinary.mapping.max_retained_result_bytes);
            assert_eq!(admitted.encoding, ordinary.encoding);
            assert_eq!(admitted.shared.compute.workspace_bytes > 0, width != "1");
        }
    }
}

#[test]
fn document_team_workers_prefill_and_resident_metadata_must_fit_together_before_input() {
    for width in ["2", "4", "64"] {
        for rows in [None, Some("1"), Some("7")] {
            let mut flags = vec!["--compute-threads", width];
            if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
            let mut command = command(&flags);
            let admitted = command.validate().unwrap();
            let extra = admitted.prefill.map(|p| p.validate().unwrap()).unwrap_or(0);
            let execution = admitted.shared.weight_bytes + 192 * MIB
                + admitted.memory.native.kv_bytes + admitted.memory.workspace_bytes
                + admitted.memory.input_bytes + admitted.memory.output_reservation_bytes
                + admitted.shared.compute.workspace_bytes + extra + 65_536;
            let loading = admitted.shared.weight_bytes + 192 * MIB + 64 * 1024 + 65_536;
            let peak = admitted.shared.preparation_bytes + execution.max(loading);
            assert!(execution > loading);
            command.args.memory_mib = (peak - 1) / MIB;
            assert_eq!(command.execute(&mut NoRead, &mut NoWrite), Err(CandidateError::Arguments));
        }
    }
}

#[test]
fn compact_document_team_policy_keeps_one_tokenizer_allowance_across_all_chunks() {
    let flags = ["--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "500000",
        "--max-tokenizer-output-tokens", "400000", "--max-tokenizer-pair-checks", "1000000",
        "--max-tokenizer-pair-bytes", "16000000"];
    let serial = command(&flags).validate().unwrap();
    let mut threaded = flags.to_vec();
    threaded.extend(["--compute-threads", "4", "--prefill-rows", "7"]);
    let team = command(&threaded).validate().unwrap();
    assert_eq!(team.encoding, serial.encoding);
    assert_eq!(team.memory, serial.memory);
    assert_eq!(team.task, serial.task);
    assert_eq!(team.mapping.max_model_work, serial.mapping.max_model_work);
    assert!(team.shared.compute.workspace_bytes > 0);
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unsupported_team_build_refuses_before_private_io_for_every_prompt_schedule() {
    for flags in [vec!["--compute-threads", "2"],
        vec!["--compute-threads", "4", "--prefill-rows", "7"]] {
        assert_eq!(command(&flags).execute(&mut NoRead, &mut NoWrite), Err(CandidateError::Unavailable));
    }
}

fn cohort_command(flags: &[&str]) -> SentimentMapCommand {
    let mut command = command(flags);
    command.args.memory_mib = 131_072;
    command
}

#[test]
fn explicit_chunk_cohorts_preserve_semantics_and_admit_every_selected_axis() {
    let serial = cohort_command(&[]).validate().unwrap();
    assert!(serial.cohort_chunks.is_none());
    assert!(serial.cohort_memory.is_none());
    for chunks in [1_usize, 2, 64] {
        for width in ["1", "4"] {
            let count = chunks.to_string();
            let admitted = cohort_command(&["--cohort-chunks", &count, "--compute-threads", width])
                .validate().unwrap();
            let quote = admitted.cohort_memory.unwrap();
            let heads = (chunks * 4).min(MAX_BATCH_ROWS);
            assert_eq!(admitted.cohort_chunks, Some(chunks));
            assert_eq!(quote.max_heads, heads);
            assert_eq!(admitted.memory, quote.memory);
            assert_eq!(admitted.memory.native.kv_bytes, serial.memory.native.kv_bytes * heads as u64);
            assert_eq!(admitted.task, serial.task);
            assert_eq!(admitted.mapping.chunks, serial.mapping.chunks);
            assert_eq!(admitted.mapping.max_model_work, serial.mapping.max_model_work);
            assert_eq!(admitted.mapping.max_result_bytes, serial.mapping.max_result_bytes);
            assert_eq!(admitted.mapping.max_retained_result_bytes, serial.mapping.max_retained_result_bytes);
            assert_eq!(admitted.shared.compute, admitted.common.compute.admit_cohort_rows(heads).unwrap());
            assert!(admitted.prefill.is_none());
            assert!(quote.task_workspace_bytes > 0);
            assert!(admitted.memory.input_bytes >= quote.task_workspace_bytes);
            if width == "4" {
                assert!(admitted.shared.compute.workspace_bytes >
                    admitted.common.compute.admit_prefill(None).unwrap().workspace_bytes);
            }
        }
    }
}

#[test]
fn cohort_windows_and_prompt_packing_are_rejected_before_private_io() {
    for flags in [
        &["--cohort-chunks", "0"][..], &["--cohort-chunks", "65"][..],
        &["--cohort-chunks", "3", "--max-chunks", "2"][..],
    ] {
        assert_eq!(cohort_command(flags).execute(&mut NoRead, &mut NoWrite), Err(CandidateError::Arguments));
    }
    assert!(parsed(&["--cohort-chunks", "1", "--prefill-rows", "1"]).is_err());
    let mut injected = cohort_command(&["--prefill-rows", "4"]);
    injected.cohort_chunks = Some(2);
    assert_eq!(injected.execute(&mut NoRead, &mut NoWrite), Err(CandidateError::Arguments));
    for value in ["-1", "2.5", "NaN", "99999999999999999999999999999"] {
        assert!(parsed(&["--cohort-chunks", value]).is_err());
    }
}

#[test]
fn complete_cohort_memory_and_workers_must_fit_before_source_or_model_io() {
    for chunks in ["1", "2", "16"] {
        let mut command = cohort_command(&["--cohort-chunks", chunks, "--compute-threads", "4"]);
        let admitted = command.validate().unwrap();
        let execution = admitted.memory.native.kv_bytes + admitted.memory.workspace_bytes
            + admitted.memory.input_bytes + admitted.memory.output_reservation_bytes
            + admitted.shared.compute.workspace_bytes + admitted.shared.weight_bytes + 192 * MIB + 65_536;
        let loading = admitted.shared.weight_bytes + 192 * MIB + 64 * 1024 + 65_536;
        let peak = admitted.shared.preparation_bytes + execution.max(loading);
        command.args.memory_mib = (peak - 1) / MIB;
        assert_eq!(command.execute(&mut NoRead, &mut NoWrite), Err(CandidateError::Arguments));
    }
}

#[test]
fn cohort_compact_input_keeps_one_document_encoder_workspace_and_unchanged_work() {
    let byte = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
    let compact = cohort_command(&["--cohort-chunks", "2", "--compute-threads", "4",
        "--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "500000",
        "--max-tokenizer-output-tokens", "400000", "--max-tokenizer-pair-checks", "1000000",
        "--max-tokenizer-pair-bytes", "16000000"]).validate().unwrap();
    let UntrustedEncoding::SafeBpeV1(policy) = compact.encoding else { panic!("compact input required"); };
    assert_eq!(compact.memory.native, byte.memory.native);
    assert_eq!(compact.memory.input_bytes - byte.memory.input_bytes,
        policy.requirements().unwrap().workspace_bytes);
    assert_eq!(compact.task, byte.task);
    assert_eq!(compact.mapping.max_model_work, byte.mapping.max_model_work);
    assert_eq!(compact.cohort_memory.unwrap().task_workspace_bytes,
        byte.cohort_memory.unwrap().task_workspace_bytes);
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn chunk_cohort_without_runtime_refuses_before_private_io() {
    for flags in [&["--cohort-chunks", "1"][..],
        &["--cohort-chunks", "2", "--compute-threads", "4", "--input-encoding", "safe-bpe-v1"][..]] {
        assert_eq!(cohort_command(flags).execute(&mut NoRead, &mut NoWrite), Err(CandidateError::Unavailable));
    }
}
