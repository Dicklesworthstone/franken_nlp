use super::*;
use wire::Content;
use std::io::{BufReader, Cursor};

fn parsed(extra: &[&str]) -> (BatchArgs, Int4Args) {
    let mut argv = vec!["text-batch", "--source-dir", "local-source", "--source-manifest", "manifest.json",
        "--memory-mib", "65536", "--max-load-mib", "65536", "--preparation-mib", "4096"];
    argv.extend_from_slice(extra);
    let matches = definition().try_get_matches_from(argv).unwrap();
    let mut args = Int4Args::from_arg_matches(&matches).unwrap();
    args.input_encoding = input_encoding::InputEncodingArgs::from_matches(&matches).unwrap();
    args.compute = compute::Args::from_matches(&matches).unwrap();
    (BatchArgs::from_arg_matches(&matches).unwrap(), args)
}
fn read(options: BatchArgs, text: &[u8], cap: usize) -> Result<Vec<Record>, CandidateError> {
    options.read(&mut BufReader::with_capacity(2, Cursor::new(text)), cap, || Ok(()))
}
#[test]
fn bounded_records_keep_ids_sample_addresses_and_original_utf8() {
    let (options, _) = parsed(&[]);
    let rows = read(options, "{\"id\":\"a\",\"sample_index\":7,\"prompt\":\" é\\n上海 \"}\r\n{\"id\":\"b\",\"prompt\":\"two\"}".as_bytes(), 4096).unwrap();
    assert_eq!(rows.len(), 2); assert_eq!(rows[0].id, "a"); assert_eq!(rows[0].sample_index, 7);
    let Content::Generate(text) = &rows[0].content else { panic!("wrong content") };
    assert_eq!(text, " é\n上海 "); assert_eq!(rows[1].sample_index, 0);
}
#[test]
fn empty_duplicate_ambiguous_and_extra_records_are_not_partial_batches() {
    let (mut options, _) = parsed(&[]); options.max_records = 1;
    for text in ["", "\n", "{\"id\":\"a\",\"prompt\":\"x\",\"seed\":\"bad\"}",
        "{\"id\":\"a\",\"id\":\"b\",\"prompt\":\"x\"}",
        "{\"id\":\"a\",\"prompt\":\"x\"}\n{\"id\":\"b\",\"prompt\":\"y\"}\n"] {
        assert!(read(options, text.as_bytes(), 4096).is_err());
    }
    options.max_records = 2;
    assert!(read(options, b"{\"id\":\"a\",\"prompt\":\"x\"}\n{\"id\":\"a\",\"sample_index\":1,\"prompt\":\"y\"}", 4096).is_err());
    assert!(read(options, &[0xff], 4096).is_err());
}
#[test]
fn line_and_whole_input_limits_include_framing_and_eof_is_not_an_extra_record() {
    let (mut options, _) = parsed(&[]); options.max_records = 1;
    let line = b"{\"id\":\"a\",\"prompt\":\"x\"}\r\n";
    options.max_total_input_bytes = line.len() as u64;
    assert_eq!(read(options, line, line.len()).unwrap().len(), 1);
    assert!(read(options, line, line.len() - 1).is_err());
    options.max_total_input_bytes -= 1;
    assert!(read(options, line, line.len()).is_err());
}
#[test]
fn chat_reuses_strict_transcript_parser_and_cancellation_checks_between_records() {
    let (options, _) = parsed(&["--task", "chat"]);
    assert!(read(options, b"{\"id\":\"a\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", 4096).is_ok());
    assert!(read(options, b"{\"id\":\"a\",\"messages\":[{\"role\":\"assistant\",\"content\":\"x\"}]}", 4096).is_err());
    let (options, _) = parsed(&[]); let mut calls = 0;
    let mut reader = Cursor::new(b"{\"id\":\"a\",\"prompt\":\"x\"}\n{\"id\":\"b\",\"prompt\":\"y\"}\n");
    assert!(matches!(options.read(&mut reader, 4096, || { calls += 1;
        if calls == 2 { Err(CandidateError::Timeout) } else { Ok(()) } }), Err(CandidateError::Timeout)));
}
#[test]
fn full_declared_cohort_not_one_row_determines_memory_work_and_output_admission() {
    let (mut options, mut args) = parsed(&[]);
    let mut last = 0;
    for rows in [1, 2, 8, 64] {
        options.max_records = rows;
        let quote = options.validate(&args).unwrap();
        let native = Int4MemoryRequirement::for_cohort(&vec![args.context_tokens; rows], args.group_width).unwrap();
        assert_eq!(quote.generation.max_native_payload_bytes, native.kv_bytes + native.rope_bytes + native.scratch_payload_bound);
        assert_eq!(quote.generation.max_sampler_payload_bytes, rows as u64 * SAMPLER_BYTES);
        assert_eq!(quote.result_bytes, rows as u64 * quote.common.result_bytes as u64 + 16_384);
        assert!(quote.common.minimum_memory_bytes >= last); last = quote.common.minimum_memory_bytes;
        assert_eq!(quote.generation.native.max_forward_positions, (rows * args.context_tokens) as u64);
        let exact_mib = last.div_ceil(MIB); args.memory_mib = exact_mib;
        assert!(options.validate(&args).is_ok());
        args.memory_mib = exact_mib - 1; assert!(options.validate(&args).is_err());
        args.memory_mib = 65536;
    }
}

#[test]
fn safe_bpe_prices_one_transient_workspace_alongside_every_retained_row() {
    for rows in [1, 8, 64] {
        for packed in [false, true] {
            let row = rows.to_string();
            let mut flags = vec!["--max-records", &row];
            if packed { flags.extend_from_slice(&["--prefill-rows", "4"]); }
            let (byte_options, mut byte_args) = parsed(&flags);
            flags.extend_from_slice(&["--input-encoding", "safe-bpe-v1"]);
            let (options, mut args) = parsed(&flags);
            let quote = options.validate(&args).unwrap();
            let ordinary = byte_options.validate(&byte_args).unwrap();
            assert_eq!(quote.generation.native.max_forward_positions, ordinary.generation.native.max_forward_positions);
            assert_eq!(quote.generation.native.max_attention_pairs, ordinary.generation.native.max_attention_pairs);
            assert_eq!(quote.generation.native.max_projection_work, ordinary.generation.native.max_projection_work);
            assert_eq!(quote.generation.max_native_payload_bytes, ordinary.generation.max_native_payload_bytes);
            assert_eq!(quote.publication_bytes, ordinary.publication_bytes);
            let baseline = 128 * MIB + rows as u64 * args.max_input_bytes as u64 * 32
                + (quote.publication_bytes as u64 + 4096) * 2 + 65_536;
            let workspace = args.input_encoding.workspace_bytes(args.max_input_bytes, quote.common.max_prompt_tokens).unwrap();
            byte_args.preparation_mib = baseline.div_ceil(MIB);
            byte_options.validate(&byte_args).unwrap();
            args.preparation_mib = byte_args.preparation_mib;
            assert!(matches!(options.validate(&args), Err(CandidateError::Arguments)));
            // A single scratch grant is sufficient even with 64 retained plans;
            // reducing this exact rounded grant by one MiB is insufficient.
            args.preparation_mib = (baseline + workspace).div_ceil(MIB);
            options.validate(&args).unwrap();
            args.preparation_mib -= 1;
            assert!(matches!(options.validate(&args), Err(CandidateError::Arguments)));
        }
    }
}

#[test]
fn bpe_refusals_precede_private_input_and_any_batch_publication() {
    for task in ["generate", "chat"] {
        for extra in [
            &["--max-tokenizer-pair-checks", "0"][..],
            &["--max-tokenizer-pair-bytes", "0"][..],
        ] {
            let mut flags = vec!["--task", task, "--input-encoding", "safe-bpe-v1"];
            flags.extend_from_slice(extra);
            let (batch, args) = parsed(&flags);
            let mut out = Vec::new();
            assert_eq!(batch.execute(args, &mut NoRead, &mut out), Err(CandidateError::Arguments));
            assert!(out.is_empty());
        }
    }
    let (batch, mut args) = parsed(&["--input-encoding", "safe-bpe-v1", "--max-input-bytes", "1048576"]);
    args.preparation_mib = 256;
    let mut out = Vec::new();
    assert_eq!(batch.execute(args, &mut NoRead, &mut out), Err(CandidateError::Arguments));
    assert!(out.is_empty());
}
#[test]
fn invalid_width_prefill_or_undersized_preparation_refuses_before_reading() {
    let (mut options, mut args) = parsed(&[]);
    for rows in [0, 65, usize::MAX] { options.max_records = rows; assert!(options.validate(&args).is_err()); }
    options.max_records = 64; args.preparation_mib = 128; assert!(options.validate(&args).is_err());
    for width in ["0", "65"] {
        let (options, args) = parsed(&["--prefill-rows", width]); assert!(options.validate(&args).is_err());
    }
    let (options, mut args) = parsed(&[]); args.max_input_bytes = usize::MAX; assert!(options.validate(&args).is_err());
}
#[test]
fn snapshot_source_exclusivity_and_independent_content_pins_survive_batch_parsing() {
    for threads in ["1", "2", "4", "64"] {
        let valid = ["text-batch", "--snapshot", "model.int4snap", "--expected-model-sha256",
            "abababababababababababababababababababababababababababababababab",
            "--memory-mib", "65536", "--preparation-mib", "4096",
            "--compute-threads", threads, "--prefill-rows", "4"];
        let matches = definition().try_get_matches_from(valid).unwrap();
        let options = BatchArgs::from_arg_matches(&matches).unwrap();
        let mut args = Int4Args::from_arg_matches(&matches).unwrap();
        args.compute = compute::Args::from_matches(&matches).unwrap();
        let admitted = options.validate(&args).unwrap();
        assert!(admitted.common.snapshot_pin.is_some());
        assert_eq!(admitted.common.compute.threads, threads.parse::<usize>().unwrap());
    }
    assert!(definition().try_get_matches_from(["text-batch", "--snapshot", "file", "--memory-mib", "8192"]).is_err());
}

struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused batch read input"); }
}
#[test]
fn root_dispatch_exposes_batch_without_replacing_single_or_int8_tasks() {
    for task in ["generate", "chat"] {
        let matches = crate::candidate_cli::definition().try_get_matches_from(["candidate", "source-int4", "text-batch",
            "--task", task, "--source-dir", "source", "--source-manifest", "manifest", "--memory-mib", "8192"]).unwrap();
        let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches).unwrap()
            else { panic!("wrong route") };
        assert!(command.batch.is_some());
        assert_eq!(command.task, Int4Task::Text(if task == "chat" { Task::Chat } else { Task::Generate }));
    }
    assert!(crate::candidate_cli::definition().try_get_matches_from(["candidate", "text-batch",
        "--model", "model.fnlpq", "--memory-mib", "8192"]).is_ok());
}

#[test]
fn both_batch_routes_parse_the_explicit_whole_transcript_policy() {
    use crate::tokenizer::untrusted::UntrustedEncoding;
    for route in ["text-batch", "text-corpus"] {
        for task in ["generate", "chat"] {
            let matches = crate::candidate_cli::definition().try_get_matches_from([
                "candidate", "source-int4", route, "--task", task, "--source-dir", "source",
                "--source-manifest", "manifest", "--memory-mib", "8192",
                "--input-encoding", "safe-bpe-v1", "--max-tokenizer-pair-checks", "12345",
                "--max-tokenizer-pair-bytes", "67890", "--compute-threads", "3", "--prefill-rows", "4",
            ]).unwrap();
            let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches).unwrap()
                else { panic!("wrong route") };
            assert!(command.batch.is_some());
            assert_eq!(command.task, Int4Task::Text(if task == "chat" { Task::Chat } else { Task::Generate }));
            let common = command.args.validate_text_compute().unwrap();
            assert_eq!(common.compute.threads, 3);
            assert_eq!(common.prefill.unwrap().max_batch_rows, 4);
            let UntrustedEncoding::SafeBpeV1(policy) = command.args.input_encoding
                .policy(command.args.max_input_bytes, common.max_prompt_tokens).unwrap() else { panic!("BPE policy lost"); };
            assert_eq!(policy.max_pair_checks, 12345);
            assert_eq!(policy.max_pair_bytes, 67890);
            let matches = crate::candidate_cli::definition().try_get_matches_from([
                "candidate", "source-int4", route, "--task", task, "--source-dir", "source",
                "--source-manifest", "manifest", "--memory-mib", "8192", "--max-tokenizer-pair-checks", "1",
            ]).unwrap();
            assert!(CandidateCommand::from_matches(&matches).is_err());
        }
    }
}
#[test]
fn programmatic_task_substitution_and_impossible_cohort_refuse_before_io() {
    let (batch, args) = parsed(&[]);
    let command = Int4Command { task: Int4Task::Text(Task::Chat), args, batch: Some(Int4BatchCommand::Fixed(batch)), job: None };
    assert_eq!(command.execute(&mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    let (mut batch, args) = parsed(&[]); batch.max_records = 65;
    assert_eq!(batch.execute(args, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
}
#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn missing_runtime_refuses_before_any_input_or_output() {
    for flags in [vec![], vec!["--prefill-rows", "4"]] {
        let (batch, args) = parsed(&flags); let mut out = Vec::new();
        assert_eq!(batch.execute(args, &mut NoRead, &mut out), Err(CandidateError::Unavailable));
        assert!(out.is_empty());
    }
}
#[test]
fn packed_width_prices_one_total_token_workspace_without_changing_semantic_options() {
    for rows in [1, 4, 64] {
        let row = rows.to_string(); let (base, args) = parsed(&["--max-records", &row]);
        let ordinary = base.validate(&args).unwrap(); let options = args.options(166_101).unwrap();
        for width in [1, 4, 16, 64] {
            let width_text = width.to_string();
            let (batch, args) = parsed(&["--max-records", &row, "--prefill-rows", &width_text]);
            let packed = batch.validate(&args).unwrap();
            let prefill = packed.common.prefill.unwrap();
            assert_eq!(prefill.max_batch_rows, width);
            assert_eq!(packed.generation.max_native_payload_bytes,
                ordinary.generation.max_native_payload_bytes + prefill.validate().unwrap());
            assert_eq!(packed.generation.max_sampler_payload_bytes, ordinary.generation.max_sampler_payload_bytes);
            assert_eq!(packed.generation.max_output_payload_bytes, ordinary.generation.max_output_payload_bytes);
            assert_eq!(packed.generation.native.max_forward_positions, ordinary.generation.native.max_forward_positions);
            assert_eq!(packed.publication_bytes, ordinary.publication_bytes);
            assert!(args.options(166_101).unwrap() == options);
        }
    }
}
#[test]
fn teams_price_live_heads_and_prompt_packs_without_changing_semantic_budgets() {
    use crate::native_engine::strict_int4::projection::int4_prefill_team_workspace_bytes;
    for rows in [1, 4, 64] {
        let rows_text = rows.to_string();
        for prompt in [None, Some("1"), Some("4"), Some("64")] {
            let mut flags = vec!["--max-records", rows_text.as_str()];
            if let Some(prompt) = prompt { flags.extend_from_slice(&["--prefill-rows", prompt]); }
            let (base, base_args) = parsed(&flags);
            let serial = base.validate(&base_args).unwrap();
            let semantic = base_args.options(166_101).unwrap();
            for threads in [1, 2, 4, 64] {
                let threads_text = threads.to_string();
                let mut flags = flags.clone();
                flags.extend_from_slice(&["--compute-threads", threads_text.as_str()]);
                let (batch, args) = parsed(&flags);
                let quote = batch.validate(&args).unwrap();
                let rail = rows.max(quote.common.prefill.map_or(1, |prefill| prefill.max_batch_rows));
                let workspace = if threads == 1 { 0 } else {
                    int4_prefill_team_workspace_bytes(threads, args.group_width, rail).unwrap()
                };
                assert_eq!(quote.common.compute.threads, threads);
                assert_eq!(quote.common.compute.workspace_bytes, workspace);
                assert_eq!(quote.generation.max_native_payload_bytes, serial.generation.max_native_payload_bytes);
                assert_eq!(quote.generation.max_sampler_payload_bytes, serial.generation.max_sampler_payload_bytes);
                assert_eq!(quote.generation.max_output_payload_bytes, serial.generation.max_output_payload_bytes);
                assert_eq!(quote.generation.native.max_forward_positions, serial.generation.native.max_forward_positions);
                assert_eq!(quote.generation.native.max_attention_pairs, serial.generation.native.max_attention_pairs);
                assert_eq!(quote.generation.native.max_projection_work, serial.generation.native.max_projection_work);
                assert_eq!(quote.common.max_prompt_tokens, serial.common.max_prompt_tokens);
                assert_eq!(quote.result_bytes, serial.result_bytes);
                assert_eq!(quote.publication_bytes, serial.publication_bytes);
                assert!(args.options(166_101).unwrap() == semantic);
            }
        }
    }
}
#[test]
fn invalid_team_widths_and_short_memory_refuse_before_input_or_publication() {
    for threads in ["0", "65"] {
        let (batch, args) = parsed(&["--compute-threads", threads, "--prefill-rows", "4"]);
        let mut output = Vec::new();
        assert_eq!(batch.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
    let (batch, mut args) = parsed(&["--max-records", "64", "--compute-threads", "4", "--prefill-rows", "4"]);
    let quote = batch.validate(&args).unwrap();
    args.memory_mib = quote.common.minimum_memory_bytes.div_ceil(MIB);
    batch.validate(&args).unwrap();
    args.memory_mib -= 1;
    let mut output = Vec::new();
    assert_eq!(batch.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
    assert!(output.is_empty());
}
#[cfg(feature = "asupersync-runtime")]
#[test]
fn stale_packed_quote_is_rejected_before_input_even_when_load_phase_dominates_memory() {
    for axis in 0..3 {
        let (batch, args) = parsed(&["--prefill-rows", "4"]);
        let mut quote = batch.validate(&args).unwrap();
        match axis { 0 => quote.common.prefill = None,
            1 => quote.common.prefill.as_mut().unwrap().max_batch_rows = 1,
            _ => quote.common.prefill.as_mut().unwrap().max_extra_scratch_bytes -= 1 }
        assert_eq!(super::runtime::execute(args, batch, quote, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    }
}
#[cfg(feature = "asupersync-runtime")]
#[test]
fn stale_team_quote_is_rejected_even_with_the_original_total_memory_ceiling() {
    for axis in 0..2 {
        let (batch, args) = parsed(&["--compute-threads", "4", "--prefill-rows", "1"]);
        let mut quote = batch.validate(&args).unwrap();
        match axis { 0 => quote.common.compute.threads = 2, _ => quote.common.compute.workspace_bytes -= 1 }
        let mut output = Vec::new();
        assert_eq!(super::runtime::execute(args, batch, quote, &mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}
