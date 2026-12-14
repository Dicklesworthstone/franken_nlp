//! Synthetic corpus transport/accounting cases; no native model is involved.
use super::*;
use std::io::{BufReader, Cursor};

struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused corpus read input"); }
}

fn parsed(extra: &[&str]) -> (CorpusArgs, Int4Args) {
    let mut argv = vec!["text-corpus", "--source-dir", "not-a-local-model",
        "--source-manifest", "not-a-local-manifest", "--memory-mib", "65536",
        "--preparation-mib", "4096", "--context-tokens", "256",
        "--max-new-tokens", "4", "--max-output-bytes", "64"];
    argv.extend_from_slice(extra);
    let matches = definition().try_get_matches_from(argv).unwrap();
    let mut args = Int4Args::from_arg_matches(&matches).unwrap();
    args.input_encoding = input_encoding::InputEncodingArgs::from_matches(&matches).unwrap();
    args.compute = compute::Args::from_matches(&matches).unwrap();
    (CorpusArgs::from_arg_matches(&matches).unwrap(), args)
}

fn options(rows: usize) -> CorpusArgs {
    CorpusArgs { task: BatchTask::Generate, cohort_rows: rows, active_rows: None, max_records: 1000,
        max_total_input_bytes: 1 << 20, max_total_output_bytes: 1 << 20,
        max_total_forward_positions: u64::MAX, max_total_projected_logits: u64::MAX,
        max_total_attention_pairs: u64::MAX, max_total_group_dots: u64::MAX,
        max_total_multiply_accumulates: u64::MAX, max_total_execution_checkpoints: 1000 }
}
fn line(id: usize) -> String { format!("{{\"id\":\"doc-{id}\",\"sample_index\":7,\"prompt\":\" é 上海 \"}}\n") }
fn work(positions: usize) -> Int4Work { Int4Work::for_sequence(128, 0, positions, NANBEIGE_VOCAB_SIZE).unwrap() }

#[test]
fn more_than_64_records_use_bounded_windows_and_monotone_delivery_addresses() {
    let text: String = (0..137).map(line).collect();
    for rows in [1, 2, 7, 64] {
        let mut reader = BufReader::with_capacity(3, Cursor::new(text.as_bytes()));
        let mut state = CorpusInput::new(options(rows)).unwrap();
        let mut observed = 0;
        loop {
            let window = state.next_window(&mut reader, 1024, || Ok(())).unwrap();
            assert_eq!(window.first_sequence, observed + 1);
            assert!(window.records.len() <= rows);
            if window.records.is_empty() { break; }
            for record in window.records {
                assert_eq!(record.id, format!("doc-{observed}")); assert_eq!(record.sample_index, 7);
                let wire::Content::Generate(prompt) = record.content else { panic!("wrong task") };
                assert_eq!(prompt, " é 上海 "); observed += 1;
            }
        }
        assert_eq!(observed, 137); assert_eq!(state.records, 137);
        assert_eq!(state.consumed, text.len() as u64); assert!(state.eof);
    }
}

#[test]
fn full_window_does_not_parse_or_wait_for_a_following_record() {
    let first = line(0); let text = format!("{first}not-json\n");
    let mut reader = Cursor::new(text.as_bytes()); let mut state = CorpusInput::new(options(1)).unwrap();
    assert_eq!(state.next_window(&mut reader, 1024, || Ok(())).unwrap().records.len(), 1);
    assert_eq!(reader.position(), first.len() as u64); assert!(!state.eof);
    assert!(state.next_window(&mut reader, 1024, || Ok(())).is_err());
    let stopped = reader.position();
    assert!(state.next_window(&mut reader, 1024, || panic!("failed reader resumed")).is_err());
    assert_eq!(reader.position(), stopped);
}

#[test]
fn duplicate_ids_across_windows_and_empty_or_malformed_records_fail_stop() {
    let repeated = format!("{}{}", line(0), line(0));
    let mut input = Cursor::new(repeated.as_bytes()); let mut state = CorpusInput::new(options(1)).unwrap();
    state.next_window(&mut input, 1024, || Ok(())).unwrap();
    assert!(state.next_window(&mut input, 1024, || Ok(())).is_err());
    assert_eq!(state.records, 1); assert!(state.failed);
    for bytes in [b"\n".as_slice(), b"\xff\n".as_slice(),
        b"{\"id\":\"a\",\"id\":\"b\",\"prompt\":\"x\"}\n".as_slice(),
        b"{\"id\":\"a\",\"prompt\":\"x\",\"seed\":3}\n".as_slice()] {
        let mut state = CorpusInput::new(options(2)).unwrap();
        assert!(state.next_window(&mut Cursor::new(bytes), 1024, || Ok(())).is_err());
        assert!(state.failed);
    }
}

#[test]
fn exact_record_and_crlf_byte_caps_require_observed_eof() {
    let a = line(0).replace('\n', "\r\n"); let b = line(1).trim_end().to_owned();
    let text = format!("{a}{b}"); let mut opts = options(1);
    opts.max_records = 2; opts.max_total_input_bytes = text.len() as u64;
    let mut state = CorpusInput::new(opts).unwrap(); let mut reader = Cursor::new(text.as_bytes());
    for _ in 0..2 { assert_eq!(state.next_window(&mut reader, 1024, || Ok(())).unwrap().records.len(), 1); }
    assert!(!state.eof);
    assert!(state.next_window(&mut reader, 1024, || Ok(())).unwrap().records.is_empty());
    assert!(state.eof); assert_eq!(state.consumed, text.len() as u64);
    opts.max_total_input_bytes -= 1;
    let mut state = CorpusInput::new(opts).unwrap(); let mut reader = Cursor::new(text.as_bytes());
    state.next_window(&mut reader, 1024, || Ok(())).unwrap();
    assert!(state.next_window(&mut reader, 1024, || Ok(())).is_err());
    opts.max_records = 1; opts.max_total_input_bytes += 1;
    let mut state = CorpusInput::new(opts).unwrap(); let mut reader = Cursor::new(text.as_bytes());
    state.next_window(&mut reader, 1024, || Ok(())).unwrap();
    assert!(state.next_window(&mut reader, 1024, || Ok(())).is_err());
    assert_eq!(reader.position(), a.len() as u64);
}

#[test]
fn empty_corpus_is_distinct_from_blank_record_and_needs_no_window_execution() {
    let mut state = CorpusInput::new(options(8)).unwrap();
    let result = state.next_window(&mut Cursor::new(b""), 1024, || Ok(())).unwrap();
    assert!(result.records.is_empty());
    let summary = CorpusLedger::default().summary(&state, 0).unwrap();
    assert_eq!(summary.records, 0); assert_eq!(summary.windows, 0);
    assert_eq!(summary.reserved_work, Int4Work::default());
    assert_eq!(summary.event, "corpus_complete");
}

#[test]
fn corpus_preparation_prices_bpe_with_retained_window_plans_and_whole_run_ids() {
    for schedule in [&[][..], &["--prefill-rows", "4"][..],
        &["--prefill-rows", "4", "--active-rows", "1"][..]] {
        let (byte_options, mut byte_args) = parsed(schedule);
        let mut flags = schedule.to_vec();
        flags.extend_from_slice(&["--input-encoding", "safe-bpe-v1"]);
        let (options, mut args) = parsed(&flags);
        let quote = options.validate(&args).unwrap();
        let ordinary = byte_options.validate(&byte_args).unwrap();
        assert_eq!(quote.frame_bytes, ordinary.frame_bytes);
        assert_eq!(quote.window.generation.max_native_payload_bytes, ordinary.window.generation.max_native_payload_bytes);
        let retained = options.max_records * 1024 + (2 * FRAME_ALLOWANCE + 8192) as u64;
        let baseline = 128 * MIB + options.cohort_rows as u64 * args.max_input_bytes as u64 * 32
            + (quote.window.publication_bytes as u64 + 4096) * 2 + 65_536 + retained;
        let workspace = args.input_encoding.workspace_bytes(args.max_input_bytes,
            quote.window.common.max_prompt_tokens).unwrap();
        byte_args.preparation_mib = baseline.div_ceil(MIB);
        byte_options.validate(&byte_args).unwrap();
        args.preparation_mib = byte_args.preparation_mib;
        assert!(matches!(options.validate(&args), Err(CandidateError::Arguments)));
        args.preparation_mib = (baseline + workspace).div_ceil(MIB);
        options.validate(&args).unwrap();
        args.preparation_mib -= 1;
        assert!(matches!(options.validate(&args), Err(CandidateError::Arguments)));
    }
}

#[test]
fn empty_corpus_footer_reports_explicit_encoding_without_preparing_a_window() {
    use crate::tokenizer::untrusted::UntrustedEncoding;
    struct Empty { encoding: UntrustedEncoding }
    impl stream::Processor for Empty {
        type Prepared = ();
        type Output = ();
        fn input_encoding(&self) -> &UntrustedEncoding { &self.encoding }
        fn checkpoint(&mut self) -> Result<(), CandidateError> { Ok(()) }
        fn prepare(&mut self, _: InputWindow) -> Result<stream::Prepared<()>, CandidateError> {
            panic!("empty corpus attempted to prepare/load a model");
        }
        fn execute(&mut self, _: ()) -> Result<stream::Completed<()>, CandidateError> {
            panic!("empty corpus attempted native execution");
        }
    }
    for flags in [&[][..], &["--input-encoding", "safe-bpe-v1"][..]] {
        let (options, args) = parsed(flags);
        let limits = options.validate(&args).unwrap();
        let policy = args.input_encoding.policy(args.max_input_bytes, limits.window.common.max_prompt_tokens).unwrap();
        let mut processor = Empty { encoding: policy.clone() };
        let mut bytes = Vec::new();
        stream::drive(&mut processor, &mut Cursor::new(b""), &mut bytes, options, limits,
            args.max_input_bytes, args.max_checkpoints).unwrap();
        assert!(bytes.len() <= wire::FOOTER_BYTES);
        assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 1);
        let mut state = CorpusInput::new(options).unwrap();
        state.next_window(&mut Cursor::new(b""), args.max_input_bytes, || Ok(())).unwrap();
        let baseline = CorpusLedger::default().summary(&state, 0).unwrap();
        if policy == UntrustedEncoding::ByteFallback {
            let mut expected = canonjson::canonical_bytes(&baseline).unwrap(); expected.push(b'\n');
            assert_eq!(bytes, expected, "default footer must remain byte compatible");
        }
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["event"], "corpus_complete");
        assert_eq!(value["records"], 0); assert_eq!(value["windows"], 0);
        assert_eq!(value["reserved_work"], serde_json::to_value(Int4Work::default()).unwrap());
        assert_eq!(value.get("input_encoding").cloned(), input_encoding::reported_policy(&policy)
            .map(|policy| serde_json::to_value(policy).unwrap()));
        assert!(value.get("prompt_digest").is_none());
        assert!(value.get("input").is_none());
    }
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn real_empty_corpus_path_keeps_bpe_policy_without_opening_missing_model_files() {
    for task in ["generate", "chat"] {
        let (options, args) = parsed(&["--task", task, "--input-encoding", "safe-bpe-v1",
            "--max-tokenizer-pair-checks", "12345", "--max-tokenizer-pair-bytes", "67890"]);
        let limits = options.validate(&args).unwrap();
        let policy = args.input_encoding.policy(args.max_input_bytes, limits.window.common.max_prompt_tokens).unwrap();
        let mut bytes = Vec::new();
        options.execute(args, &mut Cursor::new(b""), &mut bytes).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["event"], "corpus_complete");
        assert_eq!(value["records"], 0);
        assert_eq!(value["input_encoding"], serde_json::to_value(policy).unwrap());
    }
}

#[test]
fn invalid_bpe_corpus_admission_never_reads_private_input() {
    for flag in ["--max-tokenizer-pair-checks", "--max-tokenizer-pair-bytes"] {
        let (options, args) = parsed(&["--input-encoding", "safe-bpe-v1", flag, "0"]);
        let mut bytes = Vec::new();
        assert_eq!(options.execute(args, &mut NoRead, &mut bytes), Err(CandidateError::Arguments));
        assert!(bytes.is_empty());
    }
    let (options, mut args) = parsed(&["--input-encoding", "safe-bpe-v1", "--max-input-bytes", "1048576"]);
    args.preparation_mib = 256;
    let mut bytes = Vec::new();
    assert_eq!(options.execute(args, &mut NoRead, &mut bytes), Err(CandidateError::Arguments));
    assert!(bytes.is_empty());
}

#[test]
fn cancellation_in_the_next_window_cannot_reset_prior_consumption_or_seen_ids() {
    let text: String = (0..3).map(line).collect();
    let mut state = CorpusInput::new(options(1)).unwrap(); let mut reader = Cursor::new(text.as_bytes());
    state.next_window(&mut reader, 1024, || Ok(())).unwrap();
    let bytes = state.consumed;
    assert!(matches!(state.next_window(&mut reader, 1024, || Err(CandidateError::Timeout)), Err(CandidateError::Timeout)));
    assert_eq!(state.consumed, bytes); assert_eq!(state.ids.len(), 1); assert!(state.failed);
}

#[test]
fn every_cumulative_work_axis_and_checkpoint_ceiling_is_atomic() {
    let planned = work(4); let twice = planned.checked_add(planned).unwrap();
    for axis in 0..6 {
        let mut opts = options(1);
        match axis {
            0 => opts.max_total_forward_positions = twice.forward_positions - 1,
            1 => opts.max_total_projected_logits = twice.projected_logits - 1,
            2 => opts.max_total_attention_pairs = twice.attention_pairs - 1,
            3 => opts.max_total_group_dots = twice.projections.dot_products - 1,
            4 => opts.max_total_multiply_accumulates = twice.projections.multiply_accumulates - 1,
            _ => opts.max_total_execution_checkpoints = 19,
        }
        let mut ledger = CorpusLedger::default();
        ledger.admit(1, 1, planned, 10, opts).unwrap(); ledger.complete(planned, work(1)).unwrap();
        assert!(ledger.admit(2, 1, planned, 10, opts).is_err());
        assert_eq!(ledger.reserved, planned); assert_eq!(ledger.checkpoints, 10);
        assert_eq!(ledger.actual, work(1)); assert_eq!(ledger.completed_records, 1); assert!(ledger.pending.is_none());
    }
}

#[test]
fn early_stop_reconciles_actual_work_without_refunding_the_reserved_worst_case() {
    let mut opts = options(1); opts.max_total_forward_positions = 8;
    let mut ledger = CorpusLedger::default(); let planned = work(4);
    for sequence in [1, 2] {
        ledger.admit(sequence, 1, planned, 10, opts).unwrap();
        ledger.complete(planned, work(1)).unwrap();
    }
    assert_eq!(ledger.reserved.forward_positions, 8); assert_eq!(ledger.actual.forward_positions, 2);
    assert_eq!(ledger.checkpoints, 20);
    assert!(ledger.admit(3, 1, work(1), 1, opts).is_err());
}

#[test]
fn pending_failed_or_misrouted_windows_never_produce_a_complete_corpus() {
    let mut input = CorpusInput::new(options(1)).unwrap();
    let text = line(0); input.next_window(&mut Cursor::new(text.as_bytes()), 1024, || Ok(())).unwrap();
    let mut ledger = CorpusLedger::default();
    assert!(ledger.summary(&input, 0).is_err());
    ledger.admit(1, 1, work(4), 10, options(1)).unwrap();
    assert!(ledger.admit(1, 1, work(4), 10, options(1)).is_err());
    assert!(ledger.complete(work(3), work(1)).is_err());
    assert!(ledger.complete(work(4), work(5)).is_err());
    input.eof = true; assert!(ledger.summary(&input, 0).is_err());
    ledger.complete(work(4), work(1)).unwrap();
    assert!(ledger.complete(work(4), work(1)).is_err());
    assert!(ledger.admit(1, 1, work(1), 1, options(1)).is_err());
    assert_eq!(ledger.summary(&input, 100).unwrap().output_bytes_before_footer, 100);
    input.failed = true; assert!(ledger.summary(&input, 100).is_err());
}

#[test]
fn chat_role_validation_is_shared_and_refuses_a_late_bad_window() {
    let mut opts = options(1); opts.task = BatchTask::Chat;
    let text = b"{\"id\":\"a\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n{\"id\":\"b\",\"messages\":[{\"role\":\"assistant\",\"content\":\"bad\"}]}\n";
    let mut state = CorpusInput::new(opts).unwrap(); let mut reader = Cursor::new(text);
    assert_eq!(state.next_window(&mut reader, 1024, || Ok(())).unwrap().records.len(), 1);
    assert!(state.next_window(&mut reader, 1024, || Ok(())).is_err()); assert_eq!(state.records, 1);
}

#[test]
fn cumulative_output_admission_preserves_space_for_the_terminal_frame() {
    let mut bytes = Vec::new(); let mut out = wire::Output::new(&mut bytes, wire::FOOTER_BYTES as u64 + 7);
    out.admit_frame(7).unwrap(); out.write_all(b"1234567").unwrap();
    assert!(out.admit_frame(1).is_err());
    out.write_all(&vec![0; wire::FOOTER_BYTES]).unwrap();
    assert!(out.write_all(b"x").is_err());
}

#[test]
fn active_rows_is_a_bounded_subset_of_each_corpus_window() {
    let mut opts = options(8);
    for rows in [1, 2, 8] {
        opts.active_rows = Some(rows);
        assert!(opts.check().is_ok());
    }
    for rows in [0, 9, usize::MAX] {
        opts.active_rows = Some(rows);
        assert!(opts.check().is_err());
    }
    opts.active_rows = None;
    assert!(opts.check().is_ok());
}

#[test]
fn refilling_teams_fit_the_live_slot_floor_without_discounting_the_whole_window() {
    use crate::native_engine::strict_int4::projection::int4_prefill_team_workspace_bytes;
    for snapshot in [false, true] {
        let (mut options, mut args) = parsed(&["--cohort-rows", "64", "--prefill-rows", "4", "--compute-threads", "4"]);
        args.context_tokens = 4096;
        if snapshot {
            args.source_dir = None; args.source_manifest = None;
            args.snapshot = Some("independently-pinned.int4snap".into());
            args.expected_model_sha256 = Some("ab".repeat(32));
        }
        let full = options.validate(&args).unwrap();
        assert!(full.window.common.minimum_memory_bytes <= 65536 * MIB);
        options.active_rows = Some(2);
        let refill = options.validate(&args).unwrap();
        let native = Int4MemoryRequirement::for_cohort(&[args.context_tokens; 2], args.group_width).unwrap();
        let prefill = refill.window.common.prefill.unwrap();
        assert_eq!(refill.window.generation.max_native_payload_bytes,
            native.kv_bytes + native.rope_bytes + native.scratch_payload_bound + prefill.validate().unwrap());
        assert_eq!(refill.window.generation.max_sampler_payload_bytes, 2 * SAMPLER_BYTES);
        assert_eq!(full.window.generation.max_sampler_payload_bytes, 64 * SAMPLER_BYTES);
        assert_eq!(refill.window.common.compute.workspace_bytes,
            int4_prefill_team_workspace_bytes(4, args.group_width, 4).unwrap());
        assert_eq!(full.window.common.compute.workspace_bytes,
            int4_prefill_team_workspace_bytes(4, args.group_width, 64).unwrap());
        assert_eq!(refill.window.generation.max_output_payload_bytes, full.window.generation.max_output_payload_bytes);
        assert_eq!(refill.window.generation.native.max_forward_positions, full.window.generation.native.max_forward_positions);
        assert_eq!(refill.window.generation.native.max_attention_pairs, full.window.generation.native.max_attention_pairs);
        assert_eq!(refill.window.generation.native.max_projection_work, full.window.generation.native.max_projection_work);
        assert_eq!(refill.window.common.preparation_bytes, full.window.common.preparation_bytes);
        assert_eq!(refill.window.common.max_prompt_tokens, full.window.common.max_prompt_tokens);
        assert_eq!(refill.window.result_bytes, full.window.result_bytes);
        assert_eq!(refill.frame_bytes, full.frame_bytes);
        assert_eq!(refill.window.common.snapshot_pin.is_some(), snapshot);
        let floor = refill.window.common.minimum_memory_bytes.div_ceil(MIB);
        assert!(floor < full.window.common.minimum_memory_bytes.div_ceil(MIB));
        args.memory_mib = floor;
        // The old validator rejected this valid request while first pricing
        // all 64 live slots, before replacing that quote with two active slots.
        let admitted = options.validate(&args).unwrap();
        assert_eq!(admitted.window.common.minimum_memory_bytes, refill.window.common.minimum_memory_bytes);
        let mut full_options = options; full_options.active_rows = None;
        assert!(matches!(full_options.validate(&args), Err(CandidateError::Arguments)));
        args.memory_mib -= 1;
        let mut output = Vec::new();
        assert_eq!(options.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}

#[test]
fn invalid_corpus_teams_refuse_before_private_input_or_publication() {
    for threads in ["0", "65"] {
        let (options, args) = parsed(&["--compute-threads", threads, "--prefill-rows", "4", "--active-rows", "2"]);
        let mut output = Vec::new();
        assert_eq!(options.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn stale_corpus_team_admission_refuses_even_when_total_memory_is_unchanged() {
    for axis in 0..2 {
        let (options, args) = parsed(&["--compute-threads", "4", "--prefill-rows", "4", "--active-rows", "2"]);
        let mut quote = options.validate(&args).unwrap();
        match axis { 0 => quote.window.common.compute.threads = 2, _ => quote.window.common.compute.workspace_bytes -= 1 }
        let mut output = Vec::new();
        assert_eq!(runtime::execute(args, options, quote, &mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}
