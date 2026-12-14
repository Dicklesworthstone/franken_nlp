//! Immutable retained-summary policy and refusal before private IO.
use super::*;
use std::io;
use crate::{candidate_cli::CandidateCommand, jobs::{JobInputMemory, JobWork},
    tokenizer::untrusted::UntrustedEncoding};

fn argv(operation: &str) -> Vec<String> {
    ["summarize-job", operation, "--model", "private-model.fnlpq", "--memory-mib", "131072",
        "--job-dir", "private-job", "--key-file", "private-key", "--limits", "private-limits",
        "--job-id", "0123456789abcdef0123456789abcdef", "--store-results"]
        .into_iter().map(str::to_owned).collect()
}
fn parsed(operation: &str, flags: &[&str]) -> SummaryDocumentJobCommand {
    let mut words = argv(operation); words.extend(flags.iter().map(|word| (*word).to_owned()));
    SummaryDocumentJobCommand::from_matches(&definition().try_get_matches_from(words).unwrap()).unwrap()
}
fn lifetime(document: &SummaryDocumentLimits) -> JobLimits {
    let per = document.mapping.max_model_work;
    JobLimits { max_items: 3, max_id_bytes: 128,
        max_input_bytes_per_item: document.common.max_input_bytes + 4096,
        max_snapshot_bytes: 4 * MIB, max_result_bytes: document.mapping.reduction.max_result_bytes,
        max_spool_bytes: 256 * MIB, max_materialized_bytes: 256 * MIB, max_journal_bytes: 64 * MIB,
        max_attempts: 6, max_work: JobWork { model: per.checked_add(per).unwrap(),
            mask_node_visits: document.mapping.max_mask_visits * 2 } }
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused summary job read input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused summary job published"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused summary job flushed"); }
}

#[test]
fn root_start_resume_and_summary_modes_keep_explicit_retention() {
    for operation in ["start", "resume"] {
        let mut words = vec!["candidate".to_owned()]; words.extend(argv(operation));
        let matches = crate::candidate_cli::definition().try_get_matches_from(words).unwrap();
        assert!(matches!(CandidateCommand::from_matches(&matches).unwrap(), CandidateCommand::SummaryDocumentJob(_)));
        let selected = parsed(operation, &["population.ndjson", "--options", "summary-options.json",
            "--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4",
            "--input-encoding", "safe-bpe-v1", "--compute-threads", "4", "--prefill-rows", "7"]);
        let document = selected.args.validate().unwrap();
        assert_eq!(selected.mode.name(), operation);
        assert_eq!(selected.args.input, PathBuf::from("population.ndjson"));
        assert_eq!(document.hierarchy.unwrap().max_passes, 4);
        assert_eq!(document.shared.compute.threads, 4);
        assert_eq!(document.prefill.unwrap().max_batch_rows, 7);
        assert!(matches!(document.encoding, UntrustedEncoding::SafeBpeV1(_)));
        assert!(document.encoding_work.is_some());
    }
    assert!(matches!(parsed("resume", &["--discard-uncommitted-tail"]).mode,
        RunMode::Resume { discard_uncommitted: true }));
    for flags in [vec!["--question", "private"], vec!["--synthesize-summary", "--summary-bullets", "3"],
        vec!["--hierarchical-summary"], vec!["--max-run-source-fields", "100"],
        vec!["--discard-uncommitted-tail"]] {
        let mut words = argv("start"); words.extend(flags.into_iter().map(str::to_owned));
        assert!(definition().try_get_matches_from(words).is_err());
    }
}

#[test]
fn each_verification_pool_and_reducer_reservation_is_bound_to_all_durable_attempts() {
    for flags in [&[][..], &["--synthesize-summary"][..],
        &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]] {
        let selected = parsed("resume", flags);
        let document = selected.args.validate().unwrap(); let fixed = lifetime(&document);
        let limits = selected.args.lifetime_limits(document, fixed, SummaryOptions::default()).unwrap();
        let config = limits.config;
        assert_eq!(config.max_model_work, fixed.max_work.model);
        assert_eq!(config.max_mask_visits, fixed.max_work.mask_node_visits);
        let native = config.source_verification_reservation().unwrap();
        let synth = config.synthesis_verification_reservation();
        assert_eq!(config.max_verification,
            verification_lifetime(native, fixed.max_attempts).unwrap());
        assert_eq!(config.max_synthesis_verification,
            verification_lifetime(synth, fixed.max_attempts).unwrap());
        assert_eq!(config.max_summary_scan_steps, config.summary_scan_reservation() * fixed.max_attempts);
        assert_eq!(limits.memory.document.max_output_bytes, config.max_result_bytes());
        if config.synthesis.is_none() {
            assert_eq!(limits.memory.document.max_output_tokens, 0);
            assert_eq!(config.max_synthesis_verification.max_scan_steps, 0);
        } else {
            let calls = config.mapping.chunks.max_chunks + config.continuation_passes();
            assert_eq!(limits.memory.document.max_output_tokens,
                calls as u64 * u64::from(config.budget.max_output_tokens));
            assert_eq!(config.max_summary_scan_steps, 0);
        }
    }
    assert!(verification_lifetime(GroundingBudget {
        max_fields: usize::MAX, max_matches: 1, max_scan_steps: 1 }, 2).is_err());
}

#[test]
fn storage_mode_and_options_refuse_before_private_configuration_or_model_io() {
    for fault in 0..5 {
        let mut selected = parsed("start", &[]);
        match fault {
            0 => selected.args.storage.store_results = false,
            1 => selected.args.storage.job_dir = PathBuf::from("-"),
            2 => selected.args.storage.key_file = PathBuf::new(),
            3 => selected.args.document.host.max_input_bytes = 0,
            _ => selected.args.storage.max_stream_mib = u64::MAX,
        }
        let mut diagnostics = Vec::new();
        assert_eq!(selected.run_owned(NoIo, &mut NoIo, &mut diagnostics), ErrorCode::Usage.as_process_exit());
        let report: serde_json::Value = serde_json::from_slice(&diagnostics).unwrap();
        assert_eq!(report["status"], "error");
        assert_eq!(report["durable_progress_may_exist"], true);
        let text = String::from_utf8(diagnostics).unwrap();
        for private in ["private-model", "private-key", "private-job", "private-limits"] {
            assert!(!text.contains(private));
        }
    }
}

#[test]
fn retained_replay_prices_encoded_envelopes_without_increasing_native_lifetime() {
    let ordinary = parsed("resume", &["--synthesize-summary"]);
    let saved = parsed("resume", &["--synthesize-summary", "--use-retained-input",
        "--max-retained-input-mib", "8"]);
    saved.args.storage.input_retention.validate(saved.mode, &saved.args.input).unwrap();
    let d = ordinary.args.validate().unwrap(); let fixed = lifetime(&d);
    let original = ordinary.args.lifetime_limits(d, fixed, SummaryOptions::default()).unwrap();
    let retained = saved.args.lifetime_limits(saved.args.validate().unwrap(), fixed, SummaryOptions::default()).unwrap();
    assert_eq!(retained.config.max_model_work, original.config.max_model_work);
    assert_eq!(retained.config.max_mask_visits, original.config.max_mask_visits);
    assert_eq!(retained.config.max_verification, original.config.max_verification);
    assert_eq!(retained.config.max_synthesis_verification, original.config.max_synthesis_verification);
    assert_eq!(saved.args.storage.input_retention.input_memory().unwrap(), JobInputMemory::RetainedRecord);
    assert!(retained.memory.population_buffer_bytes > 0);
    assert!(retained.memory.document.input_bytes >= retained.memory.population_buffer_bytes);
    assert!(retained.execution_bytes <= retained.minimum_memory_bytes);
}

#[test]
fn changing_result_caps_or_native_lifetime_cannot_hide_behind_population_size() {
    let selected = parsed("start", &[]);
    let document = selected.args.validate().unwrap(); let mut fixed = lifetime(&document);
    fixed.max_result_bytes = document.mapping.reduction.max_result_bytes - 1;
    assert!(selected.args.lifetime_limits(document, fixed, SummaryOptions::default()).is_err());
    let document = selected.args.validate().unwrap(); let mut fixed = lifetime(&document);
    fixed.max_work.mask_node_visits = document.mapping.max_mask_visits - 1;
    assert!(selected.args.lifetime_limits(document, fixed, SummaryOptions::default()).is_err());
    let document = selected.args.validate().unwrap(); let mut fixed = lifetime(&document);
    fixed.max_work.model.forward_positions = document.mapping.max_model_work.forward_positions - 1;
    assert!(selected.args.lifetime_limits(document, fixed, SummaryOptions::default()).is_err());
}

#[test]
fn durable_cohorts_cover_all_modes_and_input_lifetimes_with_independent_workers() {
    use crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES;
    for operation in ["start", "resume"] {
        for mode in 0..3 {
            let mut flags = vec!["--cohort-chunks", "3", "--max-selected-rows", "4096",
                "--compute-threads", "4", "--input-encoding", "safe-bpe-v1"];
            if mode > 0 { flags.push("--synthesize-summary"); }
            if mode == 2 { flags.extend(["--hierarchical-summary", "--summary-max-passes", "4"]); }
            if operation == "resume" { flags.extend(["--use-retained-input", "--max-retained-input-mib", "8"]); }
            else { flags.extend(["--spool-input", "--max-retained-input-mib", "8"]); }
            let selected = parsed(operation, &flags);
            selected.args.storage.input_retention.validate(selected.mode, &selected.args.input).unwrap();
            let document = selected.args.validate().unwrap(); let mut fixed = lifetime(&document);
            fixed.max_result_bytes += COHORT_ENVELOPE_BYTES as usize;
            let limits = selected.args.lifetime_limits(document, fixed, SummaryOptions::default()).unwrap();
            let cohort = limits.cohort.unwrap();
            assert_eq!(limits.config.mapping.reduction.map_batch_chunks, 3);
            assert_eq!(limits.document.shared.compute.threads, 4);
            assert_eq!(limits.selected.unwrap().max_rows_per_step, 4096);
            assert!(limits.document.prefill.is_none());
            assert_eq!(cohort.document, limits.memory.document);
            assert_eq!(cohort.population_buffer_bytes, limits.memory.population_buffer_bytes);
            assert_eq!(cohort.document.max_output_bytes, limits.config.max_result_bytes() + COHORT_ENVELOPE_BYTES);
            assert_eq!(limits.config.max_model_work, fixed.max_work.model);
            assert_eq!(limits.config.max_mask_visits, fixed.max_work.mask_node_visits);
            assert_ne!(limits.execution(), limits.document.execution());
            assert_eq!(limits.document.shared.compute,
                limits.document.common.compute.admit_cohort_rows(3).unwrap());
        }
    }
}

#[test]
fn invalid_cohort_selections_and_unfunded_envelopes_refuse_before_private_io() {
    for flags in [vec!["--cohort-chunks", "0"], vec!["--cohort-chunks", "65"],
        vec!["--cohort-chunks", "4", "--max-chunks", "3"],
        vec!["--cohort-chunks", "3", "--max-selected-rows", "0"],
        vec!["--cohort-chunks", "3", "--max-selected-rows", "166145"]] {
        let command = parsed("start", &flags);
        let mut diagnostics = Vec::new();
        assert_eq!(command.run_owned(NoIo, &mut NoIo, &mut diagnostics), ErrorCode::Usage.as_process_exit());
    }
    for flags in [vec!["--max-selected-rows", "4096"],
        vec!["--cohort-chunks", "3", "--prefill-rows", "4"]] {
        let mut words = argv("start"); words.extend(flags.into_iter().map(str::to_owned));
        assert!(definition().try_get_matches_from(words).is_err());
    }
    let command = parsed("start", &["--cohort-chunks", "3"]);
    let document = command.args.validate().unwrap(); let fixed = lifetime(&document);
    assert_eq!(command.args.selected_rows().unwrap().unwrap().max_rows_per_step,
        crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE);
    assert!(command.args.lifetime_limits(document, fixed, SummaryOptions::default()).is_err());
}
