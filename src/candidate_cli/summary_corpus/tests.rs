//! Complete-document policy, early IO refusal and the three summary modes.
use super::*;
use std::io;

fn parsed(flags: &[&str]) -> Result<SummaryCorpusCommand, clap::Error> {
    let mut argv = vec!["summarize-corpus", "--model", "private-never-opened.fnlpq", "--memory-mib", "65536"];
    argv.extend_from_slice(flags);
    SummaryCorpusCommand::from_matches(&definition().try_get_matches_from(argv)?)
}
fn command(flags: &[&str]) -> SummaryCorpusCommand { parsed(flags).unwrap() }
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused summary read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused summary published output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused summary flushed output"); }
}

#[test]
fn root_routes_owned_summary_population_with_exact_union_as_default() {
    let matches = crate::candidate_cli::definition().try_get_matches_from([
        "candidate", "summarize-corpus", "--model", "never-opened", "--memory-mib", "65536",
    ]).unwrap();
    assert!(matches!(CandidateCommand::from_matches(&matches).unwrap(), CandidateCommand::SummaryCorpus(_)));
    let selected = command(&["--summary-bullets", "23"]).admit().unwrap();
    assert_eq!(selected.config.aggregation.max_bullets, 23);
    assert_eq!(selected.document.summary_mode(), "exact_bullet_evidence_union");
    assert_eq!(selected.document.execution(), INT8_CORPUS_SUMMARY_EXECUTION);
    assert!(selected.config.synthesis.is_none());
    assert_eq!(selected.memory.max_output_tokens, 0);
    for flags in [vec!["--question", "private"], vec!["--task", "answer"], vec!["--seed", "1"],
        vec!["--store-results"], vec!["--max-selected-rows", "32"],
        vec!["--cohort-chunks", "2", "--prefill-rows", "4"],
        vec!["--synthesize-summary", "--summary-bullets", "4"],
        vec!["--synthesize-summary", "--reduce-summary"], vec!["--hierarchical-summary"],
        vec!["--summary-max-passes", "4"]] {
        assert!(parsed(&flags).is_err(), "{flags:?}");
    }
}

#[test]
fn source_synthesis_and_reducer_limits_are_distinct_nonrenewable_authorities() {
    let exact = command(&[]).admit().unwrap();
    let flat = command(&["--synthesize-summary", "--synthesis-bullets", "3"]).admit().unwrap();
    let tree = command(&["--synthesize-summary", "--hierarchical-summary",
        "--summary-max-levels", "5", "--summary-max-passes", "6"]).admit().unwrap();
    assert_eq!(flat.config.options.max_bullets, SummaryOptions::default().max_bullets);
    assert_eq!(flat.config.synthesis_options.max_bullets, 3);
    assert_eq!(exact.config.summary_scan_reservation(), exact.config.aggregation.aggregation.max_scan_steps);
    assert_eq!(exact.config.synthesis_verification_reservation().max_scan_steps, 0);
    for selected in [&flat, &tree] {
        assert_eq!(selected.config.max_model_work, exact.config.max_model_work);
        assert_eq!(selected.config.max_mask_visits, exact.config.max_mask_visits);
        assert_eq!(selected.transport.max_work, exact.transport.max_work);
        assert_eq!(selected.config.mapping.max_model_work, exact.config.mapping.max_model_work);
        assert_eq!(selected.config.summary_scan_reservation(), 0);
        assert_eq!(selected.config.synthesis_verification_reservation(),
            selected.config.synthesis.unwrap().verification);
        let calls = selected.config.mapping.chunks.max_chunks + selected.config.continuation_passes();
        let per = selected.config.source_verification_reservation().unwrap();
        assert_eq!(per.max_fields, selected.config.planning.source.verification.max_fields * calls);
        assert_eq!(per.max_matches, selected.config.planning.source.verification.max_matches * calls);
        assert_eq!(per.max_scan_steps, selected.config.planning.source.verification.max_scan_steps * calls as u64);
        assert_eq!(selected.memory.max_output_tokens,
            calls as u64 * u64::from(selected.config.budget.max_output_tokens));
    }
    assert_eq!(flat.config.continuation_passes(), 1);
    assert_eq!(tree.config.continuation_passes(), 6);
}

#[test]
fn incomplete_unknown_duplicate_and_invalid_options_refuse() {
    assert_eq!(parse_options(None).unwrap(), SummaryOptions::default());
    let valid = r#"{"max_bullets":3,"max_bullet_scalars":128,"max_citations_per_bullet":2,"max_quote_scalars":64}"#;
    let options = parse_options(Some(valid)).unwrap();
    let selected = command(&["--synthesize-summary", "--synthesis-bullets", "5"])
        .admit_options(options).unwrap();
    assert_eq!(selected.config.options, options);
    assert_eq!(selected.config.synthesis_options.max_bullets, 5);
    assert_eq!(selected.config.synthesis_options.max_quote_scalars, 64);
    for invalid in ["{}", "null", "[]", r#"{"max_bullets":3}"#,
        r#"{"max_bullets":3,"max_bullet_scalars":128,"max_citations_per_bullet":2,"max_quote_scalars":64,"task":"ner"}"#,
        r#"{"max_bullets":3,"max_bullets":4,"max_bullet_scalars":128,"max_citations_per_bullet":2,"max_quote_scalars":64}"#,
        r#"{"max_bullets":0,"max_bullet_scalars":128,"max_citations_per_bullet":2,"max_quote_scalars":64}"#] {
        assert!(parse_options(Some(invalid)).is_err(), "{invalid}");
    }
}

#[test]
fn invalid_work_evidence_or_transport_refuses_before_private_io() {
    for flags in [vec!["--max-chunks", "0"], vec!["--max-line-bytes", "1024"],
        vec!["--max-document-forward-positions", "0"], vec!["--max-document-mask-node-visits", "1"],
        vec!["--max-forward-positions", "1"], vec!["--max-run-mask-node-visits", "1"],
        vec!["--max-run-source-fields", "1"], vec!["--max-run-source-matches", "1"],
        vec!["--max-run-source-scan-steps", "1"], vec!["--max-run-summary-scan-steps", "1"],
        vec!["--synthesize-summary", "--max-run-synthesis-fields", "1"],
        vec!["--synthesize-summary", "--max-run-synthesis-matches", "1"],
        vec!["--synthesize-summary", "--max-run-synthesis-scan-steps", "1"],
        vec!["--synthesize-summary", "--max-synthesis-evidence-segments", "0"],
        vec!["--synthesize-summary", "--max-summary-evidence-bytes", "0"],
        vec!["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "257"],
        vec!["--summary-bullets", "0"], vec!["--max-summary-citations", "0"],
        vec!["--options", "-"], vec!["--max-total-output-bytes", "1"]] {
        let mut diagnostics = Vec::new();
        assert_eq!(command(&flags).run_owned(NoIo, NoIo, &mut diagnostics),
            ErrorCode::Usage.as_process_exit(), "{flags:?}");
        let text = String::from_utf8(diagnostics).unwrap();
        assert!(text.contains("int8_summary_corpus_options"));
        assert!(!text.contains("private-never-opened"));
    }
}

#[test]
fn compact_continuations_use_full_evidence_bounds_with_one_document_operation() {
    for flags in [&[][..], &["--synthesize-summary"][..],
        &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]] {
        let mut compact_flags = flags.to_vec();
        compact_flags.extend(["--input-encoding", "safe-bpe-v1", "--compute-threads", "4", "--prefill-rows", "7"]);
        let byte = command(flags).admit().unwrap();
        let compact = command(&compact_flags).admit().unwrap();
        let UntrustedEncoding::SafeBpeV1(call) = &compact.document.encoding else { panic!("compact policy"); };
        let bytes = if flags.is_empty() { compact.config.mapping.chunks.max_chunk_bytes } else {
            compact.config.planning.max_input_bytes
        };
        assert_eq!(call.max_input_bytes, bytes);
        assert!(compact.document.encoding_work.is_some());
        assert_eq!(compact.config.budget, byte.config.budget);
        assert_eq!(compact.config.max_model_work, byte.config.max_model_work);
        assert_eq!(compact.config.max_verification, byte.config.max_verification);
        assert_eq!(compact.memory, byte.memory);
        assert!(validate_peak(&compact).unwrap() > validate_peak(&byte).unwrap());
    }
    for flags in [vec!["--max-total-tokenizer-input-bytes", "1"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-input-bytes", "1"]] {
        assert!(command(&flags).admit().is_err());
    }
}

#[test]
fn complete_frontier_is_priced_and_same_geometry_policy_drift_refuses() {
    let selected = command(&["--max-requests", "30"]).admit().unwrap();
    assert_eq!(selected.transport.max_output_bytes + 34 * FRAME_ALLOWANCE, selected.output_bytes);
    assert_eq!(selected.transport.max_output_line_bytes,
        selected.config.mapping.reduction.max_result_bytes + FRAME_ALLOWANCE as usize);
    let peak = validate_peak(&selected).unwrap();
    let mut too_small = command(&[]);
    too_small.document.host.memory_mib = (peak - 1) / MIB;
    assert!(too_small.admit().is_err());
    let mut changed = command(&["--synthesize-summary", "--hierarchical-summary"]).admit().unwrap();
    let original = changed.memory;
    changed.config.hierarchy.as_mut().unwrap().max_tokenizer_calls -= 1;
    assert_eq!(changed.memory, original);
    assert_eq!(validate_peak(&changed), Err(CandidateError::Arguments));
}

#[test]
fn selected_discovery_composes_with_each_summary_mode_and_compact_encoding() {
    use crate::tasks::source_planning::quantized::long::{
        summary::INT8_CORPUS_SUMMARY_COHORT_EXECUTION,
        cohort::{COHORT_ENVELOPE_BYTES,
            synthesis::{INT8_SYNTHESIS_COHORT_EXECUTION, INT8_HIERARCHY_COHORT_EXECUTION}},
    };
    for mode in 0..3 {
        for encoding in ["byte-fallback", "safe-bpe-v1"] {
            let mut flags = vec!["--cohort-chunks", "2", "--max-selected-rows", "4096",
                "--compute-threads", "4", "--input-encoding", encoding];
            if mode != 0 { flags.push("--synthesize-summary"); }
            if mode == 2 { flags.extend(["--hierarchical-summary", "--summary-max-passes", "4"]); }
            let cmd = command(&flags);
            let selected = cmd.admit().unwrap();
            cmd.validate_selection(&selected).unwrap();
            assert_eq!(selected.config.mapping.reduction.map_batch_chunks, 2);
            assert_eq!(selected.selected.unwrap().max_rows_per_step, 4096);
            assert_eq!(selected.cohort.unwrap().document, selected.memory);
            assert_eq!(selected.document.shared.compute,
                selected.document.common.compute.admit_cohort_rows(2).unwrap());
            assert_eq!(selected.memory.max_output_bytes,
                selected.config.max_result_bytes() + COHORT_ENVELOPE_BYTES);
            assert_eq!(selected.transport.max_output_line_bytes as u64,
                selected.memory.max_output_bytes + FRAME_ALLOWANCE);
            assert_eq!(selected.execution(), match mode {
                0 => INT8_CORPUS_SUMMARY_COHORT_EXECUTION,
                1 => INT8_SYNTHESIS_COHORT_EXECUTION,
                _ => INT8_HIERARCHY_COHORT_EXECUTION,
            });
            assert!(selected.document.prefill.is_none());
            assert_eq!(selected.document.encoding_work.is_some(), encoding == "safe-bpe-v1");
            assert_eq!(selected.config.max_model_work,
                command(&[]).admit().unwrap().config.max_model_work);
        }
    }
}

#[test]
fn explicit_single_chunk_cohort_preserves_its_execution_and_selection_authority() {
    let one = command(&["--cohort-chunks", "1"]);
    let mut selected = one.admit().unwrap();
    assert!(selected.cohort.is_some());
    assert_eq!(selected.selected.unwrap().max_rows_per_step,
        crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE);
    one.validate_selection(&selected).unwrap();
    assert_ne!(selected.execution(), selected.document.execution());
    selected.selected = None;
    assert_eq!(one.validate_selection(&selected), Err(CandidateError::Arguments));
    assert_eq!(validate_peak(&selected), Err(CandidateError::Arguments));
}

#[test]
fn invalid_selected_rows_geometry_or_simultaneous_memory_refuses_before_io() {
    for flags in [
        vec!["--cohort-chunks", "0"], vec!["--cohort-chunks", "65"],
        vec!["--cohort-chunks", "3", "--max-chunks", "2"],
        vec!["--cohort-chunks", "2", "--max-selected-rows", "0"],
        vec!["--cohort-chunks", "2", "--max-selected-rows", "166145"],
        vec!["--cohort-chunks", "2", "--compute-threads", "0"],
        vec!["--cohort-chunks", "2", "--compute-threads", "65"],
    ] {
        let mut diagnostics = Vec::new();
        assert_eq!(command(&flags).run_owned(NoIo, NoIo, &mut diagnostics),
            ErrorCode::Usage.as_process_exit(), "{flags:?}");
    }
    let flags = ["--cohort-chunks", "2", "--compute-threads", "4"];
    let peak = validate_peak(&command(&flags).admit().unwrap()).unwrap();
    let mut too_small = command(&flags);
    too_small.document.host.memory_mib = (peak - 1) / MIB;
    assert!(too_small.admit().is_err());
}

#[test]
fn same_geometry_selection_drift_and_short_cohort_quotes_refuse() {
    let flags = ["--cohort-chunks", "2", "--max-selected-rows", "4096", "--compute-threads", "4"];
    for field in 0..8 {
        let cmd = command(&flags);
        let mut selected = cmd.admit().unwrap();
        match field {
            0 => selected.selected.as_mut().unwrap().max_rows_per_step -= 1,
            1 => selected.cohort.as_mut().unwrap().cohort.workspace_bytes -= 1,
            2 => selected.memory.document_workspace_bytes -= 1,
            3 => selected.memory.output_reservation_bytes -= 1,
            4 => selected.document.shared.compute.workspace_bytes -= 1,
            5 => selected.config.mapping.reduction.map_batch_chunks -= 1,
            6 => selected.document.mapping.reduction.map_batch_chunks -= 1,
            _ => selected.cohort = None,
        }
        // Selected-row caps can share a memory shape; the original command
        // identity still authenticates the exact row-selection policy.
        assert!(cmd.validate_selection(&selected).is_err()
            || validate_peak(&selected).is_err(), "field {field}");
    }
}
