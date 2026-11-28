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
        vec!["--store-results"], vec!["--cohort-chunks", "2"],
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
