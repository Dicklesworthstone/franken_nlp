//! Public configuration and complete pre-IO admission; native behavior remains
//! covered by the existing document processor and artifact-dependent gates.
use super::*;
use std::io;

fn parsed(task: &str, flags: &[&str]) -> Result<SourceDocumentCorpusCommand, clap::Error> {
    let mut argv = vec![task, "--model", "private-never-opened.fnlpq", "--memory-mib", "65536"];
    argv.extend_from_slice(flags);
    let definition = definitions().into_iter().find(|command| command.get_name() == task).unwrap();
    SourceDocumentCorpusCommand::from_matches(task, &definition.try_get_matches_from(argv)?)
}
fn command(task: &str, flags: &[&str]) -> SourceDocumentCorpusCommand { parsed(task, flags).unwrap() }
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused corpus read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused corpus published output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused corpus flushed output"); }
}

#[test]
fn root_routes_both_complete_source_populations_with_independent_defaults() {
    for task in ["ner-corpus", "keyphrases-corpus"] {
        let matches = crate::candidate_cli::definition().try_get_matches_from([
            "candidate", task, "--model", "never-opened", "--memory-mib", "65536",
        ]).unwrap();
        assert!(matches!(CandidateCommand::from_matches(&matches).unwrap(), CandidateCommand::SourceDocumentCorpus(_)));
        let a = command(task, &[]).admit().unwrap();
        assert!(matches!(a.config.reduction, SourceDocumentReduction::Independent));
        assert_eq!(a.config.mapping.chunks.max_input_bytes, 1_048_576);
        assert_eq!(a.transport.max_document_bytes, a.config.mapping.chunks.max_input_bytes);
        assert_eq!(a.shared.compute.threads, 1); assert!(a.prefill.is_none());
        assert_eq!(a.encoding, UntrustedEncoding::ByteFallback); assert!(a.encoding_work.is_none());
        assert!(a.common.input.as_os_str() == "-");
    }
}

#[test]
fn reducers_are_task_specific_and_final_top_k_never_changes_native_options() {
    let n = command("ner-corpus", &["--reduce-entities", "--max-entity-proposals", "31"]).admit().unwrap();
    let SourceDocumentReduction::Entities(e) = n.config.reduction else { panic!("entity union"); };
    assert_eq!(e.max_proposals, 31);
    assert_eq!(n.config.reduction.scan_reservation(), e.max_scan_work);
    let k = command("keyphrases-corpus", &["--reduce-keyphrases", "--document-keyphrases", "3"]).admit().unwrap();
    let SourceDocumentReduction::Keyphrases(e) = k.config.reduction else { panic!("keyphrase ranking"); };
    assert_eq!(e.max_phrases, 3);
    let SourceMapTask::Keyphrases(native) = k.config.task else { panic!("native keyphrases"); };
    assert_eq!(native.max_phrases, KeyphraseOptions::default().max_phrases);
    for (task, flags) in [("ner-corpus", vec!["--reduce-keyphrases"]),
        ("keyphrases-corpus", vec!["--reduce-entities"]),
        ("ner-corpus", vec!["--reduce-entities", "--max-entity-proposals", "0"]),
        ("keyphrases-corpus", vec!["--reduce-keyphrases", "--document-keyphrases", "0"])] {
        assert!(command(task, &flags).admit().is_err(), "{task} {flags:?}");
    }
    for flags in [vec!["--reduce-entities", "--reduce-keyphrases"], vec!["--max-entity-proposals", "10"],
        vec!["--document-keyphrases", "10"], vec!["--seed", "1"], vec!["--task", "summarize"],
        vec!["--defaults", "private.json"], vec!["--store-results"], vec!["--selected-rows", "4"]] {
        assert!(parsed("ner-corpus", &flags).is_err(), "{flags:?}");
    }
}

#[test]
fn all_document_and_population_authorities_remain_independent() {
    let a = command("ner-corpus", &[]).admit().unwrap();
    assert_eq!(a.config.mapping.max_model_work.forward_positions, 262_144);
    assert_eq!(a.config.max_model_work.forward_positions, 16_777_216);
    assert_eq!(a.config.mapping.mask_visits_per_chunk, 1_000_000_000);
    assert_eq!(a.config.mapping.max_mask_visits, 64_000_000_000);
    assert_eq!(a.config.max_mask_visits, 128_000_000_000_000);
    assert_eq!(a.config.verification_reservation().unwrap().max_fields,
        a.config.planning.source.verification.max_fields * a.config.mapping.chunks.max_chunks);
    for flags in [vec!["--max-forward-positions", "1"], vec!["--max-projected-logits", "1"],
        vec!["--max-attention-pairs", "1"], vec!["--max-dot-products", "1"],
        vec!["--max-multiply-accumulates", "1"], vec!["--max-run-mask-node-visits", "1"],
        vec!["--max-run-source-fields", "1"], vec!["--max-run-source-matches", "1"],
        vec!["--max-run-source-scan-steps", "1"],
        vec!["--reduce-entities", "--max-run-reduction-scan-work", "1"]] {
        assert!(command("ner-corpus", &flags).admit().is_err(), "{flags:?}");
    }
}

#[test]
fn compact_encoding_has_one_declared_invocation_ledger_and_all_schedules_are_admitted() {
    for task in ["ner-corpus", "keyphrases-corpus"] {
        for width in ["1", "2", "64"] {
            for rows in [None, Some("4")] {
                let mut flags = vec!["--input-encoding", "safe-bpe-v1", "--compute-threads", width];
                if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
                let a = command(task, &flags).admit().unwrap();
                assert_eq!(a.shared.compute.threads, width.parse::<usize>().unwrap());
                assert_eq!(a.prefill.is_some(), rows.is_some());
                let total = a.encoding_work.unwrap();
                assert_eq!(total.max_input_bytes, 64 * MIB);
                assert_eq!(total.max_output_tokens, 4 * MIB);
                assert!(a.memory.encoding_workspace_bytes > 1024);
                assert_eq!(a.memory.encoding_workspace_bytes, encoding_workspace(&a.encoding, Some(total)).unwrap());
            }
        }
    }
    for flags in [vec!["--max-total-tokenizer-input-bytes", "1024"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-checks", "1"],
        vec!["--compute-threads", "0"], vec!["--compute-threads", "65"], vec!["--prefill-rows", "0"]] {
        assert!(command("ner-corpus", &flags).admit().is_err(), "{flags:?}");
    }
}

#[test]
fn full_memory_quote_includes_staging_frontier_encoding_output_and_workers() {
    let a = command("ner-corpus", &["--input-encoding", "safe-bpe-v1", "--compute-threads", "4",
        "--prefill-rows", "4", "--max-requests", "30"]).admit().unwrap();
    assert_eq!(a.transport.max_output_bytes + 34 * FRAME_ALLOWANCE, a.output_bytes);
    assert_eq!(a.transport.max_output_line_bytes, a.config.mapping.reduction.max_result_bytes + FRAME_ALLOWANCE as usize);
    assert_eq!(a.memory.document_workspace_bytes, a.config.workspace_bytes(a.reduction_reserve_bytes).unwrap());
    assert_eq!(a.memory.max_output_tokens,
        a.config.mapping.chunks.max_chunks as u64 * u64::from(a.config.budget.max_output_tokens));
    assert_eq!(a.memory.output_reservation_bytes,
        a.memory.max_output_bytes * 4 + a.memory.max_output_tokens * 8 + 4096);
    for axis in 0..8 {
        let mut changed = command("ner-corpus", &["--input-encoding", "safe-bpe-v1", "--compute-threads", "4"])
            .admit().unwrap();
        match axis { 0 => changed.memory.input_bytes -= 1, 1 => changed.memory.document_workspace_bytes -= 1,
            2 => changed.memory.encoding_workspace_bytes -= 1, 3 => changed.memory.output_reservation_bytes -= 1,
            4 => changed.memory.max_output_tokens -= 1, 5 => changed.memory.workspace_bytes -= 1,
            6 => changed.shared.compute.workspace_bytes -= 1,
            _ => changed.shared.memory_bytes = validate_peak(&changed).unwrap() - 1 }
        assert_eq!(validate_peak(&changed), Err(CandidateError::Arguments), "axis {axis}");
    }
}

#[test]
fn invalid_resource_or_task_settings_refuse_before_private_io_and_output() {
    for task in ["ner-corpus", "keyphrases-corpus"] {
        for flags in [vec!["--max-chunks", "0"], vec!["--max-chunks", "257"],
            vec!["--max-line-bytes", "1"], vec!["--max-total-output-bytes", "1"],
            vec!["--max-document-forward-positions", "0"], vec!["--reduction-reserve-mib", "0"],
            vec!["--options", "-"], vec!["--max-map-result-bytes", "1"]] {
            let exit = command(task, &flags).run_owned(NoIo, NoIo, &mut Vec::new());
            assert_eq!(exit, ErrorCode::Usage.as_process_exit(), "{task} {flags:?}");
        }
    }
}

#[test]
fn option_files_cannot_replace_task_identity_limits_or_duplicate_fields() {
    let ner = command("ner-corpus", &[]);
    let options = serde_json::to_string(&NerOptions::default()).unwrap();
    assert!(ner.parse_options(Some(&options)).is_ok());
    for raw in ["{}", "{\"types\":[],\"types\":[]}", "{\"task\":\"keyphrases\"}",
        "{\"max_model_work\":0}", "{\"instruction\":\"private sentinel\"}"] {
        assert!(ner.parse_options(Some(raw)).is_err(), "{raw}");
    }
    let foreign = SourceMapTask::Keyphrases(KeyphraseOptions::default());
    assert!(ner.admit_options(foreign).is_err());
    assert!(ner.parse_options(Some(&"x".repeat(source::OPTIONS_BYTES + 1))).is_err());
}
