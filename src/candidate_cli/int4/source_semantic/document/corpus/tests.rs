//! Population policy regressions; these definitions do not establish execution evidence.
use super::*;

fn parsed(answer: bool, extra: &[&str]) -> Result<Int4Command, clap::Error> {
    let name = if answer { "answer-semantic-map-corpus" } else { "summarize-semantic-map-corpus" };
    let mut argv = vec!["candidate", "source-int4", name, "--source-dir", "source",
        "--source-manifest", "manifest.json", "--memory-mib", "262144", "--preparation-mib", "4096",
        "--semantic-options", "PRIVATE_REVIEW.json", "--max-total-output-bytes", "1073741824"];
    if answer { argv.extend(["--question", "PRIVATE_QUESTION.txt", "--synthesize-answer"]); }
    argv.extend_from_slice(extra);
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv)?;
    let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches)?
        else { panic!("wrong dispatcher"); };
    Ok(command)
}

#[test]
fn resident_routes_parse_the_actual_fixed_question_encoding_and_team() {
    for answer in [false, true] {
        for flags in [&[][..], &["--compute-threads", "4", "--input-encoding", "safe-bpe-v1"][..]] {
            let command = parsed(answer, flags).unwrap();
            let Int4Task::SourceSemanticDocumentCorpus(corpus) = command.task else { panic!("wrong route"); };
            let limits = corpus.validate(&command.args).unwrap();
            assert_eq!(limits.common.compute.threads, if flags.is_empty() { 1 } else { 4 });
            assert_eq!(limits.encoding.is_some(), !flags.is_empty());
            assert_eq!(corpus.document.document.question_path().is_some(), answer);
            assert!(!format!("{corpus:?}").contains("PRIVATE"));
        }
    }
}

#[test]
fn more_requests_never_multiply_complete_document_work_or_tokenizer_allowances() {
    for mode in 0..5 {
        let (document, args, mut mapping, options) = super::super::tests::fixture(mode, 1, true);
        let command = parsed(mode >= 3, &["--max-requests", "99999"]).unwrap();
        let Int4Task::SourceSemanticDocumentCorpus(mut corpus) = command.task else { panic!("wrong route"); };
        corpus.document = document;
        mapping.mapping.max_model_work = options.max_model_work;
        let task = corpus.document.document.document_task(&args, mapping, None,
            (mode >= 3).then(|| "What did the original source say?".to_owned()), 0).unwrap();
        let limits = corpus.policy_limits(&args, mapping, &task, &options).unwrap();
        assert_eq!(limits.work.max_model_work, options.max_model_work);
        assert_eq!(limits.source.max_model_work, options.max_model_work);
        assert_eq!(limits.source.max_mask_visits, mapping.mapping.max_mask_visits);
        assert_eq!(limits.source.max_verification, task.verification(mapping.mapping));
        assert_eq!(limits.source.max_summary_scan_steps, task.summary_scan_steps());
        assert_eq!(limits.work.max_encoding_work, mapping.encoding.map(|settings| settings.complete));
        assert_eq!(limits.transport.max_requests, 99999);
    }
}

#[test]
fn each_population_axis_refuses_a_cap_below_one_complete_declaration() {
    let (document, args, mapping, options) = super::super::tests::fixture(0, 1, false);
    let command = parsed(false, &[]).unwrap();
    let Int4Task::SourceSemanticDocumentCorpus(mut corpus) = command.task else { panic!("wrong route"); };
    corpus.document = document;
    let task = corpus.document.document.document_task(&args, mapping, None, None, 0).unwrap();
    for axis in 0..9 {
        let mut lowered = corpus.clone();
        let s = &mut lowered.stream;
        let one = options.max_model_work;
        let verification = task.verification(mapping.mapping);
        match axis {
            0 => s.max_run_forward_positions = Some(one.forward_positions - 1),
            1 => s.max_run_projected_logits = Some(one.projected_logits - 1),
            2 => s.max_run_attention_pairs = Some(one.attention_pairs - 1),
            3 => s.max_run_dot_products = Some(one.projections.dot_products - 1),
            4 => s.max_run_multiply_accumulates = Some(one.projections.multiply_accumulates - 1),
            5 => s.max_run_mask_node_visits = Some(mapping.mapping.max_mask_visits - 1),
            6 => s.max_run_source_fields = Some(verification.max_fields - 1),
            7 => s.max_run_source_evidence_spans = Some(verification.max_matches - 1),
            _ => s.max_run_source_scan_steps = Some(verification.max_scan_steps - 1),
        }
        assert!(lowered.policy_limits(&args, mapping, &task, &options).is_err(), "axis {axis}");
    }
}

#[test]
fn unsupported_schedules_and_zero_transport_fail_before_io() {
    for flags in [&["--prefill-rows", "2"][..], &["--cohort-chunks", "2"],
        &["--max-selected-rows", "166144"], &["--max-requests", "0"],
        &["--max-corpus-tokenizer-input-bytes", "1"], &["--max-line-bytes", "1"]] {
        if let Ok(command) = parsed(false, flags) {
            let Int4Task::SourceSemanticDocumentCorpus(corpus) = command.task else { panic!("wrong route"); };
            assert!(corpus.validate(&command.args).is_err(), "{flags:?}");
        }
    }
}
