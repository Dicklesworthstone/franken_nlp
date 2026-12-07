//! Pure declaration and routing regressions; no artifact or native execution.
use super::*;
use std::io;

const SUMMARY: &str = "summarize-semantic-map-corpus";
const QUESTION: &str = "answer-semantic-map-corpus";

pub(in crate::candidate_cli) fn command(name: &str, flags: &[&str]) -> Command {
    parsed(name, flags).unwrap()
}
fn parsed(name: &str, flags: &[&str]) -> Result<Command, clap::Error> {
    let mut definition = definitions().into_iter().find(|c| c.get_name() == name).unwrap();
    for (name, value) in [("max_input_bytes", "1024"), ("max_new_tokens", "128"),
        ("max_result_bytes", "16384"), ("max_map_result_bytes", "1048576"), ("max_chunks", "4"),
        ("review_max_chunks", "4"), ("review_max_retained_result_bytes", "65536"),
        ("review_max_result_bytes", "65536")] {
        definition = definition.mut_arg(name, |arg| arg.default_value(value));
    }
    if name == QUESTION { definition = definition.mut_arg("max_question_bytes", |arg| arg.default_value("1024")); }
    let mut argv = vec![name, "--model", "must-not-open.fnlpq", "--memory-mib", "65536",
        "--semantic-options", "private-review.json"];
    if name == QUESTION { argv.push("--synthesize-answer"); }
    argv.extend_from_slice(flags);
    Command::from_matches(name, &definition.try_get_matches_from(argv)?)
}
pub(in crate::candidate_cli) fn options(document: &DocumentLimits) -> Int8SourceSemanticOptions {
    match document {
        DocumentLimits::Summary(d) => document::tests::options(d),
        DocumentLimits::Question(d) => question::tests::options(d),
    }
}
fn source_caps(config: &Int8SemanticSourceDocumentConfig) -> (Int8Work, Int8Work, u64, u64, GroundingBudget) {
    match config {
        Int8SemanticSourceDocumentConfig::Summary(c) =>
            (c.mapping.max_model_work, c.max_model_work, c.mapping.max_mask_visits, c.max_mask_visits, c.max_verification),
        Int8SemanticSourceDocumentConfig::Question(c) =>
            (c.mapping.max_model_work, c.max_model_work, c.mapping.max_mask_visits, c.max_mask_visits, c.max_verification),
    }
}

#[test]
fn root_routes_complete_sources_and_per_record_questions_without_a_question_file() {
    for name in [SUMMARY, QUESTION] {
        let mut argv = vec!["candidate", name, "population.ndjson", "--model", "unused", "--memory-mib", "65536",
            "--semantic-options", "review.json"];
        if name == QUESTION { argv.push("--synthesize-answer"); }
        let matches = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
        let CandidateCommand::SourceSemanticDocumentCorpus(command) = CandidateCommand::from_matches(&matches).unwrap()
            else { panic!("wrong complete-document corpus route") };
        assert_eq!(command.input(), std::path::Path::new("population.ndjson"));
        assert_eq!(command.semantic_options(), std::path::Path::new("review.json"));
        assert!(command.source_options().is_none());
        assert_eq!(command.task_name(), if name == SUMMARY { "summarize-semantic-map" } else { "answer-semantic-map" });
        for flags in [vec!["--question", "private.txt"], vec!["--selected-rows", "16"],
            vec!["--cohort-chunks", "2"], vec!["--store-results"], vec!["--seed", "1"],
            vec!["--task", "extract"], vec!["--tools"], vec!["--reuse-prefill"]] {
            assert!(parsed(name, &flags).is_err(), "{name} {flags:?}");
        }
    }
    let qa = definitions().into_iter().find(|c| c.get_name() == QUESTION).unwrap();
    assert!(qa.try_get_matches_from([QUESTION, "--model", "m", "--memory-mib", "65536",
        "--semantic-options", "review.json"]).is_err());
    assert!(parsed(QUESTION, &["--max-total-summary-scan-steps", "1"]).is_err());
}

#[test]
fn population_defaults_one_record_and_request_count_never_grants_native_or_mask_work() {
    for name in [SUMMARY, QUESTION] {
        let mut baseline = None;
        for count in ["1", "2", "1000"] {
            let command = command(name, &["--max-requests", count]);
            let document = command.validate().unwrap();
            let options = options(&document);
            let quote = command.policy_limits(&document, None, &options).unwrap();
            assert_eq!(quote.work.max_model_work, options.max_model_work);
            assert_eq!(quote.transport.max_work.forward_positions, options.max_model_work.forward_positions);
            assert_eq!(quote.transport.max_work.projected_logits, options.max_model_work.projected_logits);
            let caps = source_caps(&quote.config);
            assert_eq!(caps.1, options.max_model_work);
            assert_eq!(caps.2, caps.3);
            assert!(fits(caps.0, caps.1));
            if let Some(before) = baseline { assert_eq!(caps, before); }
            baseline = Some(caps);
        }
    }
}

#[test]
fn every_population_native_axis_refuses_less_than_one_combined_record() {
    for name in [SUMMARY, QUESTION] {
        let base = command(name, &[]); let document = base.validate().unwrap(); let options = options(&document);
        let w = options.max_model_work;
        for (flag, cap) in [("--max-total-forward-positions", w.forward_positions),
            ("--max-total-projected-logits", w.projected_logits),
            ("--max-total-attention-pairs", w.attention_pairs),
            ("--max-total-dot-products", w.projections.dot_products),
            ("--max-total-multiply-accumulates", w.projections.multiply_accumulates)] {
            let below = (cap - 1).to_string(); let larger = (cap * 2).to_string();
            let refused = command(name, &[flag, &below]);
            let d = refused.validate().unwrap();
            assert!(refused.policy_limits(&d, None, &options).is_err(), "{name} {flag}");
            let admitted = command(name, &[flag, &larger]);
            let d = admitted.validate().unwrap();
            let q = admitted.policy_limits(&d, None, &options).unwrap();
            assert_eq!(source_caps(&q.config).0, source_caps(&base.policy_limits(&document, None, &options).unwrap().config).0);
            assert!(fits(options.max_model_work, q.work.max_model_work));
        }
    }
}

#[test]
fn generation_modes_keep_one_document_verification_and_independent_reducer_reservations() {
    for flags in [&[][..], &["--synthesize-summary"][..],
        &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]] {
        let command = command(SUMMARY, flags); let document = command.validate().unwrap();
        let options = options(&document); let q = command.policy_limits(&document, None, &options).unwrap();
        let Int8SemanticSourceDocumentConfig::Summary(config) = q.config else { panic!("summary missing") };
        assert_eq!(config.max_verification, config.source_verification_reservation().unwrap());
        assert_eq!(config.max_synthesis_verification, config.synthesis_verification_reservation());
        assert_eq!(config.max_summary_scan_steps, config.summary_scan_reservation());
        if config.max_summary_scan_steps > 0 {
            let below = (config.max_summary_scan_steps - 1).to_string();
            let refused = super::tests::command(SUMMARY, &["--max-total-summary-scan-steps", &below]);
            let d = refused.validate().unwrap();
            assert!(refused.policy_limits(&d, None, &options).is_err());
        }
    }
    for flags in [&[][..], &["--hierarchical-answer", "--answer-max-passes", "4"][..]] {
        let command = command(QUESTION, flags); let document = command.validate().unwrap();
        let options = options(&document); let q = command.policy_limits(&document, None, &options).unwrap();
        let Int8SemanticSourceDocumentConfig::Question(config) = q.config else { panic!("question missing") };
        assert!(config.synthesis.is_some());
        assert_eq!(config.max_verification, config.verification);
    }
}

#[test]
fn population_source_and_mask_caps_cannot_weaken_a_complete_document() {
    for name in [SUMMARY, QUESTION] {
        let base = command(name, &[]); let d = base.validate().unwrap(); let options = options(&d);
        let q = base.policy_limits(&d, None, &options).unwrap();
        let (_, _, masks, _, verification) = source_caps(&q.config);
        for (flag, minimum) in [("--max-total-mask-node-visits", masks),
            ("--max-total-source-fields", verification.max_fields as u64),
            ("--max-total-source-matches", verification.max_matches as u64),
            ("--max-total-source-scan-steps", verification.max_scan_steps)] {
            let below = (minimum - 1).to_string();
            let c = command(name, &[flag, &below]);
            let d = c.validate().unwrap();
            assert!(c.policy_limits(&d, None, &options).is_err(), "{name} {flag}");
        }
    }
}

#[test]
fn compact_population_reservations_are_distinct_from_per_document_actual_work_limits() {
    let compact = ["--input-encoding", "safe-bpe-v1", "--max-tokenizer-pair-checks", "1048576",
        "--max-tokenizer-pair-bytes", "134217728"];
    for name in [SUMMARY, QUESTION] {
        let base = command(name, &compact); let d = base.validate().unwrap(); let options = options(&d);
        let one = d.encoding_work().unwrap();
        let q = base.policy_limits(&d, None, &options).unwrap();
        assert_eq!(q.work.max_encoding_work, Some(one));
        for (flag, minimum) in [("--max-corpus-tokenizer-input-bytes", one.max_input_bytes),
            ("--max-corpus-tokenizer-output-tokens", one.max_output_tokens),
            ("--max-corpus-tokenizer-pair-checks", one.max_pair_checks),
            ("--max-corpus-tokenizer-pair-bytes", one.max_pair_bytes)] {
            let below = (minimum - 1).to_string();
            let mut flags = compact.to_vec(); flags.extend([flag, below.as_str()]);
            assert!(command(name, &flags).validate().is_err(), "{name} {flag}");
        }
        let raised = (one.max_pair_checks * 2).to_string();
        let mut flags = compact.to_vec(); flags.extend(["--max-corpus-tokenizer-pair-checks", &raised, "--max-requests", "2"]);
        let c = command(name, &flags); let admitted = c.validate().unwrap();
        assert_eq!(admitted.encoding(), d.encoding());
        assert_eq!(admitted.encoding_work(), Some(one));
        let q = c.policy_limits(&admitted, None, &options).unwrap();
        assert_eq!(q.work.max_encoding_work.unwrap().max_pair_checks, one.max_pair_checks * 2);
        assert_eq!(q.work.max_encoding_work.unwrap().max_input_bytes, one.max_input_bytes);
        assert_eq!(q.work.max_model_work, options.max_model_work);
    }
}

#[test]
fn source_policies_and_review_scope_remain_fixed_before_any_population() {
    for name in [SUMMARY, QUESTION] {
        let c = command(name, &[]); let d = c.validate().unwrap(); let mut options = options(&d);
        assert!(c.policy_limits(&d, Some(r#"{"unsupported":true}"#), &options).is_err());
        options.limits.max_source_bytes = d.common().max_input_bytes - 1;
        assert!(c.policy_limits(&d, None, &options).is_err());
        options.limits.max_source_bytes += 1;
        options.judge_budget.max_kv_bytes -= 1;
        assert!(c.policy_limits(&d, None, &options).is_err());
    }
}

struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused declaration read population"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused declaration published output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused declaration flushed output"); }
}
#[test]
fn invalid_declarations_refuse_before_fixed_policy_population_or_model_io() {
    for name in [SUMMARY, QUESTION] {
        for flags in [&["--max-total-forward-positions", "0"][..], &["--max-line-bytes", "1"][..],
            &["--max-corpus-tokenizer-input-bytes", "1"][..], &["--max-requests", "0"][..]] {
            let c = command(name, flags);
            assert!(c.validate().is_err());
            let mut diagnostics = Vec::new();
            let _ = c.run_owned(NoIo, NoIo, &mut diagnostics);
            let report: serde_json::Value = serde_json::from_slice(&diagnostics).unwrap();
            assert_eq!(report["protocol"], PROTOCOL);
            assert_eq!(report["earlier_complete_records_may_exist"], true);
        }
    }
}
