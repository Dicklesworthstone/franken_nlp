//! Model-free CLI contracts for complete-document semantic extraction.
use super::*;
use crate::tasks::{
    extract::semantic::{ClaimPathStep, ClaimRule, ClaimValueKind, SemanticLimits, SemanticVerificationSpec},
    ir::TaskBudget,
    judge::FaithfulnessPolicy,
};
use crate::native_engine::strict_int8::Int8Work;

pub(in crate::candidate_cli) fn command(extra: &[&str]) -> SemanticObjectDocumentCommand {
    let mut argv = vec!["candidate", "extract-semantic-map", "--model", "local.fnlpq",
        "--memory-mib", "8192", "--schema", "schema.json", "--semantic-options", "review.json"];
    argv.extend_from_slice(extra);
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::SemanticObjectDocument(command) => command,
        _ => panic!("document route selected a different command"),
    }
}

pub(in crate::candidate_cli) fn review_options(command: &SemanticObjectDocumentCommand, limits: Limits) -> Int8SemanticOptions {
    let budget = TaskBudget { max_input_tokens: command.source.host.context_tokens as u32 - 63,
        max_output_tokens: 64, max_output_bytes: 1024 * 1024, max_grammar_states: 4096,
        max_kv_bytes: limits.kv_bytes };
    let mut work = Int8Work::default();
    work.forward_positions = u64::MAX;
    work.projected_logits = u64::MAX;
    work.attention_pairs = u64::MAX;
    work.projections.dot_products = u64::MAX;
    work.projections.multiply_accumulates = u64::MAX;
    Int8SemanticOptions { specification: SemanticVerificationSpec {
        schema_version: 1, experimental_opt_in: true, revision: "document-test-v1".into(),
        claims: vec![ClaimRule { id: "amount-v1".into(),
            path: vec![ClaimPathStep::Property("amount".into())], value_kind: ClaimValueKind::Integer,
            prefix: "The document reports an amount of ".into(), suffix: ".".into() }],
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 4096, max_evidence_windows: 8, max_evidence_spans: 8 },
        judge_budget: budget },
        limits: SemanticLimits::default(), max_model_work: work }
}

#[test]
fn explicit_model_memory_schema_and_review_options_are_required() {
    for omitted in ["--model", "--memory-mib", "--schema", "--semantic-options"] {
        let mut argv = vec!["extract-semantic-map"];
        for (flag, value) in [("--model", "local.fnlpq"), ("--memory-mib", "8192"),
            ("--schema", "schema.json"), ("--semantic-options", "review.json")] {
            if flag != omitted { argv.extend([flag, value]); }
        }
        assert!(definition().try_get_matches_from(argv).is_err(), "{omitted}");
    }
    let command = command(&[]);
    assert_eq!(command.source.input, PathBuf::from("-"));
}

#[test]
fn four_native_schedules_keep_the_explicit_geometry() {
    for extra in [vec![], vec!["--prefill-rows", "4"], vec!["--compute-threads", "2"],
        vec!["--prefill-rows", "4", "--compute-threads", "2"]] {
        let command = command(&extra);
        let (args, limits) = command.validate().unwrap();
        let prefill = command.source.prefill().unwrap();
        assert_eq!(limits.compute, command.source.compute.admit_prefill(prefill).unwrap());
        assert_eq!(args.compute, command.source.compute);
        assert_eq!(prefill.is_some(), extra.contains(&"--prefill-rows"));
        assert_eq!(limits.compute.threads, if extra.contains(&"--compute-threads") { 2 } else { 1 });
        let options = review_options(&command, limits);
        command.source.admit_options(&args, limits, &options).unwrap();
        command.mapping_limits(limits, &options).unwrap();
        command.review_limits(&args, limits, &options).unwrap();
    }
}

#[test]
fn document_route_does_not_accept_sampling_retry_or_tool_options() {
    let seed = "01".repeat(32);
    for extra in [vec!["--seed", seed.as_str()], vec!["--temperature-milli", "1000"],
        vec!["--top-k", "4"], vec!["--retry", "1"], vec!["--tools", "tool.json"]] {
        let mut argv = vec!["extract-semantic-map", "--model", "local.fnlpq", "--memory-mib", "8192",
            "--schema", "schema.json", "--semantic-options", "review.json"];
        argv.extend(extra);
        assert!(definition().try_get_matches_from(argv).is_err());
    }
}

struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("invalid declaration read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("invalid declaration published output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("invalid declaration flushed output"); }
}

#[test]
fn impossible_document_and_review_limits_refuse_before_input_or_model_io() {
    for extra in [vec!["--max-chunks", "0"], vec!["--max-tokenizer-calls", "0"],
        vec!["--max-map-result-bytes", "0"], vec!["--max-live-value-bytes", "0"],
        vec!["--max-total-value-bytes", "0"], vec!["--reduction-reserve-mib", "0"],
        vec!["--max-object-properties", "0"], vec!["--max-object-origins", "0"],
        vec!["--max-object-nodes", "0"], vec!["--max-extraction-fields", "0"],
        vec!["--review-max-chunks", "0"], vec!["--review-max-tokenizer-calls", "0"],
        vec!["--prefill-rows", "0"], vec!["--compute-threads", "0"],
        vec!["--schema", "-"], vec!["--semantic-options", "-"]] {
        // Paths are modified after parsing to avoid duplicate clap arguments.
        let command = if extra[0] == "--schema" || extra[0] == "--semantic-options" {
            let mut command = command(&[]);
            if extra[0] == "--schema" { command.source.schema = PathBuf::from("-"); }
            else { command.source.semantic_options = PathBuf::from("-"); }
            command
        } else { command(&extra) };
        assert!(command.validate().is_err(), "{extra:?}");
        assert_eq!(command.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments), "{extra:?}");
    }
}

#[test]
fn combined_result_and_original_json_limits_apply_to_every_map() {
    let command = command(&[]);
    let (args, limits) = command.validate().unwrap();
    let mut options = review_options(&command, limits);
    options.limits.max_output_bytes = 1;
    assert!(command.source.admit_options(&args, limits, &options).is_err());
    assert!(command.mapping_limits(limits, &options).is_err());
    let mut options = review_options(&command, limits);
    options.limits.max_input_json_bytes = 1;
    assert!(command.source.admit_options(&args, limits, &options).is_err());
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_runtime_never_reads_private_paths_or_publishes() {
    assert_eq!(command(&[]).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Unavailable));
}

#[test]
fn mapping_and_reviews_keep_one_whole_operation_work_declaration() {
    let command = command(&["--max-chunks", "3", "--review-max-chunks", "5",
        "--review-minimum-classified-coverage-ppm", "900000"]);
    let (args, limits) = command.validate().unwrap();
    let options = review_options(&command, limits);
    let mapping = command.mapping_limits(limits, &options).unwrap();
    let review = command.review_limits(&args, limits, &options).unwrap();
    assert_eq!(mapping.mapping.mapping.max_model_work, options.max_model_work);
    assert_eq!(review.max_model_work, options.max_model_work);
    assert_eq!(mapping.mapping.mapping.chunks.max_chunks, 3);
    assert_eq!(review.chunks.max_chunks, 5);
    assert_eq!(review.chunks.max_input_bytes, args.max_input_bytes + options.limits.max_claim_bytes);
    assert_eq!(review.aggregation.minimum_classified_coverage_ppm, 900000);
    assert!(mapping.reconciliation.max_json_bytes <= options.limits.max_input_json_bytes);
}

#[test]
fn compact_encoding_caps_are_explicit_and_do_not_change_native_context() {
    let command = command(&["--input-encoding", "safe-bpe-v1",
        "--max-tokenizer-input-bytes", "65536", "--max-tokenizer-output-tokens", "8192",
        "--max-tokenizer-pair-checks", "12345", "--max-tokenizer-pair-bytes", "1000000"]);
    let (args, limits) = command.validate().unwrap();
    let UntrustedEncoding::SafeBpeV1(policy) = command.source.encoding_policy().unwrap()
        else { panic!("compact policy was discarded"); };
    assert_eq!(policy.max_input_bytes, 65536);
    assert_eq!(policy.max_output_tokens, 8192);
    assert_eq!(policy.max_pair_checks, 12345);
    assert_eq!(policy.max_pair_bytes, 1000000);
    assert_eq!(args.context_tokens, 2048);
    assert_eq!(limits.kv_bytes, Int8MemoryRequirement::for_context(2048).unwrap().kv_bytes);
    for flag in ["--max-tokenizer-input-bytes", "--max-tokenizer-output-tokens",
        "--max-tokenizer-pair-checks", "--max-tokenizer-pair-bytes"] {
        let matches = definition().try_get_matches_from(["extract-semantic-map",
            "--model", "local.fnlpq", "--memory-mib", "8192", "--schema", "schema.json",
            "--semantic-options", "review.json", flag, "1"]).unwrap();
        assert!(SemanticObjectDocumentCommand::from_matches(&matches).is_err(), "{flag}");
    }
}
