//! Fixed document/review authority and pre-IO refusal; no native inference.
use super::*;
use crate::tasks::{ir::TaskBudget, judge::FaithfulnessPolicy,
    source_planning::quantized::semantic::SourceSemanticLimits};
use std::io;

pub(in crate::candidate_cli) fn command(flags: &[&str]) -> SummarySemanticDocumentCommand {
    parsed(flags).unwrap()
}
fn parsed(flags: &[&str]) -> Result<SummarySemanticDocumentCommand, clap::Error> {
    let mut definition = definition();
    for (name, value) in [("max_input_bytes", "1024"), ("max_new_tokens", "128"), ("max_result_bytes", "16384"),
        ("max_map_result_bytes", "1048576"), ("max_chunks", "4"), ("review_max_chunks", "4"),
        ("review_max_retained_result_bytes", "65536"), ("review_max_result_bytes", "65536")] {
        definition = definition.mut_arg(name, |arg| arg.default_value(value));
    }
    let mut argv = vec!["summarize-semantic-map", "--model", "must-not-open.fnlpq",
        "--memory-mib", "65536", "--semantic-options", "private-semantic-options.json"];
    argv.extend_from_slice(flags);
    SummarySemanticDocumentCommand::from_matches(&definition.try_get_matches_from(argv)?)
}
pub(in crate::candidate_cli) fn options(document: &SummaryDocumentLimits) -> Int8SourceSemanticOptions {
    let generation = document.mapping.max_model_work;
    Int8SourceSemanticOptions {
        schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 256, max_evidence_windows: 8, max_evidence_spans: 4 },
        judge_budget: TaskBudget { max_input_tokens: 1984, max_output_tokens: 64,
            max_output_bytes: 65_536, max_grammar_states: 128, max_kv_bytes: document.shared.kv_bytes },
        limits: SourceSemanticLimits { max_statements: 16, max_source_bytes: document.common.max_input_bytes,
            max_claim_bytes: 4096, max_total_claim_bytes: 65_536, max_total_prompt_tokens: 1_000_000,
            max_total_projected_logits: 1_000_000_000, max_output_bytes: 8 * MIB },
        max_model_work: Int8Work {
            forward_positions: generation.forward_positions * 2,
            projected_logits: generation.projected_logits * 2,
            attention_pairs: generation.attention_pairs * 2,
            projections: ProjectionWork { dot_products: generation.projections.dot_products * 2,
                multiply_accumulates: generation.projections.multiply_accumulates * 2 },
        },
    }
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused command read original input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused command wrote success"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused command flushed success"); }
}

#[test]
fn root_selects_one_complete_document_and_requires_explicit_review_policy() {
    let matches = crate::candidate_cli::definition().try_get_matches_from([
        "candidate", "summarize-semantic-map", "complete.txt", "--model", "never-opened",
        "--memory-mib", "65536", "--semantic-options", "review.json",
    ]).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::SummarySemanticDocument(cmd) => assert_eq!(cmd.input, PathBuf::from("complete.txt")),
        _ => panic!("wrong complete summary review route"),
    }
    for missing in ["--model", "--memory-mib", "--semantic-options"] {
        let pairs = [("--model", "m"), ("--memory-mib", "65536"), ("--semantic-options", "s")];
        let mut argv = vec!["summarize-semantic-map"];
        for (flag, value) in pairs { if flag != missing { argv.extend([flag, value]); } }
        assert!(definition().try_get_matches_from(argv).is_err());
    }
    for flags in [vec!["--selected-rows", "32"], vec!["--seed", "1"], vec!["--tools"],
        vec!["--cohort-chunks", "2"], vec!["--store-results"], vec!["--question", "private"],
        vec!["--task", "answer"], vec!["--hierarchical-summary"],
        vec!["--synthesize-summary", "--summary-bullets", "3"],
        vec!["--synthesize-summary", "--reduce-summary"]] {
        assert!(parsed(&flags).is_err(), "{flags:?}");
    }
}

#[test]
fn exact_flat_and_hierarchical_generation_keep_their_unchanged_complete_limits() {
    for flags in [&[][..], &["--synthesize-summary", "--synthesis-bullets", "3"][..],
        &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]] {
        let cmd = command(flags); let document = cmd.validate().unwrap(); let semantic = options(&document);
        let config = cmd.configuration(&document, SummaryOptions::default(), &semantic).unwrap();
        assert_eq!(config.mapping.max_model_work, document.mapping.max_model_work);
        assert_eq!(config.max_model_work, document.mapping.max_model_work);
        assert_eq!(config.max_mask_visits, document.mapping.max_mask_visits);
        assert_eq!(config.mapping.max_mask_visits, document.mapping.max_mask_visits);
        let calls = document.mapping.chunks.max_chunks + config.continuation_passes();
        assert_eq!(config.max_verification, scale_verification(document.planning.source.verification, calls).unwrap());
        assert_eq!(config.max_synthesis_verification, config.synthesis_verification_reservation());
        assert_eq!(config.max_summary_scan_steps, config.summary_scan_reservation());
        assert_eq!(cmd.review_limits(&document, &semantic).unwrap().max_model_work, semantic.max_model_work);
        if config.synthesis.is_none() {
            assert_eq!(document.summary_mode(), "exact_bullet_evidence_union");
            assert_eq!(config.aggregation.max_bullets, 16);
        } else {
            assert_eq!(config.hierarchy.is_some(), flags.contains(&"--hierarchical-summary"));
        }
    }
}

#[test]
fn neither_a_larger_combined_policy_nor_a_smaller_one_renews_generation_axes() {
    let cmd = command(&[]); let document = cmd.validate().unwrap();
    for axis in 0..5 {
        let mut semantic = options(&document);
        let original = document.mapping.max_model_work;
        match axis {
            0 => semantic.max_model_work.forward_positions = original.forward_positions / 2,
            1 => semantic.max_model_work.projected_logits = original.projected_logits / 2,
            2 => semantic.max_model_work.attention_pairs = original.attention_pairs / 2,
            3 => semantic.max_model_work.projections.dot_products = original.projections.dot_products / 2,
            _ => semantic.max_model_work.projections.multiply_accumulates = original.projections.multiply_accumulates / 2,
        }
        let config = cmd.configuration(&document, SummaryOptions::default(), &semantic).unwrap();
        assert_eq!(config.mapping.max_model_work, meet(original, semantic.max_model_work));
        assert_eq!(config.max_model_work, config.mapping.max_model_work);
        assert_ne!(config.max_model_work, semantic.max_model_work);
    }
}

#[test]
fn only_final_bullet_count_is_review_authority_and_all_original_bytes_are_declared() {
    let cmd = command(&["--summary-bullets", "3"]); let document = cmd.validate().unwrap();
    let mut semantic = options(&document); semantic.limits.max_statements = 3;
    let source_options = SummaryOptions { max_bullets: 8, ..SummaryOptions::default() };
    let config = cmd.configuration(&document, source_options, &semantic).unwrap();
    assert_eq!(config.options.max_bullets, 8); assert_eq!(config.aggregation.max_bullets, 3);
    let review = cmd.review_limits(&document, &semantic).unwrap();
    assert_eq!(review.chunks.max_input_bytes, document.common.max_input_bytes + semantic.limits.max_claim_bytes);
    assert_eq!(review.aggregation.minimum_classified_coverage_ppm, 1_000_000);
    semantic.limits.max_statements = 2;
    assert!(cmd.configuration(&document, source_options, &semantic).is_err());
    let mut semantic = options(&document); semantic.limits.max_source_bytes -= 1;
    assert!(cmd.configuration(&document, source_options, &semantic).is_err());
    let mut semantic = options(&document); semantic.judge_budget.max_kv_bytes -= 1;
    assert!(cmd.review_limits(&document, &semantic).is_err());
    let mut semantic = options(&document); semantic.judge_budget.max_input_tokens += 100;
    assert!(cmd.review_limits(&document, &semantic).is_err());
}

#[test]
fn compact_policy_and_complete_operation_allowance_do_not_change_with_schedules() {
    let byte = command(&[]).validate().unwrap();
    assert_eq!(byte.encoding, UntrustedEncoding::ByteFallback); assert_eq!(byte.encoding_work, None);
    let mut baseline = None;
    for flags in [&[][..], &["--prefill-rows", "3"][..], &["--compute-threads", "4"][..],
        &["--compute-threads", "4", "--prefill-rows", "3"][..]] {
        let mut flags = flags.to_vec();
        flags.extend(["--input-encoding", "safe-bpe-v1", "--max-tokenizer-pair-checks", "1048576",
            "--max-total-tokenizer-input-bytes", "64000000"]);
        let cmd = command(&flags); let document = cmd.validate().unwrap();
        let UntrustedEncoding::SafeBpeV1(call) = document.encoding else { panic!("compact policy missing") };
        assert_eq!(call.max_input_bytes, 1_048_576); assert_eq!(call.max_output_tokens, 1_048_576);
        assert_eq!(call.max_pair_checks, 1_048_576);
        assert_eq!(document.encoding_work.unwrap().max_input_bytes, 64_000_000);
        let current = (call, document.encoding_work);
        if let Some(baseline) = baseline { assert_eq!(current, baseline); } else { baseline = Some(current); }
        assert_eq!(document.shared.compute.threads, if flags.contains(&"--compute-threads") { 4 } else { 1 });
        assert_eq!(document.prefill.map(|p| p.max_batch_rows), flags.contains(&"--prefill-rows").then_some(3));
    }
    for flags in [vec!["--max-total-tokenizer-input-bytes", "1"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-input-bytes", "1048575"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-bytes", "0"]] {
        assert!(command(&flags).validate().is_err(), "{flags:?}");
    }
}

#[test]
fn invalid_geometry_and_fixed_option_paths_refuse_before_original_io() {
    for flags in [vec!["--review-max-chunks", "0"], vec!["--review-max-tokenizer-calls", "0"],
        vec!["--review-max-chunk-bytes", "3"], vec!["--review-max-retained-result-bytes", "0"],
        vec!["--review-max-result-bytes", "0"], vec!["--review-minimum-classified-coverage-ppm", "1000001"],
        vec!["--max-chunks", "0"], vec!["--max-document-forward-positions", "0"],
        vec!["--compute-threads", "0"], vec!["--prefill-rows", "65"],
        vec!["--options", "-"]] {
        assert!(command(&flags).execute(&mut NoIo, &mut NoIo).is_err(), "{flags:?}");
    }
    for value in ["", "-", "https://example.invalid/private"] {
        let mut cmd = command(&[]); cmd.semantic_options = PathBuf::from(value);
        assert_eq!(cmd.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_profile_never_reads_fixed_policy_or_original_source() {
    assert_eq!(command(&[]).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Unavailable));
}
