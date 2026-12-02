//! Parse and admission contracts; no native model is loaded by these tests.
use super::*;
use crate::{native_engine::strict_int8::Int8Work,
    tasks::{ir::TaskBudget, judge::FaithfulnessPolicy,
        source_planning::quantized::semantic::SourceSemanticLimits}};

pub(in crate::candidate_cli) fn command(name: &str, extra: &[&str]) -> SourceSemanticCommand {
    let mut argv = vec!["candidate", name, "--model", "must-not-open.fnlpq", "--memory-mib", "8192",
        "--semantic-options", "semantic.json", "--max-input-bytes", "512",
        "--max-new-tokens", "128", "--max-result-bytes", "16384"];
    argv.extend_from_slice(extra);
    let matches = super::super::definition().try_get_matches_from(argv).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::SourceSemantic(command) => command,
        _ => panic!("wrong source review route"),
    }
}
pub(in crate::candidate_cli) fn options(limits: Limits) -> Int8SourceSemanticOptions {
    let mut work = Int8Work::default();
    work.forward_positions = 4096; work.projected_logits = 64_000_000;
    work.attention_pairs = work.forward_positions * 2048 * 44 * 48;
    work.projections.dot_products = 100_000_000_000;
    work.projections.multiply_accumulates = 1_000_000_000_000_000;
    Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 512, max_evidence_windows: 1, max_evidence_spans: 1 },
        judge_budget: TaskBudget { max_input_tokens: 2016, max_output_tokens: 32,
            max_output_bytes: 65_536, max_grammar_states: 128, max_kv_bytes: limits.kv_bytes },
        limits: SourceSemanticLimits { max_statements: 8, max_source_bytes: 512,
            max_claim_bytes: 512, max_total_claim_bytes: 4096, max_total_prompt_tokens: 8192,
            max_total_projected_logits: 16_777_216, max_output_bytes: 1_048_576 },
        max_model_work: work }
}

#[test]
fn both_routes_require_explicit_model_memory_and_review_options() {
    for name in ["summarize-semantic", "answer-semantic"] {
        let required = [("--model", "m"), ("--memory-mib", "8192"), ("--semantic-options", "s.json")];
        for omitted in 0..required.len() {
            let mut argv = vec!["candidate", name];
            for (index, (flag, value)) in required.iter().enumerate() {
                if index != omitted { argv.extend([*flag, *value]); }
            }
            assert!(super::super::definition().try_get_matches_from(argv).is_err());
        }
        let command = command(name, &["document.txt"]);
        command.validate().unwrap();
        assert_eq!(command.args.input, PathBuf::from("document.txt"));
        assert_eq!(command.kind, if name == "answer-semantic" { source::Kind::Answer } else { source::Kind::Summarize });
    }
}

#[test]
fn scheduling_compact_input_and_selected_generation_compose_without_sampling() {
    for name in ["summarize-semantic", "answer-semantic"] {
        let ordinary = command(name, &[]);
        let (args, limits) = ordinary.validate().unwrap();
        assert_eq!(args.compute.threads(), 1);
        assert!(ordinary.prefill().unwrap().is_none());
        assert!(ordinary.args.head.limits().unwrap().is_none());
        assert_eq!(ordinary.encoding_policy().unwrap(), UntrustedEncoding::ByteFallback);
        assert_eq!(limits.compute.workspace_bytes, 0);
        let selected = command(name, &["--prefill-rows", "4", "--compute-threads", "3",
            "--input-encoding", "safe-bpe-v1", "--preparation-mib", "1024", "--selected-rows", "1024"]);
        let (args, limits) = selected.validate().unwrap();
        assert_eq!(args.compute.threads(), 3);
        assert_eq!(selected.prefill().unwrap().unwrap().max_batch_rows, 4);
        assert_eq!(selected.args.head.limits().unwrap().unwrap().max_rows_per_step, 1024);
        assert!(limits.compute.workspace_bytes > 0);
        assert!(matches!(selected.encoding_policy().unwrap(), UntrustedEncoding::SafeBpeV1(_)));
        for flag in ["--seed", "--top-k", "--top-p-ppm", "--temperature-milli", "--tools"] {
            assert!(super::super::definition().try_get_matches_from(["candidate", name,
                "--model", "m", "--memory-mib", "8192", "--semantic-options", "s", flag, "1"]).is_err());
        }
    }
}

#[test]
fn invalid_paths_and_schedule_fail_before_reading_source_or_model() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private input opened"); }
    }
    for name in ["summarize-semantic", "answer-semantic"] {
        for path in ["", "-", "https://example.invalid/private-options"] {
            let mut cmd = command(name, &[]); cmd.args.semantic_options = PathBuf::from(path);
            let mut output = Vec::new();
            assert_eq!(cmd.execute(&mut NoIo, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
            let mut cmd = command(name, &[]); cmd.args.options = Some(PathBuf::from(path));
            assert_eq!(cmd.execute(&mut NoIo, &mut output), Err(CandidateError::Arguments));
        }
        for rows in ["0", "65"] {
            let cmd = command(name, &["--prefill-rows", rows]);
            assert_eq!(cmd.execute(&mut NoIo, &mut Vec::new()), Err(CandidateError::Arguments));
        }
    }
}

#[test]
fn invalid_generation_row_caps_refuse_before_options_source_or_model_io() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private input opened"); }
    }
    for name in ["summarize-semantic", "answer-semantic"] {
        for cap in ["1", "32", "166144"] {
            let selected = command(name, &["--selected-rows", cap]);
            selected.validate().unwrap();
            assert_eq!(selected.args.head.limits().unwrap().unwrap().max_rows_per_step, cap.parse::<usize>().unwrap());
        }
        for cap in ["0", "166145"] {
            let selected = command(name, &["--selected-rows", cap]); let mut output = Vec::new();
            assert_eq!(selected.execute(&mut NoIo, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
        }
        for cap in ["-1", "rows", "999999999999999999999999999999999999"] {
            assert!(super::super::definition().try_get_matches_from(["candidate", name,
                "--model", "m", "--memory-mib", "8192", "--semantic-options", "s",
                "--selected-rows", cap]).is_err());
        }
    }
}

#[test]
fn explicit_consent_strict_json_and_all_native_work_axes_are_required() {
    let command = command("summarize-semantic", &[]);
    let (_, limits) = command.validate().unwrap();
    let valid = options(limits);
    let json = serde_json::to_string(&valid).unwrap();
    assert_eq!(parse_options(&json).unwrap().policy_digest().unwrap(), valid.policy_digest().unwrap());
    assert!(parse_options(&format!("{{\"schema_version\":1,{}", &json[1..])).is_err());
    let mut extra = serde_json::to_value(&valid).unwrap(); extra["repair"] = true.into();
    assert!(parse_options(&extra.to_string()).is_err());
    for axis in 0..6 {
        let mut invalid = valid.clone();
        match axis {
            0 => invalid.experimental_opt_in = false,
            1 => invalid.max_model_work.forward_positions = 0,
            2 => invalid.max_model_work.projected_logits = 0,
            3 => invalid.max_model_work.attention_pairs = 0,
            4 => invalid.max_model_work.projections.dot_products = 0,
            _ => invalid.max_model_work.projections.multiply_accumulates = 0,
        }
        assert!(parse_options(&serde_json::to_string(&invalid).unwrap()).is_err(), "axis {axis}");
    }
}

#[test]
fn reviewer_context_and_combined_output_are_admitted_separately_from_generation() {
    let command = command("answer-semantic", &[]); let (args, limits) = command.validate().unwrap();
    let valid = options(limits);
    assert_eq!(command.admit_options(&args, limits, &valid).unwrap(), 1_048_576 + 4096);
    for axis in 0..4 {
        let mut invalid = valid.clone();
        match axis {
            0 => invalid.judge_budget.max_kv_bytes -= 1,
            1 => invalid.judge_budget.max_input_tokens = args.context_tokens as u32,
            2 => invalid.limits.max_output_bytes = 1024,
            _ => invalid.judge_budget.max_grammar_states = 0,
        }
        assert!(command.admit_options(&args, limits, &invalid).is_err());
    }
    let ceiling = command.input_ceiling(&valid);
    assert_eq!(ceiling.source_bytes, 512); assert_eq!(ceiling.question_bytes, 512);
    assert_eq!(ceiling.passage_count, source::MAX_PASSAGES);
    let planning = judge_limits(&valid);
    assert_eq!(planning.per_head.max_candidates, 3);
    assert_eq!(planning.max_total_projected_logits, valid.limits.max_total_projected_logits);
}
