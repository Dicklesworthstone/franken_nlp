//! CLI policy and actual fixed-task preparation definitions; no inference evidence.
use super::*;
use crate::{
    tasks::{judge::FaithfulnessPolicy, source_planning::grouped_int4::semantic::SourceSemanticLimits},
    tokenizer::untrusted::{SafeBpeLimits, SafeBpeWork},
};

fn argv(mode: usize, threads: usize, compact: bool) -> Vec<String> {
    let name = if mode < 3 { "summarize-semantic-map" } else { "answer-semantic-map" };
    let mut argv: Vec<String> = [
        "candidate", "source-int4", name, "--source-dir", "explicit-source",
        "--source-manifest", "explicit-manifest.json", "--memory-mib", "262144",
        "--preparation-mib", "4096", "--semantic-options", "PRIVATE_SEMANTIC.json",
    ].into_iter().map(str::to_owned).collect();
    argv.extend(["--compute-threads".to_owned(), threads.to_string()]);
    if compact { argv.extend(["--input-encoding".to_owned(), "safe-bpe-v1".to_owned()]); }
    let flags: &[&str] = match mode {
        0 => &[],
        1 => &["--synthesize-summary"],
        2 => &["--synthesize-summary", "--hierarchical-summary"],
        3 => &["--question", "PRIVATE_QUESTION.txt", "--synthesize-answer"],
        4 => &["--question", "PRIVATE_QUESTION.txt", "--synthesize-answer", "--hierarchical-answer"],
        _ => panic!("one of the five complete generation modes is required"),
    };
    argv.extend(flags.iter().map(|value| (*value).to_owned()));
    argv
}
fn command(mode: usize, threads: usize, compact: bool, extra: &[&str]) -> Int4Command {
    let mut arguments = argv(mode, threads, compact);
    arguments.extend(extra.iter().map(|value| (*value).to_owned()));
    let matches = crate::candidate_cli::definition().try_get_matches_from(arguments).unwrap();
    let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches).unwrap()
        else { panic!("wrong INT4 dispatcher"); };
    command
}
pub(super) fn fixture(mode: usize, threads: usize, compact: bool)
    -> (DocumentArgs, Int4Args, source_map::MapLimits, Int4SourceSemanticOptions) {
    let command = command(mode, threads, compact, &[]);
    let Int4Task::SourceSemanticDocument(document) = command.task else { panic!("wrong semantic document route"); };
    let args = command.args;
    let limits = document.validate(&args).unwrap();
    let options = Int4SourceSemanticOptions {
        schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 8192, max_evidence_windows: 8, max_evidence_spans: 8 },
        judge_budget: TaskBudget { max_input_tokens: 1985, max_output_tokens: 64,
            max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: limits.common.native.kv_bytes },
        limits: SourceSemanticLimits { max_statements: 16, max_source_bytes: args.max_input_bytes,
            max_claim_bytes: 4096, max_total_claim_bytes: 1 << 20, max_total_prompt_tokens: 1_000_000,
            max_total_projected_logits: 10_000_000_000, max_output_bytes: 64 << 20 },
        max_model_work: limits.mapping.max_model_work,
    };
    document.review_limits(&args, limits.common, &options).unwrap();
    (document, args, limits, options)
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused policy read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused policy published output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused policy flushed output"); }
}

#[test]
fn five_complete_generation_modes_keep_distinct_original_limits_and_explicit_review() {
    for mode in 0..5 {
        let (document, args, limits, options) = fixture(mode, 1, false);
        assert_eq!(document.document.kind, if mode < 3 { Kind::Summarize } else { Kind::Answer });
        assert_eq!(limits.summary.is_some(), mode == 0);
        assert_eq!(limits.synthesis.is_some(), matches!(mode, 1 | 2));
        assert_eq!(limits.hierarchy.is_some(), mode == 2);
        assert_eq!(limits.question_synthesis.is_some(), mode >= 3);
        assert_eq!(limits.question_hierarchy.is_some(), mode == 4);
        assert!(limits.cohort.is_none() && limits.cohort_chunks.is_none() && limits.hierarchy_cohorts.is_none());
        assert!(limits.common.prefill.is_none());
        assert_eq!(limits.mapping.max_model_work, options.max_model_work);
        let review = document.review_limits(&args, limits.common, &options).unwrap();
        assert_eq!(review.chunks.max_input_bytes, args.max_input_bytes + options.limits.max_claim_bytes);
        assert_eq!(review.max_model_work, options.max_model_work);
        assert_eq!(review.aggregation.minimum_classified_coverage_ppm, 1_000_000);
        assert!(!format!("{document:?}").contains("PRIVATE"));
    }
}

#[test]
fn one_numerical_team_and_compact_workspace_do_not_change_native_document_authority() {
    for mode in 0..5 {
        let (serial, args, base, _) = fixture(mode, 1, false);
        for compact in [false, true] {
            for threads in [1, 2, 4] {
                let (document, mut args, limits, _) = fixture(mode, threads, compact);
                assert_eq!(limits.mapping.chunks, base.mapping.chunks);
                assert_eq!(limits.mapping.reduction, base.mapping.reduction);
                assert_eq!(limits.mapping.max_model_work, base.mapping.max_model_work);
                assert_eq!(limits.mapping.mask_limits, base.mapping.mask_limits);
                assert_eq!(limits.mapping.max_mask_visits, base.mapping.max_mask_visits);
                assert_eq!(limits.mapping.verification, base.mapping.verification);
                assert_eq!(limits.common.native, base.common.native);
                assert_eq!(document.document.source.budget(&args, limits.common),
                    serial.document.source.budget(&args, base.common));
                assert_eq!(limits.common.compute.threads, threads);
                assert_eq!(limits.encoding.is_some(), compact);
                if let Some(encoding) = limits.encoding {
                    assert_eq!(encoding.call.max_input_bytes, SafeBpeLimits::MAX_INPUT_BYTES);
                    assert_eq!(encoding.call.max_output_tokens, SafeBpeLimits::MAX_OUTPUT_TOKENS);
                    assert_eq!(encoding.complete.remaining_call(SafeBpeWork::default(), encoding.call).unwrap(),
                        encoding.call);
                    assert!(encoding.workspace_bytes().unwrap() > 1024);
                }
                args.source_dir = None; args.source_manifest = None;
                args.snapshot = Some(PathBuf::from("private.snapshot"));
                args.expected_model_sha256 = Some("ab".repeat(32));
                let snapshot = document.validate(&args).unwrap();
                assert!(snapshot.common.snapshot_pin.is_some());
                assert_eq!(snapshot.mapping.chunks, limits.mapping.chunks);
                assert_eq!(snapshot.mapping.reduction, limits.mapping.reduction);
                assert_eq!(snapshot.mapping.max_model_work, limits.mapping.max_model_work);
                assert_eq!(snapshot.mapping.verification, limits.mapping.verification);
                assert_eq!(snapshot.encoding, limits.encoding);
            }
        }
        assert_eq!(args.context_tokens, 2048);
    }
}

#[test]
fn unsupported_schedules_and_generation_controls_refuse_before_private_io() {
    for mode in [0, 4] {
        for flags in [
            &["--prefill-rows", "2"][..], &["--cohort-chunks", "2"],
            &["--cohort-hierarchy-groups", "2"], &["--max-selected-rows", "166144"],
            &["--think"], &["--tools", "tools.json"], &["--logprobs"],
            &["--max-output-bytes", "65536"], &["--retry", "1"],
        ] {
            let mut arguments = argv(mode, 1, false);
            arguments.extend(flags.iter().map(|value| (*value).to_owned()));
            if let Ok(matches) = crate::candidate_cli::definition().try_get_matches_from(arguments) {
                if let Ok(CandidateCommand::SourceInt4(command)) = CandidateCommand::from_matches(&matches) {
                    let Int4Task::SourceSemanticDocument(document) = command.task else { panic!("wrong route"); };
                    assert!(document.execute(command.args, &mut NoIo, &mut NoIo).is_err());
                }
            }
        }
    }
}

#[test]
fn review_geometry_and_combined_policy_cannot_underquote_source_claim_or_kv() {
    for mode in 0..5 {
        let (document, args, limits, options) = fixture(mode, 1, false);
        for case in 0..7 {
            let mut changed = options.clone();
            match case {
                0 => changed.limits.max_source_bytes -= 1,
                1 => changed.judge_budget.max_kv_bytes -= 1,
                2 => changed.judge_budget.max_input_tokens += 1,
                3 => changed.judge_budget.max_output_tokens = 0,
                4 => changed.judge_budget.max_grammar_states = 65_537,
                5 => changed.limits.max_output_bytes = document.review.review_max_result_bytes - 1,
                _ => changed.judge_budget.max_output_bytes = document.review.review_max_retained_result_bytes + 1,
            }
            assert!(document.review_limits(&args, limits.common, &changed).is_err(), "case {case}");
        }
        let mut changed = document.clone();
        changed.review.review_minimum_classified_coverage_ppm = 1_000_001;
        assert!(changed.validate(&args).is_err());
    }
}

#[test]
fn invalid_review_limits_and_insufficient_preparation_refuse_before_io() {
    for mode in [0, 4] {
        for flags in [
            &["--review-max-chunks", "0"][..], &["--review-max-chunks", "257"],
            &["--review-max-chunk-bytes", "3"], &["--review-max-tokenizer-calls", "0"],
            &["--review-max-retained-result-bytes", "0"], &["--review-max-result-bytes", "0"],
            &["--review-minimum-classified-coverage-ppm", "1000001"],
        ] {
            let command = command(mode, 1, false, flags);
            let Int4Task::SourceSemanticDocument(document) = command.task else { panic!("wrong route"); };
            assert!(document.execute(command.args, &mut NoIo, &mut NoIo).is_err());
        }
        let (document, mut args, _, _) = fixture(mode, 1, true);
        args.preparation_mib = 1;
        assert!(document.execute(args, &mut NoIo, &mut NoIo).is_err());
    }
}

#[test]
fn compact_complete_grant_must_fund_one_declared_review_call_before_io() {
    for (flag, value) in [
        ("--max-total-tokenizer-input-bytes", "1048575"),
        ("--max-total-tokenizer-output-tokens", "1048575"),
        ("--max-total-tokenizer-pair-checks", "0"),
        ("--max-total-tokenizer-pair-bytes", "0"),
    ] {
        let command = command(0, 1, true, &[flag, value]);
        let Int4Task::SourceSemanticDocument(document) = command.task else { panic!("wrong route"); };
        assert!(document.execute(command.args, &mut NoIo, &mut NoIo).is_err());
    }
}

#[test]
fn fixed_policy_files_are_local_and_borrowed_dispatch_cannot_bypass_typed_failures() {
    for mode in [0, 4] {
        let command = command(mode, 1, false, &[]);
        assert_eq!(command.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
        let (mut document, args, _, _) = fixture(mode, 1, false);
        document.semantic_options = PathBuf::from("https://example.invalid/private-policy");
        assert!(document.execute(args, &mut NoIo, &mut NoIo).is_err());
        let (mut document, args, _, _) = fixture(mode, 1, false);
        document.semantic_options = PathBuf::from("-");
        assert!(document.execute(args, &mut NoIo, &mut NoIo).is_err());
    }
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn actual_fixed_task_keeps_final_generation_mode_and_original_private_question() {
    use crate::batch::source::grouped_int4::document::Int4SourceDocumentTask as Task;
    for mode in 0..5 {
        let (document, args, limits, _) = fixture(mode, 1, false);
        let question = (mode >= 3).then(|| "Who met Alice? PRIVATE_QUESTION".to_owned());
        let task = document.document.document_task(&args, limits, None, question, 0).unwrap();
        match (mode, task) {
            (0, Task::Summary { .. }) | (1, Task::SummarySynthesis(_))
                | (2, Task::SummaryHierarchy { .. }) => {},
            (3, Task::QuestionSynthesis(request)) | (4, Task::QuestionHierarchy { request, .. }) =>
                assert_eq!(request.question.question, "Who met Alice? PRIVATE_QUESTION"),
            _ => panic!("generation mode changed"),
        }
    }
}
