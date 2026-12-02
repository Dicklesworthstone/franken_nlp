//! UNRUN parser/policy fixtures. No native model execution or quality evidence.
use super::*;
use crate::{
    native_engine::{lmhead::NANBEIGE_VOCAB_SIZE, strict_int4::Int4Work},
    tasks::{extract::semantic::{ClaimPathStep, ClaimRule, ClaimValueKind,
        SemanticLimits, SemanticVerificationSpec}, judge::FaithfulnessPolicy},
    tokenizer::untrusted::{SafeBpeLimits, UntrustedEncoding},
};

fn argv(extra: &[&str]) -> Vec<String> {
    ["candidate", "source-int4", "extract-semantic", "--source-dir", "explicit-source",
        "--source-manifest", "explicit-manifest.json", "--memory-mib", "8192",
        "--schema", "schema.json", "--semantic-options", "semantic.json"]
        .into_iter().chain(extra.iter().copied()).map(str::to_owned).collect()
}
pub(super) fn command(extra: &[&str]) -> Int4Command {
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv(extra)).unwrap();
    let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches).unwrap()
        else { panic!("wrong candidate route"); };
    command
}
pub(super) fn fixture() -> (SemanticArgs, Int4Args, Int4Limits, Int4SemanticOptions) {
    let command = command(&[]);
    let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic task"); };
    let args = command.args;
    let common = semantic.validate(&args).unwrap();
    let options = Int4SemanticOptions {
        specification: SemanticVerificationSpec {
            schema_version: 1, experimental_opt_in: true, revision: "amount-check-v1".to_owned(),
            claims: vec![ClaimRule { id: "amount-v1".to_owned(),
                path: vec![ClaimPathStep::Property("amount".to_owned())], value_kind: ClaimValueKind::Integer,
                prefix: "The amount is ".to_owned(), suffix: ".".to_owned() }],
            judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
                evidence_window_bytes: 8192, max_evidence_windows: 8, max_evidence_spans: 8 },
            judge_budget: TaskBudget { max_input_tokens: 1985, max_output_tokens: 64,
                max_output_bytes: 65536, max_grammar_states: 4096, max_kv_bytes: common.native.kv_bytes },
        },
        limits: SemanticLimits { max_fields: 4, max_claim_bytes: 4096, max_total_claim_bytes: 16384,
            max_template_bytes: 65536, max_walk_nodes: 1024, max_input_json_bytes: 1 << 20,
            max_total_prompt_tokens: 8192, max_total_projected_logits: 100_000_000,
            max_output_bytes: 4 << 20 },
        max_model_work: Int4Work::for_sequence(args.group_width, 0, 8192, 256 * NANBEIGE_VOCAB_SIZE).unwrap(),
    };
    (semantic, args, common, options)
}
struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("invalid options reached source input"); }
}

#[test]
fn semantic_selection_is_explicit_and_both_model_inputs_share_it() {
    let (semantic, args, common, options) = fixture();
    let admitted = semantic.admit_options(&args, common, &options).unwrap();
    assert_eq!(admitted.result_bytes, 4 << 20);
    assert_eq!(semantic.extraction.budget(&args, admitted).max_output_bytes, 1 << 20);
    assert!(admitted.prefill.is_none());
    let pin = "ab".repeat(32);
    let matches = crate::candidate_cli::definition().try_get_matches_from([
        "candidate", "source-int4", "extract-semantic", "--snapshot", "local.snapshot",
        "--expected-model-sha256", &pin, "--memory-mib", "8192", "--schema", "schema.json",
        "--semantic-options", "semantic.json",
    ]).unwrap();
    let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches).unwrap()
        else { panic!("wrong snapshot route"); };
    let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic task"); };
    assert!(semantic.validate(&command.args).unwrap().snapshot_pin.is_some());
    assert!(crate::candidate_cli::definition().try_get_matches_from([
        "candidate", "source-int4", "extract", "--source-dir", "source", "--source-manifest", "manifest",
        "--memory-mib", "8192", "--schema", "schema.json", "--semantic-options", "semantic.json",
    ]).is_err());
}

#[test]
fn compact_semantic_policy_has_separate_aggregate_limits_and_supports_both_model_inputs() {
    let (byte, byte_args, byte_common, options) = fixture();
    assert!(byte_args.input_encoding.is_default());
    assert_eq!(byte.input_encoding.policy().unwrap(), UntrustedEncoding::ByteFallback);
    assert_eq!(byte.input_encoding.workspace_bytes().unwrap(), 0);
    assert_eq!(byte_args.preparation_mib, 512);
    for snapshot in [false, true] {
        let mut command = command(&["--input-encoding", "safe-bpe-v1"]);
        assert_eq!(command.args.preparation_mib, 1024);
        if snapshot {
            command.args.source_dir = None; command.args.source_manifest = None;
            command.args.snapshot = Some(PathBuf::from("private.snapshot"));
            command.args.expected_model_sha256 = Some("ab".repeat(32));
        }
        let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic route"); };
        assert!(command.args.input_encoding.is_default(), "semantic policy must not use the text-task allowance");
        let policy = semantic.input_encoding.policy().unwrap();
        let UntrustedEncoding::SafeBpeV1(limits) = policy else { panic!("compact policy required"); };
        assert_eq!(limits, SafeBpeLimits { max_input_bytes: SafeBpeLimits::MAX_INPUT_BYTES,
            max_output_tokens: SafeBpeLimits::MAX_OUTPUT_TOKENS,
            max_pair_checks: SafeBpeLimits::MAX_PAIR_CHECKS, max_pair_bytes: SafeBpeLimits::MAX_PAIR_BYTES });
        assert!(limits.max_output_tokens > command.args.context_tokens);
        assert_eq!(semantic.input_encoding.workspace_bytes().unwrap(), limits.requirements().unwrap().workspace_bytes);
        let common = semantic.validate(&command.args).unwrap();
        let admitted = semantic.admit_options(&command.args, common, &options).unwrap();
        assert_eq!(admitted.snapshot_pin.is_some(), snapshot);
        assert_eq!(admitted.native, byte_common.native);
        assert_eq!(semantic.extraction.budget(&command.args, admitted), byte.extraction.budget(&byte_args, byte_common));
    }
    let command = command(&["--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "4096",
        "--max-tokenizer-output-tokens", "2048", "--max-tokenizer-pair-checks", "7777",
        "--max-tokenizer-pair-bytes", "65536"]);
    let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic route"); };
    assert_eq!(semantic.input_encoding.policy().unwrap(), UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
        max_input_bytes: 4096, max_output_tokens: 2048, max_pair_checks: 7777, max_pair_bytes: 65536 }));
    assert!(semantic.validate(&command.args).is_ok());
}

#[test]
fn compact_semantic_preparation_defaults_preserve_explicit_overrides_and_refuse_an_underquote_before_io() {
    assert_eq!(command(&["--input-encoding", "byte-fallback"]).args.preparation_mib, 512);
    for preparation in ["1", "512"] {
        let command = command(&["--input-encoding", "safe-bpe-v1", "--preparation-mib", preparation]);
        assert_eq!(command.args.preparation_mib, preparation.parse::<u64>().unwrap());
        let mut output = Vec::new();
        assert_eq!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
    let command = command(&["--input-encoding", "safe-bpe-v1", "--preparation-mib", "1536"]);
    assert_eq!(command.args.preparation_mib, 1536);
    let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic route"); };
    assert!(semantic.validate(&command.args).is_ok());
}

#[test]
fn semantic_tokenizer_overrides_require_opt_in_and_valid_bounds_before_io() {
    for (flag, above_maximum) in [("--max-tokenizer-input-bytes", "1048577"),
        ("--max-tokenizer-output-tokens", "1048577"), ("--max-tokenizer-pair-checks", "67108865"),
        ("--max-tokenizer-pair-bytes", "536870913")] {
        let matches = crate::candidate_cli::definition().try_get_matches_from(argv(&[flag, "1"])).unwrap();
        assert!(CandidateCommand::from_matches(&matches).is_err(), "{flag} must require compact opt-in");
        for value in ["0", above_maximum] {
            let matches = crate::candidate_cli::definition().try_get_matches_from(argv(&[
                "--input-encoding", "safe-bpe-v1", flag, value])).unwrap();
            if let Ok(command) = CandidateCommand::from_matches(&matches) {
                let mut output = Vec::new();
                assert_eq!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Arguments), "{flag} {value}");
                assert!(output.is_empty());
            }
        }
    }
}

#[test]
fn unrelated_generation_controls_thinking_tools_and_model_overrides_are_refused() {
    let seed = "ab".repeat(32);
    for flags in [vec!["--seed", seed.as_str()], vec!["--logprobs"], vec!["--stop", "END"],
        vec!["--presence-penalty-milli", "0"], vec!["--max-output-bytes", "65536"]] {
        let matches = crate::candidate_cli::definition().try_get_matches_from(argv(&flags)).unwrap();
        assert!(CandidateCommand::from_matches(&matches).is_err());
    }
    for flags in [vec!["--think"], vec!["--tools", "tools.json"], vec!["--retry", "1"]] {
        assert!(crate::candidate_cli::definition().try_get_matches_from(argv(&flags)).is_err());
    }
}

#[test]
fn invalid_local_paths_and_resource_limits_refuse_before_source_io() {
    for path in ["", "-", "https://example.invalid/options.json"] {
        let mut command = command(&[]);
        let Int4Task::Semantic(semantic) = &mut command.task else { panic!("wrong semantic task"); };
        semantic.semantic_options = PathBuf::from(path);
        assert_eq!(command.execute(&mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    }
    for flags in [vec!["--max-result-bytes", "0"], vec!["--context-tokens", "0"],
        vec!["--max-mask-node-visits", "1"], vec!["--preparation-mib", "1"]] {
        assert_eq!(command(&flags).execute(&mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    }
}

#[test]
fn strict_options_reject_duplicate_unknown_missing_or_nested_replacement_authority() {
    let (_, _, _, options) = fixture();
    let original = serde_json::to_value(&options).unwrap();
    for field in ["identity", "model", "output", "extraction_result", "judge_receipts"] {
        let mut value = original.clone(); value[field] = serde_json::json!({});
        assert!(parse_options(&value.to_string()).is_err());
    }
    let mut missing = original.clone(); missing.as_object_mut().unwrap().remove("max_model_work");
    assert!(parse_options(&missing.to_string()).is_err());
    let text = serde_json::to_string(&options).unwrap();
    let duplicate = format!("{{\"limits\":{{}},{}", &text[1..]);
    assert!(parse_options(&duplicate).is_err());
    assert!(parse_options(&" ".repeat(OPTIONS_BYTES + 1)).is_err());
    assert!(parse_options(&text).is_ok());
}

#[test]
fn opt_in_policy_and_every_native_axis_remain_mandatory() {
    for axis in 0..9 {
        let (_, _, _, mut options) = fixture();
        match axis { 0 => options.specification.experimental_opt_in = false,
            1 => options.specification.schema_version = 2, 2 => options.specification.judge_policy.max_evidence_windows = 32,
            3 => options.max_model_work.forward_positions = 0,
            4 => options.max_model_work.projected_logits = 0,
            5 => options.max_model_work.attention_pairs = 0,
            6 => options.max_model_work.projections.dot_products = 0,
            7 => options.max_model_work.projections.multiply_accumulates = 0,
            _ => options.limits.max_total_projected_logits = 0 }
        assert!(parse_options(&serde_json::to_string(&options).unwrap()).is_err(), "axis {axis}");
    }
}

#[test]
fn judge_context_complete_kv_and_combined_output_are_independently_bounded() {
    for axis in 0..9 {
        let (semantic, args, common, mut options) = fixture();
        match axis { 0 => options.specification.judge_budget.max_kv_bytes -= 1,
            1 => options.specification.judge_budget.max_kv_bytes += 1,
            2 => options.specification.judge_budget.max_input_tokens += 1,
            3 => options.specification.judge_budget.max_output_tokens = 1025,
            4 => options.specification.judge_budget.max_grammar_states = 65537,
            5 => options.specification.judge_budget.max_output_bytes = options.limits.max_output_bytes + 1,
            6 => options.limits.max_output_bytes = common.result_bytes as u64 - 1,
            7 => options.limits.max_input_json_bytes = common.result_bytes - 1,
            _ => options.specification.judge_budget.max_input_tokens = u32::MAX }
        assert!(semantic.admit_options(&args, common, &options).is_err(), "axis {axis}");
    }
}

#[test]
fn field_count_does_not_multiply_the_semantic_prompt_or_logit_allowance() {
    let (_, _, _, mut options) = fixture();
    let before = judge_limits(&options);
    options.limits.max_fields *= 2;
    let after = judge_limits(&options);
    assert_eq!(before.max_total_prompt_tokens, after.max_total_prompt_tokens);
    assert_eq!(before.max_total_projected_logits, after.max_total_projected_logits);
    assert_eq!(after.max_output_bytes, options.specification.judge_budget.max_output_bytes);
    assert_eq!(after.per_head.max_candidates, 3);
    options.max_model_work.projected_logits = 10;
    assert_eq!(judge_limits(&options).max_total_projected_logits, 10);
    assert_eq!(judge_limits(&options).per_head.max_projected_logits, 10);
}

#[test]
fn arguments_debug_omits_private_paths_and_claim_options() {
    let (mut semantic, _, _, _) = fixture();
    semantic.semantic_options = PathBuf::from("PRIVATE_CLAIM_SPEC.json");
    assert_eq!(format!("{semantic:?}"), "SemanticArgs");
}

#[test]
fn persistent_workers_are_explicit_and_do_not_change_semantic_budgets() {
    let (_, _, _, options) = fixture();
    for (encoding, width) in ["byte-fallback", "safe-bpe-v1"].into_iter()
        .flat_map(|encoding| ["1", "2", "4"].into_iter().map(move |width| (encoding, width))) {
        let command = command(&["--compute-threads", width, "--input-encoding", encoding]);
        let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic route"); };
        let args = command.args;
        let common = semantic.validate(&args).unwrap();
        let admitted = semantic.admit_options(&args, common, &options).unwrap();
        assert_eq!(admitted.compute.threads, width.parse::<usize>().unwrap());
        assert_eq!(admitted.compute, common.compute);
        assert_eq!(semantic.extraction.budget(&args, admitted), semantic.extraction.budget(&args, common));
        assert_eq!(admitted.compute.workspace_bytes == 0, width == "1");
        assert!(admitted.prefill.is_none() && admitted.cohort.is_none());
        assert!(args.input_encoding.is_default());
        assert_eq!(matches!(semantic.input_encoding.policy().unwrap(), UntrustedEncoding::SafeBpeV1(_)),
            encoding == "safe-bpe-v1");
    }
    for width in ["0", "65"] {
        assert_eq!(command(&["--compute-threads", width]).execute(&mut NoRead, &mut Vec::new()),
            Err(CandidateError::Arguments));
    }
    for flags in [vec!["--compute-threads", "2", "--cohort-documents", "2"]] {
        if let Ok(matches) = crate::candidate_cli::definition().try_get_matches_from(argv(&flags)) {
            assert!(CandidateCommand::from_matches(&matches).is_err());
        }
    }
}

#[test]
fn bounded_prompts_compose_with_selected_rows_compact_encoding_workers_and_model_input_modes() {
    let (reference, reference_args, reference_limits, options) = fixture();
    for rows in ["1", "3", "64"] { for encoding in ["byte-fallback", "safe-bpe-v1"] {
        for threads in ["1", "4"] { for snapshot in [false, true] {
            let mut parsed = command(&["--prefill-rows", rows, "--max-selected-rows", "64",
                "--input-encoding", encoding, "--compute-threads", threads]);
            if snapshot {
                parsed.args.source_dir = None; parsed.args.source_manifest = None;
                parsed.args.snapshot = Some(PathBuf::from("private.snapshot"));
                parsed.args.expected_model_sha256 = Some("ab".repeat(32));
            }
            let Int4Task::Semantic(semantic) = parsed.task else { panic!("wrong semantic route"); };
            let args = parsed.args;
            let common = semantic.validate_with_prefill(&args).unwrap();
            let admitted = semantic.admit_options(&args, common, &options).unwrap();
            let schedule = admitted.prefill.unwrap();
            assert_eq!(schedule.max_batch_rows, rows.parse::<usize>().unwrap());
            assert_eq!(schedule.max_extra_scratch_bytes,
                Int4PrefillLimits::required_extra_scratch_bytes(schedule.max_batch_rows).unwrap());
            assert_eq!(admitted.compute, args.compute.admit_with_prefill(args.group_width, admitted.prefill).unwrap());
            assert_eq!(admitted.compute.threads, threads.parse::<usize>().unwrap());
            assert_eq!(admitted.snapshot_pin.is_some(), snapshot);
            assert_eq!(admitted.native, reference_limits.native);
            assert_eq!(semantic.extraction.budget(&args, admitted),
                reference.extraction.budget(&reference_args, reference_limits));
            assert_eq!(semantic.extraction.selected_rows().unwrap().unwrap().max_rows_per_step, 64);
            assert_eq!(semantic.extraction.mask_visits(), reference.extraction.mask_visits());
            assert_eq!(semantic.extraction.masks().max_trie_node_visits,
                reference.extraction.masks().max_trie_node_visits);
            assert!(args.input_encoding.is_default());
            assert_eq!(matches!(semantic.input_encoding.policy().unwrap(), UntrustedEncoding::SafeBpeV1(_)),
                encoding == "safe-bpe-v1");
            assert_eq!(semantic.validate(&args).err(), Some(CandidateError::Arguments));
            assert_eq!(semantic.validate_full_projection(&args).err(), Some(CandidateError::Arguments));
        } }
    } }
    let parsed = command(&["--prefill-rows", "3", "--compute-threads", "2"]);
    let Int4Task::Semantic(semantic) = parsed.task else { panic!("wrong semantic route"); };
    assert!(semantic.extraction.selected_rows().unwrap().is_none());
    assert!(semantic.validate_with_prefill(&parsed.args).is_ok());
}

#[test]
fn invalid_prompt_rows_refuse_before_io_and_population_parsers_remain_strict() {
    for rows in [0, 65, usize::MAX] {
        let mut output = Vec::new();
        assert_eq!(command(&["--prefill-rows", &rows.to_string(), "--compute-threads", "2"])
            .execute(&mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv(&["--prefill-rows", "3"])).unwrap();
    let local = matches.subcommand_matches("source-int4").unwrap()
        .subcommand_matches("extract-semantic").unwrap();
    assert!(SemanticArgs::from_matches_with_prefill(local).is_ok());
    assert!(SemanticArgs::from_matches(local).is_err());
    let mut population = argv(&["--prefill-rows", "3"]);
    population[2] = "extract-semantic-batch".to_owned();
    let matches = crate::candidate_cli::definition().try_get_matches_from(population).unwrap();
    assert!(CandidateCommand::from_matches(&matches).is_err());
    for operation in ["start", "resume"] {
        let matches = crate::candidate_cli::definition().try_get_matches_from([
            "candidate", "source-int4", "extract-semantic-job", operation,
            "--source-dir", "private-source", "--source-manifest", "private-manifest",
            "--memory-mib", "8192", "--schema", "private-schema", "--semantic-options", "private-options",
            "--job-dir", "private/job", "--key-file", "private/key", "--limits", "private-limits",
            "--job-id", "0123456789abcdef0123456789abcdef", "--store-results", "--prefill-rows", "3",
        ]).unwrap();
        assert!(CandidateCommand::from_matches(&matches).is_err());
    }
}


#[test]
fn selected_semantic_extraction_is_explicit_and_composes_with_encoding_workers_and_snapshots() {
    let (reference, reference_args, reference_limits, options) = fixture();
    assert!(reference.extraction.selected_rows().unwrap().is_none());
    for encoding in ["byte-fallback", "safe-bpe-v1"] {
        for threads in ["1", "4"] {
            for snapshot in [false, true] {
                let mut command = command(&["--max-selected-rows", "64",
                    "--input-encoding", encoding, "--compute-threads", threads]);
                if snapshot {
                    command.args.source_dir = None; command.args.source_manifest = None;
                    command.args.snapshot = Some(PathBuf::from("private.snapshot"));
                    command.args.expected_model_sha256 = Some("ab".repeat(32));
                }
                let Int4Task::Semantic(semantic) = command.task else { panic!("wrong semantic route"); };
                let common = semantic.validate(&command.args).unwrap();
                let admitted = semantic.admit_options(&command.args, common, &options).unwrap();
                assert_eq!(semantic.extraction.selected_rows().unwrap().unwrap().max_rows_per_step, 64);
                assert_eq!(admitted.compute.threads, threads.parse::<usize>().unwrap());
                assert_eq!(admitted.snapshot_pin.is_some(), snapshot);
                assert_eq!(semantic.extraction.budget(&command.args, admitted),
                    reference.extraction.budget(&reference_args, reference_limits));
                assert_eq!(semantic.extraction.mask_visits(), reference.extraction.mask_visits());
                assert_eq!(semantic.extraction.masks().max_trie_node_visits,
                    reference.extraction.masks().max_trie_node_visits);
                assert_eq!(semantic.extraction.masks().checkpoint_interval_nodes,
                    reference.extraction.masks().checkpoint_interval_nodes);
                assert_eq!(admitted.max_prompt_tokens + command.args.max_new_tokens - 1, command.args.context_tokens);
                assert_eq!(admitted.native, reference_limits.native);
                assert_eq!(semantic.validate_full_projection(&command.args).err(), Some(CandidateError::Arguments));
            }
        }
    }
}

#[test]
fn invalid_selected_semantic_ceiling_refuses_before_source_io_and_population_routes_stay_explicit() {
    for rows in [0, NANBEIGE_VOCAB_SIZE + 1, usize::MAX] {
        let rows = rows.to_string();
        let mut output = Vec::new();
        assert_eq!(command(&["--max-selected-rows", &rows]).execute(&mut NoRead, &mut output),
            Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
    assert!(one_off_definition().get_arguments().any(|arg| arg.get_long() == Some("max-selected-rows")));
    for definition in [definition(), corpus::definition()] {
        assert!(!definition.get_arguments().any(|arg| arg.get_long() == Some("max-selected-rows")));
    }
    for operation in jobs::definition().get_subcommands() {
        assert!(!operation.get_arguments().any(|arg| arg.get_long() == Some("max-selected-rows")));
    }
}
