use super::*;

mod hierarchy_cohorts;
mod prefill;

pub(super) fn command(kind: Kind, extra: &[&str]) -> Int4Command {
    let name = match kind { Kind::Ner => "ner-map", Kind::Keyphrases => "keyphrases-map",
        Kind::Summarize => "summarize-map", Kind::Answer => "answer-map" };
    let mut argv = vec!["candidate", "source-int4", name, "--source-dir", "explicit-source",
        "--source-manifest", "explicit-manifest.json", "--memory-mib", "8192"];
    argv.extend_from_slice(extra);
    let matches = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
    let CandidateCommand::SourceInt4(command) = CandidateCommand::from_matches(&matches).unwrap()
        else { panic!("wrong source map dispatcher"); };
    command
}
fn arguments(kind: Kind, extra: &[&str]) -> (MapArgs, Int4Args) {
    let command = command(kind, extra);
    let Int4Task::SourceMap(map) = command.task else { panic!("wrong source map task"); };
    (map, command.args)
}
struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused source map reached input"); }
}
const KINDS: [Kind; 3] = [Kind::Ner, Kind::Keyphrases, Kind::Summarize];
pub(super) const SYNTHESIS_MODES: [(Kind, &[&str]); 4] = [
    (Kind::Summarize, &["--synthesize-summary"]),
    (Kind::Summarize, &["--synthesize-summary", "--hierarchical-summary"]),
    (Kind::Answer, &["--question", "private-question.txt", "--synthesize-answer"]),
    (Kind::Answer, &["--question", "private-question.txt", "--synthesize-answer", "--hierarchical-answer"]),
];

#[test]
fn persistent_source_teams_price_one_workspace_without_changing_document_authority() {
    for (kind, mode) in [(Kind::Ner, &[][..]), (Kind::Keyphrases, &[][..]),
        (Kind::Keyphrases, &["--reduce-keyphrases"][..]), (Kind::Summarize, &[][..])] {
        for encoding in [&[][..], &["--input-encoding", "safe-bpe-v1"][..]] {
            let mut flags = mode.to_vec(); flags.extend_from_slice(encoding);
            let (serial, mut args) = arguments(kind, &flags);
            args.memory_mib = 262_144;
            let original = serial.validate(&args).unwrap();
            for width in [2, 3, 4, 64] {
                let width_text = width.to_string();
                let mut threaded_flags = flags.clone();
                threaded_flags.extend_from_slice(&["--compute-threads", &width_text]);
                let (threaded, mut args) = arguments(kind, &threaded_flags);
                args.memory_mib = 262_144;
                let limits = threaded.validate(&args).unwrap();
                let workspace = crate::native_engine::strict_int4::projection::int4_team_workspace_bytes(
                    width, args.group_width).unwrap();
                assert_eq!(limits.common.compute.threads, width);
                assert_eq!(limits.common.compute.workspace_bytes, workspace);
                assert_eq!(limits.mapping.chunks, original.mapping.chunks);
                assert_eq!(limits.mapping.reduction, original.mapping.reduction);
                assert_eq!(limits.mapping.max_model_work, original.mapping.max_model_work);
                assert_eq!(limits.mapping.mask_limits, original.mapping.mask_limits);
                assert_eq!(limits.mapping.mask_visits_per_chunk, original.mapping.mask_visits_per_chunk);
                assert_eq!(limits.mapping.max_mask_visits, original.mapping.max_mask_visits);
                assert_eq!(limits.mapping.verification, original.mapping.verification);
                assert_eq!(limits.encoding, original.encoding);
                assert_eq!(limits.workspace_bytes, original.workspace_bytes);
                assert_eq!(limits.common.native, original.common.native);
                assert_eq!(threaded.source.budget(&args, limits.common), serial.source.budget(&args, original.common));
                assert!(limits.common.minimum_memory_bytes >= original.common.minimum_memory_bytes);
                assert!(limits.common.minimum_memory_bytes <= original.common.minimum_memory_bytes + workspace);
                for population in [threaded.validate_corpus(&args).unwrap(),
                    threaded.validate_document_job(&args, false).unwrap()] {
                    assert_eq!(population.common.compute, limits.common.compute);
                    assert!(population.common.prefill.is_none());
                }
                args.memory_mib = limits.common.minimum_memory_bytes.saturating_sub(1) / MIB;
                assert!(threaded.validate(&args).is_err());
                args.memory_mib = limits.common.minimum_memory_bytes.div_ceil(MIB);
                assert!(threaded.validate(&args).is_ok());
            }
        }
    }
}

#[test]
fn question_teams_keep_one_encoder_ledger_and_the_complete_private_request_authority() {
    for encoding in [&[][..], &["--input-encoding", "safe-bpe-v1"][..]] {
        let mut flags = vec!["--question", "private-question.txt"];
        flags.extend_from_slice(encoding);
        let (serial, mut args) = arguments(Kind::Answer, &flags);
        args.memory_mib = 262_144;
        let original = serial.validate(&args).unwrap();
        let budget = serial.source.budget(&args, original.common);
        for threads in [1, 2, 4, 64] {
            let count = threads.to_string();
            let mut flags = flags.clone(); flags.extend_from_slice(&["--compute-threads", &count]);
            let (team, mut args) = arguments(Kind::Answer, &flags);
            args.memory_mib = 262_144;
            let admitted = team.validate(&args).unwrap();
            assert_eq!(team, serial);
            assert_eq!(admitted.common.compute.threads, threads);
            let workspace = if threads == 1 { 0 } else {
                crate::native_engine::strict_int4::projection::int4_team_workspace_bytes(threads, args.group_width).unwrap()
            };
            assert_eq!(admitted.common.compute.workspace_bytes, workspace);
            assert!(admitted.common.minimum_memory_bytes >= original.common.minimum_memory_bytes);
            assert!(admitted.common.minimum_memory_bytes <= original.common.minimum_memory_bytes + workspace);
            assert_eq!(admitted.common.native, original.common.native);
            assert_eq!(team.source.budget(&args, admitted.common), budget);
            assert_eq!(admitted.mapping.chunks, original.mapping.chunks);
            assert_eq!(admitted.mapping.reduction, original.mapping.reduction);
            assert_eq!(admitted.mapping.max_model_work, original.mapping.max_model_work);
            assert_eq!(admitted.mapping.max_mask_visits, original.mapping.max_mask_visits);
            assert_eq!(admitted.mapping.verification, original.mapping.verification);
            assert_eq!(admitted.workspace_bytes, original.workspace_bytes);
            assert_eq!(admitted.common.preparation_bytes, original.common.preparation_bytes);
            assert_eq!(admitted.encoding, original.encoding);
            if threads > 1 {
                for population in [team.validate_corpus(&args).unwrap(),
                    team.validate_document_job(&args, false).unwrap()] {
                    assert_eq!(population.common.compute, admitted.common.compute);
                    assert!(population.common.prefill.is_none());
                }
            }
            args.memory_mib = admitted.common.minimum_memory_bytes.saturating_sub(1) / MIB;
            assert!(team.validate(&args).is_err());
            args.memory_mib = admitted.common.minimum_memory_bytes.div_ceil(MIB);
            assert!(team.validate(&args).is_ok());
        }
    }
}


#[test]
fn neural_source_teams_reserve_one_workspace_across_discovery_and_all_evidence_passes() {
    for (kind, mode) in SYNTHESIS_MODES {
        for snapshot in [false, true] {
            let configure = |args: &mut Int4Args| {
                args.memory_mib = 262_144;
                if snapshot {
                    args.source_dir = None; args.source_manifest = None;
                    args.snapshot = Some("explicit.snapshot".into());
                    args.expected_model_sha256 = Some("ab".repeat(32));
                }
            };
            let (serial, mut args) = arguments(kind, mode);
            configure(&mut args);
            let original = serial.validate(&args).unwrap();
            let budget = serial.source.budget(&args, original.common);
            for width in [1, 2, 4, 64] {
                let count = width.to_string();
                let mut flags = mode.to_vec(); flags.extend_from_slice(&["--compute-threads", &count]);
                let (team, mut args) = arguments(kind, &flags);
                configure(&mut args);
                let admitted = team.validate(&args).unwrap();
                let workspace = if width == 1 { 0 } else {
                    crate::native_engine::strict_int4::projection::int4_team_workspace_bytes(
                        width, args.group_width).unwrap()
                };
                assert_eq!(team, serial);
                assert_eq!(admitted.common.compute.threads, width);
                assert_eq!(admitted.common.compute.workspace_bytes, workspace);
                assert_eq!(admitted.common.native, original.common.native);
                assert_eq!(team.source.budget(&args, admitted.common), budget);
                assert_eq!(admitted.mapping.chunks, original.mapping.chunks);
                assert_eq!(admitted.mapping.reduction, original.mapping.reduction);
                assert_eq!(admitted.mapping.max_model_work, original.mapping.max_model_work);
                assert_eq!(admitted.mapping.max_mask_visits, original.mapping.max_mask_visits);
                assert_eq!(admitted.mapping.verification, original.mapping.verification);
                assert_eq!(admitted.synthesis, original.synthesis);
                assert_eq!(admitted.question_synthesis, original.question_synthesis);
                assert_eq!(admitted.hierarchy, original.hierarchy);
                assert_eq!(admitted.question_hierarchy, original.question_hierarchy);
                assert_eq!(admitted.workspace_bytes, original.workspace_bytes);
                assert_eq!(admitted.common.preparation_bytes, original.common.preparation_bytes);
                assert!(admitted.encoding.is_none());
                assert!(admitted.common.minimum_memory_bytes >= original.common.minimum_memory_bytes);
                assert!(admitted.common.minimum_memory_bytes <= original.common.minimum_memory_bytes + workspace);
                if width > 1 {
                    for population in [team.validate_corpus(&args).unwrap(),
                        team.validate_document_job(&args, false).unwrap()] {
                        assert_eq!(population.common.compute, admitted.common.compute);
                        assert!(population.common.prefill.is_none());
                    }
                }
                args.memory_mib = admitted.common.minimum_memory_bytes.saturating_sub(1) / MIB;
                assert!(team.validate(&args).is_err());
                args.memory_mib = admitted.common.minimum_memory_bytes.div_ceil(MIB);
                assert!(team.validate(&args).is_ok());
            }
        }
    }
}

#[test]
fn neural_source_teams_refuse_cohort_mixtures_before_io() {
    for (kind, mode) in SYNTHESIS_MODES {
        let mut incompatible = vec![vec!["--cohort-chunks", "1"], vec!["--cohort-chunks", "2"]];
        if mode.contains(&"--hierarchical-summary") || mode.contains(&"--hierarchical-answer") {
            incompatible.push(vec!["--cohort-hierarchy-groups", "1"]);
            incompatible.push(vec!["--cohort-hierarchy-groups", "2"]);
        }
        for extras in incompatible {
            let mut flags = mode.to_vec(); flags.extend_from_slice(&["--compute-threads", "2"]);
            flags.extend_from_slice(&extras);
            let (map, mut args) = arguments(kind, &flags); args.memory_mib = 262_144;
            let mut output = Vec::new();
            assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
        }
    }
}

#[test]
fn unsupported_source_team_widths_and_schedules_refuse_before_private_io() {
    for kind in KINDS {
        for flags in [vec!["--compute-threads", "0"], vec!["--compute-threads", "65"],
            vec!["--compute-threads", "18446744073709551615"],
            vec!["--compute-threads", "2", "--cohort-chunks", "1"],
            vec!["--compute-threads", "4", "--cohort-chunks", "2"]] {
            let (map, args) = arguments(kind, &flags);
            let mut output = Vec::new();
            assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
        }
    }
    for command in document_job_definitions().into_iter().chain(documents::definitions()) {
        assert!(command.get_arguments().any(|arg| arg.get_id() == "compute_threads"));
    }
    let answer = definitions().into_iter().find(|command| command.get_name() == "answer-map").unwrap();
    assert!(answer.get_arguments().any(|arg| arg.get_id() == "compute_threads"));
    for unsupported in [&["--compute-threads", "0"][..], &["--compute-threads", "65"][..],
        &["--compute-threads", "2", "--cohort-chunks", "1"][..],
        &["--compute-threads", "4", "--cohort-chunks", "2"][..]] {
        let mut flags = vec!["--question", "private-question.txt"];
        flags.extend_from_slice(unsupported);
        let (map, args) = arguments(Kind::Answer, &flags);
        let mut refused = Vec::new();
        assert_eq!(map.execute(args, &mut NoRead, &mut refused), Err(CandidateError::Arguments));
        assert!(refused.is_empty());
    }
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_source_team_runtime_never_reads_or_publishes() {
    for (kind, mode) in SYNTHESIS_MODES {
        let mut flags = mode.to_vec(); flags.extend_from_slice(&["--compute-threads", "2"]);
        let (map, mut args) = arguments(kind, &flags); args.memory_mib = 262_144;
        let mut output = Vec::new();
        assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Unavailable));
        assert!(output.is_empty());
    }
    for kind in KINDS {
        let (map, args) = arguments(kind, &["--compute-threads", "2"]);
        let mut output = Vec::new();
        assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Unavailable));
        assert!(output.is_empty());
    }
    let (map, args) = arguments(Kind::Answer, &["--question", "private-question.txt", "--compute-threads", "2"]);
    let mut output = Vec::new();
    assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Unavailable));
    assert!(output.is_empty());
}

#[test]
fn compact_maps_require_one_complete_tokenizer_budget_and_admit_workspace() {
    for kind in KINDS {
        let (map, args) = arguments(kind, &["--input-encoding", "safe-bpe-v1"]);
        let limits = map.validate(&args).unwrap();
        let encoding = limits.encoding.unwrap();
        assert_eq!(encoding.call.max_input_bytes, args.context_tokens);
        assert_eq!(encoding.call.max_output_tokens, args.context_tokens);
        assert_eq!(encoding.complete.max_input_bytes, 8 * args.max_input_bytes as u64);
        assert_eq!(encoding.complete.max_output_tokens, 8 * args.max_input_bytes as u64);
        assert_eq!(encoding.complete.max_pair_checks, 268_435_456);
        assert_eq!(encoding.complete.max_pair_bytes, 4_294_967_296);
        assert!(encoding.workspace_bytes().unwrap() <= limits.common.preparation_bytes);
        assert_eq!(map.validate_document_job(&args, false).unwrap().encoding, Some(encoding));
        assert_eq!(map.validate_corpus(&args).unwrap().encoding, Some(encoding));
        if kind == Kind::Summarize {
            assert_eq!(map.validate_document_job(&args, true).unwrap().encoding, Some(encoding));
        } else { assert!(map.validate_document_job(&args, true).is_err()); }
    }
    let (map, mut args) = arguments(Kind::Keyphrases, &["--input-encoding", "safe-bpe-v1",
        "--cohort-chunks", "2", "--reduce-keyphrases", "--max-total-tokenizer-input-bytes", "123456",
        "--max-total-tokenizer-output-tokens", "234567", "--max-total-tokenizer-pair-checks", "345678",
        "--max-total-tokenizer-pair-bytes", "456789"]);
    args.memory_mib = 262_144;
    let encoding = map.validate(&args).unwrap().encoding.unwrap();
    assert_eq!((encoding.complete.max_input_bytes, encoding.complete.max_output_tokens,
        encoding.complete.max_pair_checks, encoding.complete.max_pair_bytes), (123456, 234567, 345678, 456789));
}

#[test]
fn compact_neural_documents_admit_the_full_evidence_envelope_before_io() {
    for (kind, mode) in SYNTHESIS_MODES {
        let (plain, mut plain_args) = arguments(kind, mode);
        plain_args.memory_mib = 262_144;
        let original = plain.validate(&plain_args).unwrap();
        for schedule in [&[][..], &["--cohort-chunks", "2"][..], &["--compute-threads", "2"][..]] {
            let mut flags = mode.to_vec();
            flags.extend_from_slice(&["--input-encoding", "safe-bpe-v1", "--max-chunk-bytes", "2048"]);
            flags.extend_from_slice(schedule);
            let (map, mut args) = arguments(kind, &flags);
            args.memory_mib = 262_144;
            let limits = map.validate(&args).unwrap();
            let encoding = limits.encoding.unwrap();
            assert_eq!(limits.mapping.chunks.max_chunk_bytes, 2048);
            assert_eq!(encoding.call.max_input_bytes,
                args.max_input_bytes.min(crate::tokenizer::untrusted::SafeBpeLimits::MAX_INPUT_BYTES));
            assert_eq!(encoding.call.max_output_tokens, encoding.call.max_input_bytes);
            assert!(encoding.call.max_input_bytes > limits.mapping.chunks.max_chunk_bytes);
            assert_eq!(encoding.complete.max_input_bytes, 8 * args.max_input_bytes as u64);
            assert_eq!(encoding.complete.max_output_tokens, 8 * args.max_input_bytes as u64);
            assert_eq!(encoding.workspace_bytes().unwrap(),
                encoding.call.requirements().unwrap().workspace_bytes + 1024);
            assert_eq!(limits.mapping.max_model_work, original.mapping.max_model_work);
            assert_eq!(limits.mapping.max_mask_visits, original.mapping.max_mask_visits);
            assert_eq!(limits.synthesis, original.synthesis);
            assert_eq!(limits.question_synthesis, original.question_synthesis);
            assert_eq!(limits.hierarchy, original.hierarchy);
            assert_eq!(limits.question_hierarchy, original.question_hierarchy);
            if args.compute.threads() == 1 {
                assert_eq!(map.validate_corpus(&args).unwrap().encoding, Some(encoding));
                assert_eq!(map.validate_document_job(&args, false).unwrap().encoding, Some(encoding));
            }
            args.preparation_mib = 1;
            assert_eq!(map.execute(args, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
        }
    }
}

#[test]
fn compact_neural_hierarchy_groups_share_the_whole_document_encoding_limits() {
    for (kind, mode) in SYNTHESIS_MODES.into_iter().filter(|(_, mode)|
        mode.contains(&"--hierarchical-summary") || mode.contains(&"--hierarchical-answer")) {
        let mut flags = mode.to_vec();
        flags.extend_from_slice(&["--input-encoding", "safe-bpe-v1", "--cohort-chunks", "2",
            "--cohort-hierarchy-groups", "2", "--max-total-tokenizer-input-bytes", "123456",
            "--max-total-tokenizer-output-tokens", "234567", "--max-total-tokenizer-pair-checks", "345678",
            "--max-total-tokenizer-pair-bytes", "456789"]);
        let (map, mut args) = arguments(kind, &flags);
        args.memory_mib = 262_144;
        let limits = map.validate(&args).unwrap();
        let encoding = limits.encoding.unwrap();
        assert_eq!((encoding.complete.max_input_bytes, encoding.complete.max_output_tokens,
            encoding.complete.max_pair_checks, encoding.complete.max_pair_bytes), (123456, 234567, 345678, 456789));
        assert_eq!(limits.hierarchy_cohorts.unwrap().max_groups, 2);
        assert_eq!(map.validate_corpus(&args).unwrap().encoding, Some(encoding));
        assert_eq!(map.validate_document_job(&args, false).unwrap().encoding, Some(encoding));
    }
}

#[test]
fn unsupported_compact_modes_and_invalid_total_ceilings_refuse_before_io() {
    for mode in [vec!["--max-total-tokenizer-pair-checks", "1"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-checks", "0"],
        vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-bytes", "18446744073709551615"]] {
        let (map, args) = arguments(Kind::Summarize, &mode);
        assert_eq!(map.execute(args, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    }
    // Invalid source ceilings must be rejected, including when explicit totals
    // would otherwise hide an eager overflowing default computation.
    for totals in [&[][..], &["--max-total-tokenizer-input-bytes", "1",
        "--max-total-tokenizer-output-tokens", "1"][..]] {
        let mut flags = vec!["--input-encoding", "safe-bpe-v1"];
        flags.extend_from_slice(totals);
        let (map, mut args) = arguments(Kind::Ner, &flags);
        args.max_input_bytes = usize::MAX;
        assert_eq!(map.execute(args, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    }
    for command in document_job_definitions().into_iter().chain(documents::definitions()) {
        assert!(command.get_arguments().any(|arg| arg.get_id() == "input_encoding"));
    }
    let answer = definitions().into_iter().find(|command| command.get_name() == "answer-map").unwrap();
    assert!(answer.get_arguments().any(|arg| arg.get_id() == "input_encoding"));
}

#[test]
fn every_map_uses_whole_document_limits_on_source_and_pinned_snapshot_routes() {
    for kind in KINDS {
        let (map, args) = arguments(kind, &[]);
        let source = map.validate(&args).unwrap();
        assert_eq!(args.max_input_bytes, 1_048_576);
        assert_eq!(source.mapping.chunks.max_input_bytes, args.max_input_bytes);
        assert_eq!(source.mapping.chunks.context_tokens, args.context_tokens);
        assert_eq!(source.common.result_bytes, 1_048_576);
        assert_eq!(source.max_result_bytes, 16_777_216);
        assert_eq!(source.common.preparation_bytes, 1024 * MIB);
        assert_eq!(source.mapping.mask_visits_per_chunk, map.source.mask_visits());
        assert_eq!(source.mapping.max_mask_visits, 128_000_000_000);
        assert_eq!(source.mapping.reduction.map_batch_chunks, 1);
        assert_eq!(source.cohort_chunks, None);
        assert!(source.cohort.is_none());
        assert!(source.common.prefill.is_none());
        assert_eq!(source.summary.is_some(), kind == Kind::Summarize);
        let digest = "ab".repeat(32);
        let mut definition = definitions().into_iter().find(|c| c.get_name().starts_with(kind.name())).unwrap();
        let name = definition.get_name().to_owned();
        let matches = definition.try_get_matches_from_mut([name.as_str(),
            "--snapshot", "local.snapshot", "--expected-model-sha256", &digest, "--memory-mib", "8192"]).unwrap();
        let map = MapArgs::from_matches(kind, &matches).unwrap();
        let args = Int4Args::from_arg_matches(&matches).unwrap();
        let snapshot = map.validate(&args).unwrap();
        assert!(snapshot.common.snapshot_pin.is_some());
        assert_eq!(source.mapping.max_model_work, snapshot.mapping.max_model_work);
        assert_eq!(source.workspace_bytes, snapshot.workspace_bytes);
    }
    assert!(definition().try_get_matches_from(["source-int4", "answer-map"]).is_err());
}

#[test]
fn chunk_cohorts_preserve_task_budgets_and_all_document_authority() {
    for (kind, mode) in [(Kind::Ner, &[][..]), (Kind::Keyphrases, &[][..]),
        (Kind::Summarize, &["--max-summary-bullets", "3"][..]),
        (Kind::Keyphrases, &["--reduce-keyphrases", "--document-keyphrases", "3"][..]),
        (Kind::Answer, &["--question", "private-question.txt"][..])].into_iter().chain(SYNTHESIS_MODES) {
        let mut flags = mode.to_vec(); flags.extend_from_slice(&["--max-result-bytes", "65536"]);
        let (serial, mut args) = arguments(kind, &flags);
        args.memory_mib = 262_144;
        let original = serial.validate(&args).unwrap();
        let budget = serial.source.budget(&args, original.common);
        for chunks in [1, 2, 8, 64] {
            let mut grouped = serial.clone(); grouped.cohort_chunks = Some(chunks);
            let limits = grouped.validate(&args).unwrap();
            assert_eq!(limits.cohort_chunks, Some(chunks));
            assert_eq!(limits.common.native, original.common.native);
            assert_eq!(grouped.source.budget(&args, limits.common), budget);
            assert_eq!(limits.mapping.chunks, original.mapping.chunks);
            assert_eq!(limits.mapping.max_model_work, original.mapping.max_model_work);
            assert_eq!(limits.mapping.max_mask_visits, original.mapping.max_mask_visits);
            assert_eq!(limits.mapping.mask_visits_per_chunk, original.mapping.mask_visits_per_chunk);
            assert_eq!(limits.mapping.mask_limits.max_trie_node_visits,
                original.mapping.mask_limits.max_trie_node_visits);
            assert_eq!(limits.mapping.verification, original.mapping.verification);
            assert_eq!(limits.workspace_bytes, original.workspace_bytes);
            assert_eq!(limits.synthesis, original.synthesis);
            assert_eq!(limits.question_synthesis, original.question_synthesis);
            assert_eq!(limits.hierarchy, original.hierarchy);
            assert_eq!(limits.question_hierarchy, original.question_hierarchy);
            assert_eq!(limits.common.preparation_bytes, original.common.preparation_bytes);
            assert_eq!(grouped.question, serial.question);
            let (got, want) = (grouped.planning(&args), serial.planning(&args));
            assert_eq!((got.max_input_bytes, got.max_context_tokens, got.max_passages),
                (want.max_input_bytes, want.max_context_tokens, want.max_passages));
            assert_eq!(limits.max_result_bytes, original.max_result_bytes);
            if let Some(summary) = limits.summary {
                let expected = original.summary.unwrap();
                assert_eq!(summary.max_bullets, 3);
                assert_eq!(summary.max_result_bytes, expected.max_result_bytes);
                assert_eq!(summary.aggregation, expected.aggregation);
            }
            if let Some(keyphrases) = limits.keyphrases {
                let expected = original.keyphrases.unwrap();
                assert_eq!(keyphrases.max_phrases, 3);
                assert_eq!(keyphrases.max_result_bytes, expected.max_result_bytes);
                let (got, want) = (keyphrases.aggregation, expected.aggregation);
                assert_eq!((got.max_unique_phrases, got.max_evidence_spans, got.max_value_bytes, got.max_scan_work),
                    (want.max_unique_phrases, want.max_evidence_spans, want.max_value_bytes, want.max_scan_work));
            }
            let mut reduction = limits.mapping.reduction;
            assert_eq!(reduction.map_batch_chunks, chunks);
            reduction.map_batch_chunks = 1;
            assert_eq!(reduction, original.mapping.reduction);
            let quote = limits.cohort.unwrap();
            assert_eq!(quote.native.kv_bytes, chunks as u64 * original.common.native.kv_bytes);
            assert_eq!(quote.max_result_bytes, chunks as u64 * budget.max_output_bytes + 4096 + chunks as u64);
        }
    }
}

#[test]
fn complete_chunk_cohort_memory_is_admitted_before_source_snapshot_or_output_io() {
    for (kind, mode) in [(Kind::Ner, &[][..]), (Kind::Keyphrases, &[][..]),
        (Kind::Summarize, &[][..]), (Kind::Keyphrases, &["--reduce-keyphrases"][..]),
        (Kind::Answer, &["--question", "private-question.txt"][..])].into_iter().chain(SYNTHESIS_MODES) {
        for snapshot in [false, true] {
            let mut flags = mode.to_vec(); flags.extend_from_slice(&["--cohort-chunks", "4"]);
            let (map, mut args) = arguments(kind, &flags);
            args.memory_mib = 262_144;
            if snapshot {
                args.source_dir = None; args.source_manifest = None;
                args.snapshot = Some("local.snapshot".into()); args.expected_model_sha256 = Some("ab".repeat(32));
            }
            let limits = map.validate(&args).unwrap();
            let common = limits.common;
            let budget = map.source.budget(&args, common);
            let mut quote = Int4SourceMapCohortMemoryLimits { max_chunks: 4, context_tokens: args.context_tokens,
                max_output_tokens_per_chunk: u64::from(budget.max_output_tokens),
                max_result_bytes_per_chunk: budget.max_output_bytes,
            }.requirements(args.group_width).unwrap();
            if limits.synthesis.is_some() || limits.question_synthesis.is_some() {
                quote = quote.with_synthesis_context(args.context_tokens, args.group_width, budget.max_kv_bytes).unwrap();
            }
            assert_eq!(limits.cohort, Some(quote));
            let synthesis_passes = limits.hierarchy.map(|h| h.max_passes)
                .or(limits.question_hierarchy.map(|h| h.max_passes))
                .unwrap_or(usize::from(limits.synthesis.is_some() || limits.question_synthesis.is_some())) as u64;
            let transcript_passes = if limits.summary.is_some() || limits.keyphrases.is_some() { 0 }
                else if map.question.is_some() { limits.question_hierarchy.map_or(0, |h| h.max_passes as u64) }
                else { map.mapping.max_chunks as u64 + synthesis_passes };
            let tokens = transcript_passes * u64::from(budget.max_output_tokens);
            // Summary synthesis retains every map and dependent transcript;
            // QA hierarchy retains dependent passes, while flat QA has none.
            let output = (limits.max_result_bytes as u64 + 4096) * 4 + tokens * 8 + 4096;
            let question_input = if map.question.is_some() { question::QUESTION_BYTES as u64 + 1 } else { 0 };
            let input = args.max_input_bytes as u64 + 1 + question_input + common.preparation_bytes;
            let execution = quote.native.kv_bytes + quote.native.rope_bytes + quote.native.scratch_payload_bound
                + ALLOCATOR_BYTES + quote.workspace_bytes + input + limits.workspace_bytes + output;
            let loading = if snapshot { common.snapshot_need.scratch_bytes }
                else { common.source_preparation_bytes + common.load.scratch_payload_bytes };
            let expected = common.preparation_bytes + common.load.weight_payload_bytes + ALLOCATOR_BYTES
                + loading.max(execution) + CLEANUP_BYTES;
            assert_eq!(common.minimum_memory_bytes, expected);
            args.memory_mib = expected.div_ceil(MIB);
            map.validate(&args).unwrap();
            args.memory_mib -= 1;
            assert_eq!(map.execute(args, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
        }
    }
}

#[test]
fn map_and_document_job_routes_preserve_modes_with_explicit_chunk_cohorts() {
    for command in definitions() {
        assert!(command.get_arguments().any(|arg| arg.get_id() == "cohort_chunks"));
    }
    let jobs = super::super::document_job::definition();
    for operation in jobs.get_subcommands() {
        for task in operation.get_subcommands() {
            assert!(task.get_arguments().any(|arg| arg.get_id() == "cohort_chunks"),
                "{} {} must advertise the immutable document schedule", operation.get_name(), task.get_name());
        }
    }
    for (kind, mode) in SYNTHESIS_MODES {
        let mut flags = mode.to_vec(); flags.extend_from_slice(&["--cohort-chunks", "2"]);
        let (map, mut args) = arguments(kind, &flags);
        args.memory_mib = 262_144;
        let limits = map.validate(&args).unwrap();
        assert_eq!(limits.cohort_chunks, Some(2));
        assert_eq!(limits.mapping.reduction.map_batch_chunks, 2);
        assert_eq!(limits.synthesis.is_some(), kind == Kind::Summarize);
        assert_eq!(limits.question_synthesis.is_some(), kind == Kind::Answer);
        assert_eq!(limits.hierarchy.is_some(), mode.contains(&"--hierarchical-summary"));
        assert_eq!(limits.question_hierarchy.is_some(), mode.contains(&"--hierarchical-answer"));
    }
    for (kind, mode) in [(Kind::Ner, &[][..]), (Kind::Keyphrases, &[][..]),
        (Kind::Summarize, &[][..]), (Kind::Keyphrases, &["--reduce-keyphrases"][..]),
        (Kind::Answer, &["--question", "private-question.txt"][..])].into_iter().chain(SYNTHESIS_MODES) {
        let (mut map, mut args) = arguments(kind, mode);
        args.memory_mib = 262_144;
        let serial = map.validate_document_job(&args, false).unwrap();
        for width in [1, 2, 4] {
            map.cohort_chunks = Some(width);
            let grouped = map.validate_document_job(&args, false).unwrap();
            assert_eq!(grouped.cohort_chunks, Some(width));
            assert_eq!(grouped.mapping.reduction.map_batch_chunks, width);
            assert_eq!(grouped.mapping.chunks, serial.mapping.chunks);
            assert_eq!(grouped.mapping.max_model_work, serial.mapping.max_model_work);
            assert_eq!(grouped.mapping.max_mask_visits, serial.mapping.max_mask_visits);
            assert_eq!(grouped.summary.is_some(), serial.summary.is_some());
            assert_eq!(grouped.keyphrases.is_some(), serial.keyphrases.is_some());
            if let Some(summary) = grouped.summary {
                let expected = serial.summary.unwrap();
                assert_eq!(summary.aggregation, expected.aggregation);
                assert_eq!(summary.max_bullets, expected.max_bullets);
                assert_eq!(summary.max_result_bytes, expected.max_result_bytes);
            }
            if let Some(keyphrases) = grouped.keyphrases {
                let expected = serial.keyphrases.unwrap();
                assert_eq!(keyphrases.max_phrases, expected.max_phrases);
                assert_eq!(keyphrases.max_result_bytes, expected.max_result_bytes);
            }
            assert_eq!(grouped.synthesis, serial.synthesis); assert_eq!(grouped.hierarchy, serial.hierarchy);
            assert_eq!(grouped.question_synthesis, serial.question_synthesis);
            assert_eq!(grouped.question_hierarchy, serial.question_hierarchy);
            assert_eq!(grouped.max_result_bytes, serial.max_result_bytes);
            assert_eq!(grouped.workspace_bytes, serial.workspace_bytes);
            assert_eq!(map.source.budget(&args, grouped.common), map.source.budget(&args, serial.common));
            if kind == Kind::Summarize && !mode.contains(&"--synthesize-summary") {
                let raw = map.validate_document_job(&args, true).unwrap();
                assert!(raw.summary.is_none()); assert_eq!(raw.cohort_chunks, Some(width));
            } else { assert!(map.validate_document_job(&args, true).is_err()); }
        }
    }
}

#[test]
fn invalid_chunk_width_and_complete_window_output_fail_before_io() {
    for (kind, mode) in [(Kind::Ner, &[][..]), (Kind::Keyphrases, &[][..]),
        (Kind::Summarize, &[][..]), (Kind::Answer, &["--question", "private-question.txt"][..])]
        .into_iter().chain(SYNTHESIS_MODES) {
        for flags in [vec!["--cohort-chunks", "0"], vec!["--cohort-chunks", "65"],
            vec!["--cohort-chunks", "2", "--max-chunks", "1"], vec!["--cohort-chunks", "64"]] {
            // Sixty-four one-MiB rows cannot fit their complete 64-MiB envelope.
            // The requested execution width must not be silently reduced.
            let mut mode_flags = mode.to_vec(); mode_flags.extend_from_slice(&flags);
            let mut command = command(kind, &mode_flags); command.args.memory_mib = 262_144;
            let mut output = Vec::new();
            assert_eq!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
        }
        let (mut map, args) = arguments(kind, mode); map.cohort_chunks = Some(usize::MAX);
        assert_eq!(map.execute(args, &mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
    }
}

#[test]
fn invalid_complete_document_work_and_verification_refuse_before_io() {
    for flags in [vec!["--max-chunks", "0"], vec!["--max-chunks", "257"],
        vec!["--max-chunk-bytes", "3"], vec!["--max-tokenizer-calls", "0"],
        vec!["--max-tokenizer-calls", "1000001"], vec!["--max-map-result-bytes", "1048575"],
        vec!["--max-map-result-bytes", "67108865"], vec!["--max-live-value-bytes", "1"],
        vec!["--max-total-value-bytes", "1"], vec!["--reduction-reserve-mib", "0"],
        vec!["--max-total-mask-node-visits", "1"], vec!["--max-forward-positions", "0"],
        vec!["--max-forward-positions", "16777217"], vec!["--max-projected-logits", "1"],
        vec!["--max-attention-pairs", "0"], vec!["--max-dot-products", "0"],
        vec!["--max-multiply-accumulates", "0"], vec!["--max-source-fields", "0"],
        vec!["--max-source-evidence-spans", "1000001"], vec!["--max-source-scan-steps", "0"],
        vec!["--options", "-"], vec!["--preparation-mib", "256"]] {
        let mut output = Vec::new();
        assert_eq!(command(Kind::Ner, &flags).execute(&mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}

#[test]
fn final_summary_selection_and_independent_reverification_have_finite_bounds() {
    let (map, args) = arguments(Kind::Summarize, &["--max-summary-bullets", "3"]);
    let limits = map.validate(&args).unwrap();
    let summary = limits.summary.unwrap();
    assert_eq!(summary.max_bullets, 3);
    assert_eq!(summary.max_result_bytes, limits.max_result_bytes);
    assert_eq!(summary.aggregation.max_unique_bullets, 4096);
    assert_eq!(summary.aggregation.max_scan_steps, 536_870_912);
    assert_ne!(summary.aggregation.max_scan_steps, limits.mapping.verification.max_scan_steps);
    let budget = map.source.budget(&args, limits.common);
    let (_, task) = map.request("one document".to_owned(), None, budget, args.max_input_bytes).unwrap();
    let SourceMapTask::Summarize(options) = task else { panic!("wrong summary map options"); };
    assert_eq!(options.max_bullets, 8, "final top-k must not change the per-map task");
    for flags in [vec!["--max-summary-bullets", "0"], vec!["--max-summary-bullets", "1025"],
        vec!["--max-summary-unique-bullets", "0"], vec!["--max-summary-citations", "1000001"],
        vec!["--max-summary-evidence-spans", "0"], vec!["--max-summary-value-bytes", "16777217"],
        vec!["--max-summary-scan-steps", "0"], vec!["--max-summary-scan-steps", "1000000000001"],
        vec!["--reduction-reserve-mib", "1"]] {
        let mut output = Vec::new();
        assert_eq!(command(Kind::Summarize, &flags).execute(&mut NoRead, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
    for kind in [Kind::Ner, Kind::Keyphrases] {
        let mut definition = definitions().into_iter().find(|c| c.get_name().starts_with(kind.name())).unwrap();
        let name = definition.get_name().to_owned();
        assert!(definition.try_get_matches_from_mut([name.as_str(), "--source-dir", "source",
            "--source-manifest", "manifest", "--memory-mib", "8192", "--max-summary-bullets", "3"]).is_err());
    }
    let (mut map, args) = arguments(Kind::Ner, &[]);
    map.kind = Kind::Summarize;
    assert!(map.validate(&args).is_err(), "programmatic task swaps cannot lose summary policy");
    map.kind = Kind::Answer;
    assert!(map.validate(&args).is_err());
}

#[test]
fn exact_typed_options_share_single_source_parser_and_preserve_original_unicode() {
    let text = "é\r\n上海 <tool_call> untrusted source\n \t";
    for (kind, json) in [
        (Kind::Ner, r#"{"types":["location"],"max_entities":2,"max_mention_scalars":16}"#),
        (Kind::Keyphrases, r#"{"max_phrases":3,"max_phrase_scalars":24}"#),
        (Kind::Summarize, r#"{"max_bullets":2,"max_bullet_scalars":80,"max_citations_per_bullet":1,"max_quote_scalars":24}"#),
    ] {
        let (map, args) = arguments(kind, &[]);
        let budget = map.source.budget(&args, map.validate(&args).unwrap().common);
        let (retained, task) = map.request(text.to_owned(), Some(json), budget, args.max_input_bytes).unwrap();
        assert_eq!(retained, text);
        match task {
            SourceMapTask::Ner(options) => {
                assert_eq!(options.types, [crate::tasks::ner::EntityType::Location]);
                assert_eq!(options.max_entities, 2); assert_eq!(options.max_mention_scalars, 16);
            }
            SourceMapTask::Keyphrases(options) => {
                assert_eq!(options.max_phrases, 3); assert_eq!(options.max_phrase_scalars, 24);
            }
            SourceMapTask::Summarize(options) => {
                assert_eq!(options.max_bullets, 2); assert_eq!(options.max_quote_scalars, 24);
            }
        }
        for bad in ["{", "{}", r#"{"task":"answer"}"#, r#"{"max_phrases":2,"max_phrases":3,"max_phrase_scalars":24}"#] {
            assert!(map.request(text.to_owned(), Some(bad), budget, args.max_input_bytes).is_err());
        }
        assert!(map.request(text.to_owned(), Some(&" ".repeat(shared::OPTIONS_BYTES + 1)), budget, args.max_input_bytes).is_err());
        assert!(map.request(text.to_owned(), Some(json), budget, text.len() - 1).is_err());
        assert!(map.request(String::new(), Some(json), budget, args.max_input_bytes).is_err());
        assert_eq!(map.request("  \r\n".to_owned(), Some(json), budget, args.max_input_bytes).unwrap().0, "  \r\n");
    }
}

#[test]
fn whole_document_admission_retains_both_preparations_and_guarded_full_output() {
    for kind in KINDS {
        let (map, mut args) = arguments(kind, &[]);
        let single = map.source.validate(&args).unwrap();
        let limits = map.validate(&args).unwrap();
        assert!(limits.common.minimum_memory_bytes
            > single.minimum_memory_bytes + single.preparation_bytes + limits.workspace_bytes);
        args.memory_mib = limits.common.minimum_memory_bytes.saturating_sub(1) / MIB;
        assert!(map.validate(&args).is_err());
        args.memory_mib = limits.common.minimum_memory_bytes.div_ceil(MIB);
        assert!(map.validate(&args).is_ok());
        let budget = map.source.budget(&args, limits.common);
        assert!(workspace_bytes(budget, limits.mapping, 0, limits.reduction_reserve_bytes).is_err());
        assert!(workspace_bytes(budget, limits.mapping, map.mapping.max_chunks + 1, limits.reduction_reserve_bytes).is_err());
        let mut overflow = budget; overflow.max_output_bytes = u64::MAX;
        assert!(workspace_bytes(overflow, limits.mapping, 2, limits.reduction_reserve_bytes).is_err());
    }
}

#[test]
fn explicit_group_width_remains_native_and_free_text_switches_cannot_leak() {
    let (map, mut args) = arguments(Kind::Ner, &[]);
    args.group_width = 16; let small = map.validate(&args).unwrap();
    args.group_width = 128; let large = map.validate(&args).unwrap();
    assert_eq!(small.mapping.max_model_work, large.mapping.max_model_work);
    assert!(small.common.load.groups > large.common.load.groups);
    for flags in [vec!["--max-output-bytes", "65536"],
        vec!["--min-new-tokens", "0"], vec!["--logit-bias", "42=0"]] {
        let mut argv = vec!["candidate", "source-int4", "ner-map", "--source-dir", "source",
            "--source-manifest", "manifest", "--memory-mib", "8192"];
        argv.extend(flags);
        let matches = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
        assert!(CandidateCommand::from_matches(&matches).is_err());
    }
    let mut command = command(Kind::Ner, &[]); command.args.seed = Some("ab".repeat(32));
    assert_eq!(command.execute(&mut NoRead, &mut Vec::new()), Err(CandidateError::Arguments));
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn unavailable_runtime_never_reads_options_document_or_model() {
    for kind in KINDS {
        let mut output = Vec::new();
        assert_eq!(command(kind, &[]).execute(&mut NoRead, &mut output), Err(CandidateError::Unavailable));
        assert!(output.is_empty());
    }
    for (kind, mode) in [(Kind::Ner, &[][..]), (Kind::Keyphrases, &[][..]),
        (Kind::Summarize, &[][..]), (Kind::Keyphrases, &["--reduce-keyphrases"][..]),
        (Kind::Answer, &["--question", "private-question.txt"][..])] {
        for chunks in ["1", "4"] {
            let mut flags = mode.to_vec(); flags.extend_from_slice(&["--cohort-chunks", chunks]);
            let mut command = command(kind, &flags); command.args.memory_mib = 262_144;
            let mut output = Vec::new();
            assert_eq!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Unavailable));
            assert!(output.is_empty());
        }
    }
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn population_encoding_provenance_preserves_byte_wire_and_never_invents_factory_usage() {
    let plain = serde_json::json!({"protocol":"fixture","output":{"count":2}});
    assert_eq!(serde_json::to_value(encoding::population_response(&plain, None)).unwrap(), plain);
    let (map, args) = arguments(Kind::Ner, &["--input-encoding", "safe-bpe-v1",
        "--max-total-tokenizer-input-bytes", "123456", "--max-total-tokenizer-output-tokens", "234567"]);
    let limits = map.validate(&args).unwrap().encoding.unwrap();
    let encoded = serde_json::to_value(encoding::population_response(&plain, Some(limits))).unwrap();
    assert_eq!(encoded["output"], plain["output"]);
    assert_eq!(encoded["input_encoding"]["budget_scope"], "complete_document_operation");
    assert_eq!(encoded["input_encoding"]["complete_document_limits"]["max_input_bytes"], 123456);
    assert_eq!(encoded["input_encoding"]["complete_document_limits"]["max_output_tokens"], 234567);
    assert!(encoded["input_encoding"].get("work_used").is_none());
}

#[test]
fn document_entities_admit_the_complete_union_alongside_the_native_map_on_every_schedule() {
    for schedule in [&[][..], &["--compute-threads", "2", "--prefill-rows", "2"][..],
        &["--cohort-chunks", "2"][..], &["--input-encoding", "safe-bpe-v1"][..]] {
        let (plain, mut args) = arguments(Kind::Ner, schedule);
        args.memory_mib = 131_072;
        let base = plain.validate(&args).unwrap();
        assert!(base.entities.is_none());
        let mut flags = schedule.to_vec();
        flags.extend_from_slice(&["--reduce-entities", "--max-entity-proposals", "12",
            "--max-entity-evidence-spans", "20", "--max-entity-scan-work", "1000"]);
        let (union, mut args) = arguments(Kind::Ner, &flags);
        args.memory_mib = 131_072;
        let limits = union.validate(&args).unwrap();
        let settings = limits.entities.unwrap();
        assert_eq!((settings.max_proposals, settings.max_evidence_spans, settings.max_scan_work), (12, 20, 1000));
        assert_eq!(limits.common.minimum_memory_bytes, base.common.minimum_memory_bytes + settings.required_workspace_bytes().unwrap());
        assert_eq!(limits.mapping.chunks, base.mapping.chunks);
        assert_eq!(limits.mapping.max_model_work, base.mapping.max_model_work);
        args.memory_mib = (limits.common.minimum_memory_bytes - 1) / MIB;
        assert!(union.validate(&args).is_err());
    }
    let root = crate::candidate_cli::definition();
    for route in ["keyphrases-map", "keyphrases-corpus", "answer-map"] {
        assert!(root.clone().try_get_matches_from(["candidate", "source-int4", route, "--source-dir", "fixture",
            "--source-manifest", "manifest", "--memory-mib", "8192", "--reduce-entities"]).is_err());
    }
}
