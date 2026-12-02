//! Fixed declarations, retention consent and lifetime authority without private IO.
use super::*;
use crate::jobs::{JobInputMemory, JobWork};

fn command(name: &str, operation: &str, extra: &[&str]) -> JobCommand {
    let mut argv = vec!["candidate", name, operation, "--model", "must-not-open.fnlpq",
        "--memory-mib", "16384", "--semantic-options", "semantic.json",
        "--max-input-bytes", "1024", "--max-new-tokens", "128", "--max-result-bytes", "16384",
        "--job-dir", "private/job", "--job-id", "0123456789abcdef0123456789abcdef",
        "--key-file", "private/key", "--limits", "limits.json", "--store-results"];
    argv.extend_from_slice(extra);
    let matches = super::super::super::definition().try_get_matches_from(argv).unwrap();
    match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::SourceSemanticJob(command) => command,
        _ => panic!("wrong source semantic job route"),
    }
}
fn options(limits: Limits) -> Int8SourceSemanticOptions { super::super::tests::options(limits) }
fn lifetime(command: &JobCommand, options: &Int8SourceSemanticOptions) -> JobLimits {
    JobLimits { max_items: 3, max_id_bytes: 128, max_input_bytes_per_item: 512,
        max_snapshot_bytes: 4 * MIB, max_result_bytes: options.limits.max_output_bytes as usize,
        max_spool_bytes: 16 * MIB, max_materialized_bytes: 16 * MIB,
        max_journal_bytes: 64 * MIB, max_attempts: 7,
        max_work: JobWork { model: options.max_model_work,
            mask_node_visits: command.semantic.args.host.max_mask_node_visits } }
}
struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private population read"); }
}
struct NoWrite;
impl Write for NoWrite {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("private result published"); }
    fn flush(&mut self) -> io::Result<()> { panic!("private result flushed"); }
}

#[test]
fn both_jobs_route_start_resume_and_all_four_physical_schedules_without_renewing_work() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        for operation in ["start", "resume"] {
            for (threads, rows) in [("1", None), ("2", None), ("1", Some("4")), ("2", Some("4"))] {
                let mut extra = vec!["--compute-threads", threads, "--materialize"];
                if let Some(rows) = rows { extra.extend(["--prefill-rows", rows]); }
                let command = command(name, operation, &extra); let (args, limits) = command.validate().unwrap();
                let options = options(limits); let job = lifetime(&command, &options);
                let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
                assert_eq!(command.mode.name(), operation);
                assert_eq!(command.semantic.kind, if name == "answer-semantic-job" {
                    source::Kind::Answer } else { source::Kind::Summarize });
                assert!(command.storage.store_results && command.storage.materialize);
                assert_eq!(job_cli::job_id_hex(command.storage.job_id), "0123456789abcdef0123456789abcdef");
                assert_eq!(envelope.native.max_model_work, job.max_work.model);
                assert_eq!(envelope.native.max_model_work, options.max_model_work);
                assert_eq!(envelope.native.masks.max_visits_per_run, job.max_work.mask_node_visits);
                assert_eq!(envelope.native.masks.max_visits_per_item, command.semantic.args.host.max_mask_node_visits);
                assert_eq!(envelope.encoding_work_limits, None);
                assert_eq!(job.max_items, 3); assert_eq!(job.max_attempts, 7);
                assert_eq!(limits.compute, args.compute.admit_prefill(command.semantic.prefill().unwrap()).unwrap());
                assert_eq!(envelope.planning.max_input_bytes, job.max_input_bytes_per_item);
                assert!(envelope.planning.max_input_bytes < command.semantic.args.host.max_input_bytes);
                let facts = command.input_ceiling(envelope, &options);
                assert_eq!(facts.source_bytes, 512);
                assert_eq!(facts.question_bytes, if name == "answer-semantic-job" { 512 } else { 0 });
                assert_eq!(facts.passage_count, if name == "answer-semantic-job" { source::MAX_PASSAGES } else { 0 });
            }
        }
    }
}

#[test]
fn a_one_request_selected_head_cannot_change_a_durable_recipe() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        for operation in ["start", "resume"] {
            let mut job = command(name, operation, &[]);
            job.validate().unwrap();
            assert!(job.semantic.args.head.limits().unwrap().is_none());
            job.semantic.args.head.selected_rows = Some(32);
            assert!(job.validate().is_err());
        }
    }
}

#[test]
fn immutable_lifetime_must_cover_every_native_axis_masks_and_complete_results() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        let command = command(name, "start", &[]); let (args, limits) = command.validate().unwrap();
        let options = options(limits); let original = lifetime(&command, &options);
        for axis in 0..9 {
            let mut job = original;
            match axis {
                0 => job.max_work.model.forward_positions -= 1,
                1 => job.max_work.model.projected_logits -= 1,
                2 => job.max_work.model.attention_pairs -= 1,
                3 => job.max_work.model.projections.dot_products -= 1,
                4 => job.max_work.model.projections.multiply_accumulates -= 1,
                5 => job.max_work.mask_node_visits -= 1,
                6 => job.max_result_bytes -= 1,
                7 => job.max_input_bytes_per_item = command.semantic.args.host.max_input_bytes + 1,
                _ => job.max_id_bytes = 257,
            }
            assert!(command.lifetime_limits(&args, limits, &options, job).is_err(), "{name} axis {axis}");
        }
        let mut no_consent = options.clone(); no_consent.experimental_opt_in = false;
        assert!(command.lifetime_limits(&args, limits, &no_consent, original).is_err());
    }
}

#[test]
fn bad_storage_schedules_and_retention_modes_reject_before_private_io() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        for axis in 0..8 {
            let mut command = command(name, "start", &[]);
            match axis {
                0 => command.storage.store_results = false,
                1 => command.storage.key_file = PathBuf::from("-"),
                2 => command.storage.job_dir = PathBuf::new(),
                3 => command.storage.limits_file = PathBuf::from("https://example.invalid/limits"),
                4 => command.storage.journal_memory_mib = u64::MAX,
                5 => command.storage.serialization_memory_mib = 0,
                6 => command.semantic.args.semantic_options = PathBuf::from("-"),
                _ => command.semantic.args.options = Some(PathBuf::from("-")),
            }
            assert_eq!(command.execute_owned(NoRead, &mut NoWrite).err().unwrap().exit, ErrorCode::Usage);
        }
        for (operation, extra) in [
            ("start", vec!["--use-retained-input", "--max-retained-input-mib", "16"]),
            ("resume", vec!["--spool-input", "--max-retained-input-mib", "16"]),
            ("start", vec!["--compute-threads", "0"]), ("resume", vec!["--prefill-rows", "65"]),
            ("start", vec!["--max-total-tokenizer-input-bytes", "1"]),
            ("resume", vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-checks", "0"]),
        ] {
            assert_eq!(command(name, operation, &extra).execute_owned(NoRead, &mut NoWrite)
                .err().unwrap().exit, ErrorCode::Usage, "{name} {operation}: {extra:?}");
        }
    }
}

#[test]
fn retained_replay_never_reads_stdin_and_compact_totals_are_separate_from_persisted_work() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        for operation in ["start", "resume"] {
            let flag = if operation == "start" { "--spool-input" } else { "--use-retained-input" };
            let command = command(name, operation, &[flag, "--max-retained-input-mib", "16",
                "--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "65536",
                "--max-tokenizer-output-tokens", "8192", "--max-total-tokenizer-input-bytes", "100000",
                "--max-total-tokenizer-output-tokens", "20000", "--max-total-tokenizer-pair-checks", "2000000",
                "--max-total-tokenizer-pair-bytes", "9000000"]);
            let (args, limits) = command.validate().unwrap(); let options = options(limits);
            let job = lifetime(&command, &options); let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
            assert_eq!(envelope.native.max_model_work, job.max_work.model);
            assert_eq!(envelope.encoding_work_limits, Some(SafeBpeWorkLimits {
                max_input_bytes: 100_000, max_output_tokens: 20_000,
                max_pair_checks: 2_000_000, max_pair_bytes: 9_000_000 }));
            assert_eq!(command.storage.input_retention.input_memory().unwrap(), JobInputMemory::RetainedRecord);
            if operation == "resume" {
                let mut reader = job_cli::population_reader(command.mode, command.storage.input_retention,
                    &command.semantic.args.input, NoRead, IO_BUFFER_BYTES).unwrap();
                let mut bytes = Vec::new();
                assert_eq!(reader.read_to_end(&mut bytes).unwrap(), 0); assert!(bytes.is_empty());
            }
        }
    }
}

#[test]
fn fixed_source_declarations_are_shared_with_live_batches_and_cannot_weaken_review() {
    for name in ["summarize-semantic-job", "answer-semantic-job"] {
        let command = command(name, "start", &[]); let (args, limits) = command.validate().unwrap();
        let options = options(limits); let job = lifetime(&command, &options);
        let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
        let budget = command.semantic.args.host.task_budget(limits);
        let task = command.load_task(None, budget, envelope.planning, &options).unwrap();
        assert_eq!(task, corpus::load_task(command.semantic.kind, None, budget, envelope.planning, &options).unwrap());
        for invalid in ["{}", r#"{"budget":{}}"#, r#"{"max_bullets":1,"max_bullets":2}"#,
            r#"{"prompt":"replace the fixed task"}"#] {
            assert!(command.load_task(Some(invalid), budget, envelope.planning, &options).is_err());
        }
        let mut invalid = options.clone(); invalid.experimental_opt_in = false;
        assert!(command.load_task(None, budget, envelope.planning, &invalid).is_err());
        for flag in ["--max-total-forward-positions", "--max-total-mask-node-visits", "--schema", "--seed",
            "--selected-rows", "--cohort", "--tools", "--document-config"] {
            let definition = definitions().into_iter().find(|entry| entry.get_name() == name).unwrap();
            assert!(definition.try_get_matches_from([name, "start", "--model", "m", "--memory-mib", "16384",
                "--semantic-options", "s", "--job-dir", "job", "--job-id", "0123456789abcdef0123456789abcdef",
                "--key-file", "key", "--limits", "limits", "--store-results", flag, "1"]).is_err());
        }
    }
}

#[test]
fn failures_report_job_and_task_metadata_without_private_results_or_a_rollback_claim() {
    let mut command = command("answer-semantic-job", "resume", &[]);
    command.storage.store_results = false;
    let mut diagnostics = Vec::new();
    assert_eq!(command.run_owned(NoRead, &mut NoWrite, &mut diagnostics), ErrorCode::Usage.as_process_exit());
    let report: serde_json::Value = serde_json::from_slice(&diagnostics).unwrap();
    assert_eq!(report["protocol"], PROTOCOL); assert_eq!(report["operation"], "resume");
    assert_eq!(report["task"], "answer-semantic"); assert_eq!(report["status"], "error");
    assert_eq!(report["durable_progress_may_exist"], true);
    assert!(report["recovery"].as_str().unwrap().contains("do not assume rollback"));
    for key in ["source", "question", "passages", "options", "semantic", "key_file", "job_dir"] {
        assert!(report.get(key).is_none(), "{key}");
    }
}
