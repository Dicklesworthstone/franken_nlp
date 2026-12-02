//! Model-free durable command contracts; no private path or model is opened.
use super::*;
use crate::{jobs::{JobInputMemory, JobWork}, native_engine::{
    portable_int8::ProjectionWork, strict_int8::Int8Work}};

pub(in crate::candidate_cli) fn command(operation: &str, extra: &[&str]) -> JobCommand {
    let mut argv = vec!["extract-semantic-map-job", operation, "--model", "must-not-open.fnlpq",
        "--memory-mib", "16384", "--schema", "schema.json", "--semantic-options", "review.json",
        "--max-input-bytes", "512", "--max-new-tokens", "128", "--max-result-bytes", "16384",
        "--job-dir", "private/job", "--job-id", "0123456789abcdef0123456789abcdef",
        "--key-file", "private/key", "--limits", "limits.json", "--store-results"];
    argv.extend_from_slice(extra);
    let matches = definition().try_get_matches_from(argv).unwrap();
    JobCommand::from_matches(&matches).unwrap()
}
pub(in crate::candidate_cli) fn options(command: &JobCommand, limits: Limits) -> Int8SemanticOptions {
    let mut options = super::super::tests::review_options(&command.document, limits);
    let cap = u64::MAX / 4;
    options.max_model_work = Int8Work { forward_positions: cap, projected_logits: cap,
        attention_pairs: cap, projections: ProjectionWork { dot_products: cap, multiply_accumulates: cap } };
    options
}
pub(in crate::candidate_cli) fn lifetime(command: &JobCommand, limits: Limits,
    options: &Int8SemanticOptions) -> JobLimits {
    JobLimits { max_items: 2, max_id_bytes: 128,
        max_input_bytes_per_item: command.document.source.host.max_input_bytes,
        max_snapshot_bytes: 4 * MIB, max_result_bytes: options.limits.max_output_bytes as usize,
        max_spool_bytes: 64 * MIB, max_materialized_bytes: 64 * MIB,
        max_journal_bytes: 64 * MIB, max_attempts: 2,
        max_work: JobWork { model: options.max_model_work,
            mask_node_visits: command.document.mapping_limits(limits, options).unwrap().mapping.mapping.max_mask_visits } }
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private population read"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("private result published"); }
    fn flush(&mut self) -> io::Result<()> { panic!("private result flushed"); }
}

#[test]
fn start_resume_and_all_four_physical_schedules_keep_one_document_and_lifetime_policy() {
    for operation in ["start", "resume"] {
        for (threads, rows) in [("1", None), ("2", None), ("1", Some("4")), ("2", Some("4"))] {
            let mut extra = vec!["--compute-threads", threads, "--materialize"];
            if let Some(rows) = rows { extra.extend(["--prefill-rows", rows]); }
            let command = command(operation, &extra); let (args, limits) = command.validate().unwrap();
            let options = options(&command, limits); let job = lifetime(&command, limits, &options);
            let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
            let per = command.document.mapping_limits(limits, &options).unwrap().mapping.verification;
            assert_eq!(command.mode.name(), operation);
            assert!(command.storage.store_results && command.storage.materialize);
            assert_eq!(envelope.work.max_model_work, job.max_work.model);
            assert_eq!(envelope.work.max_mask_node_visits, job.max_work.mask_node_visits);
            assert_eq!(envelope.work.max_verification.max_fields, per.max_fields * 2);
            assert_eq!(envelope.work.max_verification.max_matches, per.max_matches * 2);
            assert_eq!(envelope.work.max_verification.max_scan_steps, per.max_scan_steps * 2);
            assert_eq!(envelope.encoding_work_limits, None);
            assert_eq!(limits.compute, args.compute.admit_prefill(command.document.source.prefill().unwrap()).unwrap());
        }
    }
}

#[test]
fn no_lifetime_axis_or_complete_document_result_can_be_underfunded() {
    let command = command("start", &[]); let (args, limits) = command.validate().unwrap();
    let options = options(&command, limits); let original = lifetime(&command, limits, &options);
    for axis in 0..8 {
        let mut changed = original;
        match axis {
            0 => changed.max_work.model.forward_positions -= 1,
            1 => changed.max_work.model.projected_logits -= 1,
            2 => changed.max_work.model.attention_pairs -= 1,
            3 => changed.max_work.model.projections.dot_products -= 1,
            4 => changed.max_work.model.projections.multiply_accumulates -= 1,
            5 => changed.max_work.mask_node_visits -= 1,
            6 => changed.max_result_bytes -= 1,
            _ => changed.max_input_bytes_per_item += 1,
        }
        assert!(command.lifetime_limits(&args, limits, &options, changed).is_err(), "axis {axis}");
    }
    let per = command.document.mapping_limits(limits, &options).unwrap().mapping.verification;
    for axis in 0..3 {
        let mut changed = self::command("start", &[]);
        match axis {
            0 => changed.verification.max_job_verification_fields = Some(per.max_fields * 2 - 1),
            1 => changed.verification.max_job_verification_matches = Some(per.max_matches * 2 - 1),
            _ => changed.verification.max_job_verification_scan_steps = Some(per.max_scan_steps * 2 - 1),
        }
        assert_eq!(changed.lifetime_limits(&args, limits, &options, original).err().unwrap().code,
            "semantic_object_job_lifetime_grounding");
    }
    let mut overflow = original; overflow.max_attempts = u64::MAX;
    assert!(command.lifetime_limits(&args, limits, &options, overflow).is_err());
}

#[test]
fn retention_is_explicit_and_compact_invocation_caps_never_replace_native_lifetime_work() {
    for operation in ["start", "resume"] {
        let retention = if operation == "start" { "--spool-input" } else { "--use-retained-input" };
        let command = command(operation, &[retention, "--max-retained-input-mib", "16",
            "--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "65536",
            "--max-tokenizer-output-tokens", "8192", "--max-total-tokenizer-input-bytes", "100000",
            "--max-total-tokenizer-output-tokens", "20000", "--max-total-tokenizer-pair-checks", "2000000",
            "--max-total-tokenizer-pair-bytes", "9000000"]);
        let (args, limits) = command.validate().unwrap(); let options = options(&command, limits);
        let job = lifetime(&command, limits, &options);
        let envelope = command.lifetime_limits(&args, limits, &options, job).unwrap();
        assert_eq!(envelope.work.max_model_work, job.max_work.model);
        assert_eq!(envelope.work.max_mask_node_visits, job.max_work.mask_node_visits);
        assert_eq!(envelope.encoding_work_limits, Some(SafeBpeWorkLimits {
            max_input_bytes: 100_000, max_output_tokens: 20_000,
            max_pair_checks: 2_000_000, max_pair_bytes: 9_000_000 }));
        assert_eq!(command.storage.input_retention.input_memory().unwrap(), JobInputMemory::RetainedRecord);
        if operation == "resume" {
            let mut reader = job_cli::population_reader(command.mode, command.storage.input_retention,
                &command.document.source.input, NoIo, IO_BUFFER_BYTES).unwrap();
            let mut bytes = Vec::new(); assert_eq!(reader.read_to_end(&mut bytes).unwrap(), 0);
            assert!(bytes.is_empty());
        }
    }
}

#[test]
fn invalid_consent_storage_retention_and_policy_fail_before_any_private_io() {
    for axis in 0..8 {
        let mut command = command("start", &[]);
        match axis {
            0 => command.storage.store_results = false,
            1 => command.storage.key_file = PathBuf::from("-"),
            2 => command.storage.job_dir = PathBuf::from("https://remote/private"),
            3 => command.storage.limits_file = PathBuf::from("-"),
            4 => command.storage.journal_memory_mib = u64::MAX,
            5 => command.document.source.semantic_options = PathBuf::from("-"),
            6 => command.document.source.head.selected_rows = Some(32),
            _ => command.verification.max_job_verification_fields = Some(0),
        }
        assert_eq!(command.execute_owned(NoIo, &mut NoIo).err().unwrap().exit, ErrorCode::Usage);
    }
    for (operation, flags) in [
        ("start", vec!["--use-retained-input", "--max-retained-input-mib", "16"]),
        ("resume", vec!["--spool-input", "--max-retained-input-mib", "16"]),
        ("start", vec!["--compute-threads", "0"]), ("resume", vec!["--prefill-rows", "65"]),
        ("start", vec!["--max-total-tokenizer-input-bytes", "1"]),
        ("resume", vec!["--input-encoding", "safe-bpe-v1", "--max-total-tokenizer-pair-checks", "0"]),
    ] {
        assert_eq!(command(operation, &flags).execute_owned(NoIo, &mut NoIo).err().unwrap().exit,
            ErrorCode::Usage, "{operation}: {flags:?}");
    }
}

#[test]
fn durable_definition_refuses_stage_items_sampling_and_nonfixed_request_overrides() {
    for flags in [vec!["--selected-rows", "32"], vec!["--seed", "1"], vec!["--retry", "1"],
        vec!["--tools", "tool.json"], vec!["--task-args", "override.json"], vec!["--max-requests", "4"]] {
        let mut argv = vec!["extract-semantic-map-job", "start", "--model", "local.fnlpq",
            "--memory-mib", "16384", "--schema", "schema.json", "--semantic-options", "review.json",
            "--job-dir", "private/job", "--job-id", "0123456789abcdef0123456789abcdef",
            "--key-file", "private/key", "--limits", "limits.json", "--store-results"];
        argv.extend(flags); assert!(definition().try_get_matches_from(argv).is_err());
    }
}

#[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[test]
fn unavailable_job_profile_refuses_before_reading_input_or_publishing() {
    assert_eq!(command("start", &[]).execute_owned(NoIo, &mut NoIo).err().unwrap().code,
        "semantic_object_job_profile_unavailable");
}

