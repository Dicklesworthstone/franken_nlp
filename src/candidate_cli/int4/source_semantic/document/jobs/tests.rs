//! Parser and immutable complete-document lifetime contracts; no native or
//! durable storage execution is implied by these test definitions.
use super::*;
use crate::{jobs::JobWork, tokenizer::untrusted::SafeBpeWorkLimits};

const PIN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
fn argv(answer: bool, operation: &str, snapshot: bool, extra: &[&str]) -> Vec<String> {
    let mut words = vec!["candidate", "source-int4",
        if answer { "answer-semantic-map-job" } else { "summarize-semantic-map-job" }, operation,
        "--memory-mib", "262144", "--preparation-mib", "4096",
        "--semantic-options", "PRIVATE_REVIEW.json", "--job-dir", "private/job",
        "--key-file", "private/key", "--limits", "private-limits.json",
        "--job-id", "0123456789abcdef0123456789abcdef", "--store-results"];
    if answer { words.extend(["--question", "PRIVATE_QUESTION.txt", "--synthesize-answer"]); }
    if snapshot { words.extend(["--snapshot", "private.snapshot", "--expected-model-sha256", PIN]); }
    else { words.extend(["--source-dir", "private-source", "--source-manifest", "private-manifest.json"]); }
    words.extend_from_slice(extra);
    words.into_iter().map(str::to_owned).collect()
}
fn parse(words: Vec<String>) -> Result<Int4Command, clap::Error> {
    let matches = crate::candidate_cli::definition().try_get_matches_from(words)?;
    match CandidateCommand::from_matches(&matches)? {
        CandidateCommand::SourceInt4(command) => Ok(command),
        _ => panic!("wrong candidate dispatcher"),
    }
}
pub(super) fn command(answer: bool, operation: &str, snapshot: bool, extra: &[&str])
    -> (JobCommand, Int4Args) {
    let command = parse(argv(answer, operation, snapshot, extra)).unwrap();
    assert!(matches!(command.task, Int4Task::SourceSemanticDocumentJob));
    assert!(command.batch.is_none());
    let Some(Int4JobCommand::SourceSemanticDocument(job)) = command.job else { panic!("wrong document job"); };
    (job, command.args)
}
pub(super) fn per_record_command(operation: &str, snapshot: bool, extra: &[&str])
    -> (JobCommand, Int4Args) {
    let mut words = argv(true, operation, snapshot, extra);
    let position = words.iter().position(|word| word == "--question").unwrap();
    words.drain(position..position + 2);
    let command = parse(words).unwrap();
    let Some(Int4JobCommand::SourceSemanticDocument(job)) = command.job else { panic!("wrong question job"); };
    (job, command.args)
}
pub(super) fn fixture(mode: usize, threads: usize, compact: bool)
    -> (JobCommand, Int4Args, source_map::MapLimits, Int4SourceSemanticOptions, PopulationTask) {
    let (document, args, mapping, options) = super::super::tests::fixture(mode, threads, compact);
    let (mut command, _) = command(mode >= 3, "start", false, &[]);
    command.args.document = document;
    let task = command.args.document.document.document_task(&args, mapping, None,
        (mode >= 3).then(|| "PRIVATE_FIXED_QUESTION: what did the original source say?".to_owned()), 0).unwrap();
    (command, args, mapping, options, PopulationTask::Fixed(task))
}
pub(super) fn lifetime(args: &Int4Args, mapping: source_map::MapLimits,
    options: &Int4SourceSemanticOptions) -> JobLimits {
    let twice = options.max_model_work.checked_add(options.max_model_work).unwrap();
    JobLimits { max_items: 3, max_id_bytes: 128, max_input_bytes_per_item: args.max_input_bytes,
        max_snapshot_bytes: 32 * MIB, max_result_bytes: options.limits.max_output_bytes as usize,
        max_spool_bytes: 512 * MIB, max_materialized_bytes: 512 * MIB,
        max_journal_bytes: 64 * MIB, max_attempts: 5,
        max_work: JobWork::from_int4(twice, mapping.mapping.max_mask_visits * 3) }
}
pub(super) struct NoRead;
impl Read for NoRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private population before admission"); }
}
pub(super) struct NoWrite;
impl Write for NoWrite {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused document job published output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused document job flushed output"); }
}

#[test]
fn start_resume_source_snapshot_shared_question_and_retained_input_reach_the_same_route() {
    for answer in [false, true] { for operation in ["start", "resume"] { for snapshot in [false, true] {
        let flags = ["--compute-threads", "4", "--materialize",
            if operation == "start" { "--spool-input" } else { "--use-retained-input" },
            "--max-retained-input-mib", "32"];
        let (command, args) = command(answer, operation, snapshot, &flags);
        command.args.storage.input_retention.validate(command.mode, &args.input).unwrap();
        let admitted = command.args.validate(&args).unwrap();
        assert_eq!(command.mode.name(), operation);
        assert_eq!(admitted.common.snapshot_pin.is_some(), snapshot);
        assert_eq!(admitted.common.compute.threads, 4);
        assert!(admitted.common.prefill.is_none());
        assert_eq!(command.args.document.document.question_path().is_some(), answer);
        assert!(command.args.storage.store_results && command.args.storage.materialize);
        assert!(!format!("{:?}", command.args.document).contains("PRIVATE"));
    } } }
}

#[test]
fn compact_parser_keeps_document_encoding_and_all_four_invocation_caps() {
    let caps = SafeBpeWorkLimits { max_input_bytes: 1 << 40, max_output_tokens: 1 << 40,
        max_pair_checks: 1 << 44, max_pair_bytes: 1 << 48 };
    for answer in [false, true] { for operation in ["start", "resume"] {
        let (byte, byte_args) = command(answer, operation, false, &["--compute-threads", "4"]);
        let baseline = byte.args.validate(&byte_args).unwrap();
        let (compact, args) = command(answer, operation, false, &[
            "--compute-threads", "4", "--input-encoding", "safe-bpe-v1",
            "--max-corpus-tokenizer-input-bytes", "1099511627776",
            "--max-corpus-tokenizer-output-tokens", "1099511627776",
            "--max-corpus-tokenizer-pair-checks", "17592186044416",
            "--max-corpus-tokenizer-pair-bytes", "281474976710656"]);
        assert!(!args.input_encoding.is_default());
        let admitted = compact.args.validate(&args).unwrap();
        let encoding = admitted.encoding.expect("compact source policy lost in job parser");
        assert_eq!(compact.args.encoding.limits(&encoding.policy(), Some(encoding.complete)).unwrap(), Some(caps));
        assert_eq!(admitted.common.native, baseline.common.native);
        assert_eq!(admitted.common.compute, baseline.common.compute);
        assert_eq!(admitted.mapping.chunks, baseline.mapping.chunks);
        assert_eq!(admitted.mapping.max_model_work, baseline.mapping.max_model_work);
        assert_eq!(admitted.mapping.max_mask_visits, baseline.mapping.max_mask_visits);
    } }
}

#[test]
fn every_generation_mode_funds_all_attempts_without_multiplying_native_or_masks() {
    for mode in 0..5 { for compact in [false, true] {
        let (command, args, mapping, options, task) = fixture(mode, 1, compact);
        let job = lifetime(&args, mapping, &options);
        let first = command.args.lifetime_limits(&args, mapping, &task, &options, job).unwrap();
        assert_eq!(first.source.max_model_work, job.max_work.int4_model_work());
        assert_eq!(first.work.max_model_work, job.max_work.int4_model_work());
        assert_eq!(first.source.max_mask_visits, job.max_work.mask_node_visits);
        assert_eq!(first.source.max_verification, lifetime_grounding(task.verification(mapping.mapping), job.max_attempts).unwrap());
        assert_eq!(first.source.max_summary_scan_steps, task.summary_scan_steps() * job.max_attempts);
        assert_eq!(first.work.max_encoding_work, mapping.encoding.map(|settings| settings.complete));
        let mut larger = job; larger.max_items = 100_000; larger.max_attempts *= 2;
        let second = command.args.lifetime_limits(&args, mapping, &task, &options, larger).unwrap();
        assert_eq!(second.work.max_model_work, first.work.max_model_work);
        assert_eq!(second.source.max_model_work, first.source.max_model_work);
        assert_eq!(second.source.max_mask_visits, first.source.max_mask_visits);
        assert_eq!(second.source.max_verification.max_fields, first.source.max_verification.max_fields * 2);
        assert_eq!(second.source.max_verification.max_matches, first.source.max_verification.max_matches * 2);
        assert_eq!(second.source.max_verification.max_scan_steps, first.source.max_verification.max_scan_steps * 2);
        assert_eq!(second.source.max_summary_scan_steps, first.source.max_summary_scan_steps * 2);
        assert_eq!(second.work.max_encoding_work, first.work.max_encoding_work);
    } }
}

#[test]
fn each_lifetime_native_axis_masks_and_complete_result_must_fund_one_whole_attempt() {
    let (command, args, mapping, options, task) = fixture(0, 1, false);
    let job = lifetime(&args, mapping, &options);
    for axis in 0..6 {
        let mut short = job;
        match axis {
            0 => short.max_work.model.forward_positions = options.max_model_work.forward_positions - 1,
            1 => short.max_work.model.projected_logits = options.max_model_work.projected_logits - 1,
            2 => short.max_work.model.attention_pairs = options.max_model_work.attention_pairs - 1,
            3 => short.max_work.model.projections.dot_products = options.max_model_work.projections.dot_products - 1,
            4 => short.max_work.model.projections.multiply_accumulates =
                options.max_model_work.projections.multiply_accumulates - 1,
            _ => short.max_work.mask_node_visits = mapping.mapping.max_mask_visits - 1,
        };
        assert_eq!(command.args.lifetime_limits(&args, mapping, &task, &options, short).unwrap_err().code,
            "semantic_source_document_job_lifetime_work", "axis {axis}");
    }
    let mut generation_only = job; generation_only.max_result_bytes = mapping.common.result_bytes;
    assert_eq!(command.args.lifetime_limits(&args, mapping, &task, &options, generation_only).unwrap_err().code,
        "semantic_source_document_job_input_or_combined_result_limit");
    for change in [false, true] {
        let mut wrong_input = job;
        if change { wrong_input.max_input_bytes_per_item += 1; } else { wrong_input.max_input_bytes_per_item -= 1; }
        assert_eq!(command.args.lifetime_limits(&args, mapping, &task, &options, wrong_input).unwrap_err().code,
            "semantic_source_document_job_input_or_combined_result_limit");
    }
}

#[test]
fn auxiliary_lifetime_arithmetic_refuses_overflow_without_renewable_allowances() {
    for axis in 0..3 {
        let mut per = GroundingBudget { max_fields: 1, max_matches: 1, max_scan_steps: 1 };
        match axis { 0 => per.max_fields = usize::MAX, 1 => per.max_matches = usize::MAX,
            _ => per.max_scan_steps = u64::MAX }
        assert_eq!(lifetime_grounding(per, 2).unwrap_err().code,
            "semantic_source_document_job_grounding_lifetime");
    }
    assert!(lifetime_grounding(GroundingBudget::default(), 0).is_err());
}

#[test]
fn per_record_question_jobs_keep_exact_input_mode_on_start_resume_and_snapshot_routes() {
    for operation in ["start", "resume"] { for snapshot in [false, true] {
        let flags = ["--max-question-bytes", "128", "--hierarchical-answer",
            "--input-encoding", "safe-bpe-v1", "--compute-threads", "4", "--materialize",
            if operation == "start" { "--spool-input" } else { "--use-retained-input" },
            "--max-retained-input-mib", "32"];
        let (job, args) = per_record_command(operation, snapshot, &flags);
        job.args.storage.input_retention.validate(job.mode, &args.input).unwrap();
        let limits = job.args.validate(&args).unwrap();
        assert!(job.args.document.document.question_path().is_none());
        assert_eq!(job.args.questions.max_question_bytes, Some(128));
        assert_eq!(job.mode.name(), operation);
        assert!(limits.question_hierarchy.is_some() && limits.encoding.is_some());
        assert_eq!(limits.common.compute.threads, 4);
        assert_eq!(limits.common.snapshot_pin.is_some(), snapshot);
        assert!(job.args.storage.store_results && job.args.storage.materialize);
    } }
    assert!(parse(argv(true, "start", false, &["--max-question-bytes", "128"])).is_err(),
        "shared-file and per-record question declarations must conflict");
    assert!(parse(argv(false, "start", false, &["--max-question-bytes", "128"])).is_err(),
        "summaries cannot silently accept a question declaration");
}

#[cfg(feature = "asupersync-runtime")]
pub(super) fn per_record_fixture(hierarchy: bool, compact: bool, threads: usize)
    -> (JobCommand, Int4Args, source_map::MapLimits, Int4SourceSemanticOptions, PopulationTask, JobLimits) {
    let (_, _, _, options) = super::super::tests::fixture(if hierarchy { 4 } else { 3 }, threads, compact);
    let thread_text = threads.to_string();
    let mut flags = vec!["--max-question-bytes", "128", "--compute-threads", &thread_text];
    if hierarchy { flags.push("--hierarchical-answer"); }
    if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
    let (command, args) = per_record_command("start", false, &flags);
    let mapping = command.args.validate(&args).unwrap();
    let config = command.args.document.document.question_config(&args, mapping, None,
        command.args.questions.capacity(&options).unwrap()).unwrap();
    let mut job = lifetime(&args, mapping, &options);
    job.max_input_bytes_per_item = args.max_input_bytes + config.max_question_bytes;
    (command, args, mapping, options, PopulationTask::PerRecord(config), job)
}

#[cfg(feature = "asupersync-runtime")]
#[test]
fn question_jobs_admit_both_private_inputs_and_fund_both_verification_pools_for_every_attempt() {
    for hierarchy in [false, true] { for compact in [false, true] {
        let (command, args, mapping, options, task, job) = per_record_fixture(hierarchy, compact, 4);
        let first = command.args.lifetime_limits(&args, mapping, &task, &options, job).unwrap();
        let config = first.question.unwrap();
        assert_eq!(config.max_question_bytes, 128);
        assert_eq!(config.max_model_work, job.max_work.int4_model_work());
        assert_eq!(config.max_mask_visits, job.max_work.mask_node_visits);
        assert_eq!(config.max_map_verification,
            lifetime_grounding(config.mapping.verification, job.max_attempts).unwrap());
        assert_eq!(config.max_verification, lifetime_grounding(config.verification, job.max_attempts).unwrap());
        assert_eq!(first.work.max_encoding_work, mapping.encoding.map(|settings| settings.complete));
        let mut short = job; short.max_input_bytes_per_item -= 1;
        assert_eq!(command.args.lifetime_limits(&args, mapping, &task, &options, short).unwrap_err().code,
            "semantic_source_document_job_input_or_combined_result_limit");
        let mut larger = job; larger.max_items = 100_000; larger.max_attempts *= 2;
        let second = command.args.lifetime_limits(&args, mapping, &task, &options, larger).unwrap();
        let next = second.question.unwrap();
        assert_eq!(next.max_map_verification.max_fields, config.max_map_verification.max_fields * 2);
        assert_eq!(next.max_map_verification.max_matches, config.max_map_verification.max_matches * 2);
        assert_eq!(next.max_map_verification.max_scan_steps, config.max_map_verification.max_scan_steps * 2);
        assert_eq!(next.max_verification.max_fields, config.max_verification.max_fields * 2);
        assert_eq!(next.max_model_work, config.max_model_work);
        assert_eq!(next.max_mask_visits, config.max_mask_visits);
        assert_eq!(second.work.max_encoding_work, first.work.max_encoding_work);
    } }
}

#[test]
fn invalid_per_record_question_capacity_refuses_before_key_population_or_output_io() {
    for capacity in ["0", "16385"] {
        let (command, args) = per_record_command("start", false, &["--max-question-bytes", capacity]);
        let failure = command.execute_owned(args, NoRead, &mut NoWrite).unwrap_err();
        assert_eq!(failure.exit, ErrorCode::Usage);
    }
}

#[test]
fn invalid_storage_and_unsupported_schedules_refuse_before_private_io() {
    for case in 0..8 {
        let (mut command, args) = command(false, "start", false, &[]);
        match case {
            0 => command.args.storage.store_results = false,
            1 => command.args.storage.job_dir = PathBuf::from("-"),
            2 => command.args.storage.key_file = PathBuf::new(),
            3 => command.args.storage.limits_file = PathBuf::from("-"),
            4 => command.args.storage.max_stream_mib = 0,
            5 => command.args.storage.max_input_lines = 0,
            6 => command.args.storage.journal_memory_mib = u64::MAX,
            _ => command.args.storage.serialization_memory_mib = 0,
        }
        assert_eq!(command.execute_owned(args, NoRead, &mut NoWrite).unwrap_err().exit, ErrorCode::Usage);
    }
    for flags in [&["--prefill-rows", "2"][..], &["--cohort-chunks", "2"],
        &["--max-selected-rows", "32"], &["--compute-threads", "0"], &["--compute-threads", "65"],
        &["--review-max-tokenizer-calls", "0"], &["--max-corpus-tokenizer-input-bytes", "1"],
        &["--thinking", "on"]] {
        if let Ok(parsed) = parse(argv(false, "start", false, flags)) {
            let Some(Int4JobCommand::SourceSemanticDocument(command)) = parsed.job else { panic!("wrong route"); };
            assert!(command.execute_owned(parsed.args, NoRead, &mut NoWrite).is_err(), "{flags:?}");
        }
    }
}
