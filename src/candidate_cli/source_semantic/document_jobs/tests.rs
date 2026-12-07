//! Declaration, lifetime accounting and no-IO refusal regressions.
use super::*;
use std::io;
use crate::jobs::{JobInputMemory, JobWork};

pub(in crate::candidate_cli) const SUMMARY: &str = "summarize-semantic-map-job";
pub(in crate::candidate_cli) const QUESTION: &str = "answer-semantic-map-job";

fn parsed(name: &str, operation: &str, flags: &[&str]) -> Result<JobCommand, clap::Error> {
    let root = definitions().into_iter().find(|c| c.get_name() == name).unwrap();
    let mut selected = root.get_subcommands().find(|c| c.get_name() == operation).unwrap().clone();
    for (name, value) in [("max_input_bytes", "1024"), ("max_new_tokens", "128"),
        ("max_result_bytes", "16384"), ("max_map_result_bytes", "1048576"), ("max_chunks", "4"),
        ("review_max_chunks", "4"), ("review_max_retained_result_bytes", "65536"),
        ("review_max_result_bytes", "65536")] {
        selected = selected.mut_arg(name, |arg| arg.default_value(value));
    }
    if name == QUESTION {
        selected = selected.mut_arg("max_question_bytes", |arg| arg.default_value("1024"));
    }
    let definition = clap::Command::new(if name == SUMMARY { SUMMARY } else { QUESTION }).subcommand(selected);
    let mut args = vec![name, operation, "--model", "must-not-open.fnlpq", "--memory-mib", "65536",
        "--semantic-options", "private-review.json", "--store-results", "--job-dir", "private-job",
        "--key-file", "private-key", "--limits", "private-limits",
        "--job-id", "0123456789abcdef0123456789abcdef"];
    if name == QUESTION { args.push("--synthesize-answer"); }
    args.extend_from_slice(flags);
    JobCommand::from_matches(name, &definition.try_get_matches_from(args)?)
}
pub(in crate::candidate_cli) fn command(name: &str, operation: &str, flags: &[&str]) -> JobCommand {
    parsed(name, operation, flags).unwrap()
}
pub(in crate::candidate_cli) fn options(document: &DocumentLimits) -> Int8SourceSemanticOptions {
    super::super::document_corpus::tests::options(document)
}
pub(in crate::candidate_cli) fn lifetime(document: &DocumentLimits,
    options: &Int8SourceSemanticOptions) -> JobLimits {
    let (source, question, masks) = match document {
        DocumentLimits::Summary(d) => (d.common.max_input_bytes, 0, d.mapping.max_mask_visits),
        DocumentLimits::Question(d) => (d.common.max_input_bytes, d.max_question_bytes, d.mapping.max_mask_visits),
    };
    JobLimits { max_items: 2, max_id_bytes: 128, max_input_bytes_per_item: source + question + 4096,
        max_snapshot_bytes: 4 * MIB, max_result_bytes: options.limits.max_output_bytes as usize,
        max_spool_bytes: 1024 * MIB, max_materialized_bytes: 1024 * MIB,
        max_journal_bytes: 64 * MIB, max_attempts: 4,
        max_work: JobWork { model: options.max_model_work.checked_add(options.max_model_work).unwrap(),
            mask_node_visits: masks * 2 } }
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused job read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused job wrote private output"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused job flushed private output"); }
}

#[test]
fn both_complete_document_jobs_route_start_and_resume_with_per_record_questions() {
    for name in [SUMMARY, QUESTION] { for operation in ["start", "resume"] {
        let mut args = vec!["candidate", name, operation, "population.ndjson", "--model", "unused",
            "--memory-mib", "65536", "--semantic-options", "review.json", "--store-results",
            "--job-dir", "job", "--key-file", "key", "--limits", "limits",
            "--job-id", "0123456789abcdef0123456789abcdef"];
        if name == QUESTION { args.push("--synthesize-answer"); }
        let matches = crate::candidate_cli::definition().try_get_matches_from(args).unwrap();
        let CandidateCommand::SourceSemanticDocumentJob(command) = CandidateCommand::from_matches(&matches).unwrap()
            else { panic!("complete semantic document job route required"); };
        assert_eq!(command.mode.name(), operation);
        assert_eq!(command.input(), std::path::Path::new("population.ndjson"));
        assert_eq!(command.task_name(), if name == SUMMARY { "summarize-semantic-map" } else { "answer-semantic-map" });
        for flags in [&["--question", "q.txt"][..], &["--max-requests", "2"][..],
            &["--max-total-forward-positions", "100"][..], &["--cohort-chunks", "2"][..],
            &["--selected-rows", "16"][..], &["--tools"][..], &["--seed", "1"][..]] {
            assert!(parsed(name, operation, flags).is_err(), "{name} {operation} {flags:?}");
        }
    } }
    assert!(parsed(SUMMARY, "start", &["--discard-uncommitted-tail"]).is_err());
    assert!(matches!(command(QUESTION, "resume", &["--discard-uncommitted-tail"]).mode,
        RunMode::Resume { discard_uncommitted: true }));
    let definition = definitions().into_iter().find(|c| c.get_name() == QUESTION).unwrap();
    assert!(definition.try_get_matches_from([QUESTION, "start", "--model", "m",
        "--memory-mib", "65536", "--semantic-options", "review.json", "--store-results",
        "--job-dir", "j", "--key-file", "k", "--limits", "l",
        "--job-id", "0123456789abcdef0123456789abcdef"]).is_err());
}

#[test]
fn journal_native_and_mask_caps_are_exact_for_every_generation_mode() {
    for (name, flags) in [(SUMMARY, &[][..]), (SUMMARY, &["--synthesize-summary"][..]),
        (SUMMARY, &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]),
        (QUESTION, &[][..]), (QUESTION, &["--hierarchical-answer", "--answer-max-passes", "4"][..])] {
        let c = command(name, "resume", flags);
        let document = c.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        let first = c.lifetime_limits(&document, None, &options, job).unwrap();
        assert_eq!(first.work.max_model_work, job.max_work.model);
        assert_eq!(first.config.max_source_model_work(), job.max_work.model);
        assert_eq!(first.config.max_mask_visits(), job.max_work.mask_node_visits);
        let mut more = job; more.max_items += 1; more.max_attempts += 2;
        let second = c.lifetime_limits(&document, None, &options, more).unwrap();
        assert_eq!(second.work.max_model_work, first.work.max_model_work);
        assert_eq!(second.config.max_source_model_work(), first.config.max_source_model_work());
        assert_eq!(second.config.max_mask_visits(), first.config.max_mask_visits());
        match (first.config, second.config) {
            (Int8SemanticSourceDocumentConfig::Summary(a), Int8SemanticSourceDocumentConfig::Summary(b)) => {
                assert_eq!(a.mapping.max_model_work, b.mapping.max_model_work);
                assert_eq!(a.max_verification, lifetime_verification(a.source_verification_reservation().unwrap(), job.max_attempts).unwrap());
                assert_eq!(b.max_verification, lifetime_verification(b.source_verification_reservation().unwrap(), more.max_attempts).unwrap());
                assert_eq!(b.max_synthesis_verification, lifetime_verification(b.synthesis_verification_reservation(), more.max_attempts).unwrap());
                assert_eq!(b.max_summary_scan_steps, b.summary_scan_reservation() * more.max_attempts);
            }
            (Int8SemanticSourceDocumentConfig::Question(a), Int8SemanticSourceDocumentConfig::Question(b)) => {
                assert_eq!(a.mapping.max_model_work, b.mapping.max_model_work);
                assert_eq!(a.max_verification, lifetime_verification(a.verification, job.max_attempts).unwrap());
                assert_eq!(b.max_verification, lifetime_verification(b.verification, more.max_attempts).unwrap());
            }
            _ => panic!("generation policy changed"),
        }
    }
}

#[test]
fn insufficient_lifetime_axes_complete_input_output_and_overflow_refuse() {
    for name in [SUMMARY, QUESTION] {
        let c = command(name, "start", &[]);
        let document = c.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        for axis in 0..6 {
            let mut short = job;
            short.max_work.model = options.max_model_work;
            let masks = match &document {
                DocumentLimits::Summary(d) => d.mapping.max_mask_visits,
                DocumentLimits::Question(d) => d.mapping.max_mask_visits,
            };
            short.max_work.mask_node_visits = masks;
            match axis {
                0 => short.max_work.model.forward_positions -= 1,
                1 => short.max_work.model.projected_logits -= 1,
                2 => short.max_work.model.attention_pairs -= 1,
                3 => short.max_work.model.projections.dot_products -= 1,
                4 => short.max_work.model.projections.multiply_accumulates -= 1,
                _ => short.max_work.mask_node_visits -= 1,
            }
            assert!(c.lifetime_limits(&document, None, &options, short).is_err(), "{name} axis={axis}");
        }
        let envelope = c.lifetime_limits(&document, None, &options, job).unwrap();
        let mut short = job;
        short.max_input_bytes_per_item = envelope.config.source_bytes() + envelope.config.question_bytes() - 1;
        assert!(c.lifetime_limits(&document, None, &options, short).is_err());
        let mut short = job; short.max_result_bytes -= 1;
        assert!(c.lifetime_limits(&document, None, &options, short).is_err());
        let mut overflow = job; overflow.max_attempts = i64::MAX as u64;
        assert!(c.lifetime_limits(&document, None, &options, overflow).is_err());
    }
}

#[test]
fn compact_invocation_grants_are_distinct_and_never_weaken_complete_document_limits() {
    for name in [SUMMARY, QUESTION] {
        let compact = ["--input-encoding", "safe-bpe-v1", "--prefill-rows", "4", "--compute-threads", "4"];
        let c = command(name, "resume", &compact);
        let document = c.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        let one = document.encoding_work().unwrap();
        let envelope = c.lifetime_limits(&document, None, &options, job).unwrap();
        assert_eq!(envelope.work.max_encoding_work, Some(one));
        for (flag, value) in [("--max-invocation-tokenizer-input-bytes", one.max_input_bytes),
            ("--max-invocation-tokenizer-output-tokens", one.max_output_tokens),
            ("--max-invocation-tokenizer-pair-checks", one.max_pair_checks),
            ("--max-invocation-tokenizer-pair-bytes", one.max_pair_bytes)] {
            let below = (value - 1).to_string();
            let mut flags = compact.to_vec(); flags.extend([flag, below.as_str()]);
            assert!(command(name, "resume", &flags).validate().is_err());
            let bigger = (value * 2).to_string();
            let mut flags = compact.to_vec(); flags.extend([flag, bigger.as_str()]);
            let enlarged = command(name, "resume", &flags);
            let actual = enlarged.validate().unwrap();
            assert_eq!(actual.encoding_work(), Some(one));
            let enlarged = enlarged.lifetime_limits(&actual, None, &options, job).unwrap();
            assert_eq!(enlarged.work.max_model_work, envelope.work.max_model_work);
            assert_eq!(enlarged.config.max_mask_visits(), envelope.config.max_mask_visits());
            assert_ne!(enlarged.work.max_encoding_work, envelope.work.max_encoding_work);
            assert!(command(name, "resume", &[flag, bigger.as_str()]).validate().is_err());
        }
    }
}

#[test]
fn retained_input_replay_keeps_native_authority_and_never_reads_external_input() {
    for name in [SUMMARY, QUESTION] {
        let original = command(name, "resume", &[]);
        let document = original.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        let baseline = original.lifetime_limits(&document, None, &options, job).unwrap();
        for (operation, flags) in [("start", &["--spool-input", "--max-retained-input-mib", "8"][..]),
            ("resume", &["--use-retained-input", "--max-retained-input-mib", "8"][..])] {
            let retained = command(name, operation, flags);
            let document = retained.validate().unwrap();
            let actual = retained.lifetime_limits(&document, None, &options, job).unwrap();
            assert_eq!(actual.work.max_model_work, baseline.work.max_model_work);
            assert_eq!(actual.config.max_mask_visits(), baseline.config.max_mask_visits());
            assert_eq!(retained.storage.input_retention.input_memory().unwrap(), JobInputMemory::RetainedRecord);
            if operation == "resume" {
                let mut reader = job_cli::population_reader(retained.mode, retained.storage.input_retention,
                    retained.input(), NoIo, IO_BUFFER_BYTES).unwrap();
                assert_eq!(reader.read(&mut [0]).unwrap(), 0);
            }
        }
    }
}

#[test]
fn storage_and_retention_refusals_precede_private_io_and_diagnostics_hide_content() {
    for name in [SUMMARY, QUESTION] {
        for case in 0..5 {
            let mut c = command(name, "start", &[]);
            match case {
                0 => c.storage.store_results = false,
                1 => c.storage.key_file = PathBuf::from("-"),
                2 => c.storage.job_dir = PathBuf::new(),
                3 => c.storage.max_input_lines = 0,
                _ => c.storage.serialization_memory_mib = 0,
            }
            let mut diagnostics = Vec::new();
            assert_eq!(c.run_owned(NoIo, &mut NoIo, &mut diagnostics), ErrorCode::Usage.as_process_exit());
            let value: serde_json::Value = serde_json::from_slice(&diagnostics).unwrap();
            assert_eq!(value["durable_progress_may_exist"], true);
            let text = String::from_utf8(diagnostics).unwrap();
            for secret in ["private-review", "private-key", "private-job", "must-not-open"] {
                assert!(!text.contains(secret));
            }
        }
        for (operation, flags) in [("start", &["--use-retained-input", "--max-retained-input-mib", "8"][..]),
            ("resume", &["--spool-input", "--max-retained-input-mib", "8"][..])] {
            assert_eq!(command(name, operation, flags).execute_owned(NoIo, &mut NoIo).unwrap_err().code,
                "job_input_retention_options");
        }
    }
}

#[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[test]
fn unavailable_profile_refuses_valid_complete_document_jobs_before_io() {
    for name in [SUMMARY, QUESTION] {
        assert_eq!(command(name, "start", &[]).execute_owned(NoIo, &mut NoIo).unwrap_err().code,
            "semantic_document_job_profile_unavailable");
    }
}
