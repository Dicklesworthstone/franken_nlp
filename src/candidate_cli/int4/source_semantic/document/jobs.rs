//! Authenticated retained complete-document summaries and per-record or shared QA.
#![cfg_attr(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
use super::*;
use super::corpus::CorpusEncodingArgs;
use crate::{
    batch::source::grouped_int4::document::{Int4SourceDocumentBatchLimits,
        semantic::corpus::Int4SemanticSourceDocumentBatchLimits},
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs::{self as job_cli, RunMode}},
    jobs::{JobLimits, population::PopulationReadLimits},
    native_engine::decode::DecodeCancellationKind,
    tokenizer::untrusted::UntrustedEncoding,
    validation::grounded_fields::GroundingBudget,
};
use crate::candidate_cli::int4::extract_job::StorageArgs;

#[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
mod runtime;
#[cfg(test)]
mod tests;

pub(in crate::candidate_cli::int4) struct JobCommand { mode: RunMode, args: JobArgs }
struct JobArgs {
    document: DocumentArgs,
    storage: StorageArgs,
    encoding: CorpusEncodingArgs,
    questions: PopulationQuestionArgs,
}

pub(in crate::candidate_cli::int4) fn definitions() -> Vec<clap::Command> {
    super::definitions().into_iter().map(|base| {
        let answer = base.get_name() == "answer-semantic-map";
        let base = if answer { PopulationQuestionArgs::definition(base) } else { base };
        let operation = |name: &'static str, about: &'static str| {
            StorageArgs::augment_args(CorpusEncodingArgs::augment_args(base.clone().name(name).about(about)
                .long_about(concat!(
                    "Retain and resume whole-document source generation followed by full-original-source final-claim review. ",
                    "Summaries preserve exact cited union or explicit flat/hierarchical synthesis. Answers require --synthesize-answer and optionally --hierarchical-answer. Omit --question to require an exact private task_args:{question} on every record; --question FILE instead selects one shared question and empty task_args. ",
                    "Every final claim is reviewed across the complete original source, including uncited evidence. The original generation and citations stay intact. A failed generation or review commits no partial item. ",
                    "Requires --store-results, existing protected --job-dir, exact --job-id and --key-file, immutable --limits, and original source/review policies. ",
                    "Resume authenticates the COMPLETE original population, every original question, model/group, chunking, synthesis, hierarchy, review, encoding and lifetime budgets before repair or inference. Only pending records run. ",
                    "All five native axes and masks in JobLimits are exact lifetime ceilings. Every attempt spends its combined generation/review declaration; failed or interrupted attempts receive no refund. ",
                    "Source verification and summary reducer grants are funded for every JobLimits.max_attempts with checked arithmetic. Resume cannot renew that authority. ",
                    "Supply the COMPLETE original {id,text,task_args?} NDJSON population, or explicitly retain input at start and resume with --use-retained-input. Per-record questions are required when no shared question file is selected; policy overrides and flush controls refuse. JobLimits.max_input_bytes_per_item must cover the declared source-plus-question bytes and each encoded NDJSON envelope. ",
                    "--input-encoding safe-bpe-v1 shares one actual per-document ledger across preparation, reconstruction, generation, synthesis and all reviews. --max-corpus-tokenizer-* grants one authenticated invocation ceiling, reserving each whole document allowance BEFORE preparation; rejected attempts never refund it. ",
                    "The full memory peak is admitted after bounded fixed policy/question and limits reads, before key, population or model IO. Source conversion and digest-pinned snapshots share the same native path. ",
                    "--compute-threads 2..64 reuses one admitted numerical team across all pending items and reviews. Physical width may change on resume without changing the recipe or renewing lifetime work. ",
                    "Stdout is bounded completion metadata only. --materialize publishes verified materialized.ndjson after every item commits. Failure after durable acknowledgement never implies rollback. ",
                    "Same-model review is an experimental uncalibrated diagnostic. No automatic acceptance or retry, selected rows, cohorts, prompt prefill, sampling, thinking or tools. Requires metadata-store and asupersync-runtime on Linux x86-64/AArch64."))
                .after_help(job_cli::INPUT_RETENTION_HELP)
                .after_long_help("Repeat every source/review/encoding declaration and --max-question-bytes exactly on resume. A shared private question is authenticated inside the keyed recipe; per-record questions are authenticated inside each original input. Both independent discovery and answer-verification pools fund every permitted durable attempt. Whole-document compact tokenizer reservations start with the same declared bounded invocation allowance on resume; native work and attempts retain their original lifetime counters. semantic limits.max_output_bytes and JobLimits.max_result_bytes cover the complete generation plus all reviews.")
                .mut_arg("input", |arg| arg.help("COMPLETE original NDJSON population; omit with --use-retained-input; '-' reads stdin"))
                .mut_arg("max_input_bytes", |arg| arg.help("Immutable complete-source ceiling; per-record QA also reserves --max-question-bytes within JobLimits.max_input_bytes_per_item"))
                .mut_arg("max_checkpoints", |arg| arg.help("One cooperative invocation checkpoint allowance; authenticated work and attempts never renew"))))
        };
        let start = operation("start", "Create a retained population of complete reviewed documents");
        let resume = operation("resume", "Authenticate the original whole-document job and run pending records")
            .arg(clap::Arg::new("discard_uncommitted_tail").long("discard-uncommitted-tail")
                .action(clap::ArgAction::SetTrue)
                .help("After authentication, explicitly discard uncommitted spool bytes/stages; otherwise refuse"));
        clap::Command::new(if answer { "answer-semantic-map-job" } else { "summarize-semantic-map-job" })
            .about("Start or resume retained INT4 complete-document generation and full-source review")
            .subcommand_required(true).subcommand(start).subcommand(resume)
    }).collect()
}

#[derive(Clone, Copy)]
struct JobExecutionLimits {
    document: source_map::MapLimits,
    source: Int4SourceDocumentBatchLimits,
    question: Option<Int4QuestionDocumentBatchConfig>,
    work: Int4SemanticSourceDocumentBatchLimits,
    transport: PopulationReadLimits,
    io_reserve_bytes: u64,
    journal_reserve_bytes: u64,
    serialization_reserve_bytes: u64,
}
impl std::fmt::Debug for JobExecutionLimits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JobExecutionLimits").field("per_record_questions", &self.question.is_some())
            .field("work", &self.work).finish_non_exhaustive()
    }
}
impl JobArgs {
    fn validate(&self, args: &Int4Args) -> Result<source_map::MapLimits, Failure> {
        let storage = &self.storage;
        storage.input_retention.limits().map_err(storage_failure)?;
        let local = |path: &std::path::Path| !path.as_os_str().is_empty() && path.as_os_str() != "-";
        if !storage.store_results || !local(&storage.job_dir) || !local(&storage.key_file) || !local(&storage.limits_file)
            || !(1..=1024 * 1024).contains(&storage.max_stream_mib)
            || !(1..=1_000_000_000).contains(&storage.max_input_lines)
            || storage.journal_memory_mib == 0 || storage.serialization_memory_mib == 0 {
            return Err(Failure::usage("semantic_source_document_job_storage_options"));
        }
        let document = self.document.validate_population(args)?;
        self.questions.validate(&self.document)?;
        for mib in [storage.journal_memory_mib, storage.serialization_memory_mib] {
            if mib.checked_mul(MIB).is_none_or(|bytes| bytes > document.common.memory_bytes) {
                return Err(Failure::usage("semantic_source_document_job_memory_options"));
            }
        }
        let encoding = document.encoding.map_or(UntrustedEncoding::ByteFallback,
            source_map::encoding::EncodingLimits::policy);
        self.encoding.limits(&encoding, document.encoding.map(|settings| settings.complete))?;
        Ok(document)
    }

    fn lifetime_limits(&self, args: &Int4Args, document: source_map::MapLimits,
        task: &PopulationTask, options: &Int4SourceSemanticOptions, job: JobLimits)
        -> Result<JobExecutionLimits, Failure> {
        job.validate().map_err(|_| Failure::usage("semantic_source_document_job_limits"))?;
        self.document.review_limits(args, document.common, options)?;
        let input_fits = match task {
            PopulationTask::Fixed(_) => job.max_input_bytes_per_item == args.max_input_bytes,
            PopulationTask::PerRecord(config) => args.max_input_bytes.checked_add(config.max_question_bytes)
                .is_some_and(|bytes| bytes <= job.max_input_bytes_per_item),
        };
        if !input_fits || job.max_id_bytes > 256
            || options.limits.max_output_bytes > job.max_result_bytes as u64 {
            return Err(Failure::usage("semantic_source_document_job_input_or_combined_result_limit"));
        }
        let encoding = document.encoding.map_or(UntrustedEncoding::ByteFallback,
            source_map::encoding::EncodingLimits::policy);
        let encoding_limits = document.encoding.map(|settings| settings.complete);
        let work = Int4SemanticSourceDocumentBatchLimits { max_model_work: job.max_work.int4_model_work(),
            max_encoding_work: self.encoding.limits(&encoding, encoding_limits)? };
        work.validate_document(options, &encoding, encoding_limits)
            .map_err(|_| Failure::usage("semantic_source_document_job_lifetime_work"))?;
        let source = Int4SourceDocumentBatchLimits {
            max_model_work: job.max_work.int4_model_work(), max_mask_visits: job.max_work.mask_node_visits,
            max_verification: lifetime_grounding(task.verification(document.mapping), job.max_attempts)?,
            max_summary_scan_steps: task.summary_scan_steps().checked_mul(job.max_attempts)
                .ok_or_else(|| Failure::usage("semantic_source_document_job_reducer_lifetime"))?,
            max_keyphrase_scan_work: 0,
        };
        let question = match task {
            PopulationTask::Fixed(task) => {
                crate::batch::source::grouped_int4::document::validate_limits(task,
                    self.document.document.source.budget(args, document.common), self.document.document.planning(args),
                    document.mapping, source).map_err(|_| Failure::usage("semantic_source_document_job_lifetime_work"))?;
                None
            }
            PopulationTask::PerRecord(config) => {
                let mut config = *config;
                config.max_model_work = job.max_work.int4_model_work();
                config.max_mask_visits = job.max_work.mask_node_visits;
                config.max_map_verification = lifetime_grounding(config.mapping.verification, job.max_attempts)?;
                config.max_verification = source.max_verification;
                config.validate().map_err(|_| Failure::usage("semantic_source_document_job_lifetime_work"))?;
                Some(config)
            }
        };
        let transport = PopulationReadLimits { max_stream_bytes: product(self.storage.max_stream_mib, MIB)?,
            max_lines: self.storage.max_input_lines };
        transport.validate().map_err(|_| Failure::usage("semantic_source_document_job_transport"))?;
        Ok(JobExecutionLimits { document, source, question, work, transport,
            io_reserve_bytes: product(IO_BUFFER_BYTES as u64, 2)?,
            journal_reserve_bytes: product(self.storage.journal_memory_mib, MIB)?,
            serialization_reserve_bytes: product(self.storage.serialization_memory_mib, MIB)? })
    }
}
fn lifetime_grounding(per: GroundingBudget, attempts: u64) -> Result<GroundingBudget, Failure> {
    let invalid = || Failure::usage("semantic_source_document_job_grounding_lifetime");
    if attempts == 0 { return Err(invalid()); }
    let count = |value: usize| u64::try_from(value).ok().and_then(|n| n.checked_mul(attempts))
        .and_then(|n| usize::try_from(n).ok()).ok_or_else(invalid);
    Ok(GroundingBudget { max_fields: count(per.max_fields)?, max_matches: count(per.max_matches)?,
        max_scan_steps: per.max_scan_steps.checked_mul(attempts).ok_or_else(invalid)? })
}

impl JobCommand {
    pub(in crate::candidate_cli::int4) fn from_matches(kind: Kind, matches: &clap::ArgMatches)
        -> Result<(Self, Int4Args), clap::Error> {
        let (name, matches) = matches.subcommand().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "semantic document job operation required"))?;
        let mode = match name {
            "start" => RunMode::Start,
            "resume" => RunMode::Resume { discard_uncommitted: matches.get_flag("discard_uncommitted_tail") },
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "semantic document job operation refused")),
        };
        let args = JobArgs { document: DocumentArgs::from_matches(kind, matches)?,
            storage: StorageArgs::from_arg_matches(matches)?, encoding: CorpusEncodingArgs::from_arg_matches(matches)?,
            questions: PopulationQuestionArgs::from_matches(matches) };
        let mut common = Int4Args::from_arg_matches(matches)?;
        common.compute = compute::Args::from_matches(matches)?;
        common.input_encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        Ok((Self { mode, args }, common))
    }
    pub(in crate::candidate_cli::int4) fn run_owned<R: Read + Send + 'static>(self,
        args: Int4Args, input: R, output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        let operation = self.mode.name();
        match self.execute_owned(args, input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { schema_version: 1, operation, status: "error", code: failure.code,
                    exit_code: failure.exit, cancellation: failure.cancellation, durable_progress_may_exist: true,
                    recovery: "authenticate stored job status or explicitly resume; do not assume rollback" };
                if publish(&report, job_cli::REPORT_BYTES, diagnostics).is_err() {
                    return ErrorCode::Generic.as_process_exit();
                }
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute_owned<R: Read + Send + 'static>(self, args: Int4Args,
        input: R, output: &mut impl Write) -> Result<(), Failure> {
        self.args.storage.input_retention.validate(self.mode, &args.input).map_err(storage_failure)?;
        let document = self.args.validate(&args)?;
        #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")))]
        { runtime::execute(self.mode, args, self.args, document, input, output) }
        #[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"))))]
        { let _ = (self, args, document, input, output);
            Err(Failure::usage("owned_job_profile_unavailable")) }
    }
}
fn storage_failure(failure: job_cli::Failure) -> Failure {
    Failure { exit: failure.exit, code: failure.code, cancellation: None }
}
fn product(value: u64, count: u64) -> Result<u64, Failure> {
    value.checked_mul(count).ok_or_else(|| Failure::usage("semantic_source_document_job_memory_arithmetic"))
}
#[derive(Serialize)]
struct ErrorReport {
    schema_version: u32, operation: &'static str, status: &'static str,
    code: &'static str, exit_code: ErrorCode,
    #[serde(skip_serializing_if = "Option::is_none")]
    cancellation: Option<DecodeCancellationKind>,
    durable_progress_may_exist: bool, recovery: &'static str,
}
