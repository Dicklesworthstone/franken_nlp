//! Authenticated complete-document summaries and synthesized answers with review.
#![cfg_attr(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
use super::*;
use super::document::ReviewArgs;
use super::document_corpus::DocumentLimits;
use crate::{
    batch::source::quantized::semantic::document::{
        Int8SemanticSourceDocumentConfig, Int8SemanticSourceDocumentBatchLimits},
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs::{self as job_cli, RunMode},
        semantic::jobs::StorageArgs, stream::Failure,
        summary_corpus as summary_cli, question_corpus::{self as question_cli, QuestionDocumentArgs}},
    jobs::{JobLimits, population::PopulationReadLimits},
    tokenizer::untrusted::SafeBpeWorkLimits,
    tasks::judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits,
    validation::grounded_fields::GroundingBudget,
};

pub(crate) struct JobCommand {
    pub(in crate::candidate_cli) mode: RunMode,
    pub(in crate::candidate_cli) storage: StorageArgs,
    policy: Policy,
    encoding: InvocationEncodingArgs,
}
enum Policy {
    Summary(document::SummarySemanticDocumentCommand),
    Question { input: PathBuf, semantic_options: PathBuf, document: QuestionDocumentArgs, review: ReviewArgs },
}
#[derive(Args)]
struct RequestArgs {
    /// COMPLETE original NDJSON population; '-' reads stdin.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Fixed Int8SourceSemanticOptions JSON with experimental_opt_in=true.
    #[arg(long, value_name = "FILE")]
    semantic_options: PathBuf,
}
#[derive(Args, Default)]
struct InvocationEncodingArgs {
    /// Full document tokenizer grants reserved across this invocation, including failed preparations.
    #[arg(long)] max_invocation_tokenizer_input_bytes: Option<u64>,
    #[arg(long)] max_invocation_tokenizer_output_tokens: Option<u64>,
    #[arg(long)] max_invocation_tokenizer_pair_checks: Option<u64>,
    #[arg(long)] max_invocation_tokenizer_pair_bytes: Option<u64>,
}

pub(in crate::candidate_cli) fn definitions() -> Vec<clap::Command> {
    let summary = document::definition();
    let question = question_cli::document_definition(ReviewArgs::augment_args(RequestArgs::augment_args(
        clap::Command::new("answer-semantic-map-job"))))
        .mut_arg("synthesize_answer", |arg| arg.required(true));
    [("summarize-semantic-map-job", summary), ("answer-semantic-map-job", question)]
        .into_iter().map(|(name, command)| {
            let operation = |operation: &'static str| {
                InvocationEncodingArgs::augment_args(StorageArgs::augment_args(command.clone()
                    .name(operation)
                    .about("Retain or resume complete original documents with generation and full-source review")
                    .long_about(concat!(
                        "Process a fixed-policy complete-document summary or synthesized question/answer population on one resident INT8 model. ",
                        "Each {id,text,task_args?} record contains the complete original source. Summary task_args is absent, null or empty; ",
                        "answer task_args contains exactly one private question and requires --synthesize-answer. ",
                        "Exact summary union, flat synthesis and bounded hierarchy retain their existing original citations and generation receipts. ",
                        "Every final summary bullet or canonical final question/answer claim is reviewed against ALL original-source chunks. ",
                        "One original document is one durable item: failed generation or review commits no partial result. ",
                        "Requires --store-results, a protected existing --job-dir and --key-file, exact --job-id, immutable --limits and fixed --semantic-options. ",
                        "Repeat the complete original population, or explicitly retain it at start and use --use-retained-input on resume. ",
                        "Model, source/judge policy, complete document/review geometry and original input authenticate before tail repair or inference. ",
                        "Committed documents are skipped. JobLimits.max_work is the sole lifetime authority for five native work axes and masks; ",
                        "every attempt spends its full combined generation-and-review declaration before native work. Failure, abstention and restart never refund it. ",
                        "Source verification, synthesis verification and reducer scans are conservatively funded for all immutable permitted attempts. ",
                        "Stdout contains metadata only. --materialize publishes verified complete results after every original document commits. ",
                        "Review remains uncalibrated and same-model-correlated; original results are unchanged and no independent factual proof is claimed.")))
                    .mut_arg("input", |arg| arg.help(
                        "COMPLETE original {id,text,task_args?} NDJSON; omit with --use-retained-input"))
                    .mut_arg("max_input_bytes", |arg| arg.help(
                        "Decoded complete source ceiling; immutable JobLimits also bounds each complete NDJSON envelope"))
                    .mut_arg("store_results", |arg| arg.help(
                        "Required consent to retain private complete generation results and correlated full-source reviews"))
                    .mut_arg("max_checkpoints", |arg| arg.help(
                        "One invocation checkpoint allowance across input, generation, reviews and durable publication"))
                    .after_help(job_cli::INPUT_RETENTION_HELP)
                    .after_long_help(concat!(
                        "--prefill-rows and --compute-threads compose on one persistent numerical team. Physical widths may change on authenticated resume. ",
                        "Compact safe-bpe-v1 uses --max-total-tokenizer-* for ONE complete document including preparation, reconstruction, generation and review. ",
                        "--max-invocation-tokenizer-* reserves those complete grants across preparation attempts, including failures, and defaults to one document. ",
                        "Both declarations authenticate on resume; only the declared invocation tokenizer allowance starts fresh. Durable native work, masks and attempts remain spent. ",
                        "Byte-fallback rejects tokenizer-only flags. Complete document/recipe/population/native/team/output memory is admitted before key, population or model IO. ",
                        "Requires metadata-store and asupersync-runtime on Linux x86-64/AArch64. No flush records, per-record policy overrides, automatic retry, selected rows, cohorts, sampling, thinking or tools.")))
            };
            let start = operation("start");
            let resume = operation("resume").arg(clap::Arg::new("discard_uncommitted_tail")
                .long("discard-uncommitted-tail").action(clap::ArgAction::SetTrue)
                .help("After authentication, explicitly discard uncommitted spool bytes/stages; otherwise refuse them"));
            clap::Command::new(name)
                .about("Start or resume complete-document INT8 generation with full-source review")
                .subcommand_required(true).subcommand(start).subcommand(resume)
        }).collect()
}

#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct JobEnvelope {
    pub config: Int8SemanticSourceDocumentConfig,
    pub review: Int8FaithfulnessMapLimits,
    pub work: Int8SemanticSourceDocumentBatchLimits,
    pub transport: PopulationReadLimits,
    pub preparation_bytes: u64,
    pub io_bytes: u64,
    pub journal_bytes: u64,
    pub serialization_bytes: u64,
}
impl JobCommand {
    pub(in crate::candidate_cli) fn from_matches(name: &str, matches: &clap::ArgMatches)
        -> Result<Self, clap::Error> {
        let (operation, matches) = matches.subcommand().ok_or_else(|| clap::Error::raw(
            clap::error::ErrorKind::MissingSubcommand, "semantic document job operation required"))?;
        let mode = match operation {
            "start" => RunMode::Start,
            "resume" => RunMode::Resume { discard_uncommitted: matches.get_flag("discard_uncommitted_tail") },
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "semantic document job operation refused")),
        };
        let policy = match name {
            "summarize-semantic-map-job" => Policy::Summary(
                document::SummarySemanticDocumentCommand::from_matches(matches)?),
            "answer-semantic-map-job" => {
                let request = RequestArgs::from_arg_matches(matches)?;
                Policy::Question { input: request.input, semantic_options: request.semantic_options,
                    document: QuestionDocumentArgs::from_matches(matches)?,
                    review: ReviewArgs::from_arg_matches(matches)? }
            }
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "semantic document job task refused")),
        };
        Ok(Self { mode, policy, storage: StorageArgs::from_arg_matches(matches)?,
            encoding: InvocationEncodingArgs::from_arg_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn input(&self) -> &std::path::Path {
        match &self.policy { Policy::Summary(c) => &c.input, Policy::Question { input, .. } => input }
    }
    pub(in crate::candidate_cli) fn semantic_options(&self) -> &std::path::Path {
        match &self.policy { Policy::Summary(c) => &c.semantic_options,
            Policy::Question { semantic_options, .. } => semantic_options }
    }
    pub(in crate::candidate_cli) fn source_options(&self) -> Option<&std::path::Path> {
        match &self.policy { Policy::Summary(c) => c.document.options.as_deref(),
            Policy::Question { document, .. } => document.options.as_deref() }
    }
    pub(in crate::candidate_cli) fn task_name(&self) -> &'static str {
        match &self.policy { Policy::Summary(_) => "summarize-semantic-map",
            Policy::Question { .. } => "answer-semantic-map" }
    }
    pub(in crate::candidate_cli) fn validate(&self) -> Result<DocumentLimits, Failure> {
        let s = &self.storage;
        s.input_retention.validate(self.mode, self.input()).map_err(storage_failure)?;
        let local = |path: &std::path::Path| !path.as_os_str().is_empty() && path.as_os_str() != "-"
            && !path.to_str().is_some_and(|text| text.contains("://"));
        if !s.store_results || !local(&s.job_dir) || !local(&s.key_file) || !local(&s.limits_file)
            || !(1..=1024 * 1024).contains(&s.max_stream_mib)
            || !(1..=1_000_000_000).contains(&s.max_input_lines)
            || s.journal_memory_mib == 0 || s.serialization_memory_mib == 0 {
            return Err(Failure::usage("semantic_document_job_storage_options"));
        }
        let document = match &self.policy {
            Policy::Summary(command) => DocumentLimits::Summary(command.validate().map_err(population_failure)?),
            Policy::Question { input, semantic_options, document, review } => DocumentLimits::Question(
                question::admit_document(document, input.clone(), semantic_options, review).map_err(population_failure)?),
        };
        self.encoding.limits(&document).map_err(population_failure)?;
        for mib in [s.journal_memory_mib, s.serialization_memory_mib] {
            if mib.checked_mul(MIB).is_none_or(|bytes| bytes > document.shared().memory_bytes) {
                return Err(Failure::usage("semantic_document_job_memory_options"));
            }
        }
        Ok(document)
    }

    pub(in crate::candidate_cli) fn lifetime_limits(&self, document: &DocumentLimits,
        source_options: Option<&str>, options: &Int8SourceSemanticOptions, job: JobLimits)
        -> Result<JobEnvelope, Failure> {
        job.validate().map_err(|_| Failure::usage("semantic_document_job_limits"))?;
        options.validate().map_err(|_| Failure::usage("semantic_document_job_semantic_options"))?;
        if job.max_id_bytes > 256 || options.limits.max_output_bytes > job.max_result_bytes as u64 {
            return Err(Failure::usage("semantic_document_job_item_ceiling"));
        }
        let (config, review) = match (&self.policy, document) {
            (Policy::Summary(command), DocumentLimits::Summary(document)) => {
                let mut config = command.configuration(document,
                    summary_cli::parse_options(source_options).map_err(population_failure)?, options)
                    .map_err(population_failure)?;
                // Source-only and combined population work share journal authority;
                // the independent per-document generation ceiling remains intact.
                config.max_model_work = job.max_work.model;
                config.max_mask_visits = job.max_work.mask_node_visits;
                config.max_verification = lifetime_verification(
                    config.source_verification_reservation().map_err(|_| lifetime_failure())?, job.max_attempts)?;
                config.max_synthesis_verification = lifetime_verification(
                    config.synthesis_verification_reservation(), job.max_attempts)?;
                config.max_summary_scan_steps = product(config.summary_scan_reservation(), job.max_attempts)?;
                config.validate().map_err(|_| lifetime_failure())?;
                (Int8SemanticSourceDocumentConfig::Summary(config),
                    command.review_limits(document, options).map_err(population_failure)?)
            }
            (Policy::Question { document: args, review, .. }, DocumentLimits::Question(document)) => {
                let mut config = question::configuration_for_document(args, document,
                    question_cli::parse_options(source_options).map_err(population_failure)?, options)
                    .map_err(population_failure)?;
                config.max_model_work = job.max_work.model;
                config.max_mask_visits = job.max_work.mask_node_visits;
                config.max_verification = lifetime_verification(config.verification, job.max_attempts)?;
                config.validate().map_err(|_| lifetime_failure())?;
                (Int8SemanticSourceDocumentConfig::Question(config),
                    review.limits(document.common.context_tokens, document.shared.kv_bytes,
                        document.common.max_input_bytes, options).map_err(population_failure)?)
            }
            _ => return Err(Failure::usage("semantic_document_job_task_mismatch")),
        };
        if config.source_bytes().checked_add(config.question_bytes())
            .is_none_or(|bytes| bytes > job.max_input_bytes_per_item) {
            return Err(Failure::usage("semantic_document_job_item_ceiling"));
        }
        let work = Int8SemanticSourceDocumentBatchLimits { max_model_work: job.max_work.model,
            max_encoding_work: self.encoding.limits(document).map_err(population_failure)? };
        work.validate_document(config, options, document.encoding(), document.encoding_work())
            .map_err(|_| lifetime_failure())?;
        let transport = PopulationReadLimits { max_stream_bytes: product(self.storage.max_stream_mib, MIB)?,
            max_lines: self.storage.max_input_lines };
        transport.validate().map_err(|_| Failure::usage("semantic_document_job_transport"))?;
        Ok(JobEnvelope { config, review, work, transport,
            preparation_bytes: document.shared().preparation_bytes,
            io_bytes: product(IO_BUFFER_BYTES as u64, 2)?,
            journal_bytes: product(self.storage.journal_memory_mib, MIB)?,
            serialization_bytes: product(self.storage.serialization_memory_mib, MIB)? })
    }

    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static>(self, input: R,
        output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        let operation = self.mode.name(); let task = self.task_name();
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { protocol: PROTOCOL, schema_version: 1, operation, task,
                    status: "error", code: failure.code, exit_code: failure.exit,
                    cancellation: failure.cancellation, durable_progress_may_exist: true,
                    recovery: "authenticate stored job status or explicitly resume; do not assume rollback" };
                if publish(&report, job_cli::REPORT_BYTES, diagnostics).is_err() && failure.cancellation.is_none() {
                    return ErrorCode::Generic.as_process_exit();
                }
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute_owned<R: Read + Send + 'static>(self, input: R, output: &mut impl Write) -> Result<(), Failure> {
        let document = self.validate()?;
        #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")))]
        { runtime::source_semantic::document_jobs::execute(self, document, input, output) }
        #[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"))))]
        { let _ = (self, document, input, output);
            Err(Failure::usage("semantic_document_job_profile_unavailable")) }
    }
}
impl InvocationEncodingArgs {
    fn limits(&self, document: &DocumentLimits) -> Result<Option<SafeBpeWorkLimits>, CandidateError> {
        let supplied = [self.max_invocation_tokenizer_input_bytes, self.max_invocation_tokenizer_output_tokens,
            self.max_invocation_tokenizer_pair_checks, self.max_invocation_tokenizer_pair_bytes]
            .iter().any(Option::is_some);
        match (document.encoding(), document.encoding_work()) {
            (UntrustedEncoding::ByteFallback, None) if !supplied => Ok(None),
            (UntrustedEncoding::SafeBpeV1(_), Some(one)) => {
                let total = SafeBpeWorkLimits {
                    max_input_bytes: self.max_invocation_tokenizer_input_bytes.unwrap_or(one.max_input_bytes),
                    max_output_tokens: self.max_invocation_tokenizer_output_tokens.unwrap_or(one.max_output_tokens),
                    max_pair_checks: self.max_invocation_tokenizer_pair_checks.unwrap_or(one.max_pair_checks),
                    max_pair_bytes: self.max_invocation_tokenizer_pair_bytes.unwrap_or(one.max_pair_bytes),
                };
                total.validate().map_err(|_| CandidateError::Arguments)?;
                if total.max_input_bytes < one.max_input_bytes || total.max_output_tokens < one.max_output_tokens
                    || total.max_pair_checks < one.max_pair_checks || total.max_pair_bytes < one.max_pair_bytes {
                    return Err(CandidateError::Arguments);
                }
                Ok(Some(total))
            }
            _ => Err(CandidateError::Arguments),
        }
    }
}
fn lifetime_verification(per: GroundingBudget, attempts: u64) -> Result<GroundingBudget, Failure> {
    let count = usize::try_from(attempts).map_err(|_| lifetime_failure())?;
    Ok(GroundingBudget { max_fields: per.max_fields.checked_mul(count).ok_or_else(lifetime_failure)?,
        max_matches: per.max_matches.checked_mul(count).ok_or_else(lifetime_failure)?,
        max_scan_steps: product(per.max_scan_steps, attempts)? })
}
fn product(value: u64, count: u64) -> Result<u64, Failure> {
    value.checked_mul(count).ok_or_else(lifetime_failure)
}
fn lifetime_failure() -> Failure { Failure::usage("semantic_document_job_lifetime_work") }
pub(in crate::candidate_cli) fn storage_failure(error: job_cli::Failure) -> Failure {
    Failure { exit: error.exit, code: error.code, cancellation: None }
}
pub(in crate::candidate_cli) fn population_failure(error: CandidateError) -> Failure {
    corpus::population_failure(error)
}
pub(in crate::candidate_cli) const PROTOCOL: &str = "fnlp-candidate-int8-semantic-source-document-job-v1";
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, operation: &'static str, task: &'static str,
    status: &'static str, code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    durable_progress_may_exist: bool, recovery: &'static str,
}
#[cfg(test)] pub(in crate::candidate_cli) mod tests;
