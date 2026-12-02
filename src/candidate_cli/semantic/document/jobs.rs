//! Retained complete-document object extraction and all-source field review.
#![cfg_attr(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
use super::*;
use crate::{
    batch::extract::semantic::int8::document::Int8SemanticObjectDocumentBatchLimits,
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs::{self as job_cli, RunMode},
        semantic::jobs::{StorageArgs, storage_failure}, stream::Failure},
    jobs::{JobLimits, population::PopulationReadLimits},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

pub(crate) struct JobCommand {
    pub(in crate::candidate_cli) mode: RunMode,
    pub(in crate::candidate_cli) document: SemanticObjectDocumentCommand,
    pub(in crate::candidate_cli) storage: StorageArgs,
    encoding: InvocationEncodingArgs,
    verification: LifetimeGroundingArgs,
}
#[derive(Args)]
struct LifetimeGroundingArgs {
    /// Lifetime complete-document field checks; omitted funds every allowed attempt.
    #[arg(long)] max_job_verification_fields: Option<usize>,
    /// Lifetime evidence matches; omitted funds every allowed attempt.
    #[arg(long)] max_job_verification_matches: Option<usize>,
    /// Lifetime source scan steps; omitted funds every allowed attempt.
    #[arg(long)] max_job_verification_scan_steps: Option<u64>,
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    let operation = |name: &'static str, about: &'static str| {
        LifetimeGroundingArgs::augment_args(InvocationEncodingArgs::augment_args(
            StorageArgs::augment_args(super::definition().name(name).about(about)
                .long_about(concat!(
                    "Retain one complete original-document object result and all configured complete-source field reviews per NDJSON item. ",
                    "Every lossless extraction chunk contributes to exact original-schema reconciliation; conflicting values or missing required properties refuse the item. ",
                    "Review each configured scalar claim against ALL original-source chunks, including counterevidence outside the extraction chunk. ",
                    "A failed extraction, reconciliation or review commits no partial result. ",
                    "Requires --store-results, an existing protected --job-dir, original --job-id and --key-file, immutable --limits, --schema and --semantic-options. ",
                    "Input is the COMPLETE original {id,text} NDJSON population, unless it was explicitly retained. Non-null task_args and flush controls are refused. ",
                    "Resume authenticates original inputs, exact schema bytes, chunk/reconciliation/review policies, both compiler identities and all limits before repair or inference. ",
                    "JobLimits.max_work is the sole lifetime authority for native work and masks; each attempt reserves its complete combined declaration before generation. ",
                    "Early EOS, failed claims, interrupted publication and resume never refund native work or attempts. Committed items are skipped. ",
                    "Private content stays in the protected spool or explicit materialization; stdout contains progress metadata only. ",
                    "Reviews remain uncalibrated same-model diagnostics, not independent proof, automatic acceptance or field repair.")))))
            .mut_arg("input", |arg| arg.help("COMPLETE original NDJSON population; omit with --use-retained-input; '-' reads stdin"))
            .mut_arg("max_input_bytes", |arg| arg.help("Complete original-document ceiling; immutable job item limits must fit"))
            .after_help(job_cli::INPUT_RETENTION_HELP)
            .after_long_help(concat!(
                "--prefill-rows and --compute-threads compose on one engine/team across every chunk, field review and pending document. ",
                "Physical widths may change on resume without changing the semantic recipe or granting native work. ",
                "Compact safe-bpe-v1 shares one actual tokenizer ledger across preparation, reconstruction, failed probes and reviews for this invocation. ",
                "The exact per-call policy and invocation caps authenticate on resume; only that explicitly declared tokenizer invocation allowance is fresh. ",
                "All grounding axes are conservatively funded for every permitted durable attempt; explicit --max-job-verification-* values must fund every allowed attempt. ",
                "Complete document/review/native/team/input/recipe/output memory is admitted before private schema, key, population or model IO. ",
                "Requires metadata-store and asupersync-runtime on Linux x86-64/AArch64. No automatic retry, selected rows, cohorts, sampling, thinking, tools or inference network."))
    };
    let start = operation("start", "Create a retained INT8 complete-document semantic object job");
    let resume = operation("resume", "Authenticate and finish pending complete-document semantic objects")
        .arg(clap::Arg::new("discard_uncommitted_tail").long("discard-uncommitted-tail")
            .action(clap::ArgAction::SetTrue)
            .help("After authentication, explicitly discard uncommitted spool bytes/stages; otherwise refuse them"));
    clap::Command::new("extract-semantic-map-job")
        .about("Start or resume whole-document extraction with complete-source semantic review")
        .subcommand_required(true).subcommand(start).subcommand(resume)
}

#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct JobEnvelope {
    pub work: Int8SemanticObjectDocumentBatchLimits,
    pub transport: PopulationReadLimits,
    pub io_bytes: u64,
    pub journal_bytes: u64,
    pub serialization_bytes: u64,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
}
impl JobCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let (name, matches) = matches.subcommand().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "semantic object job operation required"))?;
        let mode = match name {
            "start" => RunMode::Start,
            "resume" => RunMode::Resume { discard_uncommitted: matches.get_flag("discard_uncommitted_tail") },
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "semantic object job operation refused")),
        };
        Ok(Self { mode, document: SemanticObjectDocumentCommand::from_matches(matches)?,
            storage: StorageArgs::from_arg_matches(matches)?,
            encoding: InvocationEncodingArgs::from_arg_matches(matches)?,
            verification: LifetimeGroundingArgs::from_arg_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn validate(&self) -> Result<(CandidateArgs, Limits), Failure> {
        let source = &self.document.source;
        let storage = &self.storage;
        storage.input_retention.validate(self.mode, &source.input).map_err(storage_failure)?;
        let local = |path: &std::path::Path| !path.as_os_str().is_empty() && path.as_os_str() != "-"
            && !path.to_str().is_some_and(|text| text.contains("://"));
        if !storage.store_results || !local(&storage.job_dir) || !local(&storage.key_file)
            || !local(&storage.limits_file) || !(1..=1024 * 1024).contains(&storage.max_stream_mib)
            || !(1..=1_000_000_000).contains(&storage.max_input_lines)
            || storage.journal_memory_mib == 0 || storage.serialization_memory_mib == 0
            || source.head.selected_rows.is_some()
            || self.verification.max_job_verification_fields == Some(0)
            || self.verification.max_job_verification_matches == Some(0)
            || self.verification.max_job_verification_scan_steps == Some(0) {
            return Err(Failure::usage("semantic_object_job_storage_options"));
        }
        self.encoding_work_limits()?;
        let (args, limits) = self.document.validate().map_err(super::super::population_failure)?;
        for mib in [storage.journal_memory_mib, storage.serialization_memory_mib] {
            if mib.checked_mul(MIB).is_none_or(|bytes| bytes > limits.memory_bytes) {
                return Err(Failure::usage("semantic_object_job_memory_options"));
            }
        }
        Ok((args, limits))
    }
    pub(in crate::candidate_cli) fn encoding_work_limits(&self) -> Result<Option<SafeBpeWorkLimits>, Failure> {
        self.encoding.limits(&self.document.source.encoding_policy().map_err(super::super::population_failure)?)
            .map_err(super::super::population_failure)
    }
    pub(in crate::candidate_cli) fn lifetime_limits(&self, args: &CandidateArgs, limits: Limits,
        options: &Int8SemanticOptions, job: JobLimits) -> Result<JobEnvelope, Failure> {
        job.validate().map_err(|_| Failure::usage("semantic_object_job_limits"))?;
        self.document.source.admit_options(args, limits, options).map_err(super::super::population_failure)?;
        if job.max_input_bytes_per_item > self.document.source.host.max_input_bytes
            || options.limits.max_output_bytes > job.max_result_bytes as u64 {
            return Err(Failure::usage("semantic_object_job_complete_item_ceiling"));
        }
        let extraction = self.document.mapping_limits(limits, options).map_err(super::super::population_failure)?;
        self.document.review_limits(args, limits, options).map_err(super::super::population_failure)?;
        let per = extraction.mapping.verification;
        let every = |n: u64| n.checked_mul(job.max_attempts)
            .ok_or_else(|| Failure::usage("semantic_object_job_grounding_arithmetic"));
        let fields = usize::try_from(every(per.max_fields as u64)?)
            .map_err(|_| Failure::usage("semantic_object_job_grounding_arithmetic"))?;
        let matches = usize::try_from(every(per.max_matches as u64)?)
            .map_err(|_| Failure::usage("semantic_object_job_grounding_arithmetic"))?;
        let scans = every(per.max_scan_steps)?;
        let max_verification = GroundingBudget {
            max_fields: self.verification.max_job_verification_fields.unwrap_or(fields),
            max_matches: self.verification.max_job_verification_matches.unwrap_or(matches),
            max_scan_steps: self.verification.max_job_verification_scan_steps.unwrap_or(scans),
        };
        if max_verification.max_fields < fields || max_verification.max_matches < matches
            || max_verification.max_scan_steps < scans {
            return Err(Failure::usage("semantic_object_job_lifetime_grounding"));
        }
        let work = Int8SemanticObjectDocumentBatchLimits { max_model_work: job.max_work.model,
            max_mask_node_visits: job.max_work.mask_node_visits, max_verification };
        work.validate_document(options.max_model_work, extraction)
            .map_err(|_| Failure::usage("semantic_object_job_lifetime_work"))?;
        let product = |n: u64, m: u64| n.checked_mul(m)
            .ok_or_else(|| Failure::usage("semantic_object_job_memory_arithmetic"));
        let transport = PopulationReadLimits { max_stream_bytes: product(self.storage.max_stream_mib, MIB)?,
            max_lines: self.storage.max_input_lines };
        transport.validate().map_err(|_| Failure::usage("semantic_object_job_transport"))?;
        Ok(JobEnvelope { work, transport, io_bytes: product(IO_BUFFER_BYTES as u64, 2)?,
            journal_bytes: product(self.storage.journal_memory_mib, MIB)?,
            serialization_bytes: product(self.storage.serialization_memory_mib, MIB)?,
            encoding_work_limits: self.encoding_work_limits()? })
    }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static>(self, input: R,
        output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        let operation = self.mode.name();
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let error = ErrorReport { protocol: PROTOCOL, schema_version: 1, operation,
                    status: "error", code: failure.code, exit_code: failure.exit,
                    cancellation: failure.cancellation, durable_progress_may_exist: true,
                    recovery: "authenticate stored job status or explicitly resume; do not assume rollback" };
                if publish(&error, job_cli::REPORT_BYTES, diagnostics).is_err() {
                    return ErrorCode::Generic.as_process_exit();
                }
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute_owned<R: Read + Send + 'static>(self, input: R, output: &mut impl Write) -> Result<(), Failure> {
        let (args, limits) = self.validate()?;
        #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")))]
        { runtime::semantic::document::jobs::execute(self, args, limits, input, output) }
        #[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"))))]
        { let _ = (self, args, limits, input, output); Err(Failure::usage("semantic_object_job_profile_unavailable")) }
    }
}
pub(in crate::candidate_cli) const PROTOCOL: &str = "fnlp-candidate-int8-semantic-object-document-job-v1";
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, operation: &'static str, status: &'static str,
    code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    durable_progress_may_exist: bool, recovery: &'static str,
}

#[cfg(test)] pub(in crate::candidate_cli) mod tests;
