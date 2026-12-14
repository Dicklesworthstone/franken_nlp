//! Authenticated retained complete-document cited summaries on native INT8.
//! Immutable stored limits own native, mask and attempt lifetime authority.
#![cfg_attr(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
use std::{io::{Read, Write}, path::PathBuf, process::ExitCode};
use clap::{Args, FromArgMatches};
use serde::Serialize;
use crate::{
    batch::source::quantized::summary::Int8SummaryDocumentBatchConfig,
    candidate_cli::{MIB, publish, batch::IO_BUFFER_BYTES,
        int4::extract_job::StorageArgs, jobs::{self as job_cli, RunMode},
        summary_corpus::{self as summary, SummaryDocumentArgs, SummaryDocumentLimits}, stream::Failure},
    error::ErrorCode,
    jobs::{JobLimits, population::PopulationReadLimits, summary_document::{
        Int8SummaryDocumentJobMemoryLimits, Int8SummaryDocumentJobMemoryRequirement,
        Int8SummaryDocumentCohortJobMemoryRequirement}},
    native_engine::{strict_int8::prefill::Int8PrefillLimits,
        constrained_int8::sparse::Int8JsonSparseLimits},
    tasks::summarize::SummaryOptions,
    validation::grounded_fields::GroundingBudget,
};

pub(in crate::candidate_cli) struct SummaryDocumentJobCommand {
    pub(in crate::candidate_cli) mode: RunMode,
    pub(in crate::candidate_cli) args: JobArgs,
}
pub(in crate::candidate_cli) struct JobArgs {
    pub(in crate::candidate_cli) input: PathBuf,
    pub(in crate::candidate_cli) document: SummaryDocumentArgs,
    pub(in crate::candidate_cli) storage: StorageArgs,
    cohort_chunks: Option<usize>,
    max_selected_rows: Option<usize>,
}
#[derive(Args)]
struct InputArgs {
    /// COMPLETE original NDJSON population; omit only with --use-retained-input.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Execute independent discovery chunks together; fixed across resumes.
    #[arg(long, value_name = "N", conflicts_with = "prefill_rows")]
    cohort_chunks: Option<usize>,
    /// Exact legal-token row cap for discovery; an over-cap grammar refuses.
    #[arg(long, value_name = "N", requires = "cohort_chunks")]
    max_selected_rows: Option<usize>,
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    let operation = |name: &'static str, about: &'static str| {
        let command = summary::document_definition(clap::Command::new(name).about(about))
            .long_about("Retain complete original {id,text,task_args?} NDJSON documents with fixed SummaryOptions. task_args may be absent, null or an empty object; per-record policy overrides are rejected. Exact bullet/evidence union and final document-wide ranking is the default. --synthesize-summary adds a new summary from verified original-source quotations; --hierarchical-summary explicitly permits bounded lossy quotation selection. Generated map bullets never become source facts. All discovery and allowed continuation calls, source verification, independent quotation verification and reducer scans are reserved under immutable per-document and lifetime ceilings. Every selected pass must validate before one whole document result commits. Mode, both option sets, reduction/evidence limits, encoding and prompt schedule are authenticated and must match on resume. Requires --store-results, an existing protected --job-dir, --key-file, --job-id and immutable --limits. JobLimits.max_input_bytes_per_item bounds the encoded record including escaping, id and framing. JobLimits.max_work is the sole lifetime native/mask allowance, including failed attempts. Source verification, synthesis verification and deterministic scans are each conservatively bounded by the corresponding complete-document reservation times immutable max_attempts. Restarts never replenish these allowances. Supply the COMPLETE original population on resume unless explicit retained-input replay is selected. Compact tokenizer totals apply to one original source through preparation, reconstruction, failed grouping probes and every continuation; they are invocation-local rather than journal counters. --prefill-rows composes with one persistent projection team; worker width may change on resume while semantic policy remains fixed. Complete population, source owners, native state, summary frontiers and output are admitted before key/model/population IO. Stdout reports metadata only. --materialize publishes private results after all items commit. Citation membership is structural and does not establish entailment. Requires metadata-store and asupersync-runtime on Linux x86-64/AArch64.")
            .after_help(job_cli::INPUT_RETENTION_HELP)
            .after_long_help("--cohort-chunks N executes native discovery cohorts within each original document (1..=64, no larger than --max-chunks). --max-selected-rows R bounds exact legal-token rows without pruning. Both values are authenticated and must match on resume. --compute-threads remains an independent worker count. Cohorts support exact union, synthesis, hierarchy, original input and retained replay; they cannot combine with --prefill-rows. No chunk or partial summary commits independently.")
            .mut_arg("max_checkpoints", |arg| arg.help("Cooperative invocation ceiling; durable work and attempts never renew"));
        let command = StorageArgs::augment_args(InputArgs::augment_args(command))
            .mut_arg("store_results", |arg| arg.help("Required consent to retain private complete summary results"))
            .mut_arg("materialize", |arg| arg.help("Publish verified materialized.ndjson after ALL items commit; never replace it"));
        if name == "resume" {
            command.arg(clap::Arg::new("discard_uncommitted_tail").long("discard-uncommitted-tail")
                .action(clap::ArgAction::SetTrue)
                .help("After authentication, explicitly discard uncommitted spool bytes/stages; otherwise refuse them"))
        } else { command }
    };
    clap::Command::new("summarize-job")
        .about("Start or resume complete-document cited INT8 summaries")
        .subcommand_required(true)
        .subcommand(operation("start", "Create a retained complete-document summary job"))
        .subcommand(operation("resume", "Authenticate the original population and summarize pending documents"))
}

pub(in crate::candidate_cli) struct JobExecutionLimits {
    pub(in crate::candidate_cli) document: SummaryDocumentLimits,
    pub(in crate::candidate_cli) config: Int8SummaryDocumentBatchConfig,
    pub(in crate::candidate_cli) transport: PopulationReadLimits,
    pub(in crate::candidate_cli) memory: Int8SummaryDocumentJobMemoryRequirement,
    pub(in crate::candidate_cli) cohort: Option<Int8SummaryDocumentCohortJobMemoryRequirement>,
    pub(in crate::candidate_cli) selected: Option<Int8JsonSparseLimits>,
    pub(in crate::candidate_cli) execution_bytes: u64,
    pub(in crate::candidate_cli) minimum_memory_bytes: u64,
    pub(in crate::candidate_cli) io_reserve_bytes: u64,
    pub(in crate::candidate_cli) journal_reserve_bytes: u64,
    pub(in crate::candidate_cli) serialization_reserve_bytes: u64,
}

impl JobExecutionLimits {
    pub(in crate::candidate_cli) fn execution(&self) -> &'static str {
        use crate::tasks::source_planning::quantized::long::{
            summary::INT8_CORPUS_SUMMARY_COHORT_EXECUTION,
            cohort::synthesis::{INT8_SYNTHESIS_COHORT_EXECUTION, INT8_HIERARCHY_COHORT_EXECUTION},
        };
        if self.selected.is_none() { return self.document.execution(); }
        if self.document.hierarchy.is_some() { INT8_HIERARCHY_COHORT_EXECUTION }
        else if self.document.synthesis.is_some() { INT8_SYNTHESIS_COHORT_EXECUTION }
        else { INT8_CORPUS_SUMMARY_COHORT_EXECUTION }
    }
}

impl JobArgs {
    pub(in crate::candidate_cli) fn selected_rows(&self) -> Result<Option<Int8JsonSparseLimits>, Failure> {
        match self.cohort_chunks {
            Some(width) if (1..=64).contains(&width) => {
                let selected = Int8JsonSparseLimits { max_rows_per_step: self.max_selected_rows
                    .unwrap_or(crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE) };
                selected.validate().map_err(|_| Failure::usage("int8_summary_document_job_cohorts"))?;
                Ok(Some(selected))
            }
            None if self.max_selected_rows.is_none() => Ok(None),
            _ => Err(Failure::usage("int8_summary_document_job_cohorts")),
        }
    }
    /// Validate all path/numeric policy before even bounded limits/options IO.
    pub(in crate::candidate_cli) fn validate(&self) -> Result<SummaryDocumentLimits, Failure> {
        let storage = &self.storage;
        storage.input_retention.limits().map_err(storage_failure)?;
        let local = |path: &std::path::Path| !path.as_os_str().is_empty() && path.as_os_str() != "-";
        if !storage.store_results || !local(&storage.job_dir) || !local(&storage.key_file)
            || !local(&storage.limits_file) || !(1..=1024 * 1024).contains(&storage.max_stream_mib)
            || !(1..=1_000_000_000).contains(&storage.max_input_lines)
            || storage.journal_memory_mib == 0 || storage.serialization_memory_mib == 0 {
            return Err(Failure::usage("int8_summary_document_job_storage"));
        }
        let mut document = self.document.admit(self.input.clone())
            .map_err(|_| Failure::usage("int8_summary_document_job_options"))?;
        if self.selected_rows()?.is_some() {
            let width = self.cohort_chunks.ok_or_else(|| Failure::usage("int8_summary_document_job_cohorts"))?;
            if document.prefill.is_some() || width > document.mapping.chunks.max_chunks {
                return Err(Failure::usage("int8_summary_document_job_cohorts"));
            }
            document.shared.compute = document.common.compute.admit_cohort_rows(width)
                .map_err(|_| Failure::usage("int8_summary_document_job_cohorts"))?;
            document.mapping.reduction.map_batch_chunks = width;
        }
        for mib in [storage.journal_memory_mib, storage.serialization_memory_mib] {
            if mib.checked_mul(MIB).is_none_or(|bytes| bytes > document.shared.memory_bytes) {
                return Err(Failure::usage("int8_summary_document_job_memory_options"));
            }
        }
        Ok(document)
    }

    /// The encoded item ceiling and complete decoded source ceiling
    /// are independent. The parser/population quote prices the former exactly;
    /// no lifetime allowance is multiplied by population or retry counts.
    pub(in crate::candidate_cli) fn lifetime_limits(&self, document: SummaryDocumentLimits,
        job: JobLimits, options: SummaryOptions) -> Result<JobExecutionLimits, Failure> {
        job.validate().map_err(|_| Failure::usage("job_limits"))?;
        let selected = self.selected_rows()?;
        if document.mapping.reduction.map_batch_chunks != self.cohort_chunks.unwrap_or(1)
            || (selected.is_some() && document.prefill.is_some()) {
            return Err(Failure::usage("int8_summary_document_job_cohorts"));
        }
        let passes = document.hierarchy.map_or(usize::from(document.synthesis.is_some()), |limits| limits.max_passes);
        let calls = document.mapping.chunks.max_chunks.checked_add(passes)
            .and_then(|calls| u64::try_from(calls).ok())
            .ok_or_else(|| Failure::usage("int8_summary_document_job_verification_lifetime"))?;
        let source_per_document = verification_lifetime(document.planning.source.verification, calls)?;
        let max_verification = verification_lifetime(source_per_document, job.max_attempts)?;
        let zero = GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 };
        let max_synthesis_verification = verification_lifetime(
            document.synthesis.map_or(zero, |limits| limits.verification), job.max_attempts)?;
        let per_summary_scans = if document.synthesis.is_some() { 0 } else {
            document.aggregation.aggregation.max_scan_steps
        };
        let max_summary_scan_steps = per_summary_scans.checked_mul(job.max_attempts)
            .ok_or_else(|| Failure::usage("int8_summary_document_job_reduction_lifetime"))?;
        let config = self.document.configuration(&document, options, job.max_work.model,
            job.max_work.mask_node_visits, max_verification, max_synthesis_verification, max_summary_scan_steps)
            .map_err(|_| Failure::usage("int8_summary_document_job_lifetime_policy"))?;
        if config.source_verification_reservation().map_err(|_| Failure::usage(
            "int8_summary_document_job_verification_lifetime"))? != source_per_document {
            return Err(Failure::usage("int8_summary_document_job_verification_lifetime"));
        }
        let transport = PopulationReadLimits {
            max_stream_bytes: product(self.storage.max_stream_mib, MIB)?,
            max_lines: self.storage.max_input_lines,
        };
        let io_reserve_bytes = product(IO_BUFFER_BYTES as u64, 2)?;
        let journal_reserve_bytes = product(self.storage.journal_memory_mib, MIB)?;
        let serialization_reserve_bytes = product(self.storage.serialization_memory_mib, MIB)?;
        let memory_limits = Int8SummaryDocumentJobMemoryLimits {
            document: summary::document_memory_limits(&document, io_reserve_bytes), transport,
            journal_reserve_bytes, serialization_reserve_bytes,
        };
        let input = self.storage.input_retention.input_memory().map_err(storage_failure)?;
        let cohort = selected.map(|selected| memory_limits.cohort_requirements(config, job, input, selected))
            .transpose().map_err(|_| Failure::usage("int8_summary_document_job_cohort_population_limits"))?;
        let mut memory = match cohort {
            Some(required) => Int8SummaryDocumentJobMemoryRequirement { document: required.document,
                population_buffer_bytes: required.population_buffer_bytes },
            None => memory_limits.requirements(config, job, input)
                .map_err(|_| Failure::usage("int8_summary_document_job_population_limits"))?,
        };
        let prefill_bytes = document.prefill.map(Int8PrefillLimits::validate).transpose()
            .map_err(|_| Failure::usage("int8_summary_document_job_prefill"))?.unwrap_or(0);
        memory.document.workspace_bytes = sum(&[memory.document.workspace_bytes, prefill_bytes])?;
        let d = memory.document;
        let execution_bytes = sum(&[d.input_bytes, d.native.kv_bytes, d.workspace_bytes,
            d.document_workspace_bytes, d.output_reservation_bytes, document.shared.compute.workspace_bytes])?;
        let execution_peak = sum(&[execution_bytes, document.shared.weight_bytes, 192 * MIB, 65_536])?;
        let loading_peak = sum(&[document.shared.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
        // The CLI Session retains its original preparation owner while the
        // host independently owns compiler/population execution preparation.
        let minimum_memory_bytes = sum(&[document.shared.preparation_bytes, execution_peak.max(loading_peak)])?;
        if minimum_memory_bytes > document.shared.memory_bytes {
            return Err(Failure { exit: ErrorCode::AdmissionOrResourceLimit,
                code: "int8_summary_document_job_population_memory", cancellation: None });
        }
        Ok(JobExecutionLimits { document, config, transport, memory, cohort, selected, execution_bytes,
            minimum_memory_bytes, io_reserve_bytes, journal_reserve_bytes, serialization_reserve_bytes })
    }
}

impl SummaryDocumentJobCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let (name, matches) = matches.subcommand().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "summary document job operation required"))?;
        let mode = match name {
            "start" => RunMode::Start,
            "resume" => RunMode::Resume { discard_uncommitted: matches.get_flag("discard_uncommitted_tail") },
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "summary document job operation refused")),
        };
        let input = InputArgs::from_arg_matches(matches)?;
        Ok(Self { mode, args: JobArgs {
            input: input.input, cohort_chunks: input.cohort_chunks, max_selected_rows: input.max_selected_rows,
            document: SummaryDocumentArgs::from_matches(matches)?, storage: StorageArgs::from_arg_matches(matches)?,
        } })
    }

    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static>(self,
        input: R, output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        let operation = self.mode.name();
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => report_job_failure(operation, failure, diagnostics),
        }
    }

    pub(in crate::candidate_cli) fn execute_owned<R: Read + Send + 'static>(self,
        input: R, output: &mut impl Write) -> Result<(), Failure> {
        self.args.storage.input_retention.validate(self.mode, &self.args.input).map_err(storage_failure)?;
        let admitted = self.args.validate()?;
        #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")))]
        { crate::candidate_cli::runtime::owned_jobs::summary_document::execute(self.mode, self.args, admitted, input, output) }
        #[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"))))]
        { let _ = (self, admitted, input, output);
            Err(Failure::usage("int8_summary_document_job_profile_unavailable")) }
    }
}

fn verification_lifetime(per: GroundingBudget, attempts: u64) -> Result<GroundingBudget, Failure> {
    let invalid = || Failure::usage("int8_summary_document_job_verification_lifetime");
    let count = usize::try_from(attempts).map_err(|_| invalid())?;
    if count == 0 { return Err(invalid()); }
    Ok(GroundingBudget {
        max_fields: per.max_fields.checked_mul(count).ok_or_else(invalid)?,
        max_matches: per.max_matches.checked_mul(count).ok_or_else(invalid)?,
        max_scan_steps: per.max_scan_steps.checked_mul(attempts).ok_or_else(invalid)?,
    })
}
pub(in crate::candidate_cli) fn storage_failure(error: job_cli::Failure) -> Failure {
    Failure { exit: error.exit, code: error.code, cancellation: None }
}
fn product(value: u64, count: u64) -> Result<u64, Failure> {
    value.checked_mul(count).ok_or_else(|| Failure::usage("int8_summary_document_job_memory_arithmetic"))
}
fn sum(values: &[u64]) -> Result<u64, Failure> {
    values.iter().try_fold(0_u64, |total, value| total.checked_add(*value)
        .ok_or_else(|| Failure::usage("int8_summary_document_job_memory_arithmetic")))
}
fn report_job_failure(operation: &'static str, failure: Failure, diagnostics: &mut impl Write) -> ExitCode {
    let report = ErrorReport { protocol: "fnlp-candidate-int8-summary-document-job-v1", schema_version: 1,
        operation, status: "error", code: failure.code, exit_code: failure.exit,
        cancellation: failure.cancellation, durable_progress_may_exist: true,
        recovery: "authenticate stored job status or explicitly resume; do not assume rollback" };
    if publish(&report, job_cli::REPORT_BYTES, diagnostics).is_err() && failure.cancellation.is_none() {
        return ErrorCode::Generic.as_process_exit();
    }
    failure.exit.as_process_exit()
}
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, operation: &'static str, status: &'static str,
    code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    durable_progress_may_exist: bool, recovery: &'static str,
}

#[cfg(test)] mod tests;
