//! Explicit retained cited summaries and passage answers with complete review.
#![cfg_attr(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
use super::*;
use crate::{
    batch::{extract::ExtractionMaskBudget, source::quantized::semantic::{
        Int8SemanticSourceBatchLimits, Int8SemanticSourceBatchTask}},
    candidate_cli::{batch::IO_BUFFER_BYTES, jobs::{self as job_cli, RunMode},
        semantic::{InvocationEncodingArgs, jobs::StorageArgs}, stream::Failure},
    jobs::{JobLimits, population::PopulationReadLimits},
    tasks::{ir::TaskBudget, source_planning::SourcePlanningLimits},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

pub(crate) struct JobCommand {
    pub(in crate::candidate_cli) mode: RunMode,
    pub(in crate::candidate_cli) semantic: SourceSemanticCommand,
    pub(in crate::candidate_cli) storage: StorageArgs,
    encoding: InvocationEncodingArgs,
}

pub(in crate::candidate_cli) fn definitions() -> Vec<clap::Command> {
    [("summarize-semantic-job", "COMPLETE original {id,text} NDJSON; omit with --use-retained-input"),
        ("answer-semantic-job", "COMPLETE original {id,text:question,task_args:{passages:[{id,text}]}} NDJSON; omit with --use-retained-input")]
        .into_iter().zip(super::population_definitions()).map(|((name, input_help), command)| {
            let operation = |operation: &'static str, about: &'static str| {
                InvocationEncodingArgs::augment_args(StorageArgs::augment_args(command.clone()
                    .name(operation).about(about)
                    .long_about(concat!(
                        "Retain and resume cited summaries or passage answers followed by complete-source same-model review. One committed item contains the unchanged source result, original citations and every configured statement review; a failed stage commits no partial source result. ",
                        "Requires --store-results, an existing protected --job-dir, original --job-id and --key-file, immutable --limits, exact --semantic-options and any fixed --options. ",
                        "Summaries accept {id,text} and refuse every non-null task_args. Answers require text as question and task_args:{passages:[{id,text}]}; source options, budgets, review policy and execution authority cannot be supplied per record. Flush controls and duplicate IDs anywhere in the complete population reject. ",
                        "Supply the complete original NDJSON population on every invocation, or explicitly retain inputs at start and resume with --use-retained-input. Resume authenticates the original population, model, both compilers, source/review/encoding policy and lifetime limits before repair or native inference. Committed records are skipped. ",
                        "JobLimits.max_work alone authorizes lifetime native and generation-mask work. Every admitted attempt durably spends its full source-plus-review allowance before its first forward. Early EOS, empty summaries, answer abstentions, failed reviews, cancelled publication and resume never refund or multiply that allowance. ",
                        "The authenticated item byte cap bounds each complete NDJSON envelope and the complete decoded QA input: question, joined original passages and canonical passage manifest. All original evidence and each review prompt must fit context. ",
                        "Stdout contains metadata only; private complete results stay in the protected spool. --materialize publishes verified materialized.ndjson only after every item commits. Failure after acknowledgement does not imply rollback. ",
                        "Same-model review remains an experimental uncalibrated diagnostic, without independent proof, automatic acceptance, repair or promotion of structural citations into semantic support.")))
                    .mut_arg("store_results", |arg| arg.help("Required consent to retain private source results and complete correlated reviews"))
                    .mut_arg("options", |arg| arg.help("Fixed complete source-task options for every item; omitted uses the typed task default"))
                    .mut_arg("input", |arg| arg.help(input_help))
                    .mut_arg("max_input_bytes", |arg| arg.help("Outer record cap; immutable JobLimits item cap must fit and also bounds complete decoded QA input"))
                    .mut_arg("max_checkpoints", |arg| arg.help("Checkpoints for this invocation; durable native work, masks and attempts never renew"))
                    .after_help(job_cli::INPUT_RETENTION_HELP)
                    .after_long_help(concat!(
                        "--compute-threads and --prefill-rows compose on one persistent numerical team across every generation, review and pending item. Physical widths may change on authenticated resume without changing the recipe or replenishing lifetime work. ",
                        "safe-bpe-v1 keeps one --max-tokenizer-* allowance per complete attempt plus actual cumulative --max-total-tokenizer-* limits per invocation. Both declarations are authenticated and must match on resume; only the invocation tokenizer counter starts fresh. Failed preparation and dynamic review work stay charged within each invocation. Byte-fallback rejects tokenizer-only flags. ",
                        "Bounded semantic-options and lifetime-limits files are read under caller preparation first. Complete source/review/recipe/population/native/team/output memory is then admitted before key, source-options, population or model IO. ",
                        "Requires metadata-store and asupersync-runtime on Linux x86-64/AArch64. No automatic retry, key/directory creation, retrieval, chunking, selected rows, cohorts, sampling, thinking or tools.")))
            };
            let start = operation("start", "Create an explicitly retained INT8 source-result and complete-review population");
            let resume = operation("resume", "Authenticate the original source-review job and finish pending items")
                .arg(clap::Arg::new("discard_uncommitted_tail").long("discard-uncommitted-tail")
                    .action(clap::ArgAction::SetTrue)
                    .help("After authentication, explicitly discard uncommitted spool bytes/stages; otherwise refuse them"));
            clap::Command::new(name).about("Start or resume retained INT8 source tasks with complete correlated review")
                .subcommand_required(true).subcommand(start).subcommand(resume)
        }).collect()
}

#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct JobEnvelope {
    pub planning: SourcePlanningLimits,
    pub native: Int8SemanticSourceBatchLimits,
    pub transport: PopulationReadLimits,
    pub preparation_bytes: u64,
    pub io_bytes: u64,
    pub journal_bytes: u64,
    pub serialization_bytes: u64,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
}
impl JobCommand {
    pub(in crate::candidate_cli) fn from_matches(name: &str, matches: &clap::ArgMatches)
        -> Result<Self, clap::Error> {
        let source = match name {
            "summarize-semantic-job" => "summarize-semantic",
            "answer-semantic-job" => "answer-semantic",
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "source semantic job task refused")),
        };
        let (operation, matches) = matches.subcommand().ok_or_else(|| clap::Error::raw(
            clap::error::ErrorKind::MissingSubcommand, "source semantic job operation required"))?;
        let mode = match operation {
            "start" => RunMode::Start,
            "resume" => RunMode::Resume { discard_uncommitted: matches.get_flag("discard_uncommitted_tail") },
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "source semantic job operation refused")),
        };
        Ok(Self { mode, semantic: SourceSemanticCommand::from_matches(source, matches)?,
            storage: StorageArgs::from_arg_matches(matches)?,
            encoding: InvocationEncodingArgs::from_arg_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn validate(&self) -> Result<(CandidateArgs, Limits), Failure> {
        let s = &self.storage;
        s.input_retention.validate(self.mode, &self.semantic.args.input).map_err(storage_failure)?;
        let local = |path: &std::path::Path| !path.as_os_str().is_empty() && path.as_os_str() != "-"
            && !path.to_str().is_some_and(|text| text.contains("://"));
        if !matches!(self.semantic.kind, source::Kind::Summarize | source::Kind::Answer)
            || self.semantic.args.head.selected_rows.is_some()
            || !s.store_results || !local(&s.job_dir) || !local(&s.key_file) || !local(&s.limits_file)
            || !(1..=1024 * 1024).contains(&s.max_stream_mib)
            || !(1..=1_000_000_000).contains(&s.max_input_lines)
            || s.journal_memory_mib == 0 || s.serialization_memory_mib == 0 {
            return Err(Failure::usage("semantic_source_job_storage_options"));
        }
        self.encoding_work_limits()?;
        let (args, limits) = self.semantic.validate().map_err(corpus::population_failure)?;
        for mib in [s.journal_memory_mib, s.serialization_memory_mib] {
            if mib.checked_mul(MIB).is_none_or(|bytes| bytes > limits.memory_bytes) {
                return Err(Failure::usage("semantic_source_job_memory_options"));
            }
        }
        Ok((args, limits))
    }
    pub(in crate::candidate_cli) fn encoding_work_limits(&self) -> Result<Option<SafeBpeWorkLimits>, Failure> {
        self.encoding.limits(&self.semantic.encoding_policy().map_err(corpus::population_failure)?)
            .map_err(corpus::population_failure)
    }
    pub(in crate::candidate_cli) fn lifetime_limits(&self, args: &CandidateArgs, limits: Limits,
        options: &Int8SourceSemanticOptions, job: JobLimits) -> Result<JobEnvelope, Failure> {
        job.validate().map_err(|_| Failure::usage("semantic_source_job_limits"))?;
        self.semantic.admit_options(args, limits, options).map_err(corpus::population_failure)?;
        if job.max_input_bytes_per_item > self.semantic.args.host.max_input_bytes || job.max_id_bytes > 256
            || options.limits.max_output_bytes > job.max_result_bytes as u64 {
            return Err(Failure::usage("semantic_source_job_complete_item_ceiling"));
        }
        let native = Int8SemanticSourceBatchLimits { max_model_work: job.max_work.model,
            masks: ExtractionMaskBudget { per_mask: self.semantic.args.host.masks(),
                max_visits_per_item: self.semantic.args.host.max_mask_node_visits,
                max_visits_per_run: job.max_work.mask_node_visits } };
        native.validate_item(options.max_model_work)
            .map_err(|_| Failure::usage("semantic_source_job_lifetime_work"))?;
        let transport = PopulationReadLimits { max_stream_bytes: product(self.storage.max_stream_mib, MIB)?,
            max_lines: self.storage.max_input_lines };
        transport.validate().map_err(|_| Failure::usage("semantic_source_job_transport"))?;
        let mut planning = self.semantic.args.host.planning();
        // The raw envelope and decoded question/source/manifest each obey the
        // same immutable item cap. A short question cannot hide larger passages.
        planning.max_input_bytes = job.max_input_bytes_per_item;
        Ok(JobEnvelope { planning, native, transport, preparation_bytes: limits.preparation_bytes,
            io_bytes: product(IO_BUFFER_BYTES as u64, 2)?,
            journal_bytes: product(self.storage.journal_memory_mib, MIB)?,
            serialization_bytes: product(self.storage.serialization_memory_mib, MIB)?,
            encoding_work_limits: self.encoding_work_limits()? })
    }
    pub(in crate::candidate_cli) fn input_ceiling(&self, envelope: JobEnvelope,
        options: &Int8SourceSemanticOptions) -> SourceSemanticInputFacts {
        let answer = self.semantic.kind == source::Kind::Answer;
        SourceSemanticInputFacts {
            source_bytes: envelope.planning.max_input_bytes.min(options.limits.max_source_bytes),
            question_bytes: if answer { envelope.planning.max_input_bytes.min(options.limits.max_claim_bytes) } else { 0 },
            passage_count: if answer { envelope.planning.max_passages } else { 0 },
        }
    }
    pub(in crate::candidate_cli) fn load_task(&self, json: Option<&str>, budget: TaskBudget,
        planning: SourcePlanningLimits, options: &Int8SourceSemanticOptions)
        -> Result<Int8SemanticSourceBatchTask, CandidateError> {
        corpus::load_task(self.semantic.kind, json, budget, planning, options)
    }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static>(self, input: R,
        output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        let operation = self.mode.name(); let task = corpus::task_name(self.semantic.kind);
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { protocol: PROTOCOL, schema_version: 1, operation, task,
                    status: "error", code: failure.code, exit_code: failure.exit,
                    cancellation: failure.cancellation, durable_progress_may_exist: true,
                    recovery: "authenticate stored job status or explicitly resume; do not assume rollback" };
                if publish(&report, job_cli::REPORT_BYTES, diagnostics).is_err() {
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
        { runtime::source_semantic::jobs::execute(self, args, limits, input, output) }
        #[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"))))]
        { let _ = (self, args, limits, input, output); Err(Failure::usage("semantic_source_job_profile_unavailable")) }
    }
}
pub(in crate::candidate_cli) fn storage_failure(error: job_cli::Failure) -> Failure {
    Failure { exit: error.exit, code: error.code, cancellation: None }
}
fn product(value: u64, count: u64) -> Result<u64, Failure> {
    value.checked_mul(count).ok_or_else(|| Failure::usage("semantic_source_job_memory_arithmetic"))
}
pub(in crate::candidate_cli) const PROTOCOL: &str = "fnlp-candidate-int8-semantic-source-job-v1";
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, operation: &'static str, task: &'static str,
    status: &'static str, code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    durable_progress_may_exist: bool, recovery: &'static str,
}
#[cfg(test)] mod tests;
