//! Explicit private content retention and authenticated native inference resume.
//! No implicit key generation, directory creation, input retention or retry.
#![cfg_attr(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))]
use super::*;
use clap::Subcommand;
use crate::jobs::{InputRetentionLimits, JobId, JobLimits};
use crate::tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding};
use super::source::SourceHostArgs;
mod config;
pub(super) mod document;
pub(super) mod source_document;
pub(super) mod question_document;
pub(super) mod summary_document;
pub(super) mod scored;
pub(super) mod generation;
pub(super) use config::{Defaults, load_defaults, native_limits, parse_limits};
#[cfg(test)] pub(super) mod tests;

pub(super) const LIMIT_BYTES: usize = 16 * 1024;
pub(super) const DEFAULT_BYTES: usize = 1024 * 1024;
pub(super) const REPORT_BYTES: usize = 16 * 1024;
pub(in crate::candidate_cli) const INPUT_RETENTION_HELP: &str = "Input retention is separate consent: start with --spool-input --max-retained-input-mib N to save exact private envelopes in the protected job. Creation stages one envelope at a time under the job lock, validates the complete typed population, then authenticates and seals the spool before publishing its journal receipt or running inference. Interrupted creation may leave private uncommitted input bytes. Resume with --use-retained-input --max-retained-input-mib N and omit the population positional argument; the original population file/stdin is not opened. The explicit disk cap includes framing and does not enlarge logical population limits or lifetime work. Original model, task, limits and key are still required. Retained replay authenticates the complete typed population and fresh recipe under one exclusive lock before repair or inference, then reads pending records through one reusable buffer. Creation and replay admission include strict parser workspace and the bounded keyed item index; large per-record ceilings can still require substantial memory. Missing/corrupt/uncommitted input bytes never fall back to an external source. Omit both flags to keep supplying the complete original population on every invocation.";

#[derive(Args)]
pub(crate) struct JobCommand {
    #[command(subcommand)] operation: Operation,
}
#[derive(Subcommand)]
enum Operation {
    /// Start a NEW retained-result job in an existing protected directory.
    Start(JobArgs),
    /// Authenticate the original inputs/configuration and run only pending items.
    Resume(ResumeArgs),
}
#[derive(Args)]
struct ResumeArgs {
    #[command(flatten)] common: JobArgs,
    /// Explicitly truncate uncommitted spool bytes and discard reserved output
    /// stages ONLY after the original contract and committed frames authenticate.
    /// Without this flag, uncommitted tails/stages are reported without repair.
    #[arg(long)] discard_uncommitted_tail: bool,
}
#[derive(Args)]
pub(super) struct JobArgs {
    /// COMPLETE original NDJSON population; omit only with --use-retained-input.
    /// '-' reads stdin. Saving inputs requires --spool-input and a byte ceiling.
    #[arg(default_value = "-")] pub input: PathBuf,
    #[arg(long, value_parser = ["ner", "keyphrases", "summarize", "answer", "extract"])]
    pub task: String,
    #[command(flatten)] pub host: SourceHostArgs,
    #[command(flatten)] pub prefill: source::prefill::SourcePrefillArgs,
    #[arg(skip)] pub compute: compute::Args,
    #[arg(skip)] pub encoding: input_encoding::InputEncodingArgs,
    #[command(flatten)] pub encoding_work: EncodingWorkArgs,
    /// Required consent: retain private native results in the owner-only spool.
    #[arg(long)] pub store_results: bool,
    #[command(flatten)] pub input_retention: InputRetentionArgs,
    /// Existing owner-only directory; never created or silently adopted.
    #[arg(long)] pub job_dir: PathBuf,
    /// Expected random 128-bit job ID, as exactly 32 lowercase hex characters.
    #[arg(long, value_parser = parse_job_id)] pub job_id: JobId,
    /// Protected regular file with exactly 32 raw secret bytes, NOT a hex key.
    #[arg(long)] pub key_file: PathBuf,
    /// Exact original JobLimits JSON, including lifetime work and retry ceilings.
    #[arg(long = "limits")] pub limits_file: PathBuf,
    /// Complete SourceBatchArgs or ExtractionBatchArgs defaults; no hidden input.
    #[arg(long, conflicts_with = "schema")] pub defaults: Option<PathBuf>,
    /// Shared exact local schema for --task extract only; alternatively use task_args.
    #[arg(long, conflicts_with = "defaults")] pub schema: Option<PathBuf>,
    /// Extract only: immutable whole-document chunk/reduction/verification JSON.
    /// Requires one shared schema; each journal result contains all chunk values.
    #[arg(long, requires = "schema", conflicts_with = "defaults")]
    pub document_config: Option<PathBuf>,
    /// Explicit whole-document object semantics and immutable reducer bounds.
    #[command(flatten)]
    pub reconciliation: super::batch::document::ReconciliationArgs,
    /// NER/keyphrases/summarize only: immutable whole-document map settings.
    /// Uses fixed task defaults; records cannot replace options or budgets.
    #[arg(long, conflicts_with_all = ["document_config", "schema", "source_membership"])]
    pub source_document_config: Option<PathBuf>,
    #[arg(long, requires = "schema")] pub source_membership: bool,
    /// Publish verified materialized.ndjson after ALL items commit; never replace.
    #[arg(long)] pub materialize: bool,
    /// Per-invocation transport cap; immutable item/snapshot limits are additional.
    #[arg(long, default_value_t = 64)] pub max_stream_mib: u64,
    /// Includes blank lines; flush commands are NOT accepted in durable populations.
    #[arg(long, default_value_t = 100_000)] pub max_input_lines: u64,
    /// Explicit modeled database RAM, separate from the database file-size limit.
    #[arg(long, default_value_t = 64)] pub journal_memory_mib: u64,
    #[arg(long, default_value_t = 16)] pub serialization_memory_mib: u64,
}

/// One immutable tokenizer allowance spans every record and failed preparation
/// in this invocation; native/mask work remains a separate durable lifetime.
#[derive(Args, Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct EncodingWorkArgs {
    /// Total untrusted input bytes encoded per invocation; safe-bpe-v1 only, default 67108864.
    #[arg(long)] max_total_tokenizer_input_bytes: Option<u64>,
    /// Total untrusted tokens produced per invocation; safe-bpe-v1 only, default 4194304.
    #[arg(long)] max_total_tokenizer_output_tokens: Option<u64>,
    /// Total BPE pair checks per invocation; safe-bpe-v1 only, default 268435456.
    #[arg(long)] max_total_tokenizer_pair_checks: Option<u64>,
    /// Total examined BPE pair bytes per invocation; safe-bpe-v1 only, default 4294967296.
    #[arg(long)] max_total_tokenizer_pair_bytes: Option<u64>,
}
impl EncodingWorkArgs {
    pub(super) fn limits(self, encoding: &input_encoding::InputEncodingArgs)
        -> Result<Option<SafeBpeWorkLimits>, Failure> {
        self.for_compact_encoding(!encoding.is_default())
    }

    pub(super) fn for_document(self, encoding: &UntrustedEncoding)
        -> Result<Option<SafeBpeWorkLimits>, Failure> {
        encoding.validate().map_err(|_| Failure::usage("job_input_encoding"))?;
        self.for_compact_encoding(matches!(encoding, UntrustedEncoding::SafeBpeV1(_)))
    }

    fn for_compact_encoding(self, compact: bool)
        -> Result<Option<SafeBpeWorkLimits>, Failure> {
        if !compact {
            return if self == Self::default() { Ok(None) }
                else { Err(Failure::usage("job_input_encoding")) };
        }
        let limits = SafeBpeWorkLimits {
            max_input_bytes: self.max_total_tokenizer_input_bytes.unwrap_or(64 * MIB),
            max_output_tokens: self.max_total_tokenizer_output_tokens.unwrap_or(4 * MIB),
            max_pair_checks: self.max_total_tokenizer_pair_checks.unwrap_or(256 * MIB),
            max_pair_bytes: self.max_total_tokenizer_pair_bytes.unwrap_or(4096 * MIB),
        };
        limits.validate().map_err(|_| Failure::usage("job_tokenizer_work"))?;
        Ok(Some(limits))
    }
}
#[derive(Clone, Copy)]
pub(super) enum RunMode { Start, Resume { discard_uncommitted: bool } }
impl RunMode {
    pub(super) fn name(self) -> &'static str { match self { Self::Start => "start", Self::Resume { .. } => "resume" } }
}

/// Input retention is independent consent from result retention. The byte cap
/// covers the framed on-disk population. Retained creation and replay admit one
/// original envelope at a time while keeping the full immutable descriptor inventory.
#[derive(Args, Clone, Copy, Debug, Default)]
pub(in crate::candidate_cli) struct InputRetentionArgs {
    /// Start only: stream exact private envelopes into the protected job, then
    /// authenticate the complete population before inference.
    #[arg(long, conflicts_with = "use_retained_input", requires = "max_retained_input_mib")]
    pub spool_input: bool,
    /// Resume only: restore authenticated retained inputs; do not read a population file or stdin.
    #[arg(long, conflicts_with_all = ["spool_input", "input"], requires = "max_retained_input_mib")]
    pub use_retained_input: bool,
    /// Explicit byte ceiling in MiB for the retained input spool, including framing.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_retained_input_mib: Option<u64>,
}
impl InputRetentionArgs {
    /// Derive the physical input owner only after validating explicit consent
    /// and the spool byte cap. Retained creation and replay keep record-sized
    /// raw input storage; the complete immutable descriptor index remains.
    pub(in crate::candidate_cli) fn input_memory(self) -> Result<crate::jobs::JobInputMemory, Failure> {
        self.limits()?;
        Ok(if self.spool_input || self.use_retained_input { crate::jobs::JobInputMemory::RetainedRecord }
            else { crate::jobs::JobInputMemory::CompletePopulation })
    }

    pub(in crate::candidate_cli) fn buffer_bytes(self, job: JobLimits) -> Result<u64, Failure> {
        self.input_memory()?.buffer_bytes(job).map_err(|_| Failure::usage("job_memory_arithmetic"))
    }

    pub(in crate::candidate_cli) fn requested(self) -> bool {
        self.spool_input || self.use_retained_input || self.max_retained_input_mib.is_some()
    }

    pub(in crate::candidate_cli) fn limits(self) -> Result<Option<InputRetentionLimits>, Failure> {
        if self.spool_input && self.use_retained_input
            || self.max_retained_input_mib.is_some() != (self.spool_input || self.use_retained_input) {
            return Err(Failure::usage("job_input_retention_options"));
        }
        self.max_retained_input_mib.map(|mib| {
            let max_spool_bytes = mib.checked_mul(MIB).filter(|&bytes| bytes > 0)
                .ok_or_else(|| Failure::usage("job_input_retention_options"))?;
            let limits = InputRetentionLimits { max_spool_bytes };
            limits.validate().map_err(|_| Failure::usage("job_input_retention_options"))?;
            Ok(limits)
        }).transpose()
    }

    pub(in crate::candidate_cli) fn validate(self, mode: RunMode, input: &std::path::Path)
        -> Result<(), Failure> {
        self.limits()?;
        if matches!(mode, RunMode::Start) && self.use_retained_input
            || matches!(mode, RunMode::Resume { .. }) && self.spool_input
            || self.use_retained_input && input.as_os_str() != "-" {
            return Err(Failure::usage("job_input_retention_options"));
        }
        Ok(())
    }
}

/// Selecting retained replay never opens the supplied population path or reads
/// the inherited input stream. The host restores under its exclusive job lock;
/// this empty reader cannot become a fallback source if authentication fails.
pub(in crate::candidate_cli) fn population_reader<R: Read + Send + 'static>(mode: RunMode,
    retention: InputRetentionArgs, path: &std::path::Path, input: R, buffer_bytes: usize)
    -> Result<Box<dyn io::BufRead + Send>, Failure> {
    retention.validate(mode, path)?;
    if retention.use_retained_input { return Ok(Box::new(io::empty())); }
    if path.as_os_str() == "-" {
        Ok(Box::new(io::BufReader::with_capacity(buffer_bytes, input)))
    } else {
        Ok(Box::new(io::BufReader::with_capacity(buffer_bytes,
            crate::local_io::open_document(path).map_err(|_| CandidateError::Input)?)))
    }
}

pub(super) fn definition() -> clap::Command {
    JobCommand::augment_args(clap::Command::new("job")
        .about("Start or resume explicitly retained, non-certified native corpus jobs")
        .long_about("Requires metadata-store plus asupersync-runtime on Linux x86-64/AArch64. Store private results only with --store-results, a protected existing directory, original key, random job ID and immutable limits. Resume authenticates the complete original input and unchanged task/model recipe, with an explicit retained-input source available. Stdout contains metadata only; errors may follow durable progress. No automatic retry, directory/key creation or release activation. Add --task extract --schema FILE --document-config FILE to retain and resume complete documents larger than one context. The default journal result contains independent exact-schema chunk values. Add --reconcile-object to extract partial root objects, combine complementary properties and independently validate one final object against the ORIGINAL schema. Equal values retain every origin; conflicts or missing required fields fail the complete attempt without a partial committed result. Nested values remain atomic. Document settings, exact schema, reconciliation mode and every --max-object-* bound are authenticated and must remain unchanged on resume. Compact input, prompt prefill and persistent workers compose with either document mode. For --task ner, keyphrases or summarize, use --source-document-config FILE instead: fixed task options, complete source-aligned chunk maps and one durable result per original document, without global reranking or summary synthesis.")
        .after_help(INPUT_RETENTION_HELP))
        .mut_subcommand("start", |command| compute::definition(encoding_definition(command)))
        .mut_subcommand("resume", |command| compute::definition(encoding_definition(command)))
}
fn encoding_definition(command: clap::Command) -> clap::Command {
    let command = command.mut_arg("prefill_rows", |arg| arg.help(
        "Process up to 1..=64 prompt tokens per group. With --compute-threads, one team serves every pending record and document chunk. Either width can change on resume."));
    input_encoding::definition(command).after_long_help("Explicit --input-encoding safe-bpe-v1 supports single-context extract, ner, keyphrases, summarize and answer jobs, complete schema-extraction documents selected by --document-config, and complete NER/keyphrase/cited-summary documents selected by --source-document-config, including exact reducers. Schema and source share each extraction record's allowance; QA question, passage IDs and all evidence share each answer record's allowance. Complete-document jobs count actual compact tokens, including accepted/discarded partition probes and chunk compilation. One additional --max-total-tokenizer-* invocation ledger spans all records, repeated schemas and failed/cancelled preparation without resetting at native handoff or reconstruction. Every per-call and total cap is authenticated: repeat it on resume. A resumed invocation receives that same declared bounded tokenizer allowance while persisted native/mask work and attempts stay spent. Encoder workspace is admitted before private IO and remains charged through physical completion. Compact input changes prompt tokens, preserves original bytes/control containment and makes no tokenizer-parity, identical-output, quality or speed claim. Byte-fallback remains the default and adds no encoding metadata.")
}
impl JobArgs {
    pub(super) fn validate(&self) -> Result<(CandidateArgs, Limits), Failure> {
        self.input_retention.limits()?;
        let local = |p: &std::path::Path| !p.as_os_str().is_empty() && p.as_os_str() != "-";
        if !self.store_results || !local(&self.job_dir) || !local(&self.key_file) || !local(&self.limits_file)
            || self.defaults.as_ref().is_some_and(|p| !local(p)) || self.schema.as_ref().is_some_and(|p| !local(p))
            || self.document_config.as_ref().is_some_and(|p| !local(p))
            || self.document_config.is_some() && (self.task != "extract" || self.schema.is_none() || self.defaults.is_some())
            || self.defaults.is_some() && self.schema.is_some() || self.source_membership && self.schema.is_none()
            || self.task != "extract" && (self.schema.is_some() || self.source_membership)
            || !(1..=1024 * 1024).contains(&self.max_stream_mib)
            || !(1..=1_000_000_000).contains(&self.max_input_lines)
            || self.journal_memory_mib == 0 || self.serialization_memory_mib == 0 {
            return Err(Failure::usage("explicit_storage_or_job_options"));
        }
        document::validate_mode(self)?;
        self.task_kind()?;
        source_document::validate_mode(self)?;
        self.encoding_work_limits()?;
        let prefill = self.prefill.limits()?;
        let (mut common, mut limits) = self.host.common_with_encoding(self.input.clone(), &self.encoding)
            .map_err(Failure::from)?;
        limits.compute = self.compute.admit_prefill(prefill)?;
        common.compute = self.compute;
        compute::check_source_memory(&common, limits, self.host.max_result_bytes, prefill)?;
        let policy = self.encoding_policy(limits)?;
        if self.task == "extract" && !self.encoding.is_default() {
            super::extract::validate_preparation(&self.host, &policy, limits)?;
        }
        let workspace = self.encoding_workspace_bytes(limits)?;
        if matches!(policy, UntrustedEncoding::SafeBpeV1(_)) && self.task != "extract" {
            let floor = (256 * MIB).checked_add(self.host.max_input_bytes as u64 * 32)
                .and_then(|n| n.checked_add(self.host.max_result_bytes as u64 * 16))
                .and_then(|n| n.checked_add(workspace)).ok_or_else(|| Failure::usage("job_memory_arithmetic"))?;
            if limits.preparation_bytes < floor { return Err(Failure::usage("job_encoder_memory")); }
        }
        for mib in [self.journal_memory_mib, self.serialization_memory_mib] {
            if mib.checked_mul(MIB).is_none_or(|bytes| bytes > limits.memory_bytes) {
                return Err(Failure::usage("job_memory_options"));
            }
        }
        Ok((common, limits))
    }
    pub(super) fn encoding_policy(&self, limits: Limits) -> Result<UntrustedEncoding, Failure> {
        if self.task == "extract" {
            if self.document_config.is_some() {
                super::extract::document_encoding_policy(&self.host, &self.encoding).map_err(Failure::from)
            } else {
                super::extract::encoding_policy(&self.host, &self.encoding, limits).map_err(Failure::from)
            }
        } else if self.source_document_config.is_some() {
            // A rejected partition candidate can exceed native token capacity.
            // Admit its complete bounded encoding so the lossless partitioner
            // can shrink it; actual chunk prompts still obey the native limit.
            self.encoding.policy(self.host.max_input_bytes, self.host.max_input_bytes).map_err(Failure::from)
        } else {
            self.encoding.policy(self.host.max_input_bytes, limits.max_prompt_tokens).map_err(Failure::from)
        }
    }
    pub(super) fn encoding_work_limits(&self) -> Result<Option<SafeBpeWorkLimits>, Failure> {
        self.encoding_work.limits(&self.encoding)
    }
    pub(super) fn encoding_workspace_bytes(&self, limits: Limits) -> Result<u64, Failure> {
        let total = self.encoding_work_limits()?;
        match (self.encoding_policy(limits)?, total) {
            (UntrustedEncoding::ByteFallback, None) => Ok(0),
            (UntrustedEncoding::SafeBpeV1(call), Some(_)) => {
                let bytes = call.requirements().map_err(|_| Failure::usage("job_input_encoding"))?.workspace_bytes;
                bytes.checked_add(if self.task == "extract" && self.document_config.is_none() { 0 } else { 1024 })
                    .ok_or_else(|| Failure::usage("job_memory_arithmetic"))
            }
            _ => Err(Failure::usage("job_input_encoding")),
        }
    }
    pub(super) fn task_kind(&self) -> Result<crate::tasks::BuiltInTask, Failure> {
        use crate::tasks::BuiltInTask;
        match self.task.as_str() {
            "ner" => Ok(BuiltInTask::Ner), "keyphrases" => Ok(BuiltInTask::Keyphrases),
            "summarize" => Ok(BuiltInTask::Summarize), "answer" => Ok(BuiltInTask::Answer),
            "extract" => Ok(BuiltInTask::Extract), _ => Err(Failure::usage("job_task")),
        }
    }
}
impl JobCommand {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut command = Self::from_arg_matches(matches)?;
        let (_, operation) = matches.subcommand().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "job operation required"))?;
        let args = match &mut command.operation {
            Operation::Start(args) => args,
            Operation::Resume(args) => &mut args.common,
        };
        args.encoding = input_encoding::InputEncodingArgs::from_matches(operation)?;
        args.compute = compute::Args::from_matches(operation)?;
        Ok(command)
    }
    fn mode(&self) -> RunMode {
        match &self.operation { Operation::Start(_) => RunMode::Start,
            Operation::Resume(r) => RunMode::Resume { discard_uncommitted: r.discard_uncommitted_tail } }
    }
    fn into_parts(self) -> (RunMode, JobArgs) {
        match self.operation { Operation::Start(args) => (RunMode::Start, args),
            Operation::Resume(r) => (RunMode::Resume { discard_uncommitted: r.discard_uncommitted_tail }, r.common) }
    }
    pub(super) fn run_owned<R: Read + Send + 'static>(self, input: R,
        output: &mut impl Write, diagnostics: &mut impl Write) -> ExitCode {
        let operation = self.mode().name();
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let error = ErrorReport { schema_version: 1, operation, status: "error", code: failure.code,
                    exit_code: failure.exit, durable_progress_may_exist: true,
                    recovery: "authenticate stored job status or explicitly resume; do not assume rollback" };
                if publish(&error, REPORT_BYTES, diagnostics).is_err() { return ErrorCode::Generic.as_process_exit(); }
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute_owned<R: Read + Send + 'static>(self, input: R, output: &mut impl Write) -> Result<(), Failure> {
        let (mode, args) = self.into_parts();
        args.input_retention.validate(mode, &args.input)?;
        let (common, limits) = args.validate()?;
        #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")))]
        { runtime::owned_jobs::execute(mode, args, common, limits, input, output) }
        #[cfg(not(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            let _ = (mode, args, common, limits, input, output);
            // BEFORE reading key/config/input or creating any process runtime.
            Err(Failure { exit: ErrorCode::Usage, code: "owned_job_profile_unavailable" })
        }
    }
}
pub(super) fn parse_job_id(text: &str) -> Result<JobId, String> {
    if text.len() != 32 || !text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err("expected 32 lowercase hexadecimal characters".to_owned());
    }
    let digit = |b: u8| if b <= b'9' { b - b'0' } else { b - b'a' + 10 };
    let mut bytes = [0_u8; 16];
    for (out, pair) in bytes.iter_mut().zip(text.as_bytes().chunks_exact(2)) { *out = (digit(pair[0]) << 4) | digit(pair[1]); }
    Ok(JobId(bytes))
}
pub(super) fn job_id_hex(id: JobId) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(32);
    for b in id.0 { text.push(HEX[(b >> 4) as usize] as char); text.push(HEX[(b & 15) as usize] as char); }
    text
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Failure { pub exit: ErrorCode, pub code: &'static str }
impl Failure {
    pub(super) fn usage(code: &'static str) -> Self { Self { exit: ErrorCode::Usage, code } }
}
impl From<CandidateError> for Failure {
    fn from(error: CandidateError) -> Self {
        if let CandidateError::Classified { cancellation, .. } = error {
            return Self { exit: error.code(), code: cancellation.map_or("job_candidate_refused",
                |cause| CandidateError::boundary_kind(cause).as_str()) };
        }
        let (exit, code) = match error {
            CandidateError::Arguments => (ErrorCode::Usage, "invalid_job_options"),
            CandidateError::Input => (ErrorCode::InputDecodeOrParse, "job_configuration_input"),
            CandidateError::Planning => (ErrorCode::Usage, "job_configuration_refused"),
            CandidateError::Memory | CandidateError::Runtime => (ErrorCode::AdmissionOrResourceLimit, "process_admission"),
            CandidateError::Timeout => (ErrorCode::BudgetOrTimeout, "invocation_deadline"),
            CandidateError::Identity => (ErrorCode::ArtifactIntegrityOrFormatOrVersion, "model_identity"),
            CandidateError::Model => (ErrorCode::Generic, "model_loading"),
            CandidateError::Output => (ErrorCode::Generic, "report_delivery"),
            _ => (ErrorCode::Generic, "job_setup_failed"),
        };
        Self { exit, code }
    }
}
#[derive(Serialize)]
struct ErrorReport {
    schema_version: u32, operation: &'static str, status: &'static str, code: &'static str,
    exit_code: ErrorCode, durable_progress_may_exist: bool, recovery: &'static str,
}
