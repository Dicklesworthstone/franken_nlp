use std::{
    ffi::OsString,
    fs,
    io::{self, BufRead, IsTerminal, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use sha2::{Digest, Sha256};

use crate::{
    artifact::converter::{
        CONVERSION_ARTIFACT_FORMAT, CONVERSION_RECEIPT_SCHEMA, ConversionReceipt, ConvertArch,
        ConvertRequest, ConverterError, DEFAULT_PANEL_BYTES, GENERIC_PACKING_V1,
        GenericPayloadPlan, PINNED_REVISION, PINNED_SOURCE_MANIFEST_SHA256, PORTABLE_QUANT_V1,
        PreparedConversionInput, prepare_convert_request_with_checkpoint, stream_routed_bf16_panels,
    },
    artifact::format::{
        ArchTarget, CanonicalDtype, FnlpqStreamingInput, FnlpqWriteError,
        LogicalTensorStreamingHasher, PackingSetInput, SectionKind, SectionRange, StreamedFnlpq,
        StreamingSection, StreamingSectionHasher, TensorInput, digest_domain, framed_sha256,
        logical_model_sha256, validate_authority_identifier, write_streaming,
    },
    artifact::fs_tx::open_ratified_model_root,
    artifact::package::{PackageRequest, package_model, verify_model_package},
    artifact::packing::{NativePackingTarget, TILE_TABLE_VERSION_V1},
    artifact::pull::{
        LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES, LocalReconstructOptions, LocalReconstructRequest,
        PullError, reconstruct_local_release_with_options, resume_local_release_from_staged_parts,
        verify_local_release_cache,
    },
    artifact::quantize::{GenericPanelBytes, encode_generic_panel},
    artifact::reader::FnlpqRangeReader,
    artifact::safetensors::{RowPanel, TensorCensusEntry},
    error::ErrorCode,
    grammar::{CompileLimits, CompiledSchema, SchemaError, compile_json_schema},
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
    orchestrator::{AdmissionRequest, KvCacheQuantization, ResidencyAccounting,
        ResourceHostConfig, RuntimePreset, LeakResponsePolicy},
    robot::{self, RobotCommand, RobotConvertStageEvent},
    NlpEngine,
};
#[cfg(feature = "asupersync-runtime")]
use crate::{
    artifact::pull::http::{ManifestSource, NetworkPartsOptions, NetworkPartsRequest, NetworkPullError},
    artifact::pull::http::direct::{NetworkArtifactMode, NetworkArtifactRequest},
    hosted::{HostedError, HostedNetworkPullError, NetworkPullHostOptions},
};
use clap::{CommandFactory, Parser, Subcommand};

const GENERIC_PAYLOAD_SECTION: &str = "generic-payload";
const GENERIC_SCALES_SECTION: &str = "generic-scales";
const GENERIC_ROW_SUMS_SECTION: &str = "generic-row-sums";
const TOKENIZER_MODEL_SECTION: &str = "tokenizer-model";
const MODEL_CONFIG_SECTION: &str = "model-config";
const TOKENIZER_CONFIG_SECTION: &str = "tokenizer-config";
const CHAT_TEMPLATE_SECTION: &str = "chat-template";
const LICENSE_BUNDLE_SECTION: &str = "license-bundle";
const EMISSION_PROGRESS_TENSOR_INTERVAL: usize = 16;

const EMBEDDED_LICENSE_FILES: [&[u8]; 3] = [
    include_bytes!("../docs/truth-pack/license/APACHE-2.0.txt"),
    include_bytes!("../docs/truth-pack/license/ATTRIBUTION.txt"),
    include_bytes!("../docs/truth-pack/license/MODIFICATION_NOTICE_TEMPLATE.txt"),
];

#[derive(Parser)]
#[command(name = "fnlp", about = "Local Nanbeige4.2-3B NLP toolbox")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Agent-facing, versioned NDJSON interface.
    Robot {
        #[command(subcommand)]
        command: RobotSubcommand,
    },
    /// Compile and inspect the bounded v1 JSON-Schema subset without a model.
    Schema {
        #[command(subcommand)]
        command: SchemaSubcommand,
    },
    /// Construct or verify an immutable maintainer model-release package.
    Release {
        #[command(subcommand)]
        command: ReleaseSubcommand,
    },
    /// Prepare a bounded, canonical Generic conversion from the pinned source closure.
    Convert(ConvertCommand),
    /// Inspect or derive local representations of an installed Generic model.
    Models {
        #[command(subcommand)]
        command: ModelsSubcommand,
    },
}

#[derive(clap::Args)]
struct ConvertCommand {
    /// Directory containing the pinned ten-file source closure.
    #[arg(long)]
    source: PathBuf,
    /// Authenticated source-closure manifest.
    #[arg(long)]
    source_manifest: PathBuf,
    /// Versioned conversion recipe identity.
    #[arg(long)]
    recipe: String,
    /// Canonical artifact target; only `generic` is admitted.
    #[arg(long)]
    arch: String,
    /// Final canonical `.fnlpq` destination. Reruns verify the complete canonical
    /// conversion before completing or reusing its exact receipt; never overwrites.
    #[arg(short = 'o', long)]
    output: PathBuf,
    /// Exact lowercase Git commit that built this converter binary, retained
    /// in the adjacent canonical conversion receipt.
    #[arg(long)]
    converter_commit: String,
    /// Bypass the interactive TTY y/N confirmation after source preflight.
    ///
    /// Robot and non-TTY invocations never prompt; their noninteractive policy
    /// is recorded in the conversion stage transcript.
    #[arg(long)]
    yes: bool,
    /// Reject all otherwise-unrelated source-directory entries.
    #[arg(long)]
    strict_source_dir: bool,
    /// Reserve stdout for versioned robot events once conversion execution lands.
    #[arg(long)]
    robot: bool,
    /// One cooperative deadline for source verification, conversion, reload,
    /// recovery and receipt publication. No phase or retry renews it.
    /// Blocking filesystem IO and an interactive confirmation are not preempted.
    #[arg(long, default_value_t = 3600, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
}

#[derive(Subcommand)]
enum ModelsSubcommand {
    /// Verify a complete local Generic release artifact against an independently pinned manifest.
    Verify(ModelsVerifyCommand),
    /// Reuse a fully verified local artifact, or acquire and reconstruct it; does not activate.
    Acquire(ModelsAcquireCommand),
    /// Acquire verified immutable release parts over pinned HTTPS; does not activate.
    DownloadParts(ModelsDownloadPartsCommand),
    /// Reconstruct a verified Generic artifact from explicit local release parts.
    Reconstruct(ModelsReconstructCommand),
    /// Derive or verify one target-specific file from an immutable Generic root.
    Derive(ModelsDeriveCommand),
}

#[derive(clap::Args)]
struct ModelsVerifyCommand {
    /// Rehash every artifact byte and authenticate the container and manifest-bound identities.
    #[arg(long, required = true, action = clap::ArgAction::SetTrue)]
    full: bool,
    /// Existing Generic .fnlpq in a caller-controlled directory, stable throughout verification.
    #[arg(long)]
    model: PathBuf,
    /// Canonical release manifest for this artifact.
    #[arg(long)]
    manifest: PathBuf,
    /// Independently trusted standard SHA-256 of the exact release manifest bytes.
    #[arg(long)]
    manifest_sha256: String,
    /// Modeled local verification workspace ceiling in MiB.
    #[arg(long, default_value_t = 128)]
    memory_mib: u64,
    /// Cooperative deadline for the whole scan, including the manifest and container checks.
    #[arg(long, default_value_t = 3600, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
    /// Emit one canonical JSON verification receipt.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ModelsDownloadPartsCommand {
    /// Canonical release manifest: explicit local file or absolute HTTPS URL.
    #[arg(long, value_name = "PATH_OR_HTTPS_URL")]
    manifest: PathBuf,
    /// Independently trusted standard SHA-256 of the exact manifest bytes.
    #[arg(long, visible_alias = "expected-sha256", value_parser = parse_network_manifest_pin)]
    manifest_sha256: String,
    /// Existing caller-controlled directory for final .partNN and .partial files.
    #[arg(long)]
    parts_dir: PathBuf,
    /// Disable reuse of an existing .partial staging file.
    #[arg(long)]
    no_resume: bool,
    /// Maximum newly received manifest and artifact body bytes across this invocation.
    #[arg(long)]
    max_download_bytes: Option<u64>,
    /// Process memory-ledger ceiling in MiB.
    #[arg(long)]
    memory_mib: u64,
    /// Modeled HTTP/TLS/DNS/body bookkeeping reserve in MiB.
    #[arg(long, default_value_t = 16)]
    network_reserve_mib: u64,
    /// Total seconds per mirror attempt, including redirects, headers and body.
    #[arg(long, default_value_t = 300)]
    request_timeout_seconds: u64,
    /// One cooperative deadline for the complete invocation, including cache
    /// verification and every mirror/range. Blocking filesystem IO is not preempted.
    #[arg(long, default_value_t = 3600, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
    /// Maximum explicit absolute-HTTPS redirect hops per mirror.
    #[arg(long, default_value_t = 5)]
    max_redirects: u32,
    /// Additional transient retries per artifact part across all windows and
    /// mirrors. Zero disables retries; byte and invocation limits stay fixed.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(0..=16))]
    max_transient_retries: u32,
}

#[derive(clap::Args)]
struct ModelsAcquireCommand {
    /// Canonical release manifest: explicit local file or absolute HTTPS URL.
    #[arg(long, value_name = "PATH_OR_HTTPS_URL")]
    manifest: PathBuf,
    /// Independently trusted standard SHA-256 of the exact manifest bytes.
    #[arg(long, visible_alias = "expected-sha256", value_parser = parse_network_manifest_pin)]
    manifest_sha256: String,
    /// Stream directly into staging without storing a separate copy of every part.
    #[arg(long)]
    direct: bool,
    /// Existing caller-controlled parts workspace; required without --direct.
    #[arg(long, required_unless_present = "direct", conflicts_with = "direct")]
    parts_dir: Option<PathBuf>,
    /// Staging Generic .fnlpq path, in the same directory as --output.
    #[arg(long)]
    staging_output: PathBuf,
    /// Final Generic .fnlpq pathname; a fully verified existing file is reused.
    #[arg(long)]
    output: PathBuf,
    /// Disable reuse of both HTTP partials and an existing reconstruction staging file.
    #[arg(long)]
    no_resume: bool,
    /// Maximum newly received manifest and artifact body bytes across this invocation.
    #[arg(long)]
    max_download_bytes: Option<u64>,
    /// Maximum new bytes copied from verified parts; unavailable with --direct.
    #[arg(long, conflicts_with = "direct")]
    max_copy_bytes: Option<u64>,
    /// Process memory-ledger ceiling in MiB; local verification reserves 128 MiB.
    /// Network work also needs the separate --network-reserve-mib allowance.
    #[arg(long)]
    memory_mib: u64,
    /// Modeled HTTP/TLS/DNS/body bookkeeping reserve in MiB.
    #[arg(long, default_value_t = 16)]
    network_reserve_mib: u64,
    /// Total seconds per mirror attempt, including redirects, headers and body.
    #[arg(long, default_value_t = 300)]
    request_timeout_seconds: u64,
    /// One cooperative deadline for verification, download and reconstruction.
    /// Mirrors and new ranges never renew it; blocking filesystem IO is not preempted.
    #[arg(long, default_value_t = 3600, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
    /// Maximum explicit absolute-HTTPS redirect hops per mirror.
    #[arg(long, default_value_t = 5)]
    max_redirects: u32,
    /// Additional transient retries per artifact part across all windows and
    /// mirrors. Zero disables retries; byte and invocation limits stay fixed.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(0..=16))]
    max_transient_retries: u32,
}

#[derive(clap::Args)]
struct ModelsReconstructCommand {
    /// Canonical release manifest acquired through the release channel.
    #[arg(long)]
    manifest: PathBuf,
    /// Independently trusted standard SHA-256 of the exact manifest file bytes.
    #[arg(long)]
    manifest_sha256: String,
    /// Directory containing the exact immutable .partNN members.
    #[arg(long)]
    parts_dir: PathBuf,
    /// Staging pathname in the same directory as --output; new unless --resume.
    #[arg(long)]
    staging_output: PathBuf,
    /// New final Generic .fnlpq pathname; existing files are never replaced.
    #[arg(long)]
    output: PathBuf,
    /// Re-verify and resume an existing staging file without truncating it.
    #[arg(long)]
    resume: bool,
    /// Verify complete retained parts from staging, even when their source files are offline.
    #[arg(long, requires = "resume")]
    verify_staged_parts: bool,
    /// Maximum new bytes to copy in this invocation; a stopped run retains staging.
    #[arg(long)]
    max_copy_bytes: Option<u64>,
}

#[derive(clap::Args)]
struct ModelsDeriveCommand {
    /// Immutable Generic `.fnlpq` reconstruction root.
    #[arg(long)]
    generic: PathBuf,
    /// Closed native packing target.
    #[arg(long)]
    arch: String,
    /// Explicit candidate file in a private 0700 directory. Never overwrites or activates.
    #[arg(long, conflicts_with_all = ["model_dir", "verify"])]
    output: Option<PathBuf>,
    /// Recheck an existing derived file against the complete Generic root, read-only.
    #[arg(long, conflicts_with = "model_dir")]
    verify: Option<PathBuf>,
    /// Managed cache activation (reserved until model-root transactions are qualified).
    #[arg(long, required_unless_present_any = ["output", "verify"])]
    model_dir: Option<PathBuf>,
    /// Immutable target tile-table revision.
    #[arg(long, default_value = TILE_TABLE_VERSION_V1)]
    tile_table_version: String,
    /// Whole-operation deadline, including source scans, native replay and publication.
    #[arg(long, default_value_t = 3600, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
}

#[derive(Subcommand)]
enum RobotSubcommand {
    /// Emit the frozen, versioned robot schema.
    Schema,
    /// Emit an honest unpopulated health skeleton.
    Health,
    /// Emit an honest unpopulated backend inventory skeleton.
    Backends,
    /// Print a non-allocating admission-certificate calculation.
    Plan(RobotPlanCommand),
}

#[derive(clap::Args)]
struct RobotPlanCommand {
    /// Requested per-sequence context. The default usable cap is 8192 tokens.
    #[arg(long, default_value_t = 8_192)]
    ctx: u64,
    /// Number of simultaneous sequence rows in this bounded admission group.
    #[arg(long, default_value_t = 1)]
    batch: u64,
    /// Closed K/V-cache accounting profile: bf16, int8, or int8-f16-scales.
    #[arg(long, default_value = "bf16")]
    quant: String,
    /// Maximum modeled process commitment. `--memory-budget` is an exact alias.
    #[arg(long = "memory-budget-total", visible_alias = "memory-budget")]
    memory_budget_total: Option<u64>,
    /// Non-allocatable operating-system reserve within the local budget.
    #[arg(long, default_value_t = 0)]
    memory_reserve_os: u64,
    /// Exact bytes mapped for active model packing, tokenizer, immutable caches, and runtime.
    #[arg(long)]
    fixed_mapped_bytes: Option<u64>,
    /// Exact resident commitment for the active fixed mapping.
    #[arg(long)]
    fixed_resident_bytes: Option<u64>,
    /// Exact elastic cache allowance outside the per-row request state.
    #[arg(long, default_value_t = 0)]
    elastic_cache_bytes: u64,
    /// Optional extra mapping for replicated/NUMA-local weights.
    #[arg(long, default_value_t = 0)]
    replicated_weight_mapped_bytes: u64,
    /// Optional extra resident commitment for replicated/NUMA-local weights.
    #[arg(long, default_value_t = 0)]
    replicated_weight_resident_bytes: u64,
    /// Exact K/V allocator padding and page-table bytes for one token row.
    #[arg(long)]
    kv_page_metadata_per_token: Option<u64>,
    #[arg(long, default_value_t = 0)]
    activation_bytes_per_row: u64,
    #[arg(long, default_value_t = 0)]
    grammar_state_bytes_per_row: u64,
    #[arg(long, default_value_t = 0)]
    source_state_bytes_per_row: u64,
    #[arg(long, default_value_t = 0)]
    queue_bytes_per_row: u64,
    #[arg(long, default_value_t = 0)]
    output_buffer_bytes_per_row: u64,
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    unmodeled_emergency_reserve_bytes: u64,
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    safety_margin_bytes: u64,
}

#[derive(Subcommand)]
enum SchemaSubcommand {
    /// Independently validate an existing JSON result and its verbatim source fields.
    Validate(super::schema_validate::Validate),
    /// Validate an NDJSON corpus against one compiled schema and optional per-record sources.
    ValidateBatch(super::schema_validate::ValidateBatch),
    /// Compile + resource-check a schema; `-` reads schema JSON from stdin.
    Check {
        #[arg(value_name = "SCHEMA")]
        schema: PathBuf,
        /// Bind verbatim fields to this UTF-8 document (up to 1 MiB); one input may be stdin.
        #[arg(long, value_name = "DOCUMENT")]
        source: Option<PathBuf>,
    },
    /// Emit one canonical valid instance; `-` reads schema JSON from stdin.
    Sample {
        #[arg(value_name = "SCHEMA")]
        schema: PathBuf,
        /// Bind verbatim fields to this UTF-8 document (up to 1 MiB); one input may be stdin.
        #[arg(long, value_name = "DOCUMENT")]
        source: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ReleaseSubcommand {
    /// Split a finished canonical artifact into fixed immutable release parts.
    PackageModel {
        /// Finished canonical Generic `.fnlpq` artifact.
        #[arg(long)]
        artifact: PathBuf,
        /// New, previously absent package staging directory.
        #[arg(long)]
        staging_dir: PathBuf,
        /// Versioned `.fnlpq` basename recorded in the release receipt.
        #[arg(long)]
        logical_artifact_name: String,
        /// Converter receipt retained with the release closure.
        #[arg(long)]
        conversion_receipt: PathBuf,
        /// Directory containing exactly the approved three-file license bundle.
        #[arg(long)]
        license_bundle_dir: PathBuf,
    },
    /// Write canonical pull-manifest bytes to stdout after checking the package and original artifact.
    CreateManifest {
        #[arg(long)]
        staging_dir: PathBuf,
        #[arg(long)]
        artifact: PathBuf,
        /// Pinned ten-file conversion source manifest.
        #[arg(long)]
        source_manifest: PathBuf,
        #[arg(long)]
        artifact_id: String,
        #[arg(long)]
        release_tag: String,
    },
    /// Rehash, reassemble, and validate an immutable release package.
    VerifyModelPackage {
        /// Existing package staging directory to verify.
        #[arg(long)]
        staging_dir: PathBuf,
    },
}

impl TryFrom<RobotSubcommand> for RobotCommand {
    type Error = &'static str;

    fn try_from(command: RobotSubcommand) -> Result<Self, Self::Error> {
        match command {
            RobotSubcommand::Schema => Ok(Self::Schema),
            RobotSubcommand::Health => Ok(Self::Health),
            RobotSubcommand::Backends => Ok(Self::Backends),
            RobotSubcommand::Plan(command) => command.admission_request().map(Self::Plan),
        }
    }
}

impl RobotPlanCommand {
    fn admission_request(self) -> Result<AdmissionRequest, &'static str> {
        let quantization = KvCacheQuantization::parse(&self.quant)
            .ok_or("--quant must be bf16, int8, or int8-f16-scales")?;
        let fixed_residency = match (self.fixed_mapped_bytes, self.fixed_resident_bytes) {
            (None, None) => None,
            (Some(mapped_bytes), Some(resident_bytes)) => Some(
                ResidencyAccounting::new(mapped_bytes, resident_bytes)
                    .ok_or("--fixed-resident-bytes cannot exceed --fixed-mapped-bytes")?,
            ),
            _ => {
                return Err(
                    "--fixed-mapped-bytes and --fixed-resident-bytes must be supplied together",
                );
            }
        };
        let replicated_weight_residency = ResidencyAccounting::new(
            self.replicated_weight_mapped_bytes,
            self.replicated_weight_resident_bytes,
        )
        .ok_or(
            "--replicated-weight-resident-bytes cannot exceed --replicated-weight-mapped-bytes",
        )?;
        let mut request = AdmissionRequest::decode(self.ctx, self.batch, quantization)
            .with_os_reserve(self.memory_reserve_os)
            .with_elastic_cache(self.elastic_cache_bytes)
            .with_replicated_weight_residency(replicated_weight_residency)
            .with_elastic_rows(
                self.activation_bytes_per_row,
                self.grammar_state_bytes_per_row,
                self.source_state_bytes_per_row,
                self.queue_bytes_per_row,
                self.output_buffer_bytes_per_row,
            )
            .with_reserves(
                self.unmodeled_emergency_reserve_bytes,
                self.safety_margin_bytes,
            );
        if let Some(memory_budget_total) = self.memory_budget_total {
            request = request.with_local_memory_budget(memory_budget_total);
        }
        if let Some(fixed_residency) = fixed_residency {
            request = request.with_fixed_residency(fixed_residency);
        }
        if let Some(kv_page_metadata_per_token) = self.kv_page_metadata_per_token {
            request = request.with_kv_page_metadata_per_token(kv_page_metadata_per_token);
        }
        Ok(request)
    }
}

pub fn cli_main() -> ExitCode {
    let canonical_args = std::iter::once(OsString::from("fnlp")).chain(std::env::args_os().skip(1));
    let stdin = io::stdin();
    let stdin_is_terminal = stdin.is_terminal();
    let mut stdin = stdin.lock();
    cli_main_with_reader_and_terminal(canonical_args, &mut stdin, stdin_is_terminal)
}

/// Runs the CLI with an explicit schema-input reader.
///
/// Keeping the reader at this boundary prevents unit tests from accidentally
/// inheriting the process stdin and waiting for a terminal or pipe to close.
fn cli_main_with_reader(
    args: impl IntoIterator<Item = OsString>,
    schema_input: &mut impl BufRead,
) -> ExitCode {
    cli_main_with_reader_and_terminal(args, schema_input, false)
}

/// Dispatch CLI commands with an injected input reader and explicit terminal
/// fact. Tests receive a non-terminal reader; the process entry point derives
/// the fact through [`IsTerminal`] before locking stdin.
fn cli_main_with_reader_and_terminal(
    args: impl IntoIterator<Item = OsString>,
    schema_input: &mut impl BufRead,
    stdin_is_terminal: bool,
) -> ExitCode {
    match Cli::parse_from(args).command {
        Some(Command::Robot { command }) => {
            let command = match RobotCommand::try_from(command) {
                Ok(command) => command,
                Err(error) => {
                    eprintln!("ROBOT_PLAN RESULT=REFUSED reason={error}");
                    return ErrorCode::Usage.as_process_exit();
                }
            };
            let mut stdout = io::stdout().lock();
            let mut stderr = io::stderr().lock();
            match robot::write_command(&mut stdout, &mut stderr, command) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("fnlp: robot output failure: {error}");
                    ExitCode::from(1)
                }
            }
        }
        Some(Command::Schema { command }) => run_schema_command_with_reader(command, schema_input),
        Some(Command::Release { command }) => run_release_command(command),
        Some(Command::Convert(command)) => {
            run_convert_command(command, schema_input, stdin_is_terminal)
        }
        Some(Command::Models { command }) => run_models_command(command),
        None => {
            let mut command = Cli::command();
            let _ = command.print_help();
            println!();
            ExitCode::SUCCESS
        }
    }
}

fn run_models_command(command: ModelsSubcommand) -> ExitCode {
    match command {
        ModelsSubcommand::Verify(command) => run_models_verify(command),
        ModelsSubcommand::Acquire(command) => run_models_acquire(command),
        ModelsSubcommand::DownloadParts(command) => run_models_download_parts(command),
        ModelsSubcommand::Reconstruct(command) => run_models_reconstruct(command),
        ModelsSubcommand::Derive(command) => run_models_derive(command),
    }
}

/// A single deadline for every local verification or network acquisition stage.
struct ModelsPullControl {
    deadline: std::time::Instant,
    expired: bool,
}

impl ModelsPullControl {
    fn new(timeout_seconds: u64) -> Option<Self> {
        if timeout_seconds == 0 { return None; }
        let deadline = std::time::Instant::now()
            .checked_add(std::time::Duration::from_secs(timeout_seconds))?;
        Some(Self { deadline, expired: false })
    }

    fn checkpoint_at(&mut self, now: std::time::Instant) -> Option<DecodeCancellationKind> {
        self.expired |= now >= self.deadline;
        self.expired.then_some(DecodeCancellationKind::Deadline)
    }
}

impl DecodeStepControl for ModelsPullControl {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.checkpoint_at(std::time::Instant::now())
    }
}

fn run_models_verify(command: ModelsVerifyCommand) -> ExitCode {
    let Some(mut control) = ModelsPullControl::new(command.timeout_seconds) else {
        eprintln!("MODELS_VERIFY RESULT=REFUSED reason=invalid-invocation-deadline");
        return ErrorCode::Usage.as_process_exit();
    };
    let Some(memory_bytes) = command.memory_mib.checked_mul(1024 * 1024) else {
        eprintln!("MODELS_VERIFY RESULT=REFUSED reason=invalid-memory-mib");
        return ErrorCode::Usage.as_process_exit();
    };
    // This standalone read-only command has exactly one operation and no model
    // or transport resident. Admit its fixed workspace before opening either input.
    if memory_bytes < LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES {
        eprintln!("MODELS_VERIFY RESULT=REFUSED stage=local-memory required_bytes={LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES}");
        return ErrorCode::AdmissionOrResourceLimit.as_process_exit();
    }
    let report = match verify_local_release_cache(
        &command.manifest, &command.manifest_sha256, &command.model, |_| control.checkpoint(0),
    ) {
        Ok(Some(report)) => report,
        Ok(None) => {
            eprintln!("MODELS_VERIFY RESULT=FAIL reason=model-not-found");
            return ErrorCode::ModelNotFound.as_process_exit();
        }
        Err(error) => {
            eprintln!("MODELS_VERIFY RESULT=FAIL reason={error}");
            return match error {
                PullError::InvalidExpectedManifestDigest | PullError::InvalidPath(_) => ErrorCode::Usage,
                _ => reconstruct_error_code(&error),
            }.as_process_exit();
        }
    };
    let line = if command.json {
        let receipt = serde_json::json!({
            "schema_version": 1, "event": "model_verified", "artifact_bytes": report.artifact_bytes,
            "artifact_sha256": report.artifact_sha256, "release_manifest_sha256": report.release_manifest_sha256,
            "logical_model_sha256": report.logical_model_sha256, "activation_authority": report.activation_authority,
        });
        match crate::canonjson::canonical_bytes(&receipt) {
            Ok(bytes) => bytes,
            Err(_) => return ErrorCode::Generic.as_process_exit(),
        }
    } else {
        format!("Verified {} bytes. Artifact SHA-256 {}", report.artifact_bytes, report.artifact_sha256).into_bytes()
    };
    if control.checkpoint(0).is_some() {
        eprintln!("MODELS_VERIFY RESULT=FAIL reason=invocation-deadline");
        return ErrorCode::BudgetOrTimeout.as_process_exit();
    }
    let mut stdout = io::stdout().lock();
    if stdout.write_all(&line).and_then(|()| stdout.write_all(b"\n")).and_then(|()| stdout.flush()).is_err() {
        eprintln!("MODELS_VERIFY RESULT=FAIL reason=output-write-failed");
        return ErrorCode::Generic.as_process_exit();
    }
    ExitCode::SUCCESS
}

fn parse_network_manifest_pin(value: &str) -> Result<String, &'static str> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)) {
        return Err("expected an independently trusted lowercase 64-digit SHA-256");
    }
    Ok(value.to_owned())
}

#[cfg(feature = "asupersync-runtime")]
fn network_manifest_source(value: PathBuf) -> Result<ManifestSource, &'static str> {
    match value.to_str() {
        Some(url) if url.starts_with("https://") => Ok(ManifestSource::Https(url.to_owned())),
        Some(url) if url.contains("://") =>
            Err("manifest-source-must-be-local-or-absolute-https"),
        _ => Ok(ManifestSource::Local(value)),
    }
}

fn run_models_acquire(command: ModelsAcquireCommand) -> ExitCode {
    const MIB: u64 = 1024 * 1024;
    // Enforce the same mode contract for programmatic callers as clap does for
    // argv. Refuse conflicting or incomplete authority before any IO.
    if (command.direct && (command.parts_dir.is_some() || command.max_copy_bytes.is_some()))
        || (!command.direct && command.parts_dir.is_none())
    {
        eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=invalid-direct-or-parts-mode");
        return ErrorCode::Usage.as_process_exit();
    }
    if parse_network_manifest_pin(&command.manifest_sha256).is_err() {
        eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=invalid-manifest-sha256");
        return ErrorCode::Usage.as_process_exit();
    }
    let Some(memory_bytes) = command.memory_mib.checked_mul(MIB).filter(|&bytes| bytes != 0) else {
        eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=invalid-memory-mib");
        return ErrorCode::Usage.as_process_exit();
    };
    let Some(network_reserve_bytes) = command.network_reserve_mib.checked_mul(MIB).filter(|&bytes| bytes != 0) else {
        eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=invalid-network-reserve-mib");
        return ErrorCode::Usage.as_process_exit();
    };
    if command.request_timeout_seconds == 0
        || command.timeout_seconds == 0
        || command.max_redirects > 16
        || command.max_transient_retries > 16
    {
        eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=invalid-network-limits");
        return ErrorCode::Usage.as_process_exit();
    }
    #[cfg(not(feature = "asupersync-runtime"))]
    {
        let _ = (command, memory_bytes, network_reserve_bytes);
        eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=asupersync-runtime-feature-disabled");
        return ErrorCode::Generic.as_process_exit();
    }
    #[cfg(feature = "asupersync-runtime")]
    {
        use std::time::Duration;
        let manifest = match network_manifest_source(command.manifest) {
            Ok(source) => source,
            Err(reason) => {
                eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason={reason}");
                return ErrorCode::Usage.as_process_exit();
            }
        };
        let Some(mut control) = ModelsPullControl::new(command.timeout_seconds) else {
            eprintln!("MODELS_ACQUIRE RESULT=REFUSED reason=invalid-invocation-deadline");
            return ErrorCode::Usage.as_process_exit();
        };
        let engine = match NlpEngine::builder().resource_config(ResourceHostConfig {
            runtime_preset: RuntimePreset::CurrentThread,
            runtime_workers: 1,
            max_blocking_coordinators: 1,
            scoped_cpu_children_per_coordinator: 0,
            helper_threads: 0,
            thread_ceiling: 2,
            memory_ceiling_bytes: memory_bytes,
            leak_response_policy: LeakResponsePolicy::RecordAndEscalate,
        }).build() {
            Ok(engine) => engine,
            Err(error) => {
                eprintln!("MODELS_ACQUIRE RESULT=REFUSED stage=runtime reason={error}");
                return ErrorCode::AdmissionOrResourceLimit.as_process_exit();
            }
        };
        let mode = if command.direct {
            NetworkArtifactMode::Direct
        } else {
            NetworkArtifactMode::Parts {
                parts_dir: command.parts_dir.expect("parts mode checked before IO"),
                max_new_copy_bytes: command.max_copy_bytes,
            }
        };
        // One admitted owner authenticates the manifest once, then carries the
        // same manifest, transfer allowance and invocation control through cache
        // verification, download and reconstruction. A URL is never a pathname.
        let result = engine.acquire_release_artifact_candidate(
            NetworkArtifactRequest {
                manifest,
                expected_release_manifest_sha256: command.manifest_sha256,
                staging_output: command.staging_output,
                output: command.output,
                mode,
            },
            NetworkPartsOptions {
                resume: !command.no_resume,
                max_new_bytes: command.max_download_bytes,
                request_timeout: Duration::from_secs(command.request_timeout_seconds),
                max_redirects: command.max_redirects,
                max_transient_retries: command.max_transient_retries,
            },
            NetworkPullHostOptions { network_reserve_bytes },
            &mut control,
        );
        match result {
            Ok(report) => {
                if control.checkpoint(0).is_some() {
                    eprintln!("MODELS_ACQUIRE RESULT=FAIL reason=invocation-deadline");
                    return ErrorCode::BudgetOrTimeout.as_process_exit();
                }
                if command.direct {
                    eprintln!(
                        "MODELS_ACQUIRE RESULT=PASS mode=direct output={} artifact_bytes={} artifact_sha256={} manifest_sha256={} parts={} cache_hit={} resumed_bytes={} network_downloaded_bytes={} manifest_downloaded_bytes={} retained_new_bytes={} local_workspace_bytes={LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES} directory_durability=unconfirmed activation_authority=false",
                        report.output.display(), report.artifact_bytes, report.artifact_sha256,
                        report.release_manifest_sha256, report.part_count, report.cache_hit,
                        report.resumed_bytes, report.downloaded_bytes, report.manifest_downloaded_bytes,
                        report.retained_new_bytes,
                    );
                } else {
                    eprintln!(
                        "MODELS_ACQUIRE RESULT=PASS mode=parts output={} artifact_bytes={} artifact_sha256={} manifest_sha256={} parts={} cache_hit={} network_reused_bytes={} network_downloaded_bytes={} manifest_downloaded_bytes={} reconstruct_resumed_bytes={} reconstruct_copied_bytes={} local_workspace_bytes={LOCAL_RELEASE_WORKSPACE_RESERVE_BYTES} directory_durability=unconfirmed activation_authority=false",
                        report.output.display(), report.artifact_bytes, report.artifact_sha256,
                        report.release_manifest_sha256, report.part_count, report.cache_hit,
                        report.reused_part_bytes, report.downloaded_bytes, report.manifest_downloaded_bytes,
                        report.resumed_bytes, report.copied_bytes,
                    );
                }
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("MODELS_ACQUIRE RESULT=FAIL reason={error}");
                network_download_error_code(&error).as_process_exit()
            }
        }
    }
}

fn run_models_download_parts(command: ModelsDownloadPartsCommand) -> ExitCode {
    #[cfg(not(feature = "asupersync-runtime"))]
    {
        let _ = command;
        eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason=asupersync-runtime-feature-disabled");
        return ErrorCode::Generic.as_process_exit();
    }
    #[cfg(feature = "asupersync-runtime")]
    {
        use std::time::Duration;
        const MIB: u64 = 1024 * 1024;
        if parse_network_manifest_pin(&command.manifest_sha256).is_err() {
            eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason=invalid-manifest-sha256");
            return ErrorCode::Usage.as_process_exit();
        }
        let manifest = match network_manifest_source(command.manifest) {
            Ok(source) => source,
            Err(reason) => {
                eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason={reason}");
                return ErrorCode::Usage.as_process_exit();
            }
        };
        let Some(memory_bytes) = command.memory_mib.checked_mul(MIB).filter(|&bytes| bytes != 0) else {
            eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason=invalid-memory-mib");
            return ErrorCode::Usage.as_process_exit();
        };
        let Some(network_reserve_bytes) = command.network_reserve_mib.checked_mul(MIB).filter(|&bytes| bytes != 0) else {
            eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason=invalid-network-reserve-mib");
            return ErrorCode::Usage.as_process_exit();
        };
        if command.request_timeout_seconds == 0
            || command.timeout_seconds == 0
            || command.max_redirects > 16
            || command.max_transient_retries > 16
        {
            eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason=invalid-network-limits");
            return ErrorCode::Usage.as_process_exit();
        }
        let Some(mut control) = ModelsPullControl::new(command.timeout_seconds) else {
            eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED reason=invalid-invocation-deadline");
            return ErrorCode::Usage.as_process_exit();
        };
        let engine = match NlpEngine::builder().resource_config(ResourceHostConfig {
            runtime_preset: RuntimePreset::CurrentThread,
            runtime_workers: 1,
            max_blocking_coordinators: 1,
            scoped_cpu_children_per_coordinator: 0,
            helper_threads: 0,
            thread_ceiling: 2,
            memory_ceiling_bytes: memory_bytes,
            leak_response_policy: LeakResponsePolicy::RecordAndEscalate,
        }).build() {
            Ok(engine) => engine,
            Err(error) => {
                eprintln!("MODELS_DOWNLOAD_PARTS RESULT=REFUSED stage=runtime reason={error}");
                return ErrorCode::AdmissionOrResourceLimit.as_process_exit();
            }
        };
        let transfer = NetworkPartsOptions {
            resume: !command.no_resume,
            max_new_bytes: command.max_download_bytes,
            request_timeout: Duration::from_secs(command.request_timeout_seconds),
            max_redirects: command.max_redirects,
            max_transient_retries: command.max_transient_retries,
        };
        match engine.download_release_parts_candidate(
            NetworkPartsRequest {
                manifest,
                expected_release_manifest_sha256: command.manifest_sha256,
                parts_dir: command.parts_dir,
            },
            transfer,
            NetworkPullHostOptions { network_reserve_bytes },
            &mut control,
        ) {
            Ok(report) => {
                if control.checkpoint(0).is_some() {
                    eprintln!("MODELS_DOWNLOAD_PARTS RESULT=FAIL reason=invocation-deadline");
                    return ErrorCode::BudgetOrTimeout.as_process_exit();
                }
                eprintln!(
                    "MODELS_DOWNLOAD_PARTS RESULT=PASS parts={} complete_bytes={} reused_bytes={} downloaded_bytes={} manifest_downloaded_bytes={} manifest_sha256={} activation_authority=false parts_dir={}",
                    report.parts.len(),
                    report.complete_bytes,
                    report.reused_bytes,
                    report.downloaded_bytes,
                    report.manifest_downloaded_bytes,
                    report.release_manifest_sha256,
                    report.parts_dir.display(),
                );
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("MODELS_DOWNLOAD_PARTS RESULT=FAIL reason={error}");
                network_download_error_code(&error).as_process_exit()
            }
        }
    }
}

#[cfg(feature = "asupersync-runtime")]
fn network_download_error_code(error: &HostedNetworkPullError) -> ErrorCode {
    use asupersync::CancelKind;
    match error {
        HostedNetworkPullError::Hosted(HostedError::Limits(_) | HostedError::Reservation(_)) =>
            ErrorCode::AdmissionOrResourceLimit,
        HostedNetworkPullError::Hosted(_) => ErrorCode::Generic,
        HostedNetworkPullError::Transfer(NetworkPullError::DownloadBudgetExceeded { .. }
            | NetworkPullError::RequestTimeout { .. } | NetworkPullError::ManifestRequestTimeout
            | NetworkPullError::ManifestDownloadBudgetExceeded { .. }) =>
            ErrorCode::BudgetOrTimeout,
        HostedNetworkPullError::Transfer(NetworkPullError::Cancelled { cause, .. }) => match cause {
            Some(CancelKind::Timeout | CancelKind::Deadline | CancelKind::PollQuota
                | CancelKind::CostBudget) => ErrorCode::BudgetOrTimeout,
            Some(CancelKind::ResourceUnavailable) => ErrorCode::AdmissionOrResourceLimit,
            Some(CancelKind::FailFast | CancelKind::LinkedExit | CancelKind::RaceLost) =>
                ErrorCode::Generic,
            Some(CancelKind::User | CancelKind::ParentCancelled | CancelKind::Shutdown) | None =>
                ErrorCode::Cancelled,
        },
        HostedNetworkPullError::Transfer(NetworkPullError::InvalidOptions(_)) =>
            ErrorCode::Usage,
        HostedNetworkPullError::Transfer(NetworkPullError::PartsDirectory { .. }
            | NetworkPullError::PartPath { .. } | NetworkPullError::ExistingPart { .. }
            | NetworkPullError::Staging { .. }) => ErrorCode::AdmissionOrResourceLimit,
        HostedNetworkPullError::Transfer(NetworkPullError::Manifest(error @ (PullError::CopyBudgetExceeded { .. }
            | PullError::Cancelled { .. }))) => reconstruct_error_code(error),
        HostedNetworkPullError::Transfer(NetworkPullError::Manifest(PullError::InvalidExpectedManifestDigest)) =>
            ErrorCode::Usage,
        HostedNetworkPullError::Transfer(NetworkPullError::Manifest(_)
            | NetworkPullError::Redirect { .. } | NetworkPullError::Response { .. }
            | NetworkPullError::ManifestRedirect { .. } | NetworkPullError::ManifestResponse { .. }
            | NetworkPullError::Digest { .. }) => ErrorCode::ArtifactIntegrityOrFormatOrVersion,
        HostedNetworkPullError::Transfer(NetworkPullError::NoMirrors { .. }
            | NetworkPullError::MirrorExhausted { .. } | NetworkPullError::Body { .. }
            | NetworkPullError::HttpStatus { .. } | NetworkPullError::Transport { .. }
            | NetworkPullError::ManifestBody { .. }) =>
            ErrorCode::Generic,
    }
}

fn run_models_reconstruct(command: ModelsReconstructCommand) -> ExitCode {
    let request = LocalReconstructRequest {
        manifest: command.manifest,
        expected_release_manifest_sha256: command.manifest_sha256,
        parts_dir: command.parts_dir,
        staging_output: command.staging_output,
        output: command.output,
    };
    let result = if command.verify_staged_parts {
        resume_local_release_from_staged_parts(&request, command.max_copy_bytes, |_| None)
    } else {
        let options = LocalReconstructOptions {
            resume: command.resume, max_new_bytes: command.max_copy_bytes,
        };
        reconstruct_local_release_with_options(&request, &options, |_| None)
    };
    match result {
        Ok(report) => {
            eprintln!(
                "MODELS_RECONSTRUCT RESULT=PASS output={} staging={} artifact_bytes={} artifact_sha256={} manifest_sha256={} parts={} resumed_bytes={} copied_bytes={} directory_durability=unconfirmed",
                report.output.display(),
                report.staging_output.display(),
                report.artifact_bytes,
                report.artifact_sha256,
                report.release_manifest_sha256,
                report.part_count,
                report.resumed_bytes,
                report.copied_bytes,
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("MODELS_RECONSTRUCT RESULT=FAIL reason={error}");
            reconstruct_error_code(&error).as_process_exit()
        }
    }
}

fn reconstruct_error_code(error: &PullError) -> ErrorCode {
    use crate::native_engine::decode::DecodeCancellationKind;
    match error {
        PullError::CopyBudgetExceeded { .. } => ErrorCode::BudgetOrTimeout,
        PullError::Cancelled { cause, .. } => match cause {
            DecodeCancellationKind::Timeout | DecodeCancellationKind::Deadline
                | DecodeCancellationKind::PollQuota | DecodeCancellationKind::CostBudget => ErrorCode::BudgetOrTimeout,
            DecodeCancellationKind::ResourceUnavailable => ErrorCode::AdmissionOrResourceLimit,
            _ => ErrorCode::Cancelled,
        },
        _ => ErrorCode::ArtifactIntegrityOrFormatOrVersion,
    }
}

fn run_models_derive(command: ModelsDeriveCommand) -> ExitCode {
    let Some(mut deadline) = ModelsPullControl::new(command.timeout_seconds) else {
        eprintln!("MODELS_DERIVE RESULT=FAIL stage=admission reason=invalid-invocation-deadline");
        return ErrorCode::Usage.as_process_exit();
    };
    let target = match NativePackingTarget::parse(&command.arch) {
        Ok(target) => target,
        Err(error) => {
            eprintln!("MODELS_DERIVE RESULT=FAIL stage=arch reason={error}");
            return ErrorCode::Usage.as_process_exit();
        }
    };
    let Some(model_dir) = command.model_dir else {
        if command.tile_table_version != TILE_TABLE_VERSION_V1 {
            eprintln!("MODELS_DERIVE RESULT=FAIL stage=tile-table reason=unsupported-layout");
            return ErrorCode::Usage.as_process_exit();
        }
        return super::derive::run(&command.generic, target, command.output, command.verify, &mut deadline);
    };
    // `open_ratified_model_root` is platform-surface-gated to always return
    // `Err` (see docs/PLATFORM_SURFACES.md and src/artifact/fs_tx.rs), so the
    // `if let Err` pattern is structurally irrefutable. We need `error` inside
    // the body to render the refusal log; `let-else` would not bind the
    // pattern variable into the else-block, so we silence the lint with an
    // explicit `#[allow]` rather than rewrite the divergence handler.
    #[allow(irrefutable_let_patterns)]
    if let Err(error) = open_ratified_model_root(&model_dir) {
        eprintln!(
            "MODELS_DERIVE RESULT=REFUSED stage=model-root generic={} model_dir={} arch={} tile_table_version={} reason={error}",
            command.generic.display(),
            model_dir.display(),
            target.cli_name(),
            command.tile_table_version,
        );
        return ErrorCode::AdmissionOrResourceLimit.as_process_exit();
    }

    // No target currently has a model-root handle capable of `create_new`,
    // same-filesystem staging, sync, and non-replacing activation.  Keep this
    // branch fail-closed even if a future platform probe changes the root
    // opener: raw filesystem writes here would violate the artifact contract.
    eprintln!(
        "MODELS_DERIVE RESULT=REFUSED stage=cache-transaction generic={} model_dir={} arch={} tile_table_version={} reason=ratified-native-cache-create-new-stage-unavailable",
        command.generic.display(),
        model_dir.display(),
        target.cli_name(),
        command.tile_table_version,
    );
    ErrorCode::AdmissionOrResourceLimit.as_process_exit()
}

fn run_convert_command(
    command: ConvertCommand,
    input: &mut impl BufRead,
    stdin_is_terminal: bool,
) -> ExitCode {
    let Some(mut deadline) = ModelsPullControl::new(command.timeout_seconds) else {
        eprintln!("CONVERT RESULT=FAIL stage=admission reason=invalid-invocation-deadline");
        return ErrorCode::Usage.as_process_exit();
    };
    run_convert_with_control(command, input, stdin_is_terminal, &mut deadline)
}

/// One synchronous owner keeps cancellation terminal across callbacks whose
/// error types otherwise flatten an IO failure to text. The source reader,
/// quantizer, canonical writer and recovery verifier all poll this same owner.
/// RefCell borrows end at each checkpoint, before calling IO or user code.
struct ConversionCheckpoints<'a> {
    control: std::cell::RefCell<&'a mut dyn DecodeStepControl>,
    cancelled: std::cell::Cell<Option<DecodeCancellationKind>>,
}

impl<'a> ConversionCheckpoints<'a> {
    fn new(control: &'a mut dyn DecodeStepControl) -> Self {
        Self { control: std::cell::RefCell::new(control), cancelled: std::cell::Cell::new(None) }
    }

    fn cancellation(&self) -> Option<DecodeCancellationKind> {
        if let Some(cause) = self.cancelled.get() { return Some(cause); }
        let cause = self.control.borrow_mut().checkpoint(0);
        self.cancelled.set(cause);
        cause
    }

    fn check(&self) -> Result<(), ConverterError> {
        match self.cancellation() {
            Some(cause) => Err(ConverterError::Cancelled(cause)),
            None => Ok(()),
        }
    }

    fn check_string(&self) -> Result<(), String> { self.check().map_err(|error| error.to_string()) }

    fn check_io(&self) -> io::Result<()> {
        // Interrupted is deliberately not used: Write::write_all retries it
        // and could otherwise spin forever after terminal cancellation.
        self.check().map_err(io::Error::other)
    }
}

/// Bound canonical output and read-only replay to 64-KiB IO checkpoints. A
/// caller-visible cancellation may follow a successful underlying write; the
/// staged bytes remain uncommitted and never authorize a completion receipt.
struct ConversionWriter<'a, 'control, W: Write + ?Sized> {
    output: &'a mut W,
    checks: &'a ConversionCheckpoints<'control>,
}

impl<W: Write + ?Sized> Write for ConversionWriter<'_, '_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.checks.check_io()?;
        let result = self.output.write(&bytes[..bytes.len().min(64 * 1024)]);
        self.checks.check_io()?;
        result
    }
    fn flush(&mut self) -> io::Result<()> {
        self.checks.check_io()?;
        let result = self.output.flush();
        self.checks.check_io()?;
        result
    }
}

fn conversion_cancellation_code(cause: DecodeCancellationKind) -> ErrorCode {
    super::derive::cancellation_code(cause)
}

fn run_convert_with_control(
    command: ConvertCommand,
    input: &mut impl BufRead,
    stdin_is_terminal: bool,
    control: &mut dyn DecodeStepControl,
) -> ExitCode {
    let ConvertCommand {
        source,
        source_manifest,
        recipe,
        arch,
        output,
        converter_commit,
        yes,
        strict_source_dir,
        robot,
        timeout_seconds: _,
    } = command;
    let arch = match ConvertArch::parse(&arch) {
        Ok(arch) => arch,
        Err(error) => return emit_convert_refusal(error),
    };
    let request = ConvertRequest {
        source_dir: source,
        source_manifest,
        recipe_id: recipe,
        arch,
        output,
        converter_commit,
        yes,
        strict_source_dir,
        robot,
    };
    if let Err(error) = request.validate() { return emit_convert_refusal(error); }
    let checks = ConversionCheckpoints::new(control);
    if let Err(error) = checks.check() {
        return emit_streaming_refusal(&request, &checks, "admission", error);
    }

    eprintln!(
        "CONVERT STAGE=census RESULT=START source={} manifest={}",
        request.source_dir.display(),
        request.source_manifest.display(),
    );
    emit_convert_robot_stage(&request, "census", "START");
    match prepare_convert_request_with_checkpoint(&request, DEFAULT_PANEL_BYTES, || checks.cancellation()) {
        Ok(prepared) => match prepared.generic_payload_plan() {
            Ok(generic) => {
                if let Err(error) = checks.check() {
                    return emit_streaming_refusal(&request, &checks, "census", error);
                }
                eprintln!(
                    "CONVERT STAGE=census RESULT=END source-root-sha256={} census-sha256={} tensors={}",
                    prepared.source_root_sha256(),
                    prepared.census_sha256(),
                    prepared.tensor_count(),
                );
                emit_convert_robot_stage(&request, "census", "END");
                emit_convert_preflight(&prepared, &generic);
                let confirmed = confirm_convert(&request, input, stdin_is_terminal);
                if let Err(error) = checks.check() {
                    return emit_streaming_refusal(&request, &checks, "confirmation", error);
                }
                let confirmation = match confirmed {
                    Ok(mode) => mode,
                    Err(reason) => {
                        eprintln!(
                            "CONVERT RESULT=FAIL stage=confirmation reason={reason}; no-output-created"
                        );
                        return ErrorCode::Usage.as_process_exit();
                    }
                };
                eprintln!("CONVERT STAGE=confirmation RESULT={confirmation}");
                emit_convert_robot_stage(&request, "confirmation", confirmation);
                run_streaming_convert(&request, &prepared, &generic, &checks)
            }
            Err(error) => emit_streaming_refusal(&request, &checks, "census", error),
        },
        Err(error) => emit_streaming_refusal(&request, &checks, "census", error),
    }
}

/// Emit a `convert_stage` robot event to stdout when `request.robot` is true;
/// a no-op otherwise. Mirrors the human `CONVERT STAGE=... RESULT=...`
/// transcript and lets consumers of `fnlp convert --robot` see the same
/// stage boundaries the schema advertises.
fn emit_convert_robot_stage(request: &ConvertRequest, stage: &str, result: &str) {
    if !request.robot {
        return;
    }
    let event = RobotConvertStageEvent::new(stage, result)
        .with_source(request.source_dir.display().to_string())
        .with_source_manifest(request.source_manifest.display().to_string())
        .with_destination(request.output.display().to_string());
    if let Err(error) = robot::write_convert_stage_event(&mut io::stdout().lock(), &event) {
        eprintln!("CONVERT ROBOT RESULT=FAIL stage={stage} reason={error}");
    }
}

/// Record source and Generic-plan facts before the explicit-output stage is
/// created. The final receipt records the post-write disk and file identities.
fn emit_convert_preflight(prepared: &PreparedConversionInput, generic: &GenericPayloadPlan) {
    eprintln!(
        "CONVERT PREFLIGHT RESULT=READY closure-bytes={} generic-payload-bytes={} generic-scales-bytes={} generic-row-sums-bytes={} explicit-output-stage=NOT-CREATED",
        prepared.closure_total_bytes(),
        generic.payload_bytes,
        generic.scale_bytes,
        generic.row_sum_bytes,
    );
}

/// Select the one admission-confirmation policy before any conversion-side
/// artifact output is attempted.
///
/// TTY callers explicitly answer y/N unless they supplied `--yes`; robot and
/// non-TTY callers never block on a prompt and retain that fact in the stage
/// transcript. Source validation/preflight happens first so a human sees the
/// immutable input facts before accepting conversion work.
fn confirm_convert(
    request: &ConvertRequest,
    input: &mut impl BufRead,
    stdin_is_terminal: bool,
) -> Result<&'static str, String> {
    if request.yes {
        return Ok("BYPASSED reason=--yes");
    }
    if request.robot {
        return Ok("SKIPPED reason=robot-noninteractive");
    }
    if !stdin_is_terminal {
        return Ok("SKIPPED reason=stdin-not-terminal");
    }

    eprint!(
        "CONVERT CONFIRM source={} destination={} [y/N]: ",
        request.source_dir.display(),
        request.output.display(),
    );
    io::stderr()
        .flush()
        .map_err(|error| format!("flush confirmation prompt: {error}"))?;
    let mut answer = String::new();
    input
        .read_line(&mut answer)
        .map_err(|error| format!("read confirmation response: {error}"))?;
    if matches!(answer.trim(), "y" | "Y" | "yes" | "YES") {
        Ok("ACCEPTED reason=tty-y")
    } else {
        Err("tty-confirmation-declined".to_owned())
    }
}
/// Best-effort RAII cleanup for one hidden, non-replacing conversion staging file.
///
/// A successful [`publish_explicit_conversion_stage`] promotes the staging file
/// to a read-only forensic sibling by hard-linking it to the final destination.
/// Once promoted, the file MUST be retained: a dropped guard on a promoted
/// file is a no-op so the forensic copy survives every normal exit path.
///
/// On any earlier failure, the guard unlinks the staging file even if the
/// publish step made it read-only. This closes the bug class where every
/// refusal path between [`create_conversion_stage`] and a successful
/// publish left an orphan `.{name}.fnlpq-stage.*` (or
/// `.{name}.receipt-stage.*`) behind, silently filling the cache directory
/// on repeated failed conversions.
struct ConversionStagingGuard {
    path: Option<PathBuf>,
}

impl ConversionStagingGuard {
    /// Wraps a freshly created staging path. The guard is armed and will
    /// unlink the file on drop unless [`Self::take`] or [`Self::defuse`]
    /// is called first.
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// The wrapped staging path, without disarming the guard.
    #[must_use]
    fn path(&self) -> &Path {
        self.path
            .as_deref()
            .expect("conversion staging guard polled after take or drop")
    }

    /// Consume the guard and return the wrapped path. The caller takes
    /// ownership of the file; the guard's drop is a no-op. Use this after
    /// a successful publish so the forensic copy survives.
    fn take(mut self) -> PathBuf {
        self.path
            .take()
            .expect("conversion staging guard take after drop")
    }

    /// Disarm the guard without returning the path. Useful when the caller
    /// no longer needs the path value but still wants the drop to be a no-op.
    fn defuse(mut self) {
        self.path = None;
    }

    /// Best-effort RAII cleanup helper. Unlinks the staging file unless
    /// [`Self::take`] or [`Self::defuse`] has already disarmed the guard.
    /// When the publish step has made the file read-only, the read-only
    /// flag is cleared first so the unlink can succeed; if clearing or
    /// unlinking fails the error is swallowed because Drop has no
    /// recoverable failure path.
    fn unlink_staging(&self, path: &Path) {
        if let Ok(metadata) = std::fs::symlink_metadata(path) {
            if metadata.file_type().is_symlink() {
                let _ = std::fs::remove_file(path);
                return;
            }
            let mut permissions = metadata.permissions();
            if permissions.readonly() {
                permissions.set_readonly(false);
                let _ = std::fs::set_permissions(path, permissions);
            }
        }
        let _ = std::fs::remove_file(path);
    }
}

fn run_streaming_convert(
    request: &ConvertRequest,
    prepared: &PreparedConversionInput,
    generic: &GenericPayloadPlan,
    checks: &ConversionCheckpoints<'_>,
) -> ExitCode {
    macro_rules! checkpoint {
        ($stage:expr) => {
            if let Err(error) = checks.check() {
                return emit_streaming_refusal(request, checks, $stage, error);
            }
        };
    }
    checkpoint!("preflight-output");
    let existing = match inspect_conversion_destinations(&request.output) {
        Ok(existing) => existing,
        Err(error) => return emit_streaming_refusal(request, checks, "preflight-output", error),
    };
    checkpoint!("plan");
    eprintln!(
        "CONVERT STAGE=plan RESULT=START tensors={}",
        prepared.tensor_count()
    );
    emit_convert_robot_stage(request, "plan", "START");
    let materialized = match read_materialized_sources(prepared) {
        Ok(value) => value,
        Err(error) => return emit_streaming_refusal(request, checks, "materialized-sources", error),
    };
    let plan = match build_streaming_envelope_plan(prepared, generic, &materialized, checks) {
        Ok(value) => value,
        Err(error) => return emit_streaming_refusal(request, checks, "streaming-first-pass", error),
    };
    checkpoint!("plan");
    eprintln!(
        "CONVERT STAGE=plan RESULT=END tensors={} sections={}",
        plan.input.tensors.len(),
        plan.input.sections.len(),
    );
    emit_convert_robot_stage(request, "plan", "END");
    if let Some(mut existing) = existing {
        eprintln!(
            "CONVERT STAGE=recovery RESULT=START destination={}",
            request.output.display(),
        );
        emit_convert_robot_stage(request, "recovery", "START");
        let written = match replay_conversion_artifact(
            &mut existing,
            &plan.input,
            checks,
            |section, sink| {
                emit_streaming_section(
                    &request.source_dir,
                    prepared,
                    generic,
                    &materialized,
                    section,
                    sink,
                    checks,
                )
            },
        ) {
            Ok(value) => value,
            Err(error) => return emit_streaming_refusal(request, checks, "recovery-replay", error),
        };
        checkpoint!("recovery-reload");
        let reload_file = match existing.try_clone() {
            Ok(file) => file,
            Err(error) => return emit_streaming_refusal(request, checks, "recovery-reload", error),
        };
        let reloaded = match FnlpqRangeReader::from_file_with_checkpoint(reload_file, || checks.cancellation()) {
            Ok(artifact) => artifact,
            Err(error) => return emit_streaming_refusal(request, checks, "recovery-reload", error),
        };
        if let Err(error) = verify_reloaded_conversion(&reloaded, prepared, &plan, &written) {
            return emit_streaming_refusal(request, checks, "recovery-reload", error);
        }
        drop(reloaded);
        checkpoint!("recovery-path");
        if let Err(error) = check_conversion_file(&existing, &request.output, written.file_len) {
            return emit_streaming_refusal(request, checks, "recovery-path", error);
        }
        let receipt = match write_conversion_receipt_sidecar(
            request,
            prepared,
            &plan,
            &written,
            checks,
        ) {
            Ok(value) => value,
            Err(error) => return emit_streaming_refusal(request, checks, "receipt", error),
        };
        checkpoint!("recovery");
        eprintln!(
            "CONVERT STAGE=recovery RESULT=PASS destination={} artifact-bytes={}",
            request.output.display(),
            written.file_len,
        );
        emit_convert_robot_stage(request, "recovery", "PASS");
        emit_convert_robot_stage(request, "receipt", "PASS");
        return emit_converted_unqualified(
            request,
            checks,
            None,
            prepared,
            &written,
            &receipt,
        );
    }
    checkpoint!("create-staging");
    let (staging_path, mut output) = match create_conversion_stage(&request.output, checks) {
        Ok(stage) => stage,
        Err(error) => return emit_streaming_refusal(request, checks, "create-staging", error),
    };
    // The cleanup guard owns the path; on any early return the staging file
    // is unlinked. After a successful publish we transfer the path out of
    // the guard so the forensic copy survives.
    let staging_guard = ConversionStagingGuard::new(staging_path);
    checkpoint!("emission");
    eprintln!(
        "CONVERT STAGE=emission RESULT=START staging={} destination={} tensors={}",
        staging_guard.path().display(),
        request.output.display(),
        prepared.tensor_count(),
    );
    emit_convert_robot_stage(request, "emission", "START");
    let written = match write_streaming(&plan.input, &mut ConversionWriter { output: &mut output, checks }, |section, sink| {
        emit_streaming_section(
            &request.source_dir,
            prepared,
            generic,
            &materialized,
            section,
            sink,
            checks,
        )
    }) {
        Ok(value) => value,
        Err(error) => return emit_streaming_refusal(request, checks, "streaming-envelope", error),
    };
    checkpoint!("sync-staging");
    if let Err(error) = output.sync_all() {
        return emit_streaming_refusal(request, checks,
            "sync-staging",
            format!("sync {}: {error}", staging_guard.path().display()),
        );
    }
    drop(output);
    checkpoint!("inspect-staging");
    let staged_len = match fs::metadata(staging_guard.path()) {
        Ok(metadata) => metadata.len(),
        Err(error) => {
            return emit_streaming_refusal(request, checks,
                "inspect-staging",
                format!("stat {}: {error}", staging_guard.path().display()),
            );
        }
    };
    if staged_len != written.file_len {
        return emit_streaming_refusal(request, checks,
            "inspect-staging",
            format!(
                "staging length mismatch: expected={} observed={staged_len}",
                written.file_len
            ),
        );
    }
    let reloaded = match FnlpqRangeReader::open_with_checkpoint(staging_guard.path(), || checks.cancellation()) {
        Ok(artifact) => artifact,
        Err(error) => return emit_streaming_refusal(request, checks, "reload-staging", error),
    };
    if let Err(error) = verify_reloaded_conversion(&reloaded, prepared, &plan, &written) {
        return emit_streaming_refusal(request, checks, "reload-staging", error);
    }
    if let Err(error) = verify_staged_file_digests(&reloaded, &written, checks) {
        return emit_streaming_refusal(request, checks, "digest-staging", error);
    }
    drop(reloaded);
    if let Err(error) = publish_explicit_conversion_stage(staging_guard.path(), &request.output, checks) {
        return emit_streaming_refusal(request, checks, "publish-explicit-output", error);
    }
    // Publish succeeded: the staging file is now read-only and hard-linked
    // to the final destination. Take the path out of the guard so the
    // forensic copy survives; the guard's drop becomes a no-op.
    let staging_path = staging_guard.take();
    checkpoint!("publish-explicit-output");
    let receipt = match write_conversion_receipt_sidecar(
        request,
        prepared,
        &plan,
        &written,
        checks,
    ) {
        Ok(value) => value,
        Err(error) => return emit_streaming_refusal(request, checks, "receipt", error),
    };
    checkpoint!("receipt");
    eprintln!(
        "CONVERT STAGE=receipt RESULT=PASS destination={} staging-receipt={} receipt-sha256={}",
        receipt.destination.display(),
        receipt.staging_path.as_ref().map_or_else(
            || "none".to_owned(),
            |path| path.display().to_string(),
        ),
        receipt.sha256,
    );
    emit_convert_robot_stage(request, "receipt", "PASS");
    emit_converted_unqualified(
        request,
        checks,
        Some(&staging_path),
        prepared,
        &written,
        &receipt,
    )
}

/// Prove that the checked staged artifact is the exact envelope planned from
/// this sealed source closure before any receipt or final-path entry exists.
/// Range open has recomputed logical tensors/model, scales, packing and license
/// identities with bounded scratch; reload never retains the artifact image.
fn verify_reloaded_conversion(
    reloaded: &FnlpqRangeReader,
    prepared: &PreparedConversionInput,
    plan: &StreamingEnvelopePlan,
    written: &StreamedFnlpq,
) -> Result<(), String> {
    let expected_license_bundle_sha256 = hex_lower(&written.license_bundle_sha256);
    for (field, observed, expected) in [
        (
            "model-id",
            reloaded.model_id(),
            plan.input.model_id.as_str(),
        ),
        (
            "revision",
            reloaded.revision(),
            plan.input.revision.as_str(),
        ),
        (
            "recipe",
            reloaded.recipe_id(),
            plan.input.recipe_id.as_str(),
        ),
        (
            "source-root",
            reloaded.source_root_sha256(),
            prepared.source_root_sha256(),
        ),
        (
            "logical-model",
            reloaded.logical_model_sha256(),
            plan.input.logical_model_sha256.as_str(),
        ),
        (
            "license-bundle",
            reloaded.license_bundle_sha256(),
            expected_license_bundle_sha256.as_str(),
        ),
    ] {
        if observed != expected {
            return Err(format!(
                "reloaded {field} differs: expected={expected} observed={observed}"
            ));
        }
    }
    if reloaded.tensors().len() != plan.input.tensors.len()
        || reloaded.sections().len() != written.sections.len()
    {
        return Err(format!(
            "reloaded cardinality differs: tensors={}/{} sections={}/{}",
            reloaded.tensors().len(),
            plan.input.tensors.len(),
            reloaded.sections().len(),
            written.sections.len(),
        ));
    }
    for expected in &plan.input.tensors {
        let Some(observed) = reloaded
            .tensors()
            .iter()
            .find(|candidate| candidate.name == expected.name)
        else {
            return Err(format!("reloaded tensor is absent: {}", expected.name));
        };
        if observed.shape != expected.shape
            || observed.quantization != expected.quantization
            || observed.canonical_logical_sha256 != expected.canonical_logical_sha256
        {
            return Err(format!(
                "reloaded tensor reconstruction differs: {}",
                expected.name
            ));
        }
    }
    reloaded
        .select_packing(ArchTarget::Generic)
        .map_err(|error| format!("reloaded generic packing is absent: {error}"))?;
    Ok(())
}

/// Retain an existing explicit artifact for a bounded, read-only canonical
/// replay. A receipt without its artifact cannot authorize a new conversion.
/// Final publication still uses no-clobber hard links.
fn inspect_conversion_destinations(destination: &Path) -> Result<Option<fs::File>, String> {
    let artifact = open_existing_conversion_file(destination)?;
    let receipt = conversion_receipt_path(destination)?;
    let existing_receipt = open_existing_conversion_file(&receipt)?;
    if artifact.is_none() && existing_receipt.is_some() {
        return Err(format!(
            "conversion receipt exists without its artifact: {}",
            receipt.display()
        ));
    }
    Ok(artifact)
}

/// These explicit-output paths belong to a stable, caller-controlled
/// workspace. Descriptor/path checks detect observed replacement; they do not
/// establish hostile-root or managed-cache transaction authority.
fn open_existing_conversion_file(path: &Path) -> Result<Option<fs::File>, String> {
    let path_metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!("inspect existing conversion file {}: {error}", path.display()));
        }
    };
    if path_metadata.file_type().is_symlink() || !path_metadata.is_file() {
        return Err(format!("existing conversion path is not a regular non-symlink file: {}", path.display()));
    }
    let file = fs::File::open(path)
        .map_err(|error| format!("open existing conversion file {}: {error}", path.display()))?;
    let held_metadata = file.metadata()
        .map_err(|error| format!("inspect held conversion file {}: {error}", path.display()))?;
    if !same_conversion_file(&held_metadata, &path_metadata) {
        return Err(format!("conversion file changed while opening: {}", path.display()));
    }
    Ok(Some(file))
}

fn same_conversion_file(held: &fs::Metadata, observed: &fs::Metadata) -> bool {
    if !held.is_file() || !observed.is_file() || held.len() != observed.len() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        held.dev() == observed.dev() && held.ino() == observed.ino()
    }
    #[cfg(not(unix))]
    {
        // Portable std does not expose a stable file identity. The explicit
        // caller-controlled workspace must remain stable during conversion.
        true
    }
}

fn check_conversion_file(file: &fs::File, path: &Path, expected_len: u64) -> Result<(), String> {
    let held = file.metadata()
        .map_err(|error| format!("inspect held conversion file {}: {error}", path.display()))?;
    let observed = fs::symlink_metadata(path)
        .map_err(|error| format!("reinspect conversion path {}: {error}", path.display()))?;
    if observed.file_type().is_symlink()
        || held.len() != expected_len
        || !same_conversion_file(&held, &observed)
    {
        return Err(format!("conversion file changed during verification: {}", path.display()));
    }
    Ok(())
}

/// A writer-shaped read-only sink. It compares the canonical writer's bytes
/// with the held artifact using fixed scratch, without making another
/// model-sized output or trusting a sidecar's claimed identity.
struct ConversionReplay<'a> {
    file: &'a mut fs::File,
    scratch: [u8; 64 * 1024],
    compared: u64,
}

impl<'a> ConversionReplay<'a> {
    fn new(file: &'a mut fs::File) -> Result<Self, String> {
        file.seek(SeekFrom::Start(0))
            .map_err(|error| format!("rewind existing conversion file: {error}"))?;
        Ok(Self {
            file,
            scratch: [0; 64 * 1024],
            compared: 0,
        })
    }

    fn finish(self, expected_len: u64) -> Result<(), String> {
        let actual_len = self.file.metadata()
            .map_err(|error| format!("inspect replayed conversion file: {error}"))?.len();
        let mut extra = [0_u8; 1];
        let trailing = self.file.read(&mut extra)
            .map_err(|error| format!("check replayed conversion EOF: {error}"))?;
        if self.compared != expected_len || actual_len != expected_len || trailing != 0 {
            return Err(format!(
                "existing conversion length differs: expected={expected_len} compared={} observed={actual_len}",
                self.compared,
            ));
        }
        Ok(())
    }
}

impl Write for ConversionReplay<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        for expected in bytes.chunks(self.scratch.len()) {
            let observed = &mut self.scratch[..expected.len()];
            self.file.read_exact(observed)?;
            if observed != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("existing conversion artifact differs near byte {}", self.compared),
                ));
            }
            self.compared = self.compared.checked_add(expected.len() as u64)
                .ok_or_else(|| io::Error::other("conversion replay byte count overflow"))?;
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn replay_conversion_artifact(
    file: &mut fs::File,
    input: &FnlpqStreamingInput,
    checks: &ConversionCheckpoints<'_>,
    emit_section: impl FnMut(&StreamingSection, &mut dyn Write) -> Result<(), FnlpqWriteError>,
) -> Result<StreamedFnlpq, String> {
    checks.check_string()?;
    let mut replay = ConversionReplay::new(file)?;
    let written = write_streaming(input, &mut ConversionWriter { output: &mut replay, checks }, emit_section)
        .map_err(|error| format!("replay canonical conversion: {error}"))?;
    // The writer hashes only bytes accepted by this exact comparison. The
    // EOF check excludes a longer file with an otherwise perfect prefix.
    replay.finish(written.file_len)?;
    checks.check_string()?;
    Ok(written)
}

/// Derive a deterministic sibling staging name.  It is deliberately distinct
/// from the requested final output, so any refusal leaves evidence only at
/// the retained staging path rather than a partial final artifact path.
fn conversion_staging_path(destination: &Path, attempt: u16) -> Result<PathBuf, String> {
    let name = destination
        .file_name()
        .ok_or_else(|| format!("final output has no file name: {}", destination.display()))?;
    let mut staging_name = OsString::from(".");
    staging_name.push(name);
    staging_name.push(format!(".fnlpq-stage.{attempt}"));
    Ok(destination.with_file_name(staging_name))
}

/// Derive the canonical machine-readable receipt path beside an explicit
/// `.fnlpq` output without changing the output file's authority name.
fn conversion_receipt_path(destination: &Path) -> Result<PathBuf, String> {
    let name = destination
        .file_name()
        .ok_or_else(|| format!("final output has no file name: {}", destination.display()))?;
    let mut receipt_name = OsString::from(name);
    receipt_name.push(".receipt.json");
    Ok(destination.with_file_name(receipt_name))
}

fn conversion_receipt_staging_path(destination: &Path, attempt: u16) -> Result<PathBuf, String> {
    let name = destination
        .file_name()
        .ok_or_else(|| format!("receipt output has no file name: {}", destination.display()))?;
    let mut staging_name = OsString::from(".");
    staging_name.push(name);
    staging_name.push(format!(".receipt-stage.{attempt}"));
    Ok(destination.with_file_name(staging_name))
}

/// Create one hidden, same-directory, non-replacing explicit-output stage.
///
/// This is intentionally limited to `fnlp convert -o PATH`: cache activation
/// continues to require the separate ratified model-root transaction.
fn create_conversion_stage(destination: &Path, checks: &ConversionCheckpoints<'_>) -> Result<(PathBuf, fs::File), String> {
    for attempt in 0..=u16::MAX {
        checks.check_string()?;
        let stage = conversion_staging_path(destination, attempt)?;
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)
        {
            Ok(file) => return Ok((stage, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!("create staging {}: {error}", stage.display()));
            }
        }
    }
    Err(format!(
        "no unused hidden staging name remains beside {}",
        destination.display()
    ))
}

/// Create a hidden, no-clobber receipt stage adjacent to the final receipt.
fn create_conversion_receipt_stage(destination: &Path, checks: &ConversionCheckpoints<'_>) -> Result<(PathBuf, fs::File), String> {
    for attempt in 0..=u16::MAX {
        checks.check_string()?;
        let stage = conversion_receipt_staging_path(destination, attempt)?;
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)
        {
            Ok(file) => return Ok((stage, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "create receipt staging {}: {error}",
                    stage.display()
                ));
            }
        }
    }
    Err(format!(
        "no unused hidden receipt staging name remains beside {}",
        destination.display()
    ))
}

/// Publish a reloaded explicit output without replacing an existing path.
/// The retained stage remains as a read-only forensic sibling; managed-cache
/// activation never calls this function.
fn publish_explicit_conversion_stage(stage: &Path, destination: &Path,
    checks: &ConversionCheckpoints<'_>) -> Result<(), String> {
    checks.check_string()?;
    let mut permissions = fs::metadata(stage)
        .map_err(|error| format!("stat staged artifact {}: {error}", stage.display()))?
        .permissions();
    permissions.set_readonly(true);
    checks.check_string()?;
    fs::set_permissions(stage, permissions).map_err(|error| {
        format!(
            "make staged artifact read-only {}: {error}",
            stage.display()
        )
    })?;
    checks.check_string()?;
    // After a successful link the caller immediately disarms the staging
    // guard, then polls again. Cancellation must never roll back publication.
    fs::hard_link(stage, destination).map_err(|error| {
        format!(
            "publish {} to previously absent {}: {error}",
            stage.display(),
            destination.display(),
        )
    })
}

struct WrittenConversionReceipt {
    destination: PathBuf,
    staging_path: Option<PathBuf>,
    sha256: String,
    reused: bool,
}

/// Construct the typed conversion receipt from the completed explicit-output
/// conversion facts, then write its canonical sidecar after artifact publish.
fn write_conversion_receipt_sidecar(
    request: &ConvertRequest,
    prepared: &PreparedConversionInput,
    plan: &StreamingEnvelopePlan,
    written: &StreamedFnlpq,
    checks: &ConversionCheckpoints<'_>,
) -> Result<WrittenConversionReceipt, String> {
    checks.check_string()?;
    let preflight = prepared
        .preflight(written.file_len, DEFAULT_PANEL_BYTES, 0, 0, 0)
        .map_err(|error| format!("receipt preflight: {error}"))?;
    let peak_rss_cap_bytes = preflight
        .peak_rss
        .total_bytes()
        .map_err(|error| format!("receipt peak-rss formula: {error}"))?;
    preflight
        .peak_rss
        .enforce(peak_rss_cap_bytes)
        .map_err(|error| format!("receipt peak-rss enforcement: {error}"))?;
    let receipt = ConversionReceipt {
        receipt_schema: CONVERSION_RECEIPT_SCHEMA.to_owned(),
        model_id: plan.input.model_id.clone(),
        model_revision: PINNED_REVISION.to_owned(),
        artifact_format: CONVERSION_ARTIFACT_FORMAT.to_owned(),
        source_manifest_sha256: PINNED_SOURCE_MANIFEST_SHA256.to_owned(),
        target_arch: request.arch.as_str().to_owned(),
        source_root_sha256: prepared.source_root_sha256().to_owned(),
        census_sha256: prepared.census_sha256().to_owned(),
        logical_model_sha256: plan.input.logical_model_sha256.clone(),
        converter_commit: request.converter_commit.clone(),
        recipe_id: plan.input.recipe_id.clone(),
        rounding_id: PORTABLE_QUANT_V1.to_owned(),
        packing_id: GENERIC_PACKING_V1.to_owned(),
        measured_peak_rss_bytes: peak_rss_cap_bytes,
        measured_scratch_bytes: DEFAULT_PANEL_BYTES,
        peak_rss_cap_bytes,
        final_disk_bytes: preflight.final_disk_bytes,
        measured_disk_bytes: written.file_len,
        output_len: written.file_len,
        fnlpq_file_sha256: hex_lower(&written.fnlpq_file_sha256),
        fnlpq_framed_sha256: hex_lower(&written.fnlpq_framed_sha256),
        license_bundle_sha256: hex_lower(&written.license_bundle_sha256),
    };
    write_canonical_receipt_sidecar(&request.output, &receipt, checks)
}

/// Write the canonical receipt beside a published explicit output, then prove
/// the retained sidecar still parses through the typed canonical boundary.
fn write_canonical_receipt_sidecar(
    output: &Path,
    receipt: &ConversionReceipt,
    checks: &ConversionCheckpoints<'_>,
) -> Result<WrittenConversionReceipt, String> {
    checks.check_string()?;
    let json = receipt
        .canonical_json()
        .map_err(|error| format!("serialize conversion receipt: {error}"))?;
    checks.check_string()?;
    let destination = conversion_receipt_path(output)?;
    if let Some(mut existing) = open_existing_conversion_file(&destination)? {
        let mut replay = ConversionReplay::new(&mut existing)?;
        ConversionWriter { output: &mut replay, checks }.write_all(json.as_bytes())
            .map_err(|error| format!("existing conversion receipt differs: {error}"))?;
        replay.finish(json.len() as u64)?;
        check_conversion_file(&existing, &destination, json.len() as u64)?;
        let sha256 = hex_lower(&Sha256::digest(json.as_bytes()));
        checks.check_string()?;
        return Ok(WrittenConversionReceipt {
            destination,
            staging_path: None,
            sha256,
            reused: true,
        });
    }
    checks.check_string()?;
    let (staging_path, mut file) = create_conversion_receipt_stage(&destination, checks)?;
    // The cleanup guard owns the path; on any early return the staged
    // receipt is unlinked. After a successful publish we transfer the path
    // out of the guard so the forensic copy survives.
    let receipt_guard = ConversionStagingGuard::new(staging_path);
    ConversionWriter { output: &mut file, checks }.write_all(json.as_bytes()).map_err(|error| {
        format!(
            "write staged receipt {}: {error}",
            receipt_guard.path().display()
        )
    })?;
    checks.check_string()?;
    file.sync_all().map_err(|error| {
        format!(
            "sync staged receipt {}: {error}",
            receipt_guard.path().display()
        )
    })?;
    drop(file);
    checks.check_string()?;
    let reloaded = fs::read(receipt_guard.path()).map_err(|error| {
        format!(
            "read staged receipt {}: {error}",
            receipt_guard.path().display()
        )
    })?;
    checks.check_string()?;
    let reloaded = std::str::from_utf8(&reloaded).map_err(|error| {
        format!(
            "decode staged receipt {}: {error}",
            receipt_guard.path().display()
        )
    })?;
    let parsed = ConversionReceipt::parse_canonical_json(reloaded).map_err(|error| {
        format!(
            "parse staged receipt {}: {error}",
            receipt_guard.path().display()
        )
    })?;
    if &parsed != receipt {
        return Err(format!(
            "reloaded receipt differs from canonical serialization: {}",
            receipt_guard.path().display()
        ));
    }
    let sha256 = hex_lower(&Sha256::digest(json.as_bytes()));
    publish_explicit_conversion_stage(receipt_guard.path(), &destination, checks)?;
    // Publish succeeded: the receipt staging is now read-only and
    // hard-linked to the canonical receipt path. Take the path out of the
    // guard so the forensic copy survives.
    let staging_path = receipt_guard.take();
    checks.check_string()?;
    Ok(WrittenConversionReceipt {
        destination,
        staging_path: Some(staging_path),
        sha256,
        reused: false,
    })
}

/// Recompute both emitted digests on the checked handle before publishing.
fn verify_staged_file_digests(
    reloaded: &FnlpqRangeReader,
    written: &StreamedFnlpq,
    checks: &ConversionCheckpoints<'_>,
) -> Result<(), String> {
    let observed = reloaded.file_digests_with_checkpoint(|| checks.cancellation())
        .map_err(|error| format!("hash reloaded artifact: {error}"))?;
    if observed.fnlpq_file_sha256 != written.fnlpq_file_sha256 {
        return Err("reloaded fnlpq_file_sha256 differs from emitted bytes".to_owned());
    }
    if observed.fnlpq_framed_sha256 != written.fnlpq_framed_sha256 {
        return Err("reloaded fnlpq_framed_sha256 differs from emitted bytes".to_owned());
    }
    checks.check_string()?;
    Ok(())
}

/// Report a real explicit-output conversion without conflating it with cache
/// activation or qualification.  Receipt/reconstruction remains a separate
/// conversion milestone and is intentionally not implied by this line.
fn emit_converted_unqualified(
    request: &ConvertRequest,
    checks: &ConversionCheckpoints<'_>,
    staging_output: Option<&Path>,
    prepared: &PreparedConversionInput,
    written: &StreamedFnlpq,
    receipt: &WrittenConversionReceipt,
) -> ExitCode {
    if let Err(error) = checks.check() {
        return emit_streaming_refusal(request, checks, "completion", error);
    }
    eprintln!(
        "CONVERT RESULT=PASS stage=explicit-output destination={} staging-artifact={} artifact-reused={} receipt={} staging-receipt={} receipt-reused={} receipt-sha256={} source-root-sha256={} census-sha256={} tensors={} fnlpq-file-sha256={} fnlpq-framed-sha256={} artifact-bytes={} staging-bytes={} license-bundle-sha256={} reload=PASS status=converted-not-qualified cache-activation=NOT-ATTEMPTED",
        request.output.display(),
        staging_output.map_or_else(|| "none".to_owned(), |path| path.display().to_string()),
        staging_output.is_none(),
        receipt.destination.display(),
        receipt.staging_path.as_ref().map_or_else(|| "none".to_owned(), |path| path.display().to_string()),
        receipt.reused,
        receipt.sha256,
        prepared.source_root_sha256(),
        prepared.census_sha256(),
        prepared.tensor_count(),
        hex_lower(&written.fnlpq_file_sha256),
        hex_lower(&written.fnlpq_framed_sha256),
        written.file_len,
        if staging_output.is_some() { written.file_len } else { 0 },
        hex_lower(&written.license_bundle_sha256),
    );
    ExitCode::SUCCESS
}
fn emit_streaming_refusal(
    request: &ConvertRequest,
    checks: &ConversionCheckpoints<'_>,
    stage: &str,
    error: impl std::fmt::Display,
) -> ExitCode {
    if let Some(cause) = checks.cancellation() {
        let reason = format!("conversion cancelled: {cause:?}");
        eprintln!("CONVERT RESULT=FAIL stage={stage} reason={reason}");
        if request.robot {
            let _ = robot::write_convert_stage_event(&mut io::stdout().lock(),
                &RobotConvertStageEvent::new(stage, "FAIL")
                    .with_source(request.source_dir.display().to_string())
                    .with_source_manifest(request.source_manifest.display().to_string())
                    .with_destination(request.output.display().to_string()).with_reason(reason));
        }
        return conversion_cancellation_code(cause).as_process_exit();
    }
    eprintln!("CONVERT RESULT=FAIL stage={stage} reason={error}");
    if request.robot {
        let _ = robot::write_convert_stage_event(
            &mut io::stdout().lock(),
            &RobotConvertStageEvent::new(stage, "FAIL")
                .with_source(request.source_dir.display().to_string())
                .with_source_manifest(request.source_manifest.display().to_string())
                .with_destination(request.output.display().to_string())
                .with_reason(error.to_string()),
        );
    }
    ErrorCode::ArtifactIntegrityOrFormatOrVersion.as_process_exit()
}
struct MaterializedSources<'a> {
    // These borrow the prepared source snapshot so the envelope planner does
    // not create a second tokenizer/config/template resident copy.
    model_config: &'a [u8],
    tokenizer_model: &'a [u8],
    tokenizer_config: &'a [u8],
    chat_template: &'a [u8],
    license_bundle: Vec<u8>,
}

struct StreamingEnvelopePlan {
    input: FnlpqStreamingInput,
}

struct LogicalTensorFirstPass {
    input: TensorInput,
    scale_bytes: Vec<u8>,
    row_sum_bytes: Vec<u8>,
    hasher: LogicalTensorStreamingHasher,
}

impl LogicalTensorFirstPass {
    fn new(
        entry: &TensorCensusEntry,
        layout: &crate::artifact::converter::GenericTensorLayout,
    ) -> Result<Self, String> {
        let shape = entry
            .shape
            .iter()
            .copied()
            .map(|dimension| {
                u32::try_from(dimension).map_err(|_| {
                    format!(
                        "tensor {} shape dimension {dimension} exceeds fnlpq v1 u32",
                        entry.name
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input = TensorInput {
            // The artifact authority is the frozen source-census name.  The
            // converter's internal route is a distinct implementation detail
            // and cannot replace this externally validated identity.
            name: layout.source_name.clone(),
            canonical_dtype: CanonicalDtype::Bf16,
            shape: shape.clone(),
            canonical_logical_sha256: String::new(),
            quantization: layout.quantization.clone(),
            data: SectionRange::new(GENERIC_PAYLOAD_SECTION, layout.data.offset, layout.data.len),
            scale: SectionRange::new(
                GENERIC_SCALES_SECTION,
                layout.scale.offset,
                layout.scale.len,
            ),
            row_sum: SectionRange::new(
                GENERIC_ROW_SUMS_SECTION,
                layout.row_sum.offset,
                layout.row_sum.len,
            ),
        };
        let hasher = LogicalTensorStreamingHasher::new(
            &input.name,
            "bf16",
            &input.shape,
            &input.quantization,
            layout.data.len,
            layout.scale.len,
            layout.row_sum.len,
        )
        .map_err(|error| format!("start logical tensor {}: {error}", entry.name))?;
        Ok(Self {
            input,
            scale_bytes: Vec::new(),
            row_sum_bytes: Vec::new(),
            hasher,
        })
    }

    fn append(&mut self, encoded: &GenericPanelBytes) -> Result<(), String> {
        self.hasher
            .write_data(&encoded.data)
            .map_err(|error| format!("append logical payload: {error}"))?;
        self.scale_bytes.extend_from_slice(&encoded.scales);
        self.row_sum_bytes.extend_from_slice(&encoded.row_sums);
        Ok(())
    }

    fn finish(mut self) -> Result<(TensorInput, [u8; 32]), String> {
        self.hasher
            .write_scale(&self.scale_bytes)
            .map_err(|error| format!("append logical scales: {error}"))?;
        self.hasher
            .write_row_sum(&self.row_sum_bytes)
            .map_err(|error| format!("append logical row sums: {error}"))?;
        let digest = self
            .hasher
            .finish()
            .map_err(|error| format!("finish logical tensor: {error}"))?;
        self.input.canonical_logical_sha256 = hex_lower(&digest);
        Ok((self.input, digest))
    }
}

fn read_materialized_sources(
    prepared: &PreparedConversionInput,
) -> Result<MaterializedSources<'_>, String> {
    let verified = prepared.materialized_sources();
    Ok(MaterializedSources {
        model_config: &verified.model_config,
        tokenizer_model: &verified.tokenizer_model,
        tokenizer_config: &verified.tokenizer_config,
        chat_template: &verified.chat_template,
        license_bundle: crate::artifact::package::encode_license_bundle(EMBEDDED_LICENSE_FILES),
    })
}

fn build_streaming_envelope_plan(
    prepared: &PreparedConversionInput,
    generic: &GenericPayloadPlan,
    materialized: &MaterializedSources<'_>,
    checks: &ConversionCheckpoints<'_>,
) -> Result<StreamingEnvelopePlan, String> {
    checks.check_string()?;
    validate_generic_tensor_authorities(generic)?;
    prepared
        .revalidate_retained_shards_with_checkpoint(|| checks.cancellation())
        .map_err(|error| format!("revalidate retained source shards: {error}"))?;
    let (mut tensors, payload_sha256, scales_sha256, row_sums_sha256) =
        first_pass_generic_identities(prepared, generic, checks)?;
    tensors.sort_by(|left, right| left.0.name.as_bytes().cmp(right.0.name.as_bytes()));
    let tensor_digests = tensors
        .iter()
        .map(|(_, digest)| *digest)
        .collect::<Vec<_>>();
    let logical_model_sha256 = logical_model_sha256(
        "Nanbeige4.2-3B",
        crate::artifact::converter::PINNED_REVISION,
        &tensor_digests,
        &[
            ("model_config", materialized.model_config),
            ("tokenizer_model", materialized.tokenizer_model),
            ("tokenizer_config", materialized.tokenizer_config),
            ("chat_template", materialized.chat_template),
        ],
    )
    .map_err(|error| format!("logical model identity: {error}"))?;
    let license_bundle_sha256 = framed_sha256(
        digest_domain::LICENSE_BUNDLE,
        &[materialized.license_bundle.as_slice()],
    )
    .map_err(|error| format!("license bundle identity: {error}"))?;
    let sections = vec![
        streaming_section(
            GENERIC_PAYLOAD_SECTION,
            SectionKind::GenericTensorPayload,
            generic.payload_bytes,
            64,
            payload_sha256,
        ),
        streaming_section(
            GENERIC_SCALES_SECTION,
            SectionKind::GenericTensorScales,
            generic.scale_bytes,
            8,
            scales_sha256,
        ),
        streaming_section(
            GENERIC_ROW_SUMS_SECTION,
            SectionKind::GenericTensorRowSums,
            generic.row_sum_bytes,
            8,
            row_sums_sha256,
        ),
        streaming_small_section(
            TOKENIZER_MODEL_SECTION,
            SectionKind::TokenizerModel,
            32,
            materialized.tokenizer_model,
        )?,
        streaming_small_section(
            MODEL_CONFIG_SECTION,
            SectionKind::ModelConfig,
            8,
            materialized.model_config,
        )?,
        streaming_small_section(
            TOKENIZER_CONFIG_SECTION,
            SectionKind::TokenizerConfig,
            8,
            materialized.tokenizer_config,
        )?,
        streaming_small_section(
            CHAT_TEMPLATE_SECTION,
            SectionKind::ChatTemplate,
            8,
            materialized.chat_template,
        )?,
        streaming_small_section(
            LICENSE_BUNDLE_SECTION,
            SectionKind::LicenseBundle,
            16,
            &materialized.license_bundle,
        )?,
    ];
    checks.check_string()?;
    Ok(StreamingEnvelopePlan {
        input: FnlpqStreamingInput {
            model_id: "Nanbeige4.2-3B".to_owned(),
            revision: crate::artifact::converter::PINNED_REVISION.to_owned(),
            recipe_id: crate::artifact::converter::PINNED_CONVERSION_RECIPE.to_owned(),
            source_root_sha256: prepared.source_root_sha256().to_owned(),
            logical_model_sha256: hex_lower(&logical_model_sha256),
            sections,
            tensors: tensors.into_iter().map(|(tensor, _)| tensor).collect(),
            packing_sets: vec![PackingSetInput {
                id: "generic".to_owned(),
                target: ArchTarget::Generic,
                section_names: vec![
                    GENERIC_PAYLOAD_SECTION.to_owned(),
                    GENERIC_SCALES_SECTION.to_owned(),
                    GENERIC_ROW_SUMS_SECTION.to_owned(),
                ],
            }],
            license_bundle_sha256,
        },
    })
}

/// Check every converter-planned logical name before opening safetensor
/// shards.  The writer repeats this validation defensively, but discovery at
/// that point would waste a complete model traversal on a malformed header.
fn validate_generic_tensor_authorities(generic: &GenericPayloadPlan) -> Result<(), String> {
    for layout in &generic.tensors {
        validate_authority_identifier("tensor.name", &layout.source_name)
            .map_err(|error| format!("invalid planned tensor {}: {error}", layout.source_name))?;
    }
    Ok(())
}

fn streaming_section(
    name: &str,
    kind: SectionKind,
    stored_len: u64,
    alignment: u64,
    stored_sha256: [u8; 32],
) -> StreamingSection {
    StreamingSection {
        name: name.to_owned(),
        kind,
        stored_len,
        alignment,
        stored_sha256,
    }
}

fn streaming_small_section(
    name: &str,
    kind: SectionKind,
    alignment: u64,
    bytes: &[u8],
) -> Result<StreamingSection, String> {
    let stored_len =
        u64::try_from(bytes.len()).map_err(|_| format!("{name} length does not fit u64"))?;
    let stored_sha256 = framed_sha256(digest_domain::SECTION, &[name.as_bytes(), bytes])
        .map_err(|error| format!("{name} section identity: {error}"))?;
    Ok(streaming_section(
        name,
        kind,
        stored_len,
        alignment,
        stored_sha256,
    ))
}

/// Traverse every bounded source panel once to bind the planned Generic
/// section bytes and every logical tensor identity before the envelope writer
/// can create an artifact.
fn first_pass_generic_identities(
    prepared: &PreparedConversionInput,
    generic: &GenericPayloadPlan,
    checks: &ConversionCheckpoints<'_>,
) -> Result<(Vec<(TensorInput, [u8; 32])>, [u8; 32], [u8; 32], [u8; 32]), String> {
    checks.check_string()?;
    let (census, routes, panels) = prepared
        .checked_plan_parts()
        .map_err(|error| format!("validate prepared conversion plan: {error}"))?;
    if census.len() != generic.tensors.len() {
        return Err(format!(
            "streaming plan count mismatch: census={} routes={} panels={} generic={}",
            census.len(),
            routes.len(),
            panels.len(),
            generic.tensors.len(),
        ));
    }
    let mut payload = StreamingSectionHasher::new(GENERIC_PAYLOAD_SECTION, generic.payload_bytes)
        .map_err(|error| format!("start generic payload identity: {error}"))?;
    let mut scales = StreamingSectionHasher::new(GENERIC_SCALES_SECTION, generic.scale_bytes)
        .map_err(|error| format!("start generic scales identity: {error}"))?;
    let mut row_sums = StreamingSectionHasher::new(GENERIC_ROW_SUMS_SECTION, generic.row_sum_bytes)
        .map_err(|error| format!("start generic row-sums identity: {error}"))?;
    let mut tensors = Vec::with_capacity(generic.tensors.len());

    for index in 0..census.len() {
        checks.check_string()?;
        let entry = &census[index];
        let route = &routes[index];
        let panel_plan = &panels[index];
        let layout = &generic.tensors[index];
        validate_generic_layout(entry, route, layout)?;
        let mut tensor = LogicalTensorFirstPass::new(entry, layout)?;
        stream_routed_bf16_panels(
            std::slice::from_ref(entry),
            std::slice::from_ref(route),
            std::slice::from_ref(panel_plan),
            |source_entry, panel| {
                checks.check()?;
                let result = prepared.read_verified_panel(&source_entry.name, panel);
                checks.check()?;
                result
            },
            |source_entry, source_route, panel, source_bf16, decoded_f32| {
                checks.check()?;
                let encoded = encode_streaming_panel(
                    source_entry,
                    source_route,
                    panel,
                    source_bf16,
                    decoded_f32,
                )?;
                checks.check()?;
                payload.write(&encoded.data).map_err(|error| {
                    first_pass_write_error(source_entry, "generic payload", error)
                })?;
                scales.write(&encoded.scales).map_err(|error| {
                    first_pass_write_error(source_entry, "generic scales", error)
                })?;
                row_sums.write(&encoded.row_sums).map_err(|error| {
                    first_pass_write_error(source_entry, "generic row sums", error)
                })?;
                tensor
                    .append(&encoded)
                    .map_err(|detail| ConverterError::PipelinePlanAlignment {
                        tensor: source_entry.name.clone(),
                        detail,
                    })?;
                checks.check()
            },
        )
        .map_err(|error| format!("first pass tensor {}: {error}", entry.name))?;
        tensors.push(tensor.finish()?);
    }
    checks.check_string()?;
    Ok((
        tensors,
        payload
            .finish()
            .map_err(|error| format!("finish generic payload identity: {error}"))?,
        scales
            .finish()
            .map_err(|error| format!("finish generic scales identity: {error}"))?,
        row_sums
            .finish()
            .map_err(|error| format!("finish generic row-sums identity: {error}"))?,
    ))
}

fn validate_generic_layout(
    entry: &TensorCensusEntry,
    route: &crate::artifact::converter::TensorRoute,
    layout: &crate::artifact::converter::GenericTensorLayout,
) -> Result<(), String> {
    if layout.source_name != entry.name
        || layout.internal_name != route.internal_name
        || layout.stage != route.stage
        || layout.shape != entry.shape
    {
        return Err(format!(
            "generic layout disagrees with prepared route for {}: source={} internal={} stage={} shape={:?}",
            entry.name,
            layout.source_name,
            layout.internal_name,
            layout.stage.as_str(),
            layout.shape,
        ));
    }
    Ok(())
}

fn first_pass_write_error(
    entry: &TensorCensusEntry,
    section: &str,
    error: FnlpqWriteError,
) -> ConverterError {
    ConverterError::PipelinePlanAlignment {
        tensor: entry.name.clone(),
        detail: format!("{section} first-pass identity: {error}"),
    }
}

fn encode_streaming_panel(
    entry: &TensorCensusEntry,
    route: &crate::artifact::converter::TensorRoute,
    panel: RowPanel,
    source_bf16: &[u8],
    decoded_f32: &[f32],
) -> Result<GenericPanelBytes, ConverterError> {
    let RowPanel::Rows { row_count, .. } = panel else {
        return Err(ConverterError::PipelinePlanAlignment {
            tensor: entry.name.clone(),
            detail: "streaming conversion received whole-tensor panel".to_owned(),
        });
    };
    let rows = usize::try_from(row_count).map_err(|_| ConverterError::Arithmetic {
        invariant: "streaming panel row count to usize",
    })?;
    let columns = entry
        .shape
        .iter()
        .skip(1)
        .try_fold(1_u64, |product, dimension| {
            product
                .checked_mul(*dimension)
                .ok_or(ConverterError::Arithmetic {
                    invariant: "streaming panel column count",
                })
        })?;
    let columns = usize::try_from(columns).map_err(|_| ConverterError::Arithmetic {
        invariant: "streaming panel column count to usize",
    })?;
    encode_generic_panel(route.stage, source_bf16, decoded_f32, rows, columns)
        .map_err(ConverterError::Quantize)
}

/// Emit precisely one planned canonical section during the second traversal.
/// Generic sections are replayed independently because v1 stores each
/// section contiguously; all byte identities were fixed in the first pass.
fn emit_streaming_section(
    source_dir: &Path,
    prepared: &PreparedConversionInput,
    generic: &GenericPayloadPlan,
    materialized: &MaterializedSources<'_>,
    section: &StreamingSection,
    sink: &mut dyn Write,
    checks: &ConversionCheckpoints<'_>,
) -> Result<(), FnlpqWriteError> {
    match (section.kind, section.name.as_str()) {
        (SectionKind::GenericTensorPayload, GENERIC_PAYLOAD_SECTION) => emit_generic_section(
            source_dir,
            prepared,
            generic,
            section,
            sink,
            GenericSection::Payload,
            checks,
        ),
        (SectionKind::GenericTensorScales, GENERIC_SCALES_SECTION) => emit_generic_section(
            source_dir,
            prepared,
            generic,
            section,
            sink,
            GenericSection::Scales,
            checks,
        ),
        (SectionKind::GenericTensorRowSums, GENERIC_ROW_SUMS_SECTION) => emit_generic_section(
            source_dir,
            prepared,
            generic,
            section,
            sink,
            GenericSection::RowSums,
            checks,
        ),
        (SectionKind::TokenizerModel, TOKENIZER_MODEL_SECTION) => {
            emit_materialized_section(section, materialized.tokenizer_model, sink, checks)
        }
        (SectionKind::ModelConfig, MODEL_CONFIG_SECTION) => {
            emit_materialized_section(section, materialized.model_config, sink, checks)
        }
        (SectionKind::TokenizerConfig, TOKENIZER_CONFIG_SECTION) => {
            emit_materialized_section(section, materialized.tokenizer_config, sink, checks)
        }
        (SectionKind::ChatTemplate, CHAT_TEMPLATE_SECTION) => {
            emit_materialized_section(section, materialized.chat_template, sink, checks)
        }
        (SectionKind::LicenseBundle, LICENSE_BUNDLE_SECTION) => {
            emit_materialized_section(section, &materialized.license_bundle, sink, checks)
        }
        _ => Err(FnlpqWriteError::StoredIdentity {
            section: section.name.clone(),
            expected: "one canonical conversion section name and kind".to_owned(),
            actual: format!("kind={:?}", section.kind),
        }),
    }
}

#[derive(Clone, Copy)]
enum GenericSection {
    Payload,
    Scales,
    RowSums,
}

fn emit_generic_section(
    source_dir: &Path,
    prepared: &PreparedConversionInput,
    generic: &GenericPayloadPlan,
    section: &StreamingSection,
    sink: &mut dyn Write,
    target: GenericSection,
    checks: &ConversionCheckpoints<'_>,
) -> Result<(), FnlpqWriteError> {
    let (census, routes, panels) =
        prepared
            .checked_plan_parts()
            .map_err(|error| FnlpqWriteError::StoredIdentity {
                section: section.name.clone(),
                expected: "validated prepared conversion plan".to_owned(),
                actual: error.to_string(),
            })?;
    if census.len() != generic.tensors.len() {
        return Err(FnlpqWriteError::StoredIdentity {
            section: section.name.clone(),
            expected: "prepared conversion arrays with equal lengths".to_owned(),
            actual: format!(
                "census={} routes={} panels={} generic={}",
                census.len(),
                routes.len(),
                panels.len(),
                generic.tensors.len(),
            ),
        });
    }
    let expected_len = match target {
        GenericSection::Payload => generic.payload_bytes,
        GenericSection::Scales => generic.scale_bytes,
        GenericSection::RowSums => generic.row_sum_bytes,
    };
    if section.stored_len != expected_len {
        return Err(FnlpqWriteError::StoredIdentity {
            section: section.name.clone(),
            expected: format!("{expected_len} planned bytes"),
            actual: format!("{} declared bytes", section.stored_len),
        });
    }
    let mut observed_len = 0_u64;
    for index in 0..census.len() {
        let entry = &census[index];
        let route = &routes[index];
        let panel_plan = &panels[index];
        validate_generic_layout(entry, route, &generic.tensors[index]).map_err(|detail| {
            FnlpqWriteError::Tensor {
                tensor: entry.name.clone(),
                reason: detail,
            }
        })?;
        stream_routed_bf16_panels(
            std::slice::from_ref(entry),
            std::slice::from_ref(route),
            std::slice::from_ref(panel_plan),
            |source_entry, panel| {
                checks.check()?;
                let result = prepared.read_verified_panel(&source_entry.name, panel);
                checks.check()?;
                result
            },
            |source_entry, source_route, panel, source_bf16, decoded_f32| {
                checks.check()?;
                let encoded = encode_streaming_panel(
                    source_entry,
                    source_route,
                    panel,
                    source_bf16,
                    decoded_f32,
                )?;
                checks.check()?;
                let bytes = match target {
                    GenericSection::Payload => encoded.data,
                    GenericSection::Scales => encoded.scales,
                    GenericSection::RowSums => encoded.row_sums,
                };
                for chunk in bytes.chunks(64 * 1024) {
                    checks.check()?;
                    let result = sink.write_all(chunk);
                    checks.check()?;
                    result.map_err(|error| ConverterError::Io {
                        path: source_dir.to_path_buf(),
                        operation: "write streaming generic section",
                        detail: error.to_string(),
                    })?;
                }
                let bytes_len =
                    u64::try_from(bytes.len()).map_err(|_| ConverterError::Arithmetic {
                        invariant: "streaming generic section bytes to u64",
                    })?;
                observed_len =
                    observed_len
                        .checked_add(bytes_len)
                        .ok_or(ConverterError::Arithmetic {
                            invariant: "streaming generic section observed bytes",
                        })?;
                Ok(())
            },
        )
        .map_err(|error| FnlpqWriteError::Io {
            operation: "replay verified generic section",
            detail: error.to_string(),
        })?;
        let completed = index + 1;
        if completed % EMISSION_PROGRESS_TENSOR_INTERVAL == 0 || completed == census.len() {
            eprintln!(
                "CONVERT STAGE=emission section={} tensors={}/{}",
                section.name,
                completed,
                census.len(),
            );
        }
    }
    if observed_len != expected_len {
        return Err(FnlpqWriteError::StoredIdentity {
            section: section.name.clone(),
            expected: format!("{expected_len} planned bytes"),
            actual: format!("{observed_len} replayed bytes"),
        });
    }
    Ok(())
}

fn emit_materialized_section(
    section: &StreamingSection,
    bytes: &[u8],
    sink: &mut dyn Write,
    checks: &ConversionCheckpoints<'_>,
) -> Result<(), FnlpqWriteError> {
    let observed_len = u64::try_from(bytes.len()).map_err(|_| FnlpqWriteError::Arithmetic {
        field: "materialized streaming section bytes",
    })?;
    if section.stored_len != observed_len {
        return Err(FnlpqWriteError::StoredIdentity {
            section: section.name.clone(),
            expected: format!("{} declared bytes", section.stored_len),
            actual: format!("{observed_len} materialized bytes"),
        });
    }
    ConversionWriter { output: sink, checks }.write_all(bytes).map_err(|error| FnlpqWriteError::Io {
        operation: "write materialized streaming section",
        detail: error.to_string(),
    })
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    output
}

fn emit_convert_refusal(error: ConverterError) -> ExitCode {
    eprintln!("CONVERT RESULT=FAIL stage=admission reason={error}");
    match error {
        ConverterError::InvalidConvertArgument { .. } => ErrorCode::Usage.as_process_exit(),
        _ => ErrorCode::ArtifactIntegrityOrFormatOrVersion.as_process_exit(),
    }
}

fn run_release_command(command: ReleaseSubcommand) -> ExitCode {
    match command {
        ReleaseSubcommand::PackageModel {
            artifact,
            staging_dir,
            logical_artifact_name,
            conversion_receipt,
            license_bundle_dir,
        } => match package_model(&PackageRequest {
            artifact,
            staging_dir,
            logical_artifact_name,
            conversion_receipt,
            license_bundle_dir,
        }) {
            Ok(report) => {
                eprintln!(
                    "RELEASE_PACKAGE RESULT=PASS staging_dir={} artifact_bytes={} artifact_sha256={} parts={}",
                    report.staging_dir.display(),
                    report.artifact_bytes,
                    report.artifact_sha256,
                    report.parts.len(),
                );
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("RELEASE_PACKAGE RESULT=FAIL reason={error}");
                ErrorCode::ArtifactIntegrityOrFormatOrVersion.as_process_exit()
            }
        },
        ReleaseSubcommand::CreateManifest { staging_dir, artifact, source_manifest, artifact_id, release_tag } => {
            let manifest = match crate::artifact::package::build_release_manifest(
                &staging_dir, &artifact, &source_manifest, &artifact_id, &release_tag,
            ) {
                Ok(manifest) => manifest,
                Err(error) => {
                    eprintln!("RELEASE_MANIFEST RESULT=FAIL reason={error}");
                    return ErrorCode::ArtifactIntegrityOrFormatOrVersion.as_process_exit();
                }
            };
            let bytes = match manifest.canonical_bytes() {
                Ok(bytes) => bytes,
                Err(error) => {
                    eprintln!("RELEASE_MANIFEST RESULT=FAIL reason={error}");
                    return ErrorCode::ArtifactIntegrityOrFormatOrVersion.as_process_exit();
                }
            };
            let mut out = io::stdout().lock();
            if let Err(error) = out.write_all(&bytes).and_then(|()| out.flush()) {
                eprintln!("RELEASE_MANIFEST RESULT=FAIL write={error}");
                return ErrorCode::Generic.as_process_exit();
            }
            eprintln!("RELEASE_MANIFEST RESULT=PASS release_manifest_sha256={} parts={}",
                crate::artifact::manifest::release_manifest_sha256(&bytes), manifest.parts.len());
            ExitCode::SUCCESS
        }
        ReleaseSubcommand::VerifyModelPackage { staging_dir } => {
            match verify_model_package(&staging_dir) {
                Ok(report) => {
                    eprintln!(
                        "RELEASE_VERIFY RESULT=PASS staging_dir={} artifact_bytes={} artifact_sha256={} parts={}",
                        report.staging_dir.display(),
                        report.artifact_bytes,
                        report.artifact_sha256,
                        report.parts.len(),
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("RELEASE_VERIFY RESULT=FAIL reason={error}");
                    ErrorCode::ArtifactIntegrityOrFormatOrVersion.as_process_exit()
                }
            }
        }
    }
}

fn run_schema_command_with_reader(
    command: SchemaSubcommand,
    schema_input: &mut impl BufRead,
) -> ExitCode {
    let (mode, path, document) = match command {
        SchemaSubcommand::Validate(options) => return options.run(schema_input, &mut io::stdout().lock(), &mut io::stderr().lock()),
        SchemaSubcommand::ValidateBatch(options) => return options.run(schema_input, &mut io::stdout().lock(), &mut io::stderr().lock()),
        SchemaSubcommand::Check { schema, source } => ("check", schema, source),
        SchemaSubcommand::Sample { schema, source } => ("sample", schema, source),
    };
    if path == Path::new("-") && document.as_deref() == Some(Path::new("-")) {
        eprintln!("SCHEMA mode={mode} RESULT=FAIL reason=schema-and-document-share-stdin");
        return ErrorCode::Usage.as_process_exit();
    }
    let limits = CompileLimits::default();
    let bytes = match read_schema_source_from(&path, schema_input, limits.max_schema_bytes) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!(
                "SCHEMA mode={mode} RESULT=FAIL pointer=$ keyword=none reason=input-read:{error}"
            );
            return ErrorCode::InputDecodeOrParse.as_process_exit();
        }
    };
    if bytes.len() > limits.max_schema_bytes {
        emit_schema_error(mode, &SchemaError::Resource {
            pointer: "$".to_owned(),
            reason: format!("schema exceeds schema cap {}", limits.max_schema_bytes),
        });
        return ErrorCode::SchemaOrRecipeCompile.as_process_exit();
    }
    let Ok(source) = std::str::from_utf8(&bytes) else {
        eprintln!("SCHEMA mode={mode} RESULT=FAIL pointer=$ keyword=none reason=input-read:invalid UTF-8");
        return ErrorCode::InputDecodeOrParse.as_process_exit();
    };
    if let Some(document) = document {
        return run_bound_schema(mode, source, &document, schema_input, limits);
    }
    let compiled = match compile_json_schema(source, limits) {
        Ok(compiled) => compiled,
        Err(error) => {
            emit_schema_error(mode, &error);
            return ErrorCode::SchemaOrRecipeCompile.as_process_exit();
        }
    };
    if mode == "sample" {
        match compiled.sample_json() {
            Ok(sample) => println!("{sample}"),
            Err(error) => {
                emit_schema_error(mode, &error);
                return ErrorCode::SchemaOrRecipeCompile.as_process_exit();
            }
        }
    }
    emit_schema_success(mode, &compiled);
    ExitCode::SUCCESS
}

fn run_bound_schema(mode: &str, schema: &str, document: &Path, input: &mut impl Read,
    limits: CompileLimits) -> ExitCode {
    use crate::grammar::runtime::{JsonProgram, SourceRuntimeLimits};
    use crate::textutil::{TextError, read_utf8};

    let source_limits = SourceRuntimeLimits::default();
    let cap = source_limits.index.max_source_bytes;
    let result = if document == Path::new("-") {
        read_utf8(input, cap)
    } else {
        crate::local_io::open_document(document).map_err(|_| TextError::InputRead)
            .and_then(|mut file| read_utf8(&mut file, cap))
    };
    let source = match result {
        Ok(source) => source,
        Err(error) => {
            eprintln!("SCHEMA mode={mode} RESULT=FAIL reason={error}");
            return match error {
                TextError::InputBudget | TextError::AllocationRefused => ErrorCode::AdmissionOrResourceLimit,
                _ => ErrorCode::InputDecodeOrParse,
            }.as_process_exit();
        }
    };
    let program = match JsonProgram::compile_with_source(schema, &source, limits, source_limits) {
        Ok(program) => program,
        Err(error) => {
            emit_schema_error(mode, &error);
            return ErrorCode::SchemaOrRecipeCompile.as_process_exit();
        }
    };
    if mode == "sample" {
        let sample = match program.sample_json() {
            Ok(sample) => sample,
            Err(error) => {
                emit_schema_error(mode, &error);
                return ErrorCode::StructuredTaskNoResult.as_process_exit();
            }
        };
        let mut out = io::stdout().lock();
        if writeln!(out, "{sample}").and_then(|()| out.flush()).is_err() {
            return ErrorCode::Generic.as_process_exit();
        }
    }
    eprintln!("SCHEMA mode={mode} RESULT=PASS runtime={} source_product=BOUND", program.version());
    ExitCode::SUCCESS
}

fn read_schema_source_from(path: &Path, schema_input: &mut impl Read, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut file;
    let reader: &mut dyn Read = if path == Path::new("-") {
        schema_input
    } else {
        file = fs::File::open(path)?;
        &mut file
    };
    let mut bytes = Vec::new();
    reader.take((max_bytes as u64).saturating_add(1)).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn emit_schema_success(mode: &str, compiled: &CompiledSchema) {
    let estimate = compiled.estimate();
    let source_product = if compiled.requires_verbatim_source() {
        "REQUIRES_OQ_17"
    } else {
        "NONE"
    };
    eprintln!(
        "SCHEMA mode={mode} RESULT=PASS states={} transitions={} mask_bytes={} enum_trie_nodes={} number_lexers={} min_output_bytes={} source_product={source_product}",
        estimate.state_count,
        estimate.transition_count,
        estimate.mask_cache_bytes,
        estimate.enum_trie_nodes,
        estimate.number_lexers,
        estimate.minimum_output_bytes,
    );
}

fn emit_schema_error(mode: &str, error: &SchemaError) {
    let keyword = error.keyword().unwrap_or("none");
    eprintln!(
        "SCHEMA mode={mode} RESULT=FAIL pointer={} keyword={keyword} reason={error}",
        error.pointer(),
    );
}

#[cfg(test)]
mod tests {
    use std::{
        ffi::OsString,
        fs,
        io::{Cursor, Write},
        path::{Path, PathBuf},
        process::ExitCode,
        time::{SystemTime, UNIX_EPOCH},
    };

    use clap::{Parser, error::ErrorKind};

    #[test]
    fn streaming_schema_input_stops_at_cap_plus_one() {
        let mut input = Cursor::new([b' '; 32]);
        assert_eq!(super::read_schema_source_from(Path::new("-"), &mut input, 8).unwrap().len(), 9);
        assert_eq!(input.position(), 9);
    }

    use super::{
        Cli, Command, KvCacheQuantization, LogicalTensorFirstPass, ModelsSubcommand,
        ReleaseSubcommand, RobotSubcommand, cli_main_with_reader, confirm_convert,
        ConversionCheckpoints, ConversionReplay, ConversionWriter, check_conversion_file,
        conversion_receipt_path, conversion_staging_path,
        hex_lower, inspect_conversion_destinations, replay_conversion_artifact,
        validate_generic_tensor_authorities, write_canonical_receipt_sidecar,
    };
    use crate::artifact::converter::{
        CONVERSION_ARTIFACT_FORMAT, CONVERSION_RECEIPT_SCHEMA, ConversionReceipt, ConvertArch,
        ConvertRequest, GENERIC_PACKING_V1, GenericPayloadPlan, GenericTensorLayout, OutputRange,
        PINNED_SOURCE_MANIFEST_SHA256, PORTABLE_QUANT_V1, StorageStage, expected_nanbeige42_census,
    };
    use crate::artifact::format::{
        ArchTarget, BF16_VERBATIM_V1, CanonicalDtype, FnlpqStreamingInput, FnlpqWriteError,
        FnlpqWriterInput, PackingSetInput, SectionKind, SectionPayload, SectionRange, TensorInput,
        digest_domain, framed_sha256, logical_model_sha256, logical_tensor_sha256,
        validate_authority_identifier, write,
    };
    use crate::artifact::reader::FnlpqRangeReader;
    use crate::artifact::safetensors::{SafetensorDtype, TensorCensusEntry};
    use crate::native_engine::decode::{DecodeCancellationKind, DecodeStepControl};
    use sha2::{Digest, Sha256};

    struct ConversionControl<F>(F);

    impl<F: FnMut() -> Option<DecodeCancellationKind>> DecodeStepControl for ConversionControl<F> {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { (self.0)() }
    }

    const CONVERSION_TEST_ARGS: [&str; 14] = [
        "fnlp", "convert", "--source", "/missing-conversion-source",
        "--source-manifest", "/missing-conversion-source.json",
        "--recipe", "nanbeige42-int8-v1", "--arch", "generic",
        "-o", "/missing-conversion-output.fnlpq", "--converter-commit",
        "0123456789abcdef0123456789abcdef01234567",
    ];

    fn conversion_test_command(extra: &[&str]) -> super::ConvertCommand {
        let mut args: Vec<OsString> = CONVERSION_TEST_ARGS.into_iter().map(OsString::from).collect();
        args.extend(extra.iter().copied().map(OsString::from));
        let Some(Command::Convert(command)) = Cli::try_parse_from(args)
            .expect("valid conversion fixture arguments").command else {
                panic!("wrong conversion route");
            };
        command
    }

    #[test]
    fn conversion_deadline_defaults_to_one_hour_and_requires_positive_representable_seconds() {
        assert_eq!(conversion_test_command(&[]).timeout_seconds, 3600);
        assert_eq!(conversion_test_command(&["--timeout-seconds", "17"]).timeout_seconds, 17);
        let invalid = CONVERSION_TEST_ARGS.into_iter().chain(["--timeout-seconds", "0"]);
        assert!(Cli::try_parse_from(invalid).is_err());
        let mut input = Cursor::new(b"yes\n");
        assert_eq!(super::run_convert_command(
            conversion_test_command(&["--timeout-seconds", "18446744073709551615"]),
            &mut input, true,
        ), crate::error::ErrorCode::Usage.as_process_exit());
        assert_eq!(input.position(), 0, "invalid deadlines never request confirmation");
    }

    #[test]
    fn native_derivation_deadline_is_one_hour_and_admitted_before_file_io() {
        let args = ["fnlp", "models", "derive", "--generic", "/missing-generic.fnlpq",
            "--arch", "x86-avx2", "--output", "/missing-parent/native.fnlpq"];
        let parse = |extra: &[&str]| {
            let parsed = Cli::try_parse_from(args.into_iter().chain(extra.iter().copied()))
                .expect("valid native derivation arguments");
            let Some(Command::Models { command: super::ModelsSubcommand::Derive(command) }) = parsed.command else {
                panic!("wrong native derivation route");
            };
            command
        };
        assert_eq!(parse(&[]).timeout_seconds, 3600);
        assert_eq!(parse(&["--timeout-seconds", "17"]).timeout_seconds, 17);
        assert!(Cli::try_parse_from(args.into_iter().chain(["--timeout-seconds", "0"])).is_err());
        assert_eq!(super::run_models_derive(parse(&["--timeout-seconds", "18446744073709551615"])),
            crate::error::ErrorCode::Usage.as_process_exit(), "invalid deadlines precede source and output IO");
    }

    #[test]
    fn conversion_cancellation_is_terminal_typed_and_precedes_source_io() {
        use crate::error::ErrorCode;
        use DecodeCancellationKind as Cause;

        let directory = conversion_recovery_directory("cancelled-admission");
        for (cause, code) in [
            (Cause::User, ErrorCode::Cancelled),
            (Cause::Timeout, ErrorCode::BudgetOrTimeout),
            (Cause::Deadline, ErrorCode::BudgetOrTimeout),
            (Cause::PollQuota, ErrorCode::BudgetOrTimeout),
            (Cause::CostBudget, ErrorCode::BudgetOrTimeout),
            (Cause::FailFast, ErrorCode::Generic),
            (Cause::RaceLost, ErrorCode::Generic),
            (Cause::ParentCancelled, ErrorCode::Cancelled),
            (Cause::ResourceUnavailable, ErrorCode::AdmissionOrResourceLimit),
            (Cause::Shutdown, ErrorCode::Cancelled),
            (Cause::LinkedExit, ErrorCode::Generic),
        ] {
            let polls = std::cell::Cell::new(0);
            let mut control = ConversionControl(|| {
                polls.set(polls.get() + 1);
                (polls.get() == 1).then_some(cause)
            });
            let mut command = conversion_test_command(&[]);
            command.source = directory.join("missing-source");
            command.source_manifest = directory.join("missing-manifest");
            command.output = directory.join("output.fnlpq");
            let mut input = Cursor::new(b"yes\n");
            assert_eq!(super::run_convert_with_control(command, &mut input, true, &mut control),
                code.as_process_exit(), "original cause {cause:?} survives refusal reporting");
            assert_eq!(polls.get(), 1, "terminal cancellation must not poll or renew the owner");
            assert_eq!(input.position(), 0);
        }
        assert_eq!(fs::read_dir(directory).expect("untouched conversion directory").count(), 0);
    }

    #[test]
    fn conversion_writer_bounds_io_and_observes_cancellation_during_a_write() {
        struct CancellingWriter<'a> {
            cancelled: &'a std::cell::Cell<bool>,
            bytes: Vec<u8>,
        }
        impl Write for CancellingWriter<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.bytes.extend_from_slice(bytes);
                self.cancelled.set(true);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let cancelled = std::cell::Cell::new(false);
        let mut control = ConversionControl(|| cancelled.get().then_some(DecodeCancellationKind::Deadline));
        let checks = ConversionCheckpoints::new(&mut control);
        let mut output = CancellingWriter { cancelled: &cancelled, bytes: Vec::new() };
        let bytes = vec![0x5a_u8; 150_000];
        {
            let mut writer = ConversionWriter { output: &mut output, checks: &checks };
            let error = writer.write_all(&bytes).expect_err("cancelled write cannot complete");
            assert_ne!(error.kind(), std::io::ErrorKind::Interrupted,
                "write_all must not retry terminal cancellation forever");
            assert!(writer.write_all(b"must not append").is_err());
            assert!(writer.flush().is_err());
        }
        assert_eq!(output.bytes, bytes[..64 * 1024]);
        assert_eq!(checks.cancellation(), Some(DecodeCancellationKind::Deadline));
    }

    #[test]
    fn schema_dash_uses_the_injected_reader() {
        let args = [
            OsString::from("fnlp"),
            OsString::from("schema"),
            OsString::from("check"),
            OsString::from("-"),
        ];
        let mut schema_input = Cursor::new(br#"{"type":"string"}"#);

        assert_eq!(
            cli_main_with_reader(args, &mut schema_input),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn conversion_confirmation_distinguishes_tty_yes_robot_and_pipe_modes() {
        let request = |yes, robot| ConvertRequest {
            source_dir: "/models/source".into(),
            source_manifest: "/models/source.json".into(),
            recipe_id: "nanbeige42-int8-v1".to_owned(),
            arch: ConvertArch::Generic,
            output: "/models/output.fnlpq".into(),
            converter_commit: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            yes,
            strict_source_dir: false,
            robot,
        };

        assert_eq!(
            confirm_convert(&request(true, false), &mut Cursor::new(b""), true),
            Ok("BYPASSED reason=--yes")
        );
        assert_eq!(
            confirm_convert(&request(false, true), &mut Cursor::new(b""), true),
            Ok("SKIPPED reason=robot-noninteractive")
        );
        assert_eq!(
            confirm_convert(&request(false, false), &mut Cursor::new(b""), false),
            Ok("SKIPPED reason=stdin-not-terminal")
        );
        assert_eq!(
            confirm_convert(&request(false, false), &mut Cursor::new(b"yes\n"), true),
            Ok("ACCEPTED reason=tty-y")
        );
        assert_eq!(
            confirm_convert(&request(false, false), &mut Cursor::new(b"n\n"), true),
            Err("tty-confirmation-declined".to_owned())
        );
    }

    #[test]
    fn conversion_receipt_sidecar_is_a_distinct_sibling_of_the_artifact() {
        assert_eq!(
            conversion_receipt_path(Path::new("/models/output.fnlpq")),
            Ok(PathBuf::from("/models/output.fnlpq.receipt.json"))
        );
        assert_ne!(
            conversion_receipt_path(Path::new("/models/output.fnlpq")),
            Ok(PathBuf::from("/models/output.fnlpq"))
        );
    }

    #[test]
    fn conversion_receipt_sidecar_exists_and_parses_after_canonical_write() {
        let mut control = ConversionControl(|| None);
        let checks = ConversionCheckpoints::new(&mut control);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("test clock is after Unix epoch")
            .as_nanos();
        let output = std::env::temp_dir().join(format!(
            "franken-nlp-conversion-receipt-{}-{nonce}.fnlpq",
            std::process::id()
        ));
        let receipt = conversion_receipt_fixture();
        let written = write_canonical_receipt_sidecar(&output, &receipt, &checks)
            .expect("canonical receipt sidecar writes beside explicit output");
        assert!(written.destination.is_file());
        assert!(!written.reused);
        assert!(written.staging_path.as_ref().is_some_and(|path| path.is_file()));
        let sidecar = fs::read_to_string(&written.destination)
            .expect("retained conversion receipt sidecar reads");
        assert_eq!(
            ConversionReceipt::parse_canonical_json(&sidecar)
                .expect("retained sidecar parses canonically"),
            receipt
        );
    }

    fn conversion_receipt_fixture() -> ConversionReceipt {
        ConversionReceipt {
            receipt_schema: CONVERSION_RECEIPT_SCHEMA.to_owned(),
            model_id: "Nanbeige4.2-3B".to_owned(),
            model_revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
            artifact_format: CONVERSION_ARTIFACT_FORMAT.to_owned(),
            source_manifest_sha256: PINNED_SOURCE_MANIFEST_SHA256.to_owned(),
            target_arch: "generic".to_owned(),
            source_root_sha256: "a".repeat(64),
            census_sha256: "b".repeat(64),
            logical_model_sha256: "f".repeat(64),
            converter_commit: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            recipe_id: "nanbeige42-int8-v1".to_owned(),
            rounding_id: PORTABLE_QUANT_V1.to_owned(),
            packing_id: GENERIC_PACKING_V1.to_owned(),
            measured_peak_rss_bytes: 10,
            measured_scratch_bytes: 4,
            peak_rss_cap_bytes: 10,
            final_disk_bytes: 20,
            measured_disk_bytes: 20,
            output_len: 20,
            fnlpq_file_sha256: "c".repeat(64),
            fnlpq_framed_sha256: "e".repeat(64),
            license_bundle_sha256: "d".repeat(64),
        }
    }

    fn conversion_recovery_directory(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("test clock is after Unix epoch")
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "franken-nlp-conversion-recovery-{name}-{}-{nonce}",
            std::process::id(),
        ));
        fs::create_dir(&directory).expect("create isolated conversion fixture");
        directory
    }

    fn conversion_replay_fixture() -> (FnlpqWriterInput, FnlpqStreamingInput) {
        let model_id = "ConversionRecoveryFixture";
        let revision = "f56ec5a9650268aa098496734743c25ea778bd2d";
        let payload = [0x80_u8, 0x3f].repeat(40_000);
        let logical_tensor = logical_tensor_sha256(
            "fixture.weight", "bf16", &[40_000], BF16_VERBATIM_V1, &payload, &[], &[],
        ).expect("fixture tensor identity");
        let sections = vec![
            SectionPayload::new("generic-payload", SectionKind::GenericTensorPayload, payload, 64),
            SectionPayload::new("generic-scales", SectionKind::GenericTensorScales, Vec::new(), 8),
            SectionPayload::new("generic-row-sums", SectionKind::GenericTensorRowSums, Vec::new(), 8),
            SectionPayload::new("tokenizer-model", SectionKind::TokenizerModel, b"fixture-tokenizer".to_vec(), 8),
            SectionPayload::new("model-config", SectionKind::ModelConfig, b"{}".to_vec(), 8),
            SectionPayload::new("tokenizer-config", SectionKind::TokenizerConfig, b"{}".to_vec(), 8),
            SectionPayload::new("chat-template", SectionKind::ChatTemplate, b"{{ messages }}".to_vec(), 8),
            SectionPayload::new("license-bundle", SectionKind::LicenseBundle, b"fixture license".to_vec(), 8),
        ];
        let logical_model = logical_model_sha256(
            model_id,
            revision,
            &[logical_tensor],
            &[
                ("model_config", b"{}"),
                ("tokenizer_model", b"fixture-tokenizer"),
                ("tokenizer_config", b"{}"),
                ("chat_template", b"{{ messages }}"),
            ],
        ).expect("fixture model identity");
        let input = FnlpqWriterInput {
            model_id: model_id.to_owned(),
            revision: revision.to_owned(),
            recipe_id: "fixture-v1".to_owned(),
            source_root_sha256: "a".repeat(64),
            logical_model_sha256: hex_lower(&logical_model),
            sections,
            tensors: vec![TensorInput {
                name: "fixture.weight".to_owned(),
                canonical_dtype: CanonicalDtype::Bf16,
                shape: vec![40_000],
                canonical_logical_sha256: hex_lower(&logical_tensor),
                quantization: BF16_VERBATIM_V1.to_owned(),
                data: SectionRange::new("generic-payload", 0, 80_000),
                scale: SectionRange::new("generic-scales", 0, 0),
                row_sum: SectionRange::new("generic-row-sums", 0, 0),
            }],
            packing_sets: vec![PackingSetInput {
                id: "generic".to_owned(),
                target: ArchTarget::Generic,
                section_names: ["generic-payload", "generic-scales", "generic-row-sums"]
                    .into_iter().map(str::to_owned).collect(),
            }],
        };
        let streaming = FnlpqStreamingInput {
            model_id: input.model_id.clone(),
            revision: input.revision.clone(),
            recipe_id: input.recipe_id.clone(),
            source_root_sha256: input.source_root_sha256.clone(),
            logical_model_sha256: input.logical_model_sha256.clone(),
            sections: input.sections.iter().map(|section| {
                super::streaming_small_section(
                    &section.name, section.kind, section.alignment, &section.bytes,
                ).expect("fixture streaming section")
            }).collect(),
            tensors: input.tensors.clone(),
            packing_sets: input.packing_sets.clone(),
            license_bundle_sha256: framed_sha256(
                digest_domain::LICENSE_BUNDLE, &[b"fixture license"],
            ).expect("fixture license identity"),
        };
        (input, streaming)
    }

    #[test]
    fn conversion_recovery_replays_the_canonical_stream_and_preserves_the_artifact() {
        let mut control = ConversionControl(|| None);
        let checks = ConversionCheckpoints::new(&mut control);
        let directory = conversion_recovery_directory("canonical");
        let output = directory.join("output.fnlpq");
        let (input, streaming) = conversion_replay_fixture();
        let artifact = write(&input).expect("canonical fixture writes");
        fs::write(&output, &artifact.bytes).expect("seed completed artifact");
        let mut existing = inspect_conversion_destinations(&output)
            .expect("existing artifact is inspectable").expect("artifact retained");
        let replayed = replay_conversion_artifact(
            &mut existing, &streaming, &checks, |section, sink| {
                let bytes = &input.sections.iter().find(|item| item.name == section.name)
                    .expect("fixture section exists").bytes;
                sink.write_all(bytes).map_err(|error| FnlpqWriteError::Io {
                    operation: "emit replay fixture",
                    detail: error.to_string(),
                })
            },
        ).expect("canonical replay succeeds");
        assert_eq!(replayed.file_len, artifact.bytes.len() as u64);
        assert_eq!(replayed.fnlpq_file_sha256, artifact.fnlpq_file_sha256);
        assert_eq!(replayed.fnlpq_framed_sha256, artifact.fnlpq_framed_sha256);
        assert_eq!(replayed.fnlpq_file_sha256.as_slice(), &Sha256::digest(&artifact.bytes)[..]);
        let reloaded = FnlpqRangeReader::from_file_with_checkpoint(
            existing.try_clone().expect("clone held artifact"), || None,
        ).expect("replayed artifact reloads through checked reader");
        assert_eq!(reloaded.recipe_id(), streaming.recipe_id);
        super::verify_staged_file_digests(&reloaded, &replayed, &checks).unwrap();
        let mut wrong = replayed.clone();
        wrong.fnlpq_file_sha256[0] ^= 1;
        assert!(super::verify_staged_file_digests(&reloaded, &wrong, &checks).is_err());
        let mut wrong = replayed.clone();
        wrong.fnlpq_framed_sha256[0] ^= 1;
        assert!(super::verify_staged_file_digests(&reloaded, &wrong, &checks).is_err());
        assert!(reloaded.select_packing(ArchTarget::Generic).is_ok());
        drop(reloaded);
        check_conversion_file(&existing, &output, replayed.file_len)
            .expect("held artifact remains at the exact final path");
        assert_eq!(fs::read(&output).expect("artifact remains readable"), artifact.bytes);
        assert_eq!(fs::read_dir(&directory).expect("fixture directory").count(), 1);

        let mut different_request = streaming.clone();
        different_request.recipe_id = "fixture-v2".to_owned();
        let mut emitted = false;
        assert!(replay_conversion_artifact(
            &mut existing, &different_request, &checks, |_, _| { emitted = true; Ok(()) },
        ).is_err());
        assert!(!emitted, "a changed request is rejected before its section payloads");
        assert_eq!(fs::read(&output).expect("artifact after refusal"), artifact.bytes);
    }

    #[test]
    fn conversion_replay_rejects_corruption_short_files_and_trailing_bytes() {
        let directory = conversion_recovery_directory("bad-artifacts");
        let expected = vec![0x5a_u8; 150_000];
        let mut corrupt = expected.clone();
        corrupt[70_000] ^= 1;
        let mut trailing = expected.clone();
        trailing.push(0);
        for (name, bytes) in [
            ("corrupt", corrupt), ("short", expected[..90_000].to_vec()), ("trailing", trailing),
        ] {
            let output = directory.join(name);
            fs::write(&output, &bytes).expect("seed conflicting artifact");
            let mut file = fs::File::open(&output).expect("open conflicting artifact");
            let mut replay = ConversionReplay::new(&mut file).expect("replay starts");
            let result = replay.write_all(&expected).map_err(|error| error.to_string())
                .and_then(|()| replay.finish(expected.len() as u64));
            assert!(result.is_err(), "{name} must not authorize a receipt");
            assert_eq!(fs::read(&output).expect("preserved conflicting bytes"), bytes);
        }
    }

    #[test]
    fn conversion_recovery_and_digest_checks_cancel_without_mutating_a_published_artifact() {
        let directory = conversion_recovery_directory("cancelled-replay");
        let output = directory.join("output.fnlpq");
        let (input, streaming) = conversion_replay_fixture();
        let artifact = write(&input).expect("canonical fixture writes");
        fs::write(&output, &artifact.bytes).expect("seed completed artifact");
        let mut existing = inspect_conversion_destinations(&output)
            .expect("inspect artifact").expect("retain completed artifact");
        let in_payload = std::cell::Cell::new(false);
        let payload_polls = std::cell::Cell::new(0);
        let mut control = ConversionControl(|| {
            if !in_payload.get() { return None; }
            payload_polls.set(payload_polls.get() + 1);
            (payload_polls.get() >= 3).then_some(DecodeCancellationKind::PollQuota)
        });
        let checks = ConversionCheckpoints::new(&mut control);
        assert!(replay_conversion_artifact(&mut existing, &streaming, &checks, |section, sink| {
            in_payload.set(section.name == "generic-payload");
            let bytes = &input.sections.iter().find(|item| item.name == section.name)
                .expect("fixture section exists").bytes;
            sink.write_all(bytes).map_err(|error| FnlpqWriteError::Io {
                operation: "emit cancellation fixture", detail: error.to_string(),
            })
        }).is_err());
        assert_eq!(payload_polls.get(), 3, "the replay stops within its first bounded payload writes");
        assert_eq!(checks.cancellation(), Some(DecodeCancellationKind::PollQuota));
        assert_eq!(fs::read(&output).expect("preserved artifact after replay"), artifact.bytes);
        assert_eq!(fs::read_dir(&directory).expect("no new receipt or stage").count(), 1);

        let written = super::write_streaming(&streaming, &mut std::io::sink(), |section, sink| {
            let bytes = &input.sections.iter().find(|item| item.name == section.name)
                .expect("fixture section exists").bytes;
            sink.write_all(bytes).map_err(|error| FnlpqWriteError::Io {
                operation: "emit digest fixture", detail: error.to_string(),
            })
        }).expect("compute canonical emitted digests");
        let reloaded = FnlpqRangeReader::from_file_with_checkpoint(existing, || None)
            .expect("preserved artifact still reloads");
        let mut digest_polls = 0;
        let mut digest_control = ConversionControl(|| {
            digest_polls += 1;
            (digest_polls >= 3).then_some(DecodeCancellationKind::Shutdown)
        });
        let digest_checks = ConversionCheckpoints::new(&mut digest_control);
        assert!(super::verify_staged_file_digests(&reloaded, &written, &digest_checks).is_err());
        assert_eq!(digest_checks.cancellation(), Some(DecodeCancellationKind::Shutdown));
        assert_eq!(fs::read(&output).expect("preserved artifact after digest cancellation"), artifact.bytes);
    }

    #[test]
    fn conversion_deadline_between_permissions_and_publication_keeps_the_final_path_absent() {
        let directory = conversion_recovery_directory("cancelled-publication");
        let output = directory.join("output.fnlpq");
        let stage = directory.join("staged-output");
        let bytes = b"verified staged artifact";
        fs::write(&stage, bytes).expect("seed verified stage");
        let mut control = ConversionControl(|| {
            fs::metadata(&stage).expect("retained stage").permissions().readonly()
                .then_some(DecodeCancellationKind::Deadline)
        });
        let checks = ConversionCheckpoints::new(&mut control);
        assert!(super::publish_explicit_conversion_stage(&stage, &output, &checks).is_err());
        assert_eq!(checks.cancellation(), Some(DecodeCancellationKind::Deadline));
        assert!(!output.exists(), "expired conversion never hard-links the final path");
        assert_eq!(fs::read(&stage).expect("preserved staged bytes"), bytes);
    }

    #[test]
    fn conversion_receipt_deadline_after_publication_preserves_exact_recoverable_output() {
        let directory = conversion_recovery_directory("cancelled-receipt-publication");
        let output = directory.join("output.fnlpq");
        let artifact = [7_u8; 20];
        fs::write(&output, artifact).expect("seed verified final artifact");
        let mut receipt = conversion_receipt_fixture();
        receipt.fnlpq_file_sha256 = hex_lower(&Sha256::digest(artifact));
        let canonical = receipt.canonical_json().expect("canonical fixture receipt");
        let receipt_path = conversion_receipt_path(&output).expect("receipt path");
        let mut control = ConversionControl(|| {
            receipt_path.exists().then_some(DecodeCancellationKind::Deadline)
        });
        let checks = ConversionCheckpoints::new(&mut control);
        assert!(write_canonical_receipt_sidecar(&output, &receipt, &checks).is_err(),
            "cancellation after publication cannot report successful completion");
        assert_eq!(checks.cancellation(), Some(DecodeCancellationKind::Deadline));
        assert_eq!(fs::read_to_string(&receipt_path).expect("published receipt survives"), canonical);
        assert_eq!(fs::read(&output).expect("published artifact survives"), artifact);
        let entries = fs::read_dir(&directory).expect("published siblings").count();

        let mut retry_control = ConversionControl(|| None);
        let retry_checks = ConversionCheckpoints::new(&mut retry_control);
        let reused = write_canonical_receipt_sidecar(&output, &receipt, &retry_checks)
            .expect("an explicit new invocation verifies and reuses the exact receipt");
        assert!(reused.reused);
        assert_eq!(reused.sha256, hex_lower(&Sha256::digest(canonical.as_bytes())));
        assert_eq!(fs::read_dir(&directory).expect("no new staging on reuse").count(), entries);
    }

    #[test]
    fn conversion_sidecar_failure_is_recoverable_and_exact_reruns_are_idempotent() {
        let mut control = ConversionControl(|| None);
        let checks = ConversionCheckpoints::new(&mut control);
        let directory = conversion_recovery_directory("receipt-retry");
        let output = directory.join("output.fnlpq");
        // This transaction fixture isolates sidecar failure from source acquisition.
        // The preceding test covers the real canonical writer and checked reader.
        let artifact = vec![7_u8; 20];
        fs::write(&output, &artifact).expect("seed completed explicit output");
        let receipt_path = conversion_receipt_path(&output).expect("receipt path");
        fs::create_dir(&receipt_path).expect("block sidecar publication");
        let mut receipt = conversion_receipt_fixture();
        receipt.fnlpq_file_sha256 = hex_lower(&Sha256::digest(&artifact));
        assert!(write_canonical_receipt_sidecar(&output, &receipt, &checks).is_err());
        assert_eq!(fs::read(&output).expect("artifact survives receipt refusal"), artifact);
        fs::rename(&receipt_path, directory.join("caller-moved-obstruction"))
            .expect("caller resolves sidecar obstruction");
        let mut file = inspect_conversion_destinations(&output)
            .expect("rerun inspects output").expect("rerun retains artifact");
        let mut replay = ConversionReplay::new(&mut file).expect("rerun starts comparison");
        replay.write_all(&artifact).expect("rerun compares canonical bytes");
        replay.finish(artifact.len() as u64).expect("rerun verifies EOF");
        check_conversion_file(&file, &output, artifact.len() as u64).expect("artifact path unchanged");
        let written = write_canonical_receipt_sidecar(&output, &receipt, &checks)
            .expect("rerun completes missing receipt");
        assert!(!written.reused);
        let entries = fs::read_dir(&directory).expect("directory after completion").count();
        let reused = write_canonical_receipt_sidecar(&output, &receipt, &checks)
            .expect("exact completed receipt is reusable");
        assert!(reused.reused);
        assert!(reused.staging_path.is_none());
        assert_eq!(reused.sha256, written.sha256);
        assert_eq!(fs::read_dir(&directory).expect("directory after reuse").count(), entries);
        assert_eq!(fs::read(&output).expect("artifact after reuse"), artifact);
    }

    #[test]
    fn conversion_recovery_refuses_conflicting_or_orphaned_receipts() {
        let mut control = ConversionControl(|| None);
        let checks = ConversionCheckpoints::new(&mut control);
        let directory = conversion_recovery_directory("conflicting-receipts");
        let output = directory.join("output.fnlpq");
        let receipt = conversion_receipt_fixture();
        let written = write_canonical_receipt_sidecar(&output, &receipt, &checks).expect("seed orphan receipt");
        assert!(inspect_conversion_destinations(&output).is_err());
        let canonical = fs::read(&written.destination).expect("canonical receipt bytes");
        fs::write(&output, [0_u8; 20]).expect("seed artifact beside receipt");
        let mut changed_commit = receipt.clone();
        changed_commit.converter_commit = "f".repeat(40);
        let mut changed_digest = receipt.clone();
        changed_digest.fnlpq_file_sha256 = "0".repeat(64);
        for different in [changed_commit, changed_digest] {
            assert!(write_canonical_receipt_sidecar(&output, &different, &checks).is_err());
            assert_eq!(fs::read(&written.destination).expect("receipt after refusal"), canonical);
        }

        let corrupt_output = directory.join("corrupt.fnlpq");
        let corrupt_receipt = conversion_receipt_path(&corrupt_output).expect("corrupt receipt path");
        fs::write(&corrupt_receipt, b"{broken").expect("seed corrupt sidecar");
        assert!(write_canonical_receipt_sidecar(&corrupt_output, &receipt, &checks).is_err());
        assert_eq!(fs::read(corrupt_receipt).expect("preserved corrupt sidecar"), b"{broken");
    }

    #[cfg(unix)]
    #[test]
    fn conversion_recovery_refuses_symlinks_and_observed_same_length_path_replacement() {
        use std::os::unix::fs::symlink;

        let directory = conversion_recovery_directory("path-identity");
        let output = directory.join("output.fnlpq");
        fs::write(&output, b"same length").expect("seed artifact");
        let held = inspect_conversion_destinations(&output)
            .expect("inspect artifact").expect("retain artifact descriptor");
        fs::rename(&output, directory.join("original.fnlpq")).expect("move original artifact");
        fs::write(&output, b"replacement").expect("seed equal-length replacement");
        assert!(check_conversion_file(&held, &output, 11).is_err());

        let artifact_link = directory.join("linked.fnlpq");
        symlink(&output, &artifact_link).expect("create artifact symlink");
        assert!(inspect_conversion_destinations(&artifact_link).is_err());
        let receipt_path = conversion_receipt_path(&output).expect("receipt path");
        symlink(&output, &receipt_path).expect("create receipt symlink");
        assert!(inspect_conversion_destinations(&output).is_err());
    }

    #[test]
    fn release_package_commands_have_only_explicit_named_paths() {
        let package = Cli::try_parse_from([
            "fnlp",
            "release",
            "package-model",
            "--artifact",
            "/artifacts/model.fnlpq",
            "--staging-dir",
            "/staging/model-v1",
            "--logical-artifact-name",
            "model.fnlpq",
            "--conversion-receipt",
            "/receipts/conversion.json",
            "--license-bundle-dir",
            "/licenses/model-v1",
        ])
        .expect("explicit package command parses");
        assert!(matches!(
            package.command,
            Some(Command::Release {
                command: ReleaseSubcommand::PackageModel { .. }
            })
        ));

        let verify = Cli::try_parse_from([
            "fnlp",
            "release",
            "verify-model-package",
            "--staging-dir",
            "/staging/model-v1",
        ])
        .expect("explicit verify command parses");
        assert!(matches!(
            verify.command,
            Some(Command::Release {
                command: ReleaseSubcommand::VerifyModelPackage { .. }
            })
        ));
    }

    #[test]
    fn models_acquire_binds_network_and_reconstruction_authority_in_one_command() {
        let parsed = Cli::try_parse_from([
            "fnlp",
            "models",
            "acquire",
            "--manifest",
            "/release/model.manifest.json",
            "--manifest-sha256",
            "abababababababababababababababababababababababababababababababab",
            "--parts-dir",
            "/release/parts",
            "--staging-output",
            "/models/model.fnlpq.stage",
            "--output",
            "/models/model.fnlpq",
            "--memory-mib",
            "256",
            "--network-reserve-mib",
            "16",
            "--max-download-bytes",
            "1048576",
            "--max-copy-bytes",
            "1048576",
        ])
        .expect("remote acquisition plus reconstruction accepts every explicit authority");
        let Some(Command::Models { command: ModelsSubcommand::Acquire(command) }) = parsed.command
            else { panic!("wrong acquire route"); };
        assert_eq!(command.memory_mib, 256);
        assert_eq!(command.network_reserve_mib, 16);
        assert_eq!(command.max_download_bytes, Some(1_048_576));
        assert_eq!(command.max_copy_bytes, Some(1_048_576));
        assert_eq!(command.timeout_seconds, 3600);
        assert!(!command.no_resume);
        assert!(!command.direct);
        assert_eq!(command.parts_dir, Some(PathBuf::from("/release/parts")));

        assert!(Cli::try_parse_from([
            "fnlp",
            "models",
            "acquire",
            "--manifest",
            "/release/model.manifest.json",
            "--manifest-sha256",
            "abababababababababababababababababababababababababababababababab",
            "--parts-dir",
            "/release/parts",
            "--staging-output",
            "/models/model.fnlpq.stage",
            "--output",
            "/models/model.fnlpq",
        ]).is_err(), "memory admission must be explicit");
    }

    #[test]
    fn models_acquire_direct_omits_parts_but_refuses_conflicting_copy_authority() {
        let base = ["fnlp", "models", "acquire",
            "--manifest", "/release/model.manifest.json",
            "--manifest-sha256", "abababababababababababababababababababababababababababababababab",
            "--staging-output", "/models/model.stage", "--output", "/models/model.fnlpq",
            "--memory-mib", "256"];
        let mut direct = base.to_vec();
        direct.extend(["--direct", "--max-download-bytes", "0", "--no-resume"]);
        let parsed = Cli::try_parse_from(&direct).expect("direct acquisition requires no parts directory");
        let Some(Command::Models { command: ModelsSubcommand::Acquire(command) }) = parsed.command
            else { panic!("wrong direct acquisition route"); };
        assert!(command.direct);
        assert!(command.parts_dir.is_none());
        assert!(command.max_copy_bytes.is_none());
        assert_eq!(command.max_download_bytes, Some(0));
        assert!(command.no_resume);
        assert!(Cli::try_parse_from(base).is_err(), "default mode still needs a parts directory");
        for conflict in [["--parts-dir", "/release/parts"], ["--max-copy-bytes", "0"]] {
            let mut args = direct.clone();
            args.extend(conflict);
            assert!(Cli::try_parse_from(args).is_err(), "direct mode cannot silently ignore {conflict:?}");
        }
    }

    #[test]
    fn network_manifest_urls_require_an_independent_canonical_pin_in_every_route() {
        let url = "https://mirror.example/releases/model.json?signature=private-value";
        let pin = "abababababababababababababababababababababababababababababababab";
        for mode in ["parts", "direct", "download"] {
            let mut args = vec!["fnlp", "models",
                if mode == "download" { "download-parts" } else { "acquire" },
                "--manifest", url, "--memory-mib", "256"];
            if mode != "download" {
                args.extend(["--staging-output", "/models/model.stage", "--output", "/models/model.fnlpq"]);
            }
            if mode == "direct" { args.push("--direct"); }
            else { args.extend(["--parts-dir", "/release/parts"]); }
            assert!(Cli::try_parse_from(&args).is_err(), "a URL never authorizes its own manifest");
            for invalid in ["", "ab", "ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB",
                "gbababababababababababababababababababababababababababababababab"] {
                let mut bad = args.clone();
                bad.extend(["--expected-sha256", invalid]);
                assert!(Cli::try_parse_from(bad).is_err(), "invalid raw SHA pin must fail during argument parsing");
            }
            for flag in ["--manifest-sha256", "--expected-sha256"] {
                let mut pinned = args.clone();
                pinned.extend([flag, pin]);
                let parsed = Cli::try_parse_from(pinned).expect("explicit independently pinned HTTPS manifest");
                let (source, expected) = match parsed.command {
                    Some(Command::Models { command: ModelsSubcommand::Acquire(command) }) =>
                        (command.manifest, command.manifest_sha256),
                    Some(Command::Models { command: ModelsSubcommand::DownloadParts(command) }) =>
                        (command.manifest, command.manifest_sha256),
                    _ => panic!("wrong network route"),
                };
                assert_eq!(source.as_os_str(), std::ffi::OsStr::new(url));
                assert_eq!(expected, pin);
            }
        }
    }

    #[cfg(feature = "asupersync-runtime")]
    #[test]
    fn network_manifest_source_keeps_signed_bytes_and_rejects_other_url_schemes_privately() {
        use crate::artifact::pull::http::ManifestSource;
        let url = "https://mirror.example/a%2Fb.json?sig=a%2Fb&token=secret";
        assert!(matches!(super::network_manifest_source(PathBuf::from(url)),
            Ok(ManifestSource::Https(value)) if value == url));
        let path = PathBuf::from("/release/model.manifest.json");
        assert!(matches!(super::network_manifest_source(path.clone()),
            Ok(ManifestSource::Local(value)) if value == path));
        for url in ["http://mirror.example/secret", "file:///private/secret",
            "ftp://mirror.example/secret", "HTTPS://mirror.example/secret"] {
            let error = super::network_manifest_source(PathBuf::from(url)).unwrap_err();
            assert_eq!(error, "manifest-source-must-be-local-or-absolute-https");
            assert!(!error.contains("secret"));
        }
    }

    #[cfg(all(feature = "asupersync-runtime", unix))]
    #[test]
    fn network_manifest_source_preserves_non_utf8_local_pathnames() {
        use std::os::unix::ffi::OsStringExt;
        use crate::artifact::pull::http::ManifestSource;
        let path = PathBuf::from(OsString::from_vec(b"/release/manifest-\xff.json".to_vec()));
        assert!(matches!(super::network_manifest_source(path.clone()),
            Ok(ManifestSource::Local(value)) if value == path));
    }

    #[cfg(feature = "asupersync-runtime")]
    #[test]
    fn remote_manifest_failures_keep_timeout_integrity_and_transport_exit_categories() {
        use crate::{artifact::pull::http::NetworkPullError, error::ErrorCode,
            hosted::HostedNetworkPullError};
        for error in [NetworkPullError::ManifestRequestTimeout,
            NetworkPullError::ManifestDownloadBudgetExceeded { limit: 3, downloaded_bytes: 3 }] {
            assert_eq!(super::network_download_error_code(&HostedNetworkPullError::Transfer(error)),
                ErrorCode::BudgetOrTimeout);
        }
        for error in [NetworkPullError::ManifestRedirect { detail: "forbidden host" },
            NetworkPullError::ManifestResponse { detail: "oversize" }] {
            assert_eq!(super::network_download_error_code(&HostedNetworkPullError::Transfer(error)),
                ErrorCode::ArtifactIntegrityOrFormatOrVersion);
        }
        assert_eq!(super::network_download_error_code(&HostedNetworkPullError::Transfer(
            NetworkPullError::ManifestBody { detail: "transport failed".to_owned() })),
            ErrorCode::Generic);
    }

    #[test]
    fn models_network_commands_expose_distinct_invocation_and_attempt_deadlines() {
        for mode in ["parts", "direct", "download"] {
            let mut args = vec!["fnlp", "models",
                if mode == "download" { "download-parts" } else { "acquire" },
                "--manifest", "/release/manifest.json", "--manifest-sha256",
                "abababababababababababababababababababababababababababababababab",
                "--memory-mib", "256", "--request-timeout-seconds", "3",
                "--timeout-seconds", "37"];
            if mode != "download" {
                args.extend(["--staging-output", "/models/model.stage", "--output", "/models/model.fnlpq"]);
            }
            if mode == "direct" { args.push("--direct"); }
            else { args.extend(["--parts-dir", "/release/parts"]); }
            let parsed = Cli::try_parse_from(&args).expect("both independent deadline bounds parse");
            let (attempt, invocation) = match parsed.command {
                Some(Command::Models { command: ModelsSubcommand::Acquire(command) }) =>
                    (command.request_timeout_seconds, command.timeout_seconds),
                Some(Command::Models { command: ModelsSubcommand::DownloadParts(command) }) =>
                    (command.request_timeout_seconds, command.timeout_seconds),
                _ => panic!("wrong network route"),
            };
            assert_eq!((attempt, invocation), (3, 37));
            let timeout = args.iter().position(|arg| *arg == "--timeout-seconds").unwrap() + 1;
            args[timeout] = "0";
            assert!(Cli::try_parse_from(&args).is_err(), "unbounded invocation cannot be requested");
        }
    }

    #[test]
    fn models_network_retry_allowance_is_explicit_bounded_and_part_scoped() {
        for mode in ["parts", "direct", "download"] {
            let base = vec!["fnlp", "models",
                if mode == "download" { "download-parts" } else { "acquire" },
                "--manifest", "/release/manifest.json", "--manifest-sha256",
                "abababababababababababababababababababababababababababababababab",
                "--memory-mib", "256"];
            let mut args = base;
            if mode != "download" {
                args.extend(["--staging-output", "/models/model.stage", "--output", "/models/model.fnlpq"]);
            }
            if mode == "direct" { args.push("--direct"); }
            else { args.extend(["--parts-dir", "/release/parts"]); }
            let allowance = |parsed: Cli| match parsed.command {
                Some(Command::Models { command: ModelsSubcommand::Acquire(command) }) =>
                    command.max_transient_retries,
                Some(Command::Models { command: ModelsSubcommand::DownloadParts(command) }) =>
                    command.max_transient_retries,
                _ => panic!("wrong network route"),
            };
            assert_eq!(allowance(Cli::try_parse_from(&args).unwrap()), 2);
            for (value, expected) in [("0", 0), ("1", 1), ("16", 16)] {
                let mut explicit = args.clone();
                explicit.extend(["--max-transient-retries", value]);
                assert_eq!(allowance(Cli::try_parse_from(&explicit).unwrap()), expected);
            }
            for invalid in ["17", "4294967296", "-1", "unlimited"] {
                let mut explicit = args.clone();
                explicit.extend(["--max-transient-retries", invalid]);
                assert!(Cli::try_parse_from(&explicit).is_err());
            }
        }
    }

    #[cfg(feature = "asupersync-runtime")]
    #[test]
    fn models_invocation_deadline_stays_terminal_through_local_cache_and_reconstruction() {
        use crate::artifact::pull::{LocalReconstructPhase, verify_local_release_cache};
        let mut control = ModelsPullControl::new(37).expect("finite invocation deadline");
        assert!(ModelsPullControl::new(0).is_none());
        assert!(ModelsPullControl::new(u64::MAX).is_none());
        let deadline = control.deadline;
        assert_eq!(control.checkpoint_at(deadline - std::time::Duration::from_secs(1)), None);
        assert_eq!(control.checkpoint_at(deadline), Some(DecodeCancellationKind::Deadline));
        // Once the enclosing run stops, a later stage cannot gain a new budget,
        // even if a caller presents an earlier observation time.
        assert_eq!(control.checkpoint_at(deadline - std::time::Duration::from_secs(10)),
            Some(DecodeCancellationKind::Deadline));
        let manifest = Path::new("must-not-open-after-invocation-deadline.json");
        let output = Path::new("must-not-open-after-invocation-deadline.fnlpq");
        let digest = "ab".repeat(32);
        let cache = verify_local_release_cache(manifest, &digest, output, |_| control.checkpoint(0));
        assert!(matches!(cache, Err(PullError::Cancelled { cause: DecodeCancellationKind::Deadline,
            progress }) if progress.phase == LocalReconstructPhase::VerifyArtifact));
        let reconstruction = reconstruct_local_release_with_options(&LocalReconstructRequest {
            manifest: manifest.to_owned(), expected_release_manifest_sha256: digest,
            parts_dir: PathBuf::from("must-not-open-after-invocation-deadline-parts"),
            staging_output: PathBuf::from("must-not-create-after-invocation-deadline.stage"),
            output: output.to_owned(),
        }, &LocalReconstructOptions::default(), |_| control.checkpoint(0));
        assert!(matches!(reconstruction, Err(PullError::Cancelled {
            cause: DecodeCancellationKind::Deadline, .. })));
    }

    #[test]
    fn models_reconstruct_requires_manifest_pin_parts_staging_and_final_paths() {
        let parsed = Cli::try_parse_from([
            "fnlp",
            "models",
            "reconstruct",
            "--manifest",
            "/release/model.manifest.json",
            "--manifest-sha256",
            "abababababababababababababababababababababababababababababababab",
            "--parts-dir",
            "/release",
            "--staging-output",
            "/models/model.fnlpq.stage",
            "--output",
            "/models/model.fnlpq",
        ])
        .expect("local reconstruction accepts every explicit authority");
        assert!(matches!(
            parsed.command,
            Some(Command::Models {
                command: ModelsSubcommand::Reconstruct(_)
            })
        ));
        assert!(
            Cli::try_parse_from([
                "fnlp",
                "models",
                "reconstruct",
                "--manifest",
                "/release/model.manifest.json",
                "--parts-dir",
                "/release",
                "--staging-output",
                "/models/model.fnlpq.stage",
                "--output",
                "/models/model.fnlpq",
            ])
            .is_err()
        );
    }

    #[test]
    fn models_reconstruct_resume_and_new_copy_budget_are_explicit() {
        for (flags, resume, budget) in [
            (vec![], false, None),
            (vec!["--resume"], true, None),
            (vec!["--max-copy-bytes", "137"], false, Some(137)),
            (vec!["--resume", "--max-copy-bytes", "0"], true, Some(0)),
        ] {
            let mut args = vec!["fnlp", "models", "reconstruct", "--manifest", "/release/manifest.json",
                "--manifest-sha256", "abababababababababababababababababababababababababababababababab",
                "--parts-dir", "/release", "--staging-output", "/models/model.stage",
                "--output", "/models/model.fnlpq"];
            args.extend(flags);
            let parsed = Cli::try_parse_from(args).unwrap();
            let Some(Command::Models { command: ModelsSubcommand::Reconstruct(command) }) = parsed.command
                else { panic!("wrong reconstruction route"); };
            assert_eq!(command.resume, resume);
            assert_eq!(command.max_copy_bytes, budget);
        }
    }

    #[test]
    fn models_reconstruct_budget_and_cancellation_keep_their_exit_categories() {
        use crate::{artifact::pull::{LocalReconstructPhase, LocalReconstructProgress, PullError},
            native_engine::decode::DecodeCancellationKind as Cause};
        assert_eq!(super::reconstruct_error_code(&PullError::CopyBudgetExceeded {
            limit: 137, copied_bytes: 137, retained_bytes: 137, artifact_bytes: 1000,
        }), crate::error::ErrorCode::BudgetOrTimeout);
        let progress = LocalReconstructProgress { phase: LocalReconstructPhase::VerifyPrefix,
            part_index: Some(0), verified_prefix_bytes: 0, copied_bytes: 0, artifact_bytes: 1000 };
        for (cause, code) in [(Cause::Deadline, crate::error::ErrorCode::BudgetOrTimeout),
            (Cause::User, crate::error::ErrorCode::Cancelled),
            (Cause::ResourceUnavailable, crate::error::ErrorCode::AdmissionOrResourceLimit)] {
            assert_eq!(super::reconstruct_error_code(&PullError::Cancelled { cause, progress }), code);
        }
        assert_eq!(super::reconstruct_error_code(&PullError::ResumePrefixMismatch { part: 0, offset: 13 }),
            crate::error::ErrorCode::ArtifactIntegrityOrFormatOrVersion);
    }

    #[cfg(feature = "asupersync-runtime")]
    #[test]
    fn models_network_timeout_and_cancellation_keep_their_exit_categories() {
        use asupersync::CancelKind as Cause;
        use crate::{artifact::pull::http::NetworkPullError, error::ErrorCode,
            hosted::HostedNetworkPullError};
        let classify = |error| super::network_download_error_code(
            &HostedNetworkPullError::Transfer(error),
        );
        assert_eq!(classify(NetworkPullError::RequestTimeout { part: 0, mirror: 1 }),
            ErrorCode::BudgetOrTimeout);
        assert_eq!(classify(NetworkPullError::Transport {
            part: 0, mirror: 1, kind: std::io::ErrorKind::ConnectionReset,
        }), ErrorCode::Generic);
        assert_eq!(classify(NetworkPullError::HttpStatus {
            part: 0, mirror: 1, status: 503, retry_after: Some(std::time::Duration::from_secs(5)),
        }), ErrorCode::Generic);
        assert_eq!(classify(NetworkPullError::DownloadBudgetExceeded {
            limit: 137, downloaded_bytes: 137, retained_bytes: 137, total_bytes: 1000, part: 0,
        }), ErrorCode::BudgetOrTimeout);
        for (cause, expected) in [
            (Some(Cause::Timeout), ErrorCode::BudgetOrTimeout),
            (Some(Cause::Deadline), ErrorCode::BudgetOrTimeout),
            (Some(Cause::PollQuota), ErrorCode::BudgetOrTimeout),
            (Some(Cause::CostBudget), ErrorCode::BudgetOrTimeout),
            (Some(Cause::ResourceUnavailable), ErrorCode::AdmissionOrResourceLimit),
            (Some(Cause::FailFast), ErrorCode::Generic),
            (Some(Cause::LinkedExit), ErrorCode::Generic),
            (Some(Cause::RaceLost), ErrorCode::Generic),
            (Some(Cause::User), ErrorCode::Cancelled),
            (Some(Cause::ParentCancelled), ErrorCode::Cancelled),
            (Some(Cause::Shutdown), ErrorCode::Cancelled),
            (None, ErrorCode::Cancelled),
        ] {
            assert_eq!(classify(NetworkPullError::Cancelled { cause, part: Some(0) }), expected);
        }
    }

    #[test]
    fn models_derive_requires_explicit_generic_arch_and_model_root() {
        let parsed = Cli::try_parse_from([
            "fnlp",
            "models",
            "derive",
            "--generic",
            "/models/generic.fnlpq",
            "--arch",
            "x86-avx2",
            "--model-dir",
            "/models",
        ])
        .expect("derive command accepts exact explicit paths");
        assert!(matches!(
            parsed.command,
            Some(Command::Models {
                command: ModelsSubcommand::Derive(_)
            })
        ));
        assert!(
            Cli::try_parse_from([
                "fnlp",
                "models",
                "derive",
                "--generic",
                "/models/generic.fnlpq",
                "--arch",
                "x86-avx2",
            ])
            .is_err()
        );
    }

    #[test]
    fn convert_reference_invocation_requires_every_named_authority() {
        let missing_converter_commit = match Cli::try_parse_from([
            "fnlp",
            "convert",
            "--source",
            "/models/nanbeige-source",
            "--source-manifest",
            "docs/truth-pack/nanbeige4.2-3b.source.json",
            "--recipe",
            "nanbeige42-int8-v1",
            "--arch",
            "generic",
            "-o",
            "nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq",
        ]) {
            Ok(_) => panic!("the receipt-producing invocation requires converter provenance"),
            Err(error) => error,
        };
        assert_eq!(
            missing_converter_commit.kind(),
            ErrorKind::MissingRequiredArgument
        );

        let convert = Cli::try_parse_from([
            "fnlp",
            "convert",
            "--source",
            "/models/nanbeige-source",
            "--source-manifest",
            "docs/truth-pack/nanbeige4.2-3b.source.json",
            "--recipe",
            "nanbeige42-int8-v1",
            "--arch",
            "generic",
            "-o",
            "nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq",
            "--converter-commit",
            "0123456789abcdef0123456789abcdef01234567",
        ])
        .expect("fully authority-bound reference conversion invocation parses");
        assert!(matches!(convert.command, Some(Command::Convert(..))));
    }

    #[test]
    fn invalid_planned_tensor_name_refuses_before_source_traversal() {
        let invalid_plan = GenericPayloadPlan {
            tensors: vec![GenericTensorLayout {
                source_name: "model.layers[0].self_attn.k_proj.weight".to_owned(),
                internal_name: "layer[0].attn.k".to_owned(),
                stage: StorageStage::Int8Stage2B,
                shape: vec![1, 1],
                quantization: "portable-int8-row-v1".to_owned(),
                data: OutputRange {
                    name: "layer[0].attn.k.data".to_owned(),
                    offset: 0,
                    len: 1,
                },
                scale: OutputRange {
                    name: "layer[0].attn.k.scale".to_owned(),
                    offset: 0,
                    len: 4,
                },
                row_sum: OutputRange {
                    name: "layer[0].attn.k.row_sum".to_owned(),
                    offset: 0,
                    len: 4,
                },
            }],
            payload_bytes: 1,
            scale_bytes: 4,
            row_sum_bytes: 4,
        };

        let error = validate_generic_tensor_authorities(&invalid_plan)
            .expect_err("an invalid header authority must reject before a source pass");
        assert!(error.contains("invalid tensor.name authority identifier"));
    }

    #[test]
    fn internal_route_spelling_is_not_the_artifact_tensor_authority() {
        let plan = GenericPayloadPlan {
            tensors: vec![GenericTensorLayout {
                source_name: "model.layers.0.self_attn.k_proj.weight".to_owned(),
                internal_name: "layer[0].attn.k".to_owned(),
                stage: StorageStage::Int8Stage2B,
                shape: vec![1, 1],
                quantization: "portable-int8-row-v1".to_owned(),
                data: OutputRange {
                    name: "layer[0].attn.k.data".to_owned(),
                    offset: 0,
                    len: 1,
                },
                scale: OutputRange {
                    name: "layer[0].attn.k.scale".to_owned(),
                    offset: 0,
                    len: 4,
                },
                row_sum: OutputRange {
                    name: "layer[0].attn.k.row_sum".to_owned(),
                    offset: 0,
                    len: 4,
                },
            }],
            payload_bytes: 1,
            scale_bytes: 4,
            row_sum_bytes: 4,
        };

        validate_generic_tensor_authorities(&plan)
            .expect("the source census name, not a route nickname, reaches the artifact header");
    }

    #[test]
    fn logical_tensor_header_uses_the_source_census_authority() {
        let entry = TensorCensusEntry {
            name: "model.layers.0.self_attn.k_proj.weight".to_owned(),
            dtype: SafetensorDtype::Bf16,
            shape: vec![1, 1],
            len: 2,
        };
        let layout = GenericTensorLayout {
            source_name: entry.name.clone(),
            internal_name: "layer[0].attn.k".to_owned(),
            stage: StorageStage::Int8Stage2B,
            shape: entry.shape.clone(),
            quantization: "portable-int8-row-v1".to_owned(),
            data: OutputRange {
                name: "layer[0].attn.k.data".to_owned(),
                offset: 0,
                len: 1,
            },
            scale: OutputRange {
                name: "layer[0].attn.k.scale".to_owned(),
                offset: 0,
                len: 4,
            },
            row_sum: OutputRange {
                name: "layer[0].attn.k.row_sum".to_owned(),
                offset: 0,
                len: 4,
            },
        };

        let tensor = LogicalTensorFirstPass::new(&entry, &layout)
            .expect("source-census tensor declaration is structurally valid");
        assert_eq!(tensor.input.name, entry.name);
    }

    #[test]
    fn frozen_source_census_names_all_satisfy_the_header_authority_grammar() {
        for entry in expected_nanbeige42_census() {
            validate_authority_identifier("tensor.name", &entry.name)
                .expect("every frozen source-census name must be writer-valid");
        }
    }

    #[test]
    fn conversion_stage_is_a_sibling_never_the_final_destination() {
        let destination = Path::new("/models/nanbeige.fnlpq");
        let stage = conversion_staging_path(destination, 0).expect("named final destination");
        let later_stage =
            conversion_staging_path(destination, 1).expect("second retained staging name");
        assert_eq!(stage.parent(), destination.parent());
        assert_ne!(stage, destination);
        assert_ne!(stage, later_stage);
        assert_eq!(
            stage.file_name().and_then(|name| name.to_str()),
            Some(".nanbeige.fnlpq.fnlpq-stage.0")
        );
    }

    #[test]
    fn robot_plan_accepts_memory_budget_alias_and_preserves_explicit_terms() {
        let parsed = Cli::try_parse_from([
            "fnlp",
            "robot",
            "plan",
            "--ctx",
            "8192",
            "--batch",
            "64",
            "--quant",
            "int8",
            "--memory-budget",
            "999999999999",
            "--fixed-mapped-bytes",
            "1000",
            "--fixed-resident-bytes",
            "900",
            "--kv-page-metadata-per-token",
            "7",
        ])
        .expect("robot plan accepts the documented budget alias");
        let Some(Command::Robot {
            command: RobotSubcommand::Plan(command),
        }) = parsed.command
        else {
            panic!("robot plan must parse to its typed command");
        };
        let request = command
            .admission_request()
            .expect("complete plan values convert to admission request");
        assert_eq!(request.context_tokens, 8_192);
        assert_eq!(request.batch_rows, 64);
        assert_eq!(request.kv_quantization, KvCacheQuantization::Int8F32Scales);
        assert_eq!(request.local_memory_budget_bytes, Some(999_999_999_999));
        assert_eq!(
            request
                .fixed_residency
                .expect("fixed terms exist")
                .mapped_bytes,
            1_000
        );
        assert_eq!(
            request
                .fixed_residency
                .expect("fixed terms exist")
                .resident_bytes,
            900
        );
        assert_eq!(request.kv_page_metadata_bytes_per_token, Some(7));
    }

    /// A staging file created on the armed path is unlinked when the guard
    /// drops, closing the bug class where every refusal path between
    /// `create_conversion_stage` and a successful publish left an orphan
    /// `.{name}.fnlpq-stage.*` behind.
    #[test]
    fn armed_conversion_staging_guard_unlinks_on_drop() {
        let staging_dir = std::env::temp_dir().join(format!(
            "fnlp-cr-001-armed-drop-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&staging_dir).expect("create scratch dir");
        let staging_path = staging_dir.join("artifact.fnlpq-stage.0");
        fs::write(&staging_path, b"partial streaming bytes").expect("seed staging file");

        {
            let _guard = super::ConversionStagingGuard::new(staging_path.clone());
        }
        assert!(
            !staging_path.exists(),
            "armed guard must unlink the staging file on drop; left {}",
            staging_path.display()
        );
        let _ = fs::remove_dir_all(&staging_dir);
    }

    /// A staging file promoted by `publish_explicit_conversion_stage` is
    /// read-only; an armed guard dropped after publish must still clear the
    /// read-only flag and unlink the file when the publish step itself
    /// failed and the caller never defused the guard.
    #[test]
    fn armed_guard_unlinks_read_only_staging_after_publish_failure() {
        let staging_dir = std::env::temp_dir().join(format!(
            "fnlp-cr-001-readonly-drop-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&staging_dir).expect("create scratch dir");
        let staging_path = staging_dir.join("artifact.fnlpq-stage.0");
        fs::write(&staging_path, b"forensic copy").expect("seed staging file");
        let mut permissions = fs::metadata(&staging_path)
            .expect("stat staging")
            .permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&staging_path, permissions).expect("make read-only");

        {
            let _guard = super::ConversionStagingGuard::new(staging_path.clone());
        }
        assert!(
            !staging_path.exists(),
            "armed guard must clear read-only and unlink on drop; left {}",
            staging_path.display()
        );
        let _ = fs::remove_dir_all(&staging_dir);
    }

    /// A defused guard does not unlink the file: a successful publish path
    /// keeps the forensic copy intact, and the guard's drop is a no-op.
    #[test]
    fn defused_guard_preserves_the_staging_file() {
        let staging_dir = std::env::temp_dir().join(format!(
            "fnlp-cr-001-defuse-keep-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&staging_dir).expect("create scratch dir");
        let staging_path = staging_dir.join("artifact.fnlpq-stage.0");
        fs::write(&staging_path, b"forensic copy").expect("seed staging file");

        {
            let guard = super::ConversionStagingGuard::new(staging_path.clone());
            guard.defuse();
        }
        assert!(
            staging_path.exists(),
            "defused guard must not unlink the staging file; missing {}",
            staging_path.display()
        );
        let _ = fs::remove_dir_all(&staging_dir);
    }
}
