#![deny(unsafe_code)]
// The complete assay-discovery JSON schema exceeds the default macro depth.
#![recursion_limit = "256"]
#![cfg_attr(all(target_arch = "aarch64", target_endian = "little"), feature(stdarch_neon_i8mm))]
// Candidate staging must inspect the held file's link count before mutation.
#![cfg_attr(windows, feature(windows_by_handle))]

pub mod artifact;
pub mod assay;
mod assay_cli;
pub mod batch;
pub mod calibration;
mod candidate_cli;
pub mod canonjson;
pub mod cli;
pub mod constrained_decoder;
pub mod corpus;
pub mod error;
pub mod execution_identity;
pub mod grammar;
#[cfg(feature = "asupersync-runtime")]
pub mod hosted;
pub mod jobs;
#[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
mod job_cli;
mod local_io;
pub mod native_engine;
pub mod orchestrator;
pub mod receipt;
mod redaction_cli;
pub mod robot;
pub mod shared_model_store;
pub mod shared_prefix_decoder;
pub mod storage;
pub mod tasks;
pub mod template;
pub mod textutil;
pub mod text_batch;
mod text_cli;
pub mod tokenizer;
pub mod validation;

pub use orchestrator::{
    AdmissionBuildError, AdmissionCertificate, AdmissionDecision, AdmissionError,
    AdmissionRejection, AdmissionRequest, AdmissionReservation, AdmissionTerm, AdmissionTerms,
    BF16_KV_BYTES_PER_TOKEN, BlockingClosureGuard, CommittedAdmission, CommittedMemory,
    DEFAULT_CONTEXT_TOKEN_CAP, EngineBuildError, EngineCallGuard, EngineLease, EngineResources,
    FULL_F32_LOGIT_ROW_BYTES, INT8_KV_F16_SCALE_BYTES_PER_TOKEN, INT8_KV_F32_SCALE_BYTES_PER_TOKEN,
    INT8_KV_PAYLOAD_BYTES_PER_TOKEN, KvCacheQuantization, LeakResponsePolicy, MemoryClass,
    MemoryClassCharge, MemoryReservation, MemorySnapshot, NlpEngine, NlpEngineBuilder,
    OutstandingClosureSnapshot, ReentrantCall, ReservationError, ResidencyAccounting,
    ResourceBrokerError, ResourceConfigConflict, ResourceConfigError, ResourceConfigField,
    ResourceConfigValue, ResourceHostConfig, RuntimeHostError, RuntimePreset, ThreadInventory,
    install_process_resources, installed_process_resources,
};

pub fn cli_main() -> std::process::ExitCode {
    cli::cli_main()
}
