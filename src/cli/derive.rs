//! Explicit local native files. Never enters the model-root transaction.

use crate::{artifact::packing::NativePackingTarget, error::ErrorCode};
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

pub(super) fn run(
    generic: &Path,
    target: NativePackingTarget,
    output: Option<PathBuf>,
    verify: Option<PathBuf>,
) -> ExitCode {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        match execute(generic, target, output, verify) {
            Ok(()) => ExitCode::SUCCESS,
            Err((stage, code)) => {
                eprintln!("MODELS_DERIVE RESULT=FAIL stage={stage} cache-activation=NOT-ATTEMPTED");
                code.as_process_exit()
            }
        }
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _ = (generic, target, output, verify);
        eprintln!("MODELS_DERIVE RESULT=REFUSED stage=unsupported-local-io");
        ErrorCode::AdmissionOrResourceLimit.as_process_exit()
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn execute(
    generic: &Path,
    target: NativePackingTarget,
    output: Option<PathBuf>,
    verify: Option<PathBuf>,
) -> Result<(), (&'static str, ErrorCode)> {
    use crate::{
        artifact::packing::streaming::NativeDerivation,
        local_io::{Destination, LocalIoError, open_document},
    };
    let resource = ErrorCode::AdmissionOrResourceLimit;
    let integrity = ErrorCode::ArtifactIntegrityOrFormatOrVersion;
    // Reject unsafe destinations and conflicts before scanning a multi-GiB model.
    let destination = output
        .as_deref()
        .map(Destination::prepare)
        .transpose()
        .map_err(|_| ("private-output", resource))?;
    let existing = verify
        .as_deref()
        .map(open_document)
        .transpose()
        .map_err(|_| ("open-derived", ErrorCode::ModelNotFound))?;
    let source = open_document(generic).map_err(|_| ("open-generic", ErrorCode::ModelNotFound))?;
    let plan = NativeDerivation::prepare(source, target).map_err(|_| ("plan", integrity))?;
    let (mode, checked) = match (destination, existing) {
        (Some(destination), None) => {
            let stage = destination
                .stage_with(|file| {
                    plan.write_to(file)
                        .map(|_| ())
                        .map_err(|_| LocalIoError::Io)
                })
                .map_err(|_| ("write-staging", resource))?;
            let file = stage
                .open_for_verification()
                .map_err(|_| ("open-staging", resource))?;
            let checked = plan.verify(file).map_err(|_| ("differential", integrity))?;
            stage.publish().map_err(|err| match err {
                LocalIoError::PublicationUncertain => ("publication-uncertain", resource),
                _ => ("publish", resource),
            })?;
            ("export", checked)
        }
        (None, Some(file)) => (
            "verify",
            plan.verify(file).map_err(|_| ("differential", integrity))?,
        ),
        _ => return Err(("arguments", ErrorCode::Usage)),
    };
    let address = plan.address();
    eprintln!(
        "MODELS_DERIVE RESULT=PASS mode={mode} packing={} generic-sha256={} content-address={} fnlpq-file-sha256={} bytes={} differential=PASS status=candidate cache-activation=NOT-ATTEMPTED",
        address.packing_id,
        address.whole_artifact_sha256,
        address.content_address,
        checked
            .fnlpq_file_sha256
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>(),
        checked.file_len,
    );
    Ok(())
}
