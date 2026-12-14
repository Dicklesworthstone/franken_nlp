//! Explicit local native files. Never enters the model-root transaction.

use crate::{
    artifact::packing::NativePackingTarget,
    error::{Cancellation, CancellationKind, ErrorCode},
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
};
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
use crate::artifact::packing::streaming::NativeDerivationControl;
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

pub(super) fn run(
    generic: &Path,
    target: NativePackingTarget,
    output: Option<PathBuf>,
    verify: Option<PathBuf>,
    control: &mut dyn DecodeStepControl,
) -> ExitCode {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let checks = NativeDerivationControl::new(control);
        match execute(generic, target, output, verify, &checks) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                if let Some(cause) = checks.cancelled() {
                    eprintln!("MODELS_DERIVE RESULT=FAIL stage={} cause={cause:?} publication={} recovery={} cache-activation=NOT-ATTEMPTED",
                        failure.stage, failure.publication, failure.recovery());
                } else {
                    eprintln!("MODELS_DERIVE RESULT=FAIL stage={} publication={} recovery={} cache-activation=NOT-ATTEMPTED",
                        failure.stage, failure.publication, failure.recovery());
                }
                failure.code.as_process_exit()
            }
        }
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _ = (generic, target, output, verify, control);
        eprintln!("MODELS_DERIVE RESULT=REFUSED stage=unsupported-local-io");
        ErrorCode::AdmissionOrResourceLimit.as_process_exit()
    }
}

/// No underlying supervised error travels with DecodeStepControl. Preserve
/// every kind and let the frozen CLI policy choose Generic for an unattributed
/// FailFast/LinkedExit or an invalid root-terminal RaceLost.
pub(super) fn cancellation_code(cause: DecodeCancellationKind) -> ErrorCode {
    let kind = match cause {
        DecodeCancellationKind::User => CancellationKind::User,
        DecodeCancellationKind::Timeout => CancellationKind::Timeout,
        DecodeCancellationKind::Deadline => CancellationKind::Deadline,
        DecodeCancellationKind::PollQuota => CancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget => CancellationKind::CostBudget,
        DecodeCancellationKind::FailFast => CancellationKind::FailFast,
        DecodeCancellationKind::RaceLost => CancellationKind::RaceLost,
        DecodeCancellationKind::ParentCancelled => CancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable => CancellationKind::ResourceUnavailable,
        DecodeCancellationKind::Shutdown => CancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit => CancellationKind::LinkedExit,
    };
    Cancellation::new(kind).exit_code()
}

#[derive(Debug)]
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
struct Failure {
    stage: &'static str,
    code: ErrorCode,
    publication: &'static str,
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl Failure {
    fn recovery(&self) -> &'static str {
        match self.publication {
            "complete" | "uncertain" => "verify-retained-output",
            _ => "none",
        }
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
struct Invocation<'a, 'control> {
    checks: &'a NativeDerivationControl<'control>,
    publication: &'static str,
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
impl Invocation<'_, '_> {
    fn failure(&self, stage: &'static str, code: ErrorCode) -> Failure {
        Failure { stage, code, publication: self.publication }
    }

    fn check(&self, stage: &'static str) -> Result<(), Failure> {
        self.checks.check().map_err(|_| self.failure(stage,
            self.checks.cancelled().map_or(ErrorCode::Generic, cancellation_code)))
    }

    fn complete<T, E>(
        &self,
        stage: &'static str,
        code: ErrorCode,
        result: Result<T, E>,
    ) -> Result<T, Failure> {
        self.check(stage)?;
        result.map_err(|_| self.failure(stage, code))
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
    checks: &NativeDerivationControl<'_>,
) -> Result<(), Failure> {
    use crate::{
        artifact::packing::streaming::NativeDerivation,
        local_io::{Destination, LocalIoError, open_document},
    };
    let resource = ErrorCode::AdmissionOrResourceLimit;
    let integrity = ErrorCode::ArtifactIntegrityOrFormatOrVersion;
    let mut invocation = Invocation { checks, publication: "not-attempted" };
    if output.is_some() == verify.is_some() {
        return Err(invocation.failure("arguments", ErrorCode::Usage));
    }
    invocation.check("admission")?;
    // Reject unsafe destinations and conflicts before scanning a multi-GiB model.
    let destination = invocation.complete("private-output", resource, output
        .as_deref()
        .map(Destination::prepare)
        .transpose())?;
    let existing = invocation.complete("open-derived", ErrorCode::ModelNotFound, verify
        .as_deref()
        .map(open_document)
        .transpose())?;
    let source = invocation.complete("open-generic", ErrorCode::ModelNotFound, open_document(generic))?;
    let plan = invocation.complete("plan", integrity,
        NativeDerivation::prepare_with_control(source, target, checks))?;
    let (mode, checked) = match (destination, existing) {
        (Some(destination), None) => {
            invocation.check("write-staging")?;
            let stage = invocation.complete("write-staging", resource, destination
                .stage_with(|file| {
                    plan.write_to_with_control(file, checks)
                        .map(|_| ())
                        .map_err(|_| LocalIoError::Io)
                }))?;
            let file = invocation.complete("open-staging", resource, stage.open_for_verification())?;
            let checked = invocation.complete("differential", integrity, plan.verify_with_control(file, checks))?;
            invocation.check("publish")?;
            let published = stage.publish();
            invocation.publication = match &published {
                Ok(()) => "complete",
                Err(LocalIoError::PublicationUncertain) => "uncertain",
                Err(_) => "not-attempted",
            };
            let phase = if invocation.publication == "uncertain" { "publication-uncertain" } else { "publish" };
            // Publication cannot be rolled back on late cancellation. Preserve
            // the complete file and require the read-only --verify recovery path.
            invocation.complete(phase, resource, published)?;
            ("export", checked)
        }
        (None, Some(file)) => (
            "verify",
            invocation.complete("differential", integrity, plan.verify_with_control(file, checks))?,
        ),
        _ => return Err(invocation.failure("arguments", ErrorCode::Usage)),
    };
    invocation.check("completion")?;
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

#[cfg(all(test, target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests;
