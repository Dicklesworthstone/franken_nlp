use super::*;
use crate::artifact::packing::streaming::tests::{Control, directory, generic_bytes};
use std::{cell::Cell, fs};

const TARGET: NativePackingTarget = NativePackingTarget::X86Avx2;

#[test]
fn admission_cancellation_precedes_any_path_io() {
    let root = directory("admission");
    let polls = Cell::new(0);
    let mut control = Control(|| {
        polls.set(polls.get() + 1);
        (polls.get() == 1).then_some(DecodeCancellationKind::LinkedExit)
    });
    let checks = NativeDerivationControl::new(&mut control);
    let failure = execute(&root.join("missing-source"), TARGET, Some(root.join("output")), None, &checks).unwrap_err();
    assert_eq!(failure.stage, "admission");
    assert_eq!(failure.code, ErrorCode::Generic);
    assert_eq!(checks.cancelled(), Some(DecodeCancellationKind::LinkedExit));
    assert_eq!(polls.get(), 1);
    assert_eq!(fs::read_dir(root).unwrap().count(), 0);
}

#[test]
fn cancellation_during_staging_never_publishes_a_partial_native_file() {
    let root = directory("stage-cancel");
    let source = root.join("generic.fnlpq");
    let output = root.join("native.fnlpq");
    let bytes = generic_bytes();
    fs::write(&source, &bytes).unwrap();
    let observed_write = Cell::new(false);
    let mut control = Control(|| {
        let staged_payload = fs::read_dir(&root).unwrap().any(|entry| {
            let entry = entry.unwrap();
            entry.file_name().as_encoded_bytes().ends_with(b".part")
                && entry.metadata().unwrap().len() > 32 * 1024
        });
        observed_write.set(observed_write.get() || staged_payload);
        staged_payload.then_some(DecodeCancellationKind::CostBudget)
    });
    let checks = NativeDerivationControl::new(&mut control);
    let failure = execute(&source, TARGET, Some(output.clone()), None, &checks).unwrap_err();
    assert!(observed_write.get());
    assert_eq!(failure.code, ErrorCode::BudgetOrTimeout);
    assert_eq!(failure.publication, "not-attempted");
    assert_eq!(checks.cancelled(), Some(DecodeCancellationKind::CostBudget));
    assert!(!output.exists());
    assert_eq!(fs::read(&source).unwrap(), bytes);
    assert_eq!(fs::read_dir(root).unwrap().count(), 1, "only the immutable source remains");
}

#[test]
fn late_cancellation_preserves_published_output_and_recovery_reverifies_without_replacing() {
    let root = directory("published-cancel");
    let source = root.join("generic.fnlpq");
    let output = root.join("native.fnlpq");
    fs::write(&source, generic_bytes()).unwrap();
    // A deadline can fire while hard-link publication or directory sync is
    // in flight. The next checkpoint must report failure without unlinking.
    let mut control = Control(|| output.exists().then_some(DecodeCancellationKind::Deadline));
    let checks = NativeDerivationControl::new(&mut control);
    let failure = execute(&source, TARGET, Some(output.clone()), None, &checks).unwrap_err();
    assert_eq!(failure.code, ErrorCode::BudgetOrTimeout);
    assert_eq!(failure.publication, "complete");
    assert_eq!(failure.recovery(), "verify-retained-output");
    let bytes = fs::read(&output).unwrap();
    assert!(!bytes.is_empty());

    let mut next = Control(|| None);
    let fresh = NativeDerivationControl::new(&mut next);
    execute(&source, TARGET, None, Some(output.clone()), &fresh).unwrap();
    let refusal = execute(&source, TARGET, Some(output.clone()), None, &fresh).unwrap_err();
    assert_eq!(refusal.stage, "private-output");
    assert_eq!(refusal.code, ErrorCode::AdmissionOrResourceLimit);
    assert_eq!(fs::read(&output).unwrap(), bytes);
    assert_eq!(fs::read_dir(root).unwrap().count(), 2, "recovery adds no stage or sidecar");
}
