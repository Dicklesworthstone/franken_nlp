use super::*;
use crate::artifact::format::{
    BF16_VERBATIM_V1, CanonicalDtype, FnlpqWriterInput, SectionPayload,
    logical_model_sha256, logical_tensor_sha256, write,
};
use std::{fs, path::PathBuf, sync::atomic::{AtomicU64, Ordering}};

const TARGET: NativePackingTarget = NativePackingTarget::X86Avx2;

pub(crate) struct Control<F>(pub(crate) F);

impl<F: FnMut() -> Option<DecodeCancellationKind>> DecodeStepControl for Control<F> {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { (self.0)() }
}

pub(crate) fn directory(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("fnlp-derive-{label}-{}-{nonce}-{}",
        std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::create_dir(&path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    path
}

pub(crate) fn generic_bytes() -> Vec<u8> {
    let model = "NativeDerivationFixture";
    let revision = "f56ec5a9650268aa098496734743c25ea778bd2d";
    let payload = [0x80_u8, 0x3f].repeat(40_000);
    let tensor = logical_tensor_sha256("fixture.weight", "bf16", &[40_000],
        BF16_VERBATIM_V1, &payload, &[], &[]).unwrap();
    let logical = logical_model_sha256(model, revision, &[tensor], &[
        ("model_config", b"{}"), ("tokenizer_model", b"fixture-tokenizer"),
        ("tokenizer_config", b"{}"), ("chat_template", b"{{ messages }}"),
    ]).unwrap();
    write(&FnlpqWriterInput {
        model_id: model.to_owned(), revision: revision.to_owned(), recipe_id: "fixture-v1".to_owned(),
        source_root_sha256: "a".repeat(64), logical_model_sha256: hex_lower(&logical),
        sections: vec![
            SectionPayload::new("generic-payload", SectionKind::GenericTensorPayload, payload, 64),
            SectionPayload::new("generic-scales", SectionKind::GenericTensorScales, Vec::new(), 8),
            SectionPayload::new("generic-row-sums", SectionKind::GenericTensorRowSums, Vec::new(), 8),
            SectionPayload::new("tokenizer-model", SectionKind::TokenizerModel, b"fixture-tokenizer".to_vec(), 8),
            SectionPayload::new("model-config", SectionKind::ModelConfig, b"{}".to_vec(), 8),
            SectionPayload::new("tokenizer-config", SectionKind::TokenizerConfig, b"{}".to_vec(), 8),
            SectionPayload::new("chat-template", SectionKind::ChatTemplate, b"{{ messages }}".to_vec(), 8),
            SectionPayload::new("license-bundle", SectionKind::LicenseBundle, b"fixture license".to_vec(), 8),
        ],
        tensors: vec![TensorInput {
            name: "fixture.weight".to_owned(), canonical_dtype: CanonicalDtype::Bf16, shape: vec![40_000],
            canonical_logical_sha256: hex_lower(&tensor), quantization: BF16_VERBATIM_V1.to_owned(),
            data: SectionRange::new("generic-payload", 0, 80_000),
            scale: SectionRange::new("generic-scales", 0, 0),
            row_sum: SectionRange::new("generic-row-sums", 0, 0),
        }],
        packing_sets: vec![PackingSetInput {
            id: "generic".to_owned(), target: ArchTarget::Generic,
            section_names: ["generic-payload", "generic-scales", "generic-row-sums"]
                .into_iter().map(str::to_owned).collect(),
        }],
    }).unwrap().bytes
}

fn file(bytes: &[u8]) -> File {
    let path = directory("file").join("input.fnlpq");
    let mut file = fs::OpenOptions::new().create_new(true).read(true).write(true).open(path).unwrap();
    file.write_all(bytes).unwrap();
    file.rewind().unwrap();
    file
}

fn refused<T>(result: Result<T, PackingError>) -> PackingError {
    match result { Err(error) => error, Ok(_) => panic!("cancelled derivation unexpectedly completed") }
}

#[test]
fn preparation_preserves_all_causes_before_reading_and_latches_terminal_control() {
    use DecodeCancellationKind as Cause;
    let empty = file(&[]);
    for cause in [Cause::User, Cause::Timeout, Cause::Deadline, Cause::PollQuota, Cause::CostBudget,
        Cause::FailFast, Cause::RaceLost, Cause::ParentCancelled, Cause::ResourceUnavailable,
        Cause::Shutdown, Cause::LinkedExit] {
        let polls = Cell::new(0);
        let mut control = Control(|| {
            polls.set(polls.get() + 1);
            (polls.get() == 1).then_some(cause)
        });
        let checks = NativeDerivationControl::new(&mut control);
        assert_eq!(refused(NativeDerivation::prepare_with_control(empty.try_clone().unwrap(), TARGET, &checks)),
            PackingError::Cancelled(cause));
        assert_eq!(checks.check(), Err(PackingError::Cancelled(cause)));
        assert_eq!(checks.cancelled(), Some(cause));
        assert_eq!(polls.get(), 1, "a terminal owner is never renewed");
    }
}

#[test]
fn the_same_owner_spans_prepare_write_and_verify_without_changing_candidate_bytes() {
    let source = generic_bytes();
    let cancelled = Cell::new(false);
    let mut control = Control(|| cancelled.get().then_some(DecodeCancellationKind::PollQuota));
    let checks = NativeDerivationControl::new(&mut control);
    let plan = NativeDerivation::prepare_with_control(file(&source), TARGET, &checks).unwrap();
    cancelled.set(true);
    let mut bytes = Vec::new();
    assert_eq!(refused(plan.write_to_with_control(&mut bytes, &checks)),
        PackingError::Cancelled(DecodeCancellationKind::PollQuota));
    assert!(bytes.is_empty());
    cancelled.set(false);
    assert_eq!(refused(plan.verify_with_control(file(&[]), &checks)),
        PackingError::Cancelled(DecodeCancellationKind::PollQuota));

    let mut next = Control(|| None);
    let fresh = NativeDerivationControl::new(&mut next);
    let written = plan.write_to_with_control(&mut bytes, &fresh).unwrap();
    let checked = plan.verify_with_control(file(&bytes), &fresh).unwrap();
    assert_eq!(written, checked);
    let expected = crate::artifact::packing::derive_native_packing(source, TARGET, TILE_TABLE_VERSION_V1).unwrap();
    assert_eq!(bytes, expected.bytes, "controlled and materialized derivations retain the same canonical layout");
}

#[test]
fn cancelled_sink_returns_the_typed_cause_and_stops_after_a_bounded_write() {
    struct Sink<'a> { cancelled: &'a Cell<bool>, bytes: Vec<u8>, largest: usize }
    impl Write for Sink<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.largest = self.largest.max(bytes.len());
            self.bytes.extend_from_slice(bytes);
            if bytes.len() == CHUNK { self.cancelled.set(true); }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> { Ok(()) }
    }
    let plan = NativeDerivation::prepare(file(&generic_bytes()), TARGET).unwrap();
    let cancelled = Cell::new(false);
    let mut control = Control(|| cancelled.get().then_some(DecodeCancellationKind::Deadline));
    let checks = NativeDerivationControl::new(&mut control);
    let mut sink = Sink { cancelled: &cancelled, bytes: Vec::new(), largest: 0 };
    assert_eq!(refused(plan.write_to_with_control(&mut sink, &checks)),
        PackingError::Cancelled(DecodeCancellationKind::Deadline));
    assert_eq!(sink.largest, CHUNK);
    assert!(sink.bytes.len() < 80_000, "the remaining payload was not emitted");
    let prefix = sink.bytes.clone();
    cancelled.set(false);
    assert_eq!(refused(plan.write_to_with_control(&mut sink, &checks)),
        PackingError::Cancelled(DecodeCancellationKind::Deadline));
    assert_eq!(sink.bytes, prefix);
    assert_ne!(checks.check_io().unwrap_err().kind(), io::ErrorKind::Interrupted,
        "write_all must not retry a terminal cause forever");
}

#[test]
fn verification_cannot_succeed_after_cancellation_and_never_changes_retained_bytes() {
    let plan = NativeDerivation::prepare(file(&generic_bytes()), TARGET).unwrap();
    let mut bytes = Vec::new();
    plan.write_to(&mut bytes).unwrap();
    let retained = file(&bytes);
    let polls = Cell::new(0);
    let mut counter = Control(|| { polls.set(polls.get() + 1); None });
    plan.verify_with_control(retained.try_clone().unwrap(), &NativeDerivationControl::new(&mut counter)).unwrap();
    let total = polls.get();
    assert!(total > 10, "verification includes streamed authentication and replay");
    for stop in [1, total / 2, total] {
        let seen = Cell::new(0);
        let mut control = Control(|| {
            seen.set(seen.get() + 1);
            (seen.get() == stop).then_some(DecodeCancellationKind::CostBudget)
        });
        let checks = NativeDerivationControl::new(&mut control);
        assert_eq!(refused(plan.verify_with_control(retained.try_clone().unwrap(), &checks)),
            PackingError::Cancelled(DecodeCancellationKind::CostBudget));
        assert_eq!(checks.check(), Err(PackingError::Cancelled(DecodeCancellationKind::CostBudget)));
        assert_eq!(seen.get(), stop);
        let mut current = retained.try_clone().unwrap();
        current.rewind().unwrap();
        let mut observed = Vec::new();
        current.read_to_end(&mut observed).unwrap();
        assert_eq!(observed, bytes);
    }
    plan.verify(retained).unwrap();
}
