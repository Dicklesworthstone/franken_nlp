//! Deterministic metadata-transport fixtures; no public network or model IO.
use super::*;
use std::{io, rc::Rc, sync::Arc, task::{Context, Waker}};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct TokenControl(crate::hosted::CancellationToken);
impl DecodeStepControl for TokenControl {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0.cause() }
}

const CAUSES: [DecodeCancellationKind; 11] = [
    DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
    DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
    DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
    DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
    DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
    DecodeCancellationKind::LinkedExit,
];

enum Event { Data(Vec<u8>), Failure, Trailers }
struct ScriptBody {
    events: std::vec::IntoIter<Event>,
    pending: bool,
    dropped: Rc<Cell<bool>>,
    polls: Rc<Cell<usize>>,
    cancel_on_data: Option<(crate::hosted::CancellationToken, DecodeCancellationKind)>,
}
impl ScriptBody {
    fn new(events: Vec<Event>, pending: bool) -> Self {
        Self { events: events.into_iter(), pending, dropped: Rc::new(Cell::new(false)),
            polls: Rc::new(Cell::new(0)), cancel_on_data: None }
    }
}
impl Drop for ScriptBody {
    fn drop(&mut self) { self.dropped.set(true); }
}
impl Body for ScriptBody {
    type Data = asupersync::bytes::BytesCursor;
    type Error = io::Error;
    fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>)
        -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        self.polls.set(self.polls.get() + 1);
        match self.events.next() {
            Some(Event::Data(bytes)) => {
                if let Some((token, cause)) = self.cancel_on_data.take() { token.cancel(cause); }
                Poll::Ready(Some(Ok(Frame::Data(asupersync::bytes::BytesCursor::new(
                    asupersync::bytes::Bytes::from(bytes),
                )))))
            }
            Some(Event::Failure) => Poll::Ready(Some(Err(io::Error::other(
                "transport https://private.invalid/object?secret=do-not-log")))),
            Some(Event::Trailers) => Poll::Ready(Some(Ok(Frame::Trailers(Default::default())))),
            None if self.pending => Poll::Pending,
            None => Poll::Ready(None),
        }
    }
}

fn headers(length: usize) -> Vec<(String, String)> {
    vec![("Content-Length".to_owned(), length.to_string())]
}
fn runtime() -> asupersync::runtime::Runtime {
    asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap()
}
fn virtual_runtime() -> (asupersync::runtime::Runtime, Arc<asupersync::time::VirtualClock>) {
    let clock = Arc::new(asupersync::time::VirtualClock::starting_at(
        asupersync::types::Time::from_secs(17)));
    let driver = asupersync::time::TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
    (asupersync::runtime::RuntimeBuilder::current_thread().with_timer_driver(driver).build().unwrap(), clock)
}

#[test]
fn explicit_source_validation_and_debug_never_expose_signed_manifest_urls() {
    let source = ManifestSource::Https("https://private.invalid/model.json?secret=do-not-log".to_owned());
    source.validate().unwrap();
    assert_eq!(format!("{source:?}"), "Https(<redacted>)");
    for url in ["http://private.invalid/a", "https://user:secret@private.invalid/a",
        "https://private.invalid:443/a", "https://private.invalid/a#secret",
        "https://private.invalid\\other/a", "https://private.invalid/a\nsecret"] {
        let source = ManifestSource::Https(url.to_owned());
        let error = source.validate().unwrap_err();
        assert!(matches!(error, NetworkPullError::ManifestRedirect { .. }));
        assert!(!error.to_string().contains(url));
        assert!(!error.to_string().contains("secret"));
    }
    let policy = MirrorRedirectPolicy::new("https://private.invalid/model.json").unwrap();
    for url in ["https://github.com/other", "https://objects.githubusercontent.com/object",
        "https://sibling.invalid/model.json", "http://private.invalid/model.json"] {
        let contacted = Cell::new(false);
        assert!(policy.with_authorized_target(url, |_| contacted.set(true)).is_err());
        assert!(!contacted.get());
    }
}

#[test]
fn invalid_independent_pins_and_zero_network_grant_refuse_before_contact() {
    let runtime = runtime();
    for pin in ["", "abc", &"Z".repeat(64), &"a".repeat(65)] {
        let mut downloaded = 0;
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut control = Continue;
            let checks = PullCheckpoints::new(&cx, &mut control);
            load_manifest(&checks, &ManifestSource::Https("https://never-contact.invalid/manifest".into()),
                pin, NetworkPartsOptions::default(), &mut downloaded).await
        });
        assert!(matches!(result, Err(NetworkPullError::Manifest(PullError::InvalidExpectedManifestDigest))));
        assert_eq!(downloaded, 0);
    }
    let mut downloaded = 0;
    let result = runtime.block_on(async {
        let cx = Cx::current().unwrap();
        let mut control = Continue;
        let checks = PullCheckpoints::new(&cx, &mut control);
        load_manifest(&checks, &ManifestSource::Https("https://never-contact.invalid/manifest".into()),
            &"a".repeat(64), NetworkPartsOptions { max_new_bytes: Some(0), ..Default::default() },
            &mut downloaded).await
    });
    assert!(matches!(result, Err(NetworkPullError::ManifestDownloadBudgetExceeded {
        limit: 0, downloaded_bytes: 0
    })));
}

#[test]
fn response_extent_and_total_grant_are_admitted_before_body_storage() {
    assert_eq!(admit_manifest_response(200, &headers(MAX_RELEASE_MANIFEST_BYTES),
        Some(MAX_RELEASE_MANIFEST_BYTES as u64 + 7), 7).unwrap(), MAX_RELEASE_MANIFEST_BYTES);
    for status in [206, 204, 301, 404, 500] {
        assert!(admit_manifest_response(status, &headers(3), None, 0).is_err());
    }
    for length in [0, MAX_RELEASE_MANIFEST_BYTES + 1, usize::MAX] {
        assert!(admit_manifest_response(200, &headers(length), None, 0).is_err());
    }
    for (name, value) in [
        ("Content-Length", "3"), ("content-length", "3"),
        ("Content-Encoding", "gzip"), ("Content-Range", "bytes 0-2/3"),
        ("Transfer-Encoding", "chunked"),
    ] {
        let mut values = headers(3); values.push((name.into(), value.into()));
        assert!(admit_manifest_response(200, &values, None, 0).is_err(), "{name}");
    }
    for text in ["", "+3", "03", " 3", "3 ", "18446744073709551616"] {
        assert!(admit_manifest_response(200, &[("Content-Length".into(), text.into())], None, 0).is_err());
    }
    assert!(matches!(admit_manifest_response(200, &headers(3), Some(9), 7),
        Err(NetworkPullError::ManifestDownloadBudgetExceeded { limit: 9, downloaded_bytes: 7 })));
}

#[test]
fn exact_bounded_frames_charge_the_same_allowance_used_by_artifact_windows() {
    let runtime = runtime();
    let body = ScriptBody::new((0..4).map(|_| Event::Data(vec![b'x'; 64 * 1024])).collect(), false);
    let dropped = Rc::clone(&body.dropped);
    let mut downloaded = 0;
    let bytes = runtime.block_on(async {
        let cx = Cx::current().unwrap(); let mut control = Continue;
        read_manifest_body(&PullCheckpoints::new(&cx, &mut control),
            body, MAX_RELEASE_MANIFEST_BYTES, &mut downloaded).await
    }).unwrap();
    assert!(dropped.get());
    assert_eq!(bytes, vec![b'x'; MAX_RELEASE_MANIFEST_BYTES]);
    assert_eq!(downloaded, MAX_RELEASE_MANIFEST_BYTES as u64);
    assert_eq!(next_range_end(0, 0, 8, 8, Some(downloaded + 3), downloaded).unwrap(), 2);
    assert!(matches!(next_range_end(0, 0, 8, 8, Some(downloaded), downloaded),
        Err(NetworkPullError::DownloadBudgetExceeded { downloaded_bytes, .. }) if downloaded_bytes == downloaded));
}

#[test]
fn body_failures_short_long_and_trailer_frames_never_refund_delivered_bytes() {
    let runtime = runtime();
    for (events, expected, charged) in [
        (vec![Event::Data(b"ab".to_vec())], 3, 2),
        (vec![Event::Data(b"abcd".to_vec())], 3, 4),
        (vec![Event::Data(b"ab".to_vec()), Event::Failure], 3, 2),
        (vec![Event::Data(b"abc".to_vec()), Event::Trailers], 3, 3),
    ] {
        let body = ScriptBody::new(events, false); let dropped = Rc::clone(&body.dropped);
        let mut downloaded = 7;
        let error = runtime.block_on(async {
            let cx = Cx::current().unwrap(); let mut control = Continue;
            read_manifest_body(&PullCheckpoints::new(&cx, &mut control),
                body, expected, &mut downloaded).await
        }).unwrap_err();
        assert!(dropped.get()); assert_eq!(downloaded, 7 + charged);
        assert!(!error.to_string().contains("secret"));
        assert!(!format!("{error:?}").contains("private.invalid"));
    }
    let body = ScriptBody::new(vec![Event::Data(b"private".to_vec())], false);
    let polls = Rc::clone(&body.polls);
    let mut downloaded = 0;
    assert!(runtime.block_on(async {
        let cx = Cx::current().unwrap(); let mut control = Continue;
        read_manifest_body(&PullCheckpoints::new(&cx, &mut control),
            body, MAX_RELEASE_MANIFEST_BYTES + 1, &mut downloaded).await
    }).is_err());
    assert_eq!(polls.get(), 0); assert_eq!(downloaded, 0);
}

#[test]
fn cancellation_during_data_delivery_preserves_both_debit_and_original_cause() {
    for cause in CAUSES {
        let runtime = runtime(); let token = crate::hosted::CancellationToken::default();
        let mut body = ScriptBody::new(vec![Event::Data(b"abc".to_vec())], false);
        body.cancel_on_data = Some((token.clone(), cause));
        let dropped = Rc::clone(&body.dropped); let mut downloaded = 9;
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap(); let mut control = TokenControl(token);
            read_manifest_body(&PullCheckpoints::new(&cx, &mut control), body, 3, &mut downloaded).await
        });
        assert!(matches!(result, Err(NetworkPullError::Cancelled { cause: Some(actual), part: None })
            if actual == runtime_cancellation_kind(cause)));
        assert_eq!(downloaded, 12); assert!(dropped.get());
    }
}

#[test]
fn pending_and_ready_manifest_bodies_share_one_deadline_and_observe_all_cancellations() {
    for pending in [false, true] {
        for cause in std::iter::once(None).chain(CAUSES.into_iter().map(Some)) {
            let (runtime, clock) = virtual_runtime();
            let token = crate::hosted::CancellationToken::default();
            let events = if pending { vec![Event::Data(b"ab".to_vec())] }
                else { vec![Event::Data(b"ab".to_vec()), Event::Data(b"cd".to_vec()), Event::Data(b"ef".to_vec())] };
            let body = ScriptBody::new(events, pending); let dropped = Rc::clone(&body.dropped);
            let mut downloaded = 0;
            let result = runtime.block_on(async {
                let cx = Cx::current().unwrap(); let mut control = TokenControl(token.clone());
                let checks = PullCheckpoints::new(&cx, &mut control);
                let mut task = Context::from_waker(Waker::noop());
                let mut future = std::pin::pin!(drive_response_attempt(&checks, None,
                    Duration::from_millis(250), || NetworkPullError::ManifestRequestTimeout,
                    read_manifest_body(&checks, body, 6, &mut downloaded)));
                assert!(future.as_mut().poll(&mut task).is_pending());
                assert!(!dropped.get());
                if let Some(cause) = cause { token.cancel(cause); }
                clock.advance(if cause.is_some() { 100_000_000 } else { 250_000_001 });
                let Poll::Ready(result) = future.as_mut().poll(&mut task) else {
                    panic!("metadata must not renew or starve its complete-response deadline");
                };
                result
            });
            match cause {
                Some(cause) => assert!(matches!(result, Err(NetworkPullError::Cancelled {
                    cause: Some(actual), part: None }) if actual == runtime_cancellation_kind(cause))),
                None => assert!(matches!(result, Err(NetworkPullError::ManifestRequestTimeout))),
            }
            assert!(dropped.get()); assert!(downloaded >= 2 && downloaded < 6);
        }
    }
}

#[test]
fn standard_raw_pin_precedes_schema_checks_and_canonical_bytes_cannot_drift() {
    let raw = br#"{"not":"a release manifest"}"#;
    let actual = hex_lower(&Sha256::digest(raw));
    assert!(matches!(parse_pinned_manifest(raw, &"0".repeat(64)),
        Err(PullError::ManifestDigestMismatch { observed, .. }) if observed == actual));
    assert!(matches!(parse_pinned_manifest(raw, &actual), Err(PullError::Manifest(_))));
    let mut changed = raw.to_vec(); changed.push(b'\n');
    assert!(matches!(parse_pinned_manifest(&changed, &actual), Err(PullError::ManifestDigestMismatch { .. })));
}


#[test]
fn a_complete_canonical_https_body_uses_the_independent_standard_pin() {
    use crate::artifact::manifest::{
        FNLPQ_FORMAT_V1, LOCAL_DERIVATION_PACKING_POLICY_V1, PULL_API_V1,
        RELEASE_MANIFEST_SCHEMA_V1, NANBEIGE42_MODEL_ID, NANBEIGE42_SOURCE_REVISION,
        ReleaseArtifact, ReleaseCompatibility, ReleaseDigests, ReleaseLifecycle,
        ReleaseSourceClosure, ReleaseSourceFile,
    };
    let logical = "nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq";
    let tag = "models-manifest-transport-fixture-v1";
    let part = format!("{logical}.part00");
    let digest = "ab".repeat(32);
    let manifest = ReleaseManifest {
        manifest_schema: RELEASE_MANIFEST_SCHEMA_V1.into(), model_id: NANBEIGE42_MODEL_ID.into(),
        source_revision: NANBEIGE42_SOURCE_REVISION.into(),
        artifact_id: "nanbeige42-manifest-transport-fixture-v1".into(), release_tag: tag.into(),
        artifact: ReleaseArtifact { logical_name: logical.into(), bytes: 3, sha256: digest.clone() },
        parts: vec![ReleasePart { id: 0, name: part.clone(), bytes: 3, sha256: digest.clone(),
            mirrors: vec![format!("https://github.com/fixture/release/releases/download/{tag}/{part}")] }],
        source: ReleaseSourceClosure { files: vec![ReleaseSourceFile {
            name: "config.json".into(), bytes: 2, sha256: digest.clone(),
        }], source_root_sha256: digest.clone() },
        compatibility: ReleaseCompatibility { recipe_id: "nanbeige42-int8-v1".into(),
            converter_id: "fnlp-manifest-fixture-v1".into(), fnlpq_format: FNLPQ_FORMAT_V1.into(),
            pull_api: PULL_API_V1.into() },
        digests: ReleaseDigests { tokenizer_sha256: digest.clone(), template_sha256: digest.clone(),
            census_sha256: digest.clone(), logical_model_sha256: digest.clone(), packing_set_sha256: digest.clone() },
        license_bundle_sha256: digest, packing_policy: LOCAL_DERIVATION_PACKING_POLICY_V1.into(),
        lifecycle: ReleaseLifecycle { state: "active".into(), superseded_by: None, revocation_reason: None },
    };
    let raw = manifest.canonical_bytes().unwrap();
    let pin = hex_lower(&Sha256::digest(&raw));
    let body = ScriptBody::new(raw.chunks(97).map(|chunk| Event::Data(chunk.to_vec())).collect(), false);
    let mut downloaded = 11;
    let limit = downloaded + raw.len() as u64;
    let length = admit_manifest_response(200, &headers(raw.len()), Some(limit), downloaded).unwrap();
    let received = runtime().block_on(async {
        let cx = Cx::current().unwrap(); let mut control = Continue;
        read_manifest_body(&PullCheckpoints::new(&cx, &mut control), body, length, &mut downloaded).await
    }).unwrap();
    assert_eq!(downloaded, limit);
    assert_eq!(received, raw);
    assert_eq!(parse_pinned_manifest(&received, &pin).unwrap(), manifest);
    let mut incompatible = manifest;
    incompatible.compatibility.recipe_id = "unreviewed-recipe-v1".into();
    let raw = incompatible.canonical_bytes().unwrap();
    let pin = hex_lower(&Sha256::digest(&raw));
    assert!(matches!(parse_pinned_manifest(&raw, &pin), Err(PullError::Manifest(_))));
}
