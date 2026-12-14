use super::*;
use std::{
    cell::Cell,
    future::Future,
    sync::{Arc, atomic::{AtomicU64, Ordering}},
    task::{Context, Poll, Waker},
    time::Duration,
};
use crate::artifact::manifest::{
    ReleaseArtifact, ReleaseCompatibility, ReleaseDigests, ReleaseLifecycle,
    ReleaseSourceClosure,
};
use super::super::{charge_body_bytes, tests::NeverStopped};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

fn stage(bytes: &[u8]) -> (PathBuf, File) {
    let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "fnlp-direct-artifact-{}-{sequence}.stage", std::process::id(),
    ));
    let mut file = open_staging(&path, false).unwrap();
    file.write_all(bytes).unwrap();
    (path, file)
}

// Only the private streaming helpers accept this scaled multipart inventory.
// Public acquisition still authenticates and validates the real fixed-size
// manifest policy before inspecting or creating staging.
fn manifest() -> ReleaseManifest {
    let parts = [b"abc".as_slice(), b"DEFG", b"hijkl"];
    ReleaseManifest {
        manifest_schema: String::new(), model_id: String::new(),
        source_revision: String::new(), artifact_id: String::new(), release_tag: String::new(),
        artifact: ReleaseArtifact {
            logical_name: "fixture.fnlpq".to_owned(), bytes: 12,
            sha256: hex_lower(&Sha256::digest(b"abcDEFGhijkl")),
        },
        parts: parts.iter().enumerate().map(|(index, bytes)| ReleasePart {
            id: index as u32, name: format!("fixture.part{index:02}"), bytes: bytes.len() as u64,
            sha256: hex_lower(&Sha256::digest(bytes)),
            mirrors: vec!["https://first.invalid/part".to_owned(), "https://second.invalid/part".to_owned()],
        }).collect(),
        source: ReleaseSourceClosure { files: Vec::new(), source_root_sha256: String::new() },
        compatibility: ReleaseCompatibility {
            recipe_id: String::new(), converter_id: String::new(),
            fnlpq_format: String::new(), pull_api: String::new(),
        },
        digests: ReleaseDigests {
            tokenizer_sha256: String::new(), template_sha256: String::new(),
            census_sha256: String::new(), logical_model_sha256: String::new(),
            packing_set_sha256: String::new(),
        },
        license_bundle_sha256: String::new(), packing_policy: String::new(),
        lifecycle: ReleaseLifecycle {
            state: "active".to_owned(), superseded_by: None, revocation_reason: None,
        },
    }
}

#[test]
fn every_multipart_resume_boundary_authenticates_complete_parts_and_hashes_the_tail() {
    let manifest = manifest();
    let bytes = b"abcDEFGhijkl";
    for (retained, complete, verified) in [(0, 0, 0), (1, 0, 0), (3, 1, 3),
        (4, 1, 3), (7, 2, 7), (8, 2, 7), (12, 3, 12)] {
        let (path, mut file) = stage(&bytes[..retained]);
        let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, retained as u64, Some(0), &mut |_| Ok(())).unwrap();
        assert_eq!(prefix.retained_bytes, retained as u64);
        assert_eq!(prefix.complete_parts, complete);
        assert_eq!(prefix.verified_bytes, verified as u64);
        assert_eq!(hex_lower(&prefix.partial_hasher.finalize()),
            hex_lower(&Sha256::digest(&bytes[verified..retained])));
        assert_eq!(file.stream_position().unwrap(), retained as u64);
        assert_eq!(fs::read(path).unwrap(), bytes[..retained]);
    }
}

#[test]
fn verification_only_preserves_corrupt_complete_prefix_and_oversized_staging() {
    let manifest = manifest();
    let (path, mut file) = stage(b"abXDE");
    assert!(matches!(authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 5, Some(0), &mut |_| Ok(())), Err(NetworkPullError::Digest { part: 0, .. })));
    assert_eq!(fs::read(&path).unwrap(), b"abXDE");
    let (path, mut file) = stage(b"abcDEFGhijkl!");
    assert!(matches!(authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 13, Some(0), &mut |_| Ok(())), Err(NetworkPullError::Manifest(PullError::ResumeLength {
            expected_max: 12, observed: 13,
        }))));
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGhijkl!");
}

#[test]
fn direct_digest_rollback_cannot_shorten_a_published_alias() {
    let manifest = manifest();
    let (path, mut file) = stage(b"abcDEXY");
    let alias = path.with_extension("published");
    fs::hard_link(&path, &alias).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(b"DEXY");
    assert!(matches!(finish_artifact_attempt(1, 0, &manifest.parts[1], 3, 2, 3,
        &mut file, &hasher, Ok(2)), Err(NetworkPullError::Staging {
            operation: "mutable-stage-ownership", ..
        })));
    assert!(matches!(restore_window_prefix(1, &mut file, 3, 2),
        Err(NetworkPullError::Staging { operation: "mutable-stage-ownership", .. })));
    assert!(matches!(quarantine_resumed_prefix(1, &mut file, (&path, &path.with_extension("final")), 3, 4,
        &hasher, || Ok(())), Err(NetworkPullError::Staging {
            operation: "mutable-stage-ownership", ..
        })));
    assert_eq!(fs::read(&path).unwrap(), b"abcDEXY");
    assert_eq!(fs::read(&alias).unwrap(), b"abcDEXY");
}

#[test]
fn direct_cancellation_survives_refused_rollback_without_touching_published_bytes() {
    for cause in [Some(CancelKind::User), Some(CancelKind::Timeout), Some(CancelKind::Deadline),
        Some(CancelKind::PollQuota), Some(CancelKind::CostBudget), Some(CancelKind::FailFast),
        Some(CancelKind::RaceLost), Some(CancelKind::ParentCancelled),
        Some(CancelKind::ResourceUnavailable), Some(CancelKind::Shutdown),
        Some(CancelKind::LinkedExit), None]
    {
        let manifest = manifest();
        let (path, mut file) = stage(b"abcDEF");
        let alias = path.with_extension("published");
        fs::hard_link(&path, &alias).unwrap();
        let mut hasher = Sha256::new();
        hasher.update(b"DEF");
        let mut downloaded = 0;
        charge_body_bytes(&mut downloaded, 1).unwrap();
        let cancelled = Err(NetworkPullError::Cancelled { cause, part: Some(1) });
        assert!(matches!(finish_artifact_attempt(1, 0, &manifest.parts[1], 3, 2, 3,
            &mut file, &hasher, cancelled),
            Err(NetworkPullError::Cancelled { cause: observed, part: Some(1) })
                if observed == cause));
        assert_eq!(file.stream_position().unwrap(), 6);
        assert_eq!(fs::read(&path).unwrap(), b"abcDEF");
        assert_eq!(fs::read(&alias).unwrap(), b"abcDEF");
        assert_eq!(downloaded, 1, "a refused rollback cannot refund the received suffix");
        assert_eq!(hex_lower(&hasher.finalize()), hex_lower(&Sha256::digest(b"DEF")));
    }
}

#[test]
fn direct_acquisition_observes_a_stop_after_failed_manifest_verification() {
    struct StopAfterRead { checks: usize, cause: DecodeCancellationKind }
    impl DecodeStepControl for StopAfterRead {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.checks += 1;
            // Network admission and local cache entry pass; the manifest is
            // then read and fails its independently supplied checksum.
            (self.checks == 3).then_some(self.cause)
        }
    }
    let (path, file) = stage(b"{}");
    drop(file);
    let request = NetworkArtifactRequest { manifest: ManifestSource::Local(path.clone()),
        mode: NetworkArtifactMode::Direct,
        expected_release_manifest_sha256: "00".repeat(32),
        staging_output: path.with_extension("untouched-stage"),
        output: path.with_extension("unpublished") };
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit]
    {
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = StopAfterRead { checks: 0, cause };
            assert!(matches!(acquire_release_artifact(&cx, &request,
                NetworkPartsOptions::default(), &mut caller).await,
                Err(NetworkPullError::Cancelled { cause: Some(observed), part: None })
                    if observed == super::super::runtime_cancellation_kind(cause)));
            assert_eq!(caller.checks, 3, "the final boundary preserves the first stop without repolling");
        });
    }
    runtime.block_on(async {
        let cx = Cx::current().unwrap();
        assert!(matches!(acquire_release_artifact(&cx, &request,
            NetworkPartsOptions::default(), &mut NeverStopped).await,
            Err(NetworkPullError::Manifest(PullError::ManifestDigestMismatch { .. }))));
    });
    assert_eq!(fs::read(path).unwrap(), b"{}");
    assert!(!request.staging_output.exists());
    assert!(!request.output.exists());
}

#[test]
fn verification_only_reports_the_first_bad_part_after_an_authenticated_prefix() {
    let manifest = manifest();
    let (path, mut file) = stage(b"abcDEXGh");
    assert!(matches!(authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 8, Some(0), &mut |_| Ok(())), Err(NetworkPullError::Digest { part: 1, .. })));
    assert_eq!(fs::read(path).unwrap(), b"abcDEXGh");
}

#[test]
fn a_bad_complete_part_preserves_the_entire_suffix_and_resumes_at_the_verified_boundary() {
    let manifest = manifest();
    let canonical = b"abcDEFGhijkl";
    // First, middle and final part, including later partial or complete bytes.
    for (bad, retained, verified, part) in [(0, 3, 0, 0), (3, 9, 3, 1), (6, 12, 3, 1), (11, 12, 7, 2)] {
        let mut bytes = canonical[..retained].to_vec();
        bytes[bad] ^= 1;
        let (path, mut file) = stage(&bytes);
        let source = hex_lower(&Sha256::digest(path.as_os_str().as_encoded_bytes()));
        let digest = hex_lower(&Sha256::digest(&bytes[verified..]));
        // This would be the default quarantine name, including on case-insensitive filesystems.
        let final_path = path.with_file_name(format!("fnlp-rejected-resume-{source}-{part:02}-{digest}-00"));
        let copy = path.with_file_name(format!("rejected-fnlp-resume-{source}-{part:02}-{digest}-00"));
        let prefix = authenticate_prefix(&mut file, (&path, &final_path), &manifest,
            retained as u64, Some(1), &mut |_| Ok(())).unwrap();
        assert_eq!(prefix.complete_parts, part);
        assert_eq!(prefix.verified_bytes, verified as u64);
        assert_eq!(prefix.retained_bytes, verified as u64);
        assert_eq!(hex_lower(&prefix.partial_hasher.finalize()), hex_lower(&Sha256::digest([])));
        assert_eq!(fs::read(&path).unwrap(), &canonical[..verified]);
        assert_eq!(fs::read(&copy).unwrap(), &bytes[verified..]);
        assert!(!final_path.exists());
        let end = artifact_range_end(part, verified as u64, 0, manifest.parts[part].bytes,
            12, Some(1), 0).unwrap();
        assert_eq!(end, 0, "fresh ranges still obey the download limit");
        file.write_all(&canonical[verified..]).unwrap();
        let resumed = authenticate_prefix(&mut file, (&path, &final_path), &manifest,
            12, Some(0), &mut |_| Ok(())).unwrap();
        assert_eq!(resumed.verified_bytes, 12);
        assert_eq!(resumed.complete_parts, manifest.parts.len());
        assert_eq!(fs::read(copy).unwrap(), &bytes[verified..]);
    }
}

#[test]
fn cancellation_at_each_prefix_recovery_checkpoint_preserves_the_original_stage() {
    let manifest = manifest();
    let original = b"abcDXFGhi";
    let (path, mut file) = stage(original);
    let mut checkpoints = 0;
    authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 9, None,
        &mut |_| { checkpoints += 1; Ok(()) }).unwrap();
    for stop in 1..=checkpoints {
        let (path, mut file) = stage(original);
        let output = path.with_extension("final");
        let mut calls = 0;
        let result = authenticate_prefix(&mut file, (&path, &output), &manifest, 9, None, &mut |part| {
            calls += 1;
            if calls == stop {
                Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part })
            } else { Ok(()) }
        });
        assert!(matches!(result, Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), .. })));
        assert_eq!(fs::read(path).unwrap(), original);
        assert!(!output.exists());
    }
}

#[test]
fn rejected_complete_part_keeps_original_staging_when_recovery_cannot_proceed() {
    let mut manifest = manifest();
    manifest.parts[1].mirrors.clear();
    let (path, mut file) = stage(b"abcXEFGhi");
    let output = path.with_extension("final");
    let result = authenticate_prefix(&mut file, (&path, &output), &manifest, 9, None, &mut |_| Ok(()));
    assert!(matches!(result, Err(NetworkPullError::Digest { part: 1, .. })));
    assert_eq!(fs::read(&path).unwrap(), b"abcXEFGhi");
    assert!(!output.exists());
}

#[test]
fn mirror_digest_failure_restores_absolute_offset_and_next_mirror_can_finish() {
    let manifest = manifest();
    let part = &manifest.parts[1];
    let (path, mut file) = stage(b"abcDE");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 5, Some(0), &mut |_| Ok(())).unwrap();
    let mut downloaded = 0;
    let mut hasher = prefix.partial_hasher.clone();
    file.write_all(b"XX").unwrap(); hasher.update(b"XX");
    charge_body_bytes(&mut downloaded, 2).unwrap();
    assert!(matches!(finish_artifact_attempt(1, 0, part, 3, 2, 3,
        &mut file, &hasher, Ok(2)), Err(NetworkPullError::Digest { part: 1, .. })));
    assert_eq!(file.stream_position().unwrap(), 5);
    assert_eq!(fs::read(&path).unwrap(), b"abcDE", "earlier part must survive rollback");
    let end = artifact_range_end(1, 3, 2, 4, 12, Some(4), downloaded).unwrap();
    assert_eq!(end, 3);
    let mut hasher = prefix.partial_hasher;
    file.write_all(b"FG").unwrap(); hasher.update(b"FG");
    charge_body_bytes(&mut downloaded, 2).unwrap();
    assert_eq!(finish_artifact_attempt(1, 1, part, 3, 2, end,
        &mut file, &hasher, Ok(2)).unwrap(), 2);
    assert_eq!(downloaded, 4);
    assert_eq!(fs::read(path).unwrap(), b"abcDEFG");
}

#[test]
fn failed_mirror_bytes_reduce_the_next_range_and_budget_reports_absolute_retained_bytes() {
    let manifest = manifest();
    let part = &manifest.parts[1];
    let (path, mut file) = stage(b"abcD");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 4, Some(0), &mut |_| Ok(())).unwrap();
    let mut downloaded = 0;
    let mut bad = prefix.partial_hasher.clone();
    file.write_all(b"XXX").unwrap(); bad.update(b"XXX");
    charge_body_bytes(&mut downloaded, 3).unwrap();
    assert!(finish_artifact_attempt(1, 0, part, 3, 1, 3,
        &mut file, &bad, Ok(3)).is_err());
    let end = artifact_range_end(1, 3, 1, 4, 12, Some(4), downloaded).unwrap();
    assert_eq!(end, 1, "discarded bytes cannot be spent again");
    let mut hasher = prefix.partial_hasher;
    file.write_all(b"E").unwrap(); hasher.update(b"E");
    charge_body_bytes(&mut downloaded, 1).unwrap();
    assert_eq!(finish_artifact_attempt(1, 1, part, 3, 1, end,
        &mut file, &hasher, Ok(1)).unwrap(), 1);
    assert_eq!(fs::read(path).unwrap(), b"abcDE");
    assert!(matches!(artifact_range_end(1, 3, 2, 4, 12, Some(4), downloaded),
        Err(NetworkPullError::DownloadBudgetExceeded {
            limit: 4, downloaded_bytes: 4, retained_bytes: 5, total_bytes: 12, part: 1,
        })));
}

#[test]
fn corrupt_unverified_tail_cannot_pass_when_the_part_completes() {
    let manifest = manifest();
    let (path, mut file) = stage(b"abcDX");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 5, Some(0), &mut |_| Ok(())).unwrap();
    assert_eq!(prefix.verified_bytes, 3, "the partial tail is not authenticated");
    let mut hasher = prefix.partial_hasher;
    file.write_all(b"FG").unwrap(); hasher.update(b"FG");
    assert!(matches!(finish_artifact_attempt(1, 0, &manifest.parts[1], 3, 2, 3,
        &mut file, &hasher, Ok(2)), Err(NetworkPullError::Digest { part: 1, .. })));
    assert_eq!(fs::read(path).unwrap(), b"abcDX", "the digest gate preserves input until quarantine completes");
}

#[test]
fn prefix_cancellation_keeps_its_exact_cause_and_retained_bytes() {
    let manifest = manifest();
    let (path, mut file) = stage(b"abcDEFGh");
    let mut reads = 0;
    let result = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 8, Some(0), &mut |part| {
        if part == Some(1) { reads += 1; }
        if reads == 3 {
            Err(NetworkPullError::Cancelled { cause: Some(CancelKind::CostBudget), part })
        } else { Ok(()) }
    });
    assert!(matches!(result, Err(NetworkPullError::Cancelled {
        cause: Some(CancelKind::CostBudget), part: Some(1),
    })));
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGh");
}

#[test]
fn local_checks_preserve_caller_cancellation_without_an_ambient_runtime_reason() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit] {
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = Stop(cause);
            let checks = PullCheckpoints::new(&cx, &mut caller);
            assert!(cx.cancel_reason().is_none());
            assert_eq!(local_cancellation(&checks), Some(cause));
            let error = local_error(PullError::Cancelled { cause, progress: LocalReconstructProgress {
                phase: LocalReconstructPhase::VerifyArtifact, part_index: Some(2),
                verified_prefix_bytes: 7, copied_bytes: 0, artifact_bytes: 12,
            } });
            assert!(matches!(error, NetworkPullError::Cancelled { cause: Some(observed), part: Some(2) }
                if observed == super::super::runtime_cancellation_kind(cause)));
            assert!(!cx.is_cancel_requested());
        });
    }
}

struct Dropped<'a>(&'a Cell<bool>);
impl Drop for Dropped<'_> {
    fn drop(&mut self) { self.0.set(true); }
}

#[test]
fn timeout_and_cancellation_drop_the_transfer_then_restore_the_artifact_boundary() {
    for cancel in [false, true] {
        let manifest = manifest();
        let (path, mut file) = stage(b"abcDE");
        let mut hasher = Sha256::new(); hasher.update(b"DE");
        let mut downloaded = 0;
        let dropped = Cell::new(false);
        let clock = Arc::new(asupersync::time::VirtualClock::starting_at(
            asupersync::types::Time::from_secs(17),
        ));
        let driver = asupersync::time::TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .with_timer_driver(driver).build().unwrap();
        let result = runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut task = Context::from_waker(Waker::noop());
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let mut attempt = std::pin::pin!(drive_attempt(&checks, 1, 0, Duration::from_millis(250), async {
                let _guard = Dropped(&dropped);
                file.write_all(b"F").unwrap(); hasher.update(b"F");
                charge_body_bytes(&mut downloaded, 1).unwrap();
                std::future::pending::<Result<u64, NetworkPullError>>().await
            }));
            assert!(attempt.as_mut().poll(&mut task).is_pending());
            if cancel { cx.cancel_with(CancelKind::User, None); }
            clock.advance(if cancel { 100_000_000 } else { 250_000_001 });
            match attempt.as_mut().poll(&mut task) {
                Poll::Ready(result) => result,
                Poll::Pending => panic!("owned deadline or cancellation timer must end the attempt"),
            }
        });
        assert!(dropped.get());
        let error = finish_artifact_attempt(1, 0, &manifest.parts[1], 3, 2, 3,
            &mut file, &hasher, result).unwrap_err();
        if cancel {
            assert!(matches!(error, NetworkPullError::Cancelled {
                cause: Some(CancelKind::User), part: Some(1),
            }));
        } else {
            assert!(matches!(error, NetworkPullError::RequestTimeout { part: 1, mirror: 0 }));
        }
        assert_eq!(file.stream_position().unwrap(), 5);
        assert_eq!(fs::read(path).unwrap(), b"abcDE");
        assert_eq!(downloaded, 1, "a failed attempt cannot refund bytes");
    }
}

#[test]
fn mode_path_conflicts_are_rejected_without_touching_staging() {
    let mut request = NetworkArtifactRequest {
        manifest: ManifestSource::Local(PathBuf::from("/caller/release.manifest.json")),
        mode: NetworkArtifactMode::Direct,
        expected_release_manifest_sha256: "a".repeat(64),
        staging_output: PathBuf::from("/caller/model.stage"),
        output: PathBuf::from("/caller/model.fnlpq"),
    };
    assert!(validate_request(&request).is_ok());
    request.output = request.staging_output.clone();
    assert!(validate_request(&request).is_err());
    request.output = PathBuf::from("/different/model.fnlpq");
    assert!(validate_request(&request).is_err());
    request.output = request.manifest.local_path().unwrap().to_owned();
    assert!(validate_request(&request).is_err());
}

#[test]
fn multiwindow_digest_failure_preserves_the_original_absolute_prefix() {
    let manifest = manifest();
    let part = &manifest.parts[2];
    let (path, mut file) = stage(b"abcDEFGh");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 8, Some(0), &mut |_| Ok(())).unwrap();
    let mut downloaded = 0;
    let mut hasher = prefix.partial_hasher.clone();
    file.write_all(b"XX").unwrap(); hasher.update(b"XX");
    charge_body_bytes(&mut downloaded, 2).unwrap();
    assert_eq!(finish_artifact_attempt(2, 0, part, 7, 1, 2,
        &mut file, &hasher, Ok(2)).unwrap(), 2);
    file.sync_all().unwrap();
    file.write_all(b"kl").unwrap(); hasher.update(b"kl");
    charge_body_bytes(&mut downloaded, 2).unwrap();
    assert!(matches!(finish_artifact_attempt(2, 1, part, 7, 3, 4,
        &mut file, &hasher, Ok(2)), Err(NetworkPullError::Digest { part: 2, .. })));
    restore_window_prefix(2, &mut file, 7, 1).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"abcDEFGh");
    assert_eq!(file.stream_position().unwrap(), 8);
    assert_eq!(downloaded, 4);
    let mut recovered = prefix.partial_hasher;
    file.write_all(b"ijkl").unwrap(); recovered.update(b"ijkl");
    charge_body_bytes(&mut downloaded, 4).unwrap();
    assert_eq!(finish_artifact_attempt(2, 1, part, 7, 1, 4,
        &mut file, &recovered, Ok(4)).unwrap(), 4);
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGhijkl");
    assert_eq!(downloaded, 8, "recovery never refunds untrusted window bytes");
}

#[test]
fn later_window_timeout_retains_synced_artifact_progress_and_absolute_budget() {
    let manifest = manifest();
    let part = &manifest.parts[2];
    let (path, mut file) = stage(b"abcDEFGh");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 8, Some(0), &mut |_| Ok(())).unwrap();
    let mut downloaded = 0;
    let mut hasher = prefix.partial_hasher.clone();
    file.write_all(b"ij").unwrap(); hasher.update(b"ij");
    charge_body_bytes(&mut downloaded, 2).unwrap();
    assert_eq!(finish_artifact_attempt(2, 0, part, 7, 1, 2,
        &mut file, &hasher, Ok(2)).unwrap(), 2);
    file.sync_all().unwrap();
    let mut failed = hasher;
    file.write_all(b"k").unwrap(); failed.update(b"k");
    charge_body_bytes(&mut downloaded, 1).unwrap();
    assert!(matches!(finish_artifact_attempt(2, 0, part, 7, 3, 4,
        &mut file, &failed, Err(NetworkPullError::RequestTimeout { part: 2, mirror: 0 })),
        Err(NetworkPullError::RequestTimeout { .. })));
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGhij");
    assert_eq!(file.stream_position().unwrap(), 10);
    assert!(matches!(artifact_range_end(2, 7, 3, part.bytes, 12, Some(3), downloaded),
        Err(NetworkPullError::DownloadBudgetExceeded {
            limit: 3, downloaded_bytes: 3, retained_bytes: 10, total_bytes: 12, part: 2,
        })));
}

#[test]
fn rejected_resume_tail_is_quarantined_and_only_its_part_restarts() {
    let manifest = manifest();
    let part = &manifest.parts[1];
    let (path, mut file) = stage(b"abcDX");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")), &manifest, 5, Some(0), &mut |_| Ok(())).unwrap();
    let mut downloaded = 0;
    let mut failed = prefix.partial_hasher.clone();
    file.write_all(b"FG").unwrap(); failed.update(b"FG");
    charge_body_bytes(&mut downloaded, 2).unwrap();
    assert!(matches!(finish_artifact_attempt(1, 0, part, 3, 2, 3,
        &mut file, &failed, Ok(2)), Err(NetworkPullError::Digest { part: 1, .. })));
    restore_window_prefix(1, &mut file, 3, 2).unwrap();
    let retained = quarantine_resumed_prefix(1, &mut file, (&path, &path.with_extension("final")), 3, 2,
        &prefix.partial_hasher, || Ok(())).unwrap();
    assert_eq!(fs::read(retained).unwrap(), b"DX", "preserve the caller's exact rejected tail");
    assert_eq!(fs::read(&path).unwrap(), b"abc", "the authenticated first part stays in place");
    assert_eq!(file.stream_position().unwrap(), 3);
    let resumed_bytes = prefix.verified_bytes;
    let mut fresh = Sha256::new(); fresh.update(b"DEFG");
    let end = artifact_range_end(1, 3, 0, part.bytes, 12, Some(11), downloaded).unwrap();
    file.write_all(b"DEFG").unwrap();
    charge_body_bytes(&mut downloaded, 4).unwrap();
    assert_eq!(finish_artifact_attempt(1, 0, part, 3, 0, end,
        &mut file, &fresh, Ok(4)).unwrap(), 4);
    let mut last = Sha256::new(); last.update(b"hijkl");
    file.write_all(b"hijkl").unwrap();
    charge_body_bytes(&mut downloaded, 5).unwrap();
    assert_eq!(finish_artifact_attempt(2, 0, &manifest.parts[2], 7, 0, 4,
        &mut file, &last, Ok(5)).unwrap(), 5);
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGhijkl");
    assert_eq!(resumed_bytes, 3, "a rejected prefix is not counted as reused");
    assert_eq!(12 - resumed_bytes, 9, "only valid new artifact bytes are retained");
    assert_eq!(downloaded, 11, "failed traffic remains charged in addition to all fresh bytes");
}

#[test]
fn cancelling_rejected_tail_quarantine_never_changes_authenticated_or_retained_bytes() {
    let (path, mut file) = stage(b"abcDX");
    let mut prefix = Sha256::new(); prefix.update(b"DX");
    let mut checks = 0;
    let result = quarantine_resumed_prefix(1, &mut file, (&path, &path.with_extension("final")), 3, 2, &prefix, || {
        checks += 1;
        if checks == 5 {
            Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(1) })
        } else { Ok(()) }
    });
    assert!(matches!(result, Err(NetworkPullError::Cancelled {
        cause: Some(CancelKind::Deadline), part: Some(1),
    })));
    assert_eq!(fs::read(path).unwrap(), b"abcDX");
}

#[test]
fn whole_response_restart_preserves_earlier_parts_and_the_exact_original_tail() {
    use asupersync::{bytes::{Bytes, BytesCursor}, http::body::Full};
    use super::super::{ResponseExtent, admit_response, read_response_body, validate_response_head};

    let manifest = manifest();
    let part = &manifest.parts[1];
    let (path, mut file) = stage(b"abcDE");
    let final_path = path.with_extension("final");
    let prefix = authenticate_prefix(&mut file, (&path, &final_path), &manifest, 5,
        Some(0), &mut |_| Ok(())).unwrap();
    let extent = validate_response_head(1, 0, 200,
        &[("Content-Length".to_owned(), "4".to_owned())], 2, 3, 4).unwrap();
    assert_eq!(extent, ResponseExtent::CompletePart);
    assert_eq!(admit_response(1, TransferRange {
        start: 2, end: 3, part_bytes: 4, artifact_offset: 3, artifact_bytes: 12,
    }, extent, Some(4), 0).unwrap(), None);
    assert_eq!(fs::read(&path).unwrap(), b"abcDE", "full response cannot append to the retained tail");

    let mut passes = ResumeMirrorPasses::new(2);
    passes.require_full_body();
    assert!(passes.restart_after_pass(false));
    let source_id = hex_lower(&Sha256::digest(path.as_os_str().as_encoded_bytes()));
    let tail_digest = hex_lower(&prefix.partial_hasher.clone().finalize());
    let quarantine = path.with_file_name(format!("fnlp-rejected-resume-{source_id}-01-{tail_digest}-00"));
    let resumed = restart_part_from_boundary(1, &mut file, (&path, &final_path),
        3, 2, 5, &prefix.partial_hasher, || Ok(())).unwrap();
    assert_eq!(resumed, 3);
    assert_eq!(fs::read(&quarantine).unwrap(), b"DE");
    assert_eq!(fs::read(&path).unwrap(), b"abc");
    assert_eq!(file.stream_position().unwrap(), 3);

    let accepted = admit_response(1, TransferRange {
        start: 0, end: 1, part_bytes: 4, artifact_offset: 3, artifact_bytes: 12,
    }, extent, Some(4), 0).unwrap().unwrap();
    let mut downloaded = 0;
    let mut hasher = Sha256::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
    let result = runtime.block_on(async {
        let cx = Cx::current().unwrap();
        let mut caller = NeverStopped;
        let checks = PullCheckpoints::new(&cx, &mut caller);
        let body = Full::new(BytesCursor::new(Bytes::from_static(b"DEFG")));
        read_response_body(&checks, 1, 0, accepted.bytes, body,
            &mut file, &mut hasher, &mut downloaded, |never| match never {}).await.map(|()| accepted.bytes)
    });
    assert_eq!(finish_artifact_attempt(1, 0, part, 3, 0, accepted.end,
        &mut file, &hasher, result).unwrap(), 4);
    assert_eq!(downloaded, 4);
    assert_eq!(fs::read(&path).unwrap(), b"abcDEFG");
    assert_eq!(fs::read(quarantine).unwrap(), b"DE");
    assert!(!final_path.exists(), "the complete artifact still needs independent final verification");
}

#[test]
fn restarting_a_new_later_part_keeps_original_resume_accounting_and_failed_traffic() {
    use asupersync::{bytes::{Bytes, BytesCursor}, http::body::Full};
    use super::super::{ResponseExtent, admit_response, read_response_body};

    let manifest = manifest();
    // Only the first part existed before invocation. The next complete part
    // and the first byte of the final part were newly downloaded windows.
    let (path, mut file) = stage(b"abcDEFGh");
    let final_path = path.with_extension("final");
    let mut downloaded = 5;
    let mut passes = ResumeMirrorPasses::new(0);
    assert_eq!(admit_response(2, TransferRange {
        start: 1, end: 2, part_bytes: 5, artifact_offset: 7, artifact_bytes: 12,
    }, ResponseExtent::CompletePart, Some(10), downloaded).unwrap(), None);
    passes.require_full_body();
    assert!(passes.restart_after_pass(false));
    let resumed = restart_part_from_boundary(2, &mut file, (&path, &final_path),
        7, 0, 3, &Sha256::new(), || Ok(())).unwrap();
    assert_eq!(resumed, 3, "new earlier parts must not be relabeled as pre-invocation bytes");
    assert_eq!(fs::read(&path).unwrap(), b"abcDEFG");
    assert_eq!(downloaded, 5, "discarded current-invocation windows are still charged");
    assert!(!passes.restart_after_pass(false));

    let response = admit_response(2, TransferRange {
        start: 0, end: 1, part_bytes: 5, artifact_offset: 7, artifact_bytes: 12,
    }, ResponseExtent::CompletePart, Some(10), downloaded).unwrap().unwrap();
    let mut hasher = Sha256::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread().build().unwrap();
    let result = runtime.block_on(async {
        let cx = Cx::current().unwrap();
        let mut caller = NeverStopped;
        let checks = PullCheckpoints::new(&cx, &mut caller);
        let body = Full::new(BytesCursor::new(Bytes::from_static(b"hijkl")));
        read_response_body(&checks, 2, 0, response.bytes, body,
            &mut file, &mut hasher, &mut downloaded, |never| match never {}).await.map(|()| response.bytes)
    });
    assert_eq!(finish_artifact_attempt(2, 0, &manifest.parts[2], 7, 0, response.end,
        &mut file, &hasher, result).unwrap(), 5);
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGhijkl");
    assert_eq!(downloaded, 10, "redownloaded h is charged again");
    assert_eq!(manifest.artifact.bytes - resumed, 9, "only nine valid new bytes remain");
}

#[test]
fn cancelled_fresh_part_restart_does_not_truncate_completed_windows() {
    let (path, mut file) = stage(b"abcDEFGh");
    let final_path = path.with_extension("final");
    let result = restart_part_from_boundary(2, &mut file, (&path, &final_path),
        7, 0, 3, &Sha256::new(), || Err(NetworkPullError::Cancelled {
            cause: Some(CancelKind::CostBudget), part: Some(2),
        }));
    assert!(matches!(result, Err(NetworkPullError::Cancelled {
        cause: Some(CancelKind::CostBudget), part: Some(2),
    })));
    assert_eq!(fs::read(path).unwrap(), b"abcDEFGh");
}


#[test]
fn metadata_exhaustion_preserves_a_corrupt_complete_staging_prefix() {
    let manifest = manifest();
    let (path, mut file) = stage(b"abXDE");
    let limit = 137;
    let remaining = remaining_artifact_allowance(Some(limit), limit).unwrap();
    assert_eq!(remaining, Some(0));
    let error = authenticate_prefix(&mut file, (&path, &path.with_extension("final")),
        &manifest, 5, remaining, &mut |_| Ok(())).err().unwrap();
    assert!(matches!(error, NetworkPullError::Digest { part: 0, .. }));
    assert_eq!(fs::read(&path).unwrap(), b"abXDE");
    assert_eq!(file.metadata().unwrap().len(), 5);
    assert!(matches!(remaining_artifact_allowance(Some(limit), limit + 1),
        Err(NetworkPullError::ManifestDownloadBudgetExceeded { limit: 137, downloaded_bytes: 138 })));
}

#[test]
fn transient_direct_retry_keeps_authenticated_earlier_parts_and_spends_failed_bytes() {
    use asupersync::{bytes::{Bytes, BytesCursor}, http::Full};
    use super::super::{http_body_error, read_response_body, tests::InterruptedBody};

    let manifest = manifest();
    let part = &manifest.parts[1];
    let (path, mut file) = stage(b"abcD");
    let prefix = authenticate_prefix(&mut file, (&path, &path.with_extension("final")),
        &manifest, 4, Some(0), &mut |_| Ok(())).unwrap();
    let mut downloaded = 0;
    let mut retries = PartRetries::new(2);
    let clock = Arc::new(asupersync::time::VirtualClock::starting_at(asupersync::types::Time::from_secs(17)));
    let timer = asupersync::time::TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread().with_timer_driver(timer).build().unwrap();
    runtime.block_on(async {
        let cx = Cx::current().unwrap();
        let mut caller = NeverStopped;
        let checks = PullCheckpoints::new(&cx, &mut caller);
        let mut first_hash = prefix.partial_hasher.clone();
        let result = read_response_body(&checks, 1, 0, 3, InterruptedBody::new(b"EF"),
            &mut file, &mut first_hash, &mut downloaded, |error| http_body_error(1, 0, error))
            .await.map(|()| 3);
        let error = finish_artifact_attempt(1, 0, part, 3, 1, 3,
            &mut file, &first_hash, result).unwrap_err();
        assert!(matches!(error, NetworkPullError::Transport {
            part: 1, mirror: 0, kind: std::io::ErrorKind::ConnectionReset,
        }));
        assert_eq!(file.metadata().unwrap().len(), 4);
        assert_eq!(file.stream_position().unwrap(), 4);
        assert_eq!(fs::read(&path).unwrap(), b"abcD", "absolute rollback preserves earlier parts");
        let delay = retries.next_delay(&error).unwrap();
        let end = artifact_range_end(1, 3, 1, 4, 12, Some(5), downloaded).unwrap();
        assert_eq!(end, 3);
        {
            let mut task = Context::from_waker(Waker::noop());
            let mut wait = std::pin::pin!(wait_for_retry(&checks, 1, delay));
            assert!(wait.as_mut().poll(&mut task).is_pending());
            clock.advance(1_000_000_000);
            assert!(matches!(wait.as_mut().poll(&mut task), Poll::Ready(Ok(()))));
        }
        let body = Full::new(BytesCursor::new(Bytes::from_static(b"EFG")));
        let mut second_hash = prefix.partial_hasher;
        let result = read_response_body(&checks, 1, 0, 3, body,
            &mut file, &mut second_hash, &mut downloaded, |never| match never {})
            .await.map(|()| 3);
        assert_eq!(finish_artifact_attempt(1, 0, part, 3, 1, end,
            &mut file, &second_hash, result).unwrap(), 3);
    });
    assert_eq!(fs::read(&path).unwrap(), b"abcDEFG");
    assert_eq!(downloaded, 5);
    assert!(matches!(artifact_range_end(2, 7, 0, 5, 12, Some(5), downloaded),
        Err(NetworkPullError::DownloadBudgetExceeded {
            downloaded_bytes: 5, retained_bytes: 7, total_bytes: 12, part: 2, ..
        })), "a retry cannot borrow the next part's bytes");
}
