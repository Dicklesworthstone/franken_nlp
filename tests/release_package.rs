//! Integration coverage for the immutable model-release package closure.

#[path = "support/release_conversion.rs"]
mod release_conversion;

use franken_nlp::artifact::package;

use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use package::{
    MAX_RELEASE_PARTS, ModelAssetReceipt, PackageError, PackageFile, PackageRequest,
    RELEASE_PART_BYTES, package_model, release_part_count, release_part_len, release_part_name,
    verify_model_package,
};

const LOGICAL_NAME: &str = "tiny-release.fnlpq";

#[test]
fn fixed_part_layout_rejects_zero_and_covers_exact_boundary_one_over_tail_and_64_cap() {
    let empty = release_part_count(0).expect_err("empty artifacts cannot form a release");
    assert!(empty.to_string().contains("artifact_bytes must be non-zero"));
    assert!(release_part_len(0, 0).is_err());
    assert_eq!(release_part_count(7).unwrap(), 1);
    assert_eq!(release_part_len(7, 0).unwrap(), 7);

    assert_eq!(release_part_count(RELEASE_PART_BYTES).unwrap(), 1);
    assert_eq!(
        release_part_len(RELEASE_PART_BYTES, 0).unwrap(),
        RELEASE_PART_BYTES
    );
    assert_eq!(release_part_count(RELEASE_PART_BYTES + 1).unwrap(), 2);
    assert_eq!(
        release_part_len(RELEASE_PART_BYTES + 1, 0).unwrap(),
        RELEASE_PART_BYTES
    );
    assert_eq!(release_part_len(RELEASE_PART_BYTES + 1, 1).unwrap(), 1);
    assert_eq!(
        release_part_name(LOGICAL_NAME, MAX_RELEASE_PARTS - 1).unwrap(),
        "tiny-release.fnlpq.part63"
    );

    let at_cap = RELEASE_PART_BYTES * u64::try_from(MAX_RELEASE_PARTS).unwrap();
    assert_eq!(release_part_count(at_cap).unwrap(), MAX_RELEASE_PARTS);
    let cap_error = release_part_count(at_cap + 1).expect_err("65th part rejects");
    assert!(cap_error.to_string().contains("exceeds v1 cap 64"));
}

#[test]
fn nonempty_tail_artifacts_split_and_reassemble_byte_identically() {
    for (label, source) in [("single", vec![0]), ("tail", vec![0, 1, 2, 3, 255])] {
        let fixture = package_fixture(label, &source);
        let report = package_model(&fixture.request()).expect("package synthetic artifact");
        let verified = verify_model_package(&fixture.staging_dir).expect("verify package closure");
        assert_eq!(verified, report);

        let reassembled = report.parts.iter().try_fold(Vec::new(), |mut bytes, part| {
            bytes.extend(fs::read(fixture.staging_dir.join(&part.name))?);
            Ok::<_, std::io::Error>(bytes)
        });
        assert_eq!(reassembled.expect("read ordered parts"), source, "{label}");
    }
}

#[test]
fn empty_artifact_rejects_before_reading_sidecars_or_creating_staging() {
    let fixture = package_fixture("empty-before-sidecars", &[1]);
    fs::write(&fixture.artifact, b"").expect("empty the isolated artifact fixture");
    let mut request = fixture.request();
    request.conversion_receipt = fixture.artifact.with_file_name("missing-conversion.json");
    request.license_bundle_dir = fixture.artifact.with_file_name("missing-licenses");

    let error = package_model(&request).expect_err("empty source cannot produce a package");
    assert!(
        error.to_string().contains("artifact_bytes must be non-zero"),
        "{error}"
    );
    assert!(
        !fixture.staging_dir.exists(),
        "empty preflight must not create staging"
    );
    assert!(fs::read(&fixture.artifact).unwrap().is_empty());
}

#[test]
fn retained_zero_part_receipt_rejects_before_package_member_checks() {
    let fixture = package_fixture("retained-empty-receipt", &[1, 2, 3]);
    package_model(&fixture.request()).expect("create nonempty retained package");
    let mut receipt = read_receipt(&fixture.staging_dir);
    receipt.artifact_bytes = 0;
    receipt.parts.clear();
    // Standard independent SHA-256 known answer for the empty byte stream.
    receipt.fnlpq_file_sha256 =
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned();
    write_receipt(&fixture.staging_dir, &receipt);

    let error = verify_model_package(&fixture.staging_dir)
        .expect_err("zero-part receipt cannot produce successful verification");
    assert!(
        error.to_string().contains("artifact_bytes must be non-zero"),
        "shape refusal must precede inventory and member checks: {error}"
    );
}

#[test]
fn sha256sums_is_one_strict_record_per_hashed_release_member() {
    let fixture = package_fixture("sha256sums", &[1, 2, 3]);
    let report = package_model(&fixture.request()).expect("package synthetic artifact");
    let sums = fs::read_to_string(fixture.staging_dir.join("SHA256SUMS")).expect("read sums");
    let lines = sums.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), report.parts.len() + 1 + 3 + 1 + 1);
    for line in lines {
        let (digest, name) = line.split_once("  ").expect("two-space sum delimiter");
        assert_eq!(digest.len(), 64, "digest width");
        assert!(
            digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        );
        assert!(!name.is_empty());
        assert!(
            name.bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        );
    }
}

#[test]
fn tampered_missing_and_renamed_part_rejections_name_the_member() {
    let tampered = package_fixture("tampered", &[7, 8, 9]);
    let report = package_model(&tampered.request()).expect("package synthetic artifact");
    let part = &report.parts[0].name;
    OpenOptions::new()
        .append(true)
        .open(tampered.staging_dir.join(part))
        .expect("open test package part")
        .write_all(&[0xff])
        .expect("tamper test package part");
    assert_named_rejection(verify_model_package(&tampered.staging_dir), part);

    for label in ["missing", "renamed"] {
        let fixture = package_fixture(label, &[3, 2, 1]);
        let report = package_model(&fixture.request()).expect("package synthetic artifact");
        let part = &report.parts[0].name;
        fs::rename(
            fixture.staging_dir.join(part),
            fixture.staging_dir.join(format!("{label}-{part}")),
        )
        .expect("rename test package part");
        assert_named_rejection(verify_model_package(&fixture.staging_dir), part);
    }
}

#[test]
fn wrong_order_and_edited_receipt_fields_reject_before_exposure() {
    let wrong_order = package_fixture("wrong-order", &[5]);
    package_model(&wrong_order.request()).expect("package synthetic artifact");
    let mut receipt = read_receipt(&wrong_order.staging_dir);
    receipt.artifact_bytes = RELEASE_PART_BYTES + 1;
    receipt.parts = vec![
        PackageFile {
            name: release_part_name(LOGICAL_NAME, 1).unwrap(),
            bytes: 1,
            sha256: "1".repeat(64),
        },
        PackageFile {
            name: release_part_name(LOGICAL_NAME, 0).unwrap(),
            bytes: RELEASE_PART_BYTES,
            sha256: "2".repeat(64),
        },
    ];
    write_receipt(&wrong_order.staging_dir, &receipt);
    assert_named_rejection(
        verify_model_package(&wrong_order.staging_dir),
        "tiny-release.fnlpq.part01",
    );

    let edited = package_fixture("edited-receipt", &[6]);
    package_model(&edited.request()).expect("package synthetic artifact");
    let mut receipt = read_receipt(&edited.staging_dir);
    receipt.part_bytes = 1;
    write_receipt(&edited.staging_dir, &receipt);
    assert_named_rejection(
        verify_model_package(&edited.staging_dir),
        "MODEL_ASSET_RECEIPT.json",
    );
}

#[test]
fn conversion_receipt_must_bind_the_actual_artifact_before_publication() {
    for (label, receipt_payload, field) in [
        ("wrong-length", b"long".as_slice(), "output_len"),
        ("same-length", b"bad".as_slice(), "fnlpq_file_sha256"),
    ] {
        let fixture = package_fixture(label, b"abc");
        fs::write(&fixture.conversion_receipt, release_conversion::canonical_receipt(receipt_payload)).unwrap();
        let error = package_model(&fixture.request()).unwrap_err().to_string();
        assert!(error.contains("CONVERSION_RECEIPT.json") && error.contains(field), "{error}");
        assert!(!fixture.staging_dir.join("MODEL_ASSET_RECEIPT.json").exists());
    }

    let fixture = package_fixture("malformed-conversion", b"abc");
    fs::write(&fixture.conversion_receipt, b"{}").unwrap();
    assert_named_rejection(package_model(&fixture.request()), "CONVERSION_RECEIPT.json");
    assert!(!fixture.staging_dir.exists());
}

/// Preserve the outer package inventory when testing an inconsistent inner identity.
fn replace_packaged_conversion(dir: &Path, swapped: &str) {
    use sha2::{Digest, Sha256};

    let sums_path = dir.join("SHA256SUMS");
    let sums = fs::read_to_string(&sums_path).unwrap();
    let mut receipt = read_receipt(dir);
    let old_conversion = receipt.conversion_receipt.sha256.clone();
    let model_path = dir.join("MODEL_ASSET_RECEIPT.json");
    let old_model = format!("{:x}", Sha256::digest(fs::read(&model_path).unwrap()));
    fs::write(dir.join("CONVERSION_RECEIPT.json"), swapped.as_bytes()).unwrap();
    let new_conversion = format!("{:x}", Sha256::digest(swapped.as_bytes()));
    receipt.conversion_receipt.bytes = swapped.len() as u64;
    receipt.conversion_receipt.sha256.clone_from(&new_conversion);
    write_receipt(dir, &receipt);
    let new_model = format!("{:x}", Sha256::digest(fs::read(model_path).unwrap()));
    fs::write(sums_path, sums.replace(&old_conversion, &new_conversion).replace(&old_model, &new_model)).unwrap();
}

#[test]
fn verifier_rejects_internally_checksummed_receipt_from_a_different_conversion() {
    let fixture = package_fixture("swapped-conversion", b"abc");
    package_model(&fixture.request()).unwrap();
    let dir = &fixture.staging_dir;
    replace_packaged_conversion(dir, &release_conversion::canonical_receipt(b"xyz"));
    let error = verify_model_package(dir).unwrap_err().to_string();
    assert!(error.contains("fnlpq_file_sha256"), "{error}");
}

#[test]
fn packaging_and_reverification_bind_the_physical_identity_even_when_raw_hash_matches() {
    use franken_nlp::artifact::converter::ConversionReceipt;

    let fixture = package_fixture("wrong-framed-digest", b"abc");
    let mut conversion = ConversionReceipt::parse_canonical_json(
        &release_conversion::canonical_receipt(b"abc"),
    ).unwrap();
    conversion.fnlpq_framed_sha256 = "0".repeat(64);
    let wrong = conversion.canonical_json().unwrap();
    fs::write(&fixture.conversion_receipt, &wrong).unwrap();
    let error = package_model(&fixture.request()).unwrap_err().to_string();
    assert!(error.contains("fnlpq_framed_sha256"), "{error}");
    assert!(!fixture.staging_dir.join("MODEL_ASSET_RECEIPT.json").exists());

    let existing = package_fixture("staged-wrong-framed-digest", b"abc");
    package_model(&existing.request()).unwrap();
    replace_packaged_conversion(&existing.staging_dir, &wrong);
    let error = verify_model_package(&existing.staging_dir).unwrap_err().to_string();
    assert!(error.contains("fnlpq_framed_sha256"), "{error}");
}

#[test]
fn substituted_license_member_refuses_packaging_before_staging() {
    let fixture = package_fixture("wrong-notice", b"abc");
    fs::write(fixture.license_bundle_dir.join("MODIFICATION_NOTICE.txt"), b"unrelated notice").unwrap();
    let error = package_model(&fixture.request()).unwrap_err().to_string();
    assert!(error.contains("license_bundle_sha256"), "{error}");
    assert!(!fixture.staging_dir.exists());
}

fn assert_named_rejection(result: Result<package::PackageReport, PackageError>, name: &str) {
    let error = result.expect_err("hostile release package must reject");
    assert!(
        error.to_string().contains(name),
        "error must name {name:?}: {error}"
    );
}

fn read_receipt(staging_dir: &Path) -> ModelAssetReceipt {
    serde_json::from_slice(
        &fs::read(staging_dir.join("MODEL_ASSET_RECEIPT.json")).expect("read test receipt"),
    )
    .expect("parse test receipt")
}

fn write_receipt(staging_dir: &Path, receipt: &ModelAssetReceipt) {
    fs::write(
        staging_dir.join("MODEL_ASSET_RECEIPT.json"),
        serde_json::to_vec_pretty(receipt).expect("serialize test receipt"),
    )
    .expect("edit test receipt");
}

struct Fixture {
    artifact: PathBuf,
    conversion_receipt: PathBuf,
    license_bundle_dir: PathBuf,
    staging_dir: PathBuf,
}

impl Fixture {
    fn request(&self) -> PackageRequest {
        PackageRequest {
            artifact: self.artifact.clone(),
            staging_dir: self.staging_dir.clone(),
            logical_artifact_name: LOGICAL_NAME.to_owned(),
            conversion_receipt: self.conversion_receipt.clone(),
            license_bundle_dir: self.license_bundle_dir.clone(),
        }
    }
}

fn package_fixture(label: &str, artifact_bytes: &[u8]) -> Fixture {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "franken-nlp-release-package-{label}-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&root).expect("create isolated package fixture directory");
    let artifact = root.join(LOGICAL_NAME);
    fs::write(&artifact, artifact_bytes).expect("write synthetic artifact");
    let conversion_receipt = root.join("conversion-source.json");
    fs::write(&conversion_receipt, release_conversion::canonical_receipt(artifact_bytes)).expect("write conversion receipt");
    let license_bundle_dir = root.join("license-bundle");
    fs::create_dir(&license_bundle_dir).expect("create license bundle directory");
    for (name, bytes) in release_conversion::LICENSES {
        fs::write(license_bundle_dir.join(name), bytes).expect("write required license member");
    }
    Fixture {
        artifact,
        conversion_receipt,
        license_bundle_dir,
        staging_dir: root.join("release-staging"),
    }
}
