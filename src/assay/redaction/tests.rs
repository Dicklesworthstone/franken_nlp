use serde_json::{Value, json};
use super::*;
use crate::tasks::redact::Detector;

fn rows() -> Vec<Value> {
    vec![
        json!({"id":"one","text":"é a@example.org now","spans":[
            {"kind":"email","byte_start":3,"byte_end":16},{"kind":"person","byte_start":0,"byte_end":4},
            {"kind":"organization","byte_start":3,"byte_end":7}]}),
        json!({"id":"two","text":"private Alice","spans":[{"kind":"person","byte_start":8,"byte_end":13}]}),
        json!({"id":"three","text":"noise x@site.org","spans":[]}),
        json!({"id":"four","text":"ordinary clean document","spans":[]}),
        json!({"id":"five","text":"ID 192.0.2.1:443","spans":[{"kind":"ip_address","byte_start":3,"byte_end":12}]}),
    ]
}
fn suite(rows: &[Value]) -> (Vec<u8>, Vec<u8>) {
    let cases = rows.iter().map(|row| row.to_string() + "\n").collect::<String>().into_bytes();
    let manifest = json!({"schema_version":1,"task":"redact-rules","dataset_version":"v1",
        "rules":{"enabled":["email","ip_address"]},"expected_input_sha256":Sha256Digest::of_bytes(&cases),
        "locked_test_ids":rows.iter().map(|r| &r["id"]).collect::<Vec<_>>()});
    (manifest.to_string().into_bytes(), cases)
}
fn run(manifest: &[u8], cases: &[u8], minimum: usize) -> Result<Report, AssayError> {
    let key = CommitmentKey::new("test", [42; 32]).unwrap();
    evaluate(manifest, cases, &key, "synthetic", minimum, Limits::default())
}
#[test]
fn actual_rule_hits_measure_misses_overmasking_and_overlap_on_original_unicode_bytes() {
    let (manifest, cases) = suite(&rows());
    let report = run(&manifest, &cases, 5).unwrap();
    assert_eq!(report.evidence, "executed_rule_mask_with_caller_gold");
    let wire = crate::canonjson::canonical_string(&report).unwrap();
    for private in ["a@example.org", "Alice", "192.0.2.1", "ordinary clean", "locked_test_ids",
        &Sha256Digest::of_bytes(&cases).to_hex()] { assert!(!wire.contains(private)); }
    let Measurement::Measured { metrics: m } = report.measurement else { panic!("expected scorecard") };
    assert_eq!((m.annotated_bytes, m.annotated_masked_bytes, m.exposed_annotated_bytes), (30, 22, 8));
    assert_eq!(m.masked_unannotated_bytes, "x@site.org".len() as u64);
    assert_eq!(m.by_kind[&PiiKind::Person].partially_masked, 1);
    assert_eq!(m.by_kind[&PiiKind::Person].untouched, 1);
    assert_eq!(m.by_kind[&PiiKind::Organization].fully_masked, 1);
    assert_eq!(m.full_span_recall, Some(3.0 / 5.0));
    let email = &m.by_detector[&Detector::EmailAsciiV1];
    assert_eq!((email.precision, email.recall), (Some(0.5), Some(1.0)));
    assert_eq!(m.by_detector[&Detector::IpEndpointV1].precision, Some(1.0));
    assert_eq!(m.by_detector[&Detector::IpLiteralV1].precision, None);
    assert_eq!(m.documents_with_exposed_gold, 2);
    assert_eq!(m.documents_with_residual_detections, 0);
}
#[test]
fn unverified_or_ambiguous_populations_never_yield_a_partial_scorecard() {
    let (manifest, mut cases) = suite(&rows());
    cases.push(b' ');
    assert!(matches!(run(&manifest, &cases, 5), Err(AssayError::InputDigest)));
    let mut invalid = rows(); invalid[1]["text"] = invalid[0]["text"].clone();
    let (manifest, cases) = suite(&invalid);
    assert!(matches!(run(&manifest, &cases, 5), Err(AssayError::DuplicateUnit)));
    let mut invalid = rows(); invalid[1]["id"] = invalid[0]["id"].clone();
    let (manifest, cases) = suite(&invalid);
    assert!(matches!(run(&manifest, &cases, 5), Err(AssayError::SplitMembership)));
    for spans in [
        json!([{"kind":"person","byte_start":1,"byte_end":4}]),
        json!([{"kind":"person","byte_start":2,"byte_end":2}]),
        json!([{"kind":"person","byte_start":0,"byte_end":200}]),
        json!([{"kind":"person","byte_start":2,"byte_end":3},{"kind":"person","byte_start":2,"byte_end":3}]),
    ] {
        let mut invalid = rows(); invalid[0]["spans"] = spans;
        let (manifest, cases) = suite(&invalid);
        assert!(matches!(run(&manifest, &cases, 5), Err(AssayError::Observation)));
    }
}
#[test]
fn tiny_populations_are_validated_and_zero_denominators_stay_undefined() {
    let mut samples = rows();
    let (manifest, cases) = suite(&samples[..1]);
    let small_report = run(&manifest, &cases, 5).unwrap();
    assert_eq!(small_report.evidence, "validated_corpus_without_replay");
    assert_eq!(small_report.dataset_version, "v1");
    assert!(matches!(small_report.measurement, Measurement::InsufficientData));
    for (index, row) in samples.iter_mut().enumerate() {
        row["text"] = json!(format!("ordinary{index}")); row["spans"] = json!([]);
    }
    let (manifest, cases) = suite(&samples);
    let Measurement::Measured { metrics } = run(&manifest, &cases, 5).unwrap().measurement else { panic!() };
    assert_eq!(metrics.byte_precision, None);
    assert_eq!(metrics.byte_recall, None);
    assert_eq!(metrics.full_span_recall, None);
}

#[test]
fn positional_manifest_rules_rows_and_annotations_cannot_enter_object_contracts() {
    let original = rows();
    let (manifest_bytes, cases) = suite(&original);
    let mut manifest: Value = super::strict_json(&manifest_bytes, 4096).unwrap();
    let positional = json!([1, "redact-rules", "v1", manifest["rules"],
        manifest["expected_input_sha256"], manifest["locked_test_ids"]]);
    assert!(matches!(run(positional.to_string().as_bytes(), &cases, 5), Err(AssayError::Manifest)));
    manifest["rules"] = json!([["email", "ip_address"]]);
    assert!(matches!(run(manifest.to_string().as_bytes(), &cases, 5), Err(AssayError::Manifest)));

    for first in [json!(["one", original[0]["text"], original[0]["spans"]]),
        json!({"id":"one","text":original[0]["text"],"spans":[[3,16,"email"]]})] {
        let mut changed = original.clone();
        changed[0] = first;
        let cases = changed.iter().map(|r| r.to_string() + "\n").collect::<String>().into_bytes();
        let mut manifest: Value = super::strict_json(&manifest_bytes, 4096).unwrap();
        manifest["expected_input_sha256"] = json!(Sha256Digest::of_bytes(&cases));
        assert!(matches!(run(manifest.to_string().as_bytes(), &cases, 5), Err(AssayError::Observation)));
    }
}
