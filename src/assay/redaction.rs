//! Evaluate deterministic PII rules against owner-annotated UTF-8 documents.
//! Replay uses the production detector union, mask editor and fresh residual
//! scan. Only aggregate measurements and keyed corpus bindings are exported.

use std::collections::BTreeSet;
use serde::{Deserialize, Serialize};
use crate::{
    execution_identity::Sha256Digest,
    receipt::{CommitmentDomain, CommitmentKey, ContentCommitment},
    tasks::redact::{
        PiiKind, RedactError,
        actions::{self, ActionPolicy, EditBudget, RedactionAction},
        detectors::{RuleBudget, RuleSet}, union::{DetectedDocument, OVERLAP_POLICY},
    },
};
use super::{AssayError, Limits, dataset::strict_json};

mod metrics;
pub use metrics::{Coverage, DetectorScores, Metrics};
#[cfg(test)] mod tests;

pub const PROTOCOL: &str = "fnlp.assay.redact-rules";
const MAX_GOLD_PER_DOCUMENT: usize = 4096;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Suite {
    schema_version: u32, task: String, dataset_version: String,
    rules: RuleSet, expected_input_sha256: Sha256Digest,
    locked_test_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row { id: String, text: String, spans: Vec<Gold> }

#[derive(Clone, Copy, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(deny_unknown_fields)]
struct Gold { byte_start: usize, byte_end: usize, kind: PiiKind }

#[derive(Serialize)]
pub struct Report {
    pub schema_version: u32, pub protocol: &'static str, pub evidence: &'static str,
    pub activation_authority: bool, pub dataset_version: String, pub suite: ContentCommitment, pub cases: ContentCommitment,
    pub rules: RuleSet, pub rule_profile: &'static str, pub overlap_policy: &'static str,
    pub minimum_documents: usize, pub locked_documents: usize,
    #[serde(flatten)]
    pub measurement: Measurement,
}

#[derive(Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Measurement { InsufficientData, Measured { metrics: Metrics } }

/// Consume the exact pinned NDJSON once. The size and row caps jointly bound
/// the two rule scans per document. Only one row and its hit lists are live
/// during replay; duplicate-unit tracking retains digests rather than text.
pub fn evaluate(manifest: &[u8], cases: &[u8], key: &CommitmentKey, namespace: &str,
    minimum_documents: usize, limits: Limits) -> Result<Report, AssayError> {
    limits.validate()?;
    if !(5..=100_000).contains(&minimum_documents) { return Err(AssayError::Options); }
    if manifest.len() > limits.max_manifest_bytes || cases.len() > limits.max_input_bytes {
        return Err(AssayError::InputLimit);
    }
    let value: serde_json::Value = strict_json(manifest, 4096)?;
    if !value.get("rules").is_some_and(serde_json::Value::is_object) {
        return Err(AssayError::Manifest);
    }
    let suite: Suite = serde_json::from_value(value).map_err(|_| AssayError::Manifest)?;
    if suite.schema_version != 1 || suite.task != "redact-rules" || !identifier(&suite.dataset_version)
        || suite.rules.enabled.is_empty() || suite.rules.validate().is_err() {
        return Err(AssayError::Manifest);
    }
    if suite.locked_test_ids.is_empty() || suite.locked_test_ids.len() > limits.max_rows {
        return Err(AssayError::SplitMembership);
    }
    let mut pending = BTreeSet::new();
    for id in &suite.locked_test_ids {
        if !identifier(id) || !pending.insert(id.as_str()) { return Err(AssayError::SplitMembership); }
    }
    let digest = Sha256Digest::of_bytes(cases);
    if digest != suite.expected_input_sha256 { return Err(AssayError::InputDigest); }
    let suite_binding = key.commit(CommitmentDomain::Configuration, namespace, "redact_rules_manifest_v1", manifest)
        .map_err(|_| AssayError::Commitment)?;
    let cases_binding = key.commit(CommitmentDomain::Input, namespace, "redact_rules_cases_sha256_hex_v1",
        digest.to_hex().as_bytes()).map_err(|_| AssayError::Commitment)?;
    let text = std::str::from_utf8(cases).map_err(|_| AssayError::Json)?;
    let mut units = BTreeSet::new();
    let mut metrics = Metrics::new(&suite.rules);
    let eligible = pending.len() >= minimum_documents;
    for line in text.split_terminator('\n') {
        if line.len() > limits.max_line_bytes { return Err(AssayError::InputLimit); }
        let value: serde_json::Value = strict_json(line.as_bytes(), limits.max_line_bytes)?;
        let spans = value.get("spans").and_then(serde_json::Value::as_array).ok_or(AssayError::Observation)?;
        if spans.len() > MAX_GOLD_PER_DOCUMENT { return Err(AssayError::InputLimit); }
        if spans.iter().any(|span| !span.is_object()) { return Err(AssayError::Observation); }
        let mut row: Row = serde_json::from_value(value).map_err(|_| AssayError::Observation)?;
        if !pending.remove(row.id.as_str()) { return Err(AssayError::SplitMembership); }
        if row.text.is_empty() { return Err(AssayError::Observation); }
        if !units.insert(Sha256Digest::of_bytes(row.text.as_bytes())) { return Err(AssayError::DuplicateUnit); }
        row.spans.sort_unstable();
        if row.spans.windows(2).any(|pair| pair[0] == pair[1]) || row.spans.iter().any(|g|
            g.byte_start >= g.byte_end || row.text.get(g.byte_start..g.byte_end).is_none()) {
            return Err(AssayError::Observation);
        }
        if eligible { replay(&row, &suite.rules, &mut metrics)?; }
    }
    if !pending.is_empty() { return Err(AssayError::SplitMembership); }
    let profile = suite.rules.profile();
    Ok(Report { schema_version: 1, protocol: PROTOCOL,
        evidence: if eligible { "executed_rule_mask_with_caller_gold" } else { "validated_corpus_without_replay" },
        dataset_version: suite.dataset_version,
        activation_authority: false, suite: suite_binding, cases: cases_binding, rules: suite.rules,
        rule_profile: profile, overlap_policy: OVERLAP_POLICY, minimum_documents, locked_documents: units.len(),
        measurement: if eligible { Measurement::Measured { metrics: metrics.finish() } } else { Measurement::InsufficientData } })
}

fn identifier(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && !s.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn replay(row: &Row, rules: &RuleSet, metrics: &mut Metrics) -> Result<(), AssayError> {
    let budget = RuleBudget::default();
    let (document, detections) = DetectedDocument::rules_with_detections(&row.text, rules, budget)
        .map_err(replay_error)?;
    let policy = ActionPolicy { default_action: RedactionAction::Mask, ..ActionPolicy::default() };
    let output = actions::apply(&document, &policy, None, EditBudget::default()).map_err(replay_error)?;
    let residual = DetectedDocument::rules_only(output.text(), rules, budget).map_err(replay_error)?;
    metrics.observe(row, &document, &detections, residual.regions().len())
}

fn replay_error(error: RedactError) -> AssayError {
    match error {
        RedactError::AllocationRefused => AssayError::Allocation,
        RedactError::CandidateBudget | RedactError::InputBudget | RedactError::OutputBudget
        | RedactError::DetectionBudget | RedactError::WorkBudget => AssayError::InputLimit,
        _ => AssayError::Observation,
    }
}
