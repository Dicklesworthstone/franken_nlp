//! Score original byte coverage irrespective of the rule type triggering a mask.
//! Raw detector precision separately requires both exact type and boundaries.
use std::collections::BTreeMap;
use serde::Serialize;
use super::Row;
use crate::{
    assay::AssayError,
    tasks::redact::{Detection, Detector, PiiKind, detectors::RuleSet, union::DetectedDocument},
};

#[derive(Default, Serialize)]
pub struct Coverage {
    pub fully_masked: u64, pub partially_masked: u64, pub untouched: u64,
}
impl Coverage {
    fn total(&self) -> u64 { self.fully_masked + self.partially_masked + self.untouched }
}

#[derive(Serialize)]
pub struct DetectorScores {
    pub kind: PiiKind, pub predicted: u64, pub exact_type_and_bounds: u64, pub gold_of_kind: u64,
    pub precision: Option<f64>, pub recall: Option<f64>,
}

#[derive(Default, Serialize)]
pub struct Metrics {
    pub source_bytes: u64, pub annotated_bytes: u64, pub masked_bytes: u64,
    pub annotated_masked_bytes: u64, pub exposed_annotated_bytes: u64, pub masked_unannotated_bytes: u64,
    pub byte_precision: Option<f64>, pub byte_recall: Option<f64>,
    pub full_span_recall: Option<f64>,
    pub documents_with_exposed_gold: usize, pub documents_with_residual_detections: usize,
    pub residual_regions: usize, pub by_kind: BTreeMap<PiiKind, Coverage>,
    pub by_detector: BTreeMap<Detector, DetectorScores>,
}

impl Metrics {
    pub(super) fn new(rules: &RuleSet) -> Self {
        let mut totals = Self::default();
        for (detector, kind) in [
            (Detector::EmailAsciiV1, PiiKind::Email), (Detector::PhoneAsciiV1, PiiKind::Phone),
            (Detector::UrlHttpV1, PiiKind::Url), (Detector::IpLiteralV1, PiiKind::IpAddress),
            (Detector::IpEndpointV1, PiiKind::IpAddress), (Detector::CardLuhnV1, PiiKind::CreditCard),
            (Detector::DateIsoV1, PiiKind::Date), (Detector::UsSsnDashedV1, PiiKind::UsSsn),
            (Detector::IbanMod97V1, PiiKind::Iban),
            (Detector::PhoneSeparatedAsciiV1, PiiKind::Phone),
            (Detector::CardSeparatedLuhnV1, PiiKind::CreditCard),
        ] {
            if rules.enabled.contains(&kind) {
                totals.by_detector.insert(detector, DetectorScores { kind, predicted: 0, exact_type_and_bounds: 0,
                    gold_of_kind: 0, precision: None, recall: None });
            }
        }
        totals
    }

    pub(super) fn observe(&mut self, row: &Row, doc: &DetectedDocument<'_>, detections: &[Detection],
        residual_regions: usize) -> Result<(), AssayError> {
        // At most one u32 per source byte plus a sentinel; each row fits the
        // 64 KiB Assay line bound. Sorting gold once allows nested annotations
        // of different types without counting their shared bytes twice.
        let mut masked = Vec::<u32>::new();
        masked.try_reserve_exact(row.text.len() + 1).map_err(|_| AssayError::Allocation)?;
        masked.resize(row.text.len() + 1, 0);
        for region in doc.regions() {
            masked[region.span.byte_start + 1..=region.span.byte_end].fill(1);
        }
        let mut total = 0;
        for count in &mut masked { total += *count; *count = total; }
        let mut union_end = 0;
        let mut exposed = false;
        for gold in &row.spans {
            let start = gold.byte_start;
            let end = gold.byte_end;
            let coverage = self.by_kind.entry(gold.kind).or_default();
            let overlap = (masked[end] - masked[start]) as usize;
            if overlap == end - start { coverage.fully_masked += 1; }
            else {
                exposed = true;
                if overlap == 0 { coverage.untouched += 1; } else { coverage.partially_masked += 1; }
            }
            if end > union_end {
                let fresh_start = start.max(union_end);
                self.annotated_bytes += (end - fresh_start) as u64;
                self.annotated_masked_bytes += u64::from(masked[end] - masked[fresh_start]);
                union_end = end;
            }
        }
        for hit in detections {
            let detector = self.by_detector.get_mut(&hit.detector).ok_or(AssayError::Observation)?;
            detector.predicted += 1;
            let key = super::Gold { byte_start: hit.span.byte_start, byte_end: hit.span.byte_end, kind: hit.kind };
            if row.spans.binary_search(&key).is_ok() { detector.exact_type_and_bounds += 1; }
        }
        self.source_bytes += row.text.len() as u64;
        self.masked_bytes += u64::from(masked[row.text.len()]);
        self.documents_with_exposed_gold += usize::from(exposed);
        self.documents_with_residual_detections += usize::from(residual_regions != 0);
        self.residual_regions += residual_regions;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Self {
        self.exposed_annotated_bytes = self.annotated_bytes - self.annotated_masked_bytes;
        self.masked_unannotated_bytes = self.masked_bytes - self.annotated_masked_bytes;
        self.byte_precision = ratio(self.annotated_masked_bytes, self.masked_bytes);
        self.byte_recall = ratio(self.annotated_masked_bytes, self.annotated_bytes);
        self.full_span_recall = ratio(self.by_kind.values().map(|c| c.fully_masked).sum(),
            self.by_kind.values().map(Coverage::total).sum());
        for detector in self.by_detector.values_mut() {
            detector.gold_of_kind = self.by_kind.get(&detector.kind).map_or(0, Coverage::total);
            detector.precision = ratio(detector.exact_type_and_bounds, detector.predicted);
            detector.recall = ratio(detector.exact_type_and_bounds, detector.gold_of_kind);
        }
        self
    }
}

fn ratio(n: u64, d: u64) -> Option<f64> {
    if d == 0 { None } else { Some(n as f64 / d as f64) }
}
