//! Versioned rule automata, not a general Unicode or locale-aware PII oracle.
//! ASCII email/phone/card shapes, HTTP(S) URLs, IP literals, and opt-in ISO
//! calendar dates. Unicode text around a match retains exact original offsets.
//! Homoglyph/zero-width obfuscation is NOT normalized or universally detected.

mod iban;

use std::{collections::BTreeSet, net::{IpAddr, SocketAddrV4}, str::FromStr};
use serde::{Deserialize, Serialize};
use super::{Detection, Detector, PiiKind, RedactError};
use crate::validation::grounded_fields::VerifiedSourceSpan;

pub const RULE_PROFILE: &str = "ascii-contact-ip-luhn-iso-date-v3";
const MAX_DETECTIONS: usize = 16_384;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuleSet { pub enabled: BTreeSet<PiiKind> }
impl Default for RuleSet {
    fn default() -> Self {
        Self { enabled: [PiiKind::Email, PiiKind::Phone, PiiKind::Url,
            PiiKind::IpAddress, PiiKind::CreditCard].into_iter().collect() }
    }
}
impl RuleSet {
    /// Keep existing policy digests and retained-job recipes reproducible.
    pub fn profile(&self) -> &'static str {
        let numbers = self.enabled.contains(&PiiKind::Phone) || self.enabled.contains(&PiiKind::CreditCard);
        match (self.enabled.contains(&PiiKind::Iban), self.enabled.contains(&PiiKind::UsSsn), numbers) {
            (true, _, true) => "ascii-contact-ip-luhn-iso-date-ssn-iban-r103-v2",
            (true, _, false) => "ascii-contact-ip-luhn-iso-date-ssn-iban-r103-v1",
            (false, true, true) => "ascii-contact-ip-luhn-iso-date-us-ssn-v2",
            (false, true, false) => "ascii-contact-ip-luhn-iso-date-us-ssn-v1",
            (false, false, true) => RULE_PROFILE,
            (false, false, false) => "ascii-contact-ip-luhn-iso-date-v2",
        }
    }

    pub fn validate(&self) -> Result<(), RedactError> {
        if self.enabled.iter().any(|kind| !matches!(kind, PiiKind::Email | PiiKind::Phone
            | PiiKind::Url | PiiKind::IpAddress | PiiKind::CreditCard | PiiKind::Date | PiiKind::UsSsn | PiiKind::Iban)) {
            return Err(RedactError::InvalidOptions);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuleBudget {
    pub max_input_bytes: usize,
    pub max_detections: usize,
    pub max_candidate_bytes: usize,
    pub max_work: u64,
}
impl Default for RuleBudget {
    fn default() -> Self {
        Self { max_input_bytes: 1024 * 1024, max_detections: 4096,
            max_candidate_bytes: 4096, max_work: 128 * 1024 * 1024 }
    }
}

/// Price all scans, bounded sorting, and scalar-coordinate conversion before
/// running. The conservative work bound is not measured performance telemetry.
pub fn detect(source: &str, rules: &RuleSet, budget: RuleBudget) -> Result<Vec<Detection>, RedactError> {
    rules.validate()?;
    if budget.max_detections == 0 || budget.max_detections > MAX_DETECTIONS
        || !(64..=65_536).contains(&budget.max_candidate_bytes) { return Err(RedactError::InvalidOptions); }
    if source.len() > budget.max_input_bytes { return Err(RedactError::InputBudget); }
    // The opt-in IBAN recognizer can look ahead through a full print form.
    let scan_cost = if rules.enabled.contains(&PiiKind::Iban) { 112 } else { 64 };
    let numeric_cost = if rules.enabled.contains(&PiiKind::Phone) || rules.enabled.contains(&PiiKind::CreditCard) { 14 } else { 0 };
    let work = (source.len() as u64).checked_mul(scan_cost + numeric_cost)
        .and_then(|n| n.checked_add((budget.max_detections as u64) * 64))
        .ok_or(RedactError::WorkBudget)?;
    if work > budget.max_work { return Err(RedactError::WorkBudget); }
    let mut scan = Scan { source, budget, hits: Vec::new() };
    if rules.enabled.contains(&PiiKind::Email) { scan.emails()?; }
    if rules.enabled.contains(&PiiKind::Url) { scan.urls()?; }
    if rules.enabled.contains(&PiiKind::IpAddress) { scan.ips()?; }
    if rules.enabled.contains(&PiiKind::Phone) || rules.enabled.contains(&PiiKind::CreditCard) { scan.numbers(rules)?; }
    if rules.enabled.contains(&PiiKind::Date) { scan.dates()?; }
    if rules.enabled.contains(&PiiKind::UsSsn) { scan.us_ssns()?; }
    if rules.enabled.contains(&PiiKind::Iban) { scan.ibans()?; }
    scan.finish()
}

struct Scan<'a> { source: &'a str, budget: RuleBudget, hits: Vec<(usize, usize, PiiKind, Detector)> }
impl Scan<'_> {
    fn push(&mut self, start: usize, end: usize, kind: PiiKind, detector: Detector) -> Result<(), RedactError> {
        if start >= end || self.source.get(start..end).is_none() { return Err(RedactError::InvalidSpan); }
        if self.hits.len() == self.budget.max_detections { return Err(RedactError::DetectionBudget); }
        self.hits.try_reserve(1).map_err(|_| RedactError::AllocationRefused)?;
        self.hits.push((start, end, kind, detector)); Ok(())
    }
    fn emails(&mut self) -> Result<(), RedactError> {
        let bytes = self.source.as_bytes();
        for (at, &byte) in bytes.iter().enumerate() {
            if byte != b'@' { continue; }
            let mut start = at;
            while start > 0 && local(bytes[start - 1]) { start -= 1; }
            let mut end = at + 1;
            while end < bytes.len() && domain_byte(bytes[end]) { end += 1; }
            // Sentence-ending punctuation is outside this detector's span.
            while end > at + 1 && bytes[end - 1] == b'.' { end -= 1; }
            while start < at && bytes[start] == b'\'' { start += 1; }
            if end - start > self.budget.max_candidate_bytes { return Err(RedactError::CandidateBudget); }
            let lhs = &bytes[start..at]; let rhs = &bytes[at + 1..end];
            if !lhs.is_empty() && lhs.len() <= 64 && lhs[0] != b'.' && lhs.last() != Some(&b'.')
                && !lhs.windows(2).any(|w| w == b"..") && dns(rhs, true) {
                self.push(start, end, PiiKind::Email, Detector::EmailAsciiV1)?;
            }
        }
        Ok(())
    }
    fn urls(&mut self) -> Result<(), RedactError> {
        let b = self.source.as_bytes(); let mut i = 0;
        while i < b.len() {
            let prefix = if b[i..].get(..8).is_some_and(|s| s.eq_ignore_ascii_case(b"https://")) { 8 }
                else if b[i..].get(..7).is_some_and(|s| s.eq_ignore_ascii_case(b"http://")) { 7 } else { i += 1; continue; };
            if i > 0 && (b[i-1].is_ascii_alphanumeric() || b[i-1] == b'_') { i += prefix; continue; }
            let start = i; i += prefix;
            while i < b.len() && !b[i].is_ascii_whitespace() && !matches!(b[i], 0..=31 | b'<' | b'>' | b'"' | b'\'') {
                // Unicode whitespace terminates a URL too, without normalizing.
                if b[i] >= 128 && self.source.is_char_boundary(i)
                    && self.source[i..].chars().next().is_some_and(char::is_whitespace) { break; }
                i += 1;
                if i - start > self.budget.max_candidate_bytes { return Err(RedactError::CandidateBudget); }
            }
            let mut end = i;
            while end > start + prefix && matches!(b[end-1], b'.' | b',' | b';' | b'!' | b')' | b']' | b'}') {
                // Preserve a closing IPv6 bracket when it is the authority.
                if b[end-1] == b']' && b[start+prefix] == b'[' { break; }
                end -= 1;
            }
            let tail = &self.source[start + prefix..end];
            let authority = tail.split(['/', '?', '#']).next().unwrap_or("");
            if http_authority(authority) { self.push(start, end, PiiKind::Url, Detector::UrlHttpV1)?; }
        }
        Ok(())
    }
    fn ips(&mut self) -> Result<(), RedactError> {
        let b = self.source.as_bytes(); let mut i = 0;
        while i < b.len() {
            if !ip_byte(b[i]) { i += 1; continue; }
            let start = i;
            while i < b.len() && ip_byte(b[i]) { i += 1; }
            let mut end = i;
            while end > start && b[end-1] == b'.' { end -= 1; }
            if end - start > self.budget.max_candidate_bytes {
                if b[start..end].contains(&b'.') || b[start..end].contains(&b':') { return Err(RedactError::CandidateBudget); }
                continue;
            }
            if start > 0 && (b[start-1].is_ascii_alphanumeric() || b[start-1] == b'_') { continue; }
            if i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { continue; }
            let candidate = &self.source[start..end];
            if IpAddr::from_str(candidate).is_ok() {
                // Includes bracket-delimited IPv6 and IPv4-mapped IPv6.
                self.push(start, end, PiiKind::IpAddress, Detector::IpLiteralV1)?;
            } else if let Some((host, _)) = candidate.split_once(':')
                && SocketAddrV4::from_str(candidate).is_ok()
            {
                // Admit the complete endpoint, then replace only the host.
                // A port and the surrounding log punctuation are not PII
                // under this rule. Parsing the whole token avoids extracting
                // a plausible IPv4 prefix from an invalid endpoint.
                self.push(start, start + host.len(), PiiKind::IpAddress, Detector::IpEndpointV1)?;
            }
        }
        Ok(())
    }
    fn numbers(&mut self, rules: &RuleSet) -> Result<(), RedactError> {
        let b = self.source.as_bytes(); let mut i = 0;
        while i < b.len() {
            if !b[i].is_ascii_digit() && b[i] != b'+' && b[i] != b'(' { i += 1; continue; }
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || matches!(b[i], b'+' | b'(' | b')' | b' ' | b'-')) { i += 1; }
            let mut end = i;
            while end > start && matches!(b[end-1], b' ' | b'-' | b'(' | b'+') { end -= 1; }
            let candidate = &b[start..end];
            if candidate.len() > self.budget.max_candidate_bytes { return Err(RedactError::CandidateBudget); }
            if start > 0 && (b[start-1].is_ascii_alphanumeric() || b[start-1] == b'_') { continue; }
            if end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') { continue; }
            let shape = NumberShape::read(candidate);
            if shape.selected(rules) {
                self.push_number(start, end, shape, rules, false)?;
            } else if candidate.contains(&b' ') {
                // Try only complete partitions. A valid suffix of a malformed
                // number is never enough to authorize a partial match.
                for marked_only in [true, false] {
                    let mut fields = 0;
                    let complete = number_fields(candidate, marked_only).all(|(a, z)| {
                        fields += 1;
                        let field = &candidate[a..z];
                        let shape = NumberShape::read(field);
                        shape.phone || shape.card || iso_date(field)
                    });
                    if complete && fields > 1 {
                        for (a, z) in number_fields(candidate, marked_only) {
                            self.push_number(start + a, start + z, NumberShape::read(&candidate[a..z]), rules, true)?;
                        }
                        break;
                    }
                }
            }
        }
        Ok(())
    }
    fn push_number(&mut self, start: usize, end: usize, shape: NumberShape, rules: &RuleSet,
        separated: bool) -> Result<(), RedactError> {
        if shape.card && rules.enabled.contains(&PiiKind::CreditCard) {
            let detector = if separated { Detector::CardSeparatedLuhnV1 } else { Detector::CardLuhnV1 };
            self.push(start, end, PiiKind::CreditCard, detector)?;
        }
        if shape.phone && rules.enabled.contains(&PiiKind::Phone) {
            let detector = if separated { Detector::PhoneSeparatedAsciiV1 } else { Detector::PhoneAsciiV1 };
            self.push(start, end, PiiKind::Phone, detector)?;
        }
        Ok(())
    }
    fn ibans(&mut self) -> Result<(), RedactError> {
        let bytes = self.source.as_bytes();
        let mut start = 0;
        while start < bytes.len() {
            if bytes[start].is_ascii_alphabetic()
                && (start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_'))
                && let Some(length) = iban::match_len(&bytes[start..])
            {
                self.push(start, start + length, PiiKind::Iban, Detector::IbanMod97V1)?;
                start += length;
            } else { start += 1; }
        }
        Ok(())
    }
    /// SSA's structurally possible area, group and serial ranges. Match only
    /// the conventional hyphenated form, bounded outside ASCII identifiers.
    fn us_ssns(&mut self) -> Result<(), RedactError> {
        let bytes = self.source.as_bytes();
        let attached = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-');
        for (start, candidate) in bytes.windows(11).enumerate() {
            if candidate[3] != b'-' || candidate[6] != b'-' { continue; }
            let end = start + candidate.len();
            if start > 0 && attached(bytes[start - 1]) || bytes.get(end).copied().is_some_and(attached) {
                continue;
            }
            let area = &candidate[..3];
            let group = &candidate[4..6];
            let serial = &candidate[7..];
            if area.iter().chain(group).chain(serial).all(u8::is_ascii_digit)
                && area != b"000" && area != b"666" && area[0] != b'9'
                && group != b"00" && serial != b"0000"
            {
                self.push(start, end, PiiKind::UsSsn, Detector::UsSsnDashedV1)?;
            }
        }
        Ok(())
    }

    fn dates(&mut self) -> Result<(), RedactError> {
        let b = self.source.as_bytes();
        for start in 0..b.len().saturating_sub(9) {
            let end = start + 10;
            if (start == 0 || !b[start-1].is_ascii_alphanumeric())
                && (end == b.len() || !b[end].is_ascii_alphanumeric()) && iso_date(&b[start..end]) {
                self.push(start, end, PiiKind::Date, Detector::DateIsoV1)?;
            }
        }
        Ok(())
    }
    fn finish(mut self) -> Result<Vec<Detection>, RedactError> {
        self.hits.sort_unstable(); self.hits.dedup();
        let mut endpoints = Vec::new();
        endpoints.try_reserve_exact(self.hits.len() * 2).map_err(|_| RedactError::AllocationRefused)?;
        for &(start, end, _, _) in &self.hits { endpoints.push((start, 0)); endpoints.push((end, 0)); }
        endpoints.sort_unstable(); endpoints.dedup();
        let mut next = 0;
        for (scalar, byte) in self.source.char_indices().map(|(b, _)| b).chain(std::iter::once(self.source.len())).enumerate() {
            if next < endpoints.len() && endpoints[next].0 == byte { endpoints[next].1 = scalar; next += 1; }
        }
        if next != endpoints.len() { return Err(RedactError::InvalidSpan); }
        let coordinate = |byte| endpoints.binary_search_by_key(&byte, |&(b, _)| b)
            .map(|i| endpoints[i].1).map_err(|_| RedactError::InvalidSpan);
        let mut detections = Vec::new();
        detections.try_reserve_exact(self.hits.len()).map_err(|_| RedactError::AllocationRefused)?;
        for (start, end, kind, detector) in self.hits {
            detections.push(Detection { kind, detector, span: VerifiedSourceSpan { byte_start: start, byte_end: end,
                scalar_start: coordinate(start)?, scalar_end: coordinate(end)? } });
        }
        Ok(detections)
    }
}
#[derive(Clone, Copy)]
struct NumberShape { phone: bool, card: bool }

impl NumberShape {
    fn read(candidate: &[u8]) -> Self {
        let count = candidate.iter().filter(|b| b.is_ascii_digit()).count();
        if !(7..=19).contains(&count) { return Self { phone: false, card: false }; }
        let card = (13..=19).contains(&count)
            && candidate.iter().all(|b| b.is_ascii_digit() || matches!(b, b' ' | b'-'))
            && luhn(candidate);
        let mut depth = 0_i32;
        let mut phone = count <= 15;
        let mut shaped = candidate.first() == Some(&b'+');
        for (i, &b) in candidate.iter().enumerate() {
            match b {
                b'+' if i != 0 => phone = false,
                b'(' => { depth += 1; phone &= depth == 1; shaped = true; }
                b')' => { depth -= 1; phone &= depth == 0; shaped = true; }
                b' ' | b'-' => shaped = true,
                _ => {}
            }
        }
        phone &= depth == 0 && (shaped || count >= 10) && !iso_date(candidate);
        Self { phone, card }
    }

    fn selected(self, rules: &RuleSet) -> bool {
        (self.phone && rules.enabled.contains(&PiiKind::Phone))
            || (self.card && rules.enabled.contains(&PiiKind::CreditCard))
    }
}

// Explicit dial starts preserve spacing inside each international number.
// The second partition tries independently valid whitespace-delimited fields.
fn number_fields(bytes: &[u8], marked_only: bool) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut cursor = 0;
    std::iter::from_fn(move || {
        let start = cursor;
        if start == bytes.len() { return None; }
        let mut digits = 0_usize;
        while cursor < bytes.len() {
            if bytes[cursor] != b' ' {
                if bytes[cursor].is_ascii_digit() { digits += 1; }
                cursor += 1;
                continue;
            }
            let end = cursor;
            while cursor < bytes.len() && bytes[cursor] == b' ' { cursor += 1; }
            if !marked_only || (digits >= 7 && matches!(bytes.get(cursor), Some(b'+' | b'('))) {
                return Some((start, end));
            }
        }
        Some((start, cursor))
    })
}

fn local(b: u8) -> bool { b.is_ascii_alphanumeric() || b".!#$%&'*+-/=?^_`{|}~".contains(&b) }
fn domain_byte(b: u8) -> bool { b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-') }
fn ip_byte(b: u8) -> bool { b.is_ascii_hexdigit() || matches!(b, b'.' | b':') }
fn dns(bytes: &[u8], require_dot: bool) -> bool {
    if bytes.is_empty() || bytes.len() > 253 || (require_dot && !bytes.contains(&b'.')) { return false; }
    bytes.split(|b| *b == b'.').all(|label| !label.is_empty() && label.len() <= 63
        && label[0].is_ascii_alphanumeric() && label[label.len()-1].is_ascii_alphanumeric()
        && label.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'-'))
}
fn http_authority(authority: &str) -> bool {
    let host_port = authority.rsplit('@').next().unwrap_or("");
    if host_port.starts_with('[') {
        let Some(close) = host_port.find(']') else { return false; };
        return host_port[1..close].parse::<std::net::Ipv6Addr>().is_ok() && port(&host_port[close+1..]);
    }
    let (host, suffix) = host_port.find(':').map_or((host_port, ""), |i| (&host_port[..i], &host_port[i..]));
    dns(host.as_bytes(), false) && port(suffix)
}
fn port(suffix: &str) -> bool {
    suffix.is_empty() || suffix.strip_prefix(':').is_some_and(|p| !p.is_empty()
        && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok())
}
/// ASCII digits and optional spaces/hyphens; a check, not proof of issuance.
pub fn luhn(bytes: &[u8]) -> bool {
    let mut sum = 0_u32; let mut digits = 0;
    for &b in bytes.iter().rev() {
        if matches!(b, b' ' | b'-') { continue; }
        if !b.is_ascii_digit() || digits == 19 { return false; }
        let mut n = u32::from(b - b'0');
        if digits % 2 == 1 { n *= 2; if n > 9 { n -= 9; } }
        sum += n; digits += 1;
    }
    (13..=19).contains(&digits) && sum > 0 && sum % 10 == 0
}
fn iso_date(b: &[u8]) -> bool {
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-'
        || b.iter().enumerate().any(|(i, b)| i != 4 && i != 7 && !b.is_ascii_digit()) { return false; }
    let year = b[..4].iter().fold(0_u32, |n, b| n * 10 + u32::from(b - b'0'));
    let month = (b[5]-b'0') * 10 + b[6]-b'0'; let day = (b[8]-b'0') * 10 + b[9]-b'0';
    let max = match month { 1 | 3 | 5 | 7 | 8 | 10 | 12 => 31, 4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29, 2 => 28, _ => 0 };
    year != 0 && day > 0 && day <= max
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_offsets_are_original_unicode_scalar_coordinates() {
        let source = "é上海 a+b@example.org; +1 (212) 555-0199; https://example.org/a; 2001:db8::1; 4111-1111-1111-1111";
        let hits = detect(source, &RuleSet::default(), RuleBudget::default()).unwrap();
        for kind in [PiiKind::Email, PiiKind::Phone, PiiKind::Url, PiiKind::IpAddress, PiiKind::CreditCard] {
            assert!(hits.iter().any(|hit| hit.kind == kind), "{kind:?}");
        }
        for hit in hits { let s = hit.span;
            assert!(source.get(s.byte_start..s.byte_end).is_some());
            assert_eq!(s.scalar_start, source[..s.byte_start].chars().count());
            assert_eq!(s.scalar_end, source[..s.byte_end].chars().count());
        }
    }
    #[test]
    fn ssn_rule_is_opt_in_and_excludes_impossible_or_attached_forms() {
        let rules = RuleSet { enabled: [PiiKind::UsSsn].into_iter().collect() };
        let source = "上海 (219-09-9999), 000-12-3456 666-12-3456 900-12-3456 123-00-4567 123-45-0000 219099999 id219-09-9999 219-09-9999_x 1-219-09-9999";
        let hits = detect(source, &rules, RuleBudget::default()).unwrap();
        assert_eq!(hits.len(), 1);
        let hit = &hits[0];
        assert_eq!(hit.kind, PiiKind::UsSsn);
        assert_eq!(hit.detector, Detector::UsSsnDashedV1);
        assert_eq!(&source[hit.span.byte_start..hit.span.byte_end], "219-09-9999");
        assert_eq!((hit.span.scalar_start, hit.span.scalar_end), (4, 15));
        assert_eq!(RuleSet::default().profile(), RULE_PROFILE);
        assert_ne!(rules.profile(), RULE_PROFILE);
        assert!(!RuleSet::default().enabled.contains(&PiiKind::UsSsn));
    }

    #[test]
    fn calendar_dates_are_validated_and_opt_in() {
        let source = "2024-02-29 2023-02-29 1900-02-29 2000-02-29";
        assert!(detect(source, &RuleSet::default(), RuleBudget::default()).unwrap().iter().all(|h| h.kind != PiiKind::Date));
        let rules = RuleSet { enabled: [PiiKind::Date].into_iter().collect() };
        let hits = detect(source, &rules, RuleBudget::default()).unwrap();
        assert_eq!(hits.len(), 2);
    }
    #[test]
    fn luhn_and_ip_rejections_are_explicit() {
        assert!(luhn(b"4111 1111 1111 1111")); assert!(!luhn(b"4111 1111 1111 1112")); assert!(!luhn(b"0000000000000000"));
        let rules = RuleSet { enabled: [PiiKind::IpAddress].into_iter().collect() };
        let hits = detect("127.0.0.1 999.0.0.1 [2001:db8::1] prefix127.0.0.1", &rules, RuleBudget::default()).unwrap();
        assert_eq!(hits.len(), 2);
    }
    #[test]
    fn no_partial_result_when_any_limit_exhausts() {
        let r = RuleSet::default(); let b = RuleBudget::default();
        assert_eq!(detect("a@b.org c@d.org", &r, RuleBudget { max_detections: 1, ..b }), Err(RedactError::DetectionBudget));
        assert_eq!(detect("hello", &r, RuleBudget { max_input_bytes: 4, ..b }), Err(RedactError::InputBudget));
        assert_eq!(detect("hello", &r, RuleBudget { max_work: 0, ..b }), Err(RedactError::WorkBudget));
        assert_eq!(detect(&format!("https://example.org/{}", "a".repeat(80)), &r,
            RuleBudget { max_candidate_bytes: 64, ..b }), Err(RedactError::CandidateBudget));
    }
    #[test]
    fn urls_include_private_paths_queries_and_credentials() {
        let s = "See HTTPS://u:p@example.org/private?q=secret. [https://[::1]:443/path]";
        let r = RuleSet { enabled: [PiiKind::Url].into_iter().collect() };
        let hits = detect(s, &r, RuleBudget::default()).unwrap();
        assert_eq!(&s[hits[0].span.byte_start..hits[0].span.byte_end], "HTTPS://u:p@example.org/private?q=secret");
        assert_eq!(hits.len(), 2);
    }
    #[test]
    fn unsupported_rule_types_refuse_instead_of_pretending_model_coverage() {
        assert_eq!(detect("Alice", &RuleSet { enabled: [PiiKind::Person].into_iter().collect() }, RuleBudget::default()), Err(RedactError::InvalidOptions));
    }
}
