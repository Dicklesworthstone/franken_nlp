//! Strict finite populations shared by explicit aggregate cohort commands.
use super::*;
use std::io::BufRead;
use serde::de::DeserializeOwned;
use crate::batch::BatchDocument;

#[derive(Clone, Copy)]
pub(super) struct Bounds {
    pub max_documents: usize,
    pub max_line_bytes: usize,
    pub max_total_input_bytes: u64,
    pub max_source_bytes: usize,
}

/// Read every original record before execution. EOF seals the population;
/// malformed records, duplicate IDs and streaming controls refuse it as a whole.
pub(super) fn read<A: DeserializeOwned>(bounds: Bounds, input: &mut impl BufRead,
    check: &impl Fn() -> Result<(), CandidateError>) -> Result<(Vec<BatchDocument<A>>, u64), CandidateError> {
    let mut records: Vec<BatchDocument<A>> = Vec::new();
    records.try_reserve_exact(bounds.max_documents).map_err(|_| CandidateError::Memory)?;
    let mut total = 0_u64;
    loop {
        check()?;
        let next = text_batch::read_line(input, bounds.max_line_bytes, &mut total, bounds.max_total_input_bytes);
        check()?;
        let Some(line) = next? else { break; };
        if line.trim().is_empty() { continue; }
        if records.len() == bounds.max_documents { return Err(CandidateError::Input); }
        let parsed = parse_record(&line, bounds.max_line_bytes, bounds.max_source_bytes);
        check()?;
        let record: BatchDocument<A> = parsed?;
        if records.iter().any(|prior| prior.id == record.id) { return Err(CandidateError::Input); }
        records.push(record);
    }
    if records.is_empty() { return Err(CandidateError::Input); }
    Ok((records, total))
}

fn parse_record<A: DeserializeOwned>(line: &str, wire_cap: usize, source_cap: usize)
    -> Result<BatchDocument<A>, CandidateError> {
    if line.len() > wire_cap { return Err(CandidateError::Input); }
    let value = canonjson::parse_str_with_limits(line, canonjson::ParseLimits {
        max_depth: 16, max_string_bytes: wire_cap,
    }).map_err(|_| CandidateError::Input)?;
    let record: BatchDocument<A> = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
    if record.id.is_empty() || record.id.len() > 128 || record.id.chars().any(char::is_control)
        || record.text.len() > source_cap { return Err(CandidateError::Input); }
    Ok(record)
}
