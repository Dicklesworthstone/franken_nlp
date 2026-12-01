//! Model-free, bounded NDJSON text processing over the existing batch protocol.
//!
//! One input record is completed and flushed before the next is admitted. This
//! is not model inference, a parallel scheduler, a durable job, or an extension
//! of `robot schema`. Text and coordinate semantics are the ordinary textutil
//! semantics, including exact original-source coordinates and no Unicode repair.

use std::{io::{BufRead, Write}, path::PathBuf, process::ExitCode};

use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

use crate::{
    batch::{self, BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchLimits,
        BatchProcessor, BatchWork},
    error::ErrorCode,
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
    textutil::{self, NormalizeOptions, SplitOptions, TextBudget, TextError},
};

use crate::tasks::redact::{RedactionRequest, actions::RedactionAction, detectors::RuleSet,
    pseudonym::{PseudonymKey, Pseudonyms}};

pub mod redact;
pub mod tokens;

const MAX_BYTES: usize = 64 * 1024 * 1024;
const TASK_ARGUMENT_BYTES: usize = 64 * 1024;
// Room for caller-id escaping, delivery coordinates, work and protocol fields.
const ENVELOPE_RESERVE: usize = 2048;

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum TextBatchTask { Normalize, Split, RedactRules, PseudonymizeRules, Tokens }

fn default_chunk_bytes() -> usize { 4096 }

/// A complete per-item override, not a merge with the command defaults. The
/// discriminant must match the selected task. Unknown fields are refused.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TextBatchOptions {
    Normalize {
        #[serde(default)] trim_ascii_horizontal: bool,
        #[serde(default)] collapse_ascii_horizontal: bool,
    },
    Split {
        #[serde(default = "default_chunk_bytes")] max_chunk_bytes: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")] max_chunk_tokens: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")] input_encoding: Option<tokens::SplitInputEncoding>,
    },
    RedactRules {
        #[serde(default)] options: redact::RulesOnlyOptions,
    },
    PseudonymizeRules {
        #[serde(default)] rules: RuleSet,
        #[serde(default)] include_map: bool,
    },
    Tokens {
        #[serde(default)] options: tokens::TokenBatchOptions,
    },
}
impl TextBatchOptions {
    pub fn for_task(task: TextBatchTask) -> Self {
        match task {
            TextBatchTask::Normalize => Self::Normalize {
                trim_ascii_horizontal: false, collapse_ascii_horizontal: false,
            },
            TextBatchTask::Split => Self::Split { max_chunk_bytes: default_chunk_bytes(), max_chunk_tokens: None, input_encoding: None },
            TextBatchTask::RedactRules => Self::RedactRules { options: Default::default() },
            TextBatchTask::PseudonymizeRules => Self::PseudonymizeRules { rules: RuleSet::default(), include_map: false },
            TextBatchTask::Tokens => Self::Tokens { options: Default::default() },
        }
    }
    pub fn task(&self) -> TextBatchTask {
        match self { Self::Normalize { .. } => TextBatchTask::Normalize,
            Self::Split { .. } => TextBatchTask::Split, Self::RedactRules { .. } => TextBatchTask::RedactRules,
            Self::PseudonymizeRules { .. } => TextBatchTask::PseudonymizeRules,
            Self::Tokens { .. } => TextBatchTask::Tokens }
    }
    fn validate(&self) -> Result<(), BatchFault> {
        if let Self::Split { max_chunk_bytes, max_chunk_tokens, input_encoding } = self {
            if let Some(encoding) = input_encoding {
                if max_chunk_tokens.is_none() { return Err(BatchCode::Planning.into()); }
                encoding.policy().map_err(|_| BatchCode::Planning)?;
            }
            if !(4..=MAX_BYTES).contains(max_chunk_bytes) || *max_chunk_tokens == Some(0) { return Err(BatchCode::Planning.into()); }
        }
        if let Self::RedactRules { options } = self { options.validate()?; }
        if let Self::PseudonymizeRules { rules, .. } = self { redact::validate_rules(rules)?; }
        Ok(())
    }
}

/// Request-owned prepared content is intentionally neither Debug nor serde.
pub struct PreparedText { text: String, options: TextBatchOptions }

#[derive(Serialize)]
pub struct TextBatchOutput {
    pub schema_version: u32,
    pub task: &'static str,
    /// The same versioned data as the corresponding single-document utility.
    /// Normalization retains coordinate edits; splitting retains every byte.
    pub result: serde_json::Value,
}

pub struct TextBatchProcessor {
    defaults: TextBatchOptions, budget: TextBudget, redaction: redact::RedactionState,
    tokens: tokens::TokenState,
    pseudonyms: Option<Pseudonyms<'static>>,
}
impl TextBatchProcessor {
    pub fn new(defaults: TextBatchOptions, budget: TextBudget) -> Result<Self, BatchFault> {
        Self::new_with_redaction_limits(defaults, budget, redact::RedactionBatchLimits::default())
    }
    pub fn new_with_redaction_limits(defaults: TextBatchOptions, budget: TextBudget,
        limits: redact::RedactionBatchLimits) -> Result<Self, BatchFault> {
        Self::with_context(defaults, budget, limits, None)
    }
    /// Bind every document to one full-length HMAC domain before the stream starts.
    pub fn new_pseudonymizing(defaults: TextBatchOptions, budget: TextBudget, limits: redact::RedactionBatchLimits,
        key: PseudonymKey, namespace: String, expected_key_commitment: Option<&str>) -> Result<Self, BatchFault> {
        let context = Pseudonyms::owned_full256(key, namespace, expected_key_commitment)
            .map_err(|_| BatchCode::Planning)?;
        Self::with_context(defaults, budget, limits, Some(context))
    }
    fn with_context(defaults: TextBatchOptions, budget: TextBudget, limits: redact::RedactionBatchLimits,
        pseudonyms: Option<Pseudonyms<'static>>) -> Result<Self, BatchFault> {
        defaults.validate()?;
        budget.validate().map_err(|_| BatchCode::InvalidLimits)?;
        if let TextBatchOptions::Tokens { options } = &defaults {
            options.encoding.compact_limits(budget)?;
        }
        let task = defaults.task();
        if (task == TextBatchTask::PseudonymizeRules) != pseudonyms.is_some()
            || (matches!(task, TextBatchTask::RedactRules | TextBatchTask::PseudonymizeRules) && budget.max_items == 0) {
            return Err(BatchCode::InvalidLimits.into());
        }
        Ok(Self { defaults, budget, redaction: redact::RedactionState::new(limits)?, tokens: Default::default(), pseudonyms })
    }
    pub fn rule_work_remaining(&self) -> u64 { self.redaction.remaining() }
}
impl BatchProcessor for TextBatchProcessor {
    type Args = TextBatchOptions;
    type Prepared = PreparedText;
    type Output = TextBatchOutput;

    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        let options = document.task_args.unwrap_or_else(|| self.defaults.clone());
        options.validate().map_err(|fault| BatchItemFailure { fault, stop: false })?;
        if options.task() != self.defaults.task() { return Err(BatchItemFailure::reject(BatchCode::Planning)); }
        if document.text.len() > self.budget.max_input_bytes {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        if let TextBatchOptions::Tokens { options } = &options { options.admit(&document.text, self.budget)?; }
        Ok(PreparedText { text: document.text, options })
    }
    fn planned_work(&self, _: &Self::Prepared) -> BatchWork { BatchWork::default() }
    fn execute<C: DecodeStepControl>(&mut self, prepared: Self::Prepared, control: &mut C)
        -> Result<Self::Output, BatchItemFailure> {
        checkpoint(control)?;
        if prepared.options.task() != self.defaults.task() {
            return Err(BatchItemFailure::reject(BatchCode::Planning));
        }
        let output = match prepared.options {
            TextBatchOptions::Normalize { trim_ascii_horizontal, collapse_ascii_horizontal } => {
                let value = textutil::normalize(&prepared.text,
                    NormalizeOptions { trim_ascii_horizontal, collapse_ascii_horizontal }, self.budget).map_err(text_failure)?;
                owned_result("normalize", &value, self.budget.max_output_bytes)?
            }
            TextBatchOptions::Split { max_chunk_bytes, max_chunk_tokens, input_encoding } => {
                let geometry = SplitOptions { max_chunk_bytes };
                let value = match (max_chunk_tokens, input_encoding) {
                    (Some(limit), Some(encoding)) => self.tokens.split_native(&prepared.text, geometry, limit,
                        self.budget, encoding, control)?,
                    (Some(limit), None) => textutil::split_by_tokens_cached(&prepared.text, geometry, limit,
                        self.budget, self.tokens.pinned()?, || control.checkpoint(0)).map_err(text_failure)?,
                    (None, None) => textutil::split(&prepared.text, geometry, self.budget).map_err(text_failure)?,
                    (None, Some(_)) => return Err(BatchItemFailure::reject(BatchCode::Planning)),
                };
                owned_result("split", &value, self.budget.max_output_bytes)?
            }
            TextBatchOptions::RedactRules { options } => {
                let value = self.redaction.execute(&prepared.text, options.request(), None, self.budget, control)?;
                owned_result("redact_rules", &value, self.budget.max_output_bytes)?
            }
            TextBatchOptions::PseudonymizeRules { rules, include_map } => {
                let context = self.pseudonyms.as_ref().ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
                let mut request = RedactionRequest::default();
                request.rules = rules;
                request.actions.default_action = RedactionAction::Pseudonymize;
                request.actions.include_map = include_map;
                let value = self.redaction.execute(&prepared.text, request, Some(context), self.budget, control)?;
                owned_result("pseudonymize_rules", &value, self.budget.max_output_bytes)?
            }
            TextBatchOptions::Tokens { options } => {
                let value = self.tokens.execute(&prepared.text, options, self.budget, control)?;
                owned_result("tokens", &value, self.budget.max_output_bytes)?
            }
        };
        checkpoint(control)?;
        Ok(output)
    }
}

fn checkpoint<C: DecodeStepControl>(control: &mut C) -> Result<(), BatchItemFailure> {
    match control.checkpoint(0) {
        Some(cause) => Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))),
        None => Ok(()),
    }
}
fn text_failure(error: TextError) -> BatchItemFailure {
    let code = match error {
        TextError::Cancelled(cause) => return BatchItemFailure::fatal(BatchFault::cancelled(cause)),
        TextError::TokenBudget | TextError::TokenizerWorkBudget => BatchCode::Admission,
        TextError::Tokenization => return BatchItemFailure::fatal(BatchCode::InvalidExecution),
        TextError::InvalidOptions => BatchCode::Planning,
        TextError::InputBudget => BatchCode::DocumentLimit,
        TextError::OutputBudget | TextError::ItemBudget => BatchCode::OutputLineLimit,
        TextError::AllocationRefused => BatchCode::Allocation,
        TextError::InputRead => BatchCode::InputIo,
        TextError::InvalidUtf8 => BatchCode::InvalidUtf8,
        TextError::Serialization => BatchCode::Serialization,
    };
    BatchItemFailure::reject(code)
}
fn owned_result(task: &'static str, value: &impl Serialize, cap: usize) -> Result<TextBatchOutput, BatchItemFailure> {
    // Reject an oversized complete envelope before cloning task results into
    // serde_json::Value. The final batch sink still checks canonical bytes.
    #[derive(Serialize)]
    struct BorrowedOutput<'a, T: Serialize> { schema_version: u32, task: &'static str, result: &'a T }
    let borrowed = BorrowedOutput { schema_version: 1, task, result: value };
    textutil::bounded_json_len(&borrowed, cap).map_err(text_failure)?;
    let result = serde_json::to_value(value).map_err(|_| BatchItemFailure::reject(BatchCode::Serialization))?;
    Ok(TextBatchOutput { schema_version: 1, task, result })
}

#[derive(Args)]
pub(crate) struct BatchCommand {
    /// Currently available model-free tasks; unavailable model tasks are refused.
    #[arg(long, value_enum)] task: TextBatchTask,
    /// Bounded JSON defaults, including the task's kind. Never executable code.
    #[arg(long)] task_args: Option<PathBuf>,
    #[arg(long, default_value_t = 1024 * 1024)] max_line_bytes: usize,
    #[arg(long, default_value_t = 512 * 1024)] max_document_bytes: usize,
    #[arg(long, default_value_t = 1024 * 1024 * 1024)] max_input_bytes: u64,
    #[arg(long, default_value_t = 100_000)] max_requests: u64,
    #[arg(long, default_value_t = 4 * 1024 * 1024)] max_output_line_bytes: usize,
    #[arg(long, default_value_t = 1024 * 1024 * 1024)] max_output_bytes: u64,
    /// Private binary key file for --task pseudonymize-rules. Stdin contains documents.
    #[arg(long)] key_file: Option<PathBuf>,
    /// Public rotation identifier for the pseudonym key.
    #[arg(long)] key_id: Option<String>,
    /// Domain shared by all pseudonyms in this run.
    #[arg(long)] namespace: Option<String>,
    /// Optional saved HMAC key commitment, checked before consuming any record.
    #[arg(long)] expected_key_commitment: Option<String>,
    /// Maximum distinct caller IDs between flush controls.
    #[arg(long, default_value_t = 4096)] max_epoch_ids: usize,
    /// Maximum retained caller-ID bytes between flush controls.
    #[arg(long, default_value_t = 256 * 1024)] max_epoch_id_bytes: usize,
    /// Maximum tokens, normalization edits, split chunks or redaction detections per document.
    #[arg(long, default_value_t = 16_384)] max_items: usize,
    /// Rules-only detection ceiling per document and per residual scan.
    #[arg(long, default_value_t = 4096)] max_detections: usize,
    /// Rules-only conservative work ceiling for each of the two scans.
    #[arg(long, default_value_t = 128 * 1024 * 1024)] max_rule_work: u64,
    /// Whole-run rule-work allowance; failures spend it and flush never resets it.
    #[arg(long, default_value_t = 1_u64 << 40)] max_total_rule_work: u64,
}

pub(crate) fn definition() -> clap::Command {
    BatchCommand::augment_args(clap::Command::new("batch"))
        .about("Process bounded NDJSON documents with model-free tasks")
        .after_help("Input: {\"id\":\"doc-1\",\"text\":\"original UTF-8\",\"task_args\":null}. Optional task_args is a complete override with kind=normalize, split, tokens, redact_rules or pseudonymize_rules. For split, max_chunk_tokens adds an exact per-chunk pinned BPE cap excluding BOS/EOS alongside max_chunk_bytes. Set split input_encoding={kind:byte_fallback} or {kind:safe_bpe_v1} to count native document tokens. Safe-BPE work limits cover every sizing probe in the record. --task tokens uses exact pinned L0 BPE with BOS and without EOS by default; BPE documents over 65536 bytes are refused, never truncated or silently encoded differently. task_args.options may set include_ids=true and encoding={kind:pinned_bpe,add_bos:false,add_eos:true} or encoding={kind:byte_fallback}. Use encoding={kind:safe_bpe_v1} for native untrusted segment IDs with bounded pair work and exact byte decoding. Byte fallback omits special insertion and verifies exact byte decode. Token IDs are sensitive result content. This is tokenizer inspection, not untrusted prompt construction. --task redact-rules uses only the declared rules, not person/org/location NER; verification always reruns that rule set before publication. task_args.options may set action=mask|placeholder, rules={enabled:[email,phone,url,ip_address,credit_card,date]}, and include_map=true. Default rules omit dates. A clean declared scan is not a guarantee of no PII; Unicode obfuscations may be missed. Use --task pseudonymize-rules with --key-file, --key-id and --namespace for stable 256-bit pseudonyms across all records and flush controls. Per-document pseudonymize_rules arguments accept rules and include_map. Key bytes come only from the private file. {\"flush\":true} acknowledges the epoch and permits ID reuse. Output uses fnlp-item-local-batch-v1, not robot schema. One document is live; each event is flushed before further input. Empty LF/CRLF records are ignored; malformed records get typed errors and processing continues. Any rejected document makes the process exit nonzero, even when run_complete is emitted. No weights, network, background pool, file output or implicit persistence. A complete run requires its terminal event; a terminated process may have delivered only a prefix.")
}
impl BatchCommand {
    fn configure(&self) -> Result<(TextBatchProcessor, BatchLimits), ErrorCode> {
        if self.max_line_bytes > MAX_BYTES || self.max_output_line_bytes > MAX_BYTES
            || self.max_output_line_bytes < 2 * ENVELOPE_RESERVE || self.max_epoch_ids > 1_000_000
            || self.max_epoch_id_bytes > MAX_BYTES { return Err(ErrorCode::Usage); }
        let limits = BatchLimits {
            max_line_bytes: self.max_line_bytes, max_document_bytes: self.max_document_bytes,
            max_input_bytes: self.max_input_bytes, max_requests: self.max_requests,
            max_output_line_bytes: self.max_output_line_bytes, max_output_bytes: self.max_output_bytes,
            max_epoch_ids: self.max_epoch_ids, max_epoch_id_bytes: self.max_epoch_id_bytes,
            // Non-model processors never claim or consume native forward work.
            max_work: BatchWork::default(), ..BatchLimits::default()
        };
        limits.validate().map_err(|_| BatchCode::InvalidLimits).map_err(|_| ErrorCode::Usage)?;
        let key_file = match (&self.key_file, &self.key_id, &self.namespace) {
            (Some(path), Some(_), Some(_)) if self.task == TextBatchTask::PseudonymizeRules && path.as_os_str() != "-" => {
                let file = crate::local_io::open_key(path).map_err(|_| ErrorCode::AdmissionOrResourceLimit)?;
                if crate::local_io::stdin_aliases(&file).map_err(|_| ErrorCode::InputDecodeOrParse)? {
                    return Err(ErrorCode::Usage);
                }
                Some(file)
            }
            (None, None, None) if self.task != TextBatchTask::PseudonymizeRules && self.expected_key_commitment.is_none() => None,
            _ => return Err(ErrorCode::Usage),
        };
        let defaults = match &self.task_args {
            None => TextBatchOptions::for_task(self.task),
            Some(path) => {
                if path.as_os_str() == "-" { return Err(ErrorCode::Usage); }
                let mut file = crate::local_io::open_document(path).map_err(|_| ErrorCode::InputDecodeOrParse)?;
                if let Some(key) = &key_file {
                    if crate::local_io::same_file(key, &file).map_err(|_| ErrorCode::InputDecodeOrParse)? { return Err(ErrorCode::Usage); }
                }
                let json = textutil::read_utf8(&mut file, TASK_ARGUMENT_BYTES).map_err(|_| ErrorCode::InputDecodeOrParse)?;
                // Reject duplicate keys before serde could keep the last value.
                crate::validation::parse_json_with_limits(&json, crate::validation::JsonLimits {
                    max_input_bytes: TASK_ARGUMENT_BYTES, max_string_lexeme_bytes: TASK_ARGUMENT_BYTES,
                    max_depth: 8, max_container_entries: 16, ..Default::default()
                }).map_err(|_| ErrorCode::InputDecodeOrParse)?;
                serde_json::from_str(&json).map_err(|_| ErrorCode::InputDecodeOrParse)?
            }
        };
        if defaults.task() != self.task { return Err(ErrorCode::Usage); }
        let budget = TextBudget { max_input_bytes: self.max_document_bytes,
            max_output_bytes: self.max_output_line_bytes - ENVELOPE_RESERVE, max_items: self.max_items };
        let rule_limits = redact::RedactionBatchLimits { max_detections: self.max_detections,
            max_rule_work_per_scan: self.max_rule_work, max_total_rule_work: self.max_total_rule_work };
        let processor = match key_file {
            Some(mut file) => {
                let key = PseudonymKey::from_reader(&mut file, self.key_id.as_deref().ok_or(ErrorCode::Usage)?)
                    .map_err(|_| ErrorCode::Usage)?;
                if let Some(pin) = self.expected_key_commitment.as_deref() {
                    key.require_commitment(pin).map_err(|_| ErrorCode::StructuredTaskNoResult)?;
                }
                let namespace = self.namespace.clone().ok_or(ErrorCode::Usage)?;
                TextBatchProcessor::new_pseudonymizing(defaults, budget, rule_limits, key, namespace, None)
            }
            None => TextBatchProcessor::new_with_redaction_limits(defaults, budget, rule_limits),
        }.map_err(|_| ErrorCode::Usage)?;
        Ok((processor, limits))
    }
    pub(crate) fn run(self, input: &mut impl BufRead, output: &mut impl Write, error: &mut impl Write) -> ExitCode {
        let (mut processor, limits) = match self.configure() {
            Ok(value) => value,
            Err(code) => {
                let _ = writeln!(error, "fnlp: invalid or unreadable batch configuration").and_then(|()| error.flush());
                return code.as_process_exit();
            }
        };
        match batch::run_ndjson(input, output, &mut processor, limits, &mut CliControl) {
            Ok(summary) if summary.failed == 0 => ExitCode::SUCCESS,
            Ok(_) => ErrorCode::InputDecodeOrParse.as_process_exit(),
            Err(failure) => {
                // The runner owns structured errors, terminal reserve and output
                // poisoning. Never append a second stdout event after I/O fails.
                let _ = writeln!(error, "fnlp: batch did not complete").and_then(|()| error.flush());
                match failure.fault.code {
                    BatchCode::InputIo | BatchCode::InvalidUtf8 | BatchCode::InvalidJson | BatchCode::InvalidEnvelope =>
                        ErrorCode::InputDecodeOrParse.as_process_exit(),
                    BatchCode::OutputIo | BatchCode::Serialization => ErrorCode::Generic.as_process_exit(),
                    _ => ErrorCode::AdmissionOrResourceLimit.as_process_exit(),
                }
            }
        }
    }
}
struct CliControl;
impl DecodeStepControl for CliControl {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::FromArgMatches;
    use serde_json::{Value, json};
    fn command(args: &[&str]) -> BatchCommand {
        BatchCommand::from_arg_matches(&definition().try_get_matches_from(args).unwrap()).unwrap()
    }
    fn run(args: &[&str], source: &[u8]) -> (ExitCode, Vec<Value>, Vec<u8>) {
        let (mut output, mut error) = (Vec::new(), Vec::new());
        let code = command(args).run(&mut &*source, &mut output, &mut error);
        let rows = output.split(|b| *b == b'\n').filter(|s| !s.is_empty())
            .map(|s| serde_json::from_slice(s).unwrap()).collect();
        (code, rows, error)
    }
    fn documents(rows: &[Value]) -> Vec<&Value> { rows.iter().filter_map(|row| row.get("result")).collect() }
    #[test]
    fn normalize_stream_preserves_edits_and_reports_zero_model_work() {
        let input = b"{\"id\":\"a\",\"text\":\"x\\r\\ny\"}\n{\"id\":\"b\",\"text\":\"z\"}";
        let (code, rows, errors) = run(&["batch", "--task", "normalize"], input);
        assert_eq!(code, ExitCode::SUCCESS); assert!(errors.is_empty());
        let outputs = documents(&rows); assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0]["result"]["text"], "x\ny");
        assert_eq!(outputs[0]["result"]["edits"].as_array().unwrap().len(), 1);
        let last = rows.last().unwrap(); assert_eq!(last["event"], "run_complete");
        assert_eq!(last["summary"]["succeeded"], 2);
        assert_eq!(last["summary"]["reserved_work"], json!({"forward_positions":0,"projected_logits":0}));
        assert!(rows.iter().all(|r| r["protocol"] == batch::BATCH_PROTOCOL));
    }
    #[test]
    fn token_limited_split_uses_item_limits_and_recovers_after_an_indivisible_scalar() {
        let args = json!({"kind":"split","max_chunk_bytes":8,"max_chunk_tokens":1});
        let bad = json!({"id":"bad","text":"\u{10ffff}","task_args":args});
        let good = json!({"id":"good","text":"abc","task_args":args});
        let plain = json!({"id":"plain","text":"abc"});
        let input = format!("{bad}\n{good}\n{plain}\n");
        let (code, rows, _) = run(&["batch", "--task", "split"], input.as_bytes());
        assert_ne!(code, ExitCode::SUCCESS);
        let values: Vec<_> = rows.iter().filter_map(|row| row.get("result"))
            .filter_map(|result| result.get("result")).collect();
        assert_eq!(values.len(), 2);
        assert_eq!(values[0]["profile"], textutil::TOKEN_SPLIT_PROFILE);
        assert!(values[0]["chunks"].as_array().unwrap().iter().all(|chunk| chunk["tokens"] == 1));
        assert_eq!(values[1]["profile"], textutil::SPLIT_PROFILE);
        assert!(values[1]["chunks"][0].get("tokens").is_none());
    }
    #[test]
    fn native_split_refuses_invalid_or_exhausted_work_and_continues_with_original_defaults() {
        let rows = [
            json!({"id":"no-cap","text":"text","task_args":{"kind":"split","input_encoding":{"kind":"byte_fallback"}}}),
            json!({"id":"exhausted","text":"abcdefghijklmnopqrstuvwxyz","task_args":{"kind":"split","max_chunk_tokens":16,
                "input_encoding":{"kind":"safe_bpe_v1","max_pair_checks":1}}}),
            json!({"id":"valid","text":"李李","task_args":{"kind":"split","max_chunk_tokens":3,"input_encoding":{"kind":"byte_fallback"}}}),
            json!({"id":"plain","text":"abc"}),
        ];
        let input = rows.iter().map(Value::to_string).collect::<Vec<_>>().join("\n");
        let (code, frames, _) = run(&["batch", "--task", "split"], input.as_bytes());
        assert_ne!(code, ExitCode::SUCCESS);
        let outputs = documents(&frames);
        assert_eq!(outputs.len(), 2);
        let chunks = outputs[0]["result"]["chunks"].as_array().unwrap();
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|chunk| chunk["text"] == "李" && chunk["tokens"] == 3));
        assert_eq!(outputs[1]["result"]["profile"], textutil::SPLIT_PROFILE);
        assert_eq!(frames.last().unwrap()["event"], "run_complete");
    }

    #[test]
    fn split_stream_roundtrips_unicode_crlf_and_original_coordinates() {
        let text = "é AB\r\n😀 e\u{301}\t尾";
        let input = json!({"id":"s","text":text,"task_args":{"kind":"split","max_chunk_bytes":5}}).to_string();
        let (code, rows, _) = run(&["batch", "--task", "split"], input.as_bytes());
        assert_eq!(code, ExitCode::SUCCESS);
        let result = documents(&rows); let chunks = result[0]["result"]["chunks"].as_array().unwrap();
        let recovered: String = chunks.iter().map(|c| c["text"].as_str().unwrap()).collect();
        assert_eq!(recovered, text);
        for chunk in chunks {
            let start = chunk["span"]["byte_start"].as_u64().unwrap() as usize;
            let end = chunk["span"]["byte_end"].as_u64().unwrap() as usize;
            assert_eq!(&text[start..end], chunk["text"].as_str().unwrap());
            assert_eq!(text[..start].chars().count(), chunk["span"]["scalar_start"].as_u64().unwrap() as usize);
            assert!(end - start <= 5);
        }
    }
    #[test]
    fn per_item_override_is_complete_and_does_not_mutate_later_defaults() {
        let input = concat!("{\"id\":\"a\",\"text\":\"  x  \",\"task_args\":{\"kind\":\"normalize\",\"trim_ascii_horizontal\":true}}\n",
            "{\"id\":\"b\",\"text\":\"  x  \"}\n");
        let (code, rows, _) = run(&["batch", "--task", "normalize"], input.as_bytes());
        assert_eq!(code, ExitCode::SUCCESS); let output = documents(&rows);
        assert_eq!(output[0]["result"]["text"], "x"); assert_eq!(output[1]["result"]["text"], "  x  ");
    }
    #[test]
    fn malformed_duplicate_and_wrong_task_records_do_not_hide_later_success() {
        let input = concat!("not json\n", "{\"id\":\"x\",\"text\":\"a\"}\n",
            "{\"id\":\"x\",\"text\":\"b\"}\n", "{\"id\":\"y\",\"text\":\"a\",\"task_args\":{\"kind\":\"split\"}}\n",
            "{\"id\":\"z\",\"text\":\"ok\"}\n");
        let (code, rows, _) = run(&["batch", "--task", "normalize"], input.as_bytes());
        assert_ne!(code, ExitCode::SUCCESS); assert_eq!(documents(&rows).len(), 2);
        assert_eq!(rows.last().unwrap()["summary"]["failed"], 3);
        assert_eq!(rows.last().unwrap()["event"], "run_complete");
    }
    #[test]
    fn explicit_flush_permits_id_reuse_but_never_reuses_delivery_sequence() {
        let input = b"{\"id\":\"x\",\"text\":\"a\"}\n{\"flush\":true}\n{\"id\":\"x\",\"text\":\"b\"}\n";
        let (code, rows, _) = run(&["batch", "--task", "normalize"], input);
        assert_eq!(code, ExitCode::SUCCESS);
        let results: Vec<_> = rows.iter().filter(|r| r.get("result").is_some()).collect();
        assert_eq!(results.len(), 2); assert_ne!(results[0]["epoch"], results[1]["epoch"]);
        assert_ne!(results[0]["request_seq"], results[1]["request_seq"]);
    }
    #[test]
    fn private_malformed_content_never_appears_in_error_records() {
        let secret = "PRIVATE_DOCUMENT_MARKER_2949";
        let (code, rows, errors) = run(&["batch", "--task", "normalize"], secret.as_bytes());
        assert_ne!(code, ExitCode::SUCCESS);
        assert!(!serde_json::to_string(&rows).unwrap().contains(secret));
        assert!(!String::from_utf8(errors).unwrap().contains(secret));
    }
    #[test]
    fn invalid_options_are_rejected_before_reading_input() {
        struct NoRead;
        impl std::io::Read for NoRead { fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> { panic!("input consumed") } }
        impl BufRead for NoRead {
            fn fill_buf(&mut self) -> std::io::Result<&[u8]> { panic!("input consumed") }
            fn consume(&mut self, _: usize) { panic!("input consumed") }
        }
        let mut out = Vec::new(); let mut err = Vec::new();
        let code = command(&["batch", "--task", "split", "--max-output-line-bytes", "1"])
            .run(&mut NoRead, &mut out, &mut err);
        assert_ne!(code, ExitCode::SUCCESS); assert!(out.is_empty());
        assert!(definition().try_get_matches_from(["batch", "--task", "generate"]).is_err());
    }
    #[test]
    fn cancelled_library_execution_is_fatal_and_never_returns_transformed_text() {
        struct Cancel;
        impl DecodeStepControl for Cancel {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(DecodeCancellationKind::Deadline) }
        }
        let mut processor = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Normalize), TextBudget::default()).unwrap();
        let prepared = processor.prepare(BatchDocument { id: "x".to_owned(), text: "private".to_owned(), task_args: None }).unwrap();
        let failure = match processor.execute(prepared, &mut Cancel) { Err(failure) => failure, Ok(_) => panic!("cancelled output") };
        assert!(failure.stop); assert_eq!(failure.fault.code, BatchCode::Cancelled);
    }
    #[test]
    fn malformed_task_arguments_reject_unknown_fields_and_duplicate_keys() {
        for args in [r#"{"kind":"normalize","shell":"anything"}"#, r#"{"kind":"normalize","kind":"split"}"#] {
            let input = format!("{{\"id\":\"x\",\"text\":\"a\",\"task_args\":{args}}}\n");
            let (code, rows, _) = run(&["batch", "--task", "normalize"], input.as_bytes());
            assert_ne!(code, ExitCode::SUCCESS); assert!(documents(&rows).is_empty());
        }
    }
    #[test]
    fn output_failure_stops_before_another_document_is_admitted() {
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> { Err(std::io::Error::other("private adapter error")) }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let mut input = std::io::Cursor::new(b"{\"id\":\"x\",\"text\":\"a\"}\n");
        let mut err = Vec::new();
        let code = command(&["batch", "--task", "normalize"]).run(&mut input, &mut FailingWriter, &mut err);
        assert_ne!(code, ExitCode::SUCCESS); assert_eq!(input.position(), 0);
        assert!(!String::from_utf8(err).unwrap().contains("private adapter error"));
    }
    #[test]
    fn empty_stream_completes_and_blank_lines_do_not_become_requests() {
        for input in [b"".as_slice(), b"\n\r\n".as_slice()] {
            let (code, rows, _) = run(&["batch", "--task", "normalize"], input);
            assert_eq!(code, ExitCode::SUCCESS); assert_eq!(rows.last().unwrap()["summary"]["requests"], 0);
        }
    }
}

#[cfg(test)]
mod redaction_dispatch_tests {
    use super::*;
    use clap::FromArgMatches;
    #[test]
    fn command_executes_verified_redaction_without_a_model_or_key() {
        let matches = definition().try_get_matches_from(["batch", "--task", "redact-rules"]).unwrap();
        let command = BatchCommand::from_arg_matches(&matches).unwrap();
        let mut out = Vec::new(); let mut err = Vec::new();
        let input = b"{\"id\":\"x\",\"text\":\"a@example.org\"}\n";
        assert_eq!(command.run(&mut input.as_slice(), &mut out, &mut err), ExitCode::SUCCESS);
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("[redacted:email]")); assert!(!out.contains("a@example.org"));
        assert!(out.contains("clean_declared_union")); assert!(err.is_empty());
    }
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[test]
    fn private_file_key_and_optional_pin_are_checked_before_stream_publication() {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        let dir = std::env::temp_dir().join(format!("fnlp-pseudonym-stream-{}", std::process::id()));
        std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let path = dir.join("key");
        let key = [17u8; 32];
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path).unwrap();
        file.write_all(&key).unwrap();
        drop(file);
        let actual = PseudonymKey::from_bytes(&key, "r1").unwrap().commitment();
        for (pin, valid) in [(&"0".repeat(64), false), (&actual, true)] {
            let matches = definition().try_get_matches_from(["batch", "--task", "pseudonymize-rules",
                "--key-file", path.to_str().unwrap(), "--key-id", "r1", "--namespace", "cases",
                "--expected-key-commitment", pin]).unwrap();
            let command = BatchCommand::from_arg_matches(&matches).unwrap();
            let mut input = std::io::Cursor::new(b"{\"id\":\"d\",\"text\":\"a@example.org\"}\n");
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let code = command.run(&mut input, &mut out, &mut err);
            if valid {
                assert_eq!(code, ExitCode::SUCCESS);
                assert!(err.is_empty());
                let text = String::from_utf8(out).unwrap();
                assert!(text.contains(&actual) && text.contains("full256") && text.contains("run_complete"));
                assert!(!text.contains("a@example.org"));
            } else {
                assert_eq!(code, ErrorCode::StructuredTaskNoResult.as_process_exit());
                assert_eq!(input.position(), 0);
                assert!(out.is_empty());
            }
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn prepared_documents_cannot_cross_selected_task_boundaries() {
        let mut normalize = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Normalize), TextBudget::default()).unwrap();
        let mut redact = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::RedactRules), TextBudget::default()).unwrap();
        let prepared = normalize.prepare(BatchDocument { id: "x".into(), text: "a@example.org".into(), task_args: None }).unwrap();
        assert!(redact.execute(prepared, &mut CliControl).is_err());
    }
}
