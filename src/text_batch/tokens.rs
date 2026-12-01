//! Exact tokenizer inspection with one lazy, run-owned pinned tokenizer.
//! Supports reference BPE, byte-table IDs, and native untrusted segment encoding.

use serde::{Deserialize, Serialize};
use crate::{
    batch::{BatchCode, BatchFault, BatchItemFailure},
    execution_identity::Sha256Digest,
    native_engine::decode::DecodeStepControl,
    textutil::{self, SplitOptions, SplitText, TextBudget, TextError},
    tokenizer::{bpe::EncodeOptions, pinned_controls,
        specials::{ArchivedControlRegistries, ControlRegistryError},
        untrusted::{SafeBpeLimits, SafeBpeWork, UntrustedDocumentEncoder, UntrustedDocumentError, UntrustedEncoding},
        embedded::{EmbeddedTokenizer,
        PINNED_ADDED_TOKENS_BYTES, PINNED_TOKENIZER_CONFIG_BYTES, PINNED_SPECIAL_TOKENS_MAP_BYTES}},
};

pub const REFERENCE_BPE_MAX_INPUT_BYTES: usize = crate::tokenizer::bpe::INSPECTION_MAX_BYTES;
fn default_true() -> bool { true }
fn default_pair_checks() -> u64 { SafeBpeLimits::DEFAULT_PAIR_CHECKS }
fn default_pair_bytes() -> u64 { SafeBpeLimits::DEFAULT_PAIR_BYTES }

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TokenEncoding {
    PinnedBpe {
        #[serde(default = "default_true")] add_bos: bool,
        #[serde(default)] add_eos: bool,
    },
    /// Byte-table encoding without added-token recognition or BOS/EOS.
    ByteFallback {},
    /// Native compact encoding for one untrusted segment in isolation.
    #[serde(rename = "safe_bpe_v1")]
    SafeBpeV1 {
        #[serde(default = "default_pair_checks")] max_pair_checks: u64,
        #[serde(default = "default_pair_bytes")] max_pair_bytes: u64,
    },
}
/// Only native document encodings are selectable for token-bounded partitioning.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SplitInputEncoding {
    ByteFallback {},
    #[serde(rename = "safe_bpe_v1")]
    SafeBpeV1 {
        #[serde(default = "default_pair_checks")] max_pair_checks: u64,
        #[serde(default = "default_pair_bytes")] max_pair_bytes: u64,
    },
}
impl SplitInputEncoding {
    pub(super) fn policy(self) -> Result<UntrustedEncoding, TextError> {
        match self {
            Self::ByteFallback {} => Ok(UntrustedEncoding::ByteFallback),
            Self::SafeBpeV1 { max_pair_checks, max_pair_bytes } =>
                textutil::safe_split_policy(max_pair_checks, max_pair_bytes),
        }
    }
}

impl TokenEncoding {
    pub(super) fn compact_limits(self, budget: TextBudget) -> Result<Option<SafeBpeLimits>, BatchFault> {
        let Self::SafeBpeV1 { max_pair_checks, max_pair_bytes } = self else { return Ok(None) };
        let limits = SafeBpeLimits { max_input_bytes: budget.max_input_bytes,
            max_output_tokens: budget.max_items, max_pair_checks, max_pair_bytes };
        limits.validate().map_err(|_| BatchCode::Planning)?;
        Ok(Some(limits))
    }
    fn is_byte_fallback(self) -> bool { matches!(self, Self::ByteFallback {}) }
}
impl Default for TokenEncoding {
    fn default() -> Self { Self::PinnedBpe { add_bos: true, add_eos: false } }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TokenBatchOptions {
    #[serde(default)] pub encoding: TokenEncoding,
    /// Token IDs can expose original text and are explicit result data only.
    #[serde(default)] pub include_ids: bool,
}
impl TokenBatchOptions {
    pub(super) fn admit(self, source: &str, budget: TextBudget) -> Result<(), BatchItemFailure> {
        self.encoding.compact_limits(budget).map_err(|fault| BatchItemFailure { fault, stop: false })?;
        if source.len() > budget.max_input_bytes
            || (matches!(self.encoding, TokenEncoding::PinnedBpe { .. }) && source.len() > REFERENCE_BPE_MAX_INPUT_BYTES) {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        if self.encoding.is_byte_fallback() && source.len() > budget.max_items {
            return Err(BatchItemFailure::reject(BatchCode::Admission));
        }
        Ok(())
    }
}

/// Same report fields and encoding profiles as fnlp tokens --json. Only public
/// tokenizer-asset digests appear; source text and source digests never do.
#[derive(Serialize)]
pub(super) struct TokenReport {
    schema_version: u32,
    profile: &'static str,
    tokenizer_model_sha256: String,
    added_tokens_sha256: Sha256Digest,
    tokenizer_config_sha256: Sha256Digest,
    special_tokens_map_sha256: Sha256Digest,
    add_bos: bool,
    add_eos: bool,
    source_bytes: usize,
    source_scalars: usize,
    count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding_work: Option<SafeBpeWork>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding_limits: Option<SafeBpeLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ids: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    byte_exact_decode_checked: Option<bool>,
}

struct CachedTokenizer {
    tokenizer: EmbeddedTokenizer,
    controls: std::sync::OnceLock<Result<ArchivedControlRegistries, ControlRegistryError>>,
    model_digest: String,
    added_digest: Sha256Digest,
    config_digest: Sha256Digest,
    specials_digest: Sha256Digest,
}
impl CachedTokenizer {
    fn pinned() -> Result<Self, BatchItemFailure> {
        let tokenizer = EmbeddedTokenizer::pinned()
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        Ok(Self { controls: Default::default(), model_digest: tokenizer.sha256_hex(), tokenizer,
            added_digest: Sha256Digest::of_bytes(PINNED_ADDED_TOKENS_BYTES),
            config_digest: Sha256Digest::of_bytes(PINNED_TOKENIZER_CONFIG_BYTES),
            specials_digest: Sha256Digest::of_bytes(PINNED_SPECIAL_TOKENS_MAP_BYTES) })
    }
    fn document_encoder(&self) -> Result<UntrustedDocumentEncoder<'_, '_>, BatchItemFailure> {
        let controls = self.controls.get_or_init(pinned_controls::pinned).as_ref()
            .map_err(|_| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
        Ok(UntrustedDocumentEncoder::new(self.tokenizer.tokenizer(), controls.template_controls()))
    }
    fn inspect<C: DecodeStepControl>(&self, source: &str, options: TokenBatchOptions,
        budget: TextBudget, control: &mut C) -> Result<TokenReport, BatchItemFailure> {
        let tokenizer = self.tokenizer.tokenizer();
        let compact = options.encoding.compact_limits(budget)
            .map_err(|fault| BatchItemFailure { fault, stop: false })?;
        let mut work = SafeBpeWork::default();
        let (ids, profile, add_bos, add_eos) = match options.encoding {
            TokenEncoding::PinnedBpe { add_bos, add_eos } => {
                let ids = tokenizer.encode_ids_with_options(source, EncodeOptions { add_bos, add_eos })
                    .map_err(|_| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
                (ids, "pinned-sp-bpe-l0-v1", add_bos, add_eos)
            }
            TokenEncoding::ByteFallback {} => {
                let ids = tokenizer.encode_byte_fallback_only(source.as_bytes())
                    .map_err(|_| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
                (ids, "byte-fallback-only-v1", false, false)
            }
            TokenEncoding::SafeBpeV1 { .. } => {
                let limits = compact.ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
                let encoder = self.document_encoder()?;
                let policy = UntrustedEncoding::SafeBpeV1(limits);
                let mut cancelled = None;
                let result = encoder.encode_with_policy(source.as_bytes(), &policy, &mut work, &mut || {
                    cancelled = control.checkpoint(0);
                    cancelled.is_none()
                });
                if let Some(cause) = cancelled {
                    return Err(BatchItemFailure::fatal(BatchFault::cancelled(cause)));
                }
                let document = result.map_err(|error| match error {
                    UntrustedDocumentError::EncodingBudget { .. } => BatchItemFailure::reject(BatchCode::Admission),
                    UntrustedDocumentError::AllocationRefused => BatchItemFailure::reject(BatchCode::Allocation),
                    _ => BatchItemFailure::fatal(BatchCode::InvalidExecution),
                })?;
                (document.into_ids(), policy.version(), false, false)
            }
        };
        if ids.len() > budget.max_items { return Err(BatchItemFailure::reject(BatchCode::Admission)); }
        let byte_fallback = options.encoding.is_byte_fallback();
        if byte_fallback && tokenizer.decode_bytes(&ids).ok().as_deref() != Some(source.as_bytes()) {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        Ok(TokenReport { schema_version: 1,
            profile, input_encoding_work: compact.map(|_| work), input_encoding_limits: compact,
            tokenizer_model_sha256: self.model_digest.clone(), added_tokens_sha256: self.added_digest,
            tokenizer_config_sha256: self.config_digest, special_tokens_map_sha256: self.specials_digest,
            add_bos, add_eos, source_bytes: source.len(), source_scalars: source.chars().count(), count: ids.len(),
            ids: options.include_ids.then_some(ids), byte_exact_decode_checked: (byte_fallback || compact.is_some()).then_some(true) })
    }
}

/// Only immutable tokenizer state is retained between documents, not text,
/// IDs, normalization buffers or caller metadata. Broken authority is sticky.
#[derive(Default)]
pub(super) struct TokenState {
    cached: Option<CachedTokenizer>,
    failed: bool,
    #[cfg(test)] loads: usize,
}
impl TokenState {
    fn ensure_loaded(&mut self) -> Result<(), BatchItemFailure> {
        if self.failed { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        if self.cached.is_none() {
            // Do not repeatedly rebuild or retry an invalid pinned authority.
            self.failed = true;
            #[cfg(test)] { self.loads += 1; }
            self.cached = Some(CachedTokenizer::pinned()?);
            self.failed = false;
        }
        Ok(())
    }
    pub(super) fn pinned(&mut self) -> Result<&EmbeddedTokenizer, BatchItemFailure> {
        self.ensure_loaded()?;
        self.cached.as_ref().map(|cached| &cached.tokenizer)
            .ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    pub(super) fn split_native<'s, C: DecodeStepControl>(&mut self, source: &'s str, options: SplitOptions,
        cap: usize, budget: TextBudget, encoding: SplitInputEncoding, control: &mut C)
        -> Result<SplitText<'s>, BatchItemFailure> {
        let policy = encoding.policy().map_err(super::text_failure)?;
        let encoder = match &policy {
            UntrustedEncoding::ByteFallback => None,
            UntrustedEncoding::SafeBpeV1(_) => {
                self.ensure_loaded()?;
                let cached = self.cached.as_ref().ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
                Some(cached.document_encoder()?)
            }
        };
        textutil::split_by_native_tokens_cached(source, options, cap, budget, &policy, encoder.as_ref(),
            || control.checkpoint(0)).map_err(super::text_failure)
    }
    pub(super) fn execute<C: DecodeStepControl>(&mut self, source: &str, options: TokenBatchOptions,
        budget: TextBudget, control: &mut C) -> Result<TokenReport, BatchItemFailure> {
        if self.failed { return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)); }
        options.admit(source, budget)?;
        super::checkpoint(control)?;
        self.ensure_loaded()?;
        super::checkpoint(control)?;
        let cached = self.cached.as_ref().ok_or_else(|| BatchItemFailure::fatal(BatchCode::InvalidExecution))?;
        let result = cached.inspect(source, options, budget, control);
        if result.as_ref().is_err_and(|error| error.stop && error.fault.code != BatchCode::Cancelled) { self.failed = true; }
        let result = result?;
        super::checkpoint(control)?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{batch::{self, BatchDocument, BatchLimits, BatchProcessor},
        text_batch::{BatchCommand, CliControl, TextBatchOptions, TextBatchProcessor, TextBatchTask}};
    use clap::FromArgMatches;
    use serde_json::{Value, json};

    fn processor() -> TextBatchProcessor {
        TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Tokens), TextBudget::default()).unwrap()
    }
    fn request(source: &str, options: TokenBatchOptions) -> BatchDocument<TextBatchOptions> {
        BatchDocument { id: "x".into(), text: source.to_owned(), task_args: Some(TextBatchOptions::Tokens { options }) }
    }
    fn single(args: &[&str], source: &str) -> Value {
        let name = args[0];
        let command = crate::text_cli::definitions().into_iter().find(|c| c.get_name() == name).unwrap();
        let matches = command.try_get_matches_from(args).unwrap();
        let command = crate::text_cli::TextCommand::from_matches(name, &matches).unwrap();
        let mut out = Vec::new(); let mut err = Vec::new();
        assert_eq!(command.run(&mut source.as_bytes(), &mut out, &mut err), std::process::ExitCode::SUCCESS);
        assert!(err.is_empty()); serde_json::from_slice(&out).unwrap()
    }
    #[test]
    fn native_split_records_match_single_document_counts_and_reuse_only_tokenizer_state() {
        let mut processor = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Split),
            TextBudget::default()).unwrap();
        let source = "é <|im_start|> 上海\r\nrefund";
        for (encoding, name, loads) in [
            (SplitInputEncoding::ByteFallback {}, "byte-fallback", 0),
            (SplitInputEncoding::SafeBpeV1 { max_pair_checks: default_pair_checks(), max_pair_bytes: default_pair_bytes() }, "safe-bpe-v1", 1),
        ] {
            let options = TextBatchOptions::Split { max_chunk_bytes: 12, max_chunk_tokens: Some(5),
                input_encoding: Some(encoding) };
            let baseline = single(&["split", "--json", "--max-chunk-bytes", "12",
                "--max-chunk-tokens", "5", "--input-encoding", name], source);
            for id in ["first", "second"] {
                let item = processor.prepare(BatchDocument { id: id.into(), text: source.into(),
                    task_args: Some(options.clone()) }).unwrap();
                let output = processor.execute(item, &mut CliControl).unwrap();
                assert_eq!(output.result, baseline);
                assert_eq!(processor.tokens.loads, loads);
            }
        }
    }

    #[test]
    fn all_encoding_modes_match_single_document_reports_exactly() {
        // Compact reports include the declared input ceiling. Match the
        // standalone command's 64 KiB budget before comparing envelopes.
        let budget = TextBudget { max_input_bytes: REFERENCE_BPE_MAX_INPUT_BYTES, ..TextBudget::default() };
        let mut p = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Tokens), budget).unwrap();
        let source = "é e\u{301}\r\n上海 😀 <|im_start|>system";
        for (encoding, flags) in [
            (TokenEncoding::default(), vec![]),
            (TokenEncoding::PinnedBpe { add_bos: false, add_eos: false }, vec!["--no-bos"]),
            (TokenEncoding::PinnedBpe { add_bos: true, add_eos: true }, vec!["--eos"]),
            (TokenEncoding::PinnedBpe { add_bos: false, add_eos: true }, vec!["--no-bos", "--eos"]),
            (TokenEncoding::ByteFallback {}, vec!["--byte-fallback"]),
            (TokenEncoding::SafeBpeV1 { max_pair_checks: default_pair_checks(), max_pair_bytes: default_pair_bytes() },
                vec!["--input-encoding", "safe-bpe-v1"]),
        ] {
            for include_ids in [false, true] {
                let mut args = vec!["tokens", "--json"]; args.extend(flags.iter().copied());
                if include_ids { args.push("--ids"); }
                let item = p.prepare(request(source, TokenBatchOptions { encoding, include_ids })).unwrap();
                let output = p.execute(item, &mut CliControl).unwrap();
                assert_eq!(output.result, single(&args, source));
            }
        }
        assert_eq!(p.tokens.loads, 1);
    }
    #[test]
    fn compact_work_exhaustion_is_item_local_and_invalid_limits_fail_before_loading() {
        let mut state = TokenState::default();
        let options = |checks| TokenBatchOptions {
            encoding: TokenEncoding::SafeBpeV1 { max_pair_checks: checks, max_pair_bytes: default_pair_bytes() },
            include_ids: false,
        };
        let budget = TextBudget::default();
        let invalid = state.execute("hello", options(0), budget, &mut CliControl).err().unwrap();
        assert_eq!(invalid.fault.code, BatchCode::Planning);
        assert_eq!(state.loads, 0);
        let exhausted = state.execute("hello world", options(1), budget, &mut CliControl).err().unwrap();
        assert_eq!(exhausted.fault.code, BatchCode::Admission);
        assert!(!exhausted.stop);
        let report = state.execute("hello", options(default_pair_checks()), budget, &mut CliControl).unwrap();
        assert_eq!(report.profile, "untrusted-safe-bpe-v1");
        assert!(report.ids.is_none());
        assert!(report.input_encoding_work.unwrap().pair_checks() > 0);
        assert_eq!(state.loads, 1);
    }

    #[test]
    fn compact_encoder_preserves_the_original_interior_stop() {
        use crate::native_engine::decode::DecodeCancellationKind;
        struct StopAfter(usize);
        impl DecodeStepControl for StopAfter {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                self.0 += 1;
                (self.0 == 5).then_some(DecodeCancellationKind::Deadline)
            }
        }
        let options = TokenBatchOptions {
            encoding: TokenEncoding::SafeBpeV1 {
                max_pair_checks: default_pair_checks(), max_pair_bytes: default_pair_bytes(),
            },
            include_ids: true,
        };
        let mut state = TokenState::default();
        let error = state.execute(&"hello ".repeat(1024), options, TextBudget::default(),
            &mut StopAfter(0)).err().unwrap();
        assert!(error.stop);
        assert_eq!(error.fault, BatchFault::cancelled(DecodeCancellationKind::Deadline));
        assert!(!state.failed);
    }

    #[test]
    fn overlong_bpe_is_rejected_before_loading_and_never_silently_falls_back() {
        let mut p = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Tokens),
            TextBudget { max_items: REFERENCE_BPE_MAX_INPUT_BYTES + 1, ..Default::default() }).unwrap();
        let source = "a".repeat(REFERENCE_BPE_MAX_INPUT_BYTES + 1);
        assert!(p.prepare(request(&source, TokenBatchOptions::default())).is_err());
        assert_eq!(p.tokens.loads, 0);
        let options = TokenBatchOptions { encoding: TokenEncoding::ByteFallback {}, include_ids: false };
        let item = p.prepare(request(&source, options)).unwrap();
        let output = p.execute(item, &mut CliControl).unwrap();
        assert_eq!(output.result["count"], source.len());
        assert_eq!(output.result["byte_exact_decode_checked"], true);
        assert_eq!(output.result["profile"], "byte-fallback-only-v1");
        assert_eq!(p.tokens.loads, 1);
    }
    #[test]
    fn document_sized_bpe_matches_single_inspection_including_added_tokens() {
        let source = "local text <|im_start|>".repeat(400);
        let options = TokenBatchOptions {
            encoding: TokenEncoding::PinnedBpe { add_bos: false, add_eos: false },
            include_ids: true,
        };
        let mut processor = processor();
        let item = processor.prepare(request(&source, options)).unwrap();
        let output = processor.execute(item, &mut CliControl).unwrap();
        assert_eq!(output.result, single(&["tokens", "--json", "--ids", "--no-bos"], &source));
        let ids = output.result["ids"].as_array().unwrap();
        assert_eq!(ids.iter().filter(|id| id.as_u64() == Some(166100)).count(), 400);
    }
    #[test]
    fn omitted_ids_and_private_source_never_appear_in_count_only_output() {
        let source = "PRIVATE_TOKEN_COUNT_MARKER";
        let mut p = processor(); let item = p.prepare(request(source, TokenBatchOptions::default())).unwrap();
        let output = p.execute(item, &mut CliControl).unwrap();
        assert!(output.result.get("ids").is_none());
        assert!(output.result.get("byte_exact_decode_checked").is_none());
        let json = serde_json::to_string(&output).unwrap();
        for private in [source, "source_digest", "prompt_digest", "document_digest"] { assert!(!json.contains(private)); }
    }
    #[test]
    fn empty_bpe_and_byte_encoding_keep_their_distinct_special_token_policies() {
        let mut p = processor();
        for encoding in [TokenEncoding::default(), TokenEncoding::ByteFallback {}] {
            let item = p.prepare(request("", TokenBatchOptions { encoding, include_ids: true })).unwrap();
            let output = p.execute(item, &mut CliControl).unwrap();
            let count = if encoding.is_byte_fallback() { 0 } else { 1 };
            assert_eq!(output.result["count"], count);
            assert_eq!(output.result["ids"].as_array().unwrap().len(), count);
        }
    }
    #[test]
    fn item_budget_is_not_bypassed_by_count_only_requests() {
        let mut p = TextBatchProcessor::new(TextBatchOptions::for_task(TextBatchTask::Tokens),
            TextBudget { max_items: 1, ..Default::default() }).unwrap();
        let options = TokenBatchOptions { encoding: TokenEncoding::ByteFallback {}, include_ids: false };
        assert!(p.prepare(request("ab", options)).is_err()); assert_eq!(p.tokens.loads, 0);
    }
    #[test]
    fn stream_flush_reuses_the_tokenizer_but_does_not_reuse_previous_result_ids() {
        let input = concat!("{\"id\":\"x\",\"text\":\"a\",\"task_args\":{\"kind\":\"tokens\",\"options\":{\"include_ids\":true}}}\n",
            "{\"flush\":true}\n{\"id\":\"x\",\"text\":\"z\"}\n");
        let mut p = processor(); let mut output = Vec::new();
        let summary = batch::run_ndjson(&mut input.as_bytes(), &mut output, &mut p, BatchLimits::default(), &mut CliControl).unwrap();
        assert_eq!(summary.succeeded, 2); assert_eq!(p.tokens.loads, 1);
        let rows: Vec<Value> = output.split(|b| *b == b'\n').filter(|s| !s.is_empty()).map(|s| serde_json::from_slice(s).unwrap()).collect();
        let rows: Vec<_> = rows.iter().filter_map(|v| v.get("result")).collect();
        assert!(rows[0]["result"].get("ids").is_some()); assert!(rows[1]["result"].get("ids").is_none());
    }
    #[test]
    fn invalid_encoding_and_ambiguous_fallback_special_flags_are_refused() {
        for value in [json!({"encoding":{"kind":"byte_fallback","add_bos":true}}),
            json!({"encoding":{"kind":"safe_bpe_v1","add_bos":true}}),
            json!({"encoding":{"kind":"pinned_bpe","max_pair_checks":1}}),
            json!({"encoding":{"kind":"byte_fallback","max_pair_bytes":100}}),
            json!({"encoding":{"kind":"approximate"}}), json!({"include_ids":true,"key":"private"})] {
            assert!(serde_json::from_value::<TokenBatchOptions>(value).is_err());
        }
    }
    #[test]
    fn token_task_is_reachable_through_the_real_batch_command() {
        let matches = crate::text_batch::definition().try_get_matches_from(["batch", "--task", "tokens"]).unwrap();
        let command = BatchCommand::from_arg_matches(&matches).unwrap();
        let mut output = Vec::new(); let mut errors = Vec::new();
        let input = b"{\"id\":\"x\",\"text\":\"Hello\"}\n";
        assert_eq!(command.run(&mut input.as_slice(), &mut output, &mut errors), std::process::ExitCode::SUCCESS);
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("pinned-sp-bpe-l0-v1")); assert!(output.contains("run_complete")); assert!(errors.is_empty());
    }
    #[test]
    fn output_capacity_is_checked_before_cloning_result_storage() {
        struct Once(std::cell::Cell<usize>);
        impl Serialize for Once {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.0.set(self.0.get() + 1); serializer.serialize_str("oversized output")
            }
        }
        let value = Once(std::cell::Cell::new(0));
        assert!(crate::text_batch::owned_result("tokens", &value, 1).is_err());
        // A bounded sizing pass fails before serde_json::to_value is invoked.
        assert_eq!(value.0.get(), 0);
    }
    #[test]
    fn broken_output_does_not_initialize_the_tokenizer_or_consume_documents() {
        struct Broken;
        impl std::io::Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> { Err(std::io::Error::other("closed output")) }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let mut p = processor(); let mut input = std::io::Cursor::new(b"{\"id\":\"x\",\"text\":\"private\"}\n");
        assert!(batch::run_ndjson(&mut input, &mut Broken, &mut p, BatchLimits::default(), &mut CliControl).is_err());
        assert_eq!(p.tokens.loads, 0); assert_eq!(input.position(), 0);
    }
    #[test]
    fn a_rejected_long_bpe_document_does_not_prevent_later_valid_work() {
        let first = json!({"id":"too-long","text":"a".repeat(REFERENCE_BPE_MAX_INPUT_BYTES + 1)}).to_string();
        let second = json!({"id":"ok","text":"Hello"}).to_string();
        let input = format!("{first}\n{second}\n");
        let mut p = processor(); let mut output = Vec::new();
        let summary = batch::run_ndjson(&mut input.as_bytes(), &mut output, &mut p, BatchLimits::default(), &mut CliControl).unwrap();
        assert_eq!((summary.failed, summary.succeeded), (1, 1)); assert_eq!(p.tokens.loads, 1);
    }
    #[test]
    fn complete_token_envelopes_obey_exact_output_boundaries() {
        let value = json!({"ids":[1,2,1000],"text":"é\n\""});
        let output = crate::text_batch::owned_result("tokens", &value, 4096).unwrap();
        let size = serde_json::to_vec(&output).unwrap().len();
        assert!(crate::text_batch::owned_result("tokens", &value, size).is_ok());
        assert!(crate::text_batch::owned_result("tokens", &value, size - 1).is_err());
    }

}
