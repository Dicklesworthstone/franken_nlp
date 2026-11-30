//! Bounded native INT4 NER/rule union with fresh transformed-source verification.
use super::*;
pub(super) mod long;
use crate::{
    candidate_cli::redact::{self as shared, Action, Rule},
    tasks::redact::{RedactionRequest, actions::RedactionAction, pseudonym::PseudonymKey},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

#[cfg(feature = "asupersync-runtime")]
mod runtime;
#[cfg(test)]
mod tests;

#[derive(Args, Clone, Eq, PartialEq)]
struct RedactionFlags {
    #[arg(long, value_enum, default_value = "mask")]
    action: Action,
    #[arg(long, value_enum, value_delimiter = ',', default_value = "email,phone,url,ip-address,credit-card")]
    rules: Vec<Rule>,
    /// Opt out of fresh model AND rule verification on the actual transformed text.
    #[arg(long)]
    no_verify: bool,
    /// Include sensitive original/output coordinate mappings in the final result.
    #[arg(long)]
    include_map: bool,
    /// Raw 32..4096-byte high-entropy key via inherited stdin; source is a file or explicit retained input.
    #[arg(long)]
    key_stdin: bool,
    #[arg(long)]
    key_id: Option<String>,
    #[arg(long)]
    namespace: Option<String>,
    /// Saved HMAC commitment, never a raw key; checked before document input.
    #[arg(long)]
    expected_key_commitment: Option<String>,
    #[arg(long, default_value_t = 4096)]
    max_detections: usize,
    /// Conservative work ceiling for EACH of at most two complete rule scans.
    #[arg(long, default_value_t = 128 * 1024 * 1024)]
    max_rule_work: u64,
    /// Separately charged rule/edit/coordinate workspace retained by the native host.
    #[arg(long, default_value_t = 64)]
    edit_reserve_mib: u64,
}
#[derive(Clone, Eq, PartialEq)]
pub(super) struct RedactArgs { source: source::SourceArgs, flags: RedactionFlags }
impl std::fmt::Debug for RedactArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("RedactArgs") }
}
#[derive(Clone, Copy)]
pub(super) struct RedactLimits { pub(super) common: Int4Limits, edit_bytes: u64 }

pub(super) fn definition() -> clap::Command {
    RedactionFlags::augment_args(source::definition(crate::candidate_cli::source::Kind::Ner)
        .name("redact")
        .about("Redact with native grouped INT4 NER plus rules and fresh verification")
        .long_about("Redact one exact bounded UTF-8 document with the selected NER types plus deterministic rules. The complete original source must fit the declared context. By default the actual edited text is replanned and rerun through the same model AND rules; residual findings fail without publishing the rejected text. --no-verify explicitly skips that second pass. Actions are mask, placeholder or full-256-bit HMAC pseudonymize. Raw key bytes are accepted only through inherited stdin with a separate document file; an expected key commitment is checked before document input. No raw key argv option, chunked/corpus mode, retained job, automatic download or backend fallback. Source conversion and independently pinned snapshots share the same path. Both passes share native work, mask, memory and deadline admission. The result contains only final edited text and explicitly requested coordinate maps, never NER transcripts. Verification covers the declared detector union; omissions can remain and pseudonyms are not anonymization. Blocking IO observes the deadline cooperatively.")
        .mut_arg("input", |arg| arg.help("Exact bounded UTF-8 document; '-' reads stdin unless stdin supplies the private key"))
        .mut_arg("options", |arg| arg.long("ner-options").help("Complete bounded NerOptions JSON file; omitted selects person, organization, location"))
        .mut_arg("max_result_bytes", |arg| arg.help("Complete final redaction and per-pass NER result byte ceiling"))
        .after_long_help("The standalone redact command accepts --input-encoding safe-bpe-v1 for lossless compact document tokens with template controls excluded. One nonrenewable tokenizer allowance spans original-source preflight, original execution planning and fresh edited-source verification. Pair-work flags constrain their total; byte and token totals are bounded by the declared per-pass peak times the admitted passes. Edited text must independently fit the same context and result envelope. Workspace is priced before key, document or model IO. Exhaustion returns no redacted result, without a reset or byte fallback. The exact encoding and cumulative limits are reported only when compact input is selected and enter the semantic policy digest. This changes prompt tokenization and does not claim unchanged model output, established detector recall or measured performance."))
}
/// Only the standalone operation owns bounded prompt prefill across both
/// detector passes. Complete-document/corpus/job definitions retain their
/// existing independent schedule admission.
pub(super) fn one_off_definition() -> clap::Command {
    compute::definition(definition())
        .mut_arg("prefill_rows", |arg| arg.hide(false)
            .help("Bounded layer-major prompt rows, 1..=64, for original and freshly edited text; composes with --compute-threads"))
        .mut_arg("compute_threads", |arg| arg
            .help("Coordinator plus persistent INT4 row workers, 1..=64; one team spans original detection and fresh verification. Composes with --prefill-rows and compact input; worker and prompt buffers are admitted before private IO. Runtime threads are additional"))
}

impl RedactArgs {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self { source: source::SourceArgs::from_matches(matches)?,
            flags: RedactionFlags::from_arg_matches(matches)? })
    }
    pub(super) fn from_matches_with_prefill(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self { source: source::SourceArgs::from_matches_with_prefill(matches)?,
            flags: RedactionFlags::from_arg_matches(matches)? })
    }
    pub(super) fn validate(&self, args: &Int4Args) -> Result<RedactLimits, CandidateError> {
        if self.source.selected_rows()?.is_some() { return Err(CandidateError::Arguments); }
        // One-shot redaction owns both detector passes and one optional
        // batch-capable row team. Prompt scratch and worker buffers are
        // separately included in the complete load/save/execution peak.
        let original = self.source.validate_population_with_threaded_prefill(args)?;
        let common = if args.input_encoding.is_default() { original } else {
            // Edited text may expand. Price that declared encoding peak
            // before key/document/model IO, without widening the input reader.
            let mut admission = args.clone();
            admission.max_input_bytes = args.max_input_bytes.max(original.result_bytes);
            self.source.validate_population_with_threaded_prefill(&admission)?
        };
        let limits = self.validate_redaction_input(args, args.input.as_os_str() == "-", common)?;
        let _ = self.encoding_policy(args, limits)?;
        Ok(limits)
    }
    fn encoding_policy(&self, args: &Int4Args, limits: RedactLimits)
        -> Result<(UntrustedEncoding, Option<SafeBpeWorkLimits>), CandidateError> {
        let policy = args.input_encoding.policy(args.max_input_bytes.max(limits.common.result_bytes),
            limits.common.max_prompt_tokens)?;
        let complete = match &policy {
            UntrustedEncoding::ByteFallback => None,
            UntrustedEncoding::SafeBpeV1(call) => {
                // One original preflight, one original execution compilation,
                // and, when selected, one fresh edited-source compilation.
                // Pair-work flags constrain their SUM, not each pass anew.
                let passes = 2 + u64::from(!self.flags.no_verify);
                let complete = SafeBpeWorkLimits {
                    max_input_bytes: (call.max_input_bytes as u64).checked_mul(passes)
                        .ok_or(CandidateError::Arguments)?,
                    max_output_tokens: (call.max_output_tokens as u64).checked_mul(passes)
                        .ok_or(CandidateError::Arguments)?,
                    max_pair_checks: call.max_pair_checks, max_pair_bytes: call.max_pair_bytes,
                };
                complete.validate().map_err(|_| CandidateError::Arguments)?;
                let workspace = call.requirements().map_err(|_| CandidateError::Arguments)?.workspace_bytes
                    .checked_add(1024).ok_or(CandidateError::Arguments)?;
                if limits.common.preparation_bytes < workspace { return Err(CandidateError::Arguments); }
                Some(complete)
            }
        };
        Ok((policy, complete))
    }
    fn validate_input(&self, args: &Int4Args, population_stdin: bool) -> Result<RedactLimits, CandidateError> {
        let common = self.source.validate(args)?;
        self.validate_redaction_input(args, population_stdin, common)
    }
    // Complete-document owners keep one admitted team through original and
    // edited-source maps, including a whole resident corpus or job invocation.
    // Their prompt schedule remains separate from the one-shot entrypoint.
    fn validate_input_with_threads(&self, args: &Int4Args, population_stdin: bool)
        -> Result<RedactLimits, CandidateError> {
        if args.prefill()?.is_some() || !args.input_encoding.is_default() {
            return Err(CandidateError::Arguments);
        }
        let common = self.source.validate_batch_with_prefill(args)?;
        self.validate_redaction_input(args, population_stdin, common)
    }
    fn validate_redaction_input(&self, args: &Int4Args, population_stdin: bool, mut common: Int4Limits)
        -> Result<RedactLimits, CandidateError> {
        if self.flags.rules.is_empty() || !(1..=16_384).contains(&self.flags.max_detections)
            || !(1..=1_000_000_000_000).contains(&self.flags.max_rule_work) {
            return Err(CandidateError::Arguments);
        }
        shared::validate_key_scope(self.flags.action, population_stdin, self.flags.key_stdin,
            self.flags.key_id.as_deref(), self.flags.namespace.as_deref(),
            self.flags.expected_key_commitment.as_deref())?;
        let edit_bytes = mib(self.flags.edit_reserve_mib)?;
        let floor = sum(&[self.flags.max_detections as u64 * 1024,
            common.result_bytes as u64 * 16, MIB])?;
        if edit_bytes < floor || edit_bytes > common.memory_bytes { return Err(CandidateError::Arguments); }
        let task = self.source.budget(args, common);
        let temporary = sum(&[task.max_output_bytes * 4, u64::from(task.max_output_tokens) * 8, edit_bytes])?;
        // read_input reserves cap+1. The host separately captures this source,
        // a second preparation owner and bounded namespace/key identity data.
        // Its temporary result/token/edit charge overlaps full resident KV.
        common.minimum_memory_bytes = sum(&[common.minimum_memory_bytes, common.preparation_bytes,
            args.max_input_bytes as u64 + 1, 4096, temporary])?;
        if common.minimum_memory_bytes > common.memory_bytes { return Err(CandidateError::Arguments); }
        Ok(RedactLimits { common, edit_bytes })
    }
    fn request(&self, args: &Int4Args, limits: RedactLimits) -> RedactionRequest {
        let mut request = RedactionRequest::default();
        request.rules.enabled = self.flags.rules.iter().map(|rule| rule.kind()).collect();
        request.actions.default_action = match self.flags.action {
            Action::Mask => RedactionAction::Mask, Action::Placeholder => RedactionAction::Placeholder,
            Action::Pseudonymize => RedactionAction::Pseudonymize,
        };
        request.actions.include_map = self.flags.include_map;
        request.actions.expected_key_commitment = self.flags.expected_key_commitment.clone();
        // Only transformed text may use this larger byte envelope; original
        // input remains bounded independently before any native preparation.
        request.rule_budget.max_input_bytes = args.max_input_bytes.max(limits.common.result_bytes);
        request.rule_budget.max_detections = self.flags.max_detections;
        request.rule_budget.max_work = self.flags.max_rule_work;
        request.edit_budget.max_regions = self.flags.max_detections;
        request.edit_budget.max_output_bytes = limits.common.result_bytes;
        request.verify = !self.flags.no_verify;
        request
    }
    fn key(&self, input: &mut impl Read) -> Result<Option<(PseudonymKey, String)>, CandidateError> {
        shared::read_key(input, self.flags.key_stdin, self.flags.key_id.as_deref(),
            self.flags.namespace.as_deref(), self.flags.expected_key_commitment.as_deref())
    }
    pub(super) fn execute(self, args: Int4Args, input: &mut impl Read, output: &mut impl Write)
        -> Result<(), CandidateError> {
        let limits = self.validate(&args)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute(args, self, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(CandidateError::Unavailable) }
    }
}
