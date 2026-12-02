//! Complete raw-document epochs with immutable discovery and resolution policy.
use super::*;
use crate::{
    candidate_cli::{batch::IO_BUFFER_BYTES, stream::Failure},
    corpus::{entities_int8::Int8EntityConfig, entity_stream::{EntityStreamLimits, ENTITY_STREAM_PROTOCOL}},
    tasks::{mapreduce::ChunkLimits, ner::NerOptions},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

const POLICY_BYTES: usize = 16 * 1024;
const ENVELOPE_BYTES: usize = 16 * 1024;

#[derive(Args)]
struct StreamArgs {
    /// Fixed JSON {ner,options}; immutable throughout every discovery and pair.
    #[arg(long, value_name = "FILE", required = true)] policy: PathBuf,
    /// Encoded NDJSON bytes before LF, including escaping and a trailing CR.
    #[arg(long, default_value_t = 4_194_304)] max_line_bytes: usize,
    /// Decoded text per original document; defaults to the complete epoch cap.
    #[arg(long)] max_document_bytes: Option<usize>,
    /// Nonblank records including flush controls across the whole invocation.
    #[arg(long, default_value_t = 1000)] max_records: u64,
    /// Completed epochs, including explicitly flushed empty epochs.
    #[arg(long, default_value_t = 1000)] max_snapshots: u64,
    #[arg(long, default_value_t = 67_108_864)] max_total_input_bytes: u64,
    /// Every canonical epoch envelope plus the mandatory terminal footer.
    #[arg(long, default_value_t = 67_108_864)] max_total_output_bytes: u64,
    #[arg(long, default_value_t = 1_000_000)] max_grounding_fields: usize,
    #[arg(long, default_value_t = 1_000_000)] max_grounding_matches: usize,
    #[arg(long, default_value_t = 268_435_456)] max_grounding_scan_steps: u64,
    /// Cumulative tokenizer input bytes for EACH phase over the entire run.
    #[arg(long)] max_total_tokenizer_input_bytes: Option<u64>,
    /// Cumulative untrusted tokens for EACH phase over the entire run.
    #[arg(long)] max_total_tokenizer_output_tokens: Option<u64>,
    /// Cumulative BPE comparisons for EACH phase over the entire run.
    #[arg(long)] max_total_tokenizer_pair_checks: Option<u64>,
    /// Cumulative examined BPE bytes for EACH phase over the entire run.
    #[arg(long)] max_total_tokenizer_pair_bytes: Option<u64>,
}

pub(crate) struct ResolveCorpusCommand {
    pub(in crate::candidate_cli) resolution: ResolveCommand,
    stream: StreamArgs,
    encoding: input_encoding::DocumentInputEncodingArgs,
}

#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct CorpusLimits {
    pub common: Limits,
    pub transport: EntityStreamLimits,
    pub io_bytes: u64,
}

// Private taxonomy/policies are intentionally excluded from Debug output.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::candidate_cli) struct Policy { ner: NerOptions, options: ResolveOptions }
impl Policy {
    pub(in crate::candidate_cli) fn parse(text: &str) -> Result<Self, Failure> {
        if text.len() > POLICY_BYTES { return Err(input_failure("entity_corpus_policy_bytes")); }
        let value = canonjson::parse_str_with_limits(text, canonjson::ParseLimits {
            max_depth: 8, max_string_bytes: POLICY_BYTES,
        }).map_err(|_| input_failure("entity_corpus_policy_json"))?;
        let policy: Self = serde_json::from_value(value).map_err(|_| input_failure("entity_corpus_policy_shape"))?;
        policy.ner.validate().map_err(|_| input_failure("entity_corpus_ner_policy"))?;
        if policy.options.context_scalars > 2048 || !(1..=1_000_000).contains(&policy.options.minimum_margin_milli) {
            return Err(input_failure("entity_corpus_resolution_policy"));
        }
        Ok(policy)
    }
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    let mut command = input_encoding::document_definition(StreamArgs::augment_args(super::definition()
        .name("resolve-corpus")
        .about("Discover and resolve complete raw NDJSON epochs with one resident INT8 model")
        .long_about(concat!(
            "Read bounded {id,text} NDJSON and exact {\"flush\":true} controls. --discover-entities and --policy FILE are required. ",
            "The fixed policy is one JSON {ner,options} object using resolve's NER and resolution options. ",
            "Each explicit flush, and EOF for a nonempty tail, discovers exact source-grounded mentions and resolves the COMPLETE epoch using both presentation orders and conservative complete-link clustering. ",
            "--chunked discovers across every original document chunk, then clusters original-source mentions together. Cluster IDs and duplicate-ID checks are local to one epoch. ",
            "One resident model/native context and optional persistent numerical team serve every NER prompt, pair order and epoch. --prefill-rows and --compute-threads compose. ",
            "The five native-work ceilings, source-mask ceiling, grounding ceilings, checkpoints and deadline cover the ENTIRE invocation; flush never renews them and early EOS does not refund reserved work. ",
            "Whole-run success requires run_complete AND exit 0 after physical worker join. Earlier delivered epochs remain valid if a later input, execution or delivery fails. Blocking IO observes the deadline cooperatively. ",
            "Candidate output remains uncalibrated, non-authoritative, and does not certify entity recall."))
        .after_help("The policy file is fixed before population or model IO. Input records contain only id and text; caller-supplied mentions, task_args, scores and per-record policies are rejected.")
        .after_long_help(concat!(
            "Compact input: --input-encoding safe-bpe-v1 preserves untrusted source/context bytes and excludes template-control tokens. ",
            "NER and pair resolution each own one separately bounded tokenizer ledger spanning ALL epochs, planning probes and reconstruction; neither receives a fresh allowance at flush. ",
            "--max-tokenizer-* bound one encoding call; --max-total-tokenizer-* bound the complete invocation for EACH phase and default to the corresponding single-call cap. ",
            "Both phase policies, complete allowances and actual totals are reported. Compact input changes prompt token sequences without a parity or speed claim."))
        .mut_arg("discover_entities", |arg| arg.required(true))
        .mut_arg("input", |arg| arg.help("Raw {id,text} NDJSON file or '-' for stdin; policies come from --policy"))
        .mut_arg("max_input_bytes", |arg| arg.default_value("1048576")
            .help("Maximum original ID plus text bytes retained in one complete epoch"))
        .mut_arg("max_documents", |arg| arg.help("Original documents per epoch; flush releases their IDs"))
        .mut_arg("max_snapshot_mask_node_visits", |arg| arg.help("One NER-mask allowance for the ENTIRE invocation; never renewed at flush"))
        .mut_arg("max_checkpoints", |arg| arg.help("Cooperative checkpoints for the ENTIRE corpus execution"))));
    for name in ["max_forward_positions", "max_projected_logits", "max_attention_pairs",
        "max_dot_products", "max_multiply_accumulates"] {
        command = command.mut_arg(name, |arg| arg.help("Whole-invocation native ceiling across ALL discovery chunks, pairs and epochs"));
    }
    for name in ["max_tokenizer_input_bytes", "max_tokenizer_output_tokens", "max_tokenizer_pair_checks", "max_tokenizer_pair_bytes"] {
        command = command.mut_arg(name, |arg| arg.help("Safe-BPE single-call ceiling; the separate --max-total-tokenizer-* invocation ledger is never renewed"));
    }
    command
}

impl ResolveCorpusCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let command = Self { resolution: ResolveCommand::from_matches(matches)?,
            stream: StreamArgs::from_arg_matches(matches)?, encoding: input_encoding::DocumentInputEncodingArgs::from_matches(matches)? };
        if command.encoding_limits().is_err() {
            return Err(clap::Error::raw(clap::error::ErrorKind::ArgumentConflict,
                "complete invocation tokenizer ceilings require a valid safe-bpe-v1 policy"));
        }
        Ok(command)
    }
    pub(in crate::candidate_cli) fn validate(&self) -> Result<(CandidateArgs, CorpusLimits), Failure> {
        if !self.resolution.discovery.discover_entities || self.stream.policy.as_os_str().is_empty()
            || self.stream.policy.as_os_str() == "-" {
            return Err(Failure::usage("entity_corpus_policy_required"));
        }
        let (args, common) = self.resolution.validate().map_err(candidate_failure)?;
        self.encoding_limits().map_err(candidate_failure)?;
        let s = &self.stream;
        let document_bytes = s.max_document_bytes.unwrap_or(args.max_input_bytes);
        if !(1..=100_000).contains(&s.max_records) || !(1..=100_000).contains(&s.max_snapshots)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_output_bytes)
            || !(1..=4 * 1024 * 1024).contains(&s.max_line_bytes)
            || !(1..=args.max_input_bytes).contains(&document_bytes) || s.max_line_bytes < document_bytes
            || !(1..=1_000_000).contains(&s.max_grounding_fields)
            || !(1..=1_000_000).contains(&s.max_grounding_matches)
            || !(1..=1_000_000_000_000).contains(&s.max_grounding_scan_steps) {
            return Err(Failure::usage("entity_corpus_transport_options"));
        }
        let output_line = self.resolution.host.max_result_bytes.checked_add(ENVELOPE_BYTES)
            .ok_or_else(|| Failure::usage("entity_corpus_size_arithmetic"))?;
        if s.max_total_output_bytes < output_line as u64 + ENVELOPE_BYTES as u64 {
            return Err(Failure::usage("entity_corpus_output_too_small"));
        }
        let transport = EntityStreamLimits { max_line_bytes: s.max_line_bytes, max_document_bytes: document_bytes,
            max_corpus_bytes: args.max_input_bytes, max_documents: self.resolution.max_documents,
            max_input_bytes: s.max_total_input_bytes, max_records: s.max_records, max_snapshots: s.max_snapshots,
            max_output_line_bytes: output_line, max_output_bytes: s.max_total_output_bytes };
        let io_bytes = 2 * IO_BUFFER_BYTES as u64 + POLICY_BYTES as u64 + ENVELOPE_BYTES as u64;
        let task = self.configuration(common, Policy { ner: NerOptions::default(), options: ResolveOptions::default() })?;
        if transport.max_corpus_bytes > task.graph.max_input_bytes {
            return Err(Failure::usage("entity_corpus_original_capacity"));
        }
        #[cfg(feature = "asupersync-runtime")]
        let minimum = runtime::resolution::corpus::memory_floor(&args, self, common, transport, io_bytes, &task)?;
        #[cfg(not(feature = "asupersync-runtime"))]
        let minimum = {
            let _ = task;
            common.preparation_bytes.checked_add(io_bytes)
                .and_then(|n| n.checked_add(transport.max_line_bytes as u64 * 32))
                .ok_or_else(|| Failure::usage("entity_corpus_size_arithmetic"))?
        };
        if minimum > common.memory_bytes {
            return Err(Failure { exit: ErrorCode::AdmissionOrResourceLimit,
                code: "entity_corpus_memory_floor", cancellation: None });
        }
        Ok((args, CorpusLimits { common, transport, io_bytes }))
    }
    pub(in crate::candidate_cli) fn configuration(&self, common: Limits, policy: Policy) -> Result<Int8EntityConfig, Failure> {
        let mut task = self.resolution.discovery.config(&self.resolution, common, policy.ner, policy.options);
        task.verification = GroundingBudget { max_fields: self.stream.max_grounding_fields,
            max_matches: self.stream.max_grounding_matches, max_scan_steps: self.stream.max_grounding_scan_steps };
        Ok(task)
    }
    pub(in crate::candidate_cli) fn chunks(&self, task: &Int8EntityConfig) -> Result<(Option<ChunkLimits>, usize), Failure> {
        if !self.resolution.discovery.long.chunked { return Ok((None, 0)); }
        let document = self.resolution.discovery.long.configuration(&self.resolution, task.clone()).map_err(candidate_failure)?;
        Ok((Some(document.chunks), document.max_snapshot_chunks))
    }
    pub(in crate::candidate_cli) fn encoding_policy(&self) -> Result<UntrustedEncoding, CandidateError> { self.encoding.policy() }
    pub(in crate::candidate_cli) fn encoding_limits(&self) -> Result<Option<SafeBpeWorkLimits>, CandidateError> {
        let s = &self.stream;
        let UntrustedEncoding::SafeBpeV1(call) = self.encoding.policy()? else {
            if [s.max_total_tokenizer_input_bytes, s.max_total_tokenizer_output_tokens,
                s.max_total_tokenizer_pair_checks, s.max_total_tokenizer_pair_bytes].iter().any(Option::is_some) {
                return Err(CandidateError::Arguments);
            }
            return Ok(None);
        };
        let limits = SafeBpeWorkLimits {
            max_input_bytes: s.max_total_tokenizer_input_bytes.unwrap_or(call.max_input_bytes as u64),
            max_output_tokens: s.max_total_tokenizer_output_tokens.unwrap_or(call.max_output_tokens as u64),
            max_pair_checks: s.max_total_tokenizer_pair_checks.unwrap_or(call.max_pair_checks),
            max_pair_bytes: s.max_total_tokenizer_pair_bytes.unwrap_or(call.max_pair_bytes),
        };
        limits.validate().map_err(|_| CandidateError::Arguments)?; Ok(Some(limits))
    }
    pub(in crate::candidate_cli) fn encoding_workspace(&self) -> Result<u64, CandidateError> {
        let bytes = self.encoding.workspace_bytes()?;
        if bytes == 0 { Ok(0) } else { bytes.checked_add(1024).ok_or(CandidateError::Arguments) }
    }
    pub(in crate::candidate_cli) fn policy_path(&self) -> &std::path::Path { &self.stream.policy }
    pub(in crate::candidate_cli) fn policy_capacity(&self) -> usize { POLICY_BYTES }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { protocol: ENTITY_STREAM_PROTOCOL, schema_version: 1, event: "run_error",
                    scope: "real-artifact-current-candidate", evidence: "non_authoritative", status: "incomplete",
                    code: failure.code, exit_code: failure.exit, cancellation: failure.cancellation,
                    completed_epochs_may_exist: true, cluster_scope: "epoch_local" };
                if publish(&report, ENVELOPE_BYTES, diagnostics).is_err() { return ErrorCode::Generic.as_process_exit(); }
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute_owned<R: Read + Send + 'static, W: Write + Send + 'static>(self, input: R, output: W) -> Result<(), Failure> {
        let (args, limits) = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::resolution::corpus::execute(self, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(Failure::usage("entity_corpus_profile_unavailable")) }
    }
}
pub(in crate::candidate_cli) fn input_failure(code: &'static str) -> Failure {
    Failure { exit: ErrorCode::InputDecodeOrParse, code, cancellation: None }
}
pub(in crate::candidate_cli) fn candidate_failure(error: CandidateError) -> Failure {
    Failure { exit: error.code(), code: "entity_corpus_setup_or_execution", cancellation: error.cancellation() }
}
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, event: &'static str, scope: &'static str,
    evidence: &'static str, status: &'static str, code: &'static str, exit_code: ErrorCode,
    cancellation: Option<DecodeCancellationKind>, completed_epochs_may_exist: bool, cluster_scope: &'static str,
}

#[cfg(test)] pub(in crate::candidate_cli) mod tests;
