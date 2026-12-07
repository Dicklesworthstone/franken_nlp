//! Resident complete-document summaries and synthesized QA with full-source review.
use super::*;
use super::document::ReviewArgs;
use crate::{
    batch::{BatchLimits, BatchSummary, BatchWork, source::quantized::semantic::document::{
        Int8SemanticSourceDocumentBatchLimits, Int8SemanticSourceDocumentConfig}},
    candidate_cli::{batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES}, stream::Failure,
        summary_corpus::{self as summary_cli, SummaryDocumentLimits},
        question_corpus::{self as question_cli, QuestionDocumentArgs, QuestionDocumentLimits}},
    native_engine::{portable_int8::ProjectionWork, strict_int8::Int8Work},
    tasks::judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits,
    tokenizer::untrusted::SafeBpeWorkLimits,
    validation::grounded_fields::GroundingBudget,
};

pub(crate) struct Command {
    policy: Policy,
    stream: StreamArgs,
    summary: Option<SummaryWorkArgs>,
    encoding: CorpusEncodingArgs,
}
enum Policy {
    Summary(document::SummarySemanticDocumentCommand),
    Question { input: PathBuf, semantic_options: PathBuf, document: QuestionDocumentArgs, review: ReviewArgs },
}
#[derive(Args)]
struct RequestArgs {
    /// Ordered complete-document NDJSON; '-' reads stdin.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Fixed Int8SourceSemanticOptions JSON with experimental_opt_in=true.
    #[arg(long, value_name = "FILE")]
    semantic_options: PathBuf,
}
#[derive(Args)]
struct StreamArgs {
    /// Nonempty records, including malformed rows and flush controls.
    #[arg(long, default_value_t = 1000)] max_requests: u64,
    #[arg(long, default_value_t = 67_108_864)] max_total_input_bytes: u64,
    #[arg(long, default_value_t = 67_108_864)] max_total_output_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)] max_line_bytes: usize,
    /// Whole-population forwards; defaults to ONE semantic-options allowance.
    #[arg(long)] max_total_forward_positions: Option<u64>,
    /// Whole-population projected logits; defaults to ONE record allowance.
    #[arg(long)] max_total_projected_logits: Option<u64>,
    /// Whole-population attention pairs; defaults to ONE record allowance.
    #[arg(long)] max_total_attention_pairs: Option<u64>,
    /// Whole-population projection dot products; defaults to ONE record allowance.
    #[arg(long)] max_total_dot_products: Option<u64>,
    /// Whole-population multiply-accumulates; defaults to ONE record allowance.
    #[arg(long)] max_total_multiply_accumulates: Option<u64>,
    /// Generation masks across the population; defaults to ONE complete document.
    #[arg(long)] max_total_mask_node_visits: Option<u64>,
    /// Source-verification fields across all generation passes; defaults to ONE document.
    #[arg(long)] max_total_source_fields: Option<usize>,
    #[arg(long)] max_total_source_matches: Option<usize>,
    #[arg(long)] max_total_source_scan_steps: Option<u64>,
}
#[derive(Args)]
struct SummaryWorkArgs {
    /// Quote collection/lift across all synthesized summaries; defaults to ONE document.
    #[arg(long)] max_total_synthesis_fields: Option<usize>,
    #[arg(long)] max_total_synthesis_matches: Option<usize>,
    #[arg(long)] max_total_synthesis_scan_steps: Option<u64>,
    /// Exact summary reducer scans across the population; defaults to ONE document.
    #[arg(long)] max_total_summary_scan_steps: Option<u64>,
}
#[derive(Args, Default)]
struct CorpusEncodingArgs {
    /// Reserved compact input bytes across all preparation attempts; defaults to ONE document limit.
    #[arg(long)] max_corpus_tokenizer_input_bytes: Option<u64>,
    #[arg(long)] max_corpus_tokenizer_output_tokens: Option<u64>,
    #[arg(long)] max_corpus_tokenizer_pair_checks: Option<u64>,
    #[arg(long)] max_corpus_tokenizer_pair_bytes: Option<u64>,
}

pub(in crate::candidate_cli) enum DocumentLimits {
    Summary(SummaryDocumentLimits),
    Question(QuestionDocumentLimits),
}
impl DocumentLimits {
    pub(in crate::candidate_cli) fn common(&self) -> &CandidateArgs {
        match self { Self::Summary(d) => &d.common, Self::Question(d) => &d.common }
    }
    pub(in crate::candidate_cli) fn shared(&self) -> Limits {
        match self { Self::Summary(d) => d.shared, Self::Question(d) => d.shared }
    }
    pub(in crate::candidate_cli) fn prefill(&self) -> Option<Int8PrefillLimits> {
        match self { Self::Summary(d) => d.prefill, Self::Question(d) => d.prefill }
    }
    pub(in crate::candidate_cli) fn encoding(&self) -> &UntrustedEncoding {
        match self { Self::Summary(d) => &d.encoding, Self::Question(d) => &d.encoding }
    }
    pub(in crate::candidate_cli) fn encoding_work(&self) -> Option<SafeBpeWorkLimits> {
        match self { Self::Summary(d) => d.encoding_work, Self::Question(d) => d.encoding_work }
    }
    pub(in crate::candidate_cli) fn reduction_reserve_bytes(&self) -> u64 {
        match self { Self::Summary(d) => d.reduction_reserve_bytes, Self::Question(d) => d.reduction_reserve_bytes }
    }
    pub(in crate::candidate_cli) fn generation_mode(&self) -> &'static str {
        match self { Self::Summary(d) => d.summary_mode(), Self::Question(d) => d.answer_mode() }
    }
    pub(in crate::candidate_cli) fn execution(&self) -> &'static str {
        match self { Self::Summary(d) => d.execution(), Self::Question(d) => d.execution() }
    }
    fn input_bytes(&self) -> Result<usize, CandidateError> {
        self.common().max_input_bytes.checked_add(match self {
            Self::Summary(_) => 0, Self::Question(d) => d.max_question_bytes,
        }).ok_or(CandidateError::Arguments)
    }
}
#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct BatchEnvelope {
    pub config: Int8SemanticSourceDocumentConfig,
    pub review: Int8FaithfulnessMapLimits,
    pub work: Int8SemanticSourceDocumentBatchLimits,
    pub transport: BatchLimits,
    pub io_bytes: u64,
    pub output_bytes: u64,
}

pub(in crate::candidate_cli) fn definitions() -> Vec<clap::Command> {
    let summary = SummaryWorkArgs::augment_args(document::definition().name("summarize-semantic-map-corpus"));
    let question = question_cli::document_definition(ReviewArgs::augment_args(RequestArgs::augment_args(
        clap::Command::new("answer-semantic-map-corpus"))))
        .mut_arg("synthesize_answer", |arg| arg.required(true));
    [summary, question].into_iter().enumerate().map(|(index, command)| {
        let mut command = CorpusEncodingArgs::augment_args(StreamArgs::augment_args(command))
            .about("Generate and review complete documents on one resident INT8 model")
            .long_about(concat!(
                "Process strict ordered {id,text,task_args?} NDJSON using one resident model, source compiler, judge and native workspace. ",
                "text is always the complete original source. Summary records omit task_args or use an empty object; ",
                "answer records require task_args:{question:\"...\"} and explicit --synthesize-answer. No per-record policy or budget overrides are accepted. ",
                "Summaries retain exact bullet/evidence union or explicit flat/hierarchical synthesis. Only final summary bullets or the final canonical question/answer claim are reviewed against ALL original-source chunks. ",
                "Generation, citations and transcripts remain unchanged alongside uncalibrated, same-model-correlated diagnostics. ",
                "Every combined record is atomic; failure never publishes its successful generation prefix. Earlier complete records remain valid after a later failure. ",
                "Each semantic-options.max_model_work allowance is reserved before an attempted native record; --max-total-* independently bounds the complete population. ",
                "Default population native, mask and verification ceilings cover ONE record. Increasing --max-requests does not grant more work. ",
                "Source verification, synthesis quotation verification and exact reducer scans retain separate cumulative ceilings. ",
                "Exact {\"flush\":true} controls reset duplicate-ID epochs only; no work, tokenizer allowance or deadline renews. ",
                "--prefill-rows and --compute-threads share one persistent numerical team through every generation and review. ",
                "Require run_complete AND exit 0 for complete-population success; the final footer follows physical worker join."))
            .mut_arg("input", |arg| arg.help(if index == 0 {
                "NDJSON file or '-'; each {id,text,task_args?} contains one complete source and optional empty task_args"
            } else {
                "NDJSON file or '-'; each {id,text,task_args:{question}} contains one complete source and its private question"
            }))
            .mut_arg("options", |arg| arg.help("Fixed complete generation options for every document; omitted uses typed defaults"))
            .mut_arg("semantic_options", |arg| arg.help("Fixed explicit review policy and per-document combined native/claim/output limits"))
            .mut_arg("max_input_bytes", |arg| arg.help("Complete decoded source bytes per record; --max-line-bytes separately bounds source, question and NDJSON framing"))
            .mut_arg("max_checkpoints", |arg| arg.help("One cooperative checkpoint allowance across the complete population"))
            .mut_arg("compute_threads", |arg| arg.help("One persistent INT8 team across all documents, generation passes and reviews"))
            .after_long_help(concat!(
                "Compact input is explicit. --max-tokenizer-* bounds each source encoding or complete statement-review preparation. ",
                "--max-total-tokenizer-* bounds ONE complete document, including rejected probes, reconstruction, all continuations and reviews. ",
                "--max-corpus-tokenizer-* reserves those full document allowances BEFORE each preparation attempt, including failed attempts. ",
                "These conservative population reservations are not measured tokenizer work and are never refunded at failure, early completion or flush. ",
                "They default to ONE document's declared limits; byte-fallback rejects all tokenizer-only flags. ",
                "Bounded fixed-policy files are read under the preparation reservation, then the entire modeled memory frontier is admitted before population or model IO. ",
                "The current source/question and combined output retain ownership through physical drain and checked publication. ",
                "No selected-row generation, sampling, cohorts, durable jobs, retries, thinking or tools are accepted."));
        for name in ["max_total_tokenizer_input_bytes", "max_total_tokenizer_output_tokens",
            "max_total_tokenizer_pair_checks", "max_total_tokenizer_pair_bytes"] {
            command = command.mut_arg(name, |arg| arg.help(
                "ONE complete document's tokenizer allowance across preparation, reconstruction, all generation and full-source review; corpus reservations use --max-corpus-tokenizer-*"));
        }
        command
    }).collect()
}

impl Command {
    pub(in crate::candidate_cli) fn from_matches(name: &str, matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let (policy, summary) = match name {
            "summarize-semantic-map-corpus" => (Policy::Summary(
                document::SummarySemanticDocumentCommand::from_matches(matches)?),
                Some(SummaryWorkArgs::from_arg_matches(matches)?)),
            "answer-semantic-map-corpus" => {
                let request = RequestArgs::from_arg_matches(matches)?;
                (Policy::Question { input: request.input, semantic_options: request.semantic_options,
                    document: QuestionDocumentArgs::from_matches(matches)?, review: ReviewArgs::from_arg_matches(matches)? }, None)
            }
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "complete semantic corpus refused")),
        };
        Ok(Self { policy, summary, stream: StreamArgs::from_arg_matches(matches)?,
            encoding: CorpusEncodingArgs::from_arg_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn input(&self) -> &std::path::Path {
        match &self.policy { Policy::Summary(c) => &c.input, Policy::Question { input, .. } => input }
    }
    pub(in crate::candidate_cli) fn semantic_options(&self) -> &std::path::Path {
        match &self.policy { Policy::Summary(c) => &c.semantic_options,
            Policy::Question { semantic_options, .. } => semantic_options }
    }
    pub(in crate::candidate_cli) fn source_options(&self) -> Option<&std::path::Path> {
        match &self.policy { Policy::Summary(c) => c.document.options.as_deref(),
            Policy::Question { document, .. } => document.options.as_deref() }
    }
    pub(in crate::candidate_cli) fn task_name(&self) -> &'static str {
        match &self.policy { Policy::Summary(_) => "summarize-semantic-map", Policy::Question { .. } => "answer-semantic-map" }
    }
    pub(in crate::candidate_cli) fn validate(&self) -> Result<DocumentLimits, CandidateError> {
        let document = match &self.policy {
            Policy::Summary(command) => DocumentLimits::Summary(command.validate()?),
            Policy::Question { input, semantic_options, document, review } => DocumentLimits::Question(
                question::admit_document(document, input.clone(), semantic_options, review)?),
        };
        let s = &self.stream;
        if !(1..=100_000).contains(&s.max_requests)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_output_bytes)
            || !(1..=4 * 1024 * 1024).contains(&s.max_line_bytes) || s.max_line_bytes < document.input_bytes()?
            || [s.max_total_forward_positions, s.max_total_projected_logits, s.max_total_attention_pairs,
                s.max_total_dot_products, s.max_total_multiply_accumulates, s.max_total_mask_node_visits,
                s.max_total_source_scan_steps].contains(&Some(0))
            || [s.max_total_source_fields, s.max_total_source_matches].contains(&Some(0)) {
            return Err(CandidateError::Arguments);
        }
        self.encoding.limits(document.encoding(), document.encoding_work())?;
        Ok(document)
    }
    pub(in crate::candidate_cli) fn policy_limits(&self, document: &DocumentLimits, source_options: Option<&str>,
        options: &Int8SourceSemanticOptions) -> Result<BatchEnvelope, CandidateError> {
        options.validate().map_err(|_| CandidateError::Arguments)?;
        let s = &self.stream;
        let item = options.max_model_work;
        let total = Int8Work {
            forward_positions: s.max_total_forward_positions.unwrap_or(item.forward_positions),
            projected_logits: s.max_total_projected_logits.unwrap_or(item.projected_logits),
            attention_pairs: s.max_total_attention_pairs.unwrap_or(item.attention_pairs),
            projections: ProjectionWork {
                dot_products: s.max_total_dot_products.unwrap_or(item.projections.dot_products),
                multiply_accumulates: s.max_total_multiply_accumulates.unwrap_or(item.projections.multiply_accumulates),
            },
        };
        if !fits(item, total) { return Err(CandidateError::Arguments); }
        let (config, review) = match (&self.policy, document) {
            (Policy::Summary(command), DocumentLimits::Summary(document)) => {
                let mut config = command.configuration(document, summary_cli::parse_options(source_options)?, options)?;
                let summary = self.summary.as_ref().ok_or(CandidateError::Arguments)?;
                let source_minimum = config.max_verification;
                let synthesis_minimum = config.max_synthesis_verification;
                let scan_minimum = config.max_summary_scan_steps;
                config.max_model_work = total;
                config.max_mask_visits = s.max_total_mask_node_visits.unwrap_or(config.max_mask_visits);
                config.max_verification = s.verification(source_minimum);
                config.max_synthesis_verification = summary.verification(synthesis_minimum);
                config.max_summary_scan_steps = summary.max_total_summary_scan_steps.unwrap_or(scan_minimum);
                if !verification_fits(source_minimum, config.max_verification)
                    || !verification_fits(synthesis_minimum, config.max_synthesis_verification)
                    || config.max_summary_scan_steps < scan_minimum {
                    return Err(CandidateError::Arguments);
                }
                config.validate().map_err(|_| CandidateError::Arguments)?;
                (Int8SemanticSourceDocumentConfig::Summary(config), command.review_limits(document, options)?)
            }
            (Policy::Question { document: args, review, .. }, DocumentLimits::Question(document)) => {
                let mut config = question::configuration_for_document(args, document,
                    question_cli::parse_options(source_options)?, options)?;
                // QA discovery and every continuation share this one
                // complete-document collection/verification allowance.
                let minimum = config.verification;
                config.max_model_work = total;
                config.max_mask_visits = s.max_total_mask_node_visits.unwrap_or(config.max_mask_visits);
                config.max_verification = s.verification(minimum);
                if !verification_fits(minimum, config.max_verification) { return Err(CandidateError::Arguments); }
                config.validate().map_err(|_| CandidateError::Arguments)?;
                let review = review.limits(document.common.context_tokens, document.shared.kv_bytes,
                    document.common.max_input_bytes, options)?;
                (Int8SemanticSourceDocumentConfig::Question(config), review)
            }
            _ => return Err(CandidateError::Arguments),
        };
        let work = Int8SemanticSourceDocumentBatchLimits { max_model_work: total,
            max_encoding_work: self.encoding.limits(document.encoding(), document.encoding_work())? };
        let framing = s.max_requests.checked_add(4).and_then(|n| n.checked_mul(FRAME_ALLOWANCE))
            .ok_or(CandidateError::Arguments)?;
        let line_bytes = document::SummarySemanticDocumentCommand::envelope_bytes(options)?;
        let transport = BatchLimits { max_line_bytes: s.max_line_bytes,
            max_document_bytes: document.common().max_input_bytes,
            max_id_bytes: 128, max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: s.max_total_input_bytes, max_requests: s.max_requests,
            max_output_line_bytes: line_bytes,
            max_output_bytes: s.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: total.forward_positions, projected_logits: total.projected_logits } };
        transport.validate().map_err(|_| CandidateError::Arguments)?;
        let io_bytes = (line_bytes as u64).checked_add(FRAME_ALLOWANCE)
            .and_then(|n| n.checked_add(2 * IO_BUFFER_BYTES as u64)).ok_or(CandidateError::Arguments)?;
        Ok(BatchEnvelope { config, review, work, transport, io_bytes, output_bytes: s.max_total_output_bytes })
    }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        let task = self.task_name();
        let result = self.validate().map_err(population_failure).and_then(|document| {
            #[cfg(feature = "asupersync-runtime")]
            { runtime::source_semantic::document_corpus::execute(self, document, input, output) }
            #[cfg(not(feature = "asupersync-runtime"))]
            { let _ = (self, document, input, output);
                Err(Failure::usage("semantic_document_corpus_profile_unavailable")) }
        });
        match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { protocol: PROTOCOL, schema_version: 1, task, event: "error",
                    code: failure.code, exit_code: failure.exit, cancellation: failure.cancellation,
                    earlier_complete_records_may_exist: true };
                if publish(&report, FRAME_ALLOWANCE as usize, diagnostics).is_err() {
                    return ErrorCode::Generic.as_process_exit();
                }
                failure.exit.as_process_exit()
            }
        }
    }
}
impl StreamArgs {
    fn verification(&self, one: GroundingBudget) -> GroundingBudget {
        GroundingBudget { max_fields: self.max_total_source_fields.unwrap_or(one.max_fields),
            max_matches: self.max_total_source_matches.unwrap_or(one.max_matches),
            max_scan_steps: self.max_total_source_scan_steps.unwrap_or(one.max_scan_steps) }
    }
}
impl SummaryWorkArgs {
    fn verification(&self, one: GroundingBudget) -> GroundingBudget {
        GroundingBudget { max_fields: self.max_total_synthesis_fields.unwrap_or(one.max_fields),
            max_matches: self.max_total_synthesis_matches.unwrap_or(one.max_matches),
            max_scan_steps: self.max_total_synthesis_scan_steps.unwrap_or(one.max_scan_steps) }
    }
}
impl CorpusEncodingArgs {
    fn limits(&self, encoding: &UntrustedEncoding, document: Option<SafeBpeWorkLimits>)
        -> Result<Option<SafeBpeWorkLimits>, CandidateError> {
        let supplied = [self.max_corpus_tokenizer_input_bytes, self.max_corpus_tokenizer_output_tokens,
            self.max_corpus_tokenizer_pair_checks, self.max_corpus_tokenizer_pair_bytes].iter().any(Option::is_some);
        match (encoding, document) {
            (UntrustedEncoding::ByteFallback, None) if !supplied => Ok(None),
            (UntrustedEncoding::SafeBpeV1(_), Some(one)) => {
                let total = SafeBpeWorkLimits {
                    max_input_bytes: self.max_corpus_tokenizer_input_bytes.unwrap_or(one.max_input_bytes),
                    max_output_tokens: self.max_corpus_tokenizer_output_tokens.unwrap_or(one.max_output_tokens),
                    max_pair_checks: self.max_corpus_tokenizer_pair_checks.unwrap_or(one.max_pair_checks),
                    max_pair_bytes: self.max_corpus_tokenizer_pair_bytes.unwrap_or(one.max_pair_bytes),
                };
                total.validate().map_err(|_| CandidateError::Arguments)?;
                if total.max_input_bytes < one.max_input_bytes || total.max_output_tokens < one.max_output_tokens
                    || total.max_pair_checks < one.max_pair_checks || total.max_pair_bytes < one.max_pair_bytes {
                    return Err(CandidateError::Arguments);
                }
                Ok(Some(total))
            }
            _ => Err(CandidateError::Arguments),
        }
    }
}
fn fits(a: Int8Work, b: Int8Work) -> bool {
    a.forward_positions <= b.forward_positions && a.projected_logits <= b.projected_logits
        && a.attention_pairs <= b.attention_pairs && a.projections.fits(b.projections)
}
fn verification_fits(a: GroundingBudget, b: GroundingBudget) -> bool {
    a.max_fields <= b.max_fields && a.max_matches <= b.max_matches && a.max_scan_steps <= b.max_scan_steps
}
pub(in crate::candidate_cli) const PROTOCOL: &str = "fnlp-candidate-int8-semantic-source-document-corpus-v1";
pub(in crate::candidate_cli) fn completed(summary: BatchSummary) -> Result<(), Failure> {
    if summary.failed == 0 { Ok(()) } else { Err(Failure::output("semantic_document_corpus_items_failed")) }
}
pub(in crate::candidate_cli) fn population_failure(error: CandidateError) -> Failure { corpus::population_failure(error) }
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, task: &'static str, event: &'static str,
    code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    earlier_complete_records_may_exist: bool,
}
#[cfg(test)] pub(in crate::candidate_cli) mod tests;
