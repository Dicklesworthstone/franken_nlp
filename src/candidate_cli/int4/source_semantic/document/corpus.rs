//! Complete-document summaries and exact per-record or shared QA with final review.
use super::*;
use crate::{
    batch::{BatchLimits as TransportLimits, BatchWork,
        source::grouped_int4::document::{Int4SourceDocumentBatchLimits,
            semantic::corpus::Int4SemanticSourceDocumentBatchLimits}},
    candidate_cli::batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES},
    native_engine::{portable_int8::ProjectionWork, strict_int4::Int4Work},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget,
};

#[cfg(feature = "asupersync-runtime")]
mod runtime;
#[cfg(test)]
mod tests;

const PROTOCOL: &str = "fnlp-candidate-int4-semantic-source-document-corpus-v1";

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::candidate_cli::int4) struct CorpusArgs {
    document: DocumentArgs,
    stream: StreamArgs,
    encoding: CorpusEncodingArgs,
    questions: PopulationQuestionArgs,
}
#[derive(Args, Clone, Copy, Debug, Eq, PartialEq)]
struct StreamArgs {
    /// Nonempty records, including malformed rows and flush controls.
    #[arg(long, default_value_t = 1000)] max_requests: u64,
    #[arg(long, default_value_t = 67_108_864)] max_total_input_bytes: u64,
    /// Includes provenance and terminal frames.
    #[arg(long, default_value_t = 67_108_864)] max_total_output_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)] max_line_bytes: usize,
    /// Population generation plus review; defaults to ONE semantic-options allowance.
    #[arg(long)] max_run_forward_positions: Option<u64>,
    #[arg(long)] max_run_projected_logits: Option<u64>,
    #[arg(long)] max_run_attention_pairs: Option<u64>,
    #[arg(long)] max_run_dot_products: Option<u64>,
    #[arg(long)] max_run_multiply_accumulates: Option<u64>,
    /// Nonrenewable generation-mask cap; defaults to ONE document allowance.
    #[arg(long)] max_run_mask_node_visits: Option<u64>,
    /// Source and synthesis verification, including failed attempts.
    #[arg(long)] max_run_source_fields: Option<usize>,
    #[arg(long)] max_run_source_evidence_spans: Option<usize>,
    #[arg(long)] max_run_source_scan_steps: Option<u64>,
    /// Per-record QA discovery verification, independently of final citation lifting.
    #[arg(long)] max_run_map_fields: Option<usize>,
    #[arg(long)] max_run_map_evidence_spans: Option<usize>,
    #[arg(long)] max_run_map_scan_steps: Option<u64>,
    /// Exact summary reduction across all attempts; defaults to ONE document.
    #[arg(long)] max_run_summary_scan_steps: Option<u64>,
}

/// Population reservations are separate from the actual per-document ledger.
#[derive(Args, Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct CorpusEncodingArgs {
    /// Invocation-wide nonrefundable reservations; defaults to ONE document.
    #[arg(long)] max_corpus_tokenizer_input_bytes: Option<u64>,
    #[arg(long)] max_corpus_tokenizer_output_tokens: Option<u64>,
    #[arg(long)] max_corpus_tokenizer_pair_checks: Option<u64>,
    #[arg(long)] max_corpus_tokenizer_pair_bytes: Option<u64>,
}
impl CorpusEncodingArgs {
    pub(super) fn limits(self, encoding: &UntrustedEncoding, document: Option<SafeBpeWorkLimits>)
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

pub(in crate::candidate_cli::int4) fn definitions() -> Vec<clap::Command> {
    super::definitions().into_iter().map(|command| {
        let answer = command.get_name() == "answer-semantic-map";
        let command = CorpusEncodingArgs::augment_args(StreamArgs::augment_args(command
            .name(if answer { "answer-semantic-map-corpus" } else { "summarize-semantic-map-corpus" })
            .about("Generate and review complete documents using one resident INT4 model")
            .long_about(concat!(
                "Process strict ordered {id,text,task_args?} NDJSON. Each text is the COMPLETE original document. Summaries accept absent, null or empty task_args. ",
                "Answers require explicit --synthesize-answer. Omit --question to require each record's exact private task_args:{question}; --question FILE instead fixes one shared question and requires absent, null or empty task_args. No per-record options or budgets are accepted. ",
                "Summaries preserve the exact cited union or explicit flat/hierarchical synthesis. Answers support flat/hierarchical synthesis. Only final claims are reviewed, against EVERY original-source chunk including uncited evidence. ",
                "The original generation and citations remain intact beside uncalibrated same-model-correlated diagnostics. A failed generation or review never publishes a partial combined record. ",
                "Five --max-run-* native ceilings independently bound generation plus review across the population. Masks, source/synthesis verification and reducer scans have separate cumulative caps. Per-record QA also has independent --max-run-map-* discovery verification caps. All default to ONE complete document; raising --max-requests grants no extra work. ",
                "Exact {\"flush\":true} controls reset duplicate-ID epochs only. Work, tokenizer grants, checkpoints and the deadline never renew. ",
                "--compute-threads N retains one admitted numerical team across all documents and every generation/review pass. Source conversion and independently pinned snapshots share the route. ",
                "The complete memory peak is admitted after bounded fixed policy/question reads and before population or model IO. Earlier complete records remain valid after later failure. Require run_complete AND exit 0; the final footer follows physical worker join."))
            .mut_arg("input", |arg| arg.help("Complete-document NDJSON file or '-'; without --question each answer record requires task_args:{question}"))
            .mut_arg("max_checkpoints", |arg| arg.help("One nonrenewable checkpoint allowance for the entire population"))
            .after_long_help(concat!(
                "--input-encoding safe-bpe-v1 keeps one actual tokenizer ledger per complete document, across probes, generation, hierarchy and final full-source reviews. ",
                "--max-corpus-tokenizer-* separately reserves the entire document allowance BEFORE each preparation attempt; failed attempts and flushes never refund it. These caps default to ONE document. Byte fallback refuses tokenizer-only flags. ",
                "Per-record options overrides, selected rows, prompt prefill, native cohorts, sampling, thinking, tools and repair retries are unavailable. Blocking IO observes the end-to-end deadline cooperatively."))));
        if answer { PopulationQuestionArgs::definition(command) } else { command }
    }).collect()
}

#[derive(Clone, Copy)]
struct CorpusLimits {
    document: source_map::MapLimits,
    source: Int4SourceDocumentBatchLimits,
    question: Option<Int4QuestionDocumentBatchConfig>,
    work: Int4SemanticSourceDocumentBatchLimits,
    transport: TransportLimits,
    io_bytes: u64,
    output_bytes: u64,
}
impl std::fmt::Debug for CorpusLimits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CorpusLimits").field("per_record_questions", &self.question.is_some())
            .field("work", &self.work).finish_non_exhaustive()
    }
}
impl CorpusArgs {
    pub(in crate::candidate_cli::int4) fn from_matches(kind: Kind, matches: &clap::ArgMatches)
        -> Result<Self, clap::Error> {
        Ok(Self { document: DocumentArgs::from_matches(kind, matches)?,
            stream: StreamArgs::from_arg_matches(matches)?, encoding: CorpusEncodingArgs::from_arg_matches(matches)?,
            questions: PopulationQuestionArgs::from_matches(matches) })
    }
    fn validate(&self, args: &Int4Args) -> Result<source_map::MapLimits, CandidateError> {
        let document = self.document.validate_population(args)?;
        self.questions.validate(&self.document)?;
        let s = self.stream;
        if !(1..=100_000).contains(&s.max_requests)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_output_bytes)
            || s.max_line_bytes < args.max_input_bytes || !(1..=4 * 1024 * 1024).contains(&s.max_line_bytes)
            || [s.max_run_forward_positions, s.max_run_projected_logits, s.max_run_attention_pairs,
                s.max_run_dot_products, s.max_run_multiply_accumulates, s.max_run_mask_node_visits,
                s.max_run_source_scan_steps, s.max_run_map_scan_steps].contains(&Some(0))
            || [s.max_run_source_fields, s.max_run_source_evidence_spans,
                s.max_run_map_fields, s.max_run_map_evidence_spans].contains(&Some(0)) {
            return Err(CandidateError::Arguments);
        }
        if (self.document.document.kind != Kind::Answer || self.document.document.question_path().is_some())
            && (s.max_run_map_fields.is_some() || s.max_run_map_evidence_spans.is_some() || s.max_run_map_scan_steps.is_some()) {
            return Err(CandidateError::Arguments);
        }
        let encoding = document.encoding.map_or(UntrustedEncoding::ByteFallback,
            source_map::encoding::EncodingLimits::policy);
        self.encoding.limits(&encoding, document.encoding.map(|settings| settings.complete))?;
        Ok(document)
    }
    fn policy_limits(&self, args: &Int4Args, document: source_map::MapLimits,
        task: &PopulationTask, options: &Int4SourceSemanticOptions) -> Result<CorpusLimits, CandidateError> {
        self.document.review_limits(args, document.common, options)?;
        let s = self.stream;
        let one = options.max_model_work;
        let total = Int4Work {
            forward_positions: s.max_run_forward_positions.unwrap_or(one.forward_positions),
            projected_logits: s.max_run_projected_logits.unwrap_or(one.projected_logits),
            attention_pairs: s.max_run_attention_pairs.unwrap_or(one.attention_pairs),
            projections: ProjectionWork {
                dot_products: s.max_run_dot_products.unwrap_or(one.projections.dot_products),
                multiply_accumulates: s.max_run_multiply_accumulates.unwrap_or(one.projections.multiply_accumulates) },
        };
        let encoding = document.encoding.map_or(UntrustedEncoding::ByteFallback,
            source_map::encoding::EncodingLimits::policy);
        let complete_encoding = document.encoding.map(|settings| settings.complete);
        let work = Int4SemanticSourceDocumentBatchLimits { max_model_work: total,
            max_encoding_work: self.encoding.limits(&encoding, complete_encoding)? };
        work.validate_document(options, &encoding, complete_encoding).map_err(|_| CandidateError::Arguments)?;
        let per = task.verification(document.mapping);
        let source = Int4SourceDocumentBatchLimits { max_model_work: total,
            max_mask_visits: s.max_run_mask_node_visits.unwrap_or(document.mapping.max_mask_visits),
            max_verification: GroundingBudget {
                max_fields: s.max_run_source_fields.unwrap_or(per.max_fields),
                max_matches: s.max_run_source_evidence_spans.unwrap_or(per.max_matches),
                max_scan_steps: s.max_run_source_scan_steps.unwrap_or(per.max_scan_steps) },
            max_summary_scan_steps: s.max_run_summary_scan_steps.unwrap_or(task.summary_scan_steps()),
            max_keyphrase_scan_work: 0,
        };
        let question = match task {
            PopulationTask::Fixed(task) => {
                crate::batch::source::grouped_int4::document::validate_limits(task,
                    self.document.document.source.budget(args, document.common), self.document.document.planning(args),
                    document.mapping, source).map_err(|_| CandidateError::Arguments)?;
                None
            }
            PopulationTask::PerRecord(config) => {
                if s.max_run_summary_scan_steps.is_some() { return Err(CandidateError::Arguments); }
                let mut config = *config;
                config.max_model_work = total;
                config.max_mask_visits = source.max_mask_visits;
                config.max_verification = source.max_verification;
                let one = config.mapping.verification;
                config.max_map_verification = GroundingBudget {
                    max_fields: s.max_run_map_fields.unwrap_or(one.max_fields),
                    max_matches: s.max_run_map_evidence_spans.unwrap_or(one.max_matches),
                    max_scan_steps: s.max_run_map_scan_steps.unwrap_or(one.max_scan_steps),
                };
                config.validate().map_err(|_| CandidateError::Arguments)?;
                Some(config)
            }
        };
        let framing = s.max_requests.checked_add(4).and_then(|n| n.checked_mul(FRAME_ALLOWANCE))
            .ok_or(CandidateError::Arguments)?;
        let line = options.limits.max_output_bytes.checked_add(FRAME_ALLOWANCE)
            .and_then(|n| usize::try_from(n).ok()).ok_or(CandidateError::Arguments)?;
        let transport = TransportLimits {
            max_line_bytes: s.max_line_bytes, max_document_bytes: args.max_input_bytes,
            max_id_bytes: 128, max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: s.max_total_input_bytes, max_requests: s.max_requests,
            max_output_line_bytes: line,
            max_output_bytes: s.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: total.forward_positions, projected_logits: total.projected_logits },
        };
        transport.validate().map_err(|_| CandidateError::Arguments)?;
        Ok(CorpusLimits { document, source, question, work, transport,
            io_bytes: sum(&[line as u64, FRAME_ALLOWANCE, 2 * IO_BUFFER_BYTES as u64])?,
            output_bytes: s.max_total_output_bytes })
    }
    pub(in crate::candidate_cli::int4) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, args: Int4Args, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        let kind = self.document.document.kind;
        match self.execute_owned(args, input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { protocol: PROTOCOL, schema_version: 1, task: kind.name(), event: "error",
                    code: failure.code, exit_code: failure.exit, cancellation: failure.cancellation,
                    earlier_complete_records_may_exist: true };
                if publish(&report, 4096, diagnostics).is_err() { return ErrorCode::Generic.as_process_exit(); }
                failure.exit.as_process_exit()
            }
        }
    }
    fn execute_owned<R: Read + Send + 'static, W: Write + Send + 'static>(self,
        args: Int4Args, input: R, output: W) -> Result<(), Failure> {
        let document = self.validate(&args)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute(args, self, document, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, document, input, output);
            Err(Failure::usage("semantic_source_document_corpus_profile_unavailable")) }
    }
}
#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, task: &'static str, event: &'static str,
    code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    earlier_complete_records_may_exist: bool,
}
