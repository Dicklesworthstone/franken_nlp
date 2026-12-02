//! Resident populations of complete-document object extraction and source review.
use super::*;
use crate::{
    batch::{BatchLimits, BatchSummary, BatchWork,
        extract::semantic::int8::document::Int8SemanticObjectDocumentBatchLimits},
    candidate_cli::{batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES}, stream::Failure},
    native_engine::{portable_int8::ProjectionWork, strict_int8::Int8Work},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

pub(crate) struct BatchCommand {
    pub(in crate::candidate_cli) document: SemanticObjectDocumentCommand,
    stream: StreamArgs,
    encoding: InvocationEncodingArgs,
}

#[derive(Args)]
struct StreamArgs {
    /// Nonempty records, including malformed input and flush controls.
    #[arg(long, default_value_t = 1000)] max_requests: u64,
    /// Complete input stream, including framing and rejected records.
    #[arg(long, default_value_t = 67_108_864)] max_total_input_bytes: u64,
    /// Complete output stream, including provenance and terminal frames.
    #[arg(long, default_value_t = 67_108_864)] max_total_output_bytes: u64,
    #[arg(long, default_value_t = 4_194_304)] max_line_bytes: usize,
    /// Whole-run forwards; defaults to ONE complete document's semantic ceiling.
    #[arg(long)] max_run_forward_positions: Option<u64>,
    #[arg(long)] max_run_projected_logits: Option<u64>,
    #[arg(long)] max_run_attention_pairs: Option<u64>,
    #[arg(long)] max_run_dot_products: Option<u64>,
    #[arg(long)] max_run_multiply_accumulates: Option<u64>,
    /// Whole-run masks; --max-total-mask-node-visits still bounds ONE document.
    #[arg(long)] max_run_mask_node_visits: Option<u64>,
    #[arg(long)] max_run_extraction_fields: Option<usize>,
    #[arg(long)] max_run_extraction_evidence_spans: Option<usize>,
    #[arg(long)] max_run_extraction_scan_steps: Option<u64>,
}

pub(in crate::candidate_cli) fn definition() -> clap::Command {
    InvocationEncodingArgs::augment_args(StreamArgs::augment_args(super::definition()
        .name("extract-semantic-map-batch")
        .about("Reconcile and review complete documents with one resident INT8 model")
        .long_about(concat!(
            "Process ordered {id,text} NDJSON and exact {\"flush\":true} controls with one resident model, original schema, object compiler, judge and vocabulary. ",
            "Each text is the COMPLETE original source; non-null task_args is refused before document encoding. ",
            "Extract atomic root properties across all lossless chunks, reconcile complementary values against the ORIGINAL schema, and review configured scalar claims against ALL original-source chunks. ",
            "Conflicts, missing required properties, failed review or cancellation produce no successful combined document result. The original object, chunk results and source evidence remain unchanged beside uncalibrated same-model diagnostics. ",
            "semantic-options.max_model_work bounds one complete extraction-plus-review attempt. The five --max-run-* native caps separately bound the entire invocation and default to ONE document's allowance. ",
            "--max-total-mask-node-visits remains per document; --max-run-mask-node-visits and --max-run-extraction-* bound the invocation's masks and independent source verification. ",
            "Admitted failures retain the complete conservative debit. Neither early EOS nor a field, chunk, record or flush renews an allowance. ",
            "--prefill-rows and --compute-threads compose across every document and reviewer; one persistent team spans the whole stream. Terminal completion follows physical worker join. ",
            "Earlier complete records remain valid after later failure; whole-run success requires run_complete AND exit 0.")))
        .mut_arg("input", |arg| arg.help("NDJSON file or '-' for stdin; each text is a COMPLETE original document"))
        .mut_arg("max_input_bytes", |arg| arg.help("Maximum decoded source bytes per complete original document"))
        .mut_arg("max_checkpoints", |arg| arg.help("One nonrenewable checkpoint allowance for the ENTIRE stream"))
        .after_long_help(concat!(
            "The original map/review flags retain their per-document scope. --max-requests never multiplies work authorization. ",
            "Safe-bpe-v1 charges initial planning, reconstructed chunks and all dynamic review prompts to one cumulative --max-total-tokenizer-* invocation ledger, including failures. ",
            "The bounded fixed options file is read first; complete compiler, review, native, transport, output and team memory is then admitted before schema, population or model IO. ",
            "No per-record policy override, selected-row projection, automatic retry, sampling, thinking, tools or semantic-accuracy promotion. Blocking IO remains cooperative.")))
}

#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct BatchEnvelope {
    pub extraction: Int8ObjectExtractionMapLimits,
    pub review: Int8FaithfulnessMapLimits,
    pub native: Int8SemanticObjectDocumentBatchLimits,
    pub transport: BatchLimits,
    pub output_bytes: u64,
    pub io_bytes: u64,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
}

impl BatchCommand {
    pub(in crate::candidate_cli) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self { document: SemanticObjectDocumentCommand::from_matches(matches)?,
            stream: StreamArgs::from_arg_matches(matches)?,
            encoding: InvocationEncodingArgs::from_arg_matches(matches)? })
    }

    pub(in crate::candidate_cli) fn validate(&self) -> Result<(CandidateArgs, Limits), CandidateError> {
        let s = &self.stream;
        if self.document.source.head.selected_rows.is_some()
            || !(1..=100_000).contains(&s.max_requests)
            || s.max_line_bytes < self.document.source.host.max_input_bytes
            || !(1..=4 * 1024 * 1024).contains(&s.max_line_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_output_bytes)
            || [s.max_run_forward_positions, s.max_run_projected_logits, s.max_run_attention_pairs,
                s.max_run_dot_products, s.max_run_multiply_accumulates, s.max_run_mask_node_visits,
                s.max_run_extraction_scan_steps].contains(&Some(0))
            || [s.max_run_extraction_fields, s.max_run_extraction_evidence_spans].contains(&Some(0)) {
            return Err(CandidateError::Arguments);
        }
        self.encoding_work_limits()?;
        self.document.validate()
    }

    pub(in crate::candidate_cli) fn encoding_work_limits(&self)
        -> Result<Option<SafeBpeWorkLimits>, CandidateError> {
        self.encoding.limits(&self.document.source.encoding_policy()?)
    }

    pub(in crate::candidate_cli) fn policy_limits(&self, args: &CandidateArgs, limits: Limits,
        options: &Int8SemanticOptions) -> Result<BatchEnvelope, CandidateError> {
        let line_bytes = self.document.source.admit_options(args, limits, options)?;
        let extraction = self.document.mapping_limits(limits, options)?;
        let review = self.document.review_limits(args, limits, options)?;
        let s = &self.stream;
        let item = options.max_model_work;
        let work = Int8Work {
            forward_positions: s.max_run_forward_positions.unwrap_or(item.forward_positions),
            projected_logits: s.max_run_projected_logits.unwrap_or(item.projected_logits),
            attention_pairs: s.max_run_attention_pairs.unwrap_or(item.attention_pairs),
            projections: ProjectionWork {
                dot_products: s.max_run_dot_products.unwrap_or(item.projections.dot_products),
                multiply_accumulates: s.max_run_multiply_accumulates.unwrap_or(item.projections.multiply_accumulates),
            },
        };
        let mapping = extraction.mapping.mapping;
        let verification = extraction.mapping.verification;
        let native = Int8SemanticObjectDocumentBatchLimits {
            max_model_work: work,
            max_mask_node_visits: s.max_run_mask_node_visits.unwrap_or(mapping.max_mask_visits),
            max_verification: GroundingBudget {
                max_fields: s.max_run_extraction_fields.unwrap_or(verification.max_fields),
                max_matches: s.max_run_extraction_evidence_spans.unwrap_or(verification.max_matches),
                max_scan_steps: s.max_run_extraction_scan_steps.unwrap_or(verification.max_scan_steps),
            },
        };
        native.validate_document(item, extraction).map_err(|_| CandidateError::Arguments)?;
        let framing = s.max_requests.checked_add(4).and_then(|n| n.checked_mul(FRAME_ALLOWANCE))
            .ok_or(CandidateError::Arguments)?;
        let transport = BatchLimits { max_line_bytes: s.max_line_bytes,
            max_document_bytes: self.document.source.host.max_input_bytes,
            max_id_bytes: 128, max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: s.max_total_input_bytes, max_requests: s.max_requests,
            max_output_line_bytes: line_bytes,
            max_output_bytes: s.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: work.forward_positions,
                projected_logits: work.projected_logits } };
        transport.validate().map_err(|_| CandidateError::Arguments)?;
        let io_bytes = (line_bytes as u64).checked_add(FRAME_ALLOWANCE)
            .and_then(|n| n.checked_add(2 * IO_BUFFER_BYTES as u64)).ok_or(CandidateError::Arguments)?;
        Ok(BatchEnvelope { extraction, review, native, transport, output_bytes: s.max_total_output_bytes,
            io_bytes, encoding_work_limits: self.encoding_work_limits()? })
    }

    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        match self.execute_owned(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(failure) => {
                let report = ErrorReport { protocol: PROTOCOL, schema_version: 1, event: "error",
                    code: failure.code, exit_code: failure.exit, cancellation: failure.cancellation,
                    earlier_complete_records_may_exist: true };
                if publish(&report, FRAME_ALLOWANCE as usize, diagnostics).is_err() {
                    return ErrorCode::Generic.as_process_exit();
                }
                failure.exit.as_process_exit()
            }
        }
    }

    fn execute_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W) -> Result<(), Failure> {
        let (args, limits) = self.validate().map_err(population_failure)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::semantic::document::corpus::execute(self, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output);
            Err(Failure::usage("semantic_object_batch_profile_unavailable")) }
    }
}

pub(in crate::candidate_cli) const PROTOCOL: &str = "fnlp-candidate-int8-semantic-object-corpus-v1";

pub(in crate::candidate_cli) fn completed(summary: BatchSummary) -> Result<(), Failure> {
    if summary.failed == 0 { Ok(()) } else { Err(Failure::output("semantic_object_batch_items_failed")) }
}

#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, event: &'static str, code: &'static str,
    exit_code: ErrorCode, cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    earlier_complete_records_may_exist: bool,
}

#[cfg(test)] pub(in crate::candidate_cli) mod tests;
