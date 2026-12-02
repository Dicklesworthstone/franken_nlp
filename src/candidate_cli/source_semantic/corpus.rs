//! Fixed-policy cited summary and passage-answer streams with complete review.
use super::*;
use crate::{
    batch::{BatchLimits, BatchSummary, BatchWork, extract::ExtractionMaskBudget,
        source::quantized::semantic::{Int8SemanticSourceBatchLimits, Int8SemanticSourceBatchTask}},
    candidate_cli::{batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES},
        semantic::InvocationEncodingArgs, stream::Failure},
    grammar::runtime::JsonValidationSchema,
    native_engine::{portable_int8::ProjectionWork, strict_int8::Int8Work},
    tasks::{answer::AnswerOptions, ir::TaskBudget, source_planning::SourcePlanningLimits,
        summarize::SummaryOptions},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

pub(crate) struct BatchCommand {
    pub(in crate::candidate_cli) semantic: SourceSemanticCommand,
    stream: StreamArgs,
    encoding: InvocationEncodingArgs,
}

#[derive(Args)]
struct StreamArgs {
    /// Whole stream's nonempty records, including malformed rows and flush controls.
    #[arg(long, default_value_t = 1000)] max_requests: u64,
    /// Complete input stream, including framing and rejected records.
    #[arg(long, default_value_t = 67_108_864)] max_total_input_bytes: u64,
    /// All emitted bytes, including candidate provenance and terminal frames.
    #[arg(long, default_value_t = 67_108_864)] max_total_output_bytes: u64,
    #[arg(long, default_value_t = 1_048_576)] max_line_bytes: usize,
    /// Whole-stream forwards; defaults to ONE semantic-options record allowance.
    #[arg(long)] max_total_forward_positions: Option<u64>,
    /// Whole-stream projected logits; defaults to ONE record allowance.
    #[arg(long)] max_total_projected_logits: Option<u64>,
    /// Whole-stream attention pairs; defaults to ONE record allowance.
    #[arg(long)] max_total_attention_pairs: Option<u64>,
    /// Whole-stream projection dot products; defaults to ONE record allowance.
    #[arg(long)] max_total_dot_products: Option<u64>,
    /// Whole-stream multiply-accumulates; defaults to ONE record allowance.
    #[arg(long)] max_total_multiply_accumulates: Option<u64>,
    /// Whole-stream masks; defaults to ONE --max-mask-node-visits allowance.
    #[arg(long)] max_total_mask_node_visits: Option<u64>,
}

pub(in crate::candidate_cli) fn definitions() -> Vec<clap::Command> {
    [("summarize-semantic-batch", "Ordered {id,text} NDJSON; non-null task_args is refused"),
        ("answer-semantic-batch", "Ordered {id,text:question,task_args:{passages:[{id,text}]}} NDJSON")]
        .into_iter().zip(super::population_definitions()).map(|((name, input_help), command)| {
            InvocationEncodingArgs::augment_args(StreamArgs::augment_args(command.name(name)
                .about("Generate and review source records with one fixed policy and resident INT8 model")
                .long_about(concat!(
                    "Process bounded ordered NDJSON through one resident model, source compiler, judge, vocabulary and native workspace. Exact {\"flush\":true} controls drain an ID epoch. ",
                    "Summaries accept {id,text} and refuse every non-null task_args. Answers use text as the question and require task_args:{passages:[{id,text}]}. Passages are data only; task selectors, options, budgets, token IDs and execution authority cannot be supplied per record. ",
                    "--options or the typed task default fixes generation settings for the stream. Required --semantic-options explicitly selects complete Int8SourceSemanticOptions. Every successful result preserves the original generation and citations beside complete-source correlated review. Question text and passage IDs are not evidence. ",
                    "All dynamic statement plans preflight before review inference. Failure never produces partial combined success. Empty summaries and model-declared answer abstentions remain not_checked. ",
                    "semantic-options.max_model_work caps one complete record's five native axes; --max-mask-node-visits caps its generation masks. Six --max-total-* flags independently cap the stream, defaulting to ONE record's allowance. More requests grant no extra work; records, flushes, failures and early EOS never refund or multiply budgets. ",
                    "--max-input-bytes bounds the complete decoded source input, including QA question, joined passages and canonical passage manifest. --max-line-bytes bounds the NDJSON envelope independently. Every generation and review must fit the context; no truncation, retrieval or document chunking occurs. ",
                    "--prefill-rows and --compute-threads compose on one persistent numerical team across every source generation and review. Terminal completion follows physical join under the original invocation control. ",
                    "Earlier complete records remain valid after a later failure; require run_complete AND exit 0 for whole-run success. Same-model review remains experimental, uncalibrated diagnostic output, not independent proof, automatic acceptance or repair."))
                .mut_arg("input", |arg| arg.help(input_help))
                .mut_arg("options", |arg| arg.help("Fixed complete source-task options for every record; omitted uses the typed task default"))
                .mut_arg("max_input_bytes", |arg| arg.help("Complete source-input cap per record, including QA question, joined passages and canonical manifest"))
                .mut_arg("max_mask_node_visits", |arg| arg.help("Per-record generation-mask cap; --max-total-mask-node-visits separately caps the stream"))
                .mut_arg("max_checkpoints", |arg| arg.help("One cooperative checkpoint allowance for the complete stream"))
                .after_long_help(concat!(
                    "safe-bpe-v1 has two immutable envelopes: --max-tokenizer-* spans source/question/passages and all reviews in ONE complete attempt; ",
                    "--max-total-tokenizer-* bounds actual cumulative work across the invocation, including failed preparation, dynamic reviews and reconstruction. No tokenizer allowance resets at native handoff or flush. ",
                    "Byte-fallback remains default and rejects tokenizer-only flags. Complete source/review/transport/native/output/team memory is admitted before source-options, population or model IO; only the bounded semantic-options file is read first. ",
                    "No sampling, selected-row projection, cohorts, retry, durable resume, thinking or tools. Blocking IO observes cancellation cooperatively."))))
        }).collect()
}

#[derive(Clone, Copy)]
pub(in crate::candidate_cli) struct BatchEnvelope {
    pub native: Int8SemanticSourceBatchLimits,
    pub transport: BatchLimits,
    pub output_bytes: u64,
    pub io_bytes: u64,
    pub encoding_work_limits: Option<SafeBpeWorkLimits>,
}

impl BatchCommand {
    pub(in crate::candidate_cli) fn from_matches(name: &str, matches: &clap::ArgMatches)
        -> Result<Self, clap::Error> {
        let source = match name {
            "summarize-semantic-batch" => "summarize-semantic",
            "answer-semantic-batch" => "answer-semantic",
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                "source semantic batch task refused")),
        };
        Ok(Self { semantic: SourceSemanticCommand::from_matches(source, matches)?,
            stream: StreamArgs::from_arg_matches(matches)?,
            encoding: InvocationEncodingArgs::from_arg_matches(matches)? })
    }
    pub(in crate::candidate_cli) fn validate(&self) -> Result<(CandidateArgs, Limits), CandidateError> {
        let s = &self.stream;
        if !matches!(self.semantic.kind, source::Kind::Summarize | source::Kind::Answer)
            || self.semantic.args.head.selected_rows.is_some()
            || !(1..=100_000).contains(&s.max_requests)
            || s.max_line_bytes < self.semantic.args.host.max_input_bytes
            || !(1..=4 * 1024 * 1024).contains(&s.max_line_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_input_bytes)
            || !(1..=16 * 1024 * MIB).contains(&s.max_total_output_bytes)
            || [s.max_total_forward_positions, s.max_total_projected_logits, s.max_total_attention_pairs,
                s.max_total_dot_products, s.max_total_multiply_accumulates, s.max_total_mask_node_visits]
                .contains(&Some(0)) {
            return Err(CandidateError::Arguments);
        }
        self.encoding_work_limits()?;
        self.semantic.validate()
    }
    pub(in crate::candidate_cli) fn encoding_work_limits(&self)
        -> Result<Option<SafeBpeWorkLimits>, CandidateError> {
        self.encoding.limits(&self.semantic.encoding_policy()?)
    }
    pub(in crate::candidate_cli) fn policy_limits(&self, args: &CandidateArgs, limits: Limits,
        options: &Int8SourceSemanticOptions) -> Result<BatchEnvelope, CandidateError> {
        let line_bytes = self.semantic.admit_options(args, limits, options)?;
        let s = &self.stream; let item = options.max_model_work;
        let work = Int8Work {
            forward_positions: s.max_total_forward_positions.unwrap_or(item.forward_positions),
            projected_logits: s.max_total_projected_logits.unwrap_or(item.projected_logits),
            attention_pairs: s.max_total_attention_pairs.unwrap_or(item.attention_pairs),
            projections: ProjectionWork {
                dot_products: s.max_total_dot_products.unwrap_or(item.projections.dot_products),
                multiply_accumulates: s.max_total_multiply_accumulates.unwrap_or(item.projections.multiply_accumulates),
            },
        };
        let native = Int8SemanticSourceBatchLimits { max_model_work: work,
            masks: ExtractionMaskBudget { per_mask: self.semantic.args.host.masks(),
                max_visits_per_item: self.semantic.args.host.max_mask_node_visits,
                max_visits_per_run: s.max_total_mask_node_visits.unwrap_or(self.semantic.args.host.max_mask_node_visits) } };
        native.validate_item(item).map_err(|_| CandidateError::Arguments)?;
        let framing = s.max_requests.checked_add(4).and_then(|n| n.checked_mul(FRAME_ALLOWANCE))
            .ok_or(CandidateError::Arguments)?;
        let transport = BatchLimits { max_line_bytes: s.max_line_bytes,
            max_document_bytes: self.semantic.args.host.max_input_bytes,
            max_id_bytes: 128, max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: s.max_total_input_bytes, max_requests: s.max_requests,
            max_output_line_bytes: line_bytes,
            max_output_bytes: s.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits } };
        transport.validate().map_err(|_| CandidateError::Arguments)?;
        let io_bytes = (line_bytes as u64).checked_add(FRAME_ALLOWANCE)
            .and_then(|n| n.checked_add(2 * IO_BUFFER_BYTES as u64)).ok_or(CandidateError::Arguments)?;
        Ok(BatchEnvelope { native, transport, output_bytes: s.max_total_output_bytes, io_bytes,
            encoding_work_limits: self.encoding_work_limits()? })
    }
    pub(in crate::candidate_cli) fn load_task(&self, json: Option<&str>, budget: TaskBudget,
        planning: SourcePlanningLimits, options: &Int8SourceSemanticOptions)
        -> Result<Int8SemanticSourceBatchTask, CandidateError> {
        load_task(self.semantic.kind, json, budget, planning, options)
    }
    pub(in crate::candidate_cli) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W, diagnostics: &mut impl Write) -> ExitCode {
        let task = task_name(self.semantic.kind);
        match self.execute_owned(input, output) {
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
    fn execute_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, input: R, output: W) -> Result<(), Failure> {
        let (args, limits) = self.validate().map_err(population_failure)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::source_semantic::corpus::execute(self, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(Failure::usage("semantic_source_batch_profile_unavailable")) }
    }
}

/// Live and retained populations compile the same fixed source declaration.
/// A record cannot replace this policy or provide execution authority.
pub(super) fn load_task(kind: source::Kind, json: Option<&str>, budget: TaskBudget,
    planning: SourcePlanningLimits, options: &Int8SourceSemanticOptions)
    -> Result<Int8SemanticSourceBatchTask, CandidateError> {
    let (task, schema) = match kind {
        source::Kind::Summarize => {
            let options: SummaryOptions = source::options(json)?;
            let schema = options.schema_source().map_err(|_| CandidateError::Planning)?;
            (Int8SemanticSourceBatchTask::Summarize { options, budget }, schema)
        }
        source::Kind::Answer => {
            let options: AnswerOptions = source::options(json)?;
            let schema = options.schema_source().map_err(|_| CandidateError::Planning)?;
            (Int8SemanticSourceBatchTask::Answer { options, budget }, schema)
        }
        _ => return Err(CandidateError::Arguments),
    };
    task.validate_semantic(options).map_err(|_| CandidateError::Planning)?;
    JsonValidationSchema::compile(&schema, planning.compiler).map_err(|_| CandidateError::Planning)?;
    Ok(task)
}

pub(in crate::candidate_cli) const PROTOCOL: &str = "fnlp-candidate-int8-semantic-source-batch-v1";
pub(in crate::candidate_cli) fn completed(summary: BatchSummary) -> Result<(), Failure> {
    if summary.failed == 0 { Ok(()) } else { Err(Failure::output("semantic_source_batch_items_failed")) }
}
pub(in crate::candidate_cli) fn task_name(kind: source::Kind) -> &'static str {
    match kind { source::Kind::Summarize => "summarize-semantic", source::Kind::Answer => "answer-semantic",
        _ => "unsupported-semantic-source" }
}
pub(in crate::candidate_cli) fn population_failure(error: CandidateError) -> Failure {
    if let CandidateError::Classified { cancellation, .. } = error {
        return Failure { exit: error.code(), code: "semantic_source_batch_typed_failure", cancellation };
    }
    let (exit, code, cancellation) = match error {
        CandidateError::Arguments => (ErrorCode::Usage, "semantic_source_batch_options", None),
        CandidateError::Input => (ErrorCode::InputDecodeOrParse, "semantic_source_batch_input", None),
        CandidateError::Planning => (ErrorCode::StructuredTaskNoResult, "semantic_source_batch_plan", None),
        CandidateError::Memory | CandidateError::Runtime =>
            (ErrorCode::AdmissionOrResourceLimit, "semantic_source_batch_admission", None),
        CandidateError::Identity | CandidateError::Model =>
            (ErrorCode::ArtifactIntegrityOrFormatOrVersion, "semantic_source_batch_identity", None),
        CandidateError::Timeout => (ErrorCode::BudgetOrTimeout, "semantic_source_batch_deadline",
            Some(crate::native_engine::decode::DecodeCancellationKind::Deadline)),
        _ => (ErrorCode::Generic, "semantic_source_batch_setup_or_delivery", None),
    };
    Failure { exit, code, cancellation }
}

#[derive(Serialize)]
struct ErrorReport {
    protocol: &'static str, schema_version: u32, task: &'static str, event: &'static str,
    code: &'static str, exit_code: ErrorCode,
    cancellation: Option<crate::native_engine::decode::DecodeCancellationKind>,
    earlier_complete_records_may_exist: bool,
}

#[cfg(test)] mod tests;
