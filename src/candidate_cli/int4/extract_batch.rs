//! Ordered schema/source extraction over one resident grouped-INT4 model.
//! Finite transport, native and mask budgets never renew at an epoch boundary.
use super::*;
use crate::{
    batch::{BatchLimits as TransportLimits, BatchWork,
        extract::{ExtractionBatchArgs, ExtractionMaskBudget,
            grouped_int4::{Int4ExtractionBatchLimits, memory::Int4ExtractionCohortMemoryLimits}}},
    candidate_cli::batch::{FRAME_ALLOWANCE, IO_BUFFER_BYTES},
    native_engine::{constrained_int4, strict_int4::Int4Work},
    tasks::ir::TaskBudget,
};

#[cfg(feature = "asupersync-runtime")]
mod runtime;
#[cfg(test)]
use crate::batch::extract::ExtractionBatchGrounding;
#[cfg(test)]
mod tests;

const MAX_REQUESTS: u64 = 100_000;
const MAX_TRANSPORT_BYTES: u64 = 16 * 1024 * MIB;
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct BatchArgs {
    pub(super) extraction: extract::ExtractionArgs,
    stream: StreamArgs,
}
#[derive(Args, Clone, Copy, Debug, Eq, PartialEq)]
struct StreamArgs {
    /// Explicit shared-layer extraction over at most N documents (1..=64).
    /// Interactive producers must fill a window or send a flush command.
    #[arg(long, value_name = "N")]
    cohort_documents: Option<usize>,
    /// Project every grammar-legal row under this fixed ceiling in each document.
    /// A set exceeding the cap refuses instead of pruning or falling back.
    // This capability belongs to the entire stream, not shared item arguments.
    #[arg(long = "max-selected-rows", id = "batch_max_selected_rows", value_name = "N")]
    max_selected_rows: Option<usize>,
    /// Whole-stream nonempty records, including malformed input and flush commands.
    #[arg(long, default_value_t = 1000)]
    max_requests: u64,
    /// Whole input transport, including oversized records, blank lines and CR/LF.
    #[arg(long, default_value_t = 67_108_864)]
    max_total_input_bytes: u64,
    /// All emitted bytes, including candidate provenance and terminal frames.
    #[arg(long, default_value_t = 67_108_864)]
    max_total_output_bytes: u64,
    /// Maximum NDJSON bytes before LF, including JSON syntax and any trailing CR.
    #[arg(long, default_value_t = 1_048_576)]
    max_line_bytes: usize,
}

pub(super) fn definition() -> clap::Command {
    input_encoding::definition(StreamArgs::augment_args(extract::definition().name("extract-batch")
        .about("Extract one shared schema from bounded NDJSON using one resident INT4 model")
        .long_about(concat!(
            "Process ordered {id,text} NDJSON and exact {\"flush\":true} controls with one resident source-converted or digest-pinned snapshot INT4 model. ",
            "--schema supplies one exact shared schema; --source-membership binds its annotated verbatim fields to EACH original document. Any non-null task_args is rejected before document tokenization, even if it repeats the shared schema or budgets. ",
            "Execution is serial by default. --compute-threads N selects one persistent output-row team for the ENTIRE stream, including every document, token and flush. Worker scratch and the process thread envelope are admitted before IO; the terminal run_complete is published after all workers join under the original deadline and checkpoint budget. ",
            "Add --prefill-rows P for bounded layer-major prompts on independent records, with or without the persistent team. One coordinator workspace and fixed per-worker row capacity are admitted together and reused across the stream. This route does not wait for other documents to arrive. Alternatively, --cohort-documents N groups up to N complete documents through shared native decoder layers, with independent grammars, source masks and causal KV. A persistent team can span every cohort and packed prompt pass, with worker capacity sized for the larger of N documents and P prompt rows. The entire cohort window, lookahead plan and worker scratch are memory-admitted before IO. A partial window executes at flush or EOF; interactive producers must fill the window or send a flush before waiting. ",
            "Results remain ordered. IDs are unique within each bounded epoch and reset only after a drained flush. Every event has candidate provenance. Require run_complete AND exit 0 for whole-run success; run_complete alone reports a drained protocol and can include failed documents. Earlier complete results remain valid after a later failure. Native work, mask visits, checkpoints, input and output ceilings never renew per document, thread, cohort or epoch. ",
            "Full-vocabulary greedy decoding remains the default. Explicit --max-selected-rows N projects every legal grammar row under a fixed ceiling of 1..=166144 rows including accepted EOS. It supports serial, worker-team, cohort and packed-cohort execution. A complete legal set exceeding the cap refuses; no pruning or dense fallback occurs. The strategy and ceiling bind each document's execution identity before admission. Output-token, result-byte, KV, mask and independent source/schema validation limits remain unchanged. ",
            "With --cohort-documents, explicit --prefill-rows P packs at most P TOTAL prompt and already sampled feedback positions per native pass, 1..=64, with independent extra scratch admission. P may be smaller than the document window. Omitting it retains the existing cohort schedule. No sampler, repair retry, durable resume, native parity, speed or semantic-accuracy claim. Blocking IO is cooperative, not preemptible."))
        .mut_arg("input", |arg| arg.help("NDJSON file, or '-' for stdin; read one bounded record at a time"))
        .mut_arg("prefill_rows", |arg| arg.hide(false)
            .help("Bounded prompt rows, 1..=64, with optional CPU team; with --cohort-documents, TOTAL prompt/feedback rows per packed pass"))
        .mut_arg("max_input_bytes", |arg| arg.help("Maximum decoded UTF-8 document bytes per record"))
        .mut_arg("max_checkpoints", |arg| arg.help("Cooperative checkpoint allowance for the ENTIRE corpus execution"))))
        .after_long_help("--input-encoding safe-bpe-v1 selects compact, byte-preserving input for every record. Exact schema bytes and source text share one tokenizer-work allowance per record; neither segment renews it. The immutable policy and all limits bind each prepared request. The full transient tokenizer workspace is admitted alongside retained serial/team/cohort plans and lookahead before schema, input or model IO. It composes with the stream's selected-row and scheduling choices. Byte-fallback remains the default. Input byte bounds, complete token context, original source coordinates, native/mask budgets and the whole-stream deadline remain independent limits. No truncation, encoding fallback or claim of byte/BPE model-output equivalence. Maps and durable jobs retain their separate byte-only capacity contract.")
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BatchLimits {
    pub common: Int4Limits,
    pub transport: TransportLimits,
    pub native: Int4ExtractionBatchLimits,
    pub output_bytes: u64,
    pub io_bytes: u64,
    pub preparation_reserve_bytes: u64,
    pub encoding_workspace_bytes: u64,
    pub cohort_documents: Option<usize>,
    pub selected_rows: Option<constrained_int4::sparse::Int4JsonSparseLimits>,
}
impl BatchArgs {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self { extraction: extract::ExtractionArgs::from_matches_with_prefill(matches)?,
            stream: StreamArgs::from_arg_matches(matches)? })
    }

    pub(super) fn validate(&self, args: &Int4Args) -> Result<BatchLimits, CandidateError> {
        let stream = self.stream;
        let selected_rows = self.selected_rows()?;
        let prefill = args.prefill()?;
        if !(1..=MAX_REQUESTS).contains(&stream.max_requests)
            || stream.max_line_bytes < args.max_input_bytes
            || !(1..=MAX_LINE_BYTES).contains(&stream.max_line_bytes)
            || !(1..=MAX_TRANSPORT_BYTES).contains(&stream.max_total_input_bytes)
            || !(1..=MAX_TRANSPORT_BYTES).contains(&stream.max_total_output_bytes)
            || self.extraction.selected_rows()?.is_some() {
            return Err(CandidateError::Arguments);
        }
        // Retain source/snapshot exclusivity, real hardware detection, schema
        // path checks and the extraction-only decoder policy before any IO.
        let mut common = self.extraction.validate_population_with_threaded_prefill(args)?;
        common.compute = self.compute_admission(args)?;
        let encoding = self.extraction.encoding_policy(args, common.max_prompt_tokens)?;
        let encoding_workspace_bytes = match &encoding {
            crate::tokenizer::untrusted::UntrustedEncoding::ByteFallback => 0,
            crate::tokenizer::untrusted::UntrustedEncoding::SafeBpeV1(policy) => policy.requirements()
                .map_err(|_| CandidateError::Arguments)?.workspace_bytes,
        };
        let one = match selected_rows {
            Some(rows) => constrained_int4::sparse::planned_work(args.group_width, common.max_prompt_tokens,
                args.max_new_tokens, rows),
            None => constrained_int4::planned_work(args.group_width, common.max_prompt_tokens, args.max_new_tokens),
        }.map_err(|_| CandidateError::Arguments)?;
        // Each item has its OWN attention triangle. Scaling the already
        // computed work must not square a fictitious concatenated corpus.
        let work = scale_work(one, stream.max_requests)?;
        let native = Int4ExtractionBatchLimits {
            max_model_work: work,
            masks: ExtractionMaskBudget { per_mask: self.extraction.masks(),
                max_visits_per_item: self.extraction.mask_visits(),
                max_visits_per_run: times(self.extraction.mask_visits(), stream.max_requests)? },
        };
        // One start, at most one event per request, EOF flush and terminal;
        // reserve one additional frame for failure at the next nonempty line.
        let frames = stream.max_requests.checked_add(4).ok_or(CandidateError::Arguments)?;
        let framing = times(frames, FRAME_ALLOWANCE)?;
        let transport = TransportLimits {
            max_line_bytes: stream.max_line_bytes, max_document_bytes: args.max_input_bytes,
            max_id_bytes: 128, max_epoch_ids: 4096, max_epoch_id_bytes: 256 * 1024, max_json_depth: 16,
            max_input_bytes: stream.max_total_input_bytes, max_requests: stream.max_requests,
            max_output_line_bytes: common.result_bytes.checked_add(4096).ok_or(CandidateError::Arguments)?,
            max_output_bytes: stream.max_total_output_bytes.checked_sub(framing).ok_or(CandidateError::Arguments)?,
            max_work: BatchWork { forward_positions: work.forward_positions,
                projected_logits: work.projected_logits },
        };
        transport.validate().map_err(|_| CandidateError::Arguments)?;
        native.validate().map_err(|_| CandidateError::Arguments)?;
        // The CLI holds its preparation guard through hosted completion. The
        // host independently prices its compiler/source/vocabulary reserve,
        // NDJSON copies, ID set, canonical staging and owned IO buffers.
        let preparation_reserve_bytes = common.preparation_bytes;
        let io_bytes = sum(&[transport.max_output_line_bytes as u64, FRAME_ALLOWANCE,
            IO_BUFFER_BYTES as u64])?;
        if let Some(max_documents) = stream.cohort_documents {
            let memory = Int4ExtractionCohortMemoryLimits { max_documents, context_tokens: args.context_tokens,
                preparation_reserve_bytes, io_reserve_bytes: io_bytes, allocator_reserve_bytes: ALLOCATOR_BYTES,
            };
            let quote = memory.requirements_for_execution_with_document_encoding(args.group_width, native, transport,
                selected_rows, prefill, &encoding).map_err(|_| CandidateError::Arguments)?;
            let execution = sum(&[quote.native.kv_bytes, quote.workspace_bytes,
                quote.input_bytes, quote.output_reservation_bytes, common.compute.workspace_bytes])?;
            common.minimum_memory_bytes = grouped_memory_floor(args, common, execution)?;
            // Keep common.native PER DOCUMENT: scheduling cannot raise the
            // TaskBudget or change TaskIR identities for the same source/schema.
        } else {
            let corpus_reservation = sum(&[
                times(transport.max_line_bytes as u64, 8)?,
                times(transport.max_output_line_bytes as u64, 4)?,
                times(transport.max_epoch_ids as u64, 128)?,
                transport.max_epoch_id_bytes as u64, preparation_reserve_bytes, io_bytes, encoding_workspace_bytes,
            ])?;
            common.minimum_memory_bytes = sum(&[common.minimum_memory_bytes, corpus_reservation])?;
        }
        if common.minimum_memory_bytes > common.memory_bytes { return Err(CandidateError::Arguments); }
        Ok(BatchLimits { common, transport, native, output_bytes: stream.max_total_output_bytes,
            io_bytes, preparation_reserve_bytes, encoding_workspace_bytes,
            cohort_documents: stream.cohort_documents, selected_rows })
    }

    fn compute_admission(&self, args: &Int4Args) -> Result<compute::Admission, CandidateError> {
        let prefill = args.prefill()?;
        match self.stream.cohort_documents {
            Some(documents) => {
                if !(1..=64).contains(&documents) { return Err(CandidateError::Arguments); }
                args.compute.admit_cohort_rows(args.group_width,
                    documents.max(prefill.map_or(1, |limits| limits.max_batch_rows)))
            }
            None => args.compute.admit_with_prefill(args.group_width, prefill),
        }
    }

    fn selected_rows(&self) -> Result<Option<constrained_int4::sparse::Int4JsonSparseLimits>, CandidateError> {
        self.stream.max_selected_rows.map(|max_rows_per_step| {
            let limits = constrained_int4::sparse::Int4JsonSparseLimits { max_rows_per_step };
            limits.validate().map_err(|_| CandidateError::Arguments)?;
            Ok(limits)
        }).transpose()
    }

    #[cfg(any(feature = "asupersync-runtime", test))]
    fn configure_planner(&self, planner: crate::batch::extract::grouped_int4::Int4ExtractionBatchPlanner)
        -> Result<crate::batch::extract::grouped_int4::Int4ExtractionBatchPlanner, CandidateError> {
        if planner.selected_rows().is_some() {
            return Err(CandidateError::Arguments);
        }
        match self.selected_rows()? {
            Some(limits) => planner.with_selected_rows(limits).map_err(|_| CandidateError::Planning),
            None => Ok(planner),
        }
    }

    /// Preserve exact schema bytes. Source membership is compiled against
    /// EACH real document later; an invented preflight source proves nothing.
    pub(super) fn load_defaults(&self, schema: String, ceiling: TaskBudget)
        -> Result<ExtractionBatchArgs, CandidateError> {
        self.extraction.shared_defaults(schema, ceiling)
    }

    pub(super) fn execute_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, args: Int4Args, input: R, output: W,
    ) -> Result<(), CandidateError> {
        let limits = self.validate(&args)?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute(args, self, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, args, limits, input, output); Err(CandidateError::Unavailable) }
    }
}

fn grouped_memory_floor(args: &Int4Args, common: Int4Limits, execution: u64) -> Result<u64, CandidateError> {
    let resident = sum(&[common.load.weight_payload_bytes, ALLOCATOR_BYTES])?;
    let loading = if common.snapshot_pin.is_some() { common.snapshot_need.scratch_bytes }
        else { sum(&[common.source_preparation_bytes, common.load.scratch_payload_bytes])? };
    let saving = if args.save_snapshot.is_some() { common.snapshot_need.scratch_bytes } else { 0 };
    sum(&[common.preparation_bytes, resident, loading.max(saving).max(execution), CLEANUP_BYTES])
}

fn times(value: u64, count: u64) -> Result<u64, CandidateError> {
    value.checked_mul(count).ok_or(CandidateError::Arguments)
}
fn scale_work(mut work: Int4Work, count: u64) -> Result<Int4Work, CandidateError> {
    if count == 0 { return Err(CandidateError::Arguments); }
    for value in [&mut work.forward_positions, &mut work.projected_logits, &mut work.attention_pairs,
        &mut work.projections.dot_products, &mut work.projections.multiply_accumulates] {
        *value = times(*value, count)?;
    }
    Ok(work)
}
