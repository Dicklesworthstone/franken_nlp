//! One owned stream and resident model for all four INT4 source task families.
use super::*;
use super::super::scored_batch::runtime::PrefillSchedule;
use std::{fs::File, io::{BufRead, BufReader}, sync::Arc, time::{Duration, Instant}};
use crate::{
    NlpEngine, MemoryClass,
    candidate_cli::batch::{CandidateWriter, completed},
    hosted::{CancellationToken, Int4SourceCorpusConfig, NativeLimits, RunLimits, corpus::CorpusLimits},
    native_engine::strict_int4::weights::snapshot::INT4_SNAPSHOT_VERSION,
};

pub(super) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(
    args: Int4Args, batch: BatchArgs, _admitted: BatchLimits, input: R, output: W,
) -> Result<(), CandidateError> {
    let started = Instant::now();
    // Internal callers cannot reuse a quote after changing options or model.
    let limits = batch.validate(&args)?;
    let common = limits.common;
    if !super::super::prefill::matches(&args, common)?
        || common.compute != batch.compute_admission(&args)? {
        return Err(CandidateError::Arguments);
    }
    let encoding = args.input_encoding.policy(args.max_input_bytes, common.max_prompt_tokens)?;
    let deadline = Duration::from_secs(args.timeout_seconds);
    let remaining = || deadline.checked_sub(started.elapsed()).filter(|time| !time.is_zero())
        .ok_or(CandidateError::Timeout);
    let engine = NlpEngine::builder().resource_config(compute::resource_config(common))
        .build().map_err(|_| CandidateError::Runtime)?;
    let lease = engine.resources().acquire_lease();
    // Own before defaults, tokenizer, planner and IO staging; retain through
    // native completion, final writer flush and physical host cleanup.
    let _preparation = lease.reserve(MemoryClass::JobBuffers, common.preparation_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    remaining()?;
    let text = batch.stream.defaults.as_ref().map(|path| {
        let mut file = File::open(path).map_err(|_| CandidateError::Input)?;
        read_input(&mut file, MAX_SOURCE_ARGUMENT_BYTES)
    }).transpose()?;
    let budget = batch.source.budget(&args, common);
    let defaults = batch.load_defaults(text.as_deref(), budget, args.max_input_bytes)?;
    drop(text);
    remaining()?;
    let reader: Box<dyn BufRead + Send> = if args.input.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input))
    } else {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES,
            File::open(&args.input).map_err(|_| CandidateError::Input)?))
    };
    let cancellation = CancellationToken::default();
    let model = super::super::runtime::load_model(&engine, &args, common, remaining()?, cancellation.clone())?;
    remaining()?;
    let (planner, vocabulary) = source::planner()?;
    let planner = planner.with_document_encoding(encoding.clone()).map_err(|_| CandidateError::Planning)?;
    if planner.document_encoding() != &encoding { return Err(CandidateError::Identity); }
    remaining()?;
    let identity = source::identity(model.model_identity(), &planner, source::task(batch.kind))?;
    let config = Int4SourceCorpusConfig { identity: identity.clone(), task_ceiling: budget,
        planning: batch.source.planning(&args), defaults, native_work: limits.native,
        selected_rows: limits.selected_rows };
    let mut snapshot = common.snapshot_pin.map(|_| SnapshotRecord::new("loaded", common.snapshot_need));
    if let Some(path) = &args.save_snapshot {
        let pin = engine.save_int4_snapshot(&model, path.clone(), common.snapshot_budget(false)?,
            RunLimits { max_elapsed: remaining()?, max_checkpoints: args.snapshot_checkpoints,
                cleanup_reserve_bytes: CLEANUP_BYTES }, cancellation.clone()).map_err(|_| CandidateError::Model)?;
        if pin != model.model_identity().snapshot_pin() { return Err(CandidateError::Identity); }
        snapshot = Some(SnapshotRecord::new("saved", common.snapshot_need));
    }
    remaining()?;
    let content = identity.logical_model_digest.to_hex();
    let provenance = Provenance {
        protocol: "fnlp-candidate-int4-source-batch-v1", schema_version: 1,
        scope: "real-source-current-candidate-int4", evidence: "non_authoritative",
        model_id: "Nanbeige4.2-3B", source_revision: &identity.source_revision,
        source_root_sha256: model.model_identity().source_root_sha256(), model_content_sha256: &content,
        candidate_format: &identity.artifact_format, quant_recipe: &identity.quant_recipe,
        group_width: model.model_identity().group_width(), integer_kernel: common.kernel.kind().id(),
        task: batch.kind.name(), snapshot,
        cohort_schedule: limits.cohort_documents.map(|documents|
            CohortSchedule::new(documents, common.prefill.map(|prefill| prefill.max_batch_rows))),
        max_selected_rows: limits.selected_rows.map(|limits| limits.max_rows_per_step),
        compute_schedule: compute::Schedule::for_threads(common.compute.threads),
        prefill_schedule: common.prefill.filter(|_| limits.cohort_documents.is_none())
            .map(PrefillSchedule::new).transpose()?,
        input_encoding: input_encoding::reported_policy(&encoding),
    };
    let writer = CandidateWriter::new(output, &provenance, limits.transport.max_output_line_bytes, limits.output_bytes)?;
    let corpus = CorpusLimits {
        native: NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: ALLOCATOR_BYTES,
            run: RunLimits { max_elapsed: remaining()?, max_checkpoints: args.max_checkpoints,
                cleanup_reserve_bytes: CLEANUP_BYTES } },
        transport: limits.transport, preparation_reserve_bytes: limits.preparation_reserve_bytes,
        io_reserve_bytes: limits.io_bytes,
    };
    let summary = if let Some(max_documents) = limits.cohort_documents {
        let planner = Arc::new(planner); let vocabulary = Arc::new(vocabulary);
        let result = match (common.prefill, common.compute.threads) {
            (Some(prefill), 1) => engine.batch_int4_source_cohorts_packed(&model, planner, vocabulary, config,
                corpus, max_documents, common.kernel, prefill, reader, writer, cancellation),
            (Some(prefill), threads) => engine.batch_int4_source_cohorts_packed_with_threads(&model,
                planner, vocabulary, config, corpus, max_documents, common.kernel, threads,
                prefill, reader, writer, cancellation),
            (None, 1) => engine.batch_int4_source_cohorts(&model, planner, vocabulary, config,
                corpus, max_documents, common.kernel, reader, writer, cancellation),
            (None, threads) => engine.batch_int4_source_cohorts_with_threads(&model, planner, vocabulary,
                config, corpus, max_documents, common.kernel, threads, reader, writer, cancellation),
        };
        result.map_err(|_| CandidateError::Batch)?.summary
    } else {
        let planner = Arc::new(planner); let vocabulary = Arc::new(vocabulary);
        match (common.prefill, common.compute.threads) {
            (Some(prefill), 1) => engine.batch_int4_source_layer_major(&model, planner, vocabulary,
                config, corpus, common.kernel, prefill, reader, writer, cancellation),
            (Some(prefill), threads) => engine.batch_int4_source_layer_major_with_threads(&model,
                planner, vocabulary, config, corpus, common.kernel, threads, prefill,
                reader, writer, cancellation),
            (None, 1) => engine.batch_int4_source(&model, planner, vocabulary, config,
                corpus, common.kernel, reader, writer, cancellation),
            (None, threads) => engine.batch_int4_source_with_threads(&model, planner, vocabulary,
                config, corpus, common.kernel, threads, reader, writer, cancellation),
        }.map_err(|_| CandidateError::Batch)?
    };
    // The host already emitted the sole terminal protocol record; a failed
    // document changes process status without appending another stdout frame.
    completed(summary)
}
#[derive(Serialize)]
struct SnapshotRecord { operation: &'static str, format: &'static str, file_bytes: u64 }
impl SnapshotRecord {
    fn new(operation: &'static str, need: Int4SnapshotRequirements) -> Self {
        Self { operation, format: INT4_SNAPSHOT_VERSION, file_bytes: need.file_bytes }
    }
}
#[derive(Serialize)]
struct Provenance<'a> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str,
    model_id: &'static str, source_revision: &'a str, source_root_sha256: &'a str,
    model_content_sha256: &'a str, candidate_format: &'a str, quant_recipe: &'a str,
    group_width: usize, integer_kernel: &'static str, task: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    snapshot: Option<SnapshotRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cohort_schedule: Option<CohortSchedule>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_selected_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    compute_schedule: Option<compute::Schedule>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_schedule: Option<PrefillSchedule>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<&'a crate::tokenizer::untrusted::UntrustedEncoding>,
}
#[derive(Serialize)]
struct CohortSchedule {
    execution: &'static str,
    declared_max_documents: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    declared_max_packed_rows: Option<usize>,
}
impl CohortSchedule {
    fn new(declared_max_documents: usize, declared_max_packed_rows: Option<usize>) -> Self {
        let execution = if declared_max_packed_rows.is_some() { "cross_document_packed_constrained_cohorts" }
            else { "cross_document_constrained_cohorts" };
        Self { execution, declared_max_documents, declared_max_packed_rows }
    }
}

#[cfg(test)]
mod tests;
