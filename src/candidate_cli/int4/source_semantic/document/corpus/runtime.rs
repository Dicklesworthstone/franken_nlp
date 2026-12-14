//! One owned resident population; exact admission precedes model and source IO.
use super::*;
use std::{io::{BufRead, BufReader}, time::{Duration, Instant}};
use super::super::{population::{PopulationPolicy, PopulationPlanner}, runtime::{cancelled, host_error}};
use crate::{
    MemoryClass, NlpEngine,
    candidate_cli::batch::CandidateWriter,
    hosted::{CancellationToken, Int4SourceSemanticCorpusRequirements, NativeLimits, RunLimits,
        corpus::CorpusLimits as HostCorpusLimits},
    native_engine::{decode::DecodeCancellationKind, generation::grouped_int4::INT4_SOURCE_FORMAT,
        strict_int4::weights::snapshot::INT4_SNAPSHOT_VERSION},
    tasks::source_planning::grouped_int4::semantic::SOURCE_SEMANTIC_CALIBRATION,
};

pub(super) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(args: Int4Args,
    command: CorpusArgs, _document: source_map::MapLimits, input: R, output: W) -> Result<(), Failure> {
    let started = Instant::now();
    let document = command.validate(&args)?;
    let deadline = Duration::from_secs(args.timeout_seconds);
    let remaining = || deadline.checked_sub(started.elapsed()).filter(|time| !time.is_zero())
        .ok_or_else(|| cancelled(DecodeCancellationKind::Deadline));
    let initial = document.common;
    let engine = NlpEngine::builder().resource_config(compute::resource_config(initial))
        .build().map_err(|_| CandidateError::Runtime)?;
    let lease = engine.resources().acquire_lease();
    let _caller = lease.reserve(MemoryClass::JobBuffers, initial.preparation_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    let fixed = PopulationPolicy::read(&args, &command.document, command.questions, document, &remaining)?;
    let limits = command.policy_limits(&args, fixed.limits, &fixed.task, &fixed.options)?;
    let team = (initial.compute.threads > 1).then_some(initial.compute.threads);
    let quote = fixed.corpus_requirements(args.group_width, limits.work, limits.question,
        host_limits(&args, limits, remaining()?), fixed.limits.reduction_reserve_bytes, team).map_err(host_error)?;
    let common = admit_memory(&args, initial, quote)?;
    remaining()?;
    let cancellation = CancellationToken::default();
    let model = crate::candidate_cli::int4::runtime::load_model_with_failure(&engine, &args, common,
        remaining()?, cancellation.clone(), host_error)?;
    let (planner, vocabulary) = fixed.into_planner(&model, limits.source, limits.work, limits.question)?;
    let actual = planner.corpus_requirements(host_limits(&args, limits, remaining()?),
        limits.document.reduction_reserve_bytes, team).map_err(host_error)?;
    if actual != quote { return Err(CandidateError::Identity.into()); }
    let mut snapshot = common.snapshot_pin.map(|_| SnapshotRecord::new("loaded", common.snapshot_need));
    if let Some(path) = &args.save_snapshot {
        let pin = engine.save_int4_snapshot(&model, path.clone(), common.snapshot_budget(false)?,
            RunLimits { max_elapsed: remaining()?, max_checkpoints: args.snapshot_checkpoints,
                cleanup_reserve_bytes: CLEANUP_BYTES }, cancellation.clone()).map_err(host_error)?;
        if pin != model.model_identity().snapshot_pin() { return Err(CandidateError::Identity.into()); }
        snapshot = Some(SnapshotRecord::new("saved", common.snapshot_need));
    }
    remaining()?;
    let identity = model.model_identity();
    let content: String = identity.content_sha256().iter().map(|byte| format!("{byte:02x}")).collect();
    let recipe = format!("{}:group={}", identity.matrix_recipe(), identity.group_width());
    let provenance = Provenance {
        protocol: PROTOCOL, schema_version: 1, scope: "real-source-current-candidate-int4", evidence: "non_authoritative",
        task: command.document.document.kind.name(), source_mode: "complete_document",
        question_source: planner.question_source(), max_question_bytes: limits.question.map(|c| c.max_question_bytes),
        document_mode: generation_mode(limits.document),
        same_model_correlated: true, calibration: SOURCE_SEMANTIC_CALIBRATION,
        evidence_scope: "complete_original_source_for_every_final_claim",
        model_id: "Nanbeige4.2-3B", source_revision: identity.revision(),
        source_root_sha256: identity.source_root_sha256(), model_content_sha256: &content,
        candidate_format: INT4_SOURCE_FORMAT, quant_recipe: &recipe, group_width: identity.group_width(),
        integer_kernel: common.kernel.kind().id(), snapshot,
        compute_schedule: compute::Schedule::for_threads(common.compute.threads),
        input_encoding: input_encoding::reported_policy(planner.document_encoding()),
        document_encoding_limits: planner.encoding_work_limits(),
        population_encoding_limits: planner.limits().max_encoding_work,
    };
    let writer = CandidateWriter::new(output, &provenance, limits.transport.max_output_line_bytes, limits.output_bytes)?;
    let reader: Box<dyn BufRead + Send> = if args.input.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input))
    } else {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES,
            crate::local_io::open_document(&args.input).map_err(|_| CandidateError::Input)?))
    };
    let host = host_limits(&args, limits, remaining()?);
    let reserve = limits.document.reduction_reserve_bytes;
    let summary = match planner {
        PopulationPlanner::Fixed(planner) if common.compute.threads > 1 =>
            engine.corpus_int4_semantic_source_documents_with_threads(&model, planner, vocabulary, host,
                reserve, common.kernel, common.compute.threads, reader, writer, cancellation.clone()),
        PopulationPlanner::Fixed(planner) =>
            engine.corpus_int4_semantic_source_documents(&model, planner, vocabulary, host,
                reserve, common.kernel, reader, writer, cancellation.clone()),
        PopulationPlanner::PerRecord(planner) if common.compute.threads > 1 =>
            engine.corpus_int4_semantic_question_documents_with_threads(&model, planner, vocabulary, host,
                reserve, common.kernel, common.compute.threads, reader, writer, cancellation.clone()),
        PopulationPlanner::PerRecord(planner) =>
            engine.corpus_int4_semantic_question_documents(&model, planner, vocabulary, host,
                reserve, common.kernel, reader, writer, cancellation.clone()),
    }.map_err(host_error)?;
    if let Some(cause) = cancellation.cause() { return Err(cancelled(cause)); }
    remaining()?;
    if summary.failed == 0 { Ok(()) }
    else { Err(Failure::output("semantic_source_document_corpus_items_failed")) }
}

fn host_limits(args: &Int4Args, limits: CorpusLimits, remaining: Duration) -> HostCorpusLimits {
    HostCorpusLimits { native: NativeLimits { context_tokens: args.context_tokens,
        allocator_reserve_bytes: ALLOCATOR_BYTES, run: RunLimits { max_elapsed: remaining,
            max_checkpoints: args.max_checkpoints, cleanup_reserve_bytes: CLEANUP_BYTES } },
        transport: limits.transport, preparation_reserve_bytes: limits.document.common.preparation_bytes,
        io_reserve_bytes: limits.io_bytes }
}
fn admit_memory(args: &Int4Args, mut common: Int4Limits, quote: Int4SourceSemanticCorpusRequirements)
    -> Result<Int4Limits, Failure> {
    if quote.native != common.native || quote.team_workspace_bytes != common.compute.workspace_bytes {
        return Err(CandidateError::Identity.into());
    }
    let loading = if common.snapshot_pin.is_some() { common.snapshot_need.scratch_bytes }
        else { sum(&[common.source_preparation_bytes, common.load.scratch_payload_bytes])? };
    let saving = if args.save_snapshot.is_some() { common.snapshot_need.scratch_bytes } else { 0 };
    common.minimum_memory_bytes = sum(&[common.preparation_bytes, common.load.weight_payload_bytes,
        ALLOCATOR_BYTES, loading.max(saving).max(quote.total_bytes().map_err(host_error)?), CLEANUP_BYTES])?;
    if common.minimum_memory_bytes > common.memory_bytes { return Err(CandidateError::Memory.into()); }
    Ok(common)
}
fn generation_mode(limits: source_map::MapLimits) -> &'static str {
    if limits.question_hierarchy.is_some() { "question_hierarchy" }
    else if limits.question_synthesis.is_some() { "question_synthesis" }
    else if limits.hierarchy.is_some() { "summary_hierarchy" }
    else if limits.synthesis.is_some() { "summary_synthesis" }
    else { "summary_exact_union" }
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
    task: &'static str, source_mode: &'static str, document_mode: &'static str,
    question_source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")] max_question_bytes: Option<usize>,
    same_model_correlated: bool, calibration: &'static str, evidence_scope: &'static str,
    model_id: &'static str, source_revision: &'a str, source_root_sha256: &'a str, model_content_sha256: &'a str,
    candidate_format: &'static str, quant_recipe: &'a str, group_width: usize, integer_kernel: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")] snapshot: Option<SnapshotRecord>,
    #[serde(skip_serializing_if = "Option::is_none")] compute_schedule: Option<compute::Schedule>,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] document_encoding_limits: Option<SafeBpeWorkLimits>,
    #[serde(skip_serializing_if = "Option::is_none")] population_encoding_limits: Option<SafeBpeWorkLimits>,
}
