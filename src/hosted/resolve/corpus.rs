//! Complete raw-document epochs on one resident INT8 model and native context.
//! Flush changes the snapshot, never the invocation's work or tokenizer ledger.
use super::*;
use std::{io::{BufRead, Write}, time::Instant};
use serde::Serialize;
use crate::{canonjson,
    corpus::{entities::{EntityDocument, EntityVerificationWork},
        entities_int8::{self, Int8EntityConfig, Int8EntityError, Int8EntityRun, PreparedInt8EntityCorpus,
            long::{self, Int8DocumentEntityConfig, Int8DocumentEntityRun, PreparedInt8DocumentEntityCorpus}},
        entity_stream::{self, EntitySnapshotProcessor, EntityStreamError, EntityStreamLimits,
            EntityStreamSummary, ENTITY_STREAM_PROTOCOL}},
    native_engine::{decode::DecodeCancellationKind, portable_int8::ProjectionWork, simd::Int8Kernel,
        strict_int8::{CurrentCandidateInt8Model, Int8Work, StrictInt8Engine, projection::Int8ProjectionExecutor}},
    tasks::{mapreduce::ChunkLimits, source_planning::SourceTaskPlanner},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::GroundingBudget};

const FOOTER_BYTES: u64 = 16_384;

/// Graph and transport snapshot caps bound one complete epoch. Native, mask,
/// grounding, tokenizer, input/output, checkpoint and deadline allowances are
/// nonrenewable for the entire invocation. The supplied planners are retained,
/// never forked into fresh tokenizer ledgers after a flush.
pub struct Int8EntityCorpusHostConfig {
    pub source_identity: ExecutionIdentity,
    pub resolution_identity: ExecutionIdentity,
    pub task: Int8EntityConfig,
    pub chunks: Option<ChunkLimits>,
    pub max_snapshot_chunks: usize,
    pub transport: EntityStreamLimits,
    pub native: NativeLimits,
    pub preparation_reserve_bytes: u64,
    pub graph_reserve_bytes: u64,
    pub io_reserve_bytes: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8EntityCorpusHostRequirements {
    pub retained_bytes: u64, pub temporary_bytes: u64, pub output_bytes: u64,
    pub kv_bytes: u64, pub scratch_bytes: u64, pub cleanup_bytes: u64,
    native: Int8MemoryRequirement, input_payload_bytes: u64,
}
impl Int8EntityCorpusHostRequirements {
    /// Pure coordinator quote, usable before private policy/source/model IO.
    /// Add both planner encoding workspaces and any persistent team workspace;
    /// the execution boundary reserves those independently before reader IO.
    #[allow(clippy::too_many_arguments)]
    pub fn for_config(task: &Int8EntityConfig, chunks: Option<ChunkLimits>, max_chunks: usize,
        transport: EntityStreamLimits, native: NativeLimits, preparation: u64, graph: u64,
        io: u64, prefill: Option<Int8PrefillLimits>) -> Result<Self, HostedError> {
        entity_stream::validate::<HostedError>(transport)
            .map_err(|_| HostedError::Limits("INT8 entity corpus transport"))?;
        task.ner.validate().map_err(|_| HostedError::Limits("INT8 entity NER policy"))?;
        task.ner_budget.validate().map_err(|_| HostedError::Limits("INT8 entity NER budget"))?;
        task.source_planning.validate().map_err(|_| HostedError::Limits("INT8 entity source planning"))?;
        task.graph.validate(task.resolution).map_err(|error| entity_error(error.into()))?;
        let required = requirements(native)?;
        if preparation == 0 || graph == 0 || io == 0 || native.allocator_reserve_bytes == 0
            || transport.max_output_bytes <= FOOTER_BYTES || transport.max_documents > task.graph.max_documents
            || transport.max_corpus_bytes > task.graph.max_input_bytes
            || transport.max_document_bytes > task.source_planning.max_input_bytes
            || task.source_planning.max_context_tokens > native.context_tokens
            || task.scoring.planning.max_context_tokens > native.context_tokens
            || required.kv_bytes > task.ner_budget.max_kv_bytes
            || required.kv_bytes > task.scoring.planning.per_head.max_kv_bytes
            || !(1..=64 * 1024 * 1024).contains(&task.max_result_bytes)
            || task.masks.max_visits_per_item == 0 || task.masks.per_mask.max_trie_node_visits == 0
            || task.masks.per_mask.checkpoint_interval_nodes == 0 {
            return Err(HostedError::Limits("INT8 entity corpus complete geometry"));
        }
        match chunks {
            Some(chunks) => {
                chunks.effective_token_limit().map_err(|_| HostedError::Limits("INT8 entity chunk geometry"))?;
                if !(1..=256).contains(&chunks.max_chunks) || !(1..=16_384).contains(&max_chunks)
                    || chunks.max_input_bytes < transport.max_document_bytes
                    || chunks.max_chunk_bytes > task.source_planning.max_input_bytes
                    || chunks.context_tokens > task.source_planning.max_context_tokens {
                    return Err(HostedError::Limits("INT8 entity chunk capacities"));
                }
            }
            None if max_chunks != 0 => return Err(HostedError::Limits("INT8 entity unexpected chunk capacity")),
            None => {}
        }
        // Incoming originals remain outside the worker callback while the
        // consuming task owns exact preparation copies. ID indexes, witnesses,
        // Vec slack and hostile bounded JSON trees are all separately priced.
        let input_payload_bytes = sum(&[product(transport.max_corpus_bytes as u64, 4)?,
            product(transport.max_documents as u64, 1024)?, product(max_chunks as u64, 256)?])?;
        let result = Self {
            retained_bytes: sum(&[input_payload_bytes, product(transport.max_line_bytes as u64, 32)?, preparation, io])?,
            temporary_bytes: sum(&[graph, product(task.ner_budget.max_output_bytes, 4)?,
                product(u64::from(task.ner_budget.max_output_tokens), 8)?])?,
            output_bytes: sum(&[output_reserve((transport.max_output_line_bytes as u64).max(task.max_result_bytes as u64))?,
                output_reserve(FOOTER_BYTES)?])?,
            kv_bytes: required.kv_bytes,
            scratch_bytes: crate::hosted::scored::scoring_scratch(sum(&[required.rope_bytes,
                required.scratch_payload_bound, native.allocator_reserve_bytes])?, prefill)?,
            cleanup_bytes: native.run.cleanup_reserve_bytes, native: required, input_payload_bytes,
        };
        result.total_bytes()?; Ok(result)
    }
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.retained_bytes, self.temporary_bytes, self.output_bytes,
            self.kv_bytes, self.scratch_bytes, self.cleanup_bytes])
    }
}
impl Int8EntityCorpusHostConfig {
    pub fn requirements(&self, prefill: Option<Int8PrefillLimits>) -> Result<Int8EntityCorpusHostRequirements, HostedError> {
        Int8EntityCorpusHostRequirements::for_config(&self.task, self.chunks, self.max_snapshot_chunks,
            self.transport, self.native, self.preparation_reserve_bytes, self.graph_reserve_bytes,
            self.io_reserve_bytes, prefill)
    }
}
fn product(a: u64, b: u64) -> Result<u64, HostedError> {
    a.checked_mul(b).ok_or(HostedError::Limits("INT8 entity corpus memory arithmetic"))
}
fn output_reserve(bytes: u64) -> Result<u64, HostedError> { sum(&[product(bytes, 4)?, 4096]) }

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Int8EntityCorpusSummary {
    pub transport: EntityStreamSummary,
    pub reserved_model_work: Int8Work, pub model_work: Int8Work,
    pub reserved_mask_node_visits: u64, pub mask_node_visits: u64,
    pub verification_used: EntityVerificationWork,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_encoding_work: Option<Int8EntityCorpusEncodingWork>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute: Option<Int8ComputeReceipt>,
}
/// Actual complete-invocation counters for the two separately bounded phases.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Int8EntityCorpusEncodingWork { pub ner: SafeBpeWork, pub resolution: SafeBpeWork }

pub enum Int8EntityCorpusError {
    Host(HostedError), Transport(EntityStreamError<HostedError>), OutputIo, Completion,
}
impl fmt::Display for Int8EntityCorpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Host(_) => "INT8 entity corpus host or native execution refused",
            Self::Transport(_) => "INT8 entity corpus input, epoch or delivery refused",
            Self::OutputIo => "INT8 entity corpus terminal delivery is unknown",
            Self::Completion => "INT8 entity corpus terminal completion refused",
        })
    }
}
impl fmt::Debug for Int8EntityCorpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8EntityCorpusError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Host(e) => Some(e), Self::Transport(e) => Some(e), _ => None }
    }
}
impl From<HostedError> for Int8EntityCorpusError { fn from(error: HostedError) -> Self { Self::Host(error) } }
impl Int8EntityCorpusError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> {
        match self {
            Self::Host(error) | Self::Transport(EntityStreamError::Handler(error)) => host_cancellation(error),
            Self::Transport(EntityStreamError::Resolution(ResolveError::Cancelled(cause))) => Some(*cause),
            _ => None,
        }
    }
}
fn host_cancellation(error: &HostedError) -> Option<DecodeCancellationKind> {
    match error {
        HostedError::Stopped { stop, .. } => Some(stop.kind),
        HostedError::Join { physical_error, .. } | HostedError::Scope { physical_error, .. } =>
            physical_error.as_deref().and_then(host_cancellation),
        HostedError::Resolution(error) => error.cancellation(),
        HostedError::Source(error) => error.cancellation(),
        HostedError::Native(StrictInt8Error::Cancelled(cause)) => Some(*cause),
        _ => None,
    }
}

#[derive(Clone, Serialize)]
struct EncodingPolicy {
    scope: &'static str, ner: UntrustedEncoding, ner_limits: Option<SafeBpeWorkLimits>,
    resolution: UntrustedEncoding, resolution_limits: Option<SafeBpeWorkLimits>,
}
#[derive(Clone, Serialize)]
struct Provenance {
    scope: &'static str, evidence: &'static str, task: &'static str,
    model_id: String, source_revision: String, logical_model_sha256: String, quant_recipe: String,
    cluster_scope: &'static str, chunked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<EncodingPolicy>,
}
impl Provenance {
    fn new(model: &ArtifactIdentity, config: &Int8EntityCorpusHostConfig, prefill: Option<Int8PrefillLimits>,
        source: &SourceTaskPlanner, resolver: &ResolutionPlanner) -> Self {
        let compact = source.document_encoding() != &UntrustedEncoding::ByteFallback
            || resolver.document_encoding() != &UntrustedEncoding::ByteFallback;
        Self { scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: "resolve-corpus",
            model_id: model.model_id.clone(), source_revision: model.revision.clone(),
            logical_model_sha256: model.logical_model_sha256.clone(), quant_recipe: model.recipe_id.clone(),
            cluster_scope: "epoch_local", chunked: config.chunks.is_some(), prefill_rows: prefill.map(|p| p.max_batch_rows),
            input_encoding: compact.then(|| EncodingPolicy { scope: "separate_nonrenewable_invocation_phase_allowances",
                ner: source.document_encoding().clone(), ner_limits: source.map_document_encoding_limits(),
                resolution: resolver.document_encoding().clone(), resolution_limits: resolver.document_encoding_limits() }) }
    }
}
#[derive(Serialize)]
#[serde(untagged)]
enum EntityOutput { Snapshot(Int8EntityRun), Document(Int8DocumentEntityRun) }
impl EntityOutput {
    fn run(&self) -> &Int8EntityRun {
        match self { Self::Snapshot(run) => run, Self::Document(run) => &run.output }
    }
}
#[derive(Serialize)]
struct EpochResult { #[serde(flatten)] provenance: Provenance, output: EntityOutput }

struct Input<R, W> {
    reader: R, writer: Option<W>, source: Arc<SourceTaskPlanner>, resolver: Arc<ResolutionPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: Int8EntityCorpusHostConfig,
    // Incoming original allocation stays owned outside the team callback on
    // errors/unwind. Replace only when a fully delivered epoch admits the next.
    current_documents: Vec<EntityDocument>,
}
struct Admission<R, W> {
    input: Option<Charged<Input<R, W>>>, native: TeamNativeClaims,
    _temporary: Pending, output: Arc<CommittedMemory>, _lease: EngineLease,
}
struct Completed<W> {
    writer: W, summary: Int8EntityCorpusSummary, provenance: Provenance,
    max_output_bytes: u64, deadline: Instant, cancellation: CancellationToken,
}
/// Obtained only after physical completion. The writer and output admission
/// remain owned until the single final write and flush have been acknowledged.
pub struct HostedInt8EntityCorpus<W> { completed: Charged<Completed<W>>, _output: Arc<CommittedMemory> }
impl<W: Write> HostedInt8EntityCorpus<W> {
    pub fn summary(&self) -> &Int8EntityCorpusSummary { &self.completed.value.summary }
    pub fn finish(mut self) -> Result<Int8EntityCorpusSummary, Int8EntityCorpusError> {
        finish_completed(&mut self.completed.value)
    }
}
fn terminal_checkpoint(deadline: Instant, cancellation: &CancellationToken) -> Result<(), Int8EntityCorpusError> {
    match cancellation.cause().or_else(|| (Instant::now() >= deadline).then_some(DecodeCancellationKind::Deadline)) {
        Some(kind) => Err(HostedError::Stopped { stop: RunStop { kind, runtime_reason: None,
            runtime_checkpoint_error: None }, task_error: None }.into()),
        None => Ok(()),
    }
}
fn finish_completed<W: Write>(completed: &mut Completed<W>) -> Result<Int8EntityCorpusSummary, Int8EntityCorpusError> {
    terminal_checkpoint(completed.deadline, &completed.cancellation)?;
    let bytes = footer_bytes(&completed.provenance, &completed.summary, completed.max_output_bytes)?;
    terminal_checkpoint(completed.deadline, &completed.cancellation)?;
    let delivered = completed.writer.write_all(&bytes).and_then(|_| completed.writer.flush());
    terminal_checkpoint(completed.deadline, &completed.cancellation)?;
    delivered.map_err(|_| Int8EntityCorpusError::OutputIo)?;
    Ok(completed.summary)
}
fn footer_bytes(provenance: &Provenance, summary: &Int8EntityCorpusSummary, cap: u64)
    -> Result<Vec<u8>, Int8EntityCorpusError> {
    #[derive(Serialize)]
    struct Footer<'a> { protocol: &'static str, schema_version: u32, event: &'static str,
        epoch: u64, through_request_seq: u64, eof: bool, provenance: &'a Provenance, summary: &'a Int8EntityCorpusSummary }
    let footer = Footer { protocol: ENTITY_STREAM_PROTOCOL, schema_version: 1, event: "run_complete",
        epoch: summary.transport.snapshots, through_request_seq: summary.transport.records, eof: true, provenance, summary };
    let mut counter = ByteCounter { remaining: FOOTER_BYTES - 1 };
    serde_json::to_writer(&mut counter, &footer).map_err(|_| Int8EntityCorpusError::Completion)?;
    let mut bytes = canonjson::canonical_bytes(&footer).map_err(|_| Int8EntityCorpusError::Completion)?;
    if bytes.len() as u64 >= FOOTER_BYTES { return Err(Int8EntityCorpusError::Completion); }
    bytes.try_reserve_exact(1).map_err(|_| Int8EntityCorpusError::Completion)?; bytes.push(b'\n');
    if summary.transport.output_bytes.checked_add(bytes.len() as u64).is_none_or(|total| total > cap) {
        return Err(Int8EntityCorpusError::Completion);
    }
    Ok(bytes)
}
struct ByteCounter { remaining: u64 }
impl Write for ByteCounter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.remaining = self.remaining.checked_sub(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("INT8 entity corpus terminal capacity"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

impl NlpEngine {
    /// One resident context and optional persistent team span every NER chunk,
    /// both pair orders and every epoch. Explicit flush produces an empty epoch
    /// too; EOF completes only a nonempty tail. Clusters are always epoch-local.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_entity_corpus_scheduled<R, W>(&self, model: &ResidentInt8,
        source: Arc<SourceTaskPlanner>, resolver: Arc<ResolutionPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: Int8EntityCorpusHostConfig, prefill: Option<Int8PrefillLimits>, team: Option<(Int8Kernel, usize)>,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<HostedInt8EntityCorpus<W>, Int8EntityCorpusError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        match team {
            None => dispatch::preflight(self, config.native.run)?,
            Some((_, width)) => dispatch::preflight_int8_team(self, config.native.run, width)?,
        }
        self.check_resident_domain(model)?;
        check_model_identity(model.artifact_identity(), &config.source_identity)?;
        check_model_identity(model.artifact_identity(), &config.resolution_identity)?;
        let mut required = config.requirements(prefill)?;
        required.retained_bytes = sum(&[required.retained_bytes,
            source.map_document_encoding_workspace_bytes().map_err(|error| HostedError::Source(error.into()))?,
            resolver.document_encoding_workspace_bytes().map_err(|error| HostedError::Resolution(error.into()))?])?;
        let rows = prefill.map_or(1, |limits| limits.max_batch_rows);
        if let Some((_, width)) = team {
            sum(&[required.total_bytes()?, dispatch::int8_prefill_team_workspace_bytes(width, rows)?])?;
        }
        let run = config.native.run;
        let deadline = Instant::now().checked_add(run.max_elapsed).ok_or(HostedError::Limits("deadline arithmetic"))?;
        let terminal_cancellation = cancellation.clone();
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.retained_bytes)?,
            || Ok(Input { reader, writer: Some(writer), source, resolver, vocabulary, config, current_documents: Vec::new() }))?;
        let temporary = Pending::reserve(&lease, MemoryClass::JobBuffers, required.temporary_bytes)?;
        let output = Arc::new(Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_bytes)?.commit()?);
        let native = TeamNativeClaims::reserve(&lease, required.native, required.scratch_bytes)?;
        let mut admission = Admission { input: Some(input), native, _temporary: temporary, output, _lease: lease };
        let complete = match team {
            None => {
                let model = model.clone();
                dispatch::run(self, run, cancellation, move |control| {
                    let stream = execute_stream(&model.inner.loaded.value, &mut admission, required, prefill, None, control)?;
                    complete_stream(stream, &mut admission, deadline, terminal_cancellation)
                })?
            }
            Some((kernel, width)) => dispatch::run_int8_prefill_team_with_finalize(self, run, cancellation,
                model.clone(), width, kernel, rows, admission,
                move |model, admission, control, team| {
                    let mut stream = execute_stream(model, admission, required, prefill, Some(team), control)?;
                    if let Ok((summary, _)) = &mut stream { summary.compute = Some(team.stats().into()); }
                    Ok(stream)
                }, move |stream, admission, _control| complete_stream(stream, admission, deadline, terminal_cancellation))?,
        };
        complete.map_err(Int8EntityCorpusError::Transport)
    }
}
type StreamCompletion = Result<(Int8EntityCorpusSummary, Provenance), EntityStreamError<HostedError>>;
fn complete_stream<R, W>(stream: StreamCompletion, admission: &mut Admission<R, W>, deadline: Instant,
    cancellation: CancellationToken) -> Result<Result<HostedInt8EntityCorpus<W>, EntityStreamError<HostedError>>, HostedError> {
    let (summary, provenance) = match stream { Ok(value) => value, Err(error) => return Ok(Err(error)) };
    let mut input = admission.input.take().ok_or(HostedError::CompletionMissing)?;
    let completed = Completed { writer: input.value.writer.take().ok_or(HostedError::CompletionMissing)?, summary,
        provenance, max_output_bytes: input.value.config.transport.max_output_bytes, deadline, cancellation };
    drop(input.value);
    Ok(Ok(HostedInt8EntityCorpus { completed: Charged { value: completed, _memory: input._memory },
        _output: Arc::clone(&admission.output) }))
}
fn execute_stream<'m, R: BufRead, W: Write>(model: &'m CurrentCandidateInt8Model,
    admission: &mut Admission<R, W>, required: Int8EntityCorpusHostRequirements, prefill: Option<Int8PrefillLimits>,
    projection: Option<&'m mut (dyn Int8ProjectionExecutor + 'm)>, control: &mut RunControl)
    -> Result<StreamCompletion, HostedError> {
    let input = &mut admission.input.as_mut().ok_or(HostedError::CompletionMissing)?.value;
    // Authenticate both planners, policies and chunk geometry even for an
    // empty stream, before consuming a byte from its reader.
    drop(prepare(Vec::new(), &input.source, &input.resolver, &input.config, input.config.task.clone(), prefill, control)?);
    let provenance = Provenance::new(model.artifact_identity(), &input.config, prefill, &input.source, &input.resolver);
    let mut processor = Processor { model, engine: None, projection, native: &mut admission.native,
        source: Arc::clone(&input.source), resolver: Arc::clone(&input.resolver), vocabulary: Arc::clone(&input.vocabulary),
        config: &input.config, required, prefill, originals: &mut input.current_documents,
        output: Arc::clone(&admission.output), provenance: provenance.clone(), ledger: Ledger::new(&input.config.task) };
    let mut transport = input.config.transport; transport.max_output_bytes -= FOOTER_BYTES;
    let result = entity_stream::run_ndjson(&mut input.reader,
        input.writer.as_mut().ok_or(HostedError::CompletionMissing)?, &mut processor, transport, control);
    let mut summary = processor.ledger.summary;
    // Engine releases its exclusive executor borrow; all native/output/input
    // claims and the current original epoch stay in dispatcher-owned admission.
    drop(processor);
    summary.input_encoding_work = encoding_work(&input.source, &input.resolver)?;
    match result {
        Err(EntityStreamError::Handler(error)) => Err(error),
        Err(EntityStreamError::Resolution(ResolveError::Cancelled(cause))) => Err(entity_error(ResolveError::Cancelled(cause).into())),
        Err(error) => Ok(Err(error)),
        Ok(transport) => Ok(Ok((Int8EntityCorpusSummary { transport, ..summary }, provenance))),
    }
}
fn encoding_work(source: &SourceTaskPlanner, resolver: &ResolutionPlanner)
    -> Result<Option<Int8EntityCorpusEncodingWork>, HostedError> {
    let ner = source.map_document_encoding_work().map_err(|error| HostedError::Source(error.into()))?;
    let resolution = resolver.document_encoding_work().map_err(|error| HostedError::Resolution(error.into()))?;
    Ok((ner.is_some() || resolution.is_some()).then(|| Int8EntityCorpusEncodingWork {
        ner: ner.unwrap_or_default(), resolution: resolution.unwrap_or_default() }))
}

enum Prepared { Snapshot(PreparedInt8EntityCorpus), Document(PreparedInt8DocumentEntityCorpus) }
impl Prepared {
    fn facts(&self) -> (usize, Int8Work, u64, usize, Result<u64, Int8EntityError>) {
        match self {
            Self::Snapshot(p) => (p.document_count(), p.ner_reserved_work(), p.reserved_mask_visits(),
                p.required_ner_context_tokens(), p.retained_input_bytes()),
            Self::Document(p) => (p.document_count(), p.ner_reserved_work(), p.reserved_mask_visits(),
                p.required_ner_context_tokens(), p.retained_input_bytes()),
        }
    }
    fn execute<C: DecodeStepControl>(self, engine: Option<&mut StrictInt8Engine<'_>>, vocabulary: &ExtractionVocabulary,
        control: &mut C) -> Result<EntityOutput, Int8EntityError> {
        match (self, engine) {
            (Self::Snapshot(p), Some(engine)) => p.execute_with_control(engine, vocabulary, control).map(EntityOutput::Snapshot),
            (Self::Snapshot(p), None) => p.finalize_without_model(control).map(EntityOutput::Snapshot),
            (Self::Document(p), Some(engine)) => p.execute_with_control(engine, vocabulary, control).map(EntityOutput::Document),
            (Self::Document(p), None) => p.finalize_without_model(control).map(EntityOutput::Document),
        }
    }
}
fn prepare<C: DecodeStepControl>(documents: Vec<EntityDocument>, source: &Arc<SourceTaskPlanner>, resolver: &Arc<ResolutionPlanner>,
    config: &Int8EntityCorpusHostConfig, task: Int8EntityConfig, prefill: Option<Int8PrefillLimits>, control: &mut C)
    -> Result<Prepared, HostedError> {
    match config.chunks {
        None => {
            let p = entities_int8::prepare_int8_entities(documents, Arc::clone(source), config.source_identity.clone(),
                Arc::clone(resolver), config.resolution_identity.clone(), task, control).map_err(entity_error)?;
            Ok(Prepared::Snapshot(match prefill { Some(limits) => p.with_layer_major_prefill(limits).map_err(entity_error)?, None => p }))
        }
        Some(chunks) => {
            let p = long::prepare_int8_document_entities(documents, Arc::clone(source), config.source_identity.clone(),
                Arc::clone(resolver), config.resolution_identity.clone(), Int8DocumentEntityConfig { entities: task,
                    chunks, max_snapshot_chunks: config.max_snapshot_chunks }, control).map_err(entity_error)?;
            Ok(Prepared::Document(match prefill { Some(limits) => p.with_layer_major_prefill(limits).map_err(entity_error)?, None => p }))
        }
    }
}
struct Processor<'p, 'm> {
    model: &'m CurrentCandidateInt8Model, engine: Option<StrictInt8Engine<'m>>,
    projection: Option<&'m mut (dyn Int8ProjectionExecutor + 'm)>, native: &'p mut TeamNativeClaims,
    source: Arc<SourceTaskPlanner>, resolver: Arc<ResolutionPlanner>, vocabulary: Arc<ExtractionVocabulary>,
    config: &'p Int8EntityCorpusHostConfig, required: Int8EntityCorpusHostRequirements,
    prefill: Option<Int8PrefillLimits>, originals: &'p mut Vec<EntityDocument>,
    output: Arc<CommittedMemory>, provenance: Provenance, ledger: Ledger,
}
impl EntitySnapshotProcessor for Processor<'_, '_> {
    type Output = GuardedOutput<EpochResult, Arc<CommittedMemory>>;
    type Error = HostedError;
    fn execute_snapshot<C: DecodeStepControl>(&mut self, documents: Vec<EntityDocument>, control: &mut C)
        -> Result<Self::Output, Self::Error> {
        let remaining = self.ledger.begin().map_err(entity_error)?;
        *self.originals = documents;
        let empty = self.originals.is_empty();
        let task = narrowed_task(&self.config.task, remaining, empty).map_err(entity_error)?;
        let copies = copy_documents(self.originals, control)?;
        let prepared = prepare(copies, &self.source, &self.resolver, self.config, task, self.prefill, control)?;
        let (documents, ner, masks, context, retained) = prepared.facts();
        if context > self.config.native.context_tokens || retained.map_err(entity_error)? > self.required.input_payload_bytes {
            return Err(HostedError::Limits("INT8 entity retained snapshot or context"));
        }
        if !empty && self.engine.is_none() {
            let mut engine = self.model.engine(self.config.native.context_tokens, memory_budget(self.required.native))
                .map_err(HostedError::Model)?;
            if let Some(projection) = self.projection.take() {
                engine = engine.with_kernel(crate::native_engine::simd::Int8Kernel::detect(projection.kernel_kind())
                    .map_err(|_| HostedError::Limits("INT8 entity worker kernel"))?)
                    .with_projection_executor(projection).map_err(HostedError::Native)?;
            }
            self.native.commit()?; self.engine = Some(engine);
        }
        let output = prepared.execute(if empty { None } else { self.engine.as_mut() }, &self.vocabulary, control)
            .map_err(entity_error)?;
        if self.engine.as_ref().is_some_and(|engine| engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0)) {
            return Err(entity_error(Int8EntityError::Accounting));
        }
        let result = output.run();
        if result.schema_version != 1 || result.execution != entities_int8::INT8_ENTITY_EXECUTION
            || result.documents.len() != documents || result.resolution.result.document_count != documents
            || result.ner_reserved_work != ner || result.reserved_mask_node_visits != masks
            || result.reserved_model_work != ner.checked_add(result.resolution.planned_model_work).map_err(|_| entity_error(Int8EntityError::Accounting))?
            || result.model_work != result.ner_model_work.checked_add(result.resolution.model_work).map_err(|_| entity_error(Int8EntityError::Accounting))? {
            return Err(entity_error(Int8EntityError::Accounting));
        }
        self.ledger.complete(Charge { reserved: result.reserved_model_work, actual: result.model_work,
            scoring: result.resolution.planned_model_work, masks_reserved: masks,
            masks_actual: result.mask_node_visit_charge, verification: result.verification_used }).map_err(entity_error)?;
        Ok(GuardedOutput::new(EpochResult { provenance: self.provenance.clone(), output }, Arc::clone(&self.output)))
    }
    fn acknowledge_snapshot(&mut self) -> Result<(), Self::Error> { self.ledger.acknowledge().map_err(entity_error) }
    fn abandon_snapshot(&mut self) { self.ledger.state = State::Failed; }
}
fn copy_documents<C: DecodeStepControl>(documents: &[EntityDocument], control: &mut C) -> Result<Vec<EntityDocument>, HostedError> {
    let mut copies = Vec::new(); copies.try_reserve_exact(documents.len()).map_err(|_| entity_error(Int8EntityError::Allocation))?;
    for document in documents {
        if let Some(cause) = control.prefill_checkpoint(0) { return Err(entity_error(ResolveError::Cancelled(cause).into())); }
        let copy = |text: &str| -> Result<String, HostedError> {
            let mut value = String::new(); value.try_reserve_exact(text.len()).map_err(|_| entity_error(Int8EntityError::Allocation))?;
            value.push_str(text); Ok(value)
        };
        copies.push(EntityDocument { id: copy(&document.id)?, text: copy(&document.text)? });
    }
    Ok(copies)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State { Ready, Running, AwaitingDelivery, Failed }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Allowance { work: Int8Work, scoring: Int8Work, masks: u64, verification: GroundingBudget }
#[derive(Clone, Copy)]
struct Charge { reserved: Int8Work, actual: Int8Work, scoring: Int8Work,
    masks_reserved: u64, masks_actual: u64, verification: EntityVerificationWork }
struct Ledger { remaining: Allowance, state: State, summary: Int8EntityCorpusSummary }
impl Ledger {
    fn new(task: &Int8EntityConfig) -> Self {
        Self { remaining: Allowance { work: task.max_model_work, scoring: task.scoring.max_model_work,
            masks: task.masks.max_visits_per_run, verification: task.verification },
            state: State::Ready, summary: Int8EntityCorpusSummary::default() }
    }
    fn begin(&mut self) -> Result<Allowance, Int8EntityError> {
        if self.state != State::Ready { self.state = State::Failed; return Err(Int8EntityError::Accounting); }
        self.state = State::Running; Ok(self.remaining)
    }
    fn complete(&mut self, charge: Charge) -> Result<(), Int8EntityError> {
        if std::mem::replace(&mut self.state, State::Failed) != State::Running { return Err(Int8EntityError::Accounting); }
        subtract_work(charge.reserved, charge.actual)?;
        if charge.masks_actual > charge.masks_reserved { return Err(Int8EntityError::Accounting); }
        let sub = |a: u64, b: u64| a.checked_sub(b).ok_or(Int8EntityError::WorkBudget);
        let add = |a: u64, b: u64| a.checked_add(b).ok_or(Int8EntityError::Accounting);
        let v = self.remaining.verification;
        let next = Allowance { work: subtract_work(self.remaining.work, charge.reserved)?,
            scoring: subtract_work(self.remaining.scoring, charge.scoring)?, masks: sub(self.remaining.masks, charge.masks_reserved)?,
            verification: GroundingBudget {
                max_fields: v.max_fields.checked_sub(charge.verification.fields).ok_or(Int8EntityError::WorkBudget)?,
                max_matches: v.max_matches.checked_sub(charge.verification.matches).ok_or(Int8EntityError::WorkBudget)?,
                max_scan_steps: sub(v.max_scan_steps, charge.verification.scan_steps)? } };
        let previous = self.summary;
        let summary = Int8EntityCorpusSummary { transport: previous.transport,
            reserved_model_work: previous.reserved_model_work.checked_add(charge.reserved)?,
            model_work: previous.model_work.checked_add(charge.actual)?,
            reserved_mask_node_visits: add(previous.reserved_mask_node_visits, charge.masks_reserved)?,
            mask_node_visits: add(previous.mask_node_visits, charge.masks_actual)?,
            verification_used: EntityVerificationWork {
                fields: previous.verification_used.fields.checked_add(charge.verification.fields).ok_or(Int8EntityError::Accounting)?,
                matches: previous.verification_used.matches.checked_add(charge.verification.matches).ok_or(Int8EntityError::Accounting)?,
                scan_steps: add(previous.verification_used.scan_steps, charge.verification.scan_steps)? },
            input_encoding_work: previous.input_encoding_work, compute: previous.compute };
        self.remaining = next; self.summary = summary; self.state = State::AwaitingDelivery; Ok(())
    }
    fn acknowledge(&mut self) -> Result<(), Int8EntityError> {
        if std::mem::replace(&mut self.state, State::Failed) != State::AwaitingDelivery { return Err(Int8EntityError::Accounting); }
        self.state = State::Ready; Ok(())
    }
}
fn subtract_work(a: Int8Work, b: Int8Work) -> Result<Int8Work, Int8EntityError> {
    let sub = |a: u64, b: u64| a.checked_sub(b).ok_or(Int8EntityError::WorkBudget);
    Ok(Int8Work { forward_positions: sub(a.forward_positions, b.forward_positions)?,
        projected_logits: sub(a.projected_logits, b.projected_logits)?, attention_pairs: sub(a.attention_pairs, b.attention_pairs)?,
        projections: ProjectionWork { dot_products: sub(a.projections.dot_products, b.projections.dot_products)?,
            multiply_accumulates: sub(a.projections.multiply_accumulates, b.projections.multiply_accumulates)? } })
}
fn narrowed_task(base: &Int8EntityConfig, remaining: Allowance, empty: bool) -> Result<Int8EntityConfig, Int8EntityError> {
    let mut task = base.clone(); task.max_model_work = remaining.work; task.scoring.max_model_work = remaining.scoring;
    task.masks.max_visits_per_run = remaining.masks; task.verification = remaining.verification;
    if empty {
        task.verification.max_fields = task.verification.max_fields.max(1);
        task.verification.max_matches = task.verification.max_matches.max(1);
        task.verification.max_scan_steps = task.verification.max_scan_steps.max(1);
    } else if task.verification.max_fields == 0 || task.verification.max_matches == 0 || task.verification.max_scan_steps == 0 {
        return Err(Int8EntityError::WorkBudget);
    }
    Ok(task)
}
fn entity_error(error: Int8EntityError) -> HostedError {
    match error {
        Int8EntityError::Source(error) => HostedError::Source(error),
        Int8EntityError::Resolution(error) => HostedError::Resolution(error),
        Int8EntityError::Graph(error) => HostedError::Resolution(error.into()),
        Int8EntityError::Native(error) => HostedError::Native(error),
        Int8EntityError::Identity => HostedError::ModelIdentity,
        Int8EntityError::WorkBudget => HostedError::Resolution(Int8ResolveError::WorkBudget),
        Int8EntityError::Accounting => HostedError::CompletionMissing,
        Int8EntityError::InvalidInput => HostedError::Limits("entity original input"),
        Int8EntityError::InvalidLimits => HostedError::Limits("entity configured limits"),
        Int8EntityError::Allocation => HostedError::Limits("entity allocation refused"),
    }
}

#[cfg(test)] mod tests;
