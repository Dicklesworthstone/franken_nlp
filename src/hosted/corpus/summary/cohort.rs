//! Resident complete-document summaries with selected-row discovery cohorts.
//! No scalar engine remains allocated while a discovery window is live.
use super::*;
use crate::{
    batch::source::quantized::summary::{
        cohort::{Int8SummaryDocumentCohortBatchPlanner, NativeInt8SummaryDocumentCohortBatch},
        memory::Int8SummaryDocumentCohortMemoryRequirement,
    },
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
        strict_int8::{CurrentCandidateInt8Model, projection::Int8ProjectionExecutor}},
    tasks::source_planning::quantized::long::cohort::{
        Int8SourceMapCohortRequirement, COHORT_ENVELOPE_BYTES,
    },
};

/// The complete simultaneous population peak. Discovery and continuation use
/// the componentwise native maximum; their engines are never retained together.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentCohortCorpusRequirements {
    pub document: Int8SummaryDocumentMemoryRequirement,
    pub cohort: Int8SourceMapCohortRequirement,
    pub team_workspace_bytes: u64,
}
impl Int8SummaryDocumentCohortCorpusRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        Int8SummaryDocumentCorpusRequirements { document: self.document,
            team_workspace_bytes: self.team_workspace_bytes }.total_bytes()
    }
}

/// Source-independent quotation shared with CLI admission before private IO.
pub fn int8_summary_document_cohort_corpus_requirements(config: Int8SummaryDocumentBatchConfig,
    limits: CorpusLimits, reduction_reserve_bytes: u64, selected: Int8JsonSparseLimits,
    compute_threads: Option<usize>) -> Result<Int8SummaryDocumentCohortCorpusRequirements, HostedError> {
    limits.reservation_bytes()?;
    let memory = Int8SummaryDocumentMemoryLimits {
        context_tokens: limits.native.context_tokens,
        allocator_reserve_bytes: limits.native.allocator_reserve_bytes,
        preparation_reserve_bytes: limits.preparation_reserve_bytes,
        io_reserve_bytes: limits.io_reserve_bytes, reduction_reserve_bytes,
    }.cohort_requirements(config, limits.transport, selected).map_err(HostedError::SourceMap)?;
    let team_workspace_bytes = compute_threads.map(|width|
        dispatch::int8_prefill_team_workspace_bytes(width, config.mapping.reduction.map_batch_chunks))
        .transpose()?.unwrap_or(0);
    let required = Int8SummaryDocumentCohortCorpusRequirements {
        document: memory.document, cohort: memory.cohort, team_workspace_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}

impl NlpEngine {
    /// Stream complete documents using actual native chunk cohorts for cited
    /// summary discovery. Exact union, flat synthesis and bounded hierarchy
    /// retain their original independent source validation and lifetime work.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int8_summary_document_cohorts<R, W>(&self, model: &ResidentInt8,
        planner: Int8SummaryDocumentCohortBatchPlanner, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: Int8Kernel,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        run(self, model, planner, vocabulary, limits, reduction_reserve_bytes, kernel,
            None, reader, writer, cancellation)
    }

    /// One sealed numerical team serves every discovery window and scalar
    /// continuation in the corpus. The terminal frame follows physical join.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int8_summary_document_cohorts_with_threads<R, W>(&self, model: &ResidentInt8,
        planner: Int8SummaryDocumentCohortBatchPlanner, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: Int8Kernel, compute_threads: usize,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        run(self, model, planner, vocabulary, limits, reduction_reserve_bytes, kernel,
            Some(compute_threads), reader, writer, cancellation)
    }
}

struct Input<R, W> {
    planner: Arc<Int8SummaryDocumentCohortBatchPlanner>,
    vocabulary: Arc<ExtractionVocabulary>,
    reader: R,
    writer: W,
}

/// Retain the original compiler, vocabulary, IO, claims and lease OUTSIDE the
/// scoped callback on success, typed failure, cancellation and unwinding.
struct Execution<R, W> {
    input: Charged<Input<R, W>>,
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _document: CommittedMemory,
    lease: EngineLease,
    limits: CorpusLimits,
    required: Int8SummaryDocumentCohortCorpusRequirements,
}

#[allow(clippy::too_many_arguments)]
fn run<R, W>(host: &NlpEngine, model: &ResidentInt8,
    planner: Int8SummaryDocumentCohortBatchPlanner, vocabulary: Arc<ExtractionVocabulary>,
    limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: Int8Kernel, threads: Option<usize>,
    reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
where R: BufRead + Send + 'static, W: Write + Send + 'static {
    match threads {
        Some(width) => dispatch::preflight_int8_team(host, limits.native.run, width)?,
        None => dispatch::preflight(host, limits.native.run)?,
    }
    host.check_resident_domain(model)?;
    check_model_identity(model.artifact_identity(), planner.base_execution_identity())?;
    let required = int8_summary_document_cohort_corpus_requirements(*planner.config(), limits,
        reduction_reserve_bytes, planner.selected_rows(), threads)?;
    if planner.base_execution_identity().task_spec != SUMMARIZE_TASK_VERSION
        || planner.max_result_bytes() != required.document.max_output_bytes
        || planner.max_output_tokens() != required.document.max_output_tokens
        || planner.encoding_workspace_bytes().map_err(HostedError::BatchSetup)? > limits.preparation_reserve_bytes {
        return Err(HostedError::Limits("INT8 summary cohort corpus complete admission"));
    }
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.document.input_bytes)?,
        || Ok(Input { planner: Arc::new(planner), vocabulary, reader, writer }))?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.document.native.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.document.workspace_bytes)?;
    let document = Pending::reserve(&lease, MemoryClass::JobBuffers, required.document.document_workspace_bytes)?;
    let execution = Execution { input, _kv: kv.commit()?, _scratch: scratch.commit()?,
        _document: document.commit()?, lease, limits, required };
    let model = model.clone();
    match threads {
        None => dispatch::run(host, limits.native.run, cancellation, move |control| {
            let mut execution = execution;
            match execution.run(&model.inner.loaded.value, kernel, None, false, control)? {
                scored::Completion::Published(summary) => Ok(summary),
                scored::Completion::Deferred(_) => Err(HostedError::CompletionMissing),
            }
        }),
        Some(width) => {
            let rows = execution.input.value.planner.config().mapping.reduction.map_batch_chunks;
            dispatch::run_int8_prefill_team_with_finalize(host, limits.native.run, cancellation,
                model, width, kernel, rows, execution,
                move |model, execution, control, projection|
                    execution.run(model, kernel, Some(projection), true, control),
                |completion, execution, control| match completion {
                    scored::Completion::Deferred(completion) => completion
                        .publish(&mut execution.input.value.writer, control).map_err(HostedError::Batch),
                    scored::Completion::Published(_) => Err(HostedError::CompletionMissing),
                })
        }
    }
}

impl<R: BufRead, W: Write> Execution<R, W> {
    fn run(&mut self, model: &CurrentCandidateInt8Model, kernel: Int8Kernel,
        projection: Option<&mut dyn Int8ProjectionExecutor>, defer: bool,
        control: &mut RunControl) -> Result<scored::Completion, HostedError> {
        let planner = &self.input.value.planner;
        let admission = CohortAdmission { lease: &self.lease, model: model.artifact_identity(),
            base: planner.base_execution_identity(), config: *planner.config(),
            selected: planner.selected_rows(), required: self.required };
        let budget = Int8SummaryDocumentCohortMemoryRequirement {
            document: self.required.document, cohort: self.required.cohort,
        }.cohort_budget(self.limits.native.context_tokens);
        let mut processor = match projection {
            Some(executor) => NativeInt8SummaryDocumentCohortBatch::new_with_executor(
                planner, model, &self.input.value.vocabulary, admission, budget, kernel, executor),
            None => NativeInt8SummaryDocumentCohortBatch::new(
                planner, model, &self.input.value.vocabulary, admission, budget, kernel),
        }.map_err(HostedError::BatchSetup)?;
        scored::execute_stream(&mut self.input.value.reader, &mut self.input.value.writer,
            &mut processor, self.limits.transport, defer, control)
    }
}

pub(in crate::hosted::corpus) struct CohortAdmission<'a> {
    lease: &'a EngineLease,
    model: &'a ArtifactIdentity,
    base: &'a ExecutionIdentity,
    config: Int8SummaryDocumentBatchConfig,
    selected: Int8JsonSparseLimits,
    required: Int8SummaryDocumentCohortCorpusRequirements,
}
impl<'a> CohortAdmission<'a> {
    pub(in crate::hosted::corpus) fn new(lease: &'a EngineLease, model: &'a ArtifactIdentity,
        base: &'a ExecutionIdentity, config: Int8SummaryDocumentBatchConfig,
        selected: Int8JsonSparseLimits, memory: Int8SummaryDocumentCohortMemoryRequirement) -> Self {
        Self { lease, model, base, config, selected,
            required: Int8SummaryDocumentCohortCorpusRequirements {
                document: memory.document, cohort: memory.cohort, team_workspace_bytes: 0,
            } }
    }
}
impl Int8SummaryDocumentBatchAdmission for CohortAdmission<'_> {
    type Guard = Pending;
    fn admit(&mut self, request: Int8SummaryDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure> {
        check_request(self.base, self.config, self.selected, self.required, &request)?;
        let mut identities = Vec::new();
        identities.try_reserve_exact(request.identities.len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        for identity in request.identities {
            check_model_identity(self.model, identity)
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
            identities.push(identity.clone());
        }
        let guard = output_claim(self.lease, request.max_result_bytes, request.max_output_tokens)
            .map_err(admission_failure)?;
        Ok((identities, guard))
    }
}

fn check_request(base: &ExecutionIdentity, config: Int8SummaryDocumentBatchConfig,
    selected: Int8JsonSparseLimits, required: Int8SummaryDocumentCohortCorpusRequirements,
    request: &Int8SummaryDocumentAdmission<'_>) -> Result<(), BatchItemFailure> {
    let fail = || BatchItemFailure::fatal(BatchCode::Admission);
    config.validate().map_err(|_| fail())?;
    selected.validate().map_err(|_| fail())?;
    constrained_int8::check_profile(base).map_err(|_| fail())?;
    if base.task_spec != SUMMARIZE_TASK_VERSION || request.chunk_count == 0
        || request.chunk_count > config.mapping.chunks.max_chunks || request.chunk_count > 256
        || request.native_chunks != request.chunk_count || request.identities.len() != request.native_chunks
        || request.kv_reservation_bytes != required.document.native.kv_bytes {
        return Err(fail());
    }
    for identity in request.identities {
        constrained_int8::check_profile(identity).map_err(|_| fail())?;
        if identity.task_spec != SUMMARIZE_TASK_VERSION || identity.tokenizer_digest != base.tokenizer_digest
            || identity.template_digest != base.template_digest { return Err(fail()); }
    }
    let chunks = u64::try_from(request.native_chunks).map_err(|_| fail())?;
    let continuations = u64::try_from(config.continuation_passes()).map_err(|_| fail())?;
    let passes = chunks.checked_add(continuations).ok_or_else(fail)?;
    let projected = chunks.checked_mul(selected.max_rows_per_step as u64)
        .and_then(|n| n.checked_add(continuations.checked_mul(NANBEIGE_VOCAB_SIZE as u64)?))
        .and_then(|n| n.checked_mul(u64::from(config.budget.max_output_tokens)));
    let work = request.model_work;
    if config.mapping.mask_visits_per_chunk.checked_mul(passes) != Some(request.mask_node_visits)
        || request.mask_node_visits == 0 || request.mask_node_visits > config.mapping.max_mask_visits
        || request.mask_node_visits > config.max_mask_visits
        || request.mask_limits.max_trie_node_visits != config.mapping.mask_limits.max_trie_node_visits
        || request.mask_limits.checkpoint_interval_nodes != config.mapping.mask_limits.checkpoint_interval_nodes
        || projected != Some(work.projected_logits) || work.forward_positions == 0
        || work.attention_pairs == 0 || work.projections.dot_products == 0
        || work.projections.multiply_accumulates == 0
        || !work_fits(work, config.mapping.max_model_work) || !work_fits(work, config.max_model_work) {
        return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
    }
    let bytes = config.max_result_bytes().checked_add(COHORT_ENVELOPE_BYTES).ok_or_else(fail)?;
    let tokens = config.retained_output_tokens().map_err(|_| fail())?;
    if request.max_result_bytes != bytes || required.document.max_output_bytes != bytes
        || request.max_output_tokens != tokens || required.document.max_output_tokens != tokens {
        return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
    }
    Ok(())
}

#[cfg(test)] mod tests;
