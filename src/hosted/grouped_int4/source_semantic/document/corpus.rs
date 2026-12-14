//! Complete original documents on one resident INT4 generation/review engine.
//! Original input, compilers, vocabulary, IO and charges remain owned until
//! physical worker join. Only then can the deferred terminal frame publish.
use super::*;
use std::{io::{BufRead, Write}, panic::{catch_unwind, AssertUnwindSafe}};
use crate::{
    batch::{self as stream, BatchCode, BatchItemFailure, BatchSummary,
        source::grouped_int4::document::semantic::corpus::{
            Int4SemanticSourceDocumentBatchLimits, Int4SemanticSourceDocumentBatchPlanner,
            Int4SemanticSourceDocumentAdmission, Int4SemanticSourceDocumentBatchAdmission,
            NativeInt4SemanticSourceDocumentBatch, original_capacity_bound}},
    hosted::corpus::CorpusLimits,
    batch::source::grouped_int4::question::semantic::{Int4SemanticQuestionDocumentBatchPlanner,
        NativeInt4SemanticQuestionDocumentBatch},
};

/// Quote the complete generation/review frontier and ordered transport before
/// private population or model IO. Record counts consume work; they never
/// multiply the native context or the simultaneous document frontier.
#[allow(clippy::too_many_arguments)]
pub fn int4_source_semantic_document_corpus_requirements(width: usize, task: &Int4SourceDocumentTask,
    budget: TaskBudget, planning: SourcePlanningLimits, mapping: Int4SourceMapLimits,
    options: &Int4SourceSemanticOptions, judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    work: Int4SemanticSourceDocumentBatchLimits, limits: CorpusLimits,
    reduction_reserve_bytes: u64, compute_threads: Option<usize>)
    -> Result<Int4SourceSemanticCorpusRequirements, HostedError> {
    work.validate_document(options, encoding, encoding_limits).map_err(HostedError::BatchSetup)?;
    if mapping.chunks.max_input_bytes != limits.transport.max_document_bytes
        || options.limits.max_output_bytes > limits.transport.max_output_line_bytes as u64
        || work.max_model_work.forward_positions > limits.transport.max_work.forward_positions
        || work.max_model_work.projected_logits > limits.transport.max_work.projected_logits {
        return Err(HostedError::Limits("INT4 semantic document population envelope"));
    }
    let transport = limits.reservation_bytes()?;
    let document = int4_semantic_source_document_requirements(width, task, budget, planning, mapping,
        options, judge_planning, review, encoding, encoding_limits,
        Int4SemanticSourceDocumentHostLimits { native: limits.native,
            preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
        compute_threads)?;
    // The owner's original String and the consuming constructor's copy can
    // coexist. Include small String allocations and bounded decoder capacity,
    // beyond the exact active-source bytes already priced by the task quote.
    let backup = original_capacity_bound(mapping.chunks.max_input_bytes).map_err(HostedError::BatchSetup)? as u64;
    let excess = backup.checked_sub(mapping.chunks.max_input_bytes as u64)
        .ok_or(HostedError::Limits("INT4 semantic document input capacity"))?;
    let preparation_bytes = sum(&[document.preparation_bytes, backup, excess, 4096])?;
    let staging = transport.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT4 semantic document transport preparation"))?;
    let required = Int4SourceSemanticCorpusRequirements {
        native: document.native, workspace_bytes: document.workspace_bytes, preparation_bytes,
        input_bytes: sum(&[preparation_bytes, staging])?,
        output_reservation_bytes: document.output_reservation_bytes,
        team_workspace_bytes: document.team_workspace_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}

fn planner_requirements(planner: &Int4SemanticSourceDocumentBatchPlanner, limits: CorpusLimits,
    reduction_reserve_bytes: u64, threads: Option<usize>)
    -> Result<Int4SourceSemanticCorpusRequirements, HostedError> {
    let factory = planner.factory();
    int4_source_semantic_document_corpus_requirements(factory.group_width(), factory.task(),
        factory.task_budget(), factory.planning_limits(), factory.document_limits(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, reduction_reserve_bytes, threads)
}

/// Both public populations use the same transport and physical-lifetime
/// runtime. Their genuine native processors retain distinct input schemas
/// and distinct population authority; no erased callback can replace either.
enum PopulationPlanner {
    Fixed(Arc<Int4SemanticSourceDocumentBatchPlanner>),
    Question(Arc<Int4SemanticQuestionDocumentBatchPlanner>),
}
impl PopulationPlanner {
    fn base_execution_identity(&self) -> &ExecutionIdentity { match self {
        Self::Fixed(p) => p.base_execution_identity(), Self::Question(p) => p.base_execution_identity(),
    } }
    fn judge_identity(&self) -> &ExecutionIdentity { match self {
        Self::Fixed(p) => p.judge_identity(), Self::Question(p) => p.judge_identity(),
    } }
    fn group_width(&self) -> usize { match self {
        Self::Fixed(p) => p.factory().group_width(), Self::Question(p) => p.group_width(),
    } }
    fn requirements(&self, limits: CorpusLimits, reserve: u64, threads: Option<usize>)
        -> Result<Int4SourceSemanticCorpusRequirements, HostedError> { match self {
        Self::Fixed(p) => planner_requirements(p, limits, reserve, threads),
        Self::Question(p) => super::super::int4_semantic_question_document_corpus_requirements(
            p.group_width(), *p.config(), p.options(), p.judge_planning_limits(), p.review_limits(),
            p.document_encoding(), p.encoding_work_limits(), p.limits(), limits, reserve, threads),
    } }
    fn verify_prepared(&self, prepared: &PreparedInt4SemanticSourceDocument) -> Result<(), BatchItemFailure> {
        match self {
            Self::Fixed(p) => {
                p.verify_prepared(prepared)?;
                if !std::ptr::eq(prepared.factory(), p.factory()) {
                    return Err(BatchItemFailure::fatal(BatchCode::Admission));
                }
            }
            Self::Question(p) => {
                p.verify_prepared(prepared)?;
                if prepared.question_bytes() == 0 || prepared.question_bytes() > p.config().max_question_bytes
                    || prepared.factory().retained_defaults_bytes().map_err(BatchItemFailure::fatal)?
                        > original_capacity_bound(p.config().max_question_bytes).map_err(BatchItemFailure::fatal)? as u64 {
                    return Err(BatchItemFailure::fatal(BatchCode::Admission));
                }
            }
        }
        Ok(())
    }
    fn options(&self) -> &Int4SourceSemanticOptions { match self {
        Self::Fixed(p) => p.options(), Self::Question(p) => p.options(),
    } }
    fn limits(&self) -> Int4SemanticSourceDocumentBatchLimits { match self {
        Self::Fixed(p) => p.limits(), Self::Question(p) => p.limits(),
    } }
    fn document_encoding(&self) -> &UntrustedEncoding { match self {
        Self::Fixed(p) => p.document_encoding(), Self::Question(p) => p.document_encoding(),
    } }
    fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> { match self {
        Self::Fixed(p) => p.encoding_work_limits(), Self::Question(p) => p.encoding_work_limits(),
    } }
    fn max_result_bytes(&self) -> u64 { self.options().limits.max_output_bytes }
}

struct StreamInput<R, W> {
    planner: PopulationPlanner,
    vocabulary: Arc<ExtractionVocabulary>,
    reader: R,
    writer: W,
}
struct StreamOwners {
    _input: CommittedMemory,
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _output: CommittedMemory,
    _lease: EngineLease,
}
struct StreamExecution<R, W> {
    input: StreamInput<R, W>,
    limits: CorpusLimits,
    required: Int4SourceSemanticCorpusRequirements,
    owners: Arc<StreamOwners>,
}
struct DeferredDocumentStream<R, W> {
    completion: Result<stream::deferred::DeferredCompletion, HostedError>,
    input: StreamInput<R, W>,
    owners: Arc<StreamOwners>,
}
fn take_execution<R, W>(queued: &Mutex<Option<StreamExecution<R, W>>>)
    -> Result<StreamExecution<R, W>, HostedError> {
    queued.lock().map_err(|_| HostedError::Panicked)?.take().ok_or(HostedError::CompletionMissing)
}

impl NlpEngine {
    /// Summarize or synthesize an answer for every complete original document,
    /// then review all final statements against that entire original source.
    /// The source factory fixes the private shared question and every policy.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int4_semantic_source_documents<R, W>(&self, model: &ResidentInt4,
        planner: Arc<Int4SemanticSourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: PackedInt4Kernel,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.run_int4_semantic_source_documents(model, PopulationPlanner::Fixed(planner), vocabulary, limits,
            reduction_reserve_bytes, kernel, None, reader, writer, cancellation)
    }

    /// One persistent numerical team serves discovery, all synthesis levels,
    /// and complete-source review in every document. A flush changes duplicate
    /// ID scope only; no work, encoding or deadline allowance renews.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int4_semantic_source_documents_with_threads<R, W>(&self, model: &ResidentInt4,
        planner: Arc<Int4SemanticSourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: PackedInt4Kernel, compute_threads: usize,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.run_int4_semantic_source_documents(model, PopulationPlanner::Fixed(planner), vocabulary, limits,
            reduction_reserve_bytes, kernel, Some(compute_threads), reader, writer, cancellation)
    }

    /// Synthesize the answer to each record's own private question, then
    /// review it against that record's complete original source. Every
    /// attempted record spends the same invocation-wide authority.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int4_semantic_question_documents<R, W>(&self, model: &ResidentInt4,
        planner: Arc<Int4SemanticQuestionDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: PackedInt4Kernel,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.run_int4_semantic_source_documents(model, PopulationPlanner::Question(planner), vocabulary, limits,
            reduction_reserve_bytes, kernel, None, reader, writer, cancellation)
    }

    /// One persistent team spans every question's discovery, all hierarchy
    /// levels and final original-source review. Original source/question
    /// allocations and their charges remain owned until physical worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int4_semantic_question_documents_with_threads<R, W>(&self, model: &ResidentInt4,
        planner: Arc<Int4SemanticQuestionDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: PackedInt4Kernel, compute_threads: usize,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.run_int4_semantic_source_documents(model, PopulationPlanner::Question(planner), vocabulary, limits,
            reduction_reserve_bytes, kernel, Some(compute_threads), reader, writer, cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_int4_semantic_source_documents<R, W>(&self, model: &ResidentInt4,
        planner: PopulationPlanner, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64, kernel: PackedInt4Kernel, threads: Option<usize>,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        let run = limits.native.run;
        match threads {
            None => dispatch::preflight(self, run)?,
            Some(width) => dispatch::preflight_int4_team(self, run, width)?,
        }
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
        for identity in [planner.base_execution_identity(), planner.judge_identity()] {
            constrained_int4::check_model(identity, model.model_identity()).map_err(|_| HostedError::ModelIdentity)?;
            constrained_int4::check_profile(identity, model.model_identity().group_width())
                .map_err(|_| HostedError::ModelIdentity)?;
        }
        if planner.group_width() != model.model_identity().group_width() {
            return Err(HostedError::ModelIdentity);
        }
        let required = planner.requirements(limits, reduction_reserve_bytes, threads)?;
        let lease = self.resources().acquire_lease();
        let input = Pending::reserve(&lease, MemoryClass::JobBuffers, required.input_bytes)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
        let owners = Arc::new(StreamOwners { _input: input.commit()?, _kv: kv.commit()?,
            _scratch: scratch.commit()?, _output: output.commit()?, _lease: lease });
        let execution = StreamExecution { input: StreamInput { planner, vocabulary, reader, writer },
            limits, required, owners: Arc::clone(&owners) };
        // Keep the actual input and factory alive even if team formation drops
        // its callback without invoking it. The taken value is returned by the
        // unwind boundary below and stays alive through the completion handoff.
        let queued_owner = Arc::new(Mutex::new(Some(execution)));
        let queued = Arc::clone(&queued_owner);
        let model = model.clone();
        let result = match threads {
            None => dispatch::run(self, run, cancellation, move |control| {
                let pending = take_execution(&queued)?.run(&model.inner.loaded.value, kernel, None, control);
                let result = pending.publish(control);
                drop(model); drop(owners);
                result
            }),
            Some(width) => dispatch::run_int4_team_with_finalize(self, run, cancellation,
                model, width, kernel, move |weights, control, team| {
                    Ok(take_execution(&queued)?.run(weights, kernel, Some(team), control))
                }, move |pending, control| {
                    let result = pending.publish(control);
                    drop(owners);
                    result
                }),
        };
        drop(queued_owner);
        result
    }
}

impl<R: BufRead, W: Write> StreamExecution<R, W> {
    fn run<'weights>(self, weights: &'weights Int4ModelWeights, kernel: PackedInt4Kernel,
        projection: Option<&'weights mut (dyn Int4ProjectionExecutor + 'weights)>, control: &mut RunControl)
        -> DeferredDocumentStream<R, W> {
        let Self { mut input, limits, required, owners } = self;
        let completion = catch_unwind(AssertUnwindSafe(|| {
            checkpoint(control)?;
            let mut engine = StrictInt4Engine::new(weights, limits.native.context_tokens,
                Int4MemoryBudget { max_kv_bytes: required.native.kv_bytes,
                    max_rope_bytes: required.native.rope_bytes,
                    max_scratch_payload_bytes: required.native.scratch_payload_bound })
                .map_err(native_error)?.with_kernel(kernel);
            if let Some(team) = projection {
                engine = engine.with_projection_executor(team).map_err(native_error)?;
            }
            let admission = DocumentAdmission { model: weights.identity(), planner: &input.planner,
                required, owners: &owners };
            let result = match &input.planner {
                PopulationPlanner::Fixed(planner) => {
                let mut processor = NativeInt4SemanticSourceDocumentBatch::new_shared(
                    Arc::clone(planner), &mut engine, &input.vocabulary, admission)
                    .map_err(HostedError::BatchSetup)?;
                stream::deferred::run_ndjson_deferred(&mut input.reader, &mut input.writer,
                    &mut processor, limits.transport, control).map_err(HostedError::Batch)
                }
                PopulationPlanner::Question(planner) => {
                    let mut processor = NativeInt4SemanticQuestionDocumentBatch::new_shared(
                        Arc::clone(planner), &mut engine, &input.vocabulary, admission)
                        .map_err(HostedError::BatchSetup)?;
                    stream::deferred::run_ndjson_deferred(&mut input.reader, &mut input.writer,
                        &mut processor, limits.transport, control).map_err(HostedError::Batch)
                }
            };
            drop(engine);
            result
        })).unwrap_or(Err(HostedError::Panicked));
        DeferredDocumentStream { completion, input, owners }
    }
}
impl<R, W: Write> DeferredDocumentStream<R, W> {
    fn publish(self, control: &mut RunControl) -> Result<BatchSummary, HostedError> {
        let Self { completion, mut input, owners } = self;
        let result = completion.and_then(|completion|
            completion.publish(&mut input.writer, control).map_err(HostedError::Batch));
        drop(input); drop(owners);
        result
    }
}

struct DocumentAdmission<'a> {
    model: &'a Int4ModelIdentity,
    planner: &'a PopulationPlanner,
    required: Int4SourceSemanticCorpusRequirements,
    owners: &'a Arc<StreamOwners>,
}
impl Int4SemanticSourceDocumentBatchAdmission for DocumentAdmission<'_> {
    type Guard = Arc<StreamOwners>;
    fn admit(&mut self, request: Int4SemanticSourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure> {
        self.planner.verify_prepared(request.prepared)?;
        let prepared = request.prepared;
        let fail = || BatchItemFailure::fatal(BatchCode::Admission);
        // Ownership was checked against the population above. A dynamic
        // question's immutable derived factory is its sealed source authority.
        let factory = prepared.factory();
        if prepared.group_width() != self.model.group_width()
            || request.kv_reservation_bytes != self.required.native.kv_bytes
            || prepared.options().max_model_work != self.planner.options().max_model_work
            || !fits(prepared.options().max_model_work, self.planner.limits().max_model_work)
            || !fits(prepared.source_reserved_work(), factory.run_limits().max_model_work)
            || prepared.reserved_mask_visits() > factory.run_limits().max_mask_visits
            || prepared.source_bytes() == 0
            || prepared.source_bytes() > factory.document_limits().chunks.max_input_bytes
            || prepared.source_capacity_bytes() > original_capacity_bound(
                factory.document_limits().chunks.max_input_bytes).map_err(|_| fail())?
            || prepared.input_encoding() != self.planner.document_encoding()
            || prepared.encoding_work_limits() != self.planner.encoding_work_limits()
            || prepared.max_result_bytes() != self.planner.max_result_bytes() {
            return Err(fail());
        }
        let mut identities = Vec::new();
        identities.try_reserve_exact(prepared.execution_identities().len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        for identity in prepared.execution_identities().iter().chain(std::iter::once(prepared.judge_identity())) {
            constrained_int4::check_model(identity, self.model).map_err(|_| fail())?;
            constrained_int4::check_profile(identity, self.model.group_width()).map_err(|_| fail())?;
        }
        for identity in prepared.execution_identities() {
            if identity.task_spec != self.planner.base_execution_identity().task_spec
                || identity.tokenizer_digest != self.planner.base_execution_identity().tokenizer_digest
                || identity.template_digest != self.planner.base_execution_identity().template_digest {
                return Err(fail());
            }
            identities.push(identity.clone());
        }
        Ok((identities, Arc::clone(self.owners)))
    }
}

#[cfg(test)] mod tests;
