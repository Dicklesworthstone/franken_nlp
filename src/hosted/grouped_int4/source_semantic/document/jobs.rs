//! Authenticated retained populations of complete-document summaries and
//! synthesized answers with full-source final review. The same native factory
//! supplies every plan, original input owner and complete-result seal.
use super::*;
use std::io::BufRead;
use crate::{
    batch::{BatchCode, BatchItemFailure,
        source::grouped_int4::{question::{Int4QuestionDocumentBatchConfig,
            semantic::Int4SemanticQuestionDocumentBatchPlanner},
        document::{Int4SourceDocumentBatchLimits, validate_limits,
            semantic::corpus::{Int4SemanticSourceDocumentBatchLimits,
                Int4SemanticSourceDocumentBatchPlanner, Int4SemanticSourceDocumentAdmission,
                Int4SemanticSourceDocumentBatchAdmission, original_capacity_bound}}}},
    hosted::corpus::jobs::{HostedJobError, JobHostLimits, SourceJobRequest,
        Population, read_population, run_population},
    jobs::{JobInputMemory, JobLimits, JobProgress, population::JobPopulation,
        runner::{JobRunError, source::grouped_int4::semantic::{document::{
            self as durable, Int4SemanticSourceDocumentJobPlanner,
            Int4SemanticSourceDocumentJobProcessor, Int4SemanticSourceDocumentJobRecipe,
            INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_RECIPE_BYTES}, question_document::{
            self as question_durable, Int4SemanticQuestionDocumentJobPlanner,
            Int4SemanticQuestionDocumentJobProcessor, Int4SemanticQuestionDocumentJobRecipe,
            INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_RECIPE_BYTES}}}},
};
mod question;
pub use question::int4_semantic_question_document_job_requirements;

/// One complete generation/review frontier plus independent storage owners.
/// Preparation is included in input_bytes. Resident model memory and runtime
/// cleanup remain separate; these are modeled owners, not an observed RSS cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4SemanticSourceDocumentJobRequirements {
    pub native: Int4MemoryRequirement,
    pub workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub input_bytes: u64,
    pub output_reservation_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int4SemanticSourceDocumentJobRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.input_bytes,
            self.output_reservation_bytes, self.team_workspace_bytes])
    }
}

/// Pure complete admission before key, original population, protected records
/// or model IO. The original-source work caps, every final review, all retained
/// storage and every permitted durable attempt are checked together.
#[allow(clippy::too_many_arguments)]
pub fn int4_semantic_source_document_job_requirements(width: usize, task: &Int4SourceDocumentTask,
    budget: TaskBudget, planning: SourcePlanningLimits, mapping: Int4SourceMapLimits,
    source_work: Int4SourceDocumentBatchLimits, options: &Int4SourceSemanticOptions,
    judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    work: Int4SemanticSourceDocumentBatchLimits, limits: JobHostLimits, job: JobLimits,
    input: JobInputMemory, reduction_reserve_bytes: u64, compute_threads: Option<usize>)
    -> Result<Int4SemanticSourceDocumentJobRequirements, HostedJobError> {
    validate_limits(task, budget, planning, mapping, source_work).map_err(HostedError::BatchSetup)?;
    durable::check_declaration(task, mapping, source_work, options, encoding, encoding_limits, work, job)
        .map_err(HostedError::BatchSetup)?;
    let buffers = limits.required_buffer_bytes_for_input(job, input)?;
    let document = int4_semantic_source_document_requirements(width, task, budget, planning, mapping,
        options, judge_planning, review, encoding, encoding_limits,
        Int4SemanticSourceDocumentHostLimits { native: limits.native,
            preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
        compute_threads)?;
    // The outer compiler retains the original while a consuming preparation
    // may fail. Account for both bounded String capacities, including tiny
    // allocations, in addition to the active-source bytes in the task quote.
    let backup = original_capacity_bound(mapping.chunks.max_input_bytes).map_err(HostedError::BatchSetup)? as u64;
    let excess = backup.checked_sub(mapping.chunks.max_input_bytes as u64)
        .ok_or(HostedError::Limits("INT4 semantic document job input capacity"))?;
    // The recipe shares the actual immutable compiler: only its simultaneous
    // serialized and canonical buffers add variable ownership.
    let recipe = INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_RECIPE_BYTES as u64;
    let preparation_bytes = sum(&[document.preparation_bytes, backup, excess, 4096, recipe, recipe])?;
    let staging = buffers.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT4 semantic document job preparation arithmetic"))?;
    let required = Int4SemanticSourceDocumentJobRequirements {
        native: document.native, workspace_bytes: document.workspace_bytes, preparation_bytes,
        input_bytes: sum(&[preparation_bytes, staging])?,
        output_reservation_bytes: document.output_reservation_bytes,
        team_workspace_bytes: document.team_workspace_bytes,
    };
    required.total_bytes()?;
    Ok(required)
}
fn planner_requirements(planner: &Int4SemanticSourceDocumentBatchPlanner, limits: JobHostLimits,
    job: JobLimits, input: JobInputMemory, reduction_reserve_bytes: u64, compute_threads: Option<usize>)
    -> Result<Int4SemanticSourceDocumentJobRequirements, HostedJobError> {
    let factory = planner.factory();
    int4_semantic_source_document_job_requirements(factory.group_width(), factory.task(),
        factory.task_budget(), factory.planning_limits(), factory.document_limits(), factory.run_limits(),
        planner.options(), planner.judge_planning_limits(), planner.review_limits(),
        planner.document_encoding(), planner.encoding_work_limits(), planner.limits(),
        limits, job, input, reduction_reserve_bytes, compute_threads)
}

/// Real compilers, current original/prepared input and vocabulary precede
/// their claims in drop order. Every complete output clones the same owner
/// through serialization, spool sync and journal acknowledgement.
enum DocumentFactory {
    Fixed(Int4SemanticSourceDocumentJobPlanner),
    Question(Int4SemanticQuestionDocumentJobPlanner),
}
impl DocumentFactory {
    fn check_job_limits(&self, limits: JobLimits) -> Result<(), crate::batch::BatchFault> { match self {
        Self::Fixed(p) => p.check_job_limits(limits), Self::Question(p) => p.check_job_limits(limits),
    } }
    fn execution_identity(&self) -> &ExecutionIdentity { match self {
        Self::Fixed(p) => p.execution_identity(), Self::Question(p) => p.execution_identity(),
    } }
    fn judge_identity(&self) -> &ExecutionIdentity { match self {
        Self::Fixed(p) => p.judge_identity(), Self::Question(p) => p.judge_identity(),
    } }
    fn group_width(&self) -> usize { match self {
        Self::Fixed(p) => p.batch_planner().factory().group_width(),
        Self::Question(p) => p.batch_planner().group_width(),
    } }
    fn requirements(&self, limits: JobHostLimits, job: JobLimits, input: JobInputMemory,
        reserve: u64, threads: Option<usize>) -> Result<Int4SemanticSourceDocumentJobRequirements, HostedJobError> {
        match self {
            Self::Fixed(p) => planner_requirements(p.batch_planner(), limits, job, input, reserve, threads),
            Self::Question(p) => question::planner_requirements(p.batch_planner(), limits, job, input, reserve, threads),
        }
    }
    fn retain_policy(&self) -> DocumentPolicy { match self {
        Self::Fixed(p) => DocumentPolicy::Fixed { planner: p.retain_compiler(), _recipe: p.retain_recipe() },
        Self::Question(p) => DocumentPolicy::Question { planner: p.retain_compiler(), _recipe: p.retain_recipe() },
    } }
}
enum DocumentPolicy {
    Fixed { planner: Arc<Int4SemanticSourceDocumentBatchPlanner>, _recipe: Arc<Int4SemanticSourceDocumentJobRecipe> },
    Question { planner: Arc<Int4SemanticQuestionDocumentBatchPlanner>, _recipe: Arc<Int4SemanticQuestionDocumentJobRecipe> },
}
impl DocumentPolicy {
    fn owns_factory(&self, factory: &DocumentFactory) -> bool { match (self, factory) {
        (Self::Fixed { planner, .. }, DocumentFactory::Fixed(p)) => std::ptr::eq(planner.as_ref(), p.batch_planner()),
        (Self::Question { planner, .. }, DocumentFactory::Question(p)) => std::ptr::eq(planner.as_ref(), p.batch_planner()),
        _ => false,
    } }
    fn check_request(&self, required: Int4SemanticSourceDocumentJobRequirements, job: JobLimits,
        request: &Int4SemanticSourceDocumentAdmission<'_>) -> Result<(), BatchItemFailure> { match self {
        Self::Fixed { planner, .. } => check_request(planner, required, job, request),
        Self::Question { planner, .. } => question::check_request(planner, required, job, request),
    } }
}
struct Assets {
    policy: DocumentPolicy,
    vocabulary: Arc<ExtractionVocabulary>,
    _input: CommittedMemory,
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _output: CommittedMemory,
    _lease: EngineLease,
}
struct DocumentJob<R> {
    factory: Option<DocumentFactory>,
    request: Option<SourceJobRequest>,
    population: Option<JobPopulation>,
    reader: R,
    assets: Arc<Assets>,
    limits: JobHostLimits,
    required: Int4SemanticSourceDocumentJobRequirements,
}

impl NlpEngine {
    /// Start or resume complete originals. Stored results retain the cited
    /// source result and every required full-source final review. Failure in
    /// either phase acknowledges no partial item. Review remains correlated
    /// and uncalibrated, using the same explicitly selected model.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int4_semantic_source_documents<R>(&self, model: &ResidentInt4,
        factory: Int4SemanticSourceDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: PackedInt4Kernel, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.run_int4_semantic_source_document_job(model, DocumentFactory::Fixed(factory), vocabulary, request, limits,
            reduction_reserve_bytes, kernel, None, reader, cancellation)
    }

    /// Keep one numerical team across all pending documents, synthesis levels,
    /// final-source reviews and durable acknowledgements. Physical width may
    /// change on authenticated resume; spent work and attempts never renew.
    /// The actual input, recipe and all claims survive physical worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int4_semantic_source_documents_with_threads<R>(&self, model: &ResidentInt4,
        factory: Int4SemanticSourceDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: PackedInt4Kernel, compute_threads: usize, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.run_int4_semantic_source_document_job(model, DocumentFactory::Fixed(factory), vocabulary, request, limits,
            reduction_reserve_bytes, kernel, Some(compute_threads), reader, cancellation)
    }

    /// Start or resume complete source/question pairs. Each original private
    /// question is authenticated with its input envelope; a stored success
    /// includes its answer and the review against that entire original source.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int4_semantic_question_documents<R>(&self, model: &ResidentInt4,
        factory: Int4SemanticQuestionDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: PackedInt4Kernel, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.run_int4_semantic_source_document_job(model, DocumentFactory::Question(factory), vocabulary, request, limits,
            reduction_reserve_bytes, kernel, None, reader, cancellation)
    }

    /// Keep one numerical team through every pending source/question pair,
    /// its synthesis levels, complete-source review and durable acknowledgement.
    /// Original input, recipe and claims survive physical worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int4_semantic_question_documents_with_threads<R>(&self, model: &ResidentInt4,
        factory: Int4SemanticQuestionDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: PackedInt4Kernel, compute_threads: usize, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.run_int4_semantic_source_document_job(model, DocumentFactory::Question(factory), vocabulary, request, limits,
            reduction_reserve_bytes, kernel, Some(compute_threads), reader, cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_int4_semantic_source_document_job<R>(&self, model: &ResidentInt4,
        factory: DocumentFactory, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: PackedInt4Kernel, threads: Option<usize>, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        match threads {
            None => dispatch::preflight(self, limits.native.run)?,
            Some(width) => dispatch::preflight_int4_team(self, limits.native.run, width)?,
        }
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain.into()); }
        factory.check_job_limits(request.limits).map_err(HostedError::BatchSetup)?;
        for identity in [factory.execution_identity(), factory.judge_identity()] {
            constrained_int4::check_model(identity, model.model_identity()).map_err(|_| HostedError::ModelIdentity)?;
            constrained_int4::check_profile(identity, model.model_identity().group_width())
                .map_err(|_| HostedError::ModelIdentity)?;
        }
        if factory.group_width() != model.model_identity().group_width() {
            return Err(HostedError::ModelIdentity.into());
        }
        let required = factory.requirements(limits, request.limits,
            request.mode.input_memory(), reduction_reserve_bytes, threads)?;
        let lease = self.resources().acquire_lease();
        let input = Pending::reserve(&lease, MemoryClass::JobBuffers, required.input_bytes)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
        let assets = Arc::new(Assets { policy: factory.retain_policy(), vocabulary,
            _input: input.commit()?, _kv: kv.commit()?, _scratch: scratch.commit()?,
            _output: output.commit()?, _lease: lease });
        let execution = DocumentJob { factory: Some(factory), request: Some(request), population: None,
            reader, assets: Arc::clone(&assets), limits, required };
        let model = model.clone();
        let completed = match threads {
            None => dispatch::run(self, limits.native.run, cancellation, move |control| {
                let mut execution = execution;
                execution.run(&model.inner.loaded.value, kernel, None, control)
            }),
            Some(width) => dispatch::run_int4_prefill_team_with_state(self, limits.native.run, cancellation,
                model, width, kernel, 1, execution, move |weights, state, control, team|
                    state.run(weights, kernel, Some(team), control)),
        };
        drop(assets);
        completed?.map_err(HostedJobError::Job)
    }
}
impl<R: BufRead> DocumentJob<R> {
    fn run<'weights>(&mut self, weights: &'weights Int4ModelWeights, kernel: PackedInt4Kernel,
        projection: Option<&'weights mut (dyn Int4ProjectionExecutor + 'weights)>, control: &mut RunControl)
        -> Result<Result<JobProgress, JobRunError>, HostedError> {
        checkpoint(control)?;
        let factory = self.factory.take().ok_or(HostedError::CompletionMissing)?;
        let request = self.request.take().ok_or(HostedError::CompletionMissing)?;
        factory.check_job_limits(request.limits).map_err(HostedError::BatchSetup)?;
        if !self.assets.policy.owns_factory(&factory) {
            return Err(HostedError::Limits("INT4 semantic document job actual compiler"));
        }
        let population = match read_population(&mut self.reader, &request, self.limits.transport, control) {
            Ok(Population::Original(original)) => Population::BorrowedOriginal(self.population.insert(original)),
            Ok(population) => population,
            Err(error) => return Ok(Err(JobRunError::Storage(error))),
        };
        checkpoint(control)?;
        let required = self.required;
        let mut engine = StrictInt4Engine::new(weights, self.limits.native.context_tokens,
            Int4MemoryBudget { max_kv_bytes: required.native.kv_bytes,
                max_rope_bytes: required.native.rope_bytes,
                max_scratch_payload_bytes: required.native.scratch_payload_bound })
            .map_err(native_error)?.with_kernel(kernel);
        if let Some(team) = projection { engine = engine.with_projection_executor(team).map_err(native_error)?; }
        let admission = Admission { model: weights.identity(), assets: Arc::clone(&self.assets),
            required, job: request.limits };
        let result = match factory {
            DocumentFactory::Fixed(factory) => {
                let processor = Int4SemanticSourceDocumentJobProcessor::new(factory, &mut engine,
                    &self.assets.vocabulary, admission).map_err(HostedError::BatchSetup)?;
                run_population(request, &population, processor, control)
            }
            DocumentFactory::Question(factory) => {
                let processor = Int4SemanticQuestionDocumentJobProcessor::new(factory, &mut engine,
                    &self.assets.vocabulary, admission).map_err(HostedError::BatchSetup)?;
                run_population(request, &population, processor, control)
            }
        };
        checkpoint(control)?;
        Ok(result)
    }
}

struct Admission<'a> {
    model: &'a Int4ModelIdentity,
    assets: Arc<Assets>,
    required: Int4SemanticSourceDocumentJobRequirements,
    job: JobLimits,
}
impl Int4SemanticSourceDocumentBatchAdmission for Admission<'_> {
    type Guard = Arc<Assets>;
    fn admit(&mut self, request: Int4SemanticSourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure> {
        self.assets.policy.check_request(self.required, self.job, &request)?;
        for identity in request.prepared.execution_identities().iter()
            .chain(std::iter::once(request.prepared.judge_identity())) {
            constrained_int4::check_model(identity, self.model)
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        }
        let mut identities = Vec::new();
        identities.try_reserve_exact(request.prepared.execution_identities().len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        identities.extend(request.prepared.execution_identities().iter().cloned());
        Ok((identities, Arc::clone(&self.assets)))
    }
}
fn check_request(planner: &Int4SemanticSourceDocumentBatchPlanner,
    required: Int4SemanticSourceDocumentJobRequirements, job: JobLimits,
    request: &Int4SemanticSourceDocumentAdmission<'_>) -> Result<(), BatchItemFailure> {
    planner.verify_prepared(request.prepared)?;
    let p = request.prepared;
    let factory = planner.factory();
    let source_bytes = factory.document_limits().chunks.max_input_bytes;
    let source_capacity = original_capacity_bound(source_bytes).map_err(BatchItemFailure::fatal)?;
    if !std::ptr::eq(p.factory(), factory) || p.group_width() != factory.group_width()
        || request.kv_reservation_bytes != required.native.kv_bytes
        || required.native.kv_bytes != factory.task_budget().max_kv_bytes
        || p.options().max_model_work != planner.options().max_model_work
        || !fits(p.source_reserved_work(), p.options().max_model_work)
        || !nonzero(p.source_reserved_work())
        || p.reserved_mask_visits() > job.max_work.mask_node_visits
        || p.source_bytes() == 0 || p.source_bytes() > source_bytes
        || p.source_bytes() > job.max_input_bytes_per_item || p.source_capacity_bytes() > source_capacity
        || p.input_encoding() != planner.document_encoding()
        || p.encoding_work_limits() != planner.encoding_work_limits() {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    if p.max_result_bytes() != planner.max_result_bytes()
        || p.max_result_bytes() > required.output_reservation_bytes
        || p.max_result_bytes() > job.max_result_bytes as u64 {
        return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
    }
    p.input_encoding_work().map_err(|error| match error.cancellation() {
        Some(cause) => BatchItemFailure::fatal(crate::batch::BatchFault::cancelled(cause)),
        None => BatchItemFailure::fatal(BatchCode::Admission),
    })?;
    Ok(())
}
fn fits(work: Int4Work, cap: Int4Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn nonzero(work: Int4Work) -> bool {
    work.forward_positions != 0 && work.projected_logits != 0 && work.attention_pairs != 0
        && work.projections.dot_products != 0 && work.projections.multiply_accumulates != 0
}

#[cfg(test)] mod tests;
