//! Durable original-document summaries with selected-row discovery cohorts.
//! The authenticated recipe fixes the cohort schedule across every resume.
use super::*;
use crate::{
    batch::source::quantized::summary::memory::Int8SummaryDocumentCohortMemoryRequirement,
    hosted::corpus::summary::CohortAdmission,
    jobs::{summary_document::Int8SummaryDocumentCohortJobMemoryRequirement,
        runner::source::summary_document::cohort::{Int8SummaryDocumentCohortJobPlanner,
            Int8SummaryDocumentCohortJobProcessor}},
    native_engine::constrained_int8::sparse::Int8JsonSparseLimits,
    tasks::source_planning::quantized::long::cohort::Int8SourceMapCohortRequirement,
};

/// Complete simultaneous job payload, excluding the resident model and caller
/// preparation. Discovery and scalar continuation share the componentwise peak;
/// no unused scalar engine is retained alongside a discovery cohort.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentCohortJobRequirements {
    pub document: Int8SummaryDocumentMemoryRequirement,
    pub cohort: Int8SourceMapCohortRequirement,
    /// Already included exactly once in `document.input_bytes`.
    pub population_buffer_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int8SummaryDocumentCohortJobRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        Int8SummaryDocumentJobRequirements { document: self.document,
            population_buffer_bytes: self.population_buffer_bytes,
            team_workspace_bytes: self.team_workspace_bytes }.total_bytes()
    }
    fn memory(self) -> Int8SummaryDocumentCohortJobMemoryRequirement {
        Int8SummaryDocumentCohortJobMemoryRequirement { document: self.document,
            cohort: self.cohort, population_buffer_bytes: self.population_buffer_bytes }
    }
}

/// Pure quote before key, model, population or journal IO. The immutable
/// lifetime job ceilings include failed attempts and authenticated resumes.
#[allow(clippy::too_many_arguments)]
pub fn int8_summary_document_cohort_job_requirements(config: Int8SummaryDocumentBatchConfig,
    job: JobLimits, host: JobHostLimits, input: JobInputMemory, reduction_reserve_bytes: u64,
    selected: Int8JsonSparseLimits, compute_threads: Option<usize>)
    -> Result<Int8SummaryDocumentCohortJobRequirements, HostedJobError> {
    let buffers = host.required_buffer_bytes_for_input(job, input)?;
    let memory = Int8SummaryDocumentJobMemoryLimits {
        document: Int8SummaryDocumentMemoryLimits {
            context_tokens: host.native.context_tokens,
            allocator_reserve_bytes: host.native.allocator_reserve_bytes,
            preparation_reserve_bytes: host.preparation_reserve_bytes,
            io_reserve_bytes: host.io_reserve_bytes, reduction_reserve_bytes,
        },
        transport: host.transport, journal_reserve_bytes: host.journal_reserve_bytes,
        serialization_reserve_bytes: host.serialization_reserve_bytes,
    }.cohort_requirements(config, job, input, selected).map_err(HostedError::BatchSetup)?;
    if memory.population_buffer_bytes != buffers {
        return Err(HostedError::Limits("INT8 summary cohort job population accounting").into());
    }
    let team_workspace_bytes = compute_threads.map(|width|
        dispatch::int8_prefill_team_workspace_bytes(width, config.mapping.reduction.map_batch_chunks))
        .transpose()?.unwrap_or(0);
    let required = Int8SummaryDocumentCohortJobRequirements { document: memory.document,
        cohort: memory.cohort, population_buffer_bytes: buffers, team_workspace_bytes };
    required.total_bytes()?;
    Ok(required)
}

struct Input<R> {
    planner: Arc<Int8SummaryDocumentCohortJobPlanner>,
    vocabulary: Arc<ExtractionVocabulary>,
    population: Option<JobPopulation>,
    request: Option<SourceJobRequest>,
    reader: R,
}
/// Every original owner and committed reservation lives outside the scoped
/// callback, including failure and cancellation until physical worker join.
struct Execution<R> {
    input: Charged<Input<R>>,
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _frontier: CommittedMemory,
    limits: JobHostLimits,
    required: Int8SummaryDocumentCohortJobRequirements,
    lease: EngineLease,
}

impl NlpEngine {
    /// Start or resume a whole-document cohort job. The fixed selected-row cap
    /// refuses an over-cap grammar; it never prunes legal tokens or falls back.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_summary_document_cohorts<R>(&self, model: &ResidentInt8,
        planner: Int8SummaryDocumentCohortJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: Int8Kernel, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        run(self, model, planner, vocabulary, request, limits, reduction_reserve_bytes,
            kernel, None, reader, cancellation)
    }

    /// One sealed projection team serves all original documents, discovery
    /// cohorts and scalar synthesis passes. Worker width remains independent
    /// of the authenticated chunk cohort width.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_summary_document_cohorts_with_threads<R>(&self, model: &ResidentInt8,
        planner: Int8SummaryDocumentCohortJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        kernel: Int8Kernel, compute_threads: usize, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        run(self, model, planner, vocabulary, request, limits, reduction_reserve_bytes,
            kernel, Some(compute_threads), reader, cancellation)
    }
}

#[allow(clippy::too_many_arguments)]
fn run<R>(host: &NlpEngine, model: &ResidentInt8,
    planner: Int8SummaryDocumentCohortJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
    request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
    kernel: Int8Kernel, threads: Option<usize>, reader: R, cancellation: CancellationToken)
    -> Result<JobProgress, HostedJobError>
where R: BufRead + Send + 'static {
    match threads {
        None => dispatch::preflight(host, limits.native.run)?,
        Some(width) => dispatch::preflight_int8_team(host, limits.native.run, width)?,
    }
    host.check_resident_domain(model)?;
    check_model_identity(model.artifact_identity(), planner.execution_identity())?;
    planner.check_job_limits(request.limits).map_err(HostedError::BatchSetup)?;
    let required = int8_summary_document_cohort_job_requirements(*planner.config(), request.limits,
        limits, request.mode.input_memory(), reduction_reserve_bytes, planner.selected_rows(), threads)?;
    if planner.encoding_workspace_bytes().map_err(HostedError::BatchSetup)? > limits.preparation_reserve_bytes
        || planner.max_result_bytes() != required.document.max_output_bytes
        || planner.max_output_tokens() != required.document.max_output_tokens {
        return Err(HostedError::Limits("INT8 summary cohort job exact preparation and result quote").into());
    }
    let rows = planner.cohort_chunks();
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.document.input_bytes)?,
        || Ok(Input { planner: Arc::new(planner), vocabulary, population: None,
            request: Some(request), reader }))?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.document.native.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.document.workspace_bytes)?;
    let frontier = Pending::reserve(&lease, MemoryClass::JobBuffers, required.document.document_workspace_bytes)?;
    let execution = Execution { input, _kv: kv.commit()?, _scratch: scratch.commit()?,
        _frontier: frontier.commit()?, limits, required, lease };
    let model = model.clone();
    let result = match threads {
        None => dispatch::run(host, limits.native.run, cancellation, move |control| {
            let mut execution = execution;
            execution.run(&model.inner.loaded.value, kernel, None, control)
        }),
        Some(width) => dispatch::run_int8_prefill_team(host, limits.native.run, cancellation,
            model, width, kernel, rows, execution,
            move |model, execution, control, projection|
                execution.run(model, kernel, Some(projection), control)),
    }?;
    result.map_err(HostedJobError::Job)
}

impl<R: BufRead> Execution<R> {
    fn run(&mut self, model: &CurrentCandidateInt8Model, kernel: Int8Kernel,
        projection: Option<&mut dyn Int8ProjectionExecutor>, control: &mut RunControl)
        -> Result<Result<JobProgress, JobRunError>, HostedError> {
        checkpoint(control)?;
        let request = self.input.value.request.take().ok_or(HostedError::CompletionMissing)?;
        let population = match read_population(&mut self.input.value.reader, &request, self.limits.transport, control) {
            Ok(Population::Original(original)) =>
                Population::BorrowedOriginal(self.input.value.population.insert(original)),
            Ok(population) => population,
            Err(error) => return Ok(Err(JobRunError::Storage(error))),
        };
        checkpoint(control)?;
        let planner = &self.input.value.planner;
        let admission = CohortAdmission::new(&self.lease, model.artifact_identity(),
            planner.execution_identity(), *planner.config(), planner.selected_rows(),
            Int8SummaryDocumentCohortMemoryRequirement {
                document: self.required.document, cohort: self.required.cohort });
        let budget = self.required.memory().cohort_budget(self.limits.native.context_tokens);
        let processor = match projection {
            Some(executor) => Int8SummaryDocumentCohortJobProcessor::new_with_executor(
                planner, model, &self.input.value.vocabulary, admission, budget, kernel, executor),
            None => Int8SummaryDocumentCohortJobProcessor::new(
                planner, model, &self.input.value.vocabulary, admission, budget, kernel),
        };
        Ok(match processor {
            Ok(processor) => run_population(request, &population, processor, control),
            Err(fault) => Err(JobRunError::Processor(fault)),
        })
    }
}

