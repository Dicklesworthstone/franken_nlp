//! Authenticated complete-document semantic summary and question-answer jobs.
//! The existing native document pipeline owns generation and full-source review;
//! only its sealed combined result can enter the durable acknowledgement.
use super::*;
use crate::{
    batch::source::quantized::semantic::document::{
        Int8SemanticSourceDocumentConfig, Int8SemanticSourceDocumentBatchLimits,
        Int8SemanticSourceDocumentBatchPlanner, Int8SemanticSourceDocumentAdmission,
        Int8SemanticSourceDocumentBatchAdmission, original_capacity_bound},
    hosted::source_semantic::{
        document::{Int8SemanticSummaryDocumentHostLimits, int8_semantic_summary_document_requirements},
        question::{Int8SemanticQuestionDocumentHostLimits, int8_semantic_question_document_requirements}},
    jobs::runner::source::semantic::document::{
        self as durable, Int8SemanticSourceDocumentJobPlanner,
        Int8SemanticSourceDocumentJobProcessor, SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES},
    tasks::judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits,
};

/// One complete generation/review frontier plus durable storage owners.
/// Preparation is already included in input_bytes. Resident model memory and
/// dispatcher cleanup remain separate; this is not an observed RSS bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceSemanticDocumentJobRequirements {
    pub native: Int8MemoryRequirement,
    pub native_workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int8SourceSemanticDocumentJobRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.input_bytes,
            self.output_bytes, self.team_workspace_bytes])
    }
}

/// Pure complete admission before key, original population, retained records
/// or model IO. Native/mask limits are the exact journal authority; auxiliary
/// source/reducer allowances conservatively cover every durable attempt.
/// Compact preparation retains its separately authenticated invocation limit.
#[allow(clippy::too_many_arguments)]
pub fn int8_source_semantic_document_job_requirements(
    config: Int8SemanticSourceDocumentConfig, options: &Int8SourceSemanticOptions,
    judge_planning: JudgeLimits, review: Int8FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, document_encoding: Option<SafeBpeWorkLimits>,
    work: Int8SemanticSourceDocumentBatchLimits, limits: JobHostLimits,
    job: JobLimits, input: JobInputMemory, reduction_reserve_bytes: u64,
    prefill: Option<Int8PrefillLimits>, compute_threads: Option<usize>)
    -> Result<Int8SourceSemanticDocumentJobRequirements, HostedJobError> {
    durable::check_job_limits(config, options, encoding, document_encoding, work, job)
        .map_err(HostedError::BatchSetup)?;
    let buffers = limits.required_buffer_bytes_for_input(job, input)?;
    let (native, native_workspace_bytes, document_bytes, output_bytes, team_workspace_bytes) = match config {
        Int8SemanticSourceDocumentConfig::Summary(config) => {
            let quote = int8_semantic_summary_document_requirements(config, options, encoding, document_encoding,
                Int8SemanticSummaryDocumentHostLimits { native: limits.native, judge_planning, review,
                    preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
                prefill, compute_threads)?;
            (quote.native, quote.workspace_bytes, quote.preparation_bytes,
                quote.output_reservation_bytes, quote.team_workspace_bytes)
        }
        Int8SemanticSourceDocumentConfig::Question(config) => {
            let quote = int8_semantic_question_document_requirements(config, options, encoding, document_encoding,
                Int8SemanticQuestionDocumentHostLimits { native: limits.native, judge_planning, review,
                    preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
                prefill, compute_threads)?;
            (quote.native, quote.workspace_bytes, quote.preparation_bytes,
                quote.output_reservation_bytes, quote.team_workspace_bytes)
        }
    };
    // The consuming preparation may fail while its original input remains
    // retained through worker join. The active copy and original both use the
    // bounded String capacity rail, including minimum allocations for tiny text.
    let declared = sum(&[config.source_bytes() as u64, config.question_bytes() as u64])?;
    let backup = sum(&[
        original_capacity_bound(config.source_bytes()).map_err(HostedError::BatchSetup)? as u64,
        original_capacity_bound(config.question_bytes()).map_err(HostedError::BatchSetup)? as u64,
    ])?;
    let prepared_excess = backup.checked_sub(declared)
        .ok_or(HostedError::Limits("INT8 semantic document job original input capacity"))?;
    // The recipe shares the actual immutable compiler. Only its bounded
    // serialized and canonical buffers are additional variable owners.
    let recipe = SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES as u64;
    let preparation_bytes = sum(&[document_bytes, backup, prepared_excess, 4096, recipe, recipe])?;
    let staging = buffers.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 semantic document job preparation arithmetic"))?;
    let required = Int8SourceSemanticDocumentJobRequirements { native, native_workspace_bytes,
        preparation_bytes, input_bytes: sum(&[preparation_bytes, staging])?,
        output_bytes, team_workspace_bytes };
    required.total_bytes()?;
    Ok(required)
}

/// The same planner retains the actual current original/prepared request.
/// Neither a processor failure nor task unwind can release it before join.
struct Assets {
    planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
    vocabulary: Arc<ExtractionVocabulary>,
    _output: Pending,
    _lease: EngineLease,
}
impl Assets {
    fn admit(host: &NlpEngine, planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
        vocabulary: Arc<ExtractionVocabulary>, output_bytes: u64) -> Result<Arc<Self>, HostedError> {
        let lease = host.resources().acquire_lease();
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, output_bytes)?;
        Ok(Arc::new(Self { planner, vocabulary, _output: output, _lease: lease }))
    }
}
struct DocumentJob {
    factory: Int8SemanticSourceDocumentJobPlanner,
    assets: Arc<Assets>,
    limits: JobHostLimits,
    input: JobInputMemory,
    reduction_reserve_bytes: u64,
    required: Int8SourceSemanticDocumentJobRequirements,
    prefill: Option<Int8PrefillLimits>,
    compute_threads: Option<usize>,
}
impl NlpEngine {
    /// Start or resume complete original documents. Each stored result keeps
    /// the genuine cited summary or synthesized answer and every required
    /// original-source review. A failed phase acknowledges no partial item.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_semantic_source_documents<R>(&self, model: &ResidentInt8,
        factory: Int8SemanticSourceDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        reader: R, cancellation: CancellationToken) -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.job_int8_semantic_source_documents_scheduled(model, factory, vocabulary, request,
            limits, reduction_reserve_bytes, None, None, reader, cancellation)
    }

    /// Bounded prompts and an optional persistent numerical team span pending
    /// documents, synthesis passes and reviews. Physical widths may change on
    /// resume; all spent native/mask work and attempts remain in the journal.
    /// Same-model review remains correlated and uncalibrated.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_semantic_source_documents_scheduled<R>(&self, model: &ResidentInt8,
        factory: Int8SemanticSourceDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reduction_reserve_bytes: u64,
        prefill: Option<Int8PrefillLimits>, team: Option<(Int8Kernel, usize)>,
        reader: R, cancellation: CancellationToken) -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        match team {
            None => dispatch::preflight(self, limits.native.run)?,
            Some((_, width)) => dispatch::preflight_int8_team(self, limits.native.run, width)?,
        }
        self.check_resident_domain(model)?;
        factory.check_job_limits(request.limits).map_err(HostedError::BatchSetup)?;
        for identity in [factory.execution_identity(), factory.judge_identity()] {
            check_model_identity(model.artifact_identity(), identity)?;
        }
        let input = request.mode.input_memory();
        let compute_threads = team.map(|(_, width)| width);
        let required = planner_requirements(factory.batch_planner(), limits, request.limits,
            input, reduction_reserve_bytes, prefill, compute_threads)?;
        let assets = Assets::admit(self, factory.retain_compiler(), vocabulary, required.output_bytes)?;
        let task = DocumentJob { factory, assets, limits, input, reduction_reserve_bytes,
            required, prefill, compute_threads };
        scored::run(self, model, task, request, limits, prefill, team, reader, cancellation)
    }
}
#[allow(clippy::too_many_arguments)]
fn planner_requirements(planner: &Int8SemanticSourceDocumentBatchPlanner, limits: JobHostLimits,
    job: JobLimits, input: JobInputMemory, reduction_reserve_bytes: u64,
    prefill: Option<Int8PrefillLimits>, compute_threads: Option<usize>)
    -> Result<Int8SourceSemanticDocumentJobRequirements, HostedJobError> {
    int8_source_semantic_document_job_requirements(planner.config(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, job, input,
        reduction_reserve_bytes, prefill, compute_threads)
}
fn schedule(prefill: Option<Int8PrefillLimits>) -> Option<(usize, u64)> {
    prefill.map(|limits| (limits.max_batch_rows, limits.max_extra_scratch_bytes))
}
impl scored::Int8JobTask for DocumentJob {
    fn identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> {
        Some(Box::new((Arc::clone(&self.assets), self.factory.retain_recipe())))
    }
    fn validate(&self, native: Int8MemoryRequirement, job: JobLimits) -> Result<(), HostedError> {
        self.factory.check_job_limits(job).map_err(HostedError::BatchSetup)?;
        if !std::ptr::eq(self.factory.batch_planner(), self.assets.planner.as_ref()) {
            return Err(HostedError::Limits("INT8 semantic document job actual compiler"));
        }
        let actual = planner_requirements(self.factory.batch_planner(), self.limits, job,
            self.input, self.reduction_reserve_bytes, self.prefill, self.compute_threads)
            .map_err(|_| HostedError::Limits("INT8 semantic document job admitted declaration"))?;
        if native != actual.native || actual != self.required {
            return Err(HostedError::Limits("INT8 semantic document job admitted geometry"));
        }
        let dispatched = scored::quote(self.limits, job, self.input, native,
            self.preparation_workspace_bytes()?, 0, self.prefill, self.compute_threads)
            .map_err(|_| HostedError::Limits("INT8 semantic document job physical quote"))?;
        if dispatched.input_bytes != actual.input_bytes
            || dispatched.scratch_bytes != actual.native_workspace_bytes
            || dispatched.worker_bytes != actual.team_workspace_bytes {
            return Err(HostedError::Limits("INT8 semantic document job physical ownership"));
        }
        Ok(())
    }
    fn preparation_workspace_bytes(&self) -> Result<u64, HostedError> {
        self.required.preparation_bytes.checked_sub(self.limits.preparation_reserve_bytes)
            .ok_or(HostedError::Limits("INT8 semantic document job extra preparation"))
    }
    fn execute(self, engine: &mut StrictInt8Engine<'_>, admission: CorpusAdmission<'_>,
        request: SourceJobRequest, population: &Population<'_>, prefill: Option<Int8PrefillLimits>,
        control: &mut RunControl) -> Result<Result<JobProgress, JobRunError>, HostedError> {
        if schedule(prefill) != schedule(self.prefill) || request.mode.input_memory() != self.input {
            return Err(HostedError::Limits("INT8 semantic document job physical schedule changed"));
        }
        let Self { factory, assets, required, .. } = self;
        let admission = Admission { inner: admission, assets: Arc::clone(&assets),
            required, job: request.limits };
        let result = (|| {
            let processor = Int8SemanticSourceDocumentJobProcessor::new_scheduled(
                factory, engine, &assets.vocabulary, admission, prefill).map_err(JobRunError::Processor)?;
            run_population(request, population, processor, control)
        })();
        Ok(result)
    }
}
struct Admission<'a> {
    inner: CorpusAdmission<'a>,
    assets: Arc<Assets>,
    required: Int8SourceSemanticDocumentJobRequirements,
    job: JobLimits,
}
impl Int8SemanticSourceDocumentBatchAdmission for Admission<'_> {
    type Guard = Arc<Assets>;
    fn admit(&mut self, request: Int8SemanticSourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure> {
        let planner = &self.assets.planner;
        planner.verify_prepared(request.prepared)?;
        let prepared = request.prepared;
        for identity in prepared.execution_identities().iter().chain(std::iter::once(prepared.judge_identity())) {
            check_model_identity(self.inner.model, identity)
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        }
        check_request(planner, self.required, self.job, self.inner.kv_bytes,
            self.inner.output_bytes, &request)?;
        let mut identities = Vec::new();
        identities.try_reserve_exact(prepared.execution_identities().len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        identities.extend(prepared.execution_identities().iter().cloned());
        Ok((identities, Arc::clone(&self.assets)))
    }
}
fn check_request(planner: &Int8SemanticSourceDocumentBatchPlanner,
    required: Int8SourceSemanticDocumentJobRequirements, job: JobLimits,
    kv_bytes: u64, envelope_bytes: u64, request: &Int8SemanticSourceDocumentAdmission<'_>)
    -> Result<(), BatchItemFailure> {
    planner.verify_prepared(request.prepared)?;
    let p = request.prepared;
    let config = planner.config();
    let source_capacity = original_capacity_bound(config.source_bytes()).map_err(BatchItemFailure::fatal)?;
    let question_capacity = original_capacity_bound(config.question_bytes()).map_err(BatchItemFailure::fatal)?;
    let input_bytes = p.source_bytes().checked_add(p.question_bytes())
        .ok_or_else(|| BatchItemFailure::fatal(BatchCode::Admission))?;
    if request.kv_reservation_bytes != kv_bytes || kv_bytes != required.native.kv_bytes
        || kv_bytes != config.budget().max_kv_bytes
        || p.model_work() != planner.options().max_model_work
        || !fits(p.source_reserved_work(), p.model_work())
        || !nonzero(p.source_reserved_work())
        || p.reserved_mask_visits() > job.max_work.mask_node_visits
        || p.source_bytes() == 0 || p.source_bytes() > config.source_bytes()
        || p.source_capacity_bytes() > source_capacity
        || p.question_bytes() > config.question_bytes()
        || p.question_capacity_bytes() > question_capacity
        || (p.question_bytes() == 0) != (config.question_bytes() == 0)
        || input_bytes > job.max_input_bytes_per_item {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    if p.max_result_bytes() != planner.max_result_bytes() || p.max_result_bytes() > envelope_bytes
        || p.max_result_bytes() > job.max_result_bytes as u64 {
        return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
    }
    p.input_encoding_work()?;
    Ok(())
}

fn fits(work: Int8Work, cap: Int8Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn nonzero(work: Int8Work) -> bool {
    work.forward_positions != 0 && work.projected_logits != 0 && work.attention_pairs != 0
        && work.projections.dot_products != 0 && work.projections.multiply_accumulates != 0
}

#[cfg(test)] mod tests;
