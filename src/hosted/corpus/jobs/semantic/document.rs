//! Authenticated original-document jobs on the existing INT8 physical runner.
//! Exact reconciliation and complete-source field reviews share one admitted
//! engine, immutable factory and lifetime journal. No partial stage commits.
use super::*;
use crate::{
    batch::extract::semantic::int8::document::Int8SemanticObjectDocumentBatchLimits,
    hosted::{semantic::document::{Int8SemanticObjectDocumentHostLimits,
            int8_semantic_object_document_requirements, options_storage_bytes},
        corpus::semantic::document::{DocumentAssets, DocumentAdmission,
            preparation_with_defaults, check_factory}},
    jobs::runner::extract::semantic::document::{Int8SemanticObjectDocumentJobPlanner,
        Int8SemanticObjectDocumentJobProcessor, SEMANTIC_OBJECT_JOB_RECIPE_BYTES},
};

/// Complete semantic geometry and separately owned durable storage buffers.
/// Every physical/native field has one authority, shared by both stage quotes.
#[derive(Clone, Copy, Debug)]
pub struct Int8SemanticObjectDocumentJobHostLimits {
    pub document: Int8SemanticObjectDocumentHostLimits,
    pub transport: PopulationReadLimits,
    pub io_reserve_bytes: u64,
    pub journal_reserve_bytes: u64,
    pub serialization_reserve_bytes: u64,
}
impl Int8SemanticObjectDocumentJobHostLimits {
    fn storage(self) -> JobHostLimits {
        JobHostLimits { native: self.document.native, transport: self.transport,
            preparation_reserve_bytes: self.document.preparation_reserve_bytes,
            io_reserve_bytes: self.io_reserve_bytes, journal_reserve_bytes: self.journal_reserve_bytes,
            serialization_reserve_bytes: self.serialization_reserve_bytes }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SemanticObjectDocumentJobRequirements {
    pub native: Int8MemoryRequirement,
    pub native_workspace_bytes: u64,
    /// Already included in input_bytes; original factory and private recipe coexist.
    pub preparation_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int8SemanticObjectDocumentJobRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.input_bytes,
            self.output_bytes, self.team_workspace_bytes])
    }
}

/// Pure simultaneous admission before schema, key, original population or
/// model IO. Lifetime attempts fund grounding conservatively; native/mask
/// work remains the exact journal authority. Tokenizer totals are invocation
/// scoped and authenticated separately, with no per-record/reset allowance.
#[allow(clippy::too_many_arguments)]
pub fn int8_semantic_object_job_requirements(extraction: TaskBudget,
    options: &Int8SemanticOptions, encoding: &UntrustedEncoding,
    total: Option<SafeBpeWorkLimits>, work: Int8SemanticObjectDocumentBatchLimits,
    limits: Int8SemanticObjectDocumentJobHostLimits, job: JobLimits, input: JobInputMemory,
    prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SemanticObjectDocumentJobRequirements, HostedJobError> {
    options.validate().map_err(HostedError::SemanticExtraction)?;
    work.validate_document(options.max_model_work, limits.document.extraction).map_err(HostedError::BatchSetup)?;
    let ledger = encoding_ledger_bytes(encoding, total)?;
    let buffers = limits.storage().required_buffer_bytes_for_input(job, input)?;
    if job.max_work != (JobWork { model: work.max_model_work, mask_node_visits: work.max_mask_node_visits })
        || options.limits.max_output_bytes > job.max_result_bytes as u64
        || job.max_input_bytes_per_item > limits.document.extraction.mapping.mapping.chunks.max_input_bytes {
        return Err(HostedError::Limits("INT8 semantic object job lifetime work or complete result").into());
    }
    let per = limits.document.extraction.mapping.verification;
    let every = |n: u64| n.checked_mul(job.max_attempts)
        .ok_or(HostedError::Limits("INT8 semantic object lifetime grounding arithmetic"));
    if every(per.max_fields as u64)? > work.max_verification.max_fields as u64
        || every(per.max_matches as u64)? > work.max_verification.max_matches as u64
        || every(per.max_scan_steps)? > work.max_verification.max_scan_steps {
        return Err(HostedError::Limits("INT8 semantic object grounding for every durable attempt").into());
    }
    let document = int8_semantic_object_document_requirements(extraction, options, encoding,
        limits.document, prefill, threads)?;
    let resident = preparation_with_defaults(document.preparation_bytes, options, limits.document, ledger)?;
    // The immutable private recipe owns another exact declaration beside the
    // resident compiler. Its bounded serialized/canonical buffers coexist.
    let recipe = SEMANTIC_OBJECT_JOB_RECIPE_BYTES as u64;
    let preparation_bytes = sum(&[resident, limits.document.compiler.max_schema_bytes as u64,
        options_storage_bytes(options)?, recipe, recipe, 1])?;
    let staging = buffers.checked_sub(limits.document.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 semantic object job preparation arithmetic"))?;
    let quote = Int8SemanticObjectDocumentJobRequirements {
        native: document.native, native_workspace_bytes: document.workspace_bytes,
        preparation_bytes, input_bytes: sum(&[staging, preparation_bytes])?,
        output_bytes: document.output_reservation_bytes, team_workspace_bytes: document.team_workspace_bytes,
    };
    quote.total_bytes()?;
    Ok(quote)
}

struct DocumentJob {
    factory: Int8SemanticObjectDocumentJobPlanner,
    assets: Arc<DocumentAssets>,
    limits: Int8SemanticObjectDocumentJobHostLimits,
    required: Int8SemanticObjectDocumentJobRequirements,
    max_input_bytes: usize,
    prefill: Option<Int8PrefillLimits>,
}
impl NlpEngine {
    /// Create or explicitly resume original documents. Completed items retain
    /// the exact reconciled object and all source reviews; a failure commits
    /// neither. Retained inputs and materialization remain explicit consent.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_semantic_object_documents<R>(&self, model: &ResidentInt8,
        factory: Int8SemanticObjectDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: Int8SemanticObjectDocumentJobHostLimits,
        reader: R, cancellation: CancellationToken) -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.job_int8_semantic_object_documents_scheduled(model, factory, vocabulary,
            request, limits, None, None, reader, cancellation)
    }

    /// The same typed journal runner serves sequential/layer-major prompts and
    /// serial/persistent numerical teams. Widths may change on authenticated
    /// resume; original native/mask work and attempts remain durably spent.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_semantic_object_documents_scheduled<R>(&self, model: &ResidentInt8,
        factory: Int8SemanticObjectDocumentJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: Int8SemanticObjectDocumentJobHostLimits,
        prefill: Option<Int8PrefillLimits>, team: Option<(Int8Kernel, usize)>,
        reader: R, cancellation: CancellationToken) -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        match team {
            None => dispatch::preflight(self, limits.document.native.run)?,
            Some((_, width)) => dispatch::preflight_int8_team(self, limits.document.native.run, width)?,
        }
        self.check_resident_domain(model)?;
        factory.check_job_limits(request.limits).map_err(HostedError::BatchSetup)?;
        for identity in [factory.execution_identity(), factory.judge_identity()] {
            check_model_identity(model.artifact_identity(), identity)?;
        }
        let compiler = factory.retain_compiler();
        check_factory(&compiler, limits.document)?;
        let config = factory.config();
        let required = int8_semantic_object_job_requirements(config.extraction.budget, &config.options,
            &config.encoding, config.encoding_work_limits, config.work, limits,
            request.limits, request.mode.input_memory(), prefill, team.map(|(_, width)| width))?;
        let assets = DocumentAssets::admit(self, compiler, vocabulary, required.output_bytes)?;
        let task = DocumentJob { factory, assets, limits, required,
            max_input_bytes: request.limits.max_input_bytes_per_item, prefill };
        scored::run(self, model, task, request, limits.storage(), prefill, team, reader, cancellation)
    }
}
impl scored::Int8JobTask for DocumentJob {
    fn identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> {
        Some(Box::new((Arc::clone(&self.assets), self.factory.retain_recipe())))
    }
    fn validate(&self, native: Int8MemoryRequirement, job: JobLimits) -> Result<(), HostedError> {
        self.factory.check_job_limits(job).map_err(HostedError::BatchSetup)?;
        check_factory(&self.assets.planner, self.limits.document)?;
        if native != self.required.native || job.max_input_bytes_per_item != self.max_input_bytes {
            return Err(HostedError::Limits("INT8 semantic object job admitted geometry"));
        }
        Ok(())
    }
    fn preparation_workspace_bytes(&self) -> Result<u64, HostedError> {
        self.required.preparation_bytes.checked_sub(self.limits.document.preparation_reserve_bytes)
            .ok_or(HostedError::Limits("INT8 semantic object job extra preparation"))
    }
    fn execute(self, engine: &mut StrictInt8Engine<'_>, admission: CorpusAdmission<'_>,
        request: SourceJobRequest, population: &Population<'_>, prefill: Option<Int8PrefillLimits>,
        control: &mut RunControl) -> Result<Result<JobProgress, JobRunError>, HostedError> {
        let schedule = |limits: Option<Int8PrefillLimits>| limits.map(|value|
            (value.max_batch_rows, value.max_extra_scratch_bytes));
        if schedule(prefill) != schedule(self.prefill) {
            return Err(HostedError::Limits("INT8 semantic object job prompt schedule changed"));
        }
        let Self { factory, assets, limits, required, .. } = self;
        let admission = DocumentAdmission { inner: admission, assets: Arc::clone(&assets),
            host: limits.document, preparation_bytes: required.preparation_bytes,
            output_bytes: required.output_bytes, prefill };
        let result = (|| {
            let processor = Int8SemanticObjectDocumentJobProcessor::new_scheduled(
                factory, engine, &assets.vocabulary, admission, prefill).map_err(JobRunError::Processor)?;
            run_population(request, population, processor, control)
        })();
        Ok(result)
    }
}

#[cfg(test)] mod tests;
