//! Retained INT8 summaries and passage answers with complete-source review.
//! JobRunner owns population authentication, durable attempt debits and
//! spool-first acknowledgement; the native adapter never publishes half an item.
/// Durable complete-document summaries and synthesized answers with full-source review.
pub mod document;
pub use document::{Int8SourceSemanticDocumentJobRequirements,
    int8_source_semantic_document_job_requirements};

use super::*;
use crate::{
    batch::source::quantized::semantic::{Int8SemanticSourceBatchLimits, Int8SemanticSourceBatchTask},
    hosted::{corpus::{semantic::{encoding_ledger_bytes, team_bytes, validate_judge_planning},
        source_semantic::{SourceSemanticAdmission, SourceSemanticAssets}},
        source_semantic::Int8SourceSemanticHostLimits},
    jobs::{JobWork, runner::source::semantic::{Int8SemanticSourceJobConfig,
        Int8SemanticSourceJobPlanner, Int8SemanticSourceJobProcessor, SOURCE_SEMANTIC_JOB_RECIPE_BYTES}},
    tasks::{ir::TaskBudget, judge::JudgeLimits, source_planning::SourcePlanningLimits,
        source_planning::quantized::semantic::{Int8SourceSemanticOptions, SourceSemanticInputFacts}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

/// Simultaneous job payload. Resident weights, caller preparation and runtime
/// cleanup remain separate admissions; preparation is included in input_bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceSemanticJobRequirements {
    pub native: Int8MemoryRequirement,
    pub native_workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int8SourceSemanticJobRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.input_bytes,
            self.output_bytes, self.team_workspace_bytes])
    }
}

/// Pure complete admission before private task options, key, population or
/// model IO. All dynamic review plans coexist with the original source and QA
/// layout. Retained input changes storage ownership, never lifetime work.
#[allow(clippy::too_many_arguments)]
pub fn int8_source_semantic_job_requirements(source: TaskBudget,
    options: &Int8SourceSemanticOptions, judge_planning: JudgeLimits,
    input: SourceSemanticInputFacts, encoding: &UntrustedEncoding,
    encoding_work_limits: Option<SafeBpeWorkLimits>, work: Int8SemanticSourceBatchLimits,
    limits: JobHostLimits, job: JobLimits, population: JobInputMemory,
    prefill: Option<Int8PrefillLimits>, compute_threads: Option<usize>)
    -> Result<Int8SourceSemanticJobRequirements, HostedJobError> {
    options.validate().map_err(HostedError::SourceSemantic)?;
    work.validate_item(options.max_model_work).map_err(HostedError::BatchSetup)?;
    validate_judge_planning(judge_planning)?;
    let ledger = encoding_ledger_bytes(encoding, encoding_work_limits)?;
    let job_buffers = limits.required_buffer_bytes_for_input(job, population)?;
    let lifetime = JobWork { model: work.max_model_work, mask_node_visits: work.masks.max_visits_per_run };
    if job.max_work != lifetime {
        return Err(HostedError::Limits("INT8 source review job lifetime native and mask work").into());
    }
    if options.limits.max_output_bytes > job.max_result_bytes as u64 {
        return Err(HostedError::Limits("INT8 source review complete stored-result envelope").into());
    }
    if job.max_id_bytes > 256 || input.source_bytes > job.max_input_bytes_per_item
        || input.question_bytes > job.max_input_bytes_per_item {
        return Err(HostedError::Limits("INT8 source review job complete input ceiling").into());
    }
    let semantic = semantic_host(limits, work).requirements_with_schedule(source,
        options.judge_budget, options.limits, judge_planning, input, encoding, prefill)?;
    let staging = job_buffers.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 source review job preparation arithmetic"))?;
    let preparation_bytes = preparation_with_recipe(semantic.preparation_bytes, ledger)?;
    let required = Int8SourceSemanticJobRequirements {
        native: semantic.native, native_workspace_bytes: semantic.native_workspace_bytes,
        preparation_bytes, input_bytes: sum(&[staging, preparation_bytes])?,
        output_bytes: semantic.output_bytes, team_workspace_bytes: team_bytes(prefill, compute_threads)?,
    };
    required.total_bytes()?;
    Ok(required)
}

fn input_ceiling(config: &Int8SemanticSourceJobConfig, limits: JobHostLimits, job: JobLimits)
    -> Result<SourceSemanticInputFacts, HostedError> {
    config.task.validate_semantic(&config.options).map_err(HostedError::BatchSetup)?;
    let SourcePlanningLimits { max_input_bytes, max_context_tokens, max_passages, .. } = config.planning;
    if !(1..=64 * 1024 * 1024).contains(&max_input_bytes)
        || max_input_bytes != job.max_input_bytes_per_item
        || !(1..=262_144).contains(&max_context_tokens) || max_context_tokens > limits.native.context_tokens
        || !(1..=1024).contains(&max_passages) {
        return Err(HostedError::Limits("INT8 source review job complete input planning"));
    }
    let answer = matches!(config.task, Int8SemanticSourceBatchTask::Answer { .. });
    Ok(SourceSemanticInputFacts {
        source_bytes: max_input_bytes.min(config.options.limits.max_source_bytes),
        question_bytes: if answer { max_input_bytes.min(config.options.limits.max_claim_bytes) } else { 0 },
        passage_count: if answer { max_passages } else { 0 },
    })
}
fn preparation_with_recipe(semantic_bytes: u64, ledger: u64) -> Result<u64, HostedError> {
    let recipe = SOURCE_SEMANTIC_JOB_RECIPE_BYTES as u64;
    sum(&[semantic_bytes, ledger, recipe, recipe])
}
fn semantic_host(limits: JobHostLimits, work: Int8SemanticSourceBatchLimits) -> Int8SourceSemanticHostLimits {
    Int8SourceSemanticHostLimits { native: limits.native, masks: work.masks.per_mask,
        max_mask_node_visits: work.masks.max_visits_per_item,
        preparation_reserve_bytes: limits.preparation_reserve_bytes }
}

struct SourceSemanticJob {
    factory: Int8SemanticSourceJobPlanner,
    assets: Arc<SourceSemanticAssets>,
    limits: JobHostLimits,
    required: Int8SourceSemanticJobRequirements,
    input: SourceSemanticInputFacts,
}
impl NlpEngine {
    /// Start or resume complete semantic summaries or passage answers. One
    /// durable result preserves generation/citations and every required review;
    /// a failed stage acknowledges no partial item. Review stays correlated
    /// and uncalibrated, never an acceptance or repair decision.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_semantic_source<R>(&self, model: &ResidentInt8,
        factory: Int8SemanticSourceJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
    where R: BufRead + Send + 'static {
        self.job_int8_semantic_source_scheduled(model, factory, vocabulary, request, limits,
            None, None, reader, cancellation)
    }

    /// A persistent team and bounded prompt morsels span every pending source
    /// and review. Physical widths may change on authenticated resume; native
    /// work, masks and attempt counts never reset. Actual task assets remain
    /// owned through physical join, including failed execution and unwinding.
    #[allow(clippy::too_many_arguments)]
    pub fn job_int8_semantic_source_scheduled<R>(&self, model: &ResidentInt8,
        factory: Int8SemanticSourceJobPlanner, vocabulary: Arc<ExtractionVocabulary>,
        request: SourceJobRequest, limits: JobHostLimits, prefill: Option<Int8PrefillLimits>,
        team: Option<(Int8Kernel, usize)>, reader: R, cancellation: CancellationToken)
        -> Result<JobProgress, HostedJobError>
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
        let config = factory.config();
        let input = input_ceiling(config, limits, request.limits)?;
        let required = int8_source_semantic_job_requirements(config.task.budget(), &config.options,
            config.judge_planning, input, &config.encoding, config.encoding_work_limits,
            config.work, limits, request.limits, request.mode.input_memory(), prefill,
            team.map(|(_, width)| width))?;
        let assets = SourceSemanticAssets::admit(self, factory.retain_compiler(), vocabulary, required.output_bytes)?;
        let task = SourceSemanticJob { factory, assets, limits, required, input };
        scored::run(self, model, task, request, limits, prefill, team, reader, cancellation)
    }
}
impl scored::Int8JobTask for SourceSemanticJob {
    fn identity(&self) -> &ExecutionIdentity { self.factory.execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> {
        Some(Box::new((Arc::clone(&self.assets), self.factory.retain_recipe())))
    }
    fn validate(&self, native: Int8MemoryRequirement, job: JobLimits) -> Result<(), HostedError> {
        self.factory.check_job_limits(job).map_err(HostedError::BatchSetup)?;
        if native != self.required.native || input_ceiling(self.factory.config(), self.limits, job)? != self.input {
            return Err(HostedError::Limits("INT8 source review job admitted geometry"));
        }
        Ok(())
    }
    fn preparation_workspace_bytes(&self) -> Result<u64, HostedError> {
        self.required.preparation_bytes.checked_sub(self.limits.preparation_reserve_bytes)
            .ok_or(HostedError::Limits("INT8 source review job extra preparation"))
    }
    fn execute(self, engine: &mut StrictInt8Engine<'_>, admission: CorpusAdmission<'_>,
        request: SourceJobRequest, population: &Population<'_>, prefill: Option<Int8PrefillLimits>,
        control: &mut RunControl) -> Result<Result<JobProgress, JobRunError>, HostedError> {
        let Self { factory, assets, limits, required, input } = self;
        let admission = SourceSemanticAdmission { inner: admission, assets: Arc::clone(&assets),
            host: semantic_host(limits, assets.planner.limits()), input_ceiling: input,
            preparation_bytes: required.preparation_bytes, output_bytes: required.output_bytes, prefill };
        let result = (|| {
            let processor = match prefill {
                None => Int8SemanticSourceJobProcessor::new(factory, engine, &assets.vocabulary, admission),
                Some(prefill) => Int8SemanticSourceJobProcessor::new_layer_major(
                    factory, engine, &assets.vocabulary, admission, prefill),
            }.map_err(JobRunError::Processor)?;
            run_population(request, population, processor, control)
        })();
        Ok(result)
    }
}

#[cfg(test)] mod tests;
