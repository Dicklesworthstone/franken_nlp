//! Owned complete-document source maps over exact selected-row chunk cohorts.
use super::*;
use crate::{
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, decode::DecodeStepControl},
    tasks::source_planning::quantized::{Int8SourceError, long::{PreparedInt8SourceMap,
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortMemoryLimits,
            Int8SourceMapCohortRequirement, Int8SourceMapCohortRun, COHORT_ENVELOPE_BYTES}}},
};

impl<T> SourceMapConfig<T> {
    /// Source/model-independent peak for one simultaneous native chunk window.
    /// Whole-document input, retained plans, reduction, final output, allocator
    /// headroom and persistent worker buffers are separate process charges.
    /// The original task's context/KV authority remains per chunk.
    pub fn cohort_requirements(&self) -> Result<Int8SourceMapCohortRequirement, HostedError> {
        let chunks = self.mapping.reduction.map_batch_chunks;
        if chunks > self.mapping.chunks.max_chunks {
            return Err(HostedError::Limits("INT8 source cohort exceeds document chunk ceiling"));
        }
        Int8SourceMapCohortMemoryLimits {
            max_chunks: chunks,
            context_tokens: self.native.context_tokens,
            max_output_tokens_per_chunk: u64::from(self.budget.max_output_tokens),
            max_result_bytes_per_chunk: self.budget.max_output_bytes,
        }.requirements().map_err(HostedError::SourceMap)
    }
}

/// This aggregate belongs to the dispatcher, outside its scoped callback.
/// Source/planner/vocabulary and every memory claim survive physical join on
/// success, cancellation and unwind. Borrowed prepared maps drop first.
struct Admission {
    input: Charged<SourceMapInput>,
    claims: Claims,
    lease: EngineLease,
}
#[derive(Default)]
struct Claims {
    kv: Option<Pending>,
    scratch: Option<Pending>,
    workspace: Option<Pending>,
    reduction: Option<Pending>,
    output: Option<Pending>,
    _kv: Option<CommittedMemory>,
    _scratch: Option<CommittedMemory>,
    _workspace: Option<CommittedMemory>,
}
impl Claims {
    fn reserve(&mut self, lease: &EngineLease, config: &SourceMapConfig,
        required: Int8SourceMapCohortRequirement, chunks: usize, max_result_bytes: u64)
        -> Result<(), HostedError> {
        let tokens = (chunks as u64).checked_mul(u64::from(config.budget.max_output_tokens))
            .ok_or(HostedError::Limits("INT8 source cohort complete token allowance"))?;
        self.kv = Some(Pending::reserve(lease, MemoryClass::KvPages, required.native.kv_bytes)?);
        self.scratch = Some(Pending::reserve(lease, MemoryClass::ActivationScratch,
            team::scratch_bytes(config.native, required.native, None)?)?);
        self.workspace = Some(Pending::reserve(lease, MemoryClass::JobBuffers, required.workspace_bytes)?);
        self.reduction = Some(Pending::reserve(lease, MemoryClass::JobBuffers,
            reduction_bytes(config, chunks)?)?);
        self.output = Some(output_claim(lease,
            sum(&[max_result_bytes, COHORT_ENVELOPE_BYTES])?, tokens)?);
        Ok(())
    }

    fn commit_native(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take()
            .ok_or(HostedError::Limits("INT8 source cohort KV admission consumed"))?.commit()?);
        self._scratch = Some(self.scratch.take()
            .ok_or(HostedError::Limits("INT8 source cohort scratch admission consumed"))?.commit()?);
        self._workspace = Some(self.workspace.take()
            .ok_or(HostedError::Limits("INT8 source cohort workspace admission consumed"))?.commit()?);
        Ok(())
    }

    fn finish(&mut self, result: Int8SourceMapCohortRun)
        -> Result<HostedOutput<Int8SourceMapCohortRun>, HostedError> {
        let pending = self.output.take()
            .ok_or(HostedError::Limits("INT8 source cohort output admission consumed"))?;
        let memory = match pending.commit() {
            Ok(memory) => memory,
            Err(error) => { drop(result); return Err(error); }
        };
        Ok(GuardedOutput::new(result, memory))
    }
}

impl NlpEngine {
    /// Map every NER, keyphrase or cited-summary source chunk with a shared
    /// native layer schedule and complete legal-token selected projection.
    /// Each chunk keeps its own source grammar, causal KV, exact task finalizer
    /// and independently verified original-document coordinates.
    ///
    /// Selected projection is compiled before whole-document work admission.
    /// One deadline, tokenizer/mask ledger and model-work grant span all
    /// windows and final reduction; a later failure returns no partial map.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_source_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SourceMapCohortRun>, HostedError> {
        dispatch::preflight(self, config.native.run)?;
        self.check_resident_domain(model)?;
        check_model_identity(model.artifact_identity(), &config.identity)?;
        let ceiling = request_requirements(&config, source.len(), &planner, selected, None)?;
        let run = config.native.run;
        let admission = admit_input(self, source, planner, vocabulary, config)?;
        let model = model.clone();
        dispatch::run(self, run, cancellation, move |control| {
            let mut admission = admission;
            let result = execute_owned(&admission.input.value, &mut admission.claims, &admission.lease,
                model.artifact_identity(), ceiling, selected, control,
                |prepared, admitted, vocabulary, budget, control| {
                    prepared.execute_cohorts_with_control(admitted, &model.inner.loaded.value,
                        vocabulary, budget, kernel, control)
                })?;
            drop(admission);
            drop(model);
            Ok(result)
        })
    }

    /// One admitted persistent projection team spans every native window.
    /// Chunk width (`mapping.reduction.map_batch_chunks`) is independent of
    /// compute thread count; worker storage is priced for the complete window.
    /// The dispatcher retains input and native/reduction claims until every
    /// child physically joins, including failure and cancellation paths.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_source_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SourceMapCohortRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.native.run, compute_threads)?;
        self.check_resident_domain(model)?;
        check_model_identity(model.artifact_identity(), &config.identity)?;
        let ceiling = request_requirements(&config, source.len(), &planner, selected, Some(compute_threads))?;
        let run = config.native.run;
        let rows = config.mapping.reduction.map_batch_chunks;
        let admission = admit_input(self, source, planner, vocabulary, config)?;
        let artifact = model.artifact_identity().clone();
        dispatch::run_int8_prefill_team(self, run, cancellation, model.clone(), compute_threads,
            kernel, rows, admission, move |model, admission, control, team| {
                let result = execute_owned(&admission.input.value, &mut admission.claims, &admission.lease,
                    &artifact, ceiling, selected, control,
                    |prepared, admitted, vocabulary, budget, control| {
                        prepared.execute_cohorts_with_executor_control(admitted, model, vocabulary,
                            budget, kernel, team, control)
                    })?;
                Ok(HostedInt8TeamResult::from_guarded(result, team.stats().into()))
            })
    }
}

fn request_requirements(config: &SourceMapConfig, source_bytes: usize, planner: &SourceTaskPlanner,
    selected: Int8JsonSparseLimits, threads: Option<usize>)
    -> Result<Int8SourceMapCohortRequirement, HostedError> {
    let row = requirements(config.native)?;
    validate_selected(config, source_bytes, row.kv_bytes, selected)?;
    check_assets(&config.identity, planner.tokenizer_digest(), *planner.template_digest())?;
    let ceiling = config.cohort_requirements()?;
    let workers = threads.map(|width| dispatch::int8_prefill_team_workspace_bytes(width,
        config.mapping.reduction.map_batch_chunks)).transpose()?.unwrap_or(0);
    sum(&[ceiling.native.kv_bytes, team::scratch_bytes(config.native, ceiling.native, None)?,
        ceiling.workspace_bytes, workers])?;
    Ok(ceiling)
}

fn validate_selected(config: &SourceMapConfig, source_bytes: usize, kv_bytes: u64,
    selected: Int8JsonSparseLimits) -> Result<(), HostedError> {
    validate_common_shape(config, source_bytes, kv_bytes)?;
    validate_task(config)?;
    selected.validate().map_err(|_| HostedError::Limits("INT8 source selected-row limit"))?;
    Ok(())
}

fn admit_input(host: &NlpEngine, source: String, planner: Arc<SourceTaskPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig) -> Result<Admission, HostedError> {
    let bytes = input_bytes(&config, source.capacity(), &planner)?;
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
        || Ok(SourceMapInput { source, planner, vocabulary, config }))?;
    Ok(Admission { input, claims: Claims::default(), lease })
}

#[allow(clippy::too_many_arguments)]
fn execute_owned<'s, C, F>(input: &'s SourceMapInput, claims: &mut Claims, lease: &EngineLease,
    artifact: &ArtifactIdentity, ceiling: Int8SourceMapCohortRequirement, selected: Int8JsonSparseLimits,
    control: &mut C, execute: F) -> Result<HostedOutput<Int8SourceMapCohortRun>, HostedError>
where C: DecodeStepControl,
    F: FnOnce(PreparedInt8SourceMap<'s>, &[ExecutionIdentity], &ExtractionVocabulary,
        Int8SourceMapCohortBudget, &mut C) -> Result<Int8SourceMapCohortRun, Int8SourceMapError> {
    let config = &input.config;
    let (prepared, admitted) = prepare(input, artifact, selected, control)?;
    // Keep the original full-source expectation before consuming the map.
    // A completed run cannot vouch for its own document, source or schedule.
    let expected = prepared.preflight_metadata();
    let required = prepared.cohort_requirements(config.native.context_tokens)
        .map_err(HostedError::SourceMap)?;
    check_peak(required, ceiling)?;
    let budget = Int8SourceMapCohortBudget { context_limit: config.native.context_tokens,
        native_memory: memory_budget(required.native), max_workspace_bytes: required.workspace_bytes,
        max_result_bytes: required.max_result_bytes };
    prepared.preflight_cohorts_with_control(&admitted, artifact, &input.vocabulary, budget, control)
        .map_err(HostedError::SourceMap)?;
    claims.reserve(lease, config, required, prepared.chunk_count(), prepared.max_result_bytes())?;
    claims.commit_native()?;
    let result = execute(prepared, &admitted, &input.vocabulary, budget, control)
        .map_err(HostedError::SourceMap)?;
    expected.verify_completed_cohorts_with_control(&result, control).map_err(HostedError::SourceMap)?;
    poll(control)?;
    drop(admitted);
    claims.finish(result)
}

fn prepare<'s, C: DecodeStepControl>(input: &'s SourceMapInput, artifact: &ArtifactIdentity,
    selected: Int8JsonSparseLimits, control: &mut C)
    -> Result<(PreparedInt8SourceMap<'s>, Vec<ExecutionIdentity>), HostedError> {
    poll(control)?;
    let config = &input.config;
    let context = PlanContext::new(&config.identity, config.budget)
        .map_err(|_| HostedError::Limits("INT8 source cohort task context"))?;
    let prepared = input.planner.plan_int8_map_selected_with_control(&input.source,
        &config.task, config.budget, &context, config.planning, config.mapping, selected, control)
        .map_err(HostedError::SourceMap)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.chunk_count())
        .map_err(|_| HostedError::SourceMap(Int8SourceMapError::Allocation))?;
    for identity in prepared.execution_identities() {
        poll(control)?;
        check_model_identity(artifact, identity)?;
        constrained_int8::check_profile(identity).map_err(|_| HostedError::ModelIdentity)?;
        check_assets(identity, input.planner.tokenizer_digest(), *input.planner.template_digest())?;
        if identity.task_spec != config.identity.task_spec { return Err(HostedError::ModelIdentity); }
        admitted.push(identity.clone());
    }
    poll(control)?;
    Ok((prepared, admitted))
}

fn check_peak(required: Int8SourceMapCohortRequirement, ceiling: Int8SourceMapCohortRequirement)
    -> Result<(), HostedError> {
    if required.native.kv_bytes > ceiling.native.kv_bytes || required.native.rope_bytes > ceiling.native.rope_bytes
        || required.native.scratch_payload_bound > ceiling.native.scratch_payload_bound
        || required.workspace_bytes > ceiling.workspace_bytes || required.max_result_bytes > ceiling.max_result_bytes {
        return Err(HostedError::Limits("INT8 source complete cohort peak exceeds declaration"));
    }
    Ok(())
}

fn poll(control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(HostedError::SourceMap(Int8SourceMapError::Source(Int8SourceError::Cancelled(cause)))),
        None => Ok(()),
    }
}

#[cfg(test)] mod tests;
