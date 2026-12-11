//! Complete question-aware QA with owned shared-layer native chunk cohorts.
use super::*;
use crate::{
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, decode::DecodeStepControl},
    tasks::source_planning::quantized::{Int8SourceError, long::{
        cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement, COHORT_ENVELOPE_BYTES},
        question::{PreparedInt8Question, cohort::Int8QuestionCohortRun}}},
};

/// Owned outside the scoped team callback so original source/question, planner,
/// vocabulary and every temporary claim survive all physical child joins.
struct Admission {
    input: Charged<SourceMapInput<SourceQuestion>>,
    claims: Claims,
    lease: EngineLease,
}
#[derive(Default)]
struct Claims {
    kv: Option<Pending>, scratch: Option<Pending>, workspace: Option<Pending>,
    reduction: Option<Pending>, output: Option<Pending>,
    _kv: Option<CommittedMemory>, _scratch: Option<CommittedMemory>, _workspace: Option<CommittedMemory>,
}
impl Claims {
    fn reserve(&mut self, lease: &EngineLease, config: &SourceMapConfig<SourceQuestion>,
        required: Int8SourceMapCohortRequirement, chunks: usize, max_result_bytes: u64)
        -> Result<(), HostedError> {
        self.kv = Some(Pending::reserve(lease, MemoryClass::KvPages, required.native.kv_bytes)?);
        self.scratch = Some(Pending::reserve(lease, MemoryClass::ActivationScratch,
            team::scratch_bytes(config.native, required.native, None)?)?);
        self.workspace = Some(Pending::reserve(lease, MemoryClass::JobBuffers, required.workspace_bytes)?);
        self.reduction = Some(Pending::reserve(lease, MemoryClass::JobBuffers,
            question_reduction_bytes(config, chunks)?)?);
        // Native token arrays are transient workspace/reduction charges. The
        // final question result retains answers and citations, not token ids.
        self.output = Some(output_claim(lease, sum(&[max_result_bytes, COHORT_ENVELOPE_BYTES])?, 0)?);
        Ok(())
    }
    fn commit_native(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take()
            .ok_or(HostedError::Limits("INT8 question cohort KV admission consumed"))?.commit()?);
        self._scratch = Some(self.scratch.take()
            .ok_or(HostedError::Limits("INT8 question cohort scratch admission consumed"))?.commit()?);
        self._workspace = Some(self.workspace.take()
            .ok_or(HostedError::Limits("INT8 question cohort workspace admission consumed"))?.commit()?);
        Ok(())
    }
    fn finish(&mut self, result: Int8QuestionCohortRun)
        -> Result<HostedOutput<Int8QuestionCohortRun>, HostedError> {
        let pending = self.output.take()
            .ok_or(HostedError::Limits("INT8 question cohort output admission consumed"))?;
        let memory = match pending.commit() {
            Ok(memory) => memory,
            Err(error) => { drop(result); return Err(error); }
        };
        Ok(GuardedOutput::new(result, memory))
    }
}

impl NlpEngine {
    /// Answer the same question independently across every nonblank passage.
    /// Real shared-layer native windows retain complete legal token sets,
    /// separate causal KV and the existing exact answer/citation finalizers.
    /// Blank source ranges remain explicit without fabricated model answers.
    #[allow(clippy::too_many_arguments)]
    pub fn answer_int8_document_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceQuestion>, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8QuestionCohortRun>, HostedError> {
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

    /// One persistent projection team spans all real question/passages windows.
    /// Thread width and logical chunk width are independent. No tokenizer,
    /// model-work, mask or citation-verification grant renews between chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn answer_int8_document_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: SourceMapConfig<SourceQuestion>, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8QuestionCohortRun>, HostedError> {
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

fn request_requirements(config: &SourceMapConfig<SourceQuestion>, source_bytes: usize, planner: &SourceTaskPlanner,
    selected: Int8JsonSparseLimits, threads: Option<usize>)
    -> Result<Int8SourceMapCohortRequirement, HostedError> {
    let row = requirements(config.native)?;
    validate_selected(config, source_bytes, row.kv_bytes, planner.document_encoding(), selected)?;
    check_assets(&config.identity, planner.tokenizer_digest(), *planner.template_digest())?;
    let ceiling = config.cohort_requirements()?;
    let workers = threads.map(|width| dispatch::int8_prefill_team_workspace_bytes(width,
        config.mapping.reduction.map_batch_chunks)).transpose()?.unwrap_or(0);
    sum(&[ceiling.native.kv_bytes, team::scratch_bytes(config.native, ceiling.native, None)?,
        ceiling.workspace_bytes, workers])?;
    Ok(ceiling)
}

fn validate_selected(config: &SourceMapConfig<SourceQuestion>, source_bytes: usize, kv_bytes: u64,
    encoding: &UntrustedEncoding, selected: Int8JsonSparseLimits) -> Result<(), HostedError> {
    validate_common_shape(config, source_bytes, kv_bytes)?;
    validate_question_task(config, encoding)?;
    selected.validate().map_err(|_| HostedError::Limits("INT8 question selected-row limit"))?;
    Ok(())
}

fn admit_input(host: &NlpEngine, source: String, planner: Arc<SourceTaskPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig<SourceQuestion>) -> Result<Admission, HostedError> {
    let bytes = input_bytes(source.capacity(), &config, &planner)?;
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
        || Ok(SourceMapInput { source, planner, vocabulary, config }))?;
    Ok(Admission { input, claims: Claims::default(), lease })
}

#[allow(clippy::too_many_arguments)]
fn execute_owned<'s, C, F>(input: &'s SourceMapInput<SourceQuestion>, claims: &mut Claims, lease: &EngineLease,
    artifact: &ArtifactIdentity, ceiling: Int8SourceMapCohortRequirement, selected: Int8JsonSparseLimits,
    control: &mut C, execute: F) -> Result<HostedOutput<Int8QuestionCohortRun>, HostedError>
where C: DecodeStepControl,
    F: FnOnce(PreparedInt8Question<'s>, &[ExecutionIdentity], &ExtractionVocabulary,
        Int8SourceMapCohortBudget, &mut C) -> Result<Int8QuestionCohortRun, Int8SourceMapError> {
    let config = &input.config;
    let (prepared, admitted) = prepare(input, artifact, selected, control)?;
    let expected = prepared.preflight_metadata();
    let required = prepared.cohort_requirements(config.native.context_tokens)
        .map_err(HostedError::SourceMap)?;
    check_peak(required, ceiling)?;
    let budget = Int8SourceMapCohortBudget { context_limit: config.native.context_tokens,
        native_memory: memory_budget(required.native), max_workspace_bytes: required.workspace_bytes,
        max_result_bytes: required.max_result_bytes };
    prepared.preflight_cohorts_with_control(&admitted, artifact, &input.vocabulary, budget, control)
        .map_err(HostedError::SourceMap)?;
    // Reduction/output include ALL logical chunks, even native-free windows.
    claims.reserve(lease, config, required, expected.chunk_count(), prepared.max_result_bytes())?;
    claims.commit_native()?;
    let result = execute(prepared, &admitted, &input.vocabulary, budget, control)
        .map_err(HostedError::SourceMap)?;
    expected.verify_completed_cohorts_with_control(&result, control).map_err(HostedError::SourceMap)?;
    poll(control)?;
    drop(admitted);
    claims.finish(result)
}

fn prepare<'s, C: DecodeStepControl>(input: &'s SourceMapInput<SourceQuestion>, artifact: &ArtifactIdentity,
    selected: Int8JsonSparseLimits, control: &mut C)
    -> Result<(PreparedInt8Question<'s>, Vec<ExecutionIdentity>), HostedError> {
    poll(control)?;
    let config = &input.config;
    let context = PlanContext::new(&config.identity, config.budget)
        .map_err(|_| HostedError::Limits("INT8 question cohort task context"))?;
    let prepared = input.planner.plan_int8_question_selected_with_control(&input.source,
        &config.task, config.budget, &context, config.planning, config.mapping, selected, control)
        .map_err(HostedError::SourceMap)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.preflight_metadata().native_chunks())
        .map_err(|_| HostedError::SourceMap(Int8SourceMapError::Allocation))?;
    for identity in prepared.execution_identities() {
        poll(control)?;
        check_model_identity(artifact, identity)?;
        constrained_int8::check_profile(identity).map_err(|_| HostedError::ModelIdentity)?;
        check_assets(identity, input.planner.tokenizer_digest(), *input.planner.template_digest())?;
        if identity.task_spec != ANSWER_TASK_VERSION { return Err(HostedError::ModelIdentity); }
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
        return Err(HostedError::Limits("INT8 question complete cohort peak exceeds declaration"));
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
