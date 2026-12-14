//! Shared physical ownership for discovery cohorts and scalar evidence synthesis.
//! Closed task adapters retain their original planners, verification receipts
//! and whole-document allowances through physical worker join.
use super::*;
use crate::native_engine::strict_int8::{CurrentCandidateInt8Model, projection::Int8ProjectionExecutor};

impl<T> SourceMapConfig<T> {
    /// Componentwise native peak of discovery windows and the full scalar
    /// continuation. Source, preparation, evidence, final output and persistent
    /// worker buffers remain separate simultaneous process charges.
    pub fn synthesis_cohort_requirements(&self) -> Result<Int8SourceMapCohortRequirement, HostedError> {
        self.cohort_requirements()?.with_synthesis_context(self.native.context_tokens,
            self.budget.max_kv_bytes).map_err(HostedError::SourceMap)
    }
}

pub(in crate::hosted::source_map) trait SynthesisMode: Copy + Send + 'static {
    type Task: Send + 'static;
    type Output: Send + 'static;
    type Prepared<'s>: SynthesisPlan<Output = Self::Output>;

    fn validate(self, config: &SourceMapConfig<Self::Task>, source_bytes: usize,
        kv_bytes: u64, planner: &SourceTaskPlanner) -> Result<(), HostedError>;
    fn input_bytes(self, config: &SourceMapConfig<Self::Task>, source_capacity: usize,
        planner: &SourceTaskPlanner) -> Result<u64, HostedError>;
    fn workspace_bytes(self, config: &SourceMapConfig<Self::Task>, chunks: usize) -> Result<u64, HostedError>;
    fn output_tokens(self, config: &SourceMapConfig<Self::Task>, chunks: usize) -> Result<u64, HostedError>;
    #[allow(clippy::too_many_arguments)]
    fn prepare<'s, C: DecodeStepControl>(self, source: &'s str, planner: &SourceTaskPlanner,
        config: &SourceMapConfig<Self::Task>, context: &PlanContext<'_>, selected: Int8JsonSparseLimits,
        control: &mut C) -> Result<Self::Prepared<'s>, HostedError>;
}

pub(in crate::hosted::source_map) trait SynthesisPlan: Sized {
    type Output: Send + 'static;
    fn source_chunks(&self) -> usize;
    fn native_chunks(&self) -> usize;
    fn max_result_bytes(&self) -> u64;
    fn execution_identities(&self) -> impl ExactSizeIterator<Item = &ExecutionIdentity>;
    fn cohort_requirements(&self, context_limit: usize) -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError>;
    #[allow(clippy::too_many_arguments)]
    fn preflight<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner,
        artifact: &ArtifactIdentity, vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget,
        control: &mut C) -> Result<(), Int8SourceMapError>;
    /// Execute the sealed task plan and independently verify its original
    /// complete-document expectation before handing the result to its owner.
    #[allow(clippy::too_many_arguments)]
    fn run<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity], planner: &SourceTaskPlanner,
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
        -> Result<Self::Output, HostedError>;
}

/// Owned by the dispatcher outside the scoped callback. Field order drops
/// source/question/encoder ownership before its claims and final lease.
struct SynthesisAdmission<T> {
    input: Charged<SourceMapInput<T>>,
    claims: Claims,
    lease: EngineLease,
}

impl Claims {
    fn reserve_synthesis<M: SynthesisMode>(&mut self, lease: &EngineLease,
        config: &SourceMapConfig<M::Task>, required: Int8SourceMapCohortRequirement,
        chunks: usize, max_result_bytes: u64, mode: M) -> Result<(), HostedError> {
        self.kv = Some(Pending::reserve(lease, MemoryClass::KvPages, required.native.kv_bytes)?);
        self.scratch = Some(Pending::reserve(lease, MemoryClass::ActivationScratch,
            team::scratch_bytes(config.native, required.native, None)?)?);
        self.workspace = Some(Pending::reserve(lease, MemoryClass::JobBuffers, required.workspace_bytes)?);
        self.reduction = Some(Pending::reserve(lease, MemoryClass::JobBuffers,
            mode.workspace_bytes(config, chunks)?)?);
        self.output = Some(output_claim(lease, sum(&[max_result_bytes, COHORT_ENVELOPE_BYTES])?,
            mode.output_tokens(config, chunks)?)?);
        Ok(())
    }
}

fn request_requirements<M: SynthesisMode>(mode: M, config: &SourceMapConfig<M::Task>,
    source_bytes: usize, planner: &SourceTaskPlanner, selected: Int8JsonSparseLimits,
    threads: Option<usize>) -> Result<Int8SourceMapCohortRequirement, HostedError> {
    let row = requirements(config.native)?;
    // Final synthesis still projects the dense vocabulary. Discovery's selected
    // cap cannot remove that floor or widen the original per-task KV authority.
    mode.validate(config, source_bytes, row.kv_bytes, planner)?;
    selected.validate().map_err(|_| HostedError::Limits("INT8 synthesis selected-row limit"))?;
    check_assets(&config.identity, planner.tokenizer_digest(), *planner.template_digest())?;
    let ceiling = config.synthesis_cohort_requirements()?;
    let workers = threads.map(|width| dispatch::int8_prefill_team_workspace_bytes(width,
        config.mapping.reduction.map_batch_chunks)).transpose()?.unwrap_or(0);
    let output = sum(&[config.mapping.reduction.max_result_bytes as u64, COHORT_ENVELOPE_BYTES])?
        .checked_mul(4).ok_or(HostedError::Limits("INT8 synthesis output arithmetic"))?;
    let tokens = mode.output_tokens(config, config.mapping.chunks.max_chunks)?.checked_mul(8)
        .ok_or(HostedError::Limits("INT8 synthesis token arithmetic"))?;
    // Check the complete declared simultaneous schedule before input transfer;
    // actual partition reservations precede the first native forward.
    sum(&[ceiling.native.kv_bytes, team::scratch_bytes(config.native, ceiling.native, None)?,
        ceiling.workspace_bytes, workers, mode.workspace_bytes(config, config.mapping.chunks.max_chunks)?,
        output, tokens, 4096])?;
    Ok(ceiling)
}

fn admit_input<M: SynthesisMode>(host: &NlpEngine, source: String, planner: Arc<SourceTaskPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig<M::Task>, mode: M)
    -> Result<SynthesisAdmission<M::Task>, HostedError> {
    let bytes = mode.input_bytes(&config, source.capacity(), &planner)?;
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
        || Ok(SourceMapInput { source, planner, vocabulary, config }))?;
    Ok(SynthesisAdmission { input, claims: Claims::default(), lease })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::hosted::source_map) fn execute<M: SynthesisMode>(host: &NlpEngine, model: &ResidentInt8,
    source: String, planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
    config: SourceMapConfig<M::Task>, mode: M, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
    cancellation: CancellationToken) -> Result<HostedOutput<M::Output>, HostedError> {
    dispatch::preflight(host, config.native.run)?;
    host.check_resident_domain(model)?;
    check_model_identity(model.artifact_identity(), &config.identity)?;
    let ceiling = request_requirements(mode, &config, source.len(), &planner, selected, None)?;
    let run = config.native.run;
    let admission = admit_input(host, source, planner, vocabulary, config, mode)?;
    let model = model.clone();
    dispatch::run(host, run, cancellation, move |control| {
        let mut admission = admission;
        let result = execute_owned(&admission.input.value, &mut admission.claims, &admission.lease,
            &model.inner.loaded.value, ceiling, mode, selected, kernel, None, control)?;
        drop(admission);
        drop(model);
        Ok(result)
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::hosted::source_map) fn execute_team<M: SynthesisMode>(host: &NlpEngine,
    model: &ResidentInt8, source: String, planner: Arc<SourceTaskPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig<M::Task>, mode: M,
    selected: Int8JsonSparseLimits, kernel: Int8Kernel, compute_threads: usize,
    cancellation: CancellationToken) -> Result<HostedInt8TeamResult<M::Output>, HostedError> {
    dispatch::preflight_int8_team(host, config.native.run, compute_threads)?;
    host.check_resident_domain(model)?;
    check_model_identity(model.artifact_identity(), &config.identity)?;
    let ceiling = request_requirements(mode, &config, source.len(), &planner, selected, Some(compute_threads))?;
    let run = config.native.run;
    let rows = config.mapping.reduction.map_batch_chunks;
    let admission = admit_input(host, source, planner, vocabulary, config, mode)?;
    dispatch::run_int8_prefill_team(host, run, cancellation, model.clone(), compute_threads,
        kernel, rows, admission, move |model, admission, control, team| {
            let result = execute_owned(&admission.input.value, &mut admission.claims, &admission.lease,
                model, ceiling, mode, selected, kernel, Some(&mut *team), control)?;
            Ok(HostedInt8TeamResult::from_guarded(result, team.stats().into()))
        })
}

#[allow(clippy::too_many_arguments)]
fn execute_owned<M: SynthesisMode, C: DecodeStepControl>(input: &SourceMapInput<M::Task>,
    claims: &mut Claims, lease: &EngineLease, model: &CurrentCandidateInt8Model,
    ceiling: Int8SourceMapCohortRequirement, mode: M, selected: Int8JsonSparseLimits,
    kernel: Int8Kernel, executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
    -> Result<HostedOutput<M::Output>, HostedError> {
    poll(control)?;
    let config = &input.config;
    let context = PlanContext::new(&config.identity, config.budget)
        .map_err(|_| HostedError::Limits("INT8 discovery cohort synthesis task context"))?;
    let prepared = mode.prepare(&input.source, &input.planner, config, &context, selected, control)?;
    let chunks = prepared.source_chunks();
    let native = prepared.native_chunks();
    if chunks == 0 || chunks > config.mapping.chunks.max_chunks || native == 0 || native > chunks
        || prepared.execution_identities().len() != native
        || prepared.max_result_bytes() != config.mapping.reduction.max_result_bytes as u64 {
        return Err(HostedError::ModelIdentity);
    }
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(native).map_err(|_| HostedError::SourceMap(Int8SourceMapError::Allocation))?;
    for identity in prepared.execution_identities() {
        poll(control)?;
        check_model_identity(model.artifact_identity(), identity)?;
        constrained_int8::check_profile(identity).map_err(|_| HostedError::ModelIdentity)?;
        check_assets(identity, input.planner.tokenizer_digest(), *input.planner.template_digest())?;
        if identity.task_spec != config.identity.task_spec { return Err(HostedError::ModelIdentity); }
        admitted.push(identity.clone());
    }
    poll(control)?;
    // Short discovery windows do not narrow the original full scalar context.
    let required = prepared.cohort_requirements(config.native.context_tokens).map_err(HostedError::SourceMap)?;
    check_peak(required, ceiling)?;
    let budget = Int8SourceMapCohortBudget { context_limit: config.native.context_tokens,
        native_memory: memory_budget(required.native), max_workspace_bytes: required.workspace_bytes,
        max_result_bytes: required.max_result_bytes };
    prepared.preflight(&admitted, &input.planner, model.artifact_identity(), &input.vocabulary, budget, control)
        .map_err(HostedError::SourceMap)?;
    claims.reserve_synthesis(lease, config, required, chunks, prepared.max_result_bytes(), mode)?;
    claims.commit_native()?;
    let result = prepared.run(&admitted, &input.planner, model, &input.vocabulary,
        budget, kernel, executor, control)?;
    poll(control)?;
    drop(admitted);
    claims.finish(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::source_planning::quantized::long::{
        question::synthesis::SourceQuestionSynthesis,
        summary::synthesis::SourceSummarySynthesis,
    };

    #[test]
    fn complete_synthesis_owners_cross_the_physical_join_boundary() {
        fn send<T: Send + 'static>() {}
        send::<SynthesisAdmission<SourceSummarySynthesis>>();
        send::<SynthesisAdmission<SourceQuestionSynthesis>>();
    }
}
