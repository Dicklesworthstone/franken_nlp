//! Complete exact-schema documents scheduled as native INT8 chunk cohorts.
//! Original source, schema and aggregate resource owners outlive physical drain.
use super::*;
use crate::{
    batch::extract::quantized::long::cohort::{Int8ExtractionMapCohortBudget,
        Int8ExtractionMapCohortMemoryLimits, Int8ExtractionMapCohortRequirement,
        Int8ExtractionMapCohortRun},
    native_engine::constrained_int8::sparse::Int8JsonSparseLimits,
};

impl ExtractionMapConfig {
    /// Model-free simultaneous-window ceiling. This is additional to complete
    /// document preparation, independent verification, reduction and output.
    /// The original task KV grant authorizes one chunk, never its neighbors.
    pub fn cohort_requirements(&self) -> Result<Int8ExtractionMapCohortRequirement, HostedError> {
        let chunks = self.limits.mapping.reduction.map_batch_chunks;
        if chunks > self.limits.mapping.chunks.max_chunks {
            return Err(HostedError::Limits("INT8 extraction cohort exceeds document chunk ceiling"));
        }
        Int8ExtractionMapCohortMemoryLimits {
            max_chunks: chunks,
            context_tokens: self.native.context_tokens,
            max_output_tokens_per_chunk: u64::from(self.request.budget.max_output_tokens),
            max_result_bytes_per_chunk: self.request.budget.max_output_bytes,
        }.requirements().map_err(HostedError::SourceMap)
    }
}

struct CohortClaims {
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _workspace: CommittedMemory,
    _reduction: Pending,
    output: Option<Pending>,
}

/// Kept outside the scoped team callback, including when preparation, native
/// decoding, independent finalization or cancellation fails. The fixed worker
/// team owns its separately charged buffers through its actual physical join.
struct CohortAdmission {
    input: Charged<ExtractionMapInput>,
    claims: Option<CohortClaims>,
    lease: EngineLease,
}
impl CohortAdmission {
    fn finish(&mut self, result: Int8ExtractionMapCohortRun)
        -> Result<HostedOutput<Int8ExtractionMapCohortRun>, HostedError> {
        let output = self.claims.as_mut().and_then(|claims| claims.output.take())
            .ok_or(HostedError::Limits("INT8 extraction cohort output admission consumed"))?;
        match output.commit() {
            Ok(memory) => Ok(GuardedOutput::new(result, memory)),
            Err(error) => { drop(result); Err(error) }
        }
    }
}

impl NlpEngine {
    /// Extract every exact-schema chunk using genuine shared-layer cohorts.
    /// The explicit selected-row strategy evaluates every legal row or refuses
    /// its bound; it never drops a candidate or repairs unconstrained output.
    /// All windows preflight before the first forward, and a failure anywhere
    /// returns no complete document. The separate cohort metadata describes
    /// scheduling without changing original-source evidence or reducer rules.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_document_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<Int8ExtractionBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: ExtractionMapConfig, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8ExtractionMapCohortRun>, HostedError> {
        dispatch::preflight(self, config.native.run)?;
        let ceiling = validate_cohort(self, model, &source, &planner, &config, selected)?;
        let run = config.native.run;
        let mut admission = admit(self, source, planner, vocabulary, config)?;
        let model = model.clone();
        dispatch::run(self, run, cancellation, move |control| {
            let input = &admission.input.value;
            let (prepared, admitted, required) = prepare_cohort(input, model.artifact_identity(),
                selected, ceiling, control)?;
            let expected = prepared.preflight_metadata();
            let budget = cohort_budget(&input.config, required);
            prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                &input.vocabulary, budget, control).map_err(HostedError::SourceMap)?;
            admission.claims = Some(reserve_claims(&admission.lease, &input.config, required,
                expected.chunk_count(), prepared.max_result_bytes())?);
            let result = prepared.execute_cohorts_with_control(&admitted, &model.inner.loaded.value,
                &input.vocabulary, budget, kernel, control).map_err(HostedError::SourceMap)?;
            expected.verify_completed_cohorts_with_control(&result, control).map_err(HostedError::SourceMap)?;
            poll(control)?;
            admission.finish(result)
        })
    }

    /// Reuse one fixed CPU team across every native chunk cohort. Row capacity
    /// is the declared cohort width, independently of the number of workers.
    /// All source/native/frontier claims survive physical worker join, and the
    /// returned output keeps its own claim through serialization and delivery.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_document_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<Int8ExtractionBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: ExtractionMapConfig, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ExtractionMapCohortRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.native.run, compute_threads)?;
        let ceiling = validate_cohort(self, model, &source, &planner, &config, selected)?;
        let rows = config.limits.mapping.reduction.map_batch_chunks;
        let workers = dispatch::int8_prefill_team_workspace_bytes(compute_threads, rows)?;
        sum(&[ceiling.native.kv_bytes, ceiling.native.rope_bytes,
            ceiling.native.scratch_payload_bound, ceiling.workspace_bytes, workers])?;
        let run = config.native.run;
        let admission = admit(self, source, planner, vocabulary, config)?;
        dispatch::run_int8_prefill_team(self, run, cancellation, model.clone(),
            compute_threads, kernel, rows, admission, move |model, admission, control, team| {
                let input = &admission.input.value;
                let (prepared, admitted, required) = prepare_cohort(input, model.artifact_identity(),
                    selected, ceiling, control)?;
                let expected = prepared.preflight_metadata();
                let budget = cohort_budget(&input.config, required);
                prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                    &input.vocabulary, budget, control).map_err(HostedError::SourceMap)?;
                admission.claims = Some(reserve_claims(&admission.lease, &input.config, required,
                    expected.chunk_count(), prepared.max_result_bytes())?);
                let result = prepared.execute_cohorts_with_executor_control(&admitted, model,
                    &input.vocabulary, budget, kernel, team, control).map_err(HostedError::SourceMap)?;
                expected.verify_completed_cohorts_with_control(&result, control).map_err(HostedError::SourceMap)?;
                poll(control)?;
                let compute = team.stats().into();
                Ok(HostedInt8TeamResult::from_guarded(admission.finish(result)?, compute))
            })
    }
}

fn validate_cohort(host: &NlpEngine, model: &ResidentInt8, source: &str,
    planner: &Int8ExtractionBatchPlanner, config: &ExtractionMapConfig, selected: Int8JsonSparseLimits)
    -> Result<Int8ExtractionMapCohortRequirement, HostedError> {
    host.check_resident_domain(model)?;
    selected.validate().map_err(|_| HostedError::Limits("INT8 extraction selected-row bound"))?;
    planner.map_document_encoding_workspace_bytes().map_err(HostedError::BatchSetup)?;
    let identity = planner.base_execution_identity();
    check_model_identity(model.artifact_identity(), identity)?;
    let row = requirements(config.native)?;
    validate(config, identity, source.len(), row.kv_bytes)?;
    config.cohort_requirements()
}

fn admit(host: &NlpEngine, source: String, planner: Arc<Int8ExtractionBatchPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: ExtractionMapConfig) -> Result<CohortAdmission, HostedError> {
    let lease = host.resources().acquire_lease();
    let bytes = input_bytes(source.capacity(), &config, &planner)?;
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
        || Ok(ExtractionMapInput { source, planner, vocabulary, config }))?;
    Ok(CohortAdmission { input, claims: None, lease })
}

fn prepare_cohort<'s>(input: &'s ExtractionMapInput, artifact: &ArtifactIdentity,
    selected: Int8JsonSparseLimits, ceiling: Int8ExtractionMapCohortRequirement, control: &mut RunControl)
    -> Result<(PreparedInt8ExtractionMap<'s>, Vec<ExecutionIdentity>, Int8ExtractionMapCohortRequirement), HostedError> {
    poll(control)?;
    // Strategy selection must precede the whole-document work check. A full
    // vocabulary quote cannot reject a request authorized for selected rows.
    let prepared = input.planner.plan_document_selected_with_control(&input.source,
        &input.config.request, input.config.limits, selected, control).map_err(HostedError::SourceMap)?;
    let required = prepared.cohort_requirements(input.config.native.context_tokens).map_err(HostedError::SourceMap)?;
    check_peak(required, ceiling)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.preflight_metadata().chunk_count())
        .map_err(|_| HostedError::SourceMap(Int8SourceMapError::Allocation))?;
    for identity in prepared.execution_identities() {
        poll(control)?;
        check_model_identity(artifact, identity)?;
        check_identity(identity)?;
        let base = input.planner.base_execution_identity();
        if identity.tokenizer_digest != base.tokenizer_digest || identity.template_digest != base.template_digest {
            return Err(HostedError::ModelIdentity);
        }
        admitted.push(identity.clone());
    }
    poll(control)?;
    Ok((prepared, admitted, required))
}

fn reserve_claims(lease: &EngineLease, config: &ExtractionMapConfig,
    required: Int8ExtractionMapCohortRequirement, count: usize, max_result_bytes: u64)
    -> Result<CohortClaims, HostedError> {
    let tokens = (count as u64).checked_mul(u64::from(config.request.budget.max_output_tokens))
        .ok_or(HostedError::Limits("INT8 extraction cohort token arithmetic"))?;
    Ok(CohortClaims {
        _kv: Pending::reserve(lease, MemoryClass::KvPages, required.native.kv_bytes)?.commit()?,
        _scratch: Pending::reserve(lease, MemoryClass::ActivationScratch, sum(&[
            required.native.rope_bytes, required.native.scratch_payload_bound, config.native.allocator_reserve_bytes])?)?.commit()?,
        _workspace: Pending::reserve(lease, MemoryClass::JobBuffers, required.workspace_bytes)?.commit()?,
        _reduction: Pending::reserve(lease, MemoryClass::JobBuffers, reduction_bytes(config, count)?)?,
        output: Some(output_claim(lease, sum(&[max_result_bytes, 4096])?, tokens)?),
    })
}

fn cohort_budget(config: &ExtractionMapConfig, required: Int8ExtractionMapCohortRequirement)
    -> Int8ExtractionMapCohortBudget {
    Int8ExtractionMapCohortBudget { context_limit: config.native.context_tokens,
        native_memory: memory_budget(required.native), max_workspace_bytes: required.workspace_bytes,
        max_result_bytes: required.max_result_bytes }
}

fn check_peak(required: Int8ExtractionMapCohortRequirement, ceiling: Int8ExtractionMapCohortRequirement)
    -> Result<(), HostedError> {
    if required.native.kv_bytes > ceiling.native.kv_bytes
        || required.native.rope_bytes > ceiling.native.rope_bytes
        || required.native.scratch_payload_bound > ceiling.native.scratch_payload_bound
        || required.workspace_bytes > ceiling.workspace_bytes || required.max_result_bytes > ceiling.max_result_bytes {
        return Err(HostedError::Limits("INT8 extraction complete cohort peak exceeds declaration"));
    }
    Ok(())
}
