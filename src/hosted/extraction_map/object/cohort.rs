//! One charged complete partial-object map, native cohort peak and exact reduce.
use super::*;
use crate::{
    batch::extract::quantized::long::{cohort::{Int8ExtractionMapCohortBudget,
        Int8ExtractionMapCohortRequirement, COHORT_ENVELOPE_BYTES},
        object::cohort::Int8ObjectExtractionMapCohortRun},
    native_engine::constrained_int8::sparse::Int8JsonSparseLimits,
};

impl Int8ObjectExtractionMapConfig {
    /// Model-free native window ceiling. Complete retained map, both original
    /// and partial schemas, and exact reconciliation remain additional grants
    /// from workspace_bytes; the final envelope retains its own output claim.
    pub fn cohort_requirements(&self) -> Result<Int8ExtractionMapCohortRequirement, HostedError> {
        self.limits().reconciliation_workspace_bytes().map_err(object_error)?;
        self.mapping.cohort_requirements()
    }
}

struct ObjectCohortClaims {
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _workspace: CommittedMemory,
    _reduction: Pending,
    output: Option<Pending>,
}

/// Dispatch owns this outside the scoped callback. Original source, both
/// schema declarations, complete map/reducer and all native charges survive
/// cancellation or unwind until the fixed worker team physically joins.
struct ObjectCohortAdmission {
    input: Charged<ObjectInput>,
    _object_workspace: Pending,
    claims: Option<ObjectCohortClaims>,
    lease: EngineLease,
}
impl ObjectCohortAdmission {
    fn finish(&mut self, result: Int8ObjectExtractionMapCohortRun)
        -> Result<HostedOutput<Int8ObjectExtractionMapCohortRun>, HostedError> {
        let output = self.claims.as_mut().and_then(|claims| claims.output.take())
            .ok_or(HostedError::Limits("INT8 object cohort output admission consumed"))?;
        match output.commit() {
            Ok(memory) => Ok(GuardedOutput::new(result, memory)),
            Err(error) => { drop(result); Err(error) }
        }
    }
}

impl NlpEngine {
    /// Extract bounded cohorts of partial root objects and reconcile all
    /// original chunks once. Equal exact values retain their origins; missing
    /// required properties, conflicts and exhausted global verification refuse
    /// the complete invocation without publishing a successful prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_object_document_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<Int8ObjectExtractionPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: Int8ObjectExtractionMapConfig, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8ObjectExtractionMapCohortRun>, HostedError> {
        dispatch::preflight(self, config.mapping.native.run)?;
        let ceiling = validate_cohort(self, model, &source, &planner, &config, selected)?;
        let run = config.mapping.native.run;
        let mut admission = admit(self, source, planner, vocabulary, config)?;
        let model = model.clone();
        dispatch::run(self, run, cancellation, move |control| {
            let input = &admission.input.value;
            let (prepared, admitted, required) = prepare_cohort(input, model.artifact_identity(),
                selected, ceiling, control)?;
            let expected = prepared.preflight_metadata();
            let budget = cohort_budget(&input.config.mapping, required);
            prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                &input.vocabulary, budget, control).map_err(object_error)?;
            admission.claims = Some(reserve_claims(&admission.lease, &input.config.mapping, required,
                expected.chunk_count(), prepared.max_result_bytes())?);
            let result = prepared.execute_cohorts_with_control(&admitted, &model.inner.loaded.value,
                &input.vocabulary, budget, kernel, control).map_err(object_error)?;
            expected.verify_completed_cohorts_with_control(&result, control).map_err(object_error)?;
            poll(control)?;
            admission.finish(result)
        })
    }

    /// One persistent numerical team spans all native windows and the complete
    /// original-schema finalizer. Worker count and native cohort row capacity
    /// are independently admitted; neither renews whole-document allowances.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_object_document_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<Int8ObjectExtractionPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: Int8ObjectExtractionMapConfig, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ObjectExtractionMapCohortRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.mapping.native.run, compute_threads)?;
        let ceiling = validate_cohort(self, model, &source, &planner, &config, selected)?;
        let rows = config.mapping.limits.mapping.reduction.map_batch_chunks;
        let workers = dispatch::int8_prefill_team_workspace_bytes(compute_threads, rows)?;
        sum(&[ceiling.native.kv_bytes, ceiling.native.rope_bytes,
            ceiling.native.scratch_payload_bound, config.mapping.native.allocator_reserve_bytes,
            ceiling.workspace_bytes, config.object_workspace_bytes(planner.compiler_limits())?, workers])?;
        let run = config.mapping.native.run;
        let admission = admit(self, source, planner, vocabulary, config)?;
        dispatch::run_int8_prefill_team(self, run, cancellation, model.clone(), compute_threads,
            kernel, rows, admission, move |model, admission, control, team| {
                let input = &admission.input.value;
                let (prepared, admitted, required) = prepare_cohort(input, model.artifact_identity(),
                    selected, ceiling, control)?;
                let expected = prepared.preflight_metadata();
                let budget = cohort_budget(&input.config.mapping, required);
                prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(),
                    &input.vocabulary, budget, control).map_err(object_error)?;
                admission.claims = Some(reserve_claims(&admission.lease, &input.config.mapping, required,
                    expected.chunk_count(), prepared.max_result_bytes())?);
                let result = prepared.execute_cohorts_with_executor_control(&admitted, model,
                    &input.vocabulary, budget, kernel, team, control).map_err(object_error)?;
                expected.verify_completed_cohorts_with_control(&result, control).map_err(object_error)?;
                poll(control)?;
                let compute = team.stats().into();
                Ok(HostedInt8TeamResult::from_guarded(admission.finish(result)?, compute))
            })
    }
}

fn validate_cohort(host: &NlpEngine, model: &ResidentInt8, source: &str,
    planner: &Int8ObjectExtractionPlanner, config: &Int8ObjectExtractionMapConfig, selected: Int8JsonSparseLimits)
    -> Result<Int8ExtractionMapCohortRequirement, HostedError> {
    host.check_resident_domain(model)?;
    selected.validate().map_err(|_| HostedError::Limits("INT8 object selected-row bound"))?;
    planner.map_document_encoding_workspace_bytes().map_err(HostedError::BatchSetup)?;
    let identity = planner.base_execution_identity();
    check_model_identity(model.artifact_identity(), identity)?;
    let row = requirements(config.mapping.native)?;
    validate(&config.mapping, identity, source.len(), row.kv_bytes)?;
    config.object_workspace_bytes(planner.compiler_limits())?;
    config.cohort_requirements()
}

fn admit(host: &NlpEngine, source: String, planner: Arc<Int8ObjectExtractionPlanner>,
    vocabulary: Arc<ExtractionVocabulary>, config: Int8ObjectExtractionMapConfig)
    -> Result<ObjectCohortAdmission, HostedError> {
    let lease = host.resources().acquire_lease();
    let bytes = input_bytes(source.capacity(), &config.mapping, planner.base_planner())?;
    // Deriving the partial declaration must never run before BOTH complete
    // schemas and the original-object reconciliation peak are admitted.
    let object_workspace = Pending::reserve(&lease, MemoryClass::JobBuffers,
        config.object_workspace_bytes(planner.compiler_limits())?)?;
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
        || Ok(ObjectInput { source, planner, vocabulary, config }))?;
    Ok(ObjectCohortAdmission { input, _object_workspace: object_workspace, claims: None, lease })
}

fn prepare_cohort<'s>(input: &'s ObjectInput, artifact: &ArtifactIdentity,
    selected: Int8JsonSparseLimits, ceiling: Int8ExtractionMapCohortRequirement, control: &mut RunControl)
    -> Result<(PreparedInt8ObjectExtractionMap<'s>, Vec<ExecutionIdentity>, Int8ExtractionMapCohortRequirement), HostedError> {
    poll(control)?;
    let prepared = input.planner.plan_document_selected_with_control(&input.source,
        &input.config.mapping.request, input.config.limits(), selected, control).map_err(object_error)?;
    let required = prepared.cohort_requirements(input.config.mapping.native.context_tokens).map_err(object_error)?;
    check_peak(required, ceiling)?;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.preflight_metadata().chunk_count())
        .map_err(|_| HostedError::Limits("INT8 object cohort identity storage"))?;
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
    -> Result<ObjectCohortClaims, HostedError> {
    let tokens = (count as u64).checked_mul(u64::from(config.request.budget.max_output_tokens))
        .ok_or(HostedError::Limits("INT8 object cohort token arithmetic"))?;
    Ok(ObjectCohortClaims {
        _kv: Pending::reserve(lease, MemoryClass::KvPages, required.native.kv_bytes)?.commit()?,
        _scratch: Pending::reserve(lease, MemoryClass::ActivationScratch, sum(&[
            required.native.rope_bytes, required.native.scratch_payload_bound, config.native.allocator_reserve_bytes])?)?.commit()?,
        _workspace: Pending::reserve(lease, MemoryClass::JobBuffers, required.workspace_bytes)?.commit()?,
        _reduction: Pending::reserve(lease, MemoryClass::JobBuffers, reduction_bytes(config, count)?)?,
        output: Some(output_claim(lease, sum(&[max_result_bytes, COHORT_ENVELOPE_BYTES])?, tokens)?),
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
        return Err(HostedError::Limits("INT8 object complete cohort peak exceeds declaration"));
    }
    Ok(())
}

#[cfg(test)] mod tests;
