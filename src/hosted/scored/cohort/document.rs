//! Explicit finite all-or-nothing document cohorts on one resident model.
//! Complete task heads retain their original identities, budgets and finalizers.
use super::*;
use crate::native_engine::{portable_int8::batch::MAX_BATCH_ROWS, simd::Int8Kernel,
    strict_int8::scoring::cohort::{required_task_workspace_bytes, INT8_SCORING_COHORT_EXECUTION}};

// Only the three repository-owned sealed task adapters enter this host path.
// There is no public callback that can supply synthetic heads or finalizers.
trait Documents: Plan + Sized {
    fn execute_documents<C: DecodeStepControl>(documents: &[(&Self, &ExecutionIdentity)],
        engine: &mut Int8CohortEngine<'_>, budget: Int8ScoringCohortBudget, control: &mut C)
        -> Result<Int8ScoredCohort<Vec<Self::Output>>, HostedError>;
}
impl Documents for PreparedInt8Classification {
    fn execute_documents<C: DecodeStepControl>(documents: &[(&Self, &ExecutionIdentity)],
        engine: &mut Int8CohortEngine<'_>, budget: Int8ScoringCohortBudget, control: &mut C)
        -> Result<Int8ScoredCohort<Vec<Self::Output>>, HostedError> {
        Self::execute_document_cohort_with_control(documents, engine, budget, control)
            .map_err(HostedError::Classification)
    }
}
impl Documents for PreparedInt8Sentiment {
    fn execute_documents<C: DecodeStepControl>(documents: &[(&Self, &ExecutionIdentity)],
        engine: &mut Int8CohortEngine<'_>, budget: Int8ScoringCohortBudget, control: &mut C)
        -> Result<Int8ScoredCohort<Vec<Self::Output>>, HostedError> {
        Self::execute_document_cohort_with_control(documents, engine, budget, control)
            .map_err(HostedError::Sentiment)
    }
}
impl Documents for PreparedInt8Judge {
    fn execute_documents<C: DecodeStepControl>(documents: &[(&Self, &ExecutionIdentity)],
        engine: &mut Int8CohortEngine<'_>, budget: Int8ScoringCohortBudget, control: &mut C)
        -> Result<Int8ScoredCohort<Vec<Self::Output>>, HostedError> {
        Self::execute_document_cohort_with_control(documents, engine, budget, control)
            .map_err(HostedError::Judge)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PopulationFacts {
    documents: usize, heads: usize, work: Int8Work,
    output_bytes: u64, retained_output_bytes: u64,
}
struct DocumentInput<P> { documents: Vec<P>, contexts: Vec<usize>, facts: PopulationFacts }

// The input owns every actual plan and its outer Vec capacity. It remains
// outside the numerical callback until all scoped workers physically join.
struct DocumentAdmission<P> {
    input: Charged<DocumentInput<P>>,
    required: Int8MemoryRequirement,
    kv: Option<Pending>, scratch: Option<Pending>, output: Option<Pending>,
    _kv: Option<CommittedMemory>, _scratch: Option<CommittedMemory>, _lease: EngineLease,
}
impl<P> DocumentAdmission<P> {
    fn commit_native(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take().ok_or(HostedError::Limits("document cohort KV consumed"))?.commit()?);
        self._scratch = Some(self.scratch.take().ok_or(HostedError::Limits("document cohort scratch consumed"))?.commit()?);
        Ok(())
    }
    fn finish<T>(&mut self, result: T) -> Result<HostedOutput<T>, HostedError> {
        let pending = self.output.take().ok_or(HostedError::Limits("document cohort output consumed"))?;
        match pending.commit() {
            Ok(memory) => Ok(GuardedOutput::new(result, memory)),
            Err(error) => { drop(result); Err(error) }
        }
    }
}

impl NlpEngine {
    /// Group complete exclusive or independent multi-label documents in one
    /// native cohort. The 64-row limit counts every document's internal head.
    /// Preparation covers ALL retained plans; work and output caps cover the
    /// complete finite invocation, with no partial record success or retry.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_classify_document_cohort(&self, model: &ResidentInt8,
        documents: Vec<PreparedInt8Classification>, native: NativeLimits,
        preparation_reserve_bytes: u64, max_model_work: Int8Work, max_output_bytes: u64,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8ScoredCohort<Vec<Int8ClassificationRun>>>, HostedError> {
        execute_documents(self, model, documents, native, preparation_reserve_bytes,
            max_model_work, max_output_bytes, cancellation)
    }

    /// Independent sentiment axes keep their original probability spaces,
    /// calibration provenance and per-document finalizers in stable order.
    /// One failed document discards this entire explicitly finite cohort.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_sentiment_document_cohort(&self, model: &ResidentInt8,
        documents: Vec<PreparedInt8Sentiment>, native: NativeLimits,
        preparation_reserve_bytes: u64, max_model_work: Int8Work, max_output_bytes: u64,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8ScoredCohort<Vec<Int8SentimentRun>>>, HostedError> {
        execute_documents(self, model, documents, native, preparation_reserve_bytes,
            max_model_work, max_output_bytes, cancellation)
    }

    /// Retain both pairwise orders, every rubric criterion and all source/
    /// evidence heads of every complete judgment. These finite all-or-nothing
    /// semantics do not change streaming corpus or durable-job record policy.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_judge_document_cohort(&self, model: &ResidentInt8,
        documents: Vec<PreparedInt8Judge>, native: NativeLimits,
        preparation_reserve_bytes: u64, max_model_work: Int8Work, max_output_bytes: u64,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8ScoredCohort<Vec<Int8JudgeRun>>>, HostedError> {
        execute_documents(self, model, documents, native, preparation_reserve_bytes,
            max_model_work, max_output_bytes, cancellation)
    }

    /// One persistent projection team serves every head of every document.
    /// Its fixed row storage covers the full native cohort; compute_threads
    /// includes the coordinator and must be at least two.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_classify_document_cohort_with_threads(&self, model: &ResidentInt8,
        documents: Vec<PreparedInt8Classification>, native: NativeLimits,
        preparation_reserve_bytes: u64, max_model_work: Int8Work, max_output_bytes: u64,
        kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ScoredCohort<Vec<Int8ClassificationRun>>>, HostedError> {
        execute_documents_team(self, model, documents, native, preparation_reserve_bytes,
            max_model_work, max_output_bytes, kernel, compute_threads, cancellation)
    }

    /// Share one fixed team without merging independent sentiment axes into
    /// an exclusive class or changing any admitted score-space policy.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_sentiment_document_cohort_with_threads(&self, model: &ResidentInt8,
        documents: Vec<PreparedInt8Sentiment>, native: NativeLimits,
        preparation_reserve_bytes: u64, max_model_work: Int8Work, max_output_bytes: u64,
        kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ScoredCohort<Vec<Int8SentimentRun>>>, HostedError> {
        execute_documents_team(self, model, documents, native, preparation_reserve_bytes,
            max_model_work, max_output_bytes, kernel, compute_threads, cancellation)
    }

    /// Complete model-bound judgments share grouped projection rows and one
    /// physically joined team. No worker or scheduling window renews work.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_judge_document_cohort_with_threads(&self, model: &ResidentInt8,
        documents: Vec<PreparedInt8Judge>, native: NativeLimits,
        preparation_reserve_bytes: u64, max_model_work: Int8Work, max_output_bytes: u64,
        kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8ScoredCohort<Vec<Int8JudgeRun>>>, HostedError> {
        execute_documents_team(self, model, documents, native, preparation_reserve_bytes,
            max_model_work, max_output_bytes, kernel, compute_threads, cancellation)
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_documents<P: Documents>(host: &NlpEngine, model: &ResidentInt8, documents: Vec<P>,
    native: NativeLimits, preparation: u64, max_work: Int8Work, output_bytes: u64,
    cancellation: CancellationToken)
    -> Result<HostedOutput<Int8ScoredCohort<Vec<P::Output>>>, HostedError> {
    dispatch::preflight(host, native.run)?;
    host.check_resident_domain(model)?;
    let admission = admit_documents(host, model.artifact_identity(), documents, native,
        preparation, max_work, output_bytes, None)?;
    let model = model.clone();
    dispatch::run(host, native.run, cancellation, move |control| {
        let mut admission = admission;
        checkpoint(control)?;
        admission.commit_native()?;
        let mut engine = model.inner.loaded.value.cohort_engine(
            &admission.input.value.contexts, memory_budget(admission.required)).map_err(HostedError::Model)?;
        let result = execute_admitted(&admission.input.value, &mut engine, admission.required, control)?;
        drop(engine);
        admission.finish(result)
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_documents_team<P: Documents>(host: &NlpEngine, model: &ResidentInt8, documents: Vec<P>,
    native: NativeLimits, preparation: u64, max_work: Int8Work, output_bytes: u64,
    kernel: Int8Kernel, width: usize, cancellation: CancellationToken)
    -> Result<HostedInt8TeamResult<Int8ScoredCohort<Vec<P::Output>>>, HostedError> {
    dispatch::preflight_int8_team(host, native.run, width)?;
    host.check_resident_domain(model)?;
    let admission = admit_documents(host, model.artifact_identity(), documents, native,
        preparation, max_work, output_bytes, Some(width))?;
    let rows = admission.input.value.facts.heads;
    dispatch::run_int8_prefill_team(host, native.run, cancellation, model.clone(), width, kernel,
        rows, admission, move |model, admission, control, team| {
            checkpoint(control)?;
            admission.commit_native()?;
            let mut engine = model.cohort_engine(&admission.input.value.contexts, memory_budget(admission.required))
                .map_err(HostedError::Model)?.with_kernel(kernel)
                .with_projection_executor(team).map_err(HostedError::Native)?;
            let result = execute_admitted(&admission.input.value, &mut engine, admission.required, control)?;
            drop(engine);
            let compute = team.stats().into();
            Ok(HostedInt8TeamResult::from_guarded(admission.finish(result)?, compute))
        })
}

#[allow(clippy::too_many_arguments)]
fn admit_documents<P: Documents>(host: &NlpEngine, model: &ArtifactIdentity, documents: Vec<P>,
    native: NativeLimits, preparation: u64, max_work: Int8Work, output_bytes: u64, width: Option<usize>)
    -> Result<DocumentAdmission<P>, HostedError> {
    let facts = population_facts(documents.iter().map(|plan| plan.facts()), native,
        preparation, max_work, output_bytes)?;
    for plan in &documents { check_model_identity(model, plan.identity())?; }
    // The caller's explicit whole-population grant covers opaque retained
    // plan allocations. The actual moved outer vector and derived transient
    // prompt/cursor/head/result storage are additional, not hidden discounts.
    let bytes = input_bytes::<P>(preparation, documents.capacity(), facts)?;
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?, || {
        let contexts = population_contexts(&documents, facts, native)?;
        Ok(DocumentInput { documents, contexts, facts })
    })?;
    let required = Int8MemoryRequirement::for_cohort(&input.value.contexts).map_err(HostedError::Native)?;
    let scratch_bytes = sum(&[required.rope_bytes, required.scratch_payload_bound, native.allocator_reserve_bytes])?;
    let worker_bytes = width.map(|width| dispatch::int8_prefill_team_workspace_bytes(width, facts.heads))
        .transpose()?.unwrap_or(0);
    sum(&[bytes, required.kv_bytes, scratch_bytes, worker_bytes, output_bytes.checked_mul(4)
        .and_then(|n| n.checked_add(4096)).ok_or(HostedError::Limits("document cohort output arithmetic"))?])?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, scratch_bytes)?;
    let output = output_claim(&lease, output_bytes, 0)?;
    Ok(DocumentAdmission { input, required, kv: Some(kv), scratch: Some(scratch), output: Some(output),
        _kv: None, _scratch: None, _lease: lease })
}

fn population_facts(facts: impl IntoIterator<Item = Facts>, native: NativeLimits,
    preparation: u64, max_work: Int8Work, output_bytes: u64) -> Result<PopulationFacts, HostedError> {
    if !(1..=64 * 1024 * 1024).contains(&output_bytes) {
        return Err(HostedError::Limits("document cohort complete output"));
    }
    let mut total = PopulationFacts { documents: 0, heads: 0, work: Int8Work::default(),
        output_bytes, retained_output_bytes: 0 };
    for facts in facts {
        validate_work(facts, native, preparation, max_work)?;
        total.documents = total.documents.checked_add(1).ok_or(HostedError::Limits("document cohort count"))?;
        total.heads = total.heads.checked_add(facts.heads).ok_or(HostedError::Limits("document cohort head count"))?;
        if total.documents > MAX_BATCH_ROWS || total.heads > MAX_BATCH_ROWS {
            return Err(HostedError::Limits("document cohort exceeds native head capacity"));
        }
        total.work = total.work.checked_add(facts.work).map_err(HostedError::Native)?;
        total.retained_output_bytes = total.retained_output_bytes.checked_add(facts.output_bytes)
            .ok_or(HostedError::Limits("document cohort retained output arithmetic"))?;
    }
    if total.documents == 0 || total.heads == 0
        || total.work.forward_positions > max_work.forward_positions
        || total.work.projected_logits > max_work.projected_logits
        || total.work.attention_pairs > max_work.attention_pairs
        || !total.work.projections.fits(max_work.projections) {
        return Err(HostedError::Limits("document cohort complete work or membership"));
    }
    Ok(total)
}

fn input_bytes<P>(preparation: u64, capacity: usize, facts: PopulationFacts) -> Result<u64, HostedError> {
    if capacity < facts.documents { return Err(HostedError::Limits("document cohort vector capacity")); }
    let vector = (capacity as u64).checked_mul(std::mem::size_of::<P>() as u64)
        .ok_or(HostedError::Limits("document cohort vector arithmetic"))?;
    let transient = required_task_workspace_bytes(facts.work, facts.heads, facts.output_bytes)
        .map_err(|_| HostedError::Limits("document cohort task workspace"))?;
    // Complete per-document results can coexist before final outer-size
    // refusal. A small aggregate output cap cannot discount those owners;
    // their original caps are summed independently, without a 64-MiB clamp.
    let retained = facts.retained_output_bytes.checked_mul(8)
        .ok_or(HostedError::Limits("document cohort retained output arithmetic"))?;
    sum(&[preparation, vector, transient, retained])
}

fn population_contexts<P: Plan>(documents: &[P], facts: PopulationFacts, native: NativeLimits)
    -> Result<Vec<usize>, HostedError> {
    if documents.len() != facts.documents { return Err(HostedError::Limits("document cohort membership")); }
    let mut contexts = Vec::new();
    contexts.try_reserve_exact(facts.heads).map_err(|_| HostedError::Limits("document cohort context allocation"))?;
    for plan in documents {
        let rows = plan.contexts()?;
        // Each original task grants the sum of ALL its simultaneously
        // resident capacities, never the largest row or another task's spare.
        append_contexts(&mut contexts, plan.facts(), native, &rows, facts.heads)?;
    }
    if contexts.len() != facts.heads { return Err(HostedError::Limits("document cohort missing heads")); }
    Ok(contexts)
}

fn append_contexts(contexts: &mut Vec<usize>, facts: Facts, native: NativeLimits, rows: &[usize],
    total_heads: usize) -> Result<(), HostedError> {
    geometry(facts, native, rows)?;
    if contexts.len().checked_add(rows.len()).is_none_or(|count| count > total_heads) {
        return Err(HostedError::Limits("document cohort context count"));
    }
    contexts.extend_from_slice(rows);
    Ok(())
}

fn execute_admitted<P: Documents>(input: &DocumentInput<P>, engine: &mut Int8CohortEngine<'_>,
    required: Int8MemoryRequirement, control: &mut impl DecodeStepControl)
    -> Result<Int8ScoredCohort<Vec<P::Output>>, HostedError> {
    checkpoint(control)?;
    let mut documents = Vec::new();
    documents.try_reserve_exact(input.documents.len())
        .map_err(|_| HostedError::Limits("document cohort identity allocation"))?;
    for plan in &input.documents {
        checkpoint(control)?;
        documents.push((plan, plan.identity()));
    }
    let result = P::execute_documents(&documents, engine, Int8ScoringCohortBudget {
        native: Int8RunBudget::exact(input.facts.work), max_kv_bytes: required.kv_bytes,
        max_output_bytes: input.facts.output_bytes,
    }, control)?;
    engine.check_idle().map_err(HostedError::Native)?;
    if result.schema_version != 1 || result.execution != INT8_SCORING_COHORT_EXECUTION
        || result.output.len() != input.facts.documents || result.group_steps == 0
        || result.group_steps > input.facts.work.forward_positions || result.projection_groups == 0 {
        return Err(HostedError::Limits("document cohort incomplete native result"));
    }
    checkpoint(control)?;
    Ok(result)
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(HostedError::Native(StrictInt8Error::Cancelled(cause))),
        None => Ok(()),
    }
}

#[cfg(test)] mod tests;
