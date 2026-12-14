//! Complete exact reducers over the owned native source cohort schedule.
//! Every transient row, full evidence frontier and independent verification
//! buffer remains admitted through physical worker join. Final top-k never
//! discounts the population that must be mapped and checked first.
use super::*;
use super::super::{keyphrase_reduction as keyphrase_host, summary as summary_host};
use crate::{
    native_engine::strict_int8::projection::Int8ProjectionExecutor,
    tasks::source_planning::quantized::long::{
        keyphrase_reduction::{Int8CorpusKeyphraseCohortRun, Int8KeyphraseLimits, Int8KeyphrasePreflight},
        summary::{Int8CorpusSummaryCohortRun, Int8SummaryLimits, Int8SummaryPreflight},
    },
};

impl NlpEngine {
    /// Map all original chunks in native INT8 cohorts, independently verify
    /// citation membership, then rank the exact document-wide bullet/evidence
    /// union. This preserves the scalar reducer's semantics and does not add
    /// neural synthesis or an entailment claim.
    #[allow(clippy::too_many_arguments)]
    pub fn summarize_int8_source_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig,
        summary: Int8SummaryLimits, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8CorpusSummaryCohortRun>, HostedError> {
        execute(self, model, source, planner, vocabulary, config, summary, selected, kernel, cancellation)
    }

    /// One fixed numerical team spans every summary map window and the exact
    /// reducer. Input, native, verification and frontier charges outlive every
    /// child on success, failure, cancellation and unwind.
    #[allow(clippy::too_many_arguments)]
    pub fn summarize_int8_source_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig,
        summary: Int8SummaryLimits, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8CorpusSummaryCohortRun>, HostedError> {
        execute_team(self, model, source, planner, vocabulary, config, summary, selected,
            kernel, compute_threads, cancellation)
    }

    /// Map every source chunk in native INT8 cohorts, verify complete original
    /// occurrences and rank the exact phrase union. Only the complete root
    /// applies the requested final phrase count.
    #[allow(clippy::too_many_arguments)]
    pub fn keyphrases_int8_source_cohorts(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig,
        keyphrases: Int8KeyphraseLimits, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8CorpusKeyphraseCohortRun>, HostedError> {
        execute(self, model, source, planner, vocabulary, config, keyphrases, selected, kernel, cancellation)
    }

    /// Persistent workers execute all native phrase windows under one complete
    /// document work grant. Verification and final ranking cannot renew that
    /// grant or release its storage before physical join.
    #[allow(clippy::too_many_arguments)]
    pub fn keyphrases_int8_source_cohorts_with_threads(&self, model: &ResidentInt8, source: String,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig,
        keyphrases: Int8KeyphraseLimits, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8CorpusKeyphraseCohortRun>, HostedError> {
        execute_team(self, model, source, planner, vocabulary, config, keyphrases, selected,
            kernel, compute_threads, cancellation)
    }
}

/// Closed composition of native scheduling with the two exact reducers.
/// This private trait cannot replace plans, outcomes or completion authority.
trait Aggregation: Copy + Send + 'static {
    type Output: Send + 'static;
    type Expected;
    fn validate(self, config: &SourceMapConfig) -> Result<(), HostedError>;
    fn expected<C: DecodeStepControl>(self, prepared: &PreparedInt8SourceMap<'_>, control: &mut C)
        -> Result<Self::Expected, HostedError>;
    fn extra_workspace_bytes(self) -> Result<u64, HostedError>;
    fn max_result_bytes(self) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn run<C: DecodeStepControl>(self, prepared: PreparedInt8SourceMap<'_>, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
        -> Result<Self::Output, HostedError>;
    fn verify<C: DecodeStepControl>(expected: Self::Expected, result: &Self::Output, control: &mut C)
        -> Result<(), HostedError>;
}

impl Aggregation for Int8SummaryLimits {
    type Output = Int8CorpusSummaryCohortRun;
    type Expected = Int8SummaryPreflight;
    fn validate(self, config: &SourceMapConfig) -> Result<(), HostedError> {
        if !matches!(&config.task, SourceMapTask::Summarize(_)) {
            return Err(HostedError::Limits("INT8 summary cohorts require summary maps"));
        }
        self.validate(config.mapping).map_err(summary_host::execution_error)
    }
    fn expected<C: DecodeStepControl>(self, prepared: &PreparedInt8SourceMap<'_>, control: &mut C)
        -> Result<Self::Expected, HostedError> {
        prepared.check_summary(self).map_err(summary_host::execution_error)?;
        prepared.preflight_metadata().summary_with_control(self, control).map_err(summary_host::execution_error)
    }
    fn extra_workspace_bytes(self) -> Result<u64, HostedError> {
        self.cohort_reduction_workspace_bytes().map_err(summary_host::execution_error)
    }
    fn max_result_bytes(self) -> u64 { self.max_result_bytes as u64 }
    fn run<C: DecodeStepControl>(self, prepared: PreparedInt8SourceMap<'_>, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
        -> Result<Self::Output, HostedError> {
        match executor {
            None => prepared.execute_summary_cohorts_with_control(admitted, model, vocabulary, self, budget, kernel, control),
            Some(executor) => prepared.execute_summary_cohorts_with_executor_control(
                admitted, model, vocabulary, self, budget, kernel, executor, control),
        }.map_err(summary_host::execution_error)
    }
    fn verify<C: DecodeStepControl>(expected: Self::Expected, result: &Self::Output, control: &mut C)
        -> Result<(), HostedError> {
        expected.verify_completed_cohorts_with_control(result, control).map_err(summary_host::execution_error)
    }
}

impl Aggregation for Int8KeyphraseLimits {
    type Output = Int8CorpusKeyphraseCohortRun;
    type Expected = Int8KeyphrasePreflight;
    fn validate(self, config: &SourceMapConfig) -> Result<(), HostedError> {
        if !matches!(&config.task, SourceMapTask::Keyphrases(_)) {
            return Err(HostedError::Limits("INT8 keyphrase cohorts require keyphrase maps"));
        }
        self.validate(config.mapping).map_err(keyphrase_host::execution_error)
    }
    fn expected<C: DecodeStepControl>(self, prepared: &PreparedInt8SourceMap<'_>, control: &mut C)
        -> Result<Self::Expected, HostedError> {
        prepared.check_keyphrases(self).map_err(keyphrase_host::execution_error)?;
        prepared.preflight_metadata().keyphrases_with_control(self, control).map_err(keyphrase_host::execution_error)
    }
    fn extra_workspace_bytes(self) -> Result<u64, HostedError> {
        self.cohort_reduction_workspace_bytes().map_err(keyphrase_host::execution_error)
    }
    fn max_result_bytes(self) -> u64 { self.max_result_bytes as u64 }
    fn run<C: DecodeStepControl>(self, prepared: PreparedInt8SourceMap<'_>, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
        -> Result<Self::Output, HostedError> {
        match executor {
            None => prepared.execute_keyphrases_cohorts_with_control(admitted, model, vocabulary, self, budget, kernel, control),
            Some(executor) => prepared.execute_keyphrases_cohorts_with_executor_control(
                admitted, model, vocabulary, self, budget, kernel, executor, control),
        }.map_err(keyphrase_host::execution_error)
    }
    fn verify<C: DecodeStepControl>(expected: Self::Expected, result: &Self::Output, control: &mut C)
        -> Result<(), HostedError> {
        expected.verify_completed_cohorts_with_control(result, control).map_err(keyphrase_host::execution_error)
    }
}

impl Claims {
    fn reserve_aggregate<A: Aggregation>(&mut self, lease: &EngineLease, config: &SourceMapConfig,
        required: Int8SourceMapCohortRequirement, chunks: usize, aggregation: A)
        -> Result<(), HostedError> {
        self.kv = Some(Pending::reserve(lease, MemoryClass::KvPages, required.native.kv_bytes)?);
        self.scratch = Some(Pending::reserve(lease, MemoryClass::ActivationScratch,
            team::scratch_bytes(config.native, required.native, None)?)?);
        self.workspace = Some(Pending::reserve(lease, MemoryClass::JobBuffers, required.workspace_bytes)?);
        self.reduction = Some(Pending::reserve(lease, MemoryClass::JobBuffers,
            aggregate_reduction_bytes(config, chunks, aggregation)?)?);
        // All native token transcripts are transient cohort/frontier storage.
        // Only the exact final reducer and schedule survive in this envelope.
        self.output = Some(output_claim(lease,
            sum(&[aggregation.max_result_bytes(), COHORT_ENVELOPE_BYTES])?, 0)?);
        Ok(())
    }
}

fn aggregate_reduction_bytes<A: Aggregation>(config: &SourceMapConfig, chunks: usize, aggregation: A)
    -> Result<u64, HostedError> {
    aggregation.validate(config)?;
    sum(&[reduction_bytes(config, chunks)?, aggregation.extra_workspace_bytes()?])
}

fn aggregate_requirements<A: Aggregation>(config: &SourceMapConfig, source_bytes: usize,
    planner: &SourceTaskPlanner, aggregation: A, selected: Int8JsonSparseLimits, threads: Option<usize>)
    -> Result<Int8SourceMapCohortRequirement, HostedError> {
    aggregation.validate(config)?;
    let ceiling = request_requirements(config, source_bytes, planner, selected, threads)?;
    let workers = threads.map(|width| dispatch::int8_prefill_team_workspace_bytes(width,
        config.mapping.reduction.map_batch_chunks)).transpose()?.unwrap_or(0);
    // Check the whole declared simultaneous schedule before transferring input.
    // The process ledger reserves the actual partition before the first forward.
    sum(&[ceiling.native.kv_bytes, team::scratch_bytes(config.native, ceiling.native, None)?,
        ceiling.workspace_bytes, workers,
        aggregate_reduction_bytes(config, config.mapping.chunks.max_chunks, aggregation)?,
        aggregation.max_result_bytes(), COHORT_ENVELOPE_BYTES, 4096])?;
    Ok(ceiling)
}

#[allow(clippy::too_many_arguments)]
fn execute<A: Aggregation>(host: &NlpEngine, model: &ResidentInt8, source: String,
    planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig,
    aggregation: A, selected: Int8JsonSparseLimits, kernel: Int8Kernel, cancellation: CancellationToken)
    -> Result<HostedOutput<A::Output>, HostedError> {
    dispatch::preflight(host, config.native.run)?;
    host.check_resident_domain(model)?;
    check_model_identity(model.artifact_identity(), &config.identity)?;
    let ceiling = aggregate_requirements(&config, source.len(), &planner, aggregation, selected, None)?;
    let run = config.native.run;
    let admission = admit_input(host, source, planner, vocabulary, config)?;
    let model = model.clone();
    dispatch::run(host, run, cancellation, move |control| {
        let mut admission = admission;
        let result = execute_owned(&admission.input.value, &mut admission.claims, &admission.lease,
            &model.inner.loaded.value, ceiling, aggregation, selected, kernel, None, control)?;
        drop(admission);
        drop(model);
        Ok(result)
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_team<A: Aggregation>(host: &NlpEngine, model: &ResidentInt8, source: String,
    planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>, config: SourceMapConfig,
    aggregation: A, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
    compute_threads: usize, cancellation: CancellationToken)
    -> Result<HostedInt8TeamResult<A::Output>, HostedError> {
    dispatch::preflight_int8_team(host, config.native.run, compute_threads)?;
    host.check_resident_domain(model)?;
    check_model_identity(model.artifact_identity(), &config.identity)?;
    let ceiling = aggregate_requirements(&config, source.len(), &planner, aggregation, selected, Some(compute_threads))?;
    let run = config.native.run;
    let rows = config.mapping.reduction.map_batch_chunks;
    let admission = admit_input(host, source, planner, vocabulary, config)?;
    dispatch::run_int8_prefill_team(host, run, cancellation, model.clone(), compute_threads,
        kernel, rows, admission, move |model, admission, control, team| {
            let result = execute_owned(&admission.input.value, &mut admission.claims, &admission.lease,
                model, ceiling, aggregation, selected, kernel, Some(&mut *team), control)?;
            Ok(HostedInt8TeamResult::from_guarded(result, team.stats().into()))
        })
}

#[allow(clippy::too_many_arguments)]
fn execute_owned<C: DecodeStepControl, A: Aggregation>(input: &SourceMapInput, claims: &mut Claims,
    lease: &EngineLease, model: &CurrentCandidateInt8Model, ceiling: Int8SourceMapCohortRequirement,
    aggregation: A, selected: Int8JsonSparseLimits, kernel: Int8Kernel,
    executor: Option<&mut dyn Int8ProjectionExecutor>, control: &mut C)
    -> Result<HostedOutput<A::Output>, HostedError> {
    let config = &input.config;
    let (prepared, admitted) = prepare(input, model.artifact_identity(), selected, control)?;
    // Capture complete-source and reducer authority before consuming the plan.
    // The result and its public counters are never their own authority.
    let expected = aggregation.expected(&prepared, control)?;
    let required = prepared.cohort_requirements(config.native.context_tokens).map_err(HostedError::SourceMap)?;
    check_peak(required, ceiling)?;
    let budget = Int8SourceMapCohortBudget { context_limit: config.native.context_tokens,
        native_memory: memory_budget(required.native), max_workspace_bytes: required.workspace_bytes,
        max_result_bytes: required.max_result_bytes };
    prepared.preflight_cohorts_with_control(&admitted, model.artifact_identity(), &input.vocabulary, budget, control)
        .map_err(HostedError::SourceMap)?;
    claims.reserve_aggregate(lease, config, required, prepared.chunk_count(), aggregation)?;
    claims.commit_native()?;
    let result = aggregation.run(prepared, &admitted, model, &input.vocabulary, budget, kernel, executor, control)?;
    A::verify(expected, &result, control)?;
    poll(control)?;
    drop(admitted);
    claims.finish(result)
}

#[cfg(test)] mod tests;
