//! Closed task composition: physical geometry and complete native-head handoff.
//! The task's existing semantic finalizer still owns decisions and labels.
use super::*;

pub(crate) fn contexts(schedules: &[CandidateSchedule]) -> Result<Vec<usize>, Int8ScoringError> {
    check_count(schedules.len())?;
    let mut contexts = reserve(schedules.len())?;
    for schedule in schedules {
        if schedule.context == 0 || schedule.context > DEFAULT_ADMITTED_CONTEXT_CAP { return Err(Int8ScoringError::Input); }
        contexts.push(schedule.context);
    }
    Ok(contexts)
}

/// Only repository-owned sealed tasks implement this adapter. Public callers
/// cannot inject native scores, head boundaries or substitute finalizers.
pub(crate) trait DocumentPlan {
    type Output: Serialize;
    type Error: From<Int8ScoringError>;
    fn schedules(&self) -> &[CandidateSchedule];
    fn work(&self) -> Int8Work;
    fn kv_cap(&self) -> u64;
    fn output_cap(&self) -> u64;
    fn verify_document(&self, admitted: &ExecutionIdentity, model: &ArtifactIdentity)
        -> Result<(), Self::Error>;
    fn prompts<C: DecodeStepControl>(&self, control: &mut C) -> Result<Vec<Vec<u32>>, Self::Error>;
    fn append_requests<'a>(&'a self, admitted: &'a ExecutionIdentity, prompts: &'a [Vec<u32>],
        budget: Int8ScoringCohortBudget, requests: &mut Vec<CompiledRequest<'a>>) -> Result<(), Self::Error>;
    fn finish_document<C: DecodeStepControl>(&self, heads: &mut std::vec::IntoIter<Int8CandidateRun>,
        control: &mut C) -> Result<Self::Output, Self::Error>;
}

/// Execute one real native cohort over every complete document head. Existing
/// semantic finalizers remain within the exclusive failure-poisoning session.
pub(crate) fn execute_documents<P: DocumentPlan, C: DecodeStepControl>(
    documents: &[(&P, &ExecutionIdentity)], engine: &mut Int8CohortEngine<'_>,
    budget: Int8ScoringCohortBudget, control: &mut C,
) -> Result<Int8ScoredCohort<Vec<P::Output>>, P::Error> {
    checkpoint(control).map_err(P::Error::from)?;
    check_count(documents.len()).map_err(P::Error::from)?;
    engine.check_idle().map_err(Int8ScoringError::from).map_err(P::Error::from)?;
    for &(plan, identity) in documents {
        checkpoint(control).map_err(P::Error::from)?;
        plan.verify_document(identity, engine.artifact_identity())?;
    }
    let mut capacities = reserve(engine.sequence_count()).map_err(P::Error::from)?;
    for slot in 0..engine.sequence_count() {
        capacities.push(engine.capacity(slot).map_err(Int8ScoringError::from).map_err(P::Error::from)?);
    }
    let (schedules, work) = document_layout(documents, &capacities, budget).map_err(P::Error::from)?;
    let mut prompts = reserve(documents.len()).map_err(P::Error::from)?;
    for &(plan, _) in documents { prompts.push(plan.prompts(control)?); }
    let mut requests = reserve(schedules.len()).map_err(P::Error::from)?;
    for (&(plan, identity), prompts) in documents.iter().zip(&prompts) {
        let start = requests.len();
        plan.append_requests(identity, prompts, budget, &mut requests)?;
        if requests.len() - start != plan.schedules().len() {
            return Err(P::Error::from(Int8ScoringError::Accounting));
        }
    }
    execute_compiled_with(engine, &requests, budget, control, |run, control|
        finish_documents(documents, run, &schedules, work, budget.max_output_bytes, control))
}

/// Price actual resident capacities per document. Its original KV ceiling
/// covers ALL simultaneous heads, including unused capacity in supplied rows.
pub(crate) fn document_layout<P: DocumentPlan>(documents: &[(&P, &ExecutionIdentity)],
    capacities: &[usize], budget: Int8ScoringCohortBudget,
) -> Result<(Vec<CandidateSchedule>, Int8Work), Int8ScoringError> {
    check_count(documents.len())?; check_count(capacities.len())?;
    check_output_limit(budget.max_output_bytes)?;
    let mut schedules = reserve(capacities.len())?;
    let mut work = Int8Work::default(); let mut kv = 0_u64;
    for &(plan, identity) in documents {
        check_count(plan.schedules().len())?; check_output_limit(plan.output_cap())?;
        same_model(documents[0].1, identity)?;
        let mut document_work = Int8Work::default(); let mut document_kv = 0_u64;
        for &schedule in plan.schedules() {
            let capacity = *capacities.get(schedules.len()).ok_or(Int8ScoringError::Input)?;
            if capacity == 0 || capacity > DEFAULT_ADMITTED_CONTEXT_CAP {
                return Err(StrictInt8Error::Context.into());
            }
            check_capacity(schedule, capacity, Int8ScoringBudget {
                native: Int8RunBudget::exact(schedule.model), max_kv_bytes: plan.kv_cap().min(budget.max_kv_bytes) })?;
            document_kv = add(document_kv, mul(capacity as u64, KV_BYTES_PER_TOKEN as u64)?)?;
            document_work = document_work.checked_add(schedule.model)?;
            schedules.push(schedule);
        }
        if document_work != plan.work() { return Err(Int8ScoringError::Accounting); }
        if document_kv > plan.kv_cap() { return Err(StrictInt8Error::Memory.into()); }
        work = work.checked_add(document_work)?; kv = add(kv, document_kv)?;
    }
    if schedules.len() != capacities.len() { return Err(Int8ScoringError::Input); }
    if kv > budget.max_kv_bytes { return Err(StrictInt8Error::Memory.into()); }
    if work.forward_positions > budget.native.max_forward_positions || work.attention_pairs > budget.native.max_attention_pairs
        || !work.projections.fits(budget.native.max_projection_work) { return Err(StrictInt8Error::Work.into()); }
    Ok((schedules, work))
}

pub(crate) fn finish_documents<P: DocumentPlan, C: DecodeStepControl>(documents: &[(&P, &ExecutionIdentity)],
    run: Int8CandidateCohortRun, schedules: &[CandidateSchedule], work: Int8Work, cap: u64, control: &mut C,
) -> Result<Int8ScoredCohort<Vec<P::Output>>, P::Error> {
    finish(run, schedules, work, cap, |heads| {
        let mut output = reserve(documents.len()).map_err(P::Error::from)?;
        for &(plan, _) in documents {
            checkpoint(control).map_err(P::Error::from)?;
            let remaining = heads.len();
            let result = plan.finish_document(heads, control)?;
            if remaining.checked_sub(heads.len()) != Some(plan.schedules().len()) {
                return Err(P::Error::from(Int8ScoringError::Accounting));
            }
            check_output(&result, plan.output_cap()).map_err(P::Error::from)?;
            output.push(result);
        }
        checkpoint(control).map_err(P::Error::from)?;
        Ok(output)
    })
}

pub(crate) fn finish<T, E, F>(run: Int8CandidateCohortRun, schedules: &[CandidateSchedule], expected: Int8Work,
    cap: u64, finalize: F) -> Result<Int8ScoredCohort<T>, E>
where T: Serialize, E: From<Int8ScoringError>, F: FnOnce(&mut std::vec::IntoIter<Int8CandidateRun>) -> Result<T, E> {
    let validate = (|| -> Result<(), Int8ScoringError> {
        check_count(schedules.len())?;
        if run.schema_version != 1 || run.execution != INT8_SCORING_COHORT_EXECUTION
            || run.numerics_profile != STRICT_INT8_PROFILE || run.model_work != expected
            || run.heads.len() != schedules.len() || run.group_steps == 0 || run.group_steps > expected.forward_positions {
            return Err(Int8ScoringError::Accounting);
        }
        let mut work = Int8Work::default(); let mut projections = 0_u64;
        for (head, schedule) in run.heads.iter().zip(schedules) {
            if head.schema_version != 1 || head.execution != INT8_SCORING_EXECUTION
                || head.numerics_profile != STRICT_INT8_PROFILE || head.model_work != schedule.model
                || head.scores.work != schedule.scoring || head.rewound_positions != schedule.rewound {
                return Err(Int8ScoringError::Accounting);
            }
            work = work.checked_add(head.model_work)?;
            projections = add(projections, schedule.scoring.prefix_evaluations as u64)?;
        }
        if work != expected || run.projection_groups == 0 || run.projection_groups > projections {
            return Err(Int8ScoringError::Accounting);
        }
        Ok(())
    })();
    validate.map_err(E::from)?;
    let mut heads = run.heads.into_iter();
    let output = finalize(&mut heads)?;
    if heads.next().is_some() { return Err(E::from(Int8ScoringError::Accounting)); }
    let result = Int8ScoredCohort { schema_version: 1, execution: INT8_SCORING_COHORT_EXECUTION.to_owned(),
        group_steps: run.group_steps, projection_groups: run.projection_groups, output };
    check_output(&result, cap).map_err(E::from)?;
    Ok(result)
}

#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;
    use crate::execution_identity::{NumericsProfile, ThinkingMode, ToolMode};
    pub(crate) struct Continue;
    impl DecodeStepControl for Continue {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }
    pub(crate) fn identity(task: &str, tokenizer: Sha256Digest, template: Sha256Digest) -> ExecutionIdentity {
        let d = Sha256Digest::of_bytes(b"task-cohort-synthetic-score-fixture");
        ExecutionIdentity { schema_version: 1, source_revision: "fixture".into(), logical_model_digest: d,
            artifact_format: "synthetic-only".into(), quant_recipe: "fixture-int8".into(), packing_set_digest: d,
            tokenizer_digest: tokenizer, template_digest: template, task_spec: task.into(), taskir_digest: d,
            prompt_digest: d, grammar_compiler_version: "none".into(), schema_digest: d,
            numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".into(),
            sampler_version: "fixture".into(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
            calibration_digest: d, decision_policy_digest: d,
            backend_semantic_version: crate::native_engine::strict_int8::STRICT_INT8_EXECUTION.into(),
            host_class: None, compiler_identity: None }
    }
    pub(crate) struct Constant;
    impl CandidateLogits for Constant {
        type Error = &'static str;
        fn project(&mut self, _: &[u32], rows: ProjectionRows<'_>) -> Result<Vec<f32>, Self::Error> {
            let width = match rows { ProjectionRows::FullVocabulary { vocabulary_size } => vocabulary_size,
                ProjectionRows::Selected(ids) => ids.len() };
            Ok(vec![0.0; width])
        }
    }
    /// Synthetic heads for the private handoff only, NOT a native execution claim.
    pub(crate) fn run(heads: impl IntoIterator<Item = (CandidateScores, CandidateSchedule)>) -> Int8CandidateCohortRun {
        let mut work = Int8Work::default(); let mut projections = 0;
        let heads: Vec<_> = heads.into_iter().map(|(scores, schedule)| {
            work = work.checked_add(schedule.model).unwrap(); projections += schedule.scoring.prefix_evaluations as u64;
            Int8CandidateRun { schema_version: 1, execution: INT8_SCORING_EXECUTION.into(), numerics_profile: STRICT_INT8_PROFILE.into(),
                scores, model_work: schedule.model, rewound_positions: schedule.rewound }
        }).collect();
        Int8CandidateCohortRun { schema_version: 1, execution: INT8_SCORING_COHORT_EXECUTION.into(),
            numerics_profile: STRICT_INT8_PROFILE.into(), heads, group_steps: work.forward_positions,
            projection_groups: projections, model_work: work }
    }
    pub(crate) fn budget() -> crate::tasks::ir::TaskBudget {
        crate::tasks::ir::TaskBudget { max_input_tokens: 4096, max_output_tokens: 16, max_output_bytes: 1_000_000,
            max_grammar_states: 4096, max_kv_bytes: 1 << 30 }
    }
}
