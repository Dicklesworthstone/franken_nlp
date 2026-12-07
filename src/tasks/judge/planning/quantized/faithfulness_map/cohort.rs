//! Native INT8 chunk cohorts retain every chunk's complete evidence judgment.
//! All future ragged windows are admitted before the first native call. The
//! original complete-source reducer remains the only semantic finalizer.
use super::*;
use crate::native_engine::{
    lmhead::NANBEIGE_VOCAB_SIZE,
    portable_int8::batch::MAX_BATCH_ROWS,
    simd::Int8Kernel,
    strict_int8::{CurrentCandidateInt8Model, Int8MemoryBudget, Int8MemoryRequirement,
        cohort::Int8CohortEngine,
        scoring::cohort::{Int8ScoredCohort, Int8ScoringCohortBudget,
            INT8_SCORING_COHORT_EXECUTION, required_task_workspace_bytes,
            task::document_layout}},
};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub const INT8_FAITHFULNESS_MAP_COHORT_EXECUTION: &str = "portable-int8-faithfulness-chunk-cohorts-v1";
pub(super) const COHORT_WRAPPER_BYTES: u64 = 4096;

#[derive(Clone, PartialEq, Serialize)]
pub struct Int8FaithfulnessMapCohortRun {
    pub schema_version: u32,
    pub execution: String,
    pub chunk_cohorts: usize,
    pub group_steps: u64,
    pub projection_groups: u64,
    pub output: Int8FaithfulnessMapRun,
    #[serde(skip)]
    effective_cohort_chunks: usize,
    #[serde(skip)]
    result_binding: [u8; 32],
}
impl Int8FaithfulnessMapCohortRun {
    pub(super) fn effective_cohort_chunks(&self) -> usize { self.effective_cohort_chunks }
    fn binding_matches_with_control<C: DecodeStepControl>(&self, cap: u64,
        control: &mut C) -> Result<bool, Int8FaithfulnessMapError> {
        Ok(self.result_binding == binding::cohort_with_control(self, cap, control)?)
    }
}
impl fmt::Debug for Int8FaithfulnessMapCohortRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8FaithfulnessMapCohortRun")
            .field("schema_version", &self.schema_version).field("execution", &self.execution)
            .field("chunk_cohorts", &self.chunk_cohorts).field("group_steps", &self.group_steps)
            .field("projection_groups", &self.projection_groups).field("output", &self.output).finish()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Int8FaithfulnessMapCohortBudget {
    pub native: Int8RunBudget,
    pub memory: Int8MemoryBudget,
    pub max_task_workspace_bytes: u64,
    pub max_output_bytes: u64,
}

impl Int8FaithfulnessMapPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8FaithfulnessMapCohortRun, cohort_chunks: usize)
        -> Result<(), Int8FaithfulnessMapError> {
        self.verify_completed_cohorts_with_control(run, cohort_chunks, &mut Continue)
    }
    /// Public schedule counters are bound to the original private completion.
    /// Verification keeps the caller's cancellation/deadline allowance.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8FaithfulnessMapCohortRun, cohort_chunks: usize, control: &mut C)
        -> Result<(), Int8FaithfulnessMapError> {
        checkpoint(control)?;
        let cap = self.result_bytes.checked_add(COHORT_WRAPPER_BYTES)
            .ok_or(Int8FaithfulnessMapError::Limits)?;
        let vocabulary = NANBEIGE_VOCAB_SIZE as u64;
        if !run.binding_matches_with_control(cap, control)? || cohort_chunks == 0
            || cohort_chunks > self.chunk_limits.max_chunks || cohort_chunks > MAX_BATCH_ROWS
            || run.effective_cohort_chunks() != cohort_chunks.min(self.chunks)
            || run.schema_version != 1 || run.execution != INT8_FAITHFULNESS_MAP_COHORT_EXECUTION
            || run.chunk_cohorts != self.chunks.div_ceil(cohort_chunks)
            || run.group_steps == 0 || run.group_steps > self.work.forward_positions
            || self.work.projected_logits % vocabulary != 0
            || run.projection_groups == 0 || run.projection_groups > self.work.projected_logits / vocabulary {
            return Err(Int8FaithfulnessMapError::Admission);
        }
        self.verify_completed_with_control(&run.output, control)?;
        checkpoint(control)?; Ok(())
    }
}

impl PreparedInt8FaithfulnessMap<'_> {
    /// Model-bound admission for every future window without constructing a
    /// native engine. Hosts call before private persistence; execution repeats.
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, cohort_chunks: usize, budget: Int8FaithfulnessMapCohortBudget,
        control: &mut C) -> Result<(), Int8FaithfulnessMapError> {
        self.admitted_cohort_windows(admitted, model, cohort_chunks, budget, control).map(|_| ())
    }
    fn admitted_cohort_windows<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, cohort_chunks: usize, budget: Int8FaithfulnessMapCohortBudget,
        control: &mut C) -> Result<Vec<Window>, Int8FaithfulnessMapError> {
        checkpoint(control)?;
        if admitted.len() != self.plans.len() { return Err(Int8FaithfulnessMapError::Admission); }
        for identity in admitted { checkpoint(control)?; check_model(identity, model)?; }
        self.cohort_windows(admitted, cohort_chunks, budget, control)
    }

    /// Every actual window keeps ALL of its judgments' source/evidence heads.
    /// A wider later chunk cannot trigger a hidden resize or serial fallback.
    pub fn validate_cohort_chunks(&self, cohort_chunks: usize) -> Result<(), Int8FaithfulnessMapError> {
        if cohort_chunks == 0 || cohort_chunks > self.limits.chunks.max_chunks
            || cohort_chunks > MAX_BATCH_ROWS || self.plans.is_empty() {
            return Err(Int8FaithfulnessMapError::Limits);
        }
        for window in self.plans.chunks(cohort_chunks) {
            let mut heads = 0_usize;
            for plan in window {
                if plan.head_count() == 0 || plan.head_count() > MAX_FAITHFULNESS_MAP_HEADS {
                    return Err(Int8FaithfulnessMapError::Admission);
                }
                heads = heads.checked_add(plan.head_count()).ok_or(Int8FaithfulnessMapError::Limits)?;
            }
            if heads > MAX_BATCH_ROWS { return Err(Int8FaithfulnessMapError::Limits); }
        }
        Ok(())
    }

    /// Execute bounded real shared-layer windows with independent all-44-slot
    /// KV for every head. This schedule does not enable packed prompt prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, kernel: Int8Kernel, cohort_chunks: usize,
        budget: Int8FaithfulnessMapCohortBudget, control: &mut C)
        -> Result<Int8FaithfulnessMapCohortRun, Int8FaithfulnessMapError> {
        let windows = self.admitted_cohort_windows(admitted, model.artifact_identity(), cohort_chunks, budget, control)?;
        self.collect_cohorts_with_control(&windows, control, |window, control| {
            checkpoint(control)?;
            let mut documents = reserved(window.end - window.start)?;
            for index in window.start..window.end { documents.push((&self.plans[index], &admitted[index])); }
            let mut engine = Int8CohortEngine::new(model.weight_view()?, &window.contexts, budget.memory)?.with_kernel(kernel);
            let run = PreparedInt8Judge::execute_document_cohort_with_control(&documents, &mut engine,
                Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
                    max_kv_bytes: budget.memory.max_kv_bytes, max_output_bytes: budget.max_output_bytes }, control)?;
            engine.check_idle()?;
            drop(engine);
            checkpoint(control)?;
            Ok(run)
        })
    }

    /// Reuse one separately admitted persistent numerical team across every
    /// window. This cannot form workers, change model/kernel authority or
    /// silently serialize a head that exceeds the team's row capacity.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(&self,
        admitted: &[ExecutionIdentity], model: &CurrentCandidateInt8Model, kernel: Int8Kernel,
        cohort_chunks: usize, budget: Int8FaithfulnessMapCohortBudget,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8FaithfulnessMapCohortRun, Int8FaithfulnessMapError> {
        let windows = self.admitted_cohort_windows(admitted, model.artifact_identity(), cohort_chunks, budget, control)?;
        if executor.artifact_identity() != model.artifact_identity() || executor.kernel_kind() != kernel.kind()
            || windows.iter().any(|window| window.contexts.len() > executor.max_batch_rows()) {
            return Err(StrictInt8Error::ProjectionExecutor.into());
        }
        self.collect_cohorts_with_control(&windows, control, |window, control| {
            checkpoint(control)?;
            let mut documents = reserved(window.end - window.start)?;
            for index in window.start..window.end { documents.push((&self.plans[index], &admitted[index])); }
            let mut engine = Int8CohortEngine::new(model.weight_view()?, &window.contexts, budget.memory)?
                .with_kernel(kernel).with_projection_executor(&mut *executor)?;
            let run = PreparedInt8Judge::execute_document_cohort_with_control(&documents, &mut engine,
                Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
                    max_kv_bytes: budget.memory.max_kv_bytes, max_output_bytes: budget.max_output_bytes }, control)?;
            engine.check_idle()?;
            drop(engine);
            checkpoint(control)?;
            Ok(run)
        })
    }

    pub(super) fn cohort_windows<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity], chunks: usize,
        budget: Int8FaithfulnessMapCohortBudget, control: &mut C)
        -> Result<Vec<Window>, Int8FaithfulnessMapError> {
        checkpoint(control)?;
        self.validate_cohort_chunks(chunks)?;
        if !(1..=MAX_BYTES).contains(&budget.max_output_bytes) || budget.max_task_workspace_bytes == 0 {
            return Err(Int8FaithfulnessMapError::Limits);
        }
        self.check_identities(admitted, budget.native, control)?;
        let mut windows = reserved(self.plans.len().div_ceil(chunks))?;
        let mut total = Int8Work::default();
        for start in (0..self.plans.len()).step_by(chunks) {
            checkpoint(control)?;
            let end = start + chunks.min(self.plans.len() - start);
            let head_count = self.plans[start..end].iter().try_fold(0_usize, |n, plan|
                n.checked_add(plan.head_count()).ok_or(Int8FaithfulnessMapError::Limits))?;
            let mut contexts = reserved(head_count)?;
            let mut documents = reserved(end - start)?;
            let mut expected = Int8Work::default();
            let mut projection_steps = 0_u64;
            let mut minimum_projection_steps = 0_u64;
            for index in start..end {
                checkpoint(control)?;
                let plan = &self.plans[index];
                contexts.extend(plan.cohort_contexts()?);
                expected = expected.checked_add(plan.planned_work())?;
                for schedule in &plan.schedules {
                    projection_steps = projection_steps.checked_add(schedule.scoring.prefix_evaluations as u64)
                        .ok_or(Int8FaithfulnessMapError::Work)?;
                    minimum_projection_steps = minimum_projection_steps.max(schedule.scoring.prefix_evaluations as u64);
                }
                documents.push((plan, &admitted[index]));
            }
            let required = Int8MemoryRequirement::for_cohort(&contexts)?;
            if required.kv_bytes > budget.memory.max_kv_bytes || required.rope_bytes > budget.memory.max_rope_bytes
                || required.scratch_payload_bound > budget.memory.max_scratch_payload_bytes {
                return Err(Int8FaithfulnessMapError::Admission);
            }
            let (_, work) = document_layout(&documents, &contexts, Int8ScoringCohortBudget {
                native: Int8RunBudget::exact(expected), max_kv_bytes: budget.memory.max_kv_bytes,
                max_output_bytes: budget.max_output_bytes })?;
            if work != expected || projection_steps.checked_mul(NANBEIGE_VOCAB_SIZE as u64) != Some(work.projected_logits)
                || required_task_workspace_bytes(work, contexts.len(), budget.max_output_bytes)?
                > budget.max_task_workspace_bytes {
                return Err(Int8FaithfulnessMapError::Admission);
            }
            total = total.checked_add(work)?;
            windows.push(Window { start, end, contexts, work, projection_steps, minimum_projection_steps });
        }
        if total != self.planned_work() { return Err(Int8FaithfulnessMapError::Admission); }
        checkpoint(control)?; Ok(windows)
    }

    // The internal numerical handoff and private fixtures alone can supply
    // completions. The existing collector still validates the whole document.
    pub(super) fn collect_cohorts_with_control<C: DecodeStepControl, F>(&self, windows: &[Window],
        control: &mut C, mut execute: F) -> Result<Int8FaithfulnessMapCohortRun, Int8FaithfulnessMapError>
    where F: FnMut(&Window, &mut C) -> Result<Int8ScoredCohort<Vec<Int8JudgeRun>>, Int8FaithfulnessMapError> {
        let mut next_window = 0;
        let mut results = Vec::new().into_iter();
        let mut group_steps = 0_u64; let mut projection_groups = 0_u64;
        let output = self.collect_with_control(control, |index, _, control| {
            if results.len() == 0 {
                let window = windows.get(next_window).ok_or(Int8FaithfulnessMapError::Admission)?;
                if window.start != index || window.end <= index || window.end > self.plans.len() {
                    return Err(Int8FaithfulnessMapError::Admission);
                }
                let run = execute(window, control)?;
                checkpoint(control)?;
                if run.schema_version != 1 || run.execution != INT8_SCORING_COHORT_EXECUTION
                    || run.output.len() != window.end - window.start
                    || run.group_steps < window.contexts.iter().copied().max().unwrap_or(1) as u64
                    || run.group_steps > window.work.forward_positions
                    || run.projection_groups < window.minimum_projection_steps
                    || run.projection_groups > window.projection_steps {
                    return Err(Int8FaithfulnessMapError::Admission);
                }
                group_steps = group_steps.checked_add(run.group_steps).ok_or(Int8FaithfulnessMapError::Work)?;
                projection_groups = projection_groups.checked_add(run.projection_groups).ok_or(Int8FaithfulnessMapError::Work)?;
                results = run.output.into_iter(); next_window += 1;
            }
            results.next().ok_or(Int8FaithfulnessMapError::Admission)
        })?;
        if results.len() != 0 || next_window != windows.len() { return Err(Int8FaithfulnessMapError::Admission); }
        let first = windows.first().ok_or(Int8FaithfulnessMapError::Admission)?;
        let effective_cohort_chunks = first.end.checked_sub(first.start)
            .filter(|&width| width != 0).ok_or(Int8FaithfulnessMapError::Admission)?;
        let mut run = Int8FaithfulnessMapCohortRun { schema_version: 1,
            execution: INT8_FAITHFULNESS_MAP_COHORT_EXECUTION.to_owned(),
            chunk_cohorts: windows.len(), group_steps, projection_groups, output,
            effective_cohort_chunks, result_binding: [0; 32] };
        let cap = self.limits.max_result_bytes.checked_add(COHORT_WRAPPER_BYTES)
            .ok_or(Int8FaithfulnessMapError::Limits)?;
        run.result_binding = binding::cohort_with_control(&run, cap, control)?;
        checkpoint(control)?; Ok(run)
    }
}

pub(super) struct Window {
    pub start: usize, pub end: usize, pub contexts: Vec<usize>, pub work: Int8Work,
    projection_steps: u64, minimum_projection_steps: u64,
}
