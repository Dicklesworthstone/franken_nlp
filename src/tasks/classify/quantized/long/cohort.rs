//! Complete classification chunks share native layers and retain every head.
//! All future windows are admitted before execution. The original collector
//! owns the source-scalar reduction and exact complete-document result seal.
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

pub const INT8_CLASSIFICATION_MAP_COHORT_EXECUTION: &str = "portable-int8-classification-chunk-cohorts-v1";
pub(super) const COHORT_WRAPPER_BYTES: u64 = 4096;

#[derive(Clone, PartialEq, Serialize)]
pub struct Int8ClassificationMapCohortRun {
    pub schema_version: u32,
    pub execution: String,
    pub chunk_cohorts: usize,
    pub group_steps: u64,
    pub projection_groups: u64,
    pub output: Int8ClassificationMapRun,
    #[serde(skip)]
    effective_cohort_chunks: usize,
    #[serde(skip)]
    result_binding: [u8; 32],
}
impl fmt::Debug for Int8ClassificationMapCohortRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8ClassificationMapCohortRun")
            .field("schema_version", &self.schema_version).field("execution", &self.execution)
            .field("chunk_cohorts", &self.chunk_cohorts).field("group_steps", &self.group_steps)
            .field("projection_groups", &self.projection_groups).field("output", &self.output).finish()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Int8ClassificationMapCohortBudget {
    pub native: Int8RunBudget,
    pub memory: Int8MemoryBudget,
    /// Complete prompt/cursor workspace plus all simultaneously retained chunk
    /// results, independently of the final aggregate output ceiling.
    pub max_task_workspace_bytes: u64,
    pub max_output_bytes: u64,
}

impl Int8ClassificationMapPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8ClassificationMapCohortRun, cohort_chunks: usize)
        -> Result<(), Int8ClassificationMapError> {
        self.verify_completed_cohorts_with_control(run, cohort_chunks, &mut Continue)
    }
    /// Bind the actual physical width and every public counter to this exact
    /// source, taxonomy, task budget and complete original semantic result.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8ClassificationMapCohortRun, cohort_chunks: usize, control: &mut C)
        -> Result<(), Int8ClassificationMapError> {
        planning::checkpoint(control)?;
        let cap = self.result_bytes.checked_add(COHORT_WRAPPER_BYTES)
            .ok_or(Int8ClassificationMapError::Limits)?;
        let vocabulary = NANBEIGE_VOCAB_SIZE as u64;
        if run.result_binding != cohort_binding(run, cap, control)? || cohort_chunks == 0
            || cohort_chunks > self.chunk_limits.max_chunks || cohort_chunks > MAX_BATCH_ROWS
            || run.effective_cohort_chunks != cohort_chunks.min(self.chunks)
            || run.schema_version != 1 || run.execution != INT8_CLASSIFICATION_MAP_COHORT_EXECUTION
            || run.chunk_cohorts != self.chunks.div_ceil(cohort_chunks)
            || run.group_steps == 0 || run.group_steps > self.work.forward_positions
            || self.work.projected_logits % vocabulary != 0
            || run.projection_groups == 0 || run.projection_groups > self.work.projected_logits / vocabulary {
            return Err(Int8ClassificationMapError::Admission);
        }
        self.verify_completed_with_control(&run.output, control)?;
        planning::checkpoint(control)?; Ok(())
    }
}

impl PreparedInt8ClassificationMap<'_> {
    /// Check every model-bound window before constructing native KV. No later
    /// chunk can silently increase the physical width or execution allowance.
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, cohort_chunks: usize, budget: Int8ClassificationMapCohortBudget,
        control: &mut C) -> Result<(), Int8ClassificationMapError> {
        self.admitted_cohort_windows(admitted, model, cohort_chunks, budget, control).map(|_| ())
    }
    fn admitted_cohort_windows<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, cohort_chunks: usize, budget: Int8ClassificationMapCohortBudget,
        control: &mut C) -> Result<Vec<Window>, Int8ClassificationMapError> {
        planning::checkpoint(control)?;
        if admitted.len() != self.plans.len() { return Err(Int8ClassificationMapError::Admission); }
        for identity in admitted { planning::checkpoint(control)?; check_model(identity, model)?; }
        self.cohort_windows(admitted, cohort_chunks, budget, control)
    }

    /// The row cap counts every independent label head of every chunk. An
    /// overwide window refuses rather than pruning labels or changing width.
    pub fn validate_cohort_chunks(&self, cohort_chunks: usize) -> Result<(), Int8ClassificationMapError> {
        if cohort_chunks == 0 || cohort_chunks > self.limits.chunks.max_chunks
            || cohort_chunks > MAX_BATCH_ROWS || self.plans.is_empty() {
            return Err(Int8ClassificationMapError::Limits);
        }
        for window in self.plans.chunks(cohort_chunks) {
            let mut heads = 0_usize;
            for plan in window {
                if plan.head_count() == 0 { return Err(Int8ClassificationMapError::Admission); }
                heads = heads.checked_add(plan.head_count()).ok_or(Int8ClassificationMapError::Limits)?;
            }
            if heads > MAX_BATCH_ROWS { return Err(Int8ClassificationMapError::Limits); }
        }
        Ok(())
    }

    /// Real shared-layer execution with independent all-44-slot causal state
    /// for every label head. Packed prompt prefill is a separate schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, kernel: Int8Kernel, cohort_chunks: usize,
        budget: Int8ClassificationMapCohortBudget, control: &mut C)
        -> Result<Int8ClassificationMapCohortRun, Int8ClassificationMapError> {
        let windows = self.admitted_cohort_windows(admitted, model.artifact_identity(), cohort_chunks, budget, control)?;
        self.collect_cohorts_with_control(&windows, control, |window, control| {
            planning::checkpoint(control)?;
            let mut documents = planning::reserved(window.end - window.start)?;
            for index in window.start..window.end { documents.push((&self.plans[index], &admitted[index])); }
            let mut engine = Int8CohortEngine::new(model.weight_view()?, &window.contexts, budget.memory)?.with_kernel(kernel);
            let run = PreparedInt8Classification::execute_document_cohort_with_control(&documents, &mut engine,
                Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
                    max_kv_bytes: budget.memory.max_kv_bytes, max_output_bytes: budget.max_output_bytes }, control)?;
            engine.check_idle()?;
            drop(engine);
            planning::checkpoint(control)?;
            Ok(run)
        })
    }

    /// One separately admitted persistent numerical team serves all windows.
    /// The caller retains its task, input and native claims until physical join.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(&self,
        admitted: &[ExecutionIdentity], model: &CurrentCandidateInt8Model, kernel: Int8Kernel,
        cohort_chunks: usize, budget: Int8ClassificationMapCohortBudget,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8ClassificationMapCohortRun, Int8ClassificationMapError> {
        let windows = self.admitted_cohort_windows(admitted, model.artifact_identity(), cohort_chunks, budget, control)?;
        if executor.artifact_identity() != model.artifact_identity() || executor.kernel_kind() != kernel.kind()
            || windows.iter().any(|window| window.contexts.len() > executor.max_batch_rows()) {
            return Err(StrictInt8Error::ProjectionExecutor.into());
        }
        self.collect_cohorts_with_control(&windows, control, |window, control| {
            planning::checkpoint(control)?;
            let mut documents = planning::reserved(window.end - window.start)?;
            for index in window.start..window.end { documents.push((&self.plans[index], &admitted[index])); }
            let mut engine = Int8CohortEngine::new(model.weight_view()?, &window.contexts, budget.memory)?
                .with_kernel(kernel).with_projection_executor(&mut *executor)?;
            let run = PreparedInt8Classification::execute_document_cohort_with_control(&documents, &mut engine,
                Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
                    max_kv_bytes: budget.memory.max_kv_bytes, max_output_bytes: budget.max_output_bytes }, control)?;
            engine.check_idle()?;
            drop(engine);
            planning::checkpoint(control)?;
            Ok(run)
        })
    }

    fn cohort_windows<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity], chunks: usize,
        budget: Int8ClassificationMapCohortBudget, control: &mut C)
        -> Result<Vec<Window>, Int8ClassificationMapError> {
        planning::checkpoint(control)?;
        self.validate_cohort_chunks(chunks)?;
        if !(1..=MAX_BYTES).contains(&budget.max_output_bytes) || budget.max_task_workspace_bytes == 0 {
            return Err(Int8ClassificationMapError::Limits);
        }
        self.check_identities(admitted, budget.native, control)?;
        let mut windows = planning::reserved(self.plans.len().div_ceil(chunks))?;
        let mut total = Int8Work::default();
        for start in (0..self.plans.len()).step_by(chunks) {
            planning::checkpoint(control)?;
            let end = start + chunks.min(self.plans.len() - start);
            let head_count = self.plans[start..end].iter().try_fold(0_usize, |n, plan|
                n.checked_add(plan.head_count()).ok_or(Int8ClassificationMapError::Limits))?;
            let mut contexts = planning::reserved(head_count)?;
            let mut documents = planning::reserved(end - start)?;
            let mut expected = Int8Work::default();
            let mut projection_steps = 0_u64;
            let mut minimum_projection_steps = 0_u64;
            let mut minimum_group_steps = 0_u64;
            let mut retained_output_bytes = 0_u64;
            for index in start..end {
                planning::checkpoint(control)?;
                let plan = &self.plans[index];
                contexts.extend(plan.cohort_contexts().map_err(Int8ClassificationError::from)?);
                expected = expected.checked_add(plan.planned_work())?;
                retained_output_bytes = retained_output_bytes.checked_add(plan.task_budget().max_output_bytes)
                    .ok_or(Int8ClassificationMapError::Limits)?;
                for schedule in &plan.schedules {
                    projection_steps = projection_steps.checked_add(schedule.scoring.prefix_evaluations as u64)
                        .ok_or(Int8ClassificationMapError::Work)?;
                    minimum_projection_steps = minimum_projection_steps.max(schedule.scoring.prefix_evaluations as u64);
                    minimum_group_steps = minimum_group_steps.max(schedule.model.forward_positions);
                }
                documents.push((plan, &admitted[index]));
            }
            let required = Int8MemoryRequirement::for_cohort(&contexts)?;
            if required.kv_bytes > budget.memory.max_kv_bytes || required.rope_bytes > budget.memory.max_rope_bytes
                || required.scratch_payload_bound > budget.memory.max_scratch_payload_bytes {
                return Err(Int8ClassificationMapError::Admission);
            }
            let (_, work) = document_layout(&documents, &contexts, Int8ScoringCohortBudget {
                native: Int8RunBudget::exact(expected), max_kv_bytes: budget.memory.max_kv_bytes,
                max_output_bytes: budget.max_output_bytes }).map_err(Int8ClassificationError::from)?;
            if work != expected || projection_steps.checked_mul(NANBEIGE_VOCAB_SIZE as u64) != Some(work.projected_logits)
                || task_workspace(work, contexts.len(), budget.max_output_bytes, retained_output_bytes)?
                    > budget.max_task_workspace_bytes {
                return Err(Int8ClassificationMapError::Admission);
            }
            total = total.checked_add(work)?;
            windows.push(Window { start, end, contexts, work, projection_steps, minimum_projection_steps,
                minimum_group_steps });
        }
        if total != self.planned_work() { return Err(Int8ClassificationMapError::Admission); }
        planning::checkpoint(control)?; Ok(windows)
    }

    // Private native handoff. The existing collector verifies all chunks,
    // original source coordinates, complete work and unchanged scalar mixture.
    fn collect_cohorts_with_control<C: DecodeStepControl, F>(&self, windows: &[Window],
        control: &mut C, mut execute: F) -> Result<Int8ClassificationMapCohortRun, Int8ClassificationMapError>
    where F: FnMut(&Window, &mut C) -> Result<Int8ScoredCohort<Vec<Int8ClassificationRun>>, Int8ClassificationMapError> {
        let mut next_window = 0;
        let mut results = Vec::new().into_iter();
        let mut group_steps = 0_u64; let mut projection_groups = 0_u64;
        let output = self.collect_with_control(control, |index, _, control| {
            if results.len() == 0 {
                let window = windows.get(next_window).ok_or(Int8ClassificationMapError::Admission)?;
                if window.start != index || window.end <= index || window.end > self.plans.len() {
                    return Err(Int8ClassificationMapError::Admission);
                }
                let run = execute(window, control)?;
                planning::checkpoint(control)?;
                if run.schema_version != 1 || run.execution != INT8_SCORING_COHORT_EXECUTION
                    || run.output.len() != window.end - window.start
                    || run.group_steps < window.minimum_group_steps
                    || run.group_steps > window.work.forward_positions
                    || run.projection_groups < window.minimum_projection_steps
                    || run.projection_groups > window.projection_steps {
                    return Err(Int8ClassificationMapError::Admission);
                }
                group_steps = group_steps.checked_add(run.group_steps).ok_or(Int8ClassificationMapError::Work)?;
                projection_groups = projection_groups.checked_add(run.projection_groups).ok_or(Int8ClassificationMapError::Work)?;
                results = run.output.into_iter(); next_window += 1;
            }
            results.next().ok_or(Int8ClassificationMapError::Admission)
        })?;
        if results.len() != 0 || next_window != windows.len() { return Err(Int8ClassificationMapError::Admission); }
        let first = windows.first().ok_or(Int8ClassificationMapError::Admission)?;
        let effective_cohort_chunks = first.end.checked_sub(first.start)
            .filter(|&width| width != 0).ok_or(Int8ClassificationMapError::Admission)?;
        let mut run = Int8ClassificationMapCohortRun { schema_version: 1,
            execution: INT8_CLASSIFICATION_MAP_COHORT_EXECUTION.to_owned(),
            chunk_cohorts: windows.len(), group_steps, projection_groups, output,
            effective_cohort_chunks, result_binding: [0; 32] };
        let cap = self.limits.max_result_bytes.checked_add(COHORT_WRAPPER_BYTES)
            .ok_or(Int8ClassificationMapError::Limits)?;
        run.result_binding = cohort_binding(&run, cap, control)?;
        planning::checkpoint(control)?; Ok(run)
    }
}

struct Window {
    start: usize, end: usize, contexts: Vec<usize>, work: Int8Work,
    projection_steps: u64, minimum_projection_steps: u64, minimum_group_steps: u64,
}
fn task_workspace(work: Int8Work, heads: usize, output_bytes: u64, retained_output_bytes: u64)
    -> Result<u64, Int8ClassificationMapError> {
    let transient = required_task_workspace_bytes(work, heads, output_bytes)
        .map_err(Int8ClassificationError::from)?;
    // Complete document results can coexist before final aggregate refusal.
    // Their independent sealed caps must not be clamped to the outer cap.
    retained_output_bytes.checked_mul(8).and_then(|retained| retained.checked_add(transient))
        .ok_or(Int8ClassificationMapError::Limits)
}
fn cohort_binding<C: DecodeStepControl>(run: &Int8ClassificationMapCohortRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8ClassificationMapError> {
    let mut writer = BoundedDigest::new(b"fnlp-int8-classification-map-cohort-result-v1", cap, control);
    // Equal public scores from a different source or unused budget do not
    // authorize transplantation of that separately valid private completion.
    writer.hash.update(run.output.request_binding); writer.hash.update([0]);
    writer.hash.update(run.output.result_binding); writer.hash.update([0]);
    writer.hash.update((run.effective_cohort_chunks as u64).to_le_bytes()); writer.hash.update([0]);
    writer.value(run)?;
    writer.checkpoint()?; Ok(writer.finish().0)
}

#[cfg(test)]
mod tests;
