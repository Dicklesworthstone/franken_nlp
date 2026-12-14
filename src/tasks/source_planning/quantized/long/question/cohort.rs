//! Shared-layer INT8 cohorts for complete question-aware passage answers.
//! Logical windows retain every source range. Only nonblank native rows enter
//! the engine; the original answer collector verifies and lifts each citation.
use super::*;
use super::super::cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortRequirement,
    Int8SourceMapCohortStats, COHORT_ENVELOPE_BYTES};
use crate::{
    native_engine::{artifact_bridge::ArtifactIdentity,
        constrained_int8::sparse::cohort::{Int8JsonCohortBudget, required_workspace_bytes},
        portable_int8::batch::MAX_BATCH_ROWS, simd::Int8Kernel,
        strict_int8::{CurrentCandidateInt8Model, Int8MemoryRequirement, StrictInt8Error,
            cohort::Int8CohortEngine}},
    tasks::{extract::quantized::cohort::{self as extraction_group,
            Int8ExtractCohortRequest, Int8ExtractCohortBudget},
        source_planning::quantized::cohort::{self as source_group,
            Int8SourceCohortRequest, Int8SourceCohortRun, INT8_SOURCE_COHORT_EXECUTION}},
};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

pub const INT8_QUESTION_COHORT_EXECUTION: &str = "portable-int8-question-independent-passage-cohorts-v1";

#[derive(Serialize)]
pub struct Int8QuestionCohortRun {
    pub schema_version: u32,
    pub execution: &'static str,
    /// Complete original partition, independent answers and exact source spans.
    pub document: Int8QuestionRun,
    /// Chunks counts native rows; cohorts excludes all-whitespace windows.
    /// The document's map batch count also includes those logical windows.
    pub cohorts: Int8SourceMapCohortStats,
    #[serde(skip)]
    cohort_chunks: usize,
    #[serde(skip)]
    result_binding: [u8; 32],
}

struct Window {
    start: usize,
    end: usize,
    contexts: Vec<usize>,
    work: Int8Work,
    masks: u64,
    requirement: Int8SourceMapCohortRequirement,
}

impl Int8QuestionPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8QuestionCohortRun) -> Result<(), Int8SourceMapError> {
        self.verify_completed_cohorts_with_control(run, &mut binding::Continue)
    }

    /// Authenticate the original question/document plus the exact physical
    /// grouping and every public work counter. A run cannot endorse itself.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8QuestionCohortRun, control: &mut C) -> Result<(), Int8SourceMapError> {
        checkpoint(control)?;
        self.verify_completed_with_control(&run.document, control)?;
        if run.cohort_chunks != self.cohort_chunks || run.schema_version != 1
            || run.execution != INT8_QUESTION_COHORT_EXECUTION {
            return Err(Int8SourceError::InvalidResult.into());
        }
        self.check_cohort_schedule_with_control(&run.document, run.cohorts, control)?;
        let cap = self.max_result_bytes.checked_add(COHORT_ENVELOPE_BYTES).ok_or(Int8SourceMapError::WorkLimit)?;
        if run.result_binding != result_binding(run, cap, control)? {
            return Err(Int8SourceError::InvalidResult.into());
        }
        checkpoint(control)?; Ok(())
    }

    /// Logical windows include blank source ranges. Only actual native rows
    /// contribute discovery engines and group steps in a composed result.
    pub(in crate::tasks::source_planning::quantized::long)
    fn check_cohort_schedule_with_control<C: DecodeStepControl>(&self,
        document: &Int8QuestionRun, stats: Int8SourceMapCohortStats, control: &mut C)
        -> Result<(), Int8SourceMapError> {
        checkpoint(control)?;
        let width = self.cohort_chunks;
        if !(1..=MAX_BATCH_ROWS).contains(&width) || self.selected_rows.is_none()
            || document.mapped.map_batches() != self.chunks.div_ceil(width)
            || stats.chunks != self.native_chunks as u64
            || stats.planned_work != self.work || stats.model_work != document.model_work {
            return Err(Int8SourceError::InvalidResult.into());
        }
        let mut cohorts = 0_u64; let mut steps = 0_u64; let mut longest = 0_u64; let mut native = false;
        for (index, chunk) in document.mapped.root().value().chunks().enumerate() {
            checkpoint(control)?;
            if chunk.status != QuestionChunkStatus::WhitespaceOnly {
                native = true;
                longest = longest.max(chunk.model_work.forward_positions);
            }
            if (index + 1) % width == 0 || index + 1 == self.chunks {
                if native {
                    if longest == 0 { return Err(Int8SourceError::InvalidResult.into()); }
                    cohorts = cohorts.checked_add(1).ok_or(Int8SourceMapError::WorkLimit)?;
                    steps = steps.checked_add(longest).ok_or(Int8SourceMapError::WorkLimit)?;
                }
                native = false; longest = 0;
            }
        }
        if cohorts == 0 || stats.cohorts != cohorts || stats.group_steps != steps {
            return Err(Int8SourceError::InvalidResult.into());
        }
        checkpoint(control)?; Ok(())
    }
}

impl PreparedInt8Question<'_> {
    /// Componentwise peak over actual nonblank rows in each logical window.
    /// Blank ranges retain source/output charges but require no native KV.
    pub fn cohort_requirements(&self, context_limit: usize)
        -> Result<Int8SourceMapCohortRequirement, Int8SourceMapError> {
        let windows = self.cohort_windows(context_limit)?;
        let mut required = windows.first().ok_or(Int8SourceMapError::EmptySource)?.requirement;
        for window in &windows[1..] { required = peak(required, window.requirement); }
        Ok(required)
    }

    /// Check every future window, including the final passage, before a native
    /// engine is allocated. Original selected policy, KV, masks and identities
    /// remain per row; their aggregate grants are never renewed.
    #[allow(clippy::too_many_arguments)]
    pub fn preflight_cohorts_with_control<C: DecodeStepControl>(&self,
        admitted: &[ExecutionIdentity], model: &ArtifactIdentity, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, control: &mut C) -> Result<(), Int8SourceMapError> {
        self.admitted_windows(admitted, model, vocabulary, budget, control).map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8QuestionCohortRun, Int8SourceMapError> {
        let windows = self.admitted_windows(admitted, model.artifact_identity(), vocabulary, budget, control)?;
        self.collect_cohorts(admitted, &windows, control, |window, control| {
            checkpoint(control)?;
            let mut engine = Int8CohortEngine::new(model.weight_view().map_err(source_native_error)?,
                &window.contexts, budget.native_memory).map_err(source_native_error)?.with_kernel(kernel);
            let run = self.execute_window(admitted, window, &mut engine, vocabulary, control)?;
            engine.check_idle().map_err(source_native_error)?;
            drop(engine);
            checkpoint(control)?; Ok(run)
        })
    }

    /// One caller-owned persistent projection team serves all physical windows.
    /// The host retains original question/source/native claims through its join.
    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8QuestionCohortRun, Int8SourceMapError> {
        let windows = self.admitted_windows(admitted, model.artifact_identity(), vocabulary, budget, control)?;
        if executor.artifact_identity() != model.artifact_identity() || executor.kernel_kind() != kernel.kind()
            || windows.iter().any(|window| window.contexts.len() > executor.max_batch_rows()) {
            return Err(native_error(StrictInt8Error::ProjectionExecutor));
        }
        self.collect_cohorts(admitted, &windows, control, |window, control| {
            checkpoint(control)?;
            let mut engine = Int8CohortEngine::new(model.weight_view().map_err(source_native_error)?,
                &window.contexts, budget.native_memory).map_err(source_native_error)?.with_kernel(kernel)
                .with_projection_executor(&mut *executor).map_err(source_native_error)?;
            let run = self.execute_window(admitted, window, &mut engine, vocabulary, control)?;
            engine.check_idle().map_err(source_native_error)?;
            drop(engine);
            checkpoint(control)?; Ok(run)
        })
    }

    fn cohort_windows(&self, context_limit: usize) -> Result<Vec<Window>, Int8SourceMapError> {
        let width = self.mapping.reduction.map_batch_chunks;
        if !(1..=MAX_BATCH_ROWS).contains(&width) || self.plans.is_empty()
            || self.expected.cohort_chunks != width || self.expected.selected_rows.is_none()
            || self.expected.native_chunks != self.plans.len()
            || self.plan_indices.len() != self.expected.chunks
            || self.plan_indices.len() != self.chunks.chunks().len()
            || !self.plan_indices.iter().filter_map(|index| *index).eq(0..self.plans.len())
            || self.chunks.chunks().iter().zip(&self.plan_indices)
                .any(|(chunk, index)| has_text(chunk.text()) != index.is_some()) {
            return Err(Int8SourceMapError::Admission);
        }
        Int8MemoryRequirement::for_context(context_limit).map_err(native_error)?;
        let mut windows = reserved(self.plan_indices.len().div_ceil(width))?;
        let mut next = 0_usize; let mut total = Int8Work::default(); let mut masks = 0_u64;
        for indices in self.plan_indices.chunks(width) {
            let count = indices.iter().flatten().count();
            if count == 0 { continue; }
            let end = next.checked_add(count).ok_or(Int8SourceMapError::WorkLimit)?;
            let plans = self.plans.get(next..end).ok_or(Int8SourceMapError::Admission)?;
            let mut contexts = reserved(count)?;
            let mut work = Int8Work::default(); let mut tokens = 0_u64; let mut bytes = 0_u64;
            for plan in plans {
                let context = usize::try_from(plan.planned_work().forward_positions).map_err(|_| Int8SourceMapError::WorkLimit)?;
                if plan.selected_rows().map(|selected| selected.max_rows_per_step) != self.expected.selected_rows
                    || context == 0 || context > context_limit
                    || (context as u64).checked_mul(KV_BYTES_PER_TOKEN as u64)
                        .is_none_or(|bytes| bytes > plan.task_budget().max_kv_bytes) {
                    return Err(Int8SourceMapError::Admission);
                }
                contexts.push(context);
                work = add_work(work, plan.planned_work()).ok_or(Int8SourceMapError::WorkLimit)?;
                tokens = tokens.checked_add(plan.task_budget().max_output_tokens as u64).ok_or(Int8SourceMapError::WorkLimit)?;
                bytes = bytes.checked_add(plan.max_result_bytes()).ok_or(Int8SourceMapError::WorkLimit)?;
            }
            let max_result_bytes = bytes.checked_add(COHORT_ENVELOPE_BYTES)
                .and_then(|bytes| bytes.checked_add(count as u64)).ok_or(Int8SourceMapError::WorkLimit)?;
            let requirement = Int8SourceMapCohortRequirement {
                native: Int8MemoryRequirement::for_cohort(&contexts).map_err(native_error)?,
                workspace_bytes: required_workspace_bytes(count, tokens, max_result_bytes).map_err(Int8SourceError::from)?,
                max_result_bytes,
            };
            let window_masks = self.mapping.mask_visits_per_chunk.checked_mul(count as u64).ok_or(Int8SourceMapError::WorkLimit)?;
            total = add_work(total, work).ok_or(Int8SourceMapError::WorkLimit)?;
            masks = masks.checked_add(window_masks).ok_or(Int8SourceMapError::WorkLimit)?;
            windows.push(Window { start: next, end, contexts, work, masks: window_masks, requirement });
            next = end;
        }
        if next != self.plans.len() || total != self.expected.work || masks != self.expected.masks
            || !within(total, self.mapping.max_model_work) || masks > self.mapping.max_mask_visits {
            return Err(Int8SourceMapError::Admission);
        }
        Ok(windows)
    }

    fn admitted_windows<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity],
        model: &ArtifactIdentity, vocabulary: &ExtractionVocabulary, budget: Int8SourceMapCohortBudget,
        control: &mut C) -> Result<Vec<Window>, Int8SourceMapError> {
        checkpoint(control)?;
        self.check_plans(admitted)?;
        let windows = self.cohort_windows(budget.context_limit)?;
        for window in &windows {
            checkpoint(control)?;
            window.requirement.check(budget)?;
            for index in window.start..window.end {
                checkpoint(control)?;
                let plan = &self.plans[index]; let identity = &admitted[index];
                constrained_int8::check_profile(identity).map_err(Int8SourceError::from)?;
                if model.model_id != "Nanbeige4.2-3B" || model.revision != identity.source_revision
                    || model.recipe_id != identity.quant_recipe
                    || Sha256Digest::from_hex(&model.logical_model_sha256).ok() != Some(identity.logical_model_digest) {
                    return Err(Int8SourceMapError::Admission);
                }
                let work = extraction_group::preflight(&Int8ExtractCohortRequest {
                    prepared: &plan.extraction, admitted_identity: identity, budget: row_budget(plan, self.mapping),
                }, vocabulary).map_err(Int8SourceError::from)?;
                if work != plan.planned_work() { return Err(Int8SourceMapError::Admission); }
            }
        }
        checkpoint(control)?; Ok(windows)
    }

    fn execute_window<C: DecodeStepControl>(&self, admitted: &[ExecutionIdentity], window: &Window,
        engine: &mut Int8CohortEngine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int8SourceCohortRun, Int8SourceError> {
        let mut requests = Vec::new(); requests.try_reserve_exact(window.end - window.start)
            .map_err(|_| SourcePlanningError::AllocationRefused)?;
        for index in window.start..window.end {
            requests.push(Int8SourceCohortRequest { prepared: &self.plans[index], admitted_identity: &admitted[index],
                budget: row_budget(&self.plans[index], self.mapping) });
        }
        source_group::execute(engine, &requests, vocabulary, Int8ExtractCohortBudget {
            decode: Int8JsonCohortBudget { native: Int8RunBudget::exact(window.work),
                max_kv_bytes: window.requirement.native.kv_bytes, max_mask_node_visits: window.masks,
                max_result_bytes: window.requirement.max_result_bytes },
            max_result_bytes: window.requirement.max_result_bytes,
        }, control)
    }

    fn collect_cohorts<C: DecodeStepControl, F>(&self, admitted: &[ExecutionIdentity], windows: &[Window],
        control: &mut C, run_window: F) -> Result<Int8QuestionCohortRun, Int8SourceMapError>
        where F: FnMut(&Window, &mut C) -> Result<Int8SourceCohortRun, Int8SourceError> {
        let mut stats = Int8SourceMapCohortStats::default();
        let driver = CohortDriver { plans: &self.plans, windows, control: &mut *control, run_window,
            next_row: 0, next_window: 0, pending: Vec::new().into_iter(), stats: &mut stats,
            mask_cap: self.mapping.mask_visits_per_chunk };
        let document = self.execute_with_driver(admitted, driver)?;
        let mut run = Int8QuestionCohortRun { schema_version: 1, execution: INT8_QUESTION_COHORT_EXECUTION,
            document, cohorts: stats, cohort_chunks: self.mapping.reduction.map_batch_chunks, result_binding: [0; 32] };
        let cap = self.max_result_bytes().checked_add(COHORT_ENVELOPE_BYTES).ok_or(Int8SourceMapError::WorkLimit)?;
        run.result_binding = result_binding(&run, cap, control)?;
        self.expected.verify_completed_cohorts_with_control(&run, control)?;
        Ok(run)
    }
}

struct CohortDriver<'a, 'c, C, F> {
    plans: &'a [PreparedInt8SourceTask], windows: &'a [Window], control: &'c mut C, run_window: F,
    next_row: usize, next_window: usize, pending: std::vec::IntoIter<Int8SourceTaskRun>,
    stats: &'a mut Int8SourceMapCohortStats, mask_cap: u64,
}
impl<C: DecodeStepControl, F> SourceDriver for CohortDriver<'_, '_, C, F>
    where F: FnMut(&Window, &mut C) -> Result<Int8SourceCohortRun, Int8SourceError> {
    fn checkpoint(&mut self) -> Result<(), Int8SourceError> { checkpoint(self.control) }
    fn run(&mut self, plan: &PreparedInt8SourceTask, identity: &ExecutionIdentity)
        -> Result<Int8SourceTaskRun, Int8SourceError> {
        self.checkpoint()?;
        if self.plans.get(self.next_row).is_none_or(|expected| !std::ptr::eq(expected, plan)) {
            return Err(Int8SourceError::InvalidResult);
        }
        plan.verify_identity(identity)?;
        if self.pending.len() == 0 {
            let window = self.windows.get(self.next_window).ok_or(Int8SourceError::InvalidResult)?;
            if window.start != self.next_row { return Err(Int8SourceError::InvalidResult); }
            let run = (self.run_window)(window, self.control)?;
            checkpoint(self.control)?;
            if run.schema_version != 1 || run.execution != INT8_SOURCE_COHORT_EXECUTION
                || run.sequences.len() != window.end - window.start || run.planned_work != window.work {
                return Err(Int8SourceError::InvalidResult);
            }
            let mut work = Int8Work::default(); let mut longest = 0;
            for (row, prepared) in run.sequences.iter().zip(&self.plans[window.start..window.end]) {
                checkpoint(self.control)?;
                check_run(prepared, row, self.mask_cap)?;
                work = add_work(work, row.model_work).ok_or(Int8SourceError::InvalidResult)?;
                longest = longest.max(row.model_work.forward_positions);
            }
            if work != run.model_work || longest != run.group_steps || longest == 0 {
                return Err(Int8SourceError::InvalidResult);
            }
            self.stats.cohorts = self.stats.cohorts.checked_add(1).ok_or(Int8SourceError::InvalidResult)?;
            self.stats.chunks = self.stats.chunks.checked_add(run.sequences.len() as u64).ok_or(Int8SourceError::InvalidResult)?;
            self.stats.group_steps = self.stats.group_steps.checked_add(run.group_steps).ok_or(Int8SourceError::InvalidResult)?;
            self.stats.planned_work = add_work(self.stats.planned_work, run.planned_work).ok_or(Int8SourceError::InvalidResult)?;
            self.stats.model_work = add_work(self.stats.model_work, run.model_work).ok_or(Int8SourceError::InvalidResult)?;
            self.pending = run.sequences.into_iter();
            self.next_window += 1;
        }
        let row = self.pending.next().ok_or(Int8SourceError::InvalidResult)?;
        self.next_row += 1;
        self.checkpoint()?; Ok(row)
    }
}

fn row_budget(plan: &PreparedInt8SourceTask, limits: Int8SourceMapLimits) -> Int8JsonBudget {
    let work = plan.planned_work();
    Int8JsonBudget { native: Int8RunBudget::exact(work), json: JsonWorkBudget {
        max_forward_positions: work.forward_positions, max_projected_logits: work.projected_logits,
        max_kv_bytes: plan.task_budget().max_kv_bytes, max_total_mask_node_visits: limits.mask_visits_per_chunk,
        mask_limits: limits.mask_limits,
    } }
}
fn peak(a: Int8SourceMapCohortRequirement, b: Int8SourceMapCohortRequirement) -> Int8SourceMapCohortRequirement {
    Int8SourceMapCohortRequirement { native: Int8MemoryRequirement {
        kv_bytes: a.native.kv_bytes.max(b.native.kv_bytes), rope_bytes: a.native.rope_bytes.max(b.native.rope_bytes),
        scratch_payload_bound: a.native.scratch_payload_bound.max(b.native.scratch_payload_bound) },
        workspace_bytes: a.workspace_bytes.max(b.workspace_bytes), max_result_bytes: a.max_result_bytes.max(b.max_result_bytes) }
}
fn result_binding<C: DecodeStepControl>(run: &Int8QuestionCohortRun, cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8SourceMapError> {
    binding::composed_result(b"fnlp-int8-question-cohort-result-v1", run.document.request_binding,
        &[run.document.result_binding], &(run.cohort_chunks, run), cap, control)
}
fn source_native_error(error: StrictInt8Error) -> Int8SourceError { Int8JsonError::from(error).into() }
fn native_error(error: StrictInt8Error) -> Int8SourceMapError { source_native_error(error).into() }
fn reserved<T>(count: usize) -> Result<Vec<T>, Int8SourceMapError> {
    let mut values = Vec::new(); values.try_reserve_exact(count).map_err(|_| Int8SourceMapError::Allocation)?; Ok(values)
}

#[cfg(test)] pub(super) mod tests;
