//! Complete cited INT8 document summary over the existing exact chunk plans.
//!
//! Native maps plus deterministic evidence union, NOT a neural synthesis pass.
//! All candidates survive every intermediate reduction. Only the complete root
//! is ranked/truncated. One consumed plan, engine and cancellation controller.

use super::*;
use super::cohort::{Int8SourceMapCohortBudget, Int8SourceMapCohortStats, COHORT_ENVELOPE_BYTES};
use std::cell::RefCell;
use crate::corpus::summarize::{CorpusSummaryError, CorpusSummaryLimits, CorpusSummaryResult,
    CorpusSummaryTask, SummaryPass, SUMMARY_REDUCTION_POLICY};
use crate::tasks::{mapreduce::CHUNK_PROFILE, summarize::SummaryResult};
use crate::native_engine::{simd::Int8Kernel, strict_int8::CurrentCandidateInt8Model};
#[cfg(any(feature = "asupersync-runtime", test))]
use crate::native_engine::strict_int8::projection::Int8ProjectionExecutor;

/// Separate opt-in neural synthesis from verified verbatim map evidence.
pub mod synthesis;

pub const INT8_CORPUS_SUMMARY_EXECUTION: &str = "portable-int8-cited-summary-map-exact-reduce-v1";
pub const INT8_CORPUS_SUMMARY_COHORT_EXECUTION: &str = "portable-int8-selected-summary-cohorts-exact-reduce-v1";

/// These bounds constrain the complete document, independently of each native
/// chunk's SummaryOptions and TaskBudget. No intermediate top-k is permitted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryLimits {
    pub aggregation: CorpusSummaryLimits,
    pub max_bullets: usize,
    pub max_result_bytes: usize,
}
impl Default for Int8SummaryLimits {
    fn default() -> Self {
        Self { aggregation: CorpusSummaryLimits::default(), max_bullets: 16, max_result_bytes: 4 * 1024 * 1024 }
    }
}
impl Int8SummaryLimits {
    /// Additional complete-reducer storage, above the map frontier/native
    /// window quote. Independent occurrence verification can reach its declared
    /// span ceiling before a serialized-value check; final top-k cannot reduce
    /// this simultaneous evidence, index and serialization allowance.
    pub fn cohort_reduction_workspace_bytes(self) -> Result<u64, Int8CorpusSummaryError> {
        self.aggregation.validate()?;
        if !(1..=1024).contains(&self.max_bullets)
            || !(1..=64 * 1024 * 1024).contains(&self.max_result_bytes) {
            return Err(Int8CorpusSummaryError::InvalidLimits);
        }
        let a = self.aggregation;
        (a.max_value_bytes as u64).checked_mul(8)
            .and_then(|n| n.checked_add((a.max_unique_bullets as u64).checked_mul(512)?))
            .and_then(|n| n.checked_add((a.max_citations as u64).checked_mul(256)?))
            .and_then(|n| n.checked_add((a.max_evidence_spans as u64)
                .checked_mul(std::mem::size_of::<VerifiedSourceSpan>() as u64)?.checked_mul(2)?))
            .ok_or(Int8CorpusSummaryError::InvalidLimits)
    }
    pub fn validate(self, mapping: Int8SourceMapLimits) -> Result<(), Int8CorpusSummaryError> {
        self.aggregation.validate()?;
        if !(1..=1024).contains(&self.max_bullets)
            || !(1..=64 * 1024 * 1024).contains(&self.max_result_bytes)
            || self.aggregation.max_value_bytes > mapping.reduction.max_value_bytes
            || self.max_result_bytes > mapping.reduction.max_result_bytes {
            return Err(Int8CorpusSummaryError::InvalidLimits);
        }
        Ok(())
    }
}

pub enum Int8CorpusSummaryError {
    InvalidLimits, Accounting,
    Map(Int8SourceMapError), Source(Int8SourceError), Summary(SummaryError),
    Execution(ExecutionError<CorpusSummaryError<Int8SourceError>>),
}
impl fmt::Display for Int8CorpusSummaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidLimits => "invalid int8 document summary limits or task",
            Self::Accounting => "int8 document summary complete accounting diverged",
            Self::Map(_) => "int8 document summary map admission refused",
            Self::Source(_) => "int8 document summary native pass refused",
            Self::Summary(_) => "int8 document summary evidence or output refused",
            Self::Execution(_) => "int8 document summary reduction refused",
        })
    }
}
impl fmt::Debug for Int8CorpusSummaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int8CorpusSummaryError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Map(e) => Some(e), Self::Source(e) => Some(e),
            Self::Summary(e) => Some(e), Self::Execution(e) => Some(e), _ => None }
    }
}
impl From<Int8SourceMapError> for Int8CorpusSummaryError { fn from(e: Int8SourceMapError) -> Self { Self::Map(e) } }
impl From<Int8SourceError> for Int8CorpusSummaryError { fn from(e: Int8SourceError) -> Self { Self::Source(e) } }
impl From<SummaryError> for Int8CorpusSummaryError { fn from(e: SummaryError) -> Self { Self::Summary(e) } }
impl Int8CorpusSummaryError {
    pub fn cancellation(&self) -> Option<DecodeCancellationKind> {
        match self {
            Self::Map(e) => e.cancellation(), Self::Source(e) => e.cancellation(),
            Self::Execution(ExecutionError::Task { source: CorpusSummaryError::Pass(e), .. }) => e.cancellation(),
            _ => None,
        }
    }
}

#[derive(Serialize)]
pub struct Int8CorpusSummaryRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub numerics_profile: &'static str,
    pub chunk_profile: &'static str,
    pub semantics: &'static str,
    /// Full mapped source interval, INCLUDING chunks whose bullets lose top-k.
    pub source_span: VerifiedSourceSpan,
    pub map_batches: usize,
    pub reduce_calls: usize,
    pub reduction_levels: usize,
    pub planned_model_work: Int8Work,
    pub model_work: Int8Work,
    pub reserved_mask_node_visits: u64,
    pub mask_node_visit_charge: u64,
    pub verification_scan_steps: u64,
    pub summary: CorpusSummaryResult,
    #[serde(skip)]
    request_binding: [u8; 32],
    #[serde(skip)]
    result_binding: [u8; 32],
}

/// The complete unchanged semantic summary plus separately authenticated
/// physical scheduling. Only real admitted native windows can mint this seal.
#[derive(Serialize)]
pub struct Int8CorpusSummaryCohortRun {
    pub schema_version: u32,
    pub execution: &'static str,
    pub document: Int8CorpusSummaryRun,
    pub cohorts: Int8SourceMapCohortStats,
    #[serde(skip)]
    cohort_chunks: usize,
    #[serde(skip)]
    result_binding: [u8; 32],
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Int8SummaryPreflight {
    map: Int8SourceMapPreflight,
    limits: Int8SummaryLimits,
    request_binding: [u8; 32],
}
impl fmt::Debug for Int8SummaryPreflight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Int8SummaryPreflight").field("map", &self.map)
            .field("limits", &self.limits).finish_non_exhaustive()
    }
}
impl Int8SourceMapPreflight {
    /// Add the complete reducer allowance to the exact map request before
    /// execution. A changed top-k, evidence or scan cap is a different request.
    pub fn summary_with_control<C: DecodeStepControl>(&self, limits: Int8SummaryLimits,
        control: &mut C) -> Result<Int8SummaryPreflight, Int8CorpusSummaryError> {
        self.summary_with_checkpoints(limits, &mut || checkpoint(control).map_err(Int8SourceMapError::from))
    }
    fn summary_with_checkpoints<F>(&self, limits: Int8SummaryLimits, check: &mut F)
        -> Result<Int8SummaryPreflight, Int8CorpusSummaryError>
        where F: FnMut() -> Result<(), Int8SourceMapError> {
        check()?;
        limits.aggregation.validate()?;
        if self.task != BuiltInTask::Summarize || !(1..=1024).contains(&limits.max_bullets)
            || !(1..=64 * 1024 * 1024).contains(&limits.max_result_bytes)
            || limits.aggregation.max_value_bytes > self.max_value_bytes
            || limits.max_result_bytes as u64 > self.max_result_bytes {
            return Err(Int8CorpusSummaryError::InvalidLimits);
        }
        let request_binding = question::binding::derived_request_with_checkpoints(
            b"fnlp-int8-summary-reduction-request-v1", self.request_binding,
            &(limits.aggregation, limits.max_bullets, limits.max_result_bytes), check)?;
        Ok(Int8SummaryPreflight { map: *self, limits, request_binding })
    }
}
impl Int8SummaryPreflight {
    pub fn verify_completed_cohorts(&self, run: &Int8CorpusSummaryCohortRun)
        -> Result<(), Int8CorpusSummaryError> {
        self.verify_completed_cohorts_with_control(run, &mut question::binding::Continue)
    }
    /// Bind every ranked bullet, omitted count and original citation to the
    /// exact source, selected-row strategy, reducer limits and native schedule.
    pub fn verify_completed_cohorts_with_control<C: DecodeStepControl>(&self,
        run: &Int8CorpusSummaryCohortRun, control: &mut C) -> Result<(), Int8CorpusSummaryError> {
        checkpoint(control)?;
        self.verify_completed_with_control(&run.document, control)?;
        cohort::check_aggregate_stats(self.map, run.cohorts, run.document.map_batches, run.document.model_work)?;
        if run.schema_version != 1 || run.execution != INT8_CORPUS_SUMMARY_COHORT_EXECUTION
            || run.cohort_chunks != self.map.cohort_chunks
            || run.result_binding != summary_cohort_binding(run, self.limits.max_result_bytes, control)? {
            return Err(Int8CorpusSummaryError::Accounting);
        }
        checkpoint(control)?; Ok(())
    }
    pub fn verify_completed(&self, run: &Int8CorpusSummaryRun) -> Result<(), Int8CorpusSummaryError> {
        self.verify_completed_with_checkpoints(run, &mut || Ok(()))
    }
    pub fn verify_completed_with_control<C: DecodeStepControl>(&self, run: &Int8CorpusSummaryRun,
        control: &mut C) -> Result<(), Int8CorpusSummaryError> {
        self.verify_completed_with_checkpoints(run,
            &mut || checkpoint(control).map_err(Int8SourceMapError::from))
    }
    fn verify_completed_with_checkpoints<F>(&self, run: &Int8CorpusSummaryRun, check: &mut F)
        -> Result<(), Int8CorpusSummaryError> where F: FnMut() -> Result<(), Int8SourceMapError> {
        check()?;
        if run.request_binding != self.request_binding || run.result_binding != summary_result_binding(run,
            self.limits.max_result_bytes as u64, check)? { return Err(Int8CorpusSummaryError::Accounting); }
        let summary = &run.summary;
        if run.schema_version != 1 || run.execution != INT8_CORPUS_SUMMARY_EXECUTION
            || run.numerics_profile != STRICT_INT8_PROFILE || run.chunk_profile != CHUNK_PROFILE
            || run.semantics != "exact-bullet-evidence-union-no-neural-synthesis-v1"
            || run.source_span != self.map.source_span
            || run.planned_model_work != self.map.work || run.reserved_mask_node_visits != self.map.masks
            || !within(run.model_work, self.map.work) || run.mask_node_visit_charge > self.map.masks
            || run.verification_scan_steps > self.limits.aggregation.max_scan_steps
            || summary.schema_version != 1 || summary.task_spec_version != SUMMARIZE_TASK_VERSION
            || summary.reduction_policy != SUMMARY_REDUCTION_POLICY
            || summary.mapped_chunks != self.map.chunks || summary.requested_max_bullets != self.limits.max_bullets
            || summary.bullets.len() > self.limits.max_bullets
            || summary.bullets.len().checked_add(summary.omitted_bullets)
                .is_none_or(|n| n > self.limits.aggregation.max_unique_bullets)
            || summary.forward_positions != run.model_work.forward_positions
            || summary.projected_logits != run.model_work.projected_logits
            || summary.mask_node_visit_charge != run.mask_node_visit_charge {
            return Err(Int8CorpusSummaryError::Accounting);
        }
        check()?;
        Ok(())
    }
}
fn summary_result_binding<F>(run: &Int8CorpusSummaryRun, cap: u64, check: &mut F)
    -> Result<[u8; 32], Int8SourceMapError> where F: FnMut() -> Result<(), Int8SourceMapError> {
    question::binding::composed_result_with_checkpoints(b"fnlp-int8-summary-reduction-result-v1",
        run.request_binding, &[], run, cap, check)
}

fn summary_cohort_binding<C: DecodeStepControl>(run: &Int8CorpusSummaryCohortRun,
    max_result_bytes: usize, control: &mut C) -> Result<[u8; 32], Int8SourceMapError> {
    let cap = (max_result_bytes as u64).checked_add(COHORT_ENVELOPE_BYTES).ok_or(Int8SourceMapError::WorkLimit)?;
    question::binding::composed_result(b"fnlp-int8-summary-cohort-result-v1", run.document.request_binding,
        &[run.document.result_binding], &(run.cohort_chunks, run), cap, control)
}

pub(super) fn finish_cohorts<C: DecodeStepControl>(document: Int8CorpusSummaryRun,
    cohorts: Int8SourceMapCohortStats, expected: Int8SummaryPreflight, control: &mut C)
    -> Result<Int8CorpusSummaryCohortRun, Int8CorpusSummaryError> {
    checkpoint(control)?;
    let mut run = Int8CorpusSummaryCohortRun { schema_version: 1,
        execution: INT8_CORPUS_SUMMARY_COHORT_EXECUTION, document, cohorts,
        cohort_chunks: expected.map.cohort_chunks, result_binding: [0; 32] };
    run.result_binding = summary_cohort_binding(&run, expected.limits.max_result_bytes, control)?;
    expected.verify_completed_cohorts_with_control(&run, control)?;
    Ok(run)
}

impl PreparedInt8SourceMap<'_> {
    /// Model-free check of the entire prepared task set and reduction limits.
    /// A NER/keyphrase plan or mixed summary options cannot enter this reducer.
    pub fn check_summary(&self, limits: Int8SummaryLimits) -> Result<(), Int8CorpusSummaryError> {
        self.summary_options(limits).map(|_| ())
    }
    fn summary_options(&self, limits: Int8SummaryLimits) -> Result<SummaryOptions, Int8CorpusSummaryError> {
        limits.validate(self.limits)?;
        let mut options = None;
        for plan in &self.plans {
            let Finalizer::Summarize(value) = &plan.finalizer else { return Err(Int8CorpusSummaryError::InvalidLimits); };
            if options.is_some_and(|old| old != *value) || plan.execution_identity().task_spec != SUMMARIZE_TASK_VERSION {
                return Err(Int8CorpusSummaryError::InvalidLimits);
            }
            options = Some(*value);
        }
        options.ok_or(Int8CorpusSummaryError::InvalidLimits)
    }

    /// Every identity is admitted before the first forward. The original source
    /// and all prepared plans remain owned by the caller's resource reservation;
    /// no uncharged model/runtime is constructed here. A failed run is consumed.
    pub fn execute_summary_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        limits: Int8SummaryLimits, control: &mut C) -> Result<Int8CorpusSummaryRun, Int8CorpusSummaryError> {
        checkpoint(control)?;
        self.check_summary(limits)?;
        self.preflight(admitted, engine)?;
        let driver = NativeDriver { engine, vocabulary, control, limits: self.limits, prefill: None };
        self.execute_summary_with_driver(admitted, limits, driver)
    }

    /// Packed prompts reuse the same native context through every source map;
    /// exact bullet/evidence union and final ranking use the unchanged reducer.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_summary_layer_major_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        limits: Int8SummaryLimits, prefill: Int8PrefillLimits, control: &mut C)
        -> Result<Int8CorpusSummaryRun, Int8CorpusSummaryError> {
        checkpoint(control)?;
        check_prefill(prefill)?;
        self.check_summary(limits)?;
        self.preflight(admitted, engine)?;
        let driver = NativeDriver { engine, vocabulary, control, limits: self.limits, prefill: Some(prefill) };
        self.execute_summary_with_driver(admitted, limits, driver)
    }

    /// Execute every selected-row native window before exact bullet/evidence
    /// union. Final top-k is applied only after the complete frontier exists.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_summary_cohorts_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        limits: Int8SummaryLimits, budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
        -> Result<Int8CorpusSummaryCohortRun, Int8CorpusSummaryError> {
        checkpoint(control)?;
        self.check_summary(limits)?;
        let expected = self.expected.summary_with_control(limits, control)?;
        let mut stats = Int8SourceMapCohortStats::default();
        let driver = self.aggregate_driver(admitted, model, vocabulary, budget, kernel, &mut stats, control)?;
        let document = self.execute_summary_with_driver(admitted, limits, driver)?;
        finish_cohorts(document, stats, expected, control)
    }

    #[cfg(any(feature = "asupersync-runtime", test))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_summary_cohorts_with_executor_control<C: DecodeStepControl>(self,
        admitted: &[ExecutionIdentity], model: &CurrentCandidateInt8Model, vocabulary: &ExtractionVocabulary,
        limits: Int8SummaryLimits, budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
        executor: &mut dyn Int8ProjectionExecutor, control: &mut C)
        -> Result<Int8CorpusSummaryCohortRun, Int8CorpusSummaryError> {
        checkpoint(control)?;
        self.check_summary(limits)?;
        let expected = self.expected.summary_with_control(limits, control)?;
        let mut stats = Int8SourceMapCohortStats::default();
        let driver = self.aggregate_driver_with_executor(admitted, model, vocabulary, budget,
            kernel, executor, &mut stats, control)?;
        let document = self.execute_summary_with_driver(admitted, limits, driver)?;
        finish_cohorts(document, stats, expected, control)
    }

    // Private test seam; public callers cannot replace native execution with
    // fabricated summaries or receipts. Shares the actual map receipt checker.
    pub(super) fn execute_summary_with_driver<D: SourceDriver>(&self, admitted: &[ExecutionIdentity],
        limits: Int8SummaryLimits, driver: D) -> Result<Int8CorpusSummaryRun, Int8CorpusSummaryError> {
        let options = self.summary_options(limits)?;
        verify_identities(&self.plans, admitted)?;
        let driver = RefCell::new(driver);
        let expected = self.expected.summary_with_checkpoints(limits,
            &mut || driver.borrow_mut().checkpoint().map_err(Int8SourceMapError::from))?;
        let mut checkpoint_error = None;
        let pass = Pass { plans: &self.plans, admitted, driver: &driver, options,
            next_chunk: 0, work: Int8Work::default(), masks: 0, mask_cap: self.limits.mask_visits_per_chunk };
        let mut task = CorpusSummaryTask::new_int8(pass, limits.aggregation)?;
        // RefCell borrows never overlap: the coordinator and synchronous native
        // calls use the SAME driver/control. Preserve the exact cancellation
        // kind instead of replacing it with an untyped map/reduce checkpoint.
        let reduced = mapreduce::execute(&self.chunks, &mut task, self.limits.reduction, || {
            match driver.borrow_mut().checkpoint() {
                Ok(()) => Ok(()),
                Err(error) => { checkpoint_error = Some(error); Err(MapReduceError::Cancelled) }
            }
        });
        if let Some(error) = checkpoint_error { return Err(error.into()); }
        let reduced = reduced.map_err(Int8CorpusSummaryError::Execution)?;
        driver.borrow_mut().checkpoint()?;
        let metadata = (reduced.root().source_span(), reduced.map_batches(), reduced.reduce_calls(), reduced.reduction_levels());
        let scan_steps = limits.aggregation.max_scan_steps - task.scan_steps_remaining();
        let pass = task.into_pass();
        if pass.next_chunk != self.plans.len() || reduced.root().value().mapped_chunks() != self.plans.len()
            || !within(pass.work, self.work) || pass.masks > self.masks {
            return Err(Int8CorpusSummaryError::Accounting);
        }
        let summary = reduced.into_value().into_ranked(limits.max_bullets, limits.max_result_bytes)?;
        if summary.forward_positions != pass.work.forward_positions || summary.projected_logits != pass.work.projected_logits
            || summary.mask_node_visit_charge != pass.masks { return Err(Int8CorpusSummaryError::Accounting); }
        let mut output = Int8CorpusSummaryRun { schema_version: 1, execution: INT8_CORPUS_SUMMARY_EXECUTION,
            numerics_profile: STRICT_INT8_PROFILE, chunk_profile: CHUNK_PROFILE,
            semantics: "exact-bullet-evidence-union-no-neural-synthesis-v1",
            source_span: metadata.0, map_batches: metadata.1, reduce_calls: metadata.2, reduction_levels: metadata.3,
            planned_model_work: self.work, model_work: pass.work, reserved_mask_node_visits: self.masks,
            mask_node_visit_charge: pass.masks, verification_scan_steps: scan_steps, summary,
            request_binding: expected.request_binding, result_binding: [0; 32] };
        let mut check = || driver.borrow_mut().checkpoint().map_err(Int8SourceMapError::from);
        output.result_binding = summary_result_binding(&output, limits.max_result_bytes as u64, &mut check)?;
        expected.verify_completed_with_checkpoints(&output, &mut check)?;
        Ok(output)
    }
}

struct Pass<'a, D> {
    plans: &'a [PreparedInt8SourceTask], admitted: &'a [ExecutionIdentity], driver: &'a RefCell<D>,
    options: SummaryOptions, next_chunk: usize, work: Int8Work, masks: u64, mask_cap: u64,
}
impl<D: SourceDriver> SummaryPass for Pass<'_, D> {
    type Error = Int8SourceError;
    fn options(&self) -> SummaryOptions { self.options }
    fn run(&mut self, chunk: &SourceChunk<'_>) -> Result<SummaryResult, Int8SourceError> {
        let mut driver = self.driver.borrow_mut();
        driver.checkpoint()?;
        if chunk.id() != self.next_chunk { return Err(Int8SourceError::InvalidResult); }
        let plan = self.plans.get(chunk.id()).ok_or(Int8SourceError::InvalidResult)?;
        let admitted = self.admitted.get(chunk.id()).ok_or(Int8SourceError::InvalidResult)?;
        let result = driver.run(plan, admitted)?;
        check_run(plan, &result, self.mask_cap)?;
        self.work = add_work(self.work, result.model_work).ok_or(Int8SourceError::InvalidResult)?;
        self.masks = self.masks.checked_add(mask_charge(&result.result)?).ok_or(Int8SourceError::InvalidResult)?;
        let SourceTaskResult::Summarize(summary) = result.result else { return Err(Int8SourceError::InvalidResult); };
        self.next_chunk += 1;
        driver.checkpoint()?;
        Ok(summary)
    }
}

#[cfg(test)] pub(crate) mod tests;
