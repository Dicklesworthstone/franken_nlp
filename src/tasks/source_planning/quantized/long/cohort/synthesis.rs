//! Sequential selected-row discovery and scalar quote-only synthesis.
//! Native discovery drains before the continuation allocates its full context.
//! The original task retains evidence, work and private completion authority.
use super::*;

pub const INT8_SYNTHESIS_COHORT_EXECUTION: &str = "portable-int8-selected-discovery-cohorts-scalar-synthesis-v1";
pub const INT8_HIERARCHY_COHORT_EXECUTION: &str = "portable-int8-selected-discovery-cohorts-scalar-hierarchy-v1";

#[derive(Serialize)]
pub struct Int8SynthesisCohortRun<T> {
    pub schema_version: u32,
    pub execution: &'static str,
    /// Complete synthesis or hierarchy result, including every discovery outcome.
    pub document: T,
    /// Physical discovery only; the document retains scalar synthesis work.
    pub discovery_cohorts: Int8SourceMapCohortStats,
    #[serde(skip)]
    pub(in crate::tasks::source_planning::quantized::long) cohort_chunks: usize,
    #[serde(skip)]
    pub(in crate::tasks::source_planning::quantized::long) result_binding: [u8; 32],
}

impl Int8SourceMapCohortRequirement {
    /// Componentwise native peak over sequential discovery and continuation.
    /// Reserve the full scalar context before discovery even if no evidence is
    /// eventually collected. Decoder and retained evidence claims are separate.
    pub fn with_synthesis_context(mut self, context_limit: usize, task_kv_limit: u64)
        -> Result<Self, Int8SourceMapError> {
        let scalar = Int8MemoryRequirement::for_context(context_limit).map_err(native_error)?;
        if scalar.kv_bytes > task_kv_limit { return Err(Int8SourceMapError::Admission); }
        self.native.kv_bytes = self.native.kv_bytes.max(scalar.kv_bytes);
        self.native.rope_bytes = self.native.rope_bytes.max(scalar.rope_bytes);
        self.native.scratch_payload_bound = self.native.scratch_payload_bound.max(scalar.scratch_payload_bound);
        Ok(self)
    }
}

/// Called only after the original map has finished and dropped every cohort.
pub(in crate::tasks::source_planning::quantized::long)
fn scalar_engine<'w, C: DecodeStepControl>(model: &'w CurrentCandidateInt8Model,
    budget: Int8SourceMapCohortBudget, kernel: Int8Kernel, control: &mut C)
    -> Result<StrictInt8Engine<'w>, Int8SourceMapError> {
    checkpoint(control)?;
    StrictInt8Engine::new(model.weight_view().map_err(source_native_error)?,
        budget.context_limit, budget.native_memory)
        .map(|engine| engine.with_kernel(kernel)).map_err(native_error)
}

/// Reuse the caller's one projection team after every discovery engine has
/// released its borrow. The host retains all claims through the team's join.
#[cfg(any(feature = "asupersync-runtime", test))]
pub(in crate::tasks::source_planning::quantized::long)
fn scalar_engine_with_executor<'w, C: DecodeStepControl>(model: &'w CurrentCandidateInt8Model,
    budget: Int8SourceMapCohortBudget, kernel: Int8Kernel,
    executor: &'w mut dyn Int8ProjectionExecutor, control: &mut C)
    -> Result<StrictInt8Engine<'w>, Int8SourceMapError> {
    scalar_engine(model, budget, kernel, control)?.with_projection_executor(executor).map_err(native_error)
}

/// Admit the dynamically compiled evidence prompt against the same model and
/// original allowance. A discovery receipt cannot authorize a foreign prompt.
pub(in crate::tasks::source_planning::quantized::long)
fn run_scalar<C: DecodeStepControl>(plan: &PreparedInt8SourceTask, engine: &mut StrictInt8Engine<'_>,
    vocabulary: &ExtractionVocabulary, mapping: Int8SourceMapLimits, control: &mut C)
    -> Result<Int8SourceTaskRun, Int8SourceMapError> {
    preflight_plans(std::slice::from_ref(plan), std::slice::from_ref(plan.execution_identity()), engine)?;
    let mut driver = NativeDriver { engine, vocabulary, control, limits: mapping, prefill: None };
    Ok(driver.run(plan, plan.execution_identity())?)
}

pub(in crate::tasks::source_planning::quantized::long)
fn result_binding<T: Serialize, C: DecodeStepControl>(run: &Int8SynthesisCohortRun<T>,
    request: [u8; 32], nested: &[[u8; 32]], cap: u64, control: &mut C)
    -> Result<[u8; 32], Int8SourceMapError> {
    let cap = cap.checked_add(COHORT_ENVELOPE_BYTES).ok_or(Int8SourceMapError::WorkLimit)?;
    question::binding::composed_result(b"fnlp-int8-synthesis-cohort-result-v1", request,
        nested, &(run.cohort_chunks, run), cap, control)
}

#[cfg(test)] mod tests;
