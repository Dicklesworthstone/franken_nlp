//! One admitted INT8 source generation and complete-source semantic review.
//! Source bytes and citations retain their original authority; the correlated
//! second reader is an explicit diagnostic with one nonrenewable work budget.
pub mod document;
pub mod question;

use super::*;
use crate::{
    grammar::mask::MaskWorkLimits,
    native_engine::{decode::DecodeStepControl, simd::Int8Kernel,
        strict_int8::{Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE, prefill::Int8PrefillLimits}},
    tasks::{ir::TaskBudget, judge::JudgeLimits, source_planning::{SourceTaskResult,
        quantized::{semantic::{Int8SourceSemanticError,
            Int8SourceSemanticRun, PreparedInt8SourceSemantic, SourceSemanticInputFacts,
            SourceSemanticLimits, SourceSemanticStatus, INT8_SOURCE_SEMANTIC_EXECUTION,
            SOURCE_SEMANTIC_VERSION, SOURCE_SEMANTIC_CLAIM_VERSION, SOURCE_SEMANTIC_SCOPE,
            SOURCE_SEMANTIC_CALIBRATION}}}},
    tokenizer::untrusted::UntrustedEncoding,
};

/// Admission for the source task, all retained review heads and publication.
#[derive(Clone, Copy, Debug)]
pub struct Int8SourceSemanticHostLimits {
    pub native: NativeLimits,
    pub masks: MaskWorkLimits,
    pub max_mask_node_visits: u64,
    pub preparation_reserve_bytes: u64,
}
/// Modeled simultaneous ledger occupancy, separate from resident weights,
/// caller preparation and worker scratch; this is not an OS RSS guarantee.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceSemanticHostRequirements {
    pub native: Int8MemoryRequirement,
    pub native_workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub output_bytes: u64,
}
impl Int8SourceSemanticHostRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.preparation_bytes, self.output_bytes])
    }
}
impl Int8SourceSemanticHostLimits {
    #[allow(clippy::too_many_arguments)]
    pub fn requirements(self, source: TaskBudget, judge: TaskBudget,
        semantic: SourceSemanticLimits, planning: JudgeLimits, input: SourceSemanticInputFacts)
        -> Result<Int8SourceSemanticHostRequirements, HostedError> {
        self.requirements_with_schedule(source, judge, semantic, planning, input,
            &UntrustedEncoding::ByteFallback, None)
    }

    /// All dynamic review plans coexist before the first review forward.
    /// Account for their complete sources, prompts and results, plus the one
    /// reused compact-tokenizer workspace and optional prompt morsel storage.
    #[allow(clippy::too_many_arguments)]
    pub fn requirements_with_schedule(self, source: TaskBudget, judge: TaskBudget,
        semantic: SourceSemanticLimits, planning: JudgeLimits, input: SourceSemanticInputFacts,
        encoding: &UntrustedEncoding, prefill: Option<Int8PrefillLimits>)
        -> Result<Int8SourceSemanticHostRequirements, HostedError> {
        self.native.run.validate()?;
        let prefill_bytes = prefill.map(Int8PrefillLimits::validate).transpose()
            .map_err(HostedError::Native)?.unwrap_or(0);
        let encoding_bytes = match encoding {
            UntrustedEncoding::ByteFallback => 0,
            UntrustedEncoding::SafeBpeV1(limits) => limits.requirements()
                .map_err(|_| HostedError::Limits("INT8 source review encoding workspace"))?.workspace_bytes,
        };
        source.validate().map_err(|_| HostedError::Limits("INT8 source review source budget"))?;
        judge.validate().map_err(|_| HostedError::Limits("INT8 source review judge budget"))?;
        semantic.validate().map_err(|_| HostedError::Limits("INT8 source review semantic limits"))?;
        if self.preparation_reserve_bytes == 0 || self.native.allocator_reserve_bytes == 0
            || self.masks.max_trie_node_visits == 0 || self.masks.checkpoint_interval_nodes == 0
            || self.max_mask_node_visits == 0 || input.source_bytes == 0
            || input.source_bytes > semantic.max_source_bytes || input.question_bytes > semantic.max_claim_bytes
            || input.passage_count > 1024 || (input.passage_count == 0) != (input.question_bytes == 0)
            || source.max_output_bytes > semantic.max_output_bytes || judge.max_output_bytes > semantic.max_output_bytes
            || planning.max_total_prompt_tokens == 0 || planning.max_total_candidate_tokens == 0
            || planning.max_total_projected_logits == 0 || planning.max_output_bytes == 0
            || planning.per_head.max_candidates == 0 || planning.per_head.max_total_tokens == 0
            || planning.per_head.max_nodes == 0 || planning.per_head.max_depth == 0
            || planning.per_head.max_candidate_id_bytes == 0 || planning.per_head.max_projected_logits == 0 {
            return Err(HostedError::Limits("INT8 source review complete preparation and mask limits"));
        }
        let native = requirements(self.native)?;
        if native.kv_bytes > source.max_kv_bytes || native.kv_bytes > judge.max_kv_bytes {
            return Err(HostedError::Limits("INT8 source review both stages need full resident KV"));
        }
        let statements = semantic.max_statements as u64;
        let sources = product(statements.checked_add(4)
            .ok_or(HostedError::Limits("INT8 source review statement arithmetic"))?, input.source_bytes as u64)?;
        let prompts = product(semantic.max_total_prompt_tokens as u64, 64)?;
        let candidates = product(product(statements, planning.max_total_candidate_tokens as u64)?, 256)?;
        let ids = product(product(product(statements, 32 * 3)?,
            planning.per_head.max_candidate_id_bytes as u64)?, 2)?;
        let plans = product(statements, 65_536)?;
        let judge_results = product(product(statements,
            judge.max_output_bytes.min(planning.max_output_bytes))?, 4)?;
        let preparation_bytes = sum(&[self.preparation_reserve_bytes, encoding_bytes, sources,
            prompts, candidates, ids, plans, judge_results, product(source.max_output_bytes, 6)?,
            product(semantic.max_total_claim_bytes as u64, 4)?, product(input.question_bytes as u64, 8)?,
            product(input.passage_count as u64, 2048)?])?;
        let native_workspace_bytes = sum(&[native.rope_bytes, native.scratch_payload_bound,
            self.native.allocator_reserve_bytes, prefill_bytes])?;
        let output_bytes = sum(&[product(semantic.max_output_bytes, 4)?,
            product(u64::from(source.max_output_tokens), 8)?, 4096])?;
        let required = Int8SourceSemanticHostRequirements { native, native_workspace_bytes,
            preparation_bytes, output_bytes };
        required.total_bytes()?;
        Ok(required)
    }
}
fn product(a: u64, b: u64) -> Result<u64, HostedError> {
    a.checked_mul(b).ok_or(HostedError::Limits("INT8 source review memory arithmetic"))
}

struct Input { prepared: PreparedInt8SourceSemantic, vocabulary: Arc<ExtractionVocabulary> }
/// This aggregate stays outside the scoped-team callback. It owns every
/// original request and charge until physical worker drain, including on task
/// errors and panics. Native execution only borrows the sealed preparation.
struct Admission {
    input: Charged<Input>,
    kv: Option<Pending>, scratch: Option<Pending>, output: Option<Pending>,
    _kv: Option<CommittedMemory>, _scratch: Option<CommittedMemory>, _lease: EngineLease,
}
impl Admission {
    fn commit_native(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take().ok_or(HostedError::CompletionMissing)?.commit()?);
        self._scratch = Some(self.scratch.take().ok_or(HostedError::CompletionMissing)?.commit()?);
        Ok(())
    }
    fn finish(&mut self, run: Int8SourceSemanticRun) -> Result<HostedOutput<Int8SourceSemanticRun>, HostedError> {
        match self.output.take().ok_or(HostedError::CompletionMissing)?.commit() {
            Ok(memory) => Ok(GuardedOutput::new(run, memory)),
            Err(error) => { drop(run); Err(error) }
        }
    }
}
fn admit(host: &NlpEngine, prepared: PreparedInt8SourceSemantic,
    vocabulary: Arc<ExtractionVocabulary>, required: Int8SourceSemanticHostRequirements)
    -> Result<Admission, HostedError> {
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.preparation_bytes)?,
        || Ok(Input { prepared, vocabulary }))?;
    let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_bytes)?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.native_workspace_bytes)?;
    Ok(Admission { input, kv: Some(kv), scratch: Some(scratch), output: Some(output),
        _kv: None, _scratch: None, _lease: lease })
}
fn execute_prepared(input: &Input, engine: &mut StrictInt8Engine<'_>,
    limits: Int8SourceSemanticHostLimits, prefill: Option<Int8PrefillLimits>, control: &mut RunControl)
    -> Result<Int8SourceSemanticRun, HostedError> {
    checkpoint(control)?;
    let prepared = &input.prepared;
    let source = prepared.source_reserved_work(); let max_work = prepared.max_model_work();
    let source_execution = prepared.source_execution_version();
    let policy = prepared.policy_digest(); let task = prepared.execution_identity().task_spec.clone();
    let encoding = prepared.input_encoding().clone();
    let initial = prepared.input_encoding_work().unwrap_or_default();
    let run = prepared.execute_retained_with_control(engine, &input.vocabulary,
        limits.masks, limits.max_mask_node_visits, prefill, control).map_err(HostedError::SourceSemantic)?;
    check_completion(&run, &task, source_execution, source, max_work, policy)?;
    run.verify_input_encoding(&encoding, initial).map_err(HostedError::SourceSemantic)?;
    if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) {
        return Err(HostedError::SourceSemantic(Int8SourceSemanticError::Accounting));
    }
    checkpoint(control)?;
    Ok(run)
}

impl NlpEngine {
    /// Generate the source result and review each complete statement against
    /// all original evidence. No partial combined result escapes on failure.
    pub fn execute_int8_semantic_source(&self, model: &ResidentInt8, prepared: PreparedInt8SourceSemantic,
        vocabulary: Arc<ExtractionVocabulary>, limits: Int8SourceSemanticHostLimits,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8SourceSemanticRun>, HostedError> {
        self.execute_int8_semantic_source_with_prefill(model, prepared, vocabulary, limits, None, cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_semantic_source_layer_major(&self, model: &ResidentInt8,
        prepared: PreparedInt8SourceSemantic, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SourceSemanticHostLimits, prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SourceSemanticRun>, HostedError> {
        self.execute_int8_semantic_source_with_prefill(model, prepared, vocabulary, limits, Some(prefill), cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_int8_semantic_source_with_prefill(&self, model: &ResidentInt8,
        prepared: PreparedInt8SourceSemantic, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SourceSemanticHostLimits, prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SourceSemanticRun>, HostedError> {
        dispatch::preflight(self, limits.native.run)?;
        let required = checked_requirements(self, model, &prepared, limits, prefill)?;
        let admission = admit(self, prepared, vocabulary, required)?;
        let model = model.clone();
        dispatch::run(self, limits.native.run, cancellation, move |control| {
            let mut admission = admission;
            checkpoint(control)?;
            let mut engine = model.inner.loaded.value.engine(limits.native.context_tokens,
                memory_budget(required.native)).map_err(HostedError::Model)?;
            admission.commit_native()?;
            let run = execute_prepared(&admission.input.value, &mut engine, limits, prefill, control)?;
            drop(engine);
            admission.finish(run)
        })
    }
    /// One admitted row team spans generation and every review, then physically
    /// joins before the output guard returns to the embedding caller.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_semantic_source_with_threads(&self, model: &ResidentInt8,
        prepared: PreparedInt8SourceSemantic, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SourceSemanticHostLimits, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt8TeamResult<Int8SourceSemanticRun>, HostedError> {
        self.execute_int8_semantic_source_team(model, prepared, vocabulary, limits,
            kernel, compute_threads, None, cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_semantic_source_layer_major_with_threads(&self, model: &ResidentInt8,
        prepared: PreparedInt8SourceSemantic, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SourceSemanticHostLimits, kernel: Int8Kernel, compute_threads: usize,
        prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SourceSemanticRun>, HostedError> {
        self.execute_int8_semantic_source_team(model, prepared, vocabulary, limits,
            kernel, compute_threads, Some(prefill), cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_int8_semantic_source_team(&self, model: &ResidentInt8,
        prepared: PreparedInt8SourceSemantic, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SourceSemanticHostLimits, kernel: Int8Kernel, compute_threads: usize,
        prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SourceSemanticRun>, HostedError> {
        dispatch::preflight_int8_team(self, limits.native.run, compute_threads)?;
        let required = checked_requirements(self, model, &prepared, limits, prefill)?;
        let rows = prefill.map_or(1, |limits| limits.max_batch_rows);
        sum(&[required.total_bytes()?, dispatch::int8_prefill_team_workspace_bytes(compute_threads, rows)?])?;
        let admission = admit(self, prepared, vocabulary, required)?;
        dispatch::run_int8_prefill_team_with_finalize(self, limits.native.run, cancellation, model.clone(),
            compute_threads, kernel, rows, admission, move |model, admission, control, team| {
                checkpoint(control)?;
                let mut engine = model.engine(limits.native.context_tokens, memory_budget(required.native))
                    .map_err(HostedError::Model)?.with_kernel(kernel)
                    .with_projection_executor(team).map_err(HostedError::Native)?;
                admission.commit_native()?;
                let run = execute_prepared(&admission.input.value, &mut engine, limits, prefill, control)?;
                drop(engine);
                Ok((run, team.stats().into()))
            }, |(run, compute), admission, _control| {
                // The dispatcher has joined every worker and retains the
                // original invocation authority around this handoff. Failures
                // leave the output claim and input owner in admission to drain.
                Ok(HostedInt8TeamResult::from_guarded(admission.finish(run)?, compute))
            })
    }
}

fn checked_requirements(host: &NlpEngine, model: &ResidentInt8, prepared: &PreparedInt8SourceSemantic,
    limits: Int8SourceSemanticHostLimits, prefill: Option<Int8PrefillLimits>)
    -> Result<Int8SourceSemanticHostRequirements, HostedError> {
    host.check_resident_domain(model)?;
    for identity in [prepared.execution_identity(), prepared.judge_identity()] {
        check_model_identity(model.artifact_identity(), identity)?;
    }
    let work = prepared.source_reserved_work();
    if !matches!(prepared.execution_identity().task_spec.as_str(), "summarize-v1" | "answer-v1")
        || prepared.judge_identity().task_spec != "judge-v1" || work.forward_positions == 0
        || work.forward_positions > limits.native.context_tokens as u64 || !fits(work, prepared.max_model_work()) {
        return Err(HostedError::Limits("INT8 source review original reservation and model identity"));
    }
    limits.requirements_with_schedule(prepared.source_budget(), prepared.judge_budget(), prepared.semantic_limits(),
        prepared.judge_planning_limits(), prepared.input_facts(), prepared.input_encoding(), prefill)
}
fn check_completion(run: &Int8SourceSemanticRun, task: &str, source_execution: &str,
    source: Int8Work, ceiling: Int8Work, policy: Sha256Digest) -> Result<(), HostedError> {
    let refused = || HostedError::SourceSemantic(Int8SourceSemanticError::Accounting);
    let reserved = source.checked_add(run.semantic_model_work).map_err(|_| refused())?;
    let actual = run.source_task.model_work.checked_add(run.semantic_model_work).map_err(|_| refused())?;
    let s = &run.semantic;
    let task_matches = matches!((&run.source_task.result, task),
        (SourceTaskResult::Summarize(_), "summarize-v1") | (SourceTaskResult::Answer(_), "answer-v1"));
    if run.schema_version != 1 || run.execution != INT8_SOURCE_SEMANTIC_EXECUTION
        || run.numerics_profile != STRICT_INT8_PROFILE || run.source_task.schema_version != 1
        || run.source_task.execution != source_execution || !task_matches || run.source_reserved_work != source
        || run.reserved_model_work != reserved || run.model_work != actual || !fits(run.source_task.model_work, source)
        || !fits(actual, reserved) || !fits(reserved, ceiling) || !s.same_model_correlated || s.policy_digest != policy
        || s.schema_version != 1 || s.algorithm != SOURCE_SEMANTIC_VERSION || s.claim_rendering != SOURCE_SEMANTIC_CLAIM_VERSION
        || s.evidence_scope != SOURCE_SEMANTIC_SCOPE || s.calibration != SOURCE_SEMANTIC_CALIBRATION
        || s.work.projected_logits != run.semantic_model_work.projected_logits
        || s.attempted_statements.checked_add(s.not_checked_statements) != Some(s.statements.len())
        || s.decided_statements.checked_add(s.abstained_statements) != Some(s.attempted_statements)
        || s.statements.iter().filter(|r| r.status == SourceSemanticStatus::NotChecked).count() != s.not_checked_statements {
        return Err(refused());
    }
    Ok(())
}
fn fits(work: Int8Work, cap: Int8Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn checkpoint(control: &mut RunControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(HostedError::SourceSemantic(Int8SourceSemanticError::Cancelled(cause))),
        None => Ok(()),
    }
}

#[cfg(test)] mod tests;
