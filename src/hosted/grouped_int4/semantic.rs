//! One charged native extraction and explicitly requested correlated review.
use super::*;
use std::sync::Mutex;
mod document;
pub use document::{Int4SemanticObjectDocumentHostLimits, Int4SemanticObjectDocumentRequirements,
    int4_semantic_object_document_requirements, Int4SemanticObjectDocumentCorpusConfig,
    Int4SemanticObjectDocumentCorpusRequirements, int4_semantic_object_document_corpus_requirements};
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use document::{Int4SemanticObjectDocumentJobHostLimits, Int4SemanticObjectDocumentJobRequirements,
    int4_semantic_object_job_requirements};
mod corpus;
pub use corpus::{Int4SemanticCorpusConfig, Int4SemanticCorpusRequirements,
    int4_semantic_corpus_requirements};
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
mod jobs;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use jobs::{Int4SemanticJobRequirements, int4_semantic_job_requirements};
use crate::{
    grammar::mask::MaskWorkLimits,
    native_engine::{constrained_int4, strict_int4::{Int4Work, STRICT_INT4_PROFILE,
        prefill::Int4PrefillLimits}},
    tasks::{ir::TaskBudget, judge::JudgeLimits,
        extract::{ExtractionVocabulary, semantic::{SemanticLimits, grouped_int4::{
            Int4SemanticEncoding, Int4SemanticError, Int4SemanticExtractionRun, PreparedInt4SemanticExtraction,
            INT4_SEMANTIC_EXECUTION}}}},
    tokenizer::untrusted::{SafeBpeWork, UntrustedEncoding},
};

/// Explicit native, mask and preparation admission for BOTH stages. Preparation
/// reserve prices pinned compilers/vocabulary, original schema/source graphs,
/// allocator slack and caller-owned capacities; variable retained second-reader
/// data adds the independent checked floors returned by `requirements`.
#[derive(Clone, Copy, Debug)]
pub struct Int4SemanticHostLimits {
    pub native: NativeLimits,
    pub masks: MaskWorkLimits,
    pub max_mask_node_visits: u64,
    pub preparation_reserve_bytes: u64,
}

/// Modeled simultaneous ledger occupancy, not measured/enforced allocator RSS.
/// Resident model, caller preparation and runtime cleanup are additional.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4SemanticHostRequirements {
    pub native: Int4MemoryRequirement,
    pub native_workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub output_bytes: u64,
}
impl Int4SemanticHostRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.preparation_bytes, self.output_bytes])
    }
}
impl Int4SemanticHostLimits {
    /// Pure preflight quote shared with the CLI before model/snapshot IO. Each
    /// field judge retains its own full source, complete head plans and scores;
    /// all plans coexist before any second-reader forward and while results
    /// accumulate. The final output never discounts those intermediates.
    #[allow(clippy::too_many_arguments)]
    pub fn requirements(self, width: usize, extraction: TaskBudget, judge: TaskBudget,
        semantic: SemanticLimits, judge_planning: JudgeLimits, source_bytes: usize)
        -> Result<Int4SemanticHostRequirements, HostedError> {
        self.requirements_with_encoding(width, extraction, judge, semantic, judge_planning,
            source_bytes, &UntrustedEncoding::ByteFallback)
    }

    /// Compact schema/source preparation and all field reviews share one
    /// sequential encoder workspace, in addition to their retained prompts.
    #[allow(clippy::too_many_arguments)]
    pub fn requirements_with_encoding(self, width: usize, extraction: TaskBudget, judge: TaskBudget,
        semantic: SemanticLimits, judge_planning: JudgeLimits, source_bytes: usize, encoding: &UntrustedEncoding)
        -> Result<Int4SemanticHostRequirements, HostedError> {
        self.requirements_with_schedule(width, extraction, judge, semantic, judge_planning,
            source_bytes, encoding, None)
    }

    /// Price one peak prompt-workspace reservation for extraction and every
    /// sequential field judgment. Persistent worker buffers are an additional
    /// fixed-team charge; neither workspace is multiplied by the field count.
    #[allow(clippy::too_many_arguments)]
    pub fn requirements_with_schedule(self, width: usize, extraction: TaskBudget, judge: TaskBudget,
        semantic: SemanticLimits, judge_planning: JudgeLimits, source_bytes: usize,
        encoding: &UntrustedEncoding, prefill: Option<Int4PrefillLimits>)
        -> Result<Int4SemanticHostRequirements, HostedError> {
        self.native.run.validate()?;
        let prefill_bytes = prefill.map(Int4PrefillLimits::validate).transpose()
            .map_err(native_error)?.unwrap_or(0);
        let encoding_workspace_bytes = match encoding {
            UntrustedEncoding::ByteFallback => 0,
            UntrustedEncoding::SafeBpeV1(limits) => limits.requirements()
                .map_err(|_| HostedError::Limits("INT4 semantic input encoding policy"))?.workspace_bytes,
        };
        extraction.validate().map_err(|_| HostedError::Limits("INT4 semantic extraction budget"))?;
        judge.validate().map_err(|_| HostedError::Limits("INT4 semantic judge budget"))?;
        if self.preparation_reserve_bytes == 0 || self.native.allocator_reserve_bytes == 0
            || self.masks.max_trie_node_visits == 0 || self.masks.checkpoint_interval_nodes == 0
            || self.max_mask_node_visits == 0 || source_bytes == 0
            || !(1..=4096).contains(&semantic.max_fields) || semantic.max_total_claim_bytes == 0
            || semantic.max_template_bytes == 0 || semantic.max_walk_nodes == 0
            || semantic.max_input_json_bytes == 0 || semantic.max_total_prompt_tokens == 0
            || semantic.max_output_bytes == 0 || judge_planning.max_total_prompt_tokens == 0
            || judge_planning.max_total_candidate_tokens == 0 || judge_planning.max_output_bytes == 0
            || judge_planning.per_head.max_candidates == 0 || judge_planning.per_head.max_candidate_id_bytes == 0 {
            return Err(HostedError::Limits("INT4 semantic complete preparation and mask limits"));
        }
        let native = Int4MemoryRequirement::for_context(self.native.context_tokens, width).map_err(native_error)?;
        if native.kv_bytes > extraction.max_kv_bytes || native.kv_bytes > judge.max_kv_bytes {
            return Err(HostedError::Limits("INT4 semantic both stages need full resident KV"));
        }
        let fields = semantic.max_fields as u64;
        let sources = product(fields.checked_add(2).ok_or(HostedError::Limits("INT4 semantic field arithmetic"))?,
            source_bytes as u64)?;
        // TaskIR prompt copies/serialization, retained scorer and native
        // schedule nodes, candidate IDs, and plan/bundle/evidence bookkeeping.
        // The shared judge compiler admits at most 32 heads and 33 candidates
        // per head. All multipliers are conservative modeled storage floors.
        let prompts = product(semantic.max_total_prompt_tokens as u64, 64)?;
        let candidates = product(product(fields, judge_planning.max_total_candidate_tokens as u64)?, 256)?;
        let ids = product(product(product(fields, 32 * 33)?,
            judge_planning.per_head.max_candidate_id_bytes as u64)?, 2)?;
        let plans = product(fields, 65_536)?;
        let judge_results = product(product(fields,
            judge.max_output_bytes.min(judge_planning.max_output_bytes))?, 4)?;
        // JSON pointers may repeat ancestor keys across leaves; escaped paths
        // can approach twice the complete input size per field. Parser/tree
        // and bounded recursive walk storage remain live alongside claims.
        let pointers = product(product(fields, semantic.max_input_json_bytes as u64)?, 2)?;
        let preparation_bytes = sum(&[
            self.preparation_reserve_bytes, encoding_workspace_bytes, sources, prompts, candidates, ids, plans, judge_results, pointers,
            product(extraction.max_output_bytes, 4)?, product(semantic.max_input_json_bytes as u64, 128)?,
            product(semantic.max_walk_nodes as u64, 128)?, product(semantic.max_total_claim_bytes as u64, 4)?,
            product(semantic.max_template_bytes as u64, 4)?,
        ])?;
        let native_workspace_bytes = sum(&[native.rope_bytes, native.scratch_payload_bound,
            self.native.allocator_reserve_bytes, prefill_bytes])?;
        let output_bytes = sum(&[product(semantic.max_output_bytes, 4)?,
            product(u64::from(extraction.max_output_tokens), 8)?, 4096])?;
        let required = Int4SemanticHostRequirements { native, native_workspace_bytes, preparation_bytes, output_bytes };
        required.total_bytes()?;
        Ok(required)
    }
}
fn product(left: u64, right: u64) -> Result<u64, HostedError> {
    left.checked_mul(right).ok_or(HostedError::Limits("INT4 semantic memory arithmetic"))
}

struct SemanticInput {
    prepared: Option<PreparedInt4SemanticExtraction>,
    vocabulary: Arc<ExtractionVocabulary>,
}

/// Kept by the caller until the dispatcher has physically joined its team.
/// Callback discard, native refusal and panic cannot drop the private input
/// or release any request charge early. Input storage precedes its charges.
struct SemanticTeamOwners<T> {
    input: Mutex<T>,
    output: Mutex<Option<CommittedMemory>>,
    _preparation: CommittedMemory,
    _kv: CommittedMemory,
    _scratch: CommittedMemory,
    _lease: EngineLease,
}
impl<T> SemanticTeamOwners<T> {
    fn finish<R>(&self, result: R) -> Result<HostedOutput<R>, HostedError> {
        let memory = self.output.lock().map_err(|_| HostedError::Panicked)?
            .take().ok_or(HostedError::CompletionMissing)?;
        Ok(GuardedOutput::new(result, memory))
    }
}

impl NlpEngine {
    /// Execute a real extraction followed by every configured present scalar's
    /// full-source faithfulness judgment. Null/verbatim/unmapped fields remain
    /// explicitly not checked. The original extraction is preserved; the
    /// correlated, uncalibrated diagnostic neither repairs nor accepts it.
    ///
    /// All dynamic judges must compile and preflight before the first review
    /// forward. The original maximum extraction work is never refunded after
    /// early EOS. One failed stage returns no combined result. Preparation,
    /// native and output guards stay owned through physical cancellation/drain.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_semantic_extract(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticExtraction, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticHostLimits, kernel: PackedInt4Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int4SemanticExtractionRun>, HostedError> {
        self.execute_int4_semantic_extract_scheduled(model, prepared, vocabulary, limits, kernel, None, cancellation)
    }

    /// Run bounded prompt rows through extraction and every field review on
    /// the same native engine under one complete-result admission.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_semantic_extract_layer_major(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticExtraction, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticHostLimits, kernel: PackedInt4Kernel, prefill: Int4PrefillLimits,
        cancellation: CancellationToken) -> Result<HostedOutput<Int4SemanticExtractionRun>, HostedError> {
        self.execute_int4_semantic_extract_scheduled(model, prepared, vocabulary, limits, kernel,
            Some(prefill), cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_int4_semantic_extract_scheduled(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticExtraction, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticHostLimits, kernel: PackedInt4Kernel, prefill: Option<Int4PrefillLimits>,
        cancellation: CancellationToken) -> Result<HostedOutput<Int4SemanticExtractionRun>, HostedError> {
        dispatch::preflight(self, limits.native.run)?;
        let required = checked_requirements(self, model, &prepared, limits, prefill)?;
        let width = prepared.group_width();
        let extraction_work = prepared.extraction_reserved_work();
        let max_work = prepared.max_model_work();
        let encoding = prepared.input_encoding().clone();
        let initial_encoding_work = prepared.input_encoding_work().unwrap_or_default();
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.preparation_bytes)?,
            || Ok(SemanticInput { prepared: Some(prepared), vocabulary }))?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_bytes)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.native_workspace_bytes)?;
        let model = model.clone();
        dispatch::run(self, limits.native.run, cancellation, move |control| {
            let mut input = input;
            checkpoint(control)?;
            let prepared = input.value.prepared.take().ok_or(HostedError::CompletionMissing)?;
            let mut engine = allocate_native(kv, scratch, || {
                StrictInt4Engine::new(&model.inner.loaded.value, limits.native.context_tokens,
                    Int4MemoryBudget { max_kv_bytes: required.native.kv_bytes,
                        max_rope_bytes: required.native.rope_bytes,
                        max_scratch_payload_bytes: required.native.scratch_payload_bound })
                    .map(|engine| engine.with_kernel(kernel)).map_err(native_error)
            })?;
            let result = allocate(output, || {
                let result = execute_prepared(prepared, &mut engine.value, &input.value.vocabulary,
                    limits, prefill, control)?;
                check_completion(&result, width, extraction_work, max_work, &encoding, initial_encoding_work)?;
                if engine.value.is_poisoned() || !engine.value.kv_cache().all_slots_have_len(0) {
                    return Err(semantic_error(Int4SemanticError::Accounting));
                }
                checkpoint(control)?;
                Ok(result)
            })?;
            drop(engine);
            drop(input);
            drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }

    /// Keep one admitted output-row team through extraction and every
    /// complete-source field judgment. The ordinary sealed driver retains
    /// the original work, mask, evidence and cancellation allowances.
    /// Physical worker statistics are separate from semantic result identity.
    /// Team workspace is charged once by the dispatcher and all workers join
    /// before the guarded combined result becomes visible to the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_semantic_extract_with_threads(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticExtraction, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticHostLimits, kernel: PackedInt4Kernel, compute_threads: usize,
        cancellation: CancellationToken)
        -> Result<HostedInt4TeamResult<Int4SemanticExtractionRun>, HostedError> {
        self.execute_int4_semantic_extract_team_scheduled(model, prepared, vocabulary, limits, kernel,
            compute_threads, None, cancellation)
    }

    /// One admitted team handles bounded prompt rows and output-row work for
    /// generation and all reviews. Worker storage is reserved once and stays
    /// owned until every child joins, including cancellation and refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_semantic_extract_layer_major_with_threads(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticExtraction, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticHostLimits, kernel: PackedInt4Kernel, compute_threads: usize,
        prefill: Int4PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedInt4TeamResult<Int4SemanticExtractionRun>, HostedError> {
        self.execute_int4_semantic_extract_team_scheduled(model, prepared, vocabulary, limits, kernel,
            compute_threads, Some(prefill), cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_int4_semantic_extract_team_scheduled(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticExtraction, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticHostLimits, kernel: PackedInt4Kernel, compute_threads: usize,
        prefill: Option<Int4PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedInt4TeamResult<Int4SemanticExtractionRun>, HostedError> {
        dispatch::preflight_int4_team(self, limits.native.run, compute_threads)?;
        let required = checked_requirements(self, model, &prepared, limits, prefill)?;
        let width = prepared.group_width();
        let extraction_work = prepared.extraction_reserved_work();
        let max_work = prepared.max_model_work();
        let encoding = prepared.input_encoding().clone();
        let initial_encoding_work = prepared.input_encoding_work().unwrap_or_default();
        let max_batch_rows = prefill.map_or(1, |limits| limits.max_batch_rows);
        sum(&[required.total_bytes()?, dispatch::int4_prefill_team_workspace_bytes(
            compute_threads, width, max_batch_rows)?])?;
        let lease = self.resources().acquire_lease();
        let input = Pending::reserve(&lease, MemoryClass::JobBuffers, required.preparation_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_bytes)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.native_workspace_bytes)?;
        let owners = Arc::new(SemanticTeamOwners {
            input: Mutex::new(SemanticInput { prepared: Some(prepared), vocabulary }),
            output: Mutex::new(Some(output.commit()?)), _preparation: input.commit()?,
            _kv: kv.commit()?, _scratch: scratch.commit()?, _lease: lease,
        });
        let running = Arc::clone(&owners);
        let completed = dispatch::run_int4_prefill_team(self, limits.native.run, cancellation, model.clone(), compute_threads,
            kernel, max_batch_rows, move |weights, control, team| {
                let input = running.input.lock().map_err(|_| HostedError::Panicked)?;
                checkpoint(control)?;
                let prepared = input.prepared.as_ref().ok_or(HostedError::CompletionMissing)?;
                let mut engine = StrictInt4Engine::new(weights, limits.native.context_tokens,
                    Int4MemoryBudget { max_kv_bytes: required.native.kv_bytes,
                        max_rope_bytes: required.native.rope_bytes,
                        max_scratch_payload_bytes: required.native.scratch_payload_bound })
                    .map_err(native_error)?.with_kernel(kernel)
                        .with_projection_executor(team).map_err(native_error)?;
                let result = prepared.execute_retained_with_control(&mut engine, &input.vocabulary,
                    limits.masks, limits.max_mask_node_visits, prefill, control).map_err(semantic_error)?;
                check_completion(&result, width, extraction_work, max_work, &encoding, initial_encoding_work)?;
                if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) {
                    return Err(semantic_error(Int4SemanticError::Accounting));
                }
                checkpoint(control)?;
                drop(engine);
                let compute = team.stats().into();
                Ok((result, compute))
            });
        // The callback's Arc may already have been discarded or poisoned;
        // this owner remains live through the complete physical handoff.
        let result = completed.and_then(|(result, compute)|
            owners.finish(result).map(|output| HostedInt4TeamResult::new(output, compute)));
        drop(owners);
        result
    }
}

fn execute_prepared(prepared: PreparedInt4SemanticExtraction, engine: &mut StrictInt4Engine<'_>,
    vocabulary: &ExtractionVocabulary, limits: Int4SemanticHostLimits,
    prefill: Option<Int4PrefillLimits>, control: &mut RunControl)
    -> Result<Int4SemanticExtractionRun, HostedError> {
    match prefill {
        None => prepared.execute_with_control(engine, vocabulary, limits.masks,
            limits.max_mask_node_visits, control),
        Some(prefill) => prepared.execute_layer_major_with_control(engine, vocabulary,
            limits.masks, limits.max_mask_node_visits, prefill, control),
    }.map_err(semantic_error)
}

/// Serial and team routes share model, whole-context and complete-result
/// admission. Worker count cannot weaken either stage's authority or budget.
fn checked_requirements(host: &NlpEngine, model: &ResidentInt4,
    prepared: &PreparedInt4SemanticExtraction, limits: Int4SemanticHostLimits,
    prefill: Option<Int4PrefillLimits>)
    -> Result<Int4SemanticHostRequirements, HostedError> {
    if !Arc::ptr_eq(host.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
    for identity in [prepared.execution_identity(), prepared.judge_identity()] {
        constrained_int4::check_model(identity, model.model_identity()).map_err(|_| HostedError::ModelIdentity)?;
    }
    let width = prepared.group_width();
    let work = prepared.extraction_reserved_work();
    if width != model.model_identity().group_width() || prepared.execution_identity().task_spec != "extract-v1"
        || prepared.judge_identity().task_spec != "judge-v1" || work.forward_positions == 0
        || work.forward_positions > limits.native.context_tokens as u64 || !fits(work, prepared.max_model_work()) {
        return Err(HostedError::Limits("INT4 semantic actual model and original extraction reservation"));
    }
    limits.requirements_with_schedule(width, prepared.extraction_budget(), prepared.judge_budget(),
        prepared.semantic_limits(), prepared.judge_planning_limits(), prepared.source_bytes(),
        prepared.input_encoding(), prefill)
}
fn check_completion(run: &Int4SemanticExtractionRun, width: usize, extraction: Int4Work, ceiling: Int4Work,
    encoding: &UntrustedEncoding, initial_encoding_work: SafeBpeWork) -> Result<(), HostedError> {
    let final_encoding_work = run.input_encoding.as_ref().map(|report| report.work).unwrap_or_default();
    if run.input_encoding != Int4SemanticEncoding::from_work(encoding, final_encoding_work).map_err(semantic_error)?
        || final_encoding_work.checked_sub(initial_encoding_work).is_none() {
        return Err(semantic_error(Int4SemanticError::Accounting));
    }
    let reserved = extraction.checked_add(run.semantic_model_work).map_err(|_| semantic_error(Int4SemanticError::Accounting))?;
    let actual = run.extraction.model_work.checked_add(run.semantic_model_work)
        .map_err(|_| semantic_error(Int4SemanticError::Accounting))?;
    if run.schema_version != 1 || run.execution != INT4_SEMANTIC_EXECUTION || run.numerics_profile != STRICT_INT4_PROFILE
        || run.group_width != width || run.extraction.group_width != width || run.extraction_reserved_work != extraction
        || run.reserved_model_work != reserved || run.model_work != actual || !fits(run.extraction.model_work, extraction)
        || !fits(actual, reserved) || !fits(reserved, ceiling) || !run.semantic.same_model_correlated
        || run.semantic.calibration != "experimental_uncalibrated_diagnostic_only" {
        return Err(semantic_error(Int4SemanticError::Accounting));
    }
    Ok(())
}
fn fits(work: Int4Work, cap: Int4Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn semantic_error(error: Int4SemanticError) -> HostedError {
    HostedError::Int4(Int4HostError::SemanticExtraction(error))
}

#[cfg(test)]
mod tests;
