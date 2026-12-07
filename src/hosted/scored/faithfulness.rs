//! Complete-source INT8 faithfulness under one process-owned invocation.
//! All lossless chunks and every local evidence head are admitted together.
use super::*;
use crate::{
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{decode::DecodeStepControl, lmhead::NANBEIGE_VOCAB_SIZE,
        portable_int8::batch::MAX_BATCH_ROWS, simd::Int8Kernel,
        strict_int8::{Int8Work, StrictInt8Engine, STRICT_INT8_EXECUTION,
            scoring::cohort::required_task_workspace_bytes}},
    tasks::{ir::PlanContext,
        judge::{FaithfulnessPolicy, JudgeError, JudgeLimits, JudgePlanner, JudgeRequest,
            quantized::faithfulness_map::{Int8FaithfulnessMapError, Int8FaithfulnessMapLimits,
                Int8FaithfulnessMapRun, PreparedInt8FaithfulnessMap, MAX_FAITHFULNESS_MAP_HEADS,
                Int8FaithfulnessMapCohortBudget, Int8FaithfulnessMapCohortRun,
                INT8_FAITHFULNESS_MAP_COHORT_EXECUTION}}},
    tokenizer::{pinned_controls, untrusted::UntrustedEncoding},
};

const MIN_PREPARATION_BYTES: u64 = 128 * 1024 * 1024;
const BASE_IDENTITY_BYTES: u64 = 16_384;
const COHORT_WRAPPER_BYTES: u64 = 4096;

/// The source and unchanged claim share one input ceiling. All chunk plans
/// and evidence results remain owned through either serial execution or the
/// explicitly selected simultaneous chunk windows.
#[derive(Clone, Copy, Debug)]
pub struct Int8FaithfulnessMapHostConfig {
    pub native: NativeLimits,
    pub planning: JudgeLimits,
    pub mapping: Int8FaithfulnessMapLimits,
    pub preparation_reserve_bytes: u64,
}

/// Pure simultaneous ownership quote, not an observed or enforced RSS bound.
/// Loaded model memory and the host's cleanup reserve are separate charges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8FaithfulnessMapMemoryRequirement {
    pub native: Int8MemoryRequirement,
    /// RoPE, coordinator scratch and allocator reserve; excludes KV and
    /// separately admitted persistent worker storage.
    pub workspace_bytes: u64,
    /// Source, claim, compiler, every retained head and complete result frontier.
    pub input_bytes: u64,
    /// Complete output and serialization remain charged after native drain.
    pub output_reservation_bytes: u64,
    pub max_output_bytes: u64,
}

/// The complete quote includes every retained plan and result plus one
/// simultaneous native window. `memory.input_bytes` already includes the
/// additional task workspace; fixed CPU workers remain separately charged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8FaithfulnessMapCohortMemoryRequirement {
    pub memory: Int8FaithfulnessMapMemoryRequirement,
    /// Maximum simultaneous heads, including each chunk's evidence heads.
    pub max_heads: usize,
    pub task_workspace_bytes: u64,
    pub max_cohort_output_bytes: u64,
}
impl Int8FaithfulnessMapCohortMemoryRequirement {
    /// All chunks, evidence heads and native windows reuse one encoder owner.
    pub fn with_input_encoding(mut self, encoding: &UntrustedEncoding) -> Result<Self, HostedError> {
        self.memory = self.memory.with_input_encoding(encoding)?;
        Ok(self)
    }
}

impl Int8FaithfulnessMapHostConfig {
    /// Price the maximum 32 local heads for every declared source chunk before
    /// private input or model IO. The fixed E/C/U language cannot grow with
    /// generic scorer ceilings. Sequential heads share one physical KV row.
    pub fn requirements(self, task: TaskBudget)
        -> Result<Int8FaithfulnessMapMemoryRequirement, HostedError> {
        self.requirements_for_heads(task, MAX_FAITHFULNESS_MAP_HEADS)
    }

    fn requirements_for_heads(self, task: TaskBudget, max_heads: usize)
        -> Result<Int8FaithfulnessMapMemoryRequirement, HostedError> {
        self.native.run.validate()?;
        self.mapping.validate(task).map_err(map_error)?;
        let scoring = self.planning.per_head;
        if !(1..=MAX_FAITHFULNESS_MAP_HEADS).contains(&max_heads)
            || self.preparation_reserve_bytes < MIN_PREPARATION_BYTES
            || self.native.allocator_reserve_bytes == 0
            || self.mapping.chunks.context_tokens > self.native.context_tokens
            || self.planning.max_total_prompt_tokens == 0
            || self.planning.max_total_candidate_tokens == 0
            || self.planning.max_total_projected_logits == 0 || self.planning.max_output_bytes == 0
            || scoring.max_candidates == 0 || scoring.max_total_tokens == 0
            || scoring.max_nodes == 0 || scoring.max_depth == 0
            || scoring.max_candidate_id_bytes == 0 || scoring.max_projected_logits == 0 {
            return Err(map_error(Int8FaithfulnessMapError::Limits));
        }
        let native = requirements(self.native)?;
        if native.kv_bytes > task.max_kv_bytes {
            return Err(map_error(Int8FaithfulnessMapError::Admission));
        }
        let chunks = self.mapping.chunks.max_chunks as u64;
        let max_heads = max_heads as u64;
        let per_chunk_prompt = mul(u64::from(task.max_input_tokens), max_heads)?
            .min(self.planning.max_total_prompt_tokens as u64);
        let declared_tokens = mul(per_chunk_prompt, chunks)?;
        // The next full chunk can exist before its aggregate work check
        // refuses it, alongside all earlier accepted source/claim plans.
        let plan_tokens = declared_tokens.min(sum(&[
            self.mapping.max_model_work.forward_positions.min(declared_tokens), per_chunk_prompt,
        ])?);
        let heads = mul(max_heads, chunks)?;
        let plans = sum(&[
            mul(plan_tokens, 64)?, mul(heads, 16_384)?,
            mul(mul(8, 256)?, heads)?,
            mul(self.mapping.chunks.max_input_bytes as u64, 4)?,
        ])?;
        let per_chunk_result = task.max_output_bytes.min(self.planning.max_output_bytes);
        let retained = mul(sum(&[per_chunk_result, 4096])?, chunks)?
            .min(self.mapping.max_retained_result_bytes);
        // The next complete result, serialization and lifted aggregate
        // witnesses coexist with the retained frontier; no evidence is pruned.
        let results = mul(sum(&[retained, per_chunk_result, 4096])?, 8)?;
        let input_bytes = sum(&[
            self.preparation_reserve_bytes, BASE_IDENTITY_BYTES,
            mul(self.mapping.chunks.max_input_bytes as u64, 4)?, plans, results,
        ])?;
        let workspace_bytes = sum(&[native.rope_bytes, native.scratch_payload_bound,
            self.native.allocator_reserve_bytes])?;
        let max_output_bytes = self.mapping.max_result_bytes;
        let output_reservation_bytes = sum(&[mul(max_output_bytes, 8)?, 4096])?;
        sum(&[native.kv_bytes, workspace_bytes, input_bytes, output_reservation_bytes])?;
        Ok(Int8FaithfulnessMapMemoryRequirement { native, workspace_bytes, input_bytes,
            output_reservation_bytes, max_output_bytes })
    }

    /// Quote the largest admissible window under the maximum evidence policy.
    /// The exact prepared schedule still refuses any window above 64 heads.
    pub fn cohort_requirements(self, task: TaskBudget, cohort_chunks: usize)
        -> Result<Int8FaithfulnessMapCohortMemoryRequirement, HostedError> {
        self.cohort_requirements_with_max_heads(task, MAX_FAITHFULNESS_MAP_HEADS, cohort_chunks)
    }

    /// Bind `max_heads` to the fixed evidence policy before using this quote.
    /// Each complete chunk's simultaneous heads must fit its original task KV
    /// allowance. Across chunks, the process owns the whole ragged window.
    pub fn cohort_requirements_with_max_heads(self, task: TaskBudget, max_heads: usize,
        cohort_chunks: usize) -> Result<Int8FaithfulnessMapCohortMemoryRequirement, HostedError> {
        let mut memory = self.requirements_for_heads(task, max_heads)?;
        if cohort_chunks == 0 || cohort_chunks > self.mapping.chunks.max_chunks
            || cohort_chunks > MAX_BATCH_ROWS {
            return Err(map_error(Int8FaithfulnessMapError::Limits));
        }
        if mul(memory.native.kv_bytes, max_heads as u64)? > task.max_kv_bytes {
            return Err(map_error(Int8FaithfulnessMapError::Admission));
        }
        // This is a capacity bound, never permission to omit evidence or
        // silently shrink an overflowing requested chunk window.
        let heads = max_heads.checked_mul(cohort_chunks)
            .ok_or_else(|| map_error(Int8FaithfulnessMapError::Limits))?.min(MAX_BATCH_ROWS);
        let contexts = [self.native.context_tokens; MAX_BATCH_ROWS];
        memory.native = Int8MemoryRequirement::for_cohort(&contexts[..heads]).map_err(HostedError::Native)?;
        memory.workspace_bytes = sum(&[memory.native.rope_bytes, memory.native.scratch_payload_bound,
            self.native.allocator_reserve_bytes])?;
        let per_chunk_result = task.max_output_bytes.min(self.planning.max_output_bytes);
        let max_cohort_output_bytes = sum(&[mul(per_chunk_result, cohort_chunks as u64)?, COHORT_WRAPPER_BYTES])?;
        if max_cohort_output_bytes > 64 * 1024 * 1024 {
            return Err(map_error(Int8FaithfulnessMapError::Limits));
        }
        let task_workspace_bytes = required_task_workspace_bytes(
            self.mapping.max_model_work, heads, max_cohort_output_bytes)
            .map_err(|error| map_error(error.into()))?;
        let additional_results = mul(max_cohort_output_bytes.checked_sub(per_chunk_result)
            .ok_or_else(|| map_error(Int8FaithfulnessMapError::Limits))?, 8)?;
        memory.input_bytes = sum(&[memory.input_bytes, task_workspace_bytes, additional_results])?;
        memory.max_output_bytes = sum(&[self.mapping.max_result_bytes, COHORT_WRAPPER_BYTES])?;
        memory.output_reservation_bytes = sum(&[mul(memory.max_output_bytes, 8)?, 4096])?;
        sum(&[memory.native.kv_bytes, memory.workspace_bytes, memory.input_bytes, memory.output_reservation_bytes])?;
        Ok(Int8FaithfulnessMapCohortMemoryRequirement { memory, max_heads: heads,
            task_workspace_bytes, max_cohort_output_bytes })
    }

    /// Source probes, repeated claims and evidence heads share one transient
    /// encoder workspace and one cumulative tokenizer allowance.
    pub fn requirements_with_encoding(self, task: TaskBudget, encoding: &UntrustedEncoding)
        -> Result<Int8FaithfulnessMapMemoryRequirement, HostedError> {
        self.requirements(task)?.with_input_encoding(encoding)
    }
}
impl Int8FaithfulnessMapMemoryRequirement {
    pub fn with_input_encoding(mut self, encoding: &UntrustedEncoding) -> Result<Self, HostedError> {
        let workspace = match encoding {
            UntrustedEncoding::ByteFallback => 0,
            UntrustedEncoding::SafeBpeV1(limits) => limits.requirements()
                .map_err(|_| map_error(Int8FaithfulnessMapError::Limits))?.workspace_bytes,
        };
        self.input_bytes = sum(&[self.input_bytes, workspace])?;
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.input_bytes, self.output_reservation_bytes])?;
        Ok(self)
    }

    /// Add one reusable coordinator prompt workspace. It is not multiplied by
    /// source chunks or evidence heads; fixed worker storage is quoted and
    /// reserved separately by the persistent team dispatcher.
    pub fn with_prefill(mut self, prefill: Int8PrefillLimits) -> Result<Self, HostedError> {
        self.workspace_bytes = scoring_scratch(self.workspace_bytes, Some(prefill))?;
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.input_bytes, self.output_reservation_bytes])?;
        Ok(self)
    }
}

struct MapInput {
    request: JudgeRequest,
    identity: ExecutionIdentity,
    config: Int8FaithfulnessMapHostConfig,
    encoding: UntrustedEncoding,
}

/// The dispatcher owns these claims outside the borrowed numerical callback
/// until all scoped workers have physically joined, including error paths.
struct MapNativeClaims {
    kv: Option<Pending>, scratch: Option<Pending>,
    _kv: Option<CommittedMemory>, _scratch: Option<CommittedMemory>,
}
impl MapNativeClaims {
    fn commit(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take().ok_or(HostedError::Limits("INT8 faithfulness map KV consumed"))?.commit()?);
        self._scratch = Some(self.scratch.take().ok_or(HostedError::Limits("INT8 faithfulness map scratch consumed"))?.commit()?);
        Ok(())
    }
}
struct MapTeamAdmission {
    input: Charged<MapInput>,
    native: MapNativeClaims,
    output: Option<Pending>,
    _lease: EngineLease,
}
impl MapTeamAdmission {
    fn finish<T>(&mut self, result: T, compute: Int8ComputeReceipt)
        -> Result<HostedInt8TeamResult<T>, HostedError> {
        let pending = self.output.take().ok_or(HostedError::Limits("INT8 faithfulness map output consumed"))?;
        match pending.commit() {
            Ok(memory) => Ok(HostedInt8TeamResult::from_guarded(GuardedOutput::new(result, memory), compute)),
            Err(error) => { drop(result); Err(error) }
        }
    }
}

impl NlpEngine {
    /// Judge the exact claim against every lossless source chunk, preserving
    /// all original-source evidence and explicit coverage/conflict abstention.
    /// Independent chunk judgments do not imply inference across contexts.
    /// No failed or cancelled chunk can publish a successful document prefix.
    pub fn map_int8_faithfulness(&self, model: &ResidentInt8, request: JudgeRequest,
        base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8FaithfulnessMapRun>, HostedError> {
        self.map_int8_faithfulness_with_encoding(model, request, base_identity, config,
            UntrustedEncoding::ByteFallback, cancellation)
    }

    /// Bind one explicit byte-preserving policy to every claim, source probe
    /// and evidence head. The base identity must already name the resident
    /// model and exact judge tokenizer/template; mismatches are never repaired.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_with_encoding(&self, model: &ResidentInt8, request: JudgeRequest,
        base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8FaithfulnessMapRun>, HostedError> {
        self.map_int8_faithfulness_scheduled(model, request, base_identity, config, encoding, None, cancellation)
    }

    /// Bound prompt staging while visiting every source chunk and every local
    /// evidence head under the original document budget and completion seal.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_layer_major_with_encoding(&self, model: &ResidentInt8,
        request: JudgeRequest, base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8FaithfulnessMapRun>, HostedError> {
        self.map_int8_faithfulness_scheduled(model, request, base_identity, config, encoding, Some(prefill), cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn map_int8_faithfulness_scheduled(&self, model: &ResidentInt8, request: JudgeRequest,
        base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8FaithfulnessMapRun>, HostedError> {
        dispatch::preflight(self, config.native.run)?;
        self.check_resident_domain(model)?;
        validate_base_identity(&base_identity)?;
        check_model_identity(model.artifact_identity(), &base_identity)?;
        let task = validate_request(&request, config)?;
        let required = scheduled_requirements(config, task, &encoding, prefill, None)?;
        let bytes = owned_input_bytes(&request, &base_identity, config, required)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
            || Ok(MapInput { request, identity: base_identity, config, encoding }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
        let model = model.clone();
        dispatch::run(self, config.native.run, cancellation, move |control| {
            // The whole owner and its charge survive queued work, preparation,
            // execution, cancellation and result verification in this closure.
            let input = input;
            let (prepared, admitted) = prepare_map(&input.value, model.artifact_identity(), control)?;
            let mut engine = allocate_native(kv, scratch, || model.inner.loaded.value
                .engine(config.native.context_tokens, memory_budget(required.native)).map_err(HostedError::Model))?;
            let result = allocate(output, || execute_prepared(&prepared, &admitted,
                &mut engine.value, required.native.kv_bytes, prefill, control))?;
            drop(engine); drop(admitted); drop(prepared); drop(input); drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }

    /// Reuse one fixed projection team across the unchanged claim, every
    /// source chunk and every evidence head. Width includes the coordinator.
    /// Numerical scheduling does not enter the semantic identity or seal.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_with_threads(&self, model: &ResidentInt8, request: JudgeRequest,
        base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8FaithfulnessMapRun>, HostedError> {
        self.map_int8_faithfulness_team(model, request, base_identity, config, encoding,
            kernel, compute_threads, None, cancellation)
    }

    /// Compose bounded prompt morsels and persistent workers for a complete
    /// source. Coordinator scratch and child storage are admitted together,
    /// then retained with the input and output through physical worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_layer_major_with_threads(&self, model: &ResidentInt8,
        request: JudgeRequest, base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, kernel: Int8Kernel, compute_threads: usize,
        prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8FaithfulnessMapRun>, HostedError> {
        self.map_int8_faithfulness_team(model, request, base_identity, config, encoding,
            kernel, compute_threads, Some(prefill), cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn map_int8_faithfulness_team(&self, model: &ResidentInt8, request: JudgeRequest,
        base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, kernel: Int8Kernel, compute_threads: usize,
        prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8FaithfulnessMapRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.native.run, compute_threads)?;
        self.check_resident_domain(model)?;
        validate_base_identity(&base_identity)?;
        check_model_identity(model.artifact_identity(), &base_identity)?;
        let task = validate_request(&request, config)?;
        let required = scheduled_requirements(config, task, &encoding, prefill, Some(compute_threads))?;
        let bytes = owned_input_bytes(&request, &base_identity, config, required)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
            || Ok(MapInput { request, identity: base_identity, config, encoding }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
        let admission = MapTeamAdmission { input, native: MapNativeClaims {
            kv: Some(kv), scratch: Some(scratch), _kv: None, _scratch: None },
            output: Some(output), _lease: lease };
        let max_batch_rows = prefill.map_or(1, |limits| limits.max_batch_rows);
        dispatch::run_int8_prefill_team(self, config.native.run, cancellation, model.clone(),
            compute_threads, kernel, max_batch_rows, admission, move |model, admission, control, team| {
                let (prepared, admitted) = prepare_map(&admission.input.value, model.artifact_identity(), control)?;
                let mut engine = model.engine(config.native.context_tokens, memory_budget(required.native))
                    .map_err(HostedError::Model)?.with_kernel(kernel)
                    .with_projection_executor(team).map_err(HostedError::Native)?;
                admission.native.commit()?;
                let result = execute_prepared(&prepared, &admitted, &mut engine,
                    required.native.kv_bytes, prefill, control)?;
                drop(engine); drop(admitted); drop(prepared);
                let compute = team.stats().into();
                admission.finish(result, compute)
            })
    }
    /// Share native projections across complete source chunks and all their
    /// evidence heads. Every future ragged window is checked before any
    /// forward; a requested window cannot silently shrink or serialize.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_cohorts(&self, model: &ResidentInt8, request: JudgeRequest,
        base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        cohort_chunks: usize, kernel: Int8Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8FaithfulnessMapCohortRun>, HostedError> {
        self.map_int8_faithfulness_cohorts_with_encoding(model, request, base_identity, config,
            UntrustedEncoding::ByteFallback, cohort_chunks, kernel, cancellation)
    }

    /// Cohorts keep the exact original claim, complete source coverage and
    /// full-vocabulary score spaces. The selected encoder and whole-document
    /// work allowance are shared by every window without renewal.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_cohorts_with_encoding(&self, model: &ResidentInt8,
        request: JudgeRequest, base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, cohort_chunks: usize, kernel: Int8Kernel,
        cancellation: CancellationToken)
        -> Result<HostedOutput<Int8FaithfulnessMapCohortRun>, HostedError> {
        dispatch::preflight(self, config.native.run)?;
        self.check_resident_domain(model)?;
        validate_base_identity(&base_identity)?;
        check_model_identity(model.artifact_identity(), &base_identity)?;
        let required = request_cohort_requirements(&request, config, &encoding, cohort_chunks, None)?;
        let memory = required.memory;
        let bytes = owned_input_bytes(&request, &base_identity, config, memory)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
            || Ok(MapInput { request, identity: base_identity, config, encoding }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, memory.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, memory.output_reservation_bytes)?;
        let model = model.clone();
        dispatch::run(self, config.native.run, cancellation, move |control| {
            let input = input;
            let (prepared, admitted) = prepare_map(&input.value, model.artifact_identity(), control)?;
            prepared.validate_cohort_chunks(cohort_chunks).map_err(map_error)?;
            // The peak claims survive each exact-sized native window and the
            // final complete-document evidence reduction and verification.
            let kv = kv.commit()?;
            let scratch = scratch.commit()?;
            let result = allocate(output, || {
                let result = prepared.execute_cohorts_with_control(&admitted, &model.inner.loaded.value,
                    kernel, cohort_chunks, cohort_budget(&prepared, required), control).map_err(map_error)?;
                verify_cohort_completion(&prepared, &result, cohort_chunks, control)?;
                Ok(result)
            })?;
            drop(admitted); drop(prepared); drop(input); drop(scratch); drop(kv); drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }

    /// Keep one fixed projection team for all chunk windows. Worker activation
    /// storage prices every possible simultaneous evidence head, independently
    /// of the number of coordinator/child compute threads. These cohorts use
    /// one position per head per grouped step, not packed prompt prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_faithfulness_cohorts_with_threads(&self, model: &ResidentInt8,
        request: JudgeRequest, base_identity: ExecutionIdentity, config: Int8FaithfulnessMapHostConfig,
        encoding: UntrustedEncoding, cohort_chunks: usize, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8FaithfulnessMapCohortRun>, HostedError> {
        dispatch::preflight_int8_team(self, config.native.run, compute_threads)?;
        self.check_resident_domain(model)?;
        validate_base_identity(&base_identity)?;
        check_model_identity(model.artifact_identity(), &base_identity)?;
        let required = request_cohort_requirements(&request, config, &encoding, cohort_chunks, Some(compute_threads))?;
        let memory = required.memory;
        let bytes = owned_input_bytes(&request, &base_identity, config, memory)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, bytes)?,
            || Ok(MapInput { request, identity: base_identity, config, encoding }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, memory.native.kv_bytes)?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, memory.workspace_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, memory.output_reservation_bytes)?;
        let admission = MapTeamAdmission { input, native: MapNativeClaims {
            kv: Some(kv), scratch: Some(scratch), _kv: None, _scratch: None },
            output: Some(output), _lease: lease };
        dispatch::run_int8_prefill_team(self, config.native.run, cancellation, model.clone(),
            compute_threads, kernel, required.max_heads, admission, move |model, admission, control, team| {
                let (prepared, admitted) = prepare_map(&admission.input.value, model.artifact_identity(), control)?;
                prepared.validate_cohort_chunks(cohort_chunks).map_err(map_error)?;
                admission.native.commit()?;
                let result = prepared.execute_cohorts_with_executor_control(&admitted, model, kernel,
                    cohort_chunks, cohort_budget(&prepared, required), team, control).map_err(map_error)?;
                verify_cohort_completion(&prepared, &result, cohort_chunks, control)?;
                drop(admitted); drop(prepared);
                let compute = team.stats().into();
                admission.finish(result, compute)
            })
    }
}

fn request_cohort_requirements(request: &JudgeRequest, config: Int8FaithfulnessMapHostConfig,
    encoding: &UntrustedEncoding, cohort_chunks: usize, width: Option<usize>)
    -> Result<Int8FaithfulnessMapCohortMemoryRequirement, HostedError> {
    let task = validate_request(request, config)?;
    let JudgeRequest::Faithfulness { policy, .. } = request else {
        return Err(map_error(Int8FaithfulnessMapError::Limits));
    };
    scheduled_cohort_requirements(config, task, policy_head_limit(*policy), encoding, cohort_chunks, width)
}

fn scheduled_cohort_requirements(config: Int8FaithfulnessMapHostConfig, task: TaskBudget,
    max_heads: usize, encoding: &UntrustedEncoding, cohort_chunks: usize, width: Option<usize>)
    -> Result<Int8FaithfulnessMapCohortMemoryRequirement, HostedError> {
    let required = config.cohort_requirements_with_max_heads(task, max_heads, cohort_chunks)?
        .with_input_encoding(encoding)?;
    if let Some(width) = width {
        let workers = dispatch::int8_prefill_team_workspace_bytes(width, required.max_heads)?;
        let memory = required.memory;
        sum(&[memory.native.kv_bytes, memory.workspace_bytes, memory.input_bytes,
            memory.output_reservation_bytes, workers])?;
    }
    Ok(required)
}

fn cohort_budget(prepared: &PreparedInt8FaithfulnessMap<'_>, required: Int8FaithfulnessMapCohortMemoryRequirement)
    -> Int8FaithfulnessMapCohortBudget {
    Int8FaithfulnessMapCohortBudget { native: Int8RunBudget::exact(prepared.planned_work()),
        memory: memory_budget(required.memory.native), max_task_workspace_bytes: required.task_workspace_bytes,
        max_output_bytes: required.max_cohort_output_bytes }
}

fn verify_cohort_completion(prepared: &PreparedInt8FaithfulnessMap<'_>, result: &Int8FaithfulnessMapCohortRun,
    cohort_chunks: usize, control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    let vocabulary = NANBEIGE_VOCAB_SIZE as u64;
    if cohort_chunks == 0 || result.schema_version != 1
        || result.execution != INT8_FAITHFULNESS_MAP_COHORT_EXECUTION
        || result.chunk_cohorts != prepared.chunk_count().div_ceil(cohort_chunks)
        || result.group_steps == 0 || result.group_steps > result.output.model_work.forward_positions
        || result.output.model_work.projected_logits % vocabulary != 0
        || result.projection_groups == 0
        || result.projection_groups > result.output.model_work.projected_logits / vocabulary {
        return Err(map_error(Int8FaithfulnessMapError::Admission));
    }
    prepared.preflight_metadata().verify_completed_cohorts_with_control(result, cohort_chunks, control).map_err(map_error)?;
    checkpoint(control)?;
    Ok(())
}

fn scheduled_requirements(config: Int8FaithfulnessMapHostConfig, task: TaskBudget,
    encoding: &UntrustedEncoding, prefill: Option<Int8PrefillLimits>, width: Option<usize>)
    -> Result<Int8FaithfulnessMapMemoryRequirement, HostedError> {
    let mut required = config.requirements_with_encoding(task, encoding)?;
    if let Some(prefill) = prefill { required = required.with_prefill(prefill)?; }
    if let Some(width) = width {
        let workers = dispatch::int8_prefill_team_workspace_bytes(width,
            prefill.map_or(1, |limits| limits.max_batch_rows))?;
        sum(&[required.native.kv_bytes, required.workspace_bytes, required.input_bytes,
            required.output_reservation_bytes, workers])?;
    }
    Ok(required)
}

fn prepare_map<'a>(input: &'a MapInput, model: &ArtifactIdentity, control: &mut impl DecodeStepControl)
    -> Result<(PreparedInt8FaithfulnessMap<'a>, Vec<ExecutionIdentity>), HostedError> {
    checkpoint(control)?;
    let registry = pinned_controls::pinned()
        .map_err(|_| planning_error(JudgeError::Contract("pinned judge control registry")))?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id)
        .ok_or_else(|| planning_error(JudgeError::Contract("pinned judge EOS")))?;
    let planner = JudgePlanner::pinned(controls, eos)
        .and_then(|planner| planner.with_document_encoding(input.encoding.clone()))
        .map_err(planning_error)?;
    let (prepared, admitted) = prepare(&planner, input, control)?;
    for identity in &admitted {
        checkpoint(control)?;
        check_model_identity(model, identity)?;
    }
    Ok((prepared, admitted))
}

fn execute_prepared(prepared: &PreparedInt8FaithfulnessMap<'_>, admitted: &[ExecutionIdentity],
    engine: &mut StrictInt8Engine<'_>, kv_bytes: u64, prefill: Option<Int8PrefillLimits>,
    control: &mut impl DecodeStepControl) -> Result<Int8FaithfulnessMapRun, HostedError> {
    let expected = prepared.preflight_metadata();
    let budget = Int8ScoringBudget { native: Int8RunBudget::exact(prepared.planned_work()), max_kv_bytes: kv_bytes };
    let result = match prefill {
        Some(prefill) => prepared.execute_layer_major_with_control(admitted, engine, budget, prefill, control),
        None => prepared.execute_with_control(admitted, engine, budget, control),
    }.map_err(map_error)?;
    expected.verify_completed_with_control(&result, control).map_err(map_error)?;
    if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) {
        return Err(map_error(Int8FaithfulnessMapError::Admission));
    }
    checkpoint(control)?;
    Ok(result)
}

fn validate_request(request: &JudgeRequest, config: Int8FaithfulnessMapHostConfig)
    -> Result<TaskBudget, HostedError> {
    let JudgeRequest::Faithfulness { source, claim, policy, budget } = request else {
        return Err(map_error(Int8FaithfulnessMapError::Limits));
    };
    if source.is_empty() || claim.is_empty() { return Err(map_error(Int8FaithfulnessMapError::EmptySource)); }
    if source.len().checked_add(claim.len()).is_none_or(|bytes| bytes > config.mapping.chunks.max_input_bytes) {
        return Err(map_error(Int8FaithfulnessMapError::Limits));
    }
    policy.validate().map_err(planning_error)?;
    budget.validate().map_err(|_| map_error(Int8FaithfulnessMapError::Limits))?;
    // The entire source need not fit one evidence partition. Its lossless
    // chunks each receive a complete local partition during sealed planning.
    Ok(*budget)
}

fn validate_base_identity(identity: &ExecutionIdentity) -> Result<(), HostedError> {
    identity.validate().map_err(|_| HostedError::ModelIdentity)?;
    if identity.task_spec != "judge-v1"
        || identity.numerics_profile != (NumericsProfile::StrictQuantized { version: 1 })
        || identity.backend_semantic_version != STRICT_INT8_EXECUTION
        || identity.kv_dtype != "bf16" || identity.thinking_mode != ThinkingMode::Disabled
        || identity.tool_mode != ToolMode::None
        || identity_strings(identity).iter().any(|value| value.len() > 256) {
        return Err(HostedError::ModelIdentity);
    }
    Ok(())
}
fn check_planner_binding(planner: &JudgePlanner, identity: &ExecutionIdentity,
    encoding: &UntrustedEncoding) -> Result<(), HostedError> {
    validate_base_identity(identity)?;
    if planner.document_encoding() != encoding
        || identity.template_digest != *planner.template_digest()
        || identity.tokenizer_digest != planner.tokenizer_digest() {
        return Err(HostedError::ModelIdentity);
    }
    Ok(())
}

fn prepare<'a>(planner: &JudgePlanner, input: &'a MapInput, control: &mut impl DecodeStepControl)
    -> Result<(PreparedInt8FaithfulnessMap<'a>, Vec<ExecutionIdentity>), HostedError> {
    let config = input.config;
    let task = validate_request(&input.request, config)?;
    check_planner_binding(planner, &input.identity, &input.encoding)?;
    let context = PlanContext::new(&input.identity, task).map_err(|_| HostedError::ModelIdentity)?;
    let prepared = planner.plan_int8_faithfulness_document_with_control(&input.request, &context,
        config.planning, config.mapping, control).map_err(map_error)?;
    let JudgeRequest::Faithfulness { policy, .. } = &input.request else {
        return Err(map_error(Int8FaithfulnessMapError::Admission));
    };
    let max_heads = policy_head_limit(*policy);
    if prepared.chunk_count() == 0 || prepared.chunk_count() > config.mapping.chunks.max_chunks
        || prepared.head_count() < prepared.chunk_count()
        || prepared.head_count() > prepared.chunk_count().checked_mul(max_heads)
            .ok_or_else(|| map_error(Int8FaithfulnessMapError::Limits))?
        || !(1..=max_heads).contains(&prepared.max_head_count())
        || prepared.task_budget() != task || prepared.required_context() > config.native.context_tokens
        || prepared.max_result_bytes() != config.mapping.max_result_bytes {
        return Err(map_error(Int8FaithfulnessMapError::Admission));
    }
    check_work(prepared.planned_work(), config.mapping.max_model_work)?;
    let admitted = prepared.identities().map_err(map_error)?;
    if admitted.len() != prepared.chunk_count() {
        return Err(map_error(Int8FaithfulnessMapError::Admission));
    }
    for identity in &admitted {
        checkpoint(control)?;
        validate_base_identity(identity)?;
        if identity.tokenizer_digest != input.identity.tokenizer_digest
            || identity.template_digest != input.identity.template_digest
            || identity.source_revision != input.identity.source_revision
            || identity.logical_model_digest != input.identity.logical_model_digest
            || identity.quant_recipe != input.identity.quant_recipe
            || identity.artifact_format != input.identity.artifact_format
            || identity.packing_set_digest != input.identity.packing_set_digest {
            return Err(HostedError::ModelIdentity);
        }
    }
    checkpoint(control)?;
    Ok((prepared, admitted))
}
fn policy_head_limit(policy: FaithfulnessPolicy) -> usize {
    if policy.max_evidence_windows == 1 { 1 } else { policy.max_evidence_windows as usize + 1 }
}
fn check_work(work: Int8Work, cap: Int8Work) -> Result<(), HostedError> {
    if work.forward_positions > cap.forward_positions || work.projected_logits > cap.projected_logits
        || work.attention_pairs > cap.attention_pairs || !work.projections.fits(cap.projections) {
        return Err(map_error(Int8FaithfulnessMapError::Work));
    }
    Ok(())
}
fn owned_input_bytes(request: &JudgeRequest, identity: &ExecutionIdentity,
    config: Int8FaithfulnessMapHostConfig, required: Int8FaithfulnessMapMemoryRequirement) -> Result<u64, HostedError> {
    let JudgeRequest::Faithfulness { source, claim, .. } = request else {
        return Err(map_error(Int8FaithfulnessMapError::Limits));
    };
    // Moved caller capacities can exceed logical ceilings. Keep and price
    // their actual owners without copying or shrinking private source/claim.
    let capacity = sum(&[source.capacity() as u64, claim.capacity() as u64])?;
    let identity_bytes = identity_strings(identity).iter().try_fold(std::mem::size_of::<ExecutionIdentity>() as u64,
        |total, value| sum(&[total, value.capacity() as u64]))?;
    sum(&[required.input_bytes, capacity.saturating_sub(config.mapping.chunks.max_input_bytes as u64),
        identity_bytes.saturating_sub(BASE_IDENTITY_BYTES)])
}
fn identity_strings(identity: &ExecutionIdentity) -> [&String; 8] {
    [&identity.source_revision, &identity.artifact_format, &identity.quant_recipe,
        &identity.task_spec, &identity.grammar_compiler_version, &identity.kv_dtype,
        &identity.sampler_version, &identity.backend_semantic_version]
}
fn mul(a: u64, b: u64) -> Result<u64, HostedError> {
    a.checked_mul(b).ok_or_else(|| map_error(Int8FaithfulnessMapError::Limits))
}
fn map_error(error: Int8FaithfulnessMapError) -> HostedError { HostedError::FaithfulnessMap(error) }
fn planning_error(error: JudgeError) -> HostedError { map_error(error.into()) }
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(planning_error(JudgeError::Cancelled(cause))),
        None => Ok(()),
    }
}

#[cfg(test)] mod tests;
