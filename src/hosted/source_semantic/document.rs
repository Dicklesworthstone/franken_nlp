//! Complete-document cited summary generation and complete-source bullet review.
//! The genuine preparation owns its original source, exact generation frontier,
//! immutable factories and tokenizer operation. One admission retains that owner
//! through physical worker completion; only the combined result is published.
use super::*;
use crate::{
    batch::{BatchLimits, BatchWork, source::quantized::summary::{
        Int8SummaryDocumentBatchConfig,
        memory::{Int8SummaryDocumentMemoryLimits, Int8SummaryDocumentMemoryRequirement},
        semantic::{PreparedInt8SemanticSummaryDocument, Int8SemanticSummaryDocumentRun,
            Int8SemanticSummaryDocumentError}}},
    native_engine::constrained_int8,
    tasks::{summarize::SUMMARIZE_TASK_VERSION,
        judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits,
        source_planning::quantized::semantic::Int8SourceSemanticOptions},
    tokenizer::untrusted::SafeBpeWorkLimits,
};

const MIN_PREPARATION_BYTES: u64 = 128 * 1024 * 1024;
const IDENTITY_BYTES: u64 = 16_384;

/// The same native context serves every generation pass and complete-source
/// review head. Review and compiler declarations are checked against the actual
/// sealed preparation, not merely against its resulting allocation size.
#[derive(Clone, Copy, Debug)]
pub struct Int8SemanticSummaryDocumentHostLimits {
    pub native: NativeLimits,
    pub judge_planning: JudgeLimits,
    pub review: Int8FaithfulnessMapLimits,
    pub preparation_reserve_bytes: u64,
    pub reduction_reserve_bytes: u64,
}

/// Simultaneous modeled payload. Resident weights, caller preparation and the
/// dispatch cleanup reserve are separate; this is not an observed RSS bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SemanticSummaryDocumentRequirements {
    pub native: Int8MemoryRequirement,
    /// One reusable coordinator cache workspace, including optional prompt rows.
    pub workspace_bytes: u64,
    /// Original source, every generation frontier, final claims and all reviews.
    pub preparation_bytes: u64,
    /// The unchanged generated result and all reviews through final publication.
    pub output_reservation_bytes: u64,
    /// Independently reserved by the joined numerical-team dispatcher.
    pub team_workspace_bytes: u64,
}
impl Int8SemanticSummaryDocumentRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.preparation_bytes,
            self.output_reservation_bytes, self.team_workspace_bytes])
    }
}

/// Pure admission before original-source or model IO. The complete generation
/// frontier is reused without transport charges; every final bullet then owns
/// all lossless source chunks and evidence heads before the first review forward.
#[allow(clippy::too_many_arguments)]
pub fn int8_semantic_summary_document_requirements(config: Int8SummaryDocumentBatchConfig,
    options: &Int8SourceSemanticOptions, encoding: &UntrustedEncoding,
    total: Option<SafeBpeWorkLimits>, limits: Int8SemanticSummaryDocumentHostLimits,
    prefill: Option<Int8PrefillLimits>, compute_threads: Option<usize>)
    -> Result<Int8SemanticSummaryDocumentRequirements, HostedError> {
    validate_limits(config, options, limits)?;
    let encoder = encoding_workspace(encoding, total)?;
    let prompt = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(HostedError::Native)?.unwrap_or(0);
    let (generation, generation_input) = generation_requirements(config, limits)?;
    let programs = generation_program_bytes(config)?;
    let review = review_host(limits).requirements(options.judge_budget)?;
    if generation.native != review.native || generation.workspace_bytes != review.workspace_bytes {
        return Err(HostedError::Limits("INT8 semantic summary shared native geometry"));
    }
    let variable_review = review.input_bytes.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 semantic summary compiler arithmetic"))?;
    let reviews = product(options.limits.max_statements as u64,
        sum(&[variable_review, review.output_reservation_bytes])?)?;
    let claims = sum(&[product(options.limits.max_total_claim_bytes as u64, 4)?,
        product(options.limits.max_statements as u64, 4096)?,
        product(config.max_result_bytes(), 4)?,
        2 * std::mem::size_of::<Int8SourceSemanticOptions>() as u64])?;
    let required = Int8SemanticSummaryDocumentRequirements {
        native: generation.native,
        workspace_bytes: sum(&[generation.workspace_bytes, prompt])?,
        preparation_bytes: sum(&[limits.preparation_reserve_bytes, generation_input, programs,
            generation.document_workspace_bytes, generation.output_reservation_bytes,
            encoder, 3 * IDENTITY_BYTES, reviews, claims, 1])?,
        output_reservation_bytes: sum(&[product(options.limits.max_output_bytes, 8)?,
            product(generation.max_output_tokens, 8)?, 4096])?,
        team_workspace_bytes: compute_threads.map(|width|
            dispatch::int8_prefill_team_workspace_bytes(width, prefill.map_or(1, |p| p.max_batch_rows)))
            .transpose()?.unwrap_or(0),
    };
    required.total_bytes()?;
    Ok(required)
}

/// Use the already shared complete-summary memory model for exact, flat and
/// hierarchical modes. Its transport component is computed from the identical
/// declaration and removed, leaving only actual original-document owners.
fn generation_requirements(config: Int8SummaryDocumentBatchConfig,
    limits: Int8SemanticSummaryDocumentHostLimits)
    -> Result<(Int8SummaryDocumentMemoryRequirement, u64), HostedError> {
    let source = config.mapping.chunks.max_input_bytes;
    let output = usize::try_from(config.max_result_bytes()).ok()
        .and_then(|n| n.checked_add(4096))
        .ok_or(HostedError::Limits("INT8 semantic summary generation envelope"))?;
    let transport = BatchLimits { max_line_bytes: source, max_document_bytes: source,
        max_id_bytes: 1, max_epoch_ids: 1, max_epoch_id_bytes: 1, max_json_depth: 1,
        max_input_bytes: source as u64, max_requests: 1,
        max_output_line_bytes: output, max_output_bytes: product(output as u64, 2)?,
        max_work: BatchWork { forward_positions: config.max_model_work.forward_positions,
            projected_logits: config.max_model_work.projected_logits } };
    // A nonzero transport reserve is required by the shared model. It is
    // subtracted with every other transport byte and is never an execution cap.
    let io = 1;
    let generation = Int8SummaryDocumentMemoryLimits {
        context_tokens: limits.native.context_tokens,
        allocator_reserve_bytes: limits.native.allocator_reserve_bytes,
        preparation_reserve_bytes: limits.preparation_reserve_bytes,
        io_reserve_bytes: io, reduction_reserve_bytes: limits.reduction_reserve_bytes,
    }.requirements(config, transport).map_err(HostedError::SourceMap)?;
    let transport_bytes = corpus::CorpusLimits { native: limits.native, transport,
        preparation_reserve_bytes: limits.preparation_reserve_bytes, io_reserve_bytes: io }
        .reservation_bytes()?;
    let generation_input = generation.input_bytes.checked_sub(transport_bytes)
        .ok_or(HostedError::Limits("INT8 semantic summary transport arithmetic"))?;
    Ok((generation, generation_input))
}
fn generation_program_bytes(config: Int8SummaryDocumentBatchConfig) -> Result<u64, HostedError> {
    // Discovery retains every compiled chunk until native map completion.
    // Continuations are sequential; one extra dynamic program may coexist
    // with the complete discovery frontier and all retained native results.
    let programs = (config.mapping.chunks.max_chunks as u64)
        .checked_add(u64::from(config.synthesis.is_some()))
        .ok_or(HostedError::Limits("INT8 semantic summary program count"))?;
    let compiler = config.planning.compiler;
    let program = sum(&[product(compiler.max_schema_bytes as u64, 16)?,
        product(compiler.max_states as u64, 256)?, product(compiler.max_transitions as u64, 64)?,
        compiler.max_mask_bytes as u64, config.planning.source.index.max_index_bytes as u64,
        product(u64::from(config.budget.max_input_tokens), 64)?, 65_536])?;
    product(programs, program)
}
fn encoding_workspace(policy: &UntrustedEncoding, total: Option<SafeBpeWorkLimits>)
    -> Result<u64, HostedError> {
    policy.validate().map_err(|_| HostedError::Limits("INT8 semantic summary encoding policy"))?;
    match (policy, total) {
        (UntrustedEncoding::ByteFallback, None) => Ok(0),
        (UntrustedEncoding::SafeBpeV1(call), Some(total)) => {
            total.validate().map_err(|_| HostedError::Limits("INT8 semantic summary encoding operation"))?;
            sum(&[call.requirements().map_err(|_| HostedError::Limits(
                "INT8 semantic summary encoder workspace"))?.workspace_bytes, 1024])
        }
        _ => Err(HostedError::Limits("INT8 semantic summary encoding scope")),
    }
}
fn review_host(limits: Int8SemanticSummaryDocumentHostLimits) -> Int8FaithfulnessMapHostConfig {
    Int8FaithfulnessMapHostConfig { native: limits.native, planning: limits.judge_planning,
        mapping: limits.review, preparation_reserve_bytes: limits.preparation_reserve_bytes }
}
fn validate_limits(config: Int8SummaryDocumentBatchConfig, options: &Int8SourceSemanticOptions,
    limits: Int8SemanticSummaryDocumentHostLimits) -> Result<(), HostedError> {
    limits.native.run.validate()?;
    config.validate().map_err(HostedError::BatchSetup)?;
    options.validate().map_err(HostedError::SourceSemantic)?;
    limits.review.validate(options.judge_budget).map_err(HostedError::FaithfulnessMap)?;
    let source = config.mapping.chunks.max_input_bytes;
    let final_bullets = if config.synthesis.is_some() { config.synthesis_options.max_bullets }
        else { config.aggregation.max_bullets };
    if limits.preparation_reserve_bytes < MIN_PREPARATION_BYTES || limits.reduction_reserve_bytes == 0
        || limits.native.allocator_reserve_bytes == 0
        || config.planning.max_context_tokens != limits.native.context_tokens
        || config.mapping.chunks.context_tokens != limits.native.context_tokens
        || limits.review.chunks.context_tokens != limits.native.context_tokens
        || options.judge_budget.max_kv_bytes != config.budget.max_kv_bytes
        || source == 0 || source > options.limits.max_source_bytes
        || final_bullets > options.limits.max_statements
        || config.max_result_bytes() > options.limits.max_output_bytes
        || limits.review.max_result_bytes > options.limits.max_output_bytes
        || !fits(config.mapping.max_model_work, options.max_model_work)
        || limits.judge_planning.per_head.max_candidates < 3
        || source.checked_add(options.limits.max_claim_bytes)
            .is_none_or(|bytes| bytes > limits.review.chunks.max_input_bytes) {
        return Err(HostedError::Limits("INT8 semantic summary complete generation and review declarations"));
    }
    Ok(())
}

struct Input {
    prepared: PreparedInt8SemanticSummaryDocument,
    vocabulary: Arc<ExtractionVocabulary>,
}
/// Declared before native callback execution and retained by the physical
/// dispatcher. Failure, cancellation and panic cannot release the original
/// source/factories or their claims before the numerical workers have joined.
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
    fn finish(&mut self, run: Int8SemanticSummaryDocumentRun)
        -> Result<HostedOutput<Int8SemanticSummaryDocumentRun>, HostedError> {
        match self.output.take().ok_or(HostedError::CompletionMissing)?.commit() {
            Ok(memory) => Ok(GuardedOutput::new(run, memory)),
            Err(error) => { drop(run); Err(error) }
        }
    }
}
fn admit(host: &NlpEngine, prepared: PreparedInt8SemanticSummaryDocument,
    vocabulary: Arc<ExtractionVocabulary>, required: Int8SemanticSummaryDocumentRequirements)
    -> Result<Admission, HostedError> {
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.preparation_bytes)?,
        || Ok(Input { prepared, vocabulary }))?;
    let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
    Ok(Admission { input, kv: Some(kv), scratch: Some(scratch), output: Some(output),
        _kv: None, _scratch: None, _lease: lease })
}

impl NlpEngine {
    /// Generate a complete cited document summary and review every final bullet
    /// against the unchanged original source. Failed review yields no partial
    /// combined result; diagnostics never repair or certify the summary.
    pub fn execute_int8_semantic_summary_document(&self, model: &ResidentInt8,
        prepared: PreparedInt8SemanticSummaryDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SemanticSummaryDocumentHostLimits, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SemanticSummaryDocumentRun>, HostedError> {
        self.execute_int8_semantic_summary_document_scheduled(model, prepared, vocabulary, limits, None, cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_semantic_summary_document_layer_major(&self, model: &ResidentInt8,
        prepared: PreparedInt8SemanticSummaryDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SemanticSummaryDocumentHostLimits, prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SemanticSummaryDocumentRun>, HostedError> {
        self.execute_int8_semantic_summary_document_scheduled(model, prepared, vocabulary, limits, Some(prefill), cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_int8_semantic_summary_document_scheduled(&self, model: &ResidentInt8,
        prepared: PreparedInt8SemanticSummaryDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SemanticSummaryDocumentHostLimits, prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SemanticSummaryDocumentRun>, HostedError> {
        dispatch::preflight(self, limits.native.run)?;
        let required = checked_requirements(self, model, &prepared, limits, prefill, None)?;
        let admission = admit(self, prepared, vocabulary, required)?;
        let model = model.clone();
        dispatch::run(self, limits.native.run, cancellation, move |control| {
            let mut admission = admission;
            poll(control)?;
            let mut engine = model.inner.loaded.value.engine(limits.native.context_tokens,
                memory_budget(required.native)).map_err(HostedError::Model)?;
            admission.commit_native()?;
            let run = execute(&admission.input.value, model.artifact_identity(), &mut engine, prefill, control)?;
            drop(engine);
            poll(control)?;
            admission.finish(run)
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_semantic_summary_document_with_threads(&self, model: &ResidentInt8,
        prepared: PreparedInt8SemanticSummaryDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SemanticSummaryDocumentHostLimits, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt8TeamResult<Int8SemanticSummaryDocumentRun>, HostedError> {
        self.execute_int8_semantic_summary_document_team(model, prepared, vocabulary,
            limits, kernel, compute_threads, None, cancellation)
    }
    /// The actual prepared owner stays outside the scoped callback and all
    /// prompt rows share the same fixed, joined numerical team.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int8_semantic_summary_document_layer_major_with_threads(&self, model: &ResidentInt8,
        prepared: PreparedInt8SemanticSummaryDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SemanticSummaryDocumentHostLimits, kernel: Int8Kernel, compute_threads: usize,
        prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SemanticSummaryDocumentRun>, HostedError> {
        self.execute_int8_semantic_summary_document_team(model, prepared, vocabulary,
            limits, kernel, compute_threads, Some(prefill), cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_int8_semantic_summary_document_team(&self, model: &ResidentInt8,
        prepared: PreparedInt8SemanticSummaryDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int8SemanticSummaryDocumentHostLimits, kernel: Int8Kernel, compute_threads: usize,
        prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SemanticSummaryDocumentRun>, HostedError> {
        dispatch::preflight_int8_team(self, limits.native.run, compute_threads)?;
        let required = checked_requirements(self, model, &prepared, limits, prefill, Some(compute_threads))?;
        let admission = admit(self, prepared, vocabulary, required)?;
        let artifact = model.artifact_identity().clone();
        dispatch::run_int8_prefill_team_with_finalize(self, limits.native.run, cancellation, model.clone(),
            compute_threads, kernel, prefill.map_or(1, |p| p.max_batch_rows), admission,
            move |model, admission, control, team| {
                poll(control)?;
                let mut engine = model.engine(limits.native.context_tokens, memory_budget(required.native))
                    .map_err(HostedError::Model)?.with_kernel(kernel)
                    .with_projection_executor(team).map_err(HostedError::Native)?;
                admission.commit_native()?;
                let run = execute(&admission.input.value, &artifact, &mut engine, prefill, control)?;
                drop(engine);
                Ok((run, Int8ComputeReceipt::from(team.stats())))
            },
            |(run, compute), admission, control| {
                poll(control)?;
                Ok(HostedInt8TeamResult::from_guarded(admission.finish(run)?, compute))
            })
    }
}

fn checked_requirements(host: &NlpEngine, model: &ResidentInt8, prepared: &PreparedInt8SemanticSummaryDocument,
    limits: Int8SemanticSummaryDocumentHostLimits, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SemanticSummaryDocumentRequirements, HostedError> {
    host.check_resident_domain(model)?;
    for identity in [prepared.base_execution_identity(), prepared.judge_identity()] {
        identity.validate().map_err(|_| HostedError::ModelIdentity)?;
        constrained_int8::check_profile(identity).map_err(|_| HostedError::ModelIdentity)?;
        check_model_identity(model.artifact_identity(), identity)?;
    }
    if prepared.base_execution_identity().task_spec != SUMMARIZE_TASK_VERSION
        || prepared.judge_identity().task_spec != "judge-v1"
        || prepared.source_bytes() == 0
        || prepared.source_bytes() > prepared.generation_config().mapping.chunks.max_input_bytes
        || prepared.execution_identities().is_empty()
        || !same_planning(prepared.judge_planning_limits(), limits.judge_planning)
        || !same_review(prepared.judge_mapping_limits(), limits.review)
        || prepared.max_result_bytes() != prepared.options().limits.max_output_bytes
        || !fits(prepared.source_reserved_work(), prepared.options().max_model_work)
        || prepared.reserved_mask_visits() > prepared.generation_config().max_mask_visits {
        return Err(HostedError::Limits("INT8 semantic summary actual prepared authority"));
    }
    prepared.input_encoding_work().map_err(document_error)?;
    let mut required = int8_semantic_summary_document_requirements(*prepared.generation_config(),
        prepared.options(), prepared.input_encoding(), prepared.encoding_work_limits(),
        limits, prefill, threads)?;
    required.preparation_bytes = sum(&[required.preparation_bytes, retained_excess(prepared)?])?;
    required.total_bytes()?;
    Ok(required)
}
fn retained_excess(prepared: &PreparedInt8SemanticSummaryDocument) -> Result<u64, HostedError> {
    // The declaration prices the EOF sentinel retained by bounded CLI reads.
    let source_capacity = prepared.generation_config().mapping.chunks.max_input_bytes.checked_add(1)
        .ok_or(HostedError::Limits("INT8 semantic summary original source capacity"))?;
    let source = prepared.source_capacity_bytes()
        .saturating_sub(source_capacity) as u64;
    let mut extra = sum(&[source, identity_bytes(prepared.base_execution_identity())?.saturating_sub(IDENTITY_BYTES),
        identity_bytes(prepared.judge_identity())?.saturating_sub(IDENTITY_BYTES)])?;
    for identity in prepared.execution_identities() {
        extra = sum(&[extra, identity_bytes(identity)?.saturating_sub(IDENTITY_BYTES)])?;
    }
    Ok(extra)
}
fn identity_bytes(identity: &ExecutionIdentity) -> Result<u64, HostedError> {
    let strings = [&identity.source_revision, &identity.artifact_format, &identity.quant_recipe,
        &identity.task_spec, &identity.grammar_compiler_version, &identity.kv_dtype,
        &identity.sampler_version, &identity.backend_semantic_version];
    let mut bytes = std::mem::size_of::<ExecutionIdentity>() as u64;
    for value in strings { bytes = sum(&[bytes, value.capacity() as u64])?; }
    for value in [identity.host_class.as_ref(), identity.compiler_identity.as_ref()].into_iter().flatten() {
        bytes = sum(&[bytes, value.capacity() as u64])?;
    }
    Ok(bytes)
}
fn execute(input: &Input, artifact: &crate::native_engine::artifact_bridge::ArtifactIdentity,
    engine: &mut StrictInt8Engine<'_>, prefill: Option<Int8PrefillLimits>, control: &mut RunControl)
    -> Result<Int8SemanticSummaryDocumentRun, HostedError> {
    poll(control)?;
    let prepared = &input.prepared;
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len())
        .map_err(|_| HostedError::Limits("INT8 semantic summary identity storage"))?;
    for identity in prepared.execution_identities() {
        poll(control)?;
        check_model_identity(artifact, identity)?;
        constrained_int8::check_profile(identity).map_err(|_| HostedError::ModelIdentity)?;
        if identity.task_spec != SUMMARIZE_TASK_VERSION
            || identity.tokenizer_digest != prepared.base_execution_identity().tokenizer_digest
            || identity.template_digest != prepared.base_execution_identity().template_digest {
            return Err(HostedError::ModelIdentity);
        }
        admitted.push(identity.clone());
    }
    prepared.preflight_with_control(&admitted, engine, control).map_err(document_error)?;
    let expected = prepared.preflight_metadata();
    let run = prepared.execute_retained_with_control(&admitted, engine, &input.vocabulary, prefill, control)
        .map_err(document_error)?;
    expected.verify_completed_with_control(&run, control).map_err(document_error)?;
    if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) {
        return Err(document_error(Int8SemanticSummaryDocumentError::Accounting));
    }
    poll(control)?;
    Ok(run)
}
fn same_planning(a: JudgeLimits, b: JudgeLimits) -> bool {
    a.max_total_prompt_tokens == b.max_total_prompt_tokens
        && a.max_total_candidate_tokens == b.max_total_candidate_tokens
        && a.max_total_projected_logits == b.max_total_projected_logits
        && a.max_output_bytes == b.max_output_bytes
        && a.per_head.max_candidates == b.per_head.max_candidates
        && a.per_head.max_total_tokens == b.per_head.max_total_tokens
        && a.per_head.max_nodes == b.per_head.max_nodes
        && a.per_head.max_depth == b.per_head.max_depth
        && a.per_head.max_candidate_id_bytes == b.per_head.max_candidate_id_bytes
        && a.per_head.max_projected_logits == b.per_head.max_projected_logits
}
fn same_review(a: Int8FaithfulnessMapLimits, b: Int8FaithfulnessMapLimits) -> bool {
    a.chunks == b.chunks && a.max_model_work == b.max_model_work
        && a.max_retained_result_bytes == b.max_retained_result_bytes
        && a.max_result_bytes == b.max_result_bytes
        && a.aggregation.minimum_classified_coverage_ppm == b.aggregation.minimum_classified_coverage_ppm
}
fn document_error(error: Int8SemanticSummaryDocumentError) -> HostedError {
    HostedError::SemanticSummaryDocument(error)
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(document_error(Int8SemanticSummaryDocumentError::Cancelled(cause))),
        None => Ok(()),
    }
}

#[cfg(test)] pub(crate) mod tests;

