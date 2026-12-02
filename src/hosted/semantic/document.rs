//! One admitted INT8 root-object map and complete-original-source field review.
//! Every partial extraction and field-review plan is retained under one charge.
//! One native cache, encoder workspace and optional fixed team serve the whole
//! invocation; no failed stage can publish a successful document prefix.
use super::*;
use crate::{
    batch::extract::{ExtractionBatchArgs, quantized::{Int8ExtractionBatchPlanner,
        long::object::{Int8ObjectExtractionMapLimits, Int8ObjectExtractionPlanner}}},
    grammar::{CompileLimits, runtime::SourceRuntimeLimits},
    native_engine::constrained_int8,
    tasks::{extract::{object_reconcile::RootObjectSchema, semantic::{ClaimPathStep,
        int8::{Int8SemanticOptions, document::{Int8SemanticObjectDocumentError,
            Int8SemanticObjectDocumentRun, PreparedInt8SemanticObjectDocument}}}},
        judge::{JudgePlanner, quantized::faithfulness_map::Int8FaithfulnessMapLimits}},
    tokenizer::{pinned_controls, untrusted::SafeBpeWorkLimits},
};

const MIN_PREPARATION_BYTES: u64 = 128 * 1024 * 1024;
const IDENTITY_BYTES: u64 = 16_384;

/// Complete declarations usable before schema, source or model IO. Every
/// chunk owns its grammar/source program; all field maps coexist before review.
#[derive(Clone, Copy, Debug)]
pub struct Int8SemanticObjectDocumentHostLimits {
    pub native: NativeLimits,
    pub compiler: CompileLimits,
    pub source: SourceRuntimeLimits,
    pub extraction: Int8ObjectExtractionMapLimits,
    pub judge_planning: JudgeLimits,
    pub review: Int8FaithfulnessMapLimits,
    pub preparation_reserve_bytes: u64,
    pub reduction_reserve_bytes: u64,
}

/// Modeled simultaneous payload, not observed RSS. Resident weights,
/// caller-owned preparation and the dispatch cleanup reserve are additional.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SemanticObjectDocumentRequirements {
    pub native: Int8MemoryRequirement,
    /// Reused RoPE/scratch, allocator reserve and optional prompt workspace.
    pub workspace_bytes: u64,
    /// Original input, schemas, extraction frontier, claims and all reviews.
    pub preparation_bytes: u64,
    /// Full combined result, tokens and canonical serialization.
    pub output_reservation_bytes: u64,
    /// Reserved separately by the persistent numerical-team dispatcher.
    pub team_workspace_bytes: u64,
}
impl Int8SemanticObjectDocumentRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.preparation_bytes,
            self.output_reservation_bytes, self.team_workspace_bytes])
    }
}

/// Price every retained source program and review before private IO. Review
/// estimates retain the existing maximum-head envelope; a small final result
/// never discounts intermediate plans or source-coordinate evidence.
#[allow(clippy::too_many_arguments)]
pub fn int8_semantic_object_document_requirements(extraction_budget: TaskBudget,
    options: &Int8SemanticOptions, encoding: &UntrustedEncoding,
    limits: Int8SemanticObjectDocumentHostLimits, prefill: Option<Int8PrefillLimits>,
    compute_threads: Option<usize>) -> Result<Int8SemanticObjectDocumentRequirements, HostedError> {
    options.validate().map_err(HostedError::SemanticExtraction)?;
    validate_limits(extraction_budget, options, limits)?;
    encoding.validate().map_err(|_| HostedError::Limits("INT8 semantic object encoding"))?;
    let encoding_workspace = match encoding {
        UntrustedEncoding::ByteFallback => 0,
        UntrustedEncoding::SafeBpeV1(call) => call.requirements()
            .map_err(|_| HostedError::Limits("INT8 semantic object encoder workspace"))?.workspace_bytes,
    };
    let extra = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(HostedError::Native)?.unwrap_or(0);
    let native = requirements(limits.native)?;
    if native.kv_bytes > extraction_budget.max_kv_bytes
        || native.kv_bytes > options.specification.judge_budget.max_kv_bytes {
        return Err(HostedError::Limits("INT8 semantic object both stages require full KV"));
    }
    let m = limits.extraction.mapping.mapping;
    let fields = options.limits.max_fields as u64;
    let chunks = m.chunks.max_chunks as u64;
    let schemas = RootObjectSchema::workspace_bytes(limits.compiler)
        .map_err(|error| HostedError::Int8ObjectExtractionMap(error.into()))?;
    let reconciliation = limits.extraction.reconciliation_workspace_bytes()
        .map_err(HostedError::Int8ObjectExtractionMap)?;
    let extraction_results = super::super::extraction_map::document_workspace_bytes(
        extraction_budget, limits.extraction.mapping, m.chunks.max_chunks, limits.reduction_reserve_bytes)?;
    let chunk_program = sum(&[schemas, product(limits.compiler.max_transitions as u64, 64)?,
        limits.compiler.max_mask_bytes as u64, limits.source.index.max_index_bytes as u64,
        product(u64::from(extraction_budget.max_input_tokens), 64)?, 65_536])?;
    let review = review_host(limits).requirements(options.specification.judge_budget)?;
    if review.native != native {
        return Err(HostedError::Limits("INT8 semantic object shared native quote"));
    }
    // One immutable compiler and one transient encoder are shared. Each field
    // retains its own source/claim, all chunk/head plans and complete results.
    let review_variable = review.input_bytes.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 semantic object shared compiler arithmetic"))?;
    let reviews = product(fields, sum(&[review_variable, review.output_reservation_bytes])?)?;
    let semantic = options.limits;
    let claims = sum(&[product(semantic.max_input_json_bytes as u64, 128)?,
        product(semantic.max_walk_nodes as u64, 128)?,
        product(product(fields, semantic.max_input_json_bytes as u64)?, 2)?,
        product(semantic.max_total_claim_bytes as u64, 4)?,
        product(semantic.max_template_bytes as u64, 4)?, product(options_storage_bytes(options)?, 2)?])?;
    let required = Int8SemanticObjectDocumentRequirements {
        native, workspace_bytes: sum(&[review.workspace_bytes, extra])?,
        preparation_bytes: sum(&[limits.preparation_reserve_bytes, encoding_workspace, 3 * IDENTITY_BYTES,
            product(m.chunks.max_input_bytes as u64, 4)?, limits.compiler.max_schema_bytes as u64,
            schemas, reconciliation, product(chunks, chunk_program)?, extraction_results, reviews, claims])?,
        output_reservation_bytes: sum(&[product(semantic.max_output_bytes, 8)?,
            product(product(chunks, u64::from(extraction_budget.max_output_tokens))?, 8)?, 4096])?,
        team_workspace_bytes: compute_threads.map(|width| dispatch::int8_prefill_team_workspace_bytes(
            width, prefill.map_or(1, |limits| limits.max_batch_rows))).transpose()?.unwrap_or(0),
    };
    required.total_bytes()?;
    Ok(required)
}

fn review_host(limits: Int8SemanticObjectDocumentHostLimits) -> Int8FaithfulnessMapHostConfig {
    Int8FaithfulnessMapHostConfig { native: limits.native, planning: limits.judge_planning,
        mapping: limits.review, preparation_reserve_bytes: limits.preparation_reserve_bytes }
}
fn validate_limits(task: TaskBudget, options: &Int8SemanticOptions,
    limits: Int8SemanticObjectDocumentHostLimits) -> Result<(), HostedError> {
    limits.native.run.validate()?;
    task.validate().map_err(|_| HostedError::Limits("INT8 semantic object extraction budget"))?;
    let m = limits.extraction.mapping.mapping;
    let r = m.reduction;
    let v = limits.extraction.mapping.verification;
    let c = limits.compiler;
    let s = limits.source;
    m.chunks.effective_token_limit().map_err(|_| HostedError::Limits("INT8 semantic object chunk geometry"))?;
    limits.review.validate(options.specification.judge_budget).map_err(HostedError::FaithfulnessMap)?;
    limits.extraction.reconciliation_workspace_bytes().map_err(HostedError::Int8ObjectExtractionMap)?;
    if limits.preparation_reserve_bytes < MIN_PREPARATION_BYTES
        || limits.reduction_reserve_bytes == 0 || limits.native.allocator_reserve_bytes == 0
        || m.chunks.context_tokens != limits.native.context_tokens
        || limits.review.chunks.context_tokens > limits.native.context_tokens
        || m.chunks.max_input_bytes == 0 || !(1..=256).contains(&m.chunks.max_chunks)
        || r.map_batch_chunks != 1 || !(2..=1024).contains(&r.reduce_fan_in)
        || r.max_reduction_levels > 64 || !(1..=1_000_000).contains(&r.max_task_calls)
        || [r.max_value_bytes, r.max_live_value_bytes, r.max_total_value_bytes, r.max_result_bytes]
            .iter().any(|n| !(1..=64 * 1024 * 1024).contains(n))
        || r.max_value_bytes > r.max_live_value_bytes
        || r.max_result_bytes as u64 > options.limits.max_output_bytes
        || limits.review.max_result_bytes > options.limits.max_output_bytes
        || limits.extraction.reconciliation.max_json_bytes > options.limits.max_input_json_bytes
        || m.mask_limits.max_trie_node_visits == 0 || m.mask_limits.checkpoint_interval_nodes == 0
        || m.mask_visits_per_chunk == 0 || m.max_mask_visits < m.mask_visits_per_chunk
        || !positive_work(m.max_model_work)
        || !(1..=1_000_000).contains(&v.max_fields) || !(1..=1_000_000).contains(&v.max_matches)
        || v.max_scan_steps == 0
        || [c.max_schema_bytes, c.max_string_bytes, c.max_array_items, c.max_output_bytes,
            c.max_states, c.max_transitions, c.max_mask_bytes].contains(&0)
        || s.index.max_source_bytes == 0 || s.index.max_index_bytes == 0
        || s.index.max_build_steps == 0 || s.index.max_matches == 0
        || s.verification.max_fields == 0 || s.verification.max_matches == 0 || s.verification.max_scan_steps == 0 {
        return Err(HostedError::Limits("INT8 semantic object complete preparation declarations"));
    }
    let reviewed_input = m.chunks.max_input_bytes.checked_add(options.limits.max_claim_bytes)
        .ok_or(HostedError::Limits("INT8 semantic object source and claim arithmetic"))?;
    if reviewed_input > limits.review.chunks.max_input_bytes {
        return Err(HostedError::Limits("INT8 semantic object review must cover complete source and claim"));
    }
    Ok(())
}
fn positive_work(work: Int8Work) -> bool {
    work.forward_positions != 0 && work.projected_logits != 0 && work.attention_pairs != 0
        && work.projections.dot_products != 0 && work.projections.multiply_accumulates != 0
}
pub(in crate::hosted) fn options_storage_bytes(options: &Int8SemanticOptions) -> Result<u64, HostedError> {
    let spec = &options.specification;
    let mut bytes = sum(&[std::mem::size_of::<Int8SemanticOptions>() as u64, spec.revision.capacity() as u64,
        product(spec.claims.capacity() as u64, std::mem::size_of::<crate::tasks::extract::semantic::ClaimRule>() as u64)?])?;
    for rule in &spec.claims {
        bytes = sum(&[bytes, rule.id.capacity() as u64, rule.prefix.capacity() as u64,
            rule.suffix.capacity() as u64,
            product(rule.path.capacity() as u64, std::mem::size_of::<ClaimPathStep>() as u64)?])?;
        for step in &rule.path {
            if let ClaimPathStep::Property(name) = step { bytes = sum(&[bytes, name.capacity() as u64])?; }
        }
    }
    Ok(bytes)
}

struct DocumentInput {
    source: String,
    request: ExtractionBatchArgs,
    identity: ExecutionIdentity,
    options: Int8SemanticOptions,
    encoding: UntrustedEncoding,
    planner: Option<Arc<Int8ObjectExtractionPlanner>>,
    judge: Option<Arc<JudgePlanner>>,
    vocabulary: Option<Arc<ExtractionVocabulary>>,
}
/// This aggregate is owned outside the scoped callback. Source/compiler,
/// native and output charges survive cancellation, failure and physical join.
struct DocumentAdmission {
    input: Charged<DocumentInput>,
    kv: Option<Pending>, scratch: Option<Pending>, output: Option<Pending>,
    _kv: Option<CommittedMemory>, _scratch: Option<CommittedMemory>, _lease: EngineLease,
}
impl DocumentAdmission {
    fn commit_native(&mut self) -> Result<(), HostedError> {
        self._kv = Some(self.kv.take().ok_or(HostedError::CompletionMissing)?.commit()?);
        self._scratch = Some(self.scratch.take().ok_or(HostedError::CompletionMissing)?.commit()?);
        Ok(())
    }
    fn finish(&mut self, result: Int8SemanticObjectDocumentRun)
        -> Result<HostedOutput<Int8SemanticObjectDocumentRun>, HostedError> {
        let output = self.output.take().ok_or(HostedError::CompletionMissing)?;
        match output.commit() {
            Ok(memory) => Ok(GuardedOutput::new(result, memory)),
            Err(error) => { drop(result); Err(error) }
        }
    }
}
fn admit(host: &NlpEngine, input: DocumentInput, required: Int8SemanticObjectDocumentRequirements)
    -> Result<DocumentAdmission, HostedError> {
    let lease = host.resources().acquire_lease();
    let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.preparation_bytes)?, || Ok(input))?;
    let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
    Ok(DocumentAdmission { input, kv: Some(kv), scratch: Some(scratch), output: Some(output),
        _kv: None, _scratch: None, _lease: lease })
}

impl NlpEngine {
    /// Reconcile one original-schema root object, then review each configured
    /// scalar against every original source chunk. Review remains an explicit
    /// same-model diagnostic and never repairs or authorizes the extraction.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_semantic_object_document(&self, model: &ResidentInt8, source: String,
        request: ExtractionBatchArgs, base_identity: ExecutionIdentity, options: Int8SemanticOptions,
        encoding: UntrustedEncoding, limits: Int8SemanticObjectDocumentHostLimits,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8SemanticObjectDocumentRun>, HostedError> {
        self.extract_int8_semantic_object_document_scheduled(model, source, request, base_identity,
            options, encoding, limits, None, cancellation)
    }

    /// Reuse one bounded prompt workspace through extraction and every review.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_semantic_object_document_layer_major(&self, model: &ResidentInt8, source: String,
        request: ExtractionBatchArgs, base_identity: ExecutionIdentity, options: Int8SemanticOptions,
        encoding: UntrustedEncoding, limits: Int8SemanticObjectDocumentHostLimits, prefill: Int8PrefillLimits,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8SemanticObjectDocumentRun>, HostedError> {
        self.extract_int8_semantic_object_document_scheduled(model, source, request, base_identity,
            options, encoding, limits, Some(prefill), cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_int8_semantic_object_document_scheduled(&self, model: &ResidentInt8, source: String,
        request: ExtractionBatchArgs, identity: ExecutionIdentity, options: Int8SemanticOptions,
        encoding: UntrustedEncoding, limits: Int8SemanticObjectDocumentHostLimits,
        prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SemanticObjectDocumentRun>, HostedError> {
        dispatch::preflight(self, limits.native.run)?;
        let input = DocumentInput { source, request, identity, options, encoding,
            planner: None, judge: None, vocabulary: None };
        let required = checked_requirements(self, model, &input, limits, prefill, None)?;
        let admission = admit(self, input, required)?;
        let model = model.clone();
        dispatch::run(self, limits.native.run, cancellation, move |control| {
            let mut admission = admission;
            poll(control)?;
            initialize(&mut admission.input.value, limits, control)?;
            let mut native = model.inner.loaded.value.engine(limits.native.context_tokens,
                memory_budget(required.native)).map_err(HostedError::Model)?;
            admission.commit_native()?;
            let result = execute(&mut admission.input.value, model.artifact_identity(), &mut native,
                limits, prefill, control)?;
            drop(native);
            poll(control)?;
            admission.finish(result)
        })
    }

    /// One fixed numerical team spans every source chunk and field review.
    /// Input and all ledger guards remain owned through physical worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_semantic_object_document_with_threads(&self, model: &ResidentInt8, source: String,
        request: ExtractionBatchArgs, base_identity: ExecutionIdentity, options: Int8SemanticOptions,
        encoding: UntrustedEncoding, limits: Int8SemanticObjectDocumentHostLimits, kernel: Int8Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SemanticObjectDocumentRun>, HostedError> {
        self.extract_int8_semantic_object_document_team(model, source, request, base_identity,
            options, encoding, limits, kernel, compute_threads, None, cancellation)
    }

    /// Compose prompt morsels with the same team and nonrenewable allowances.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_int8_semantic_object_document_layer_major_with_threads(&self, model: &ResidentInt8, source: String,
        request: ExtractionBatchArgs, base_identity: ExecutionIdentity, options: Int8SemanticOptions,
        encoding: UntrustedEncoding, limits: Int8SemanticObjectDocumentHostLimits, kernel: Int8Kernel,
        compute_threads: usize, prefill: Int8PrefillLimits, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SemanticObjectDocumentRun>, HostedError> {
        self.extract_int8_semantic_object_document_team(model, source, request, base_identity,
            options, encoding, limits, kernel, compute_threads, Some(prefill), cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_int8_semantic_object_document_team(&self, model: &ResidentInt8, source: String,
        request: ExtractionBatchArgs, identity: ExecutionIdentity, options: Int8SemanticOptions,
        encoding: UntrustedEncoding, limits: Int8SemanticObjectDocumentHostLimits, kernel: Int8Kernel,
        compute_threads: usize, prefill: Option<Int8PrefillLimits>, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SemanticObjectDocumentRun>, HostedError> {
        dispatch::preflight_int8_team(self, limits.native.run, compute_threads)?;
        let input = DocumentInput { source, request, identity, options, encoding,
            planner: None, judge: None, vocabulary: None };
        let required = checked_requirements(self, model, &input, limits, prefill, Some(compute_threads))?;
        let admission = admit(self, input, required)?;
        let artifact = model.artifact_identity().clone();
        dispatch::run_int8_prefill_team_with_finalize(self, limits.native.run, cancellation, model.clone(),
            compute_threads, kernel, prefill.map_or(1, |limits| limits.max_batch_rows), admission,
            move |model, admission, control, team| {
                poll(control)?;
                initialize(&mut admission.input.value, limits, control)?;
                let mut native = model.engine(limits.native.context_tokens, memory_budget(required.native))
                    .map_err(HostedError::Model)?.with_kernel(kernel)
                    .with_projection_executor(team).map_err(HostedError::Native)?;
                admission.commit_native()?;
                let result = execute(&mut admission.input.value, &artifact, &mut native, limits, prefill, control)?;
                drop(native);
                Ok((result, Int8ComputeReceipt::from(team.stats())))
            },
            |(result, compute), admission, control| {
                poll(control)?;
                Ok(HostedInt8TeamResult::from_guarded(admission.finish(result)?, compute))
            })
    }
}

fn checked_requirements(host: &NlpEngine, model: &ResidentInt8, input: &DocumentInput,
    limits: Int8SemanticObjectDocumentHostLimits, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SemanticObjectDocumentRequirements, HostedError> {
    host.check_resident_domain(model)?;
    input.identity.validate().map_err(|_| HostedError::ModelIdentity)?;
    constrained_int8::check_profile(&input.identity).map_err(|_| HostedError::ModelIdentity)?;
    check_model_identity(model.artifact_identity(), &input.identity)?;
    let max_source = limits.extraction.mapping.mapping.chunks.max_input_bytes;
    let strings = identity_strings(&input.identity);
    if input.identity.task_spec != "extract-v1" || strings.iter().any(|value| value.len() > 256)
        || input.source.is_empty() || input.source.len() > max_source || input.request.schema.is_empty()
        || input.request.schema.len() > limits.compiler.max_schema_bytes {
        return Err(HostedError::Limits("INT8 semantic object original source, schema and identity"));
    }
    let identity_bytes = strings.iter().try_fold(std::mem::size_of::<ExecutionIdentity>() as u64,
        |total, value| sum(&[total, value.capacity() as u64]))?;
    let mut required = int8_semantic_object_document_requirements(input.request.budget,
        &input.options, &input.encoding, limits, prefill, threads)?;
    // Caller-owned capacity may exceed visible lengths; moved storage is never
    // shrunk or copied to hide its ownership from the ledger.
    required.preparation_bytes = sum(&[required.preparation_bytes,
        input.source.capacity().saturating_sub(max_source) as u64,
        input.request.schema.capacity().saturating_sub(limits.compiler.max_schema_bytes) as u64,
        identity_bytes.saturating_sub(IDENTITY_BYTES)])?;
    required.total_bytes()?;
    Ok(required)
}
fn identity_strings(identity: &ExecutionIdentity) -> [&String; 8] {
    [&identity.source_revision, &identity.artifact_format, &identity.quant_recipe,
        &identity.task_spec, &identity.grammar_compiler_version, &identity.kv_dtype,
        &identity.sampler_version, &identity.backend_semantic_version]
}

fn initialize(input: &mut DocumentInput, limits: Int8SemanticObjectDocumentHostLimits,
    control: &mut RunControl) -> Result<(), HostedError> {
    poll(control)?;
    let registry = pinned_controls::pinned().map_err(|_| HostedError::ModelIdentity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or(HostedError::ModelIdentity)?;
    let planner = Int8ExtractionBatchPlanner::pinned(controls, eos, input.identity.clone(),
        input.request.budget, limits.compiler, limits.source, None).map_err(HostedError::BatchSetup)?;
    let mut planner = Int8ObjectExtractionPlanner::new(planner).map_err(HostedError::Int8ObjectExtractionMap)?;
    if let UntrustedEncoding::SafeBpeV1(call) = &input.encoding {
        planner = planner.with_map_document_encoding(input.encoding.clone(), SafeBpeWorkLimits {
            max_input_bytes: call.max_input_bytes as u64, max_output_tokens: call.max_output_tokens as u64,
            max_pair_checks: call.max_pair_checks, max_pair_bytes: call.max_pair_bytes,
        }).map_err(HostedError::BatchSetup)?;
    }
    input.planner = Some(Arc::new(planner));
    poll(control)?;
    let judge = JudgePlanner::pinned(controls, eos)
        .and_then(|judge| judge.with_document_encoding(input.encoding.clone()))
        .map_err(|error| HostedError::FaithfulnessMap(error.into()))?;
    input.judge = Some(Arc::new(judge));
    poll(control)?;
    input.vocabulary = Some(Arc::new(ExtractionVocabulary::pinned(controls)
        .map_err(|error| HostedError::SemanticExtraction(error.into()))?));
    poll(control)
}

fn execute(input: &mut DocumentInput, artifact: &ArtifactIdentity, engine: &mut StrictInt8Engine<'_>,
    limits: Int8SemanticObjectDocumentHostLimits, prefill: Option<Int8PrefillLimits>, control: &mut RunControl)
    -> Result<Int8SemanticObjectDocumentRun, HostedError> {
    let planner = input.planner.as_ref().ok_or(HostedError::CompletionMissing)?;
    let judge = input.judge.as_ref().ok_or(HostedError::CompletionMissing)?;
    let vocabulary = input.vocabulary.as_ref().ok_or(HostedError::CompletionMissing)?;
    let mut judge_identity = planner.base_execution_identity().clone();
    judge_identity.task_spec = "judge-v1".to_owned();
    judge_identity.template_digest = *judge.template_digest();
    judge_identity.tokenizer_digest = judge.tokenizer_digest();
    check_model_identity(artifact, planner.base_execution_identity())?;
    check_model_identity(artifact, &judge_identity)?;
    let extraction = planner.plan_document_with_control(&input.source, &input.request,
        limits.extraction, control).map_err(HostedError::Int8ObjectExtractionMap)?;
    let prepared = PreparedInt8SemanticObjectDocument::new(extraction, Arc::clone(judge), judge_identity,
        limits.judge_planning, input.options.clone(), limits.review, control).map_err(document_error)?;
    if prepared.source_bytes() != input.source.len() || prepared.extraction_budget() != input.request.budget
        || prepared.judge_budget() != input.options.specification.judge_budget
        || prepared.input_encoding() != &input.encoding
        || prepared.max_result_bytes() != input.options.limits.max_output_bytes {
        return Err(HostedError::ModelIdentity);
    }
    let expected = prepared.preflight_metadata();
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len())
        .map_err(|_| HostedError::Limits("INT8 semantic object identity storage"))?;
    for identity in prepared.execution_identities() {
        poll(control)?;
        check_model_identity(artifact, identity)?;
        constrained_int8::check_profile(identity).map_err(|_| HostedError::ModelIdentity)?;
        if identity.task_spec != "extract-v1"
            || identity.tokenizer_digest != planner.base_execution_identity().tokenizer_digest
            || identity.template_digest != planner.base_execution_identity().template_digest {
            return Err(HostedError::ModelIdentity);
        }
        admitted.push(identity.clone());
    }
    let result = match prefill {
        None => prepared.execute_with_control(&admitted, engine, vocabulary, control),
        Some(prefill) => prepared.execute_layer_major_with_control(&admitted, engine, vocabulary, prefill, control),
    }.map_err(document_error)?;
    expected.verify_completed_with_control(&result, control).map_err(document_error)?;
    if engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0) {
        return Err(document_error(Int8SemanticObjectDocumentError::Accounting));
    }
    poll(control)?;
    Ok(result)
}
fn document_error(error: Int8SemanticObjectDocumentError) -> HostedError {
    HostedError::SemanticObjectDocument(error)
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(document_error(Int8SemanticObjectDocumentError::Cancelled(cause))),
        None => Ok(()),
    }
}

#[cfg(test)] pub(crate) mod tests;
