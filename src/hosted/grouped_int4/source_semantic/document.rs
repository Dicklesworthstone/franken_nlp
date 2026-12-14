//! Complete-document source generation and full-original-source review under
//! one native ownership and cancellation lifetime.
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
mod jobs;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use jobs::{Int4SemanticSourceDocumentJobRequirements, int4_semantic_source_document_job_requirements,
    int4_semantic_question_document_job_requirements};
use super::*;
use crate::{
    batch::source::grouped_int4::document::{
        Int4SourceDocumentTask, SOURCE_DOCUMENT_CHUNK_METADATA_BYTES,
        semantic::{check_configuration, Int4SemanticSourceDocumentError,
            Int4SemanticSourceDocumentRun, PreparedInt4SemanticSourceDocument}},
    native_engine::strict_int4::projection::Int4ProjectionExecutor,
    tasks::{
        judge::grouped_int4::faithfulness_map::{Int4FaithfulnessMapError, Int4FaithfulnessMapLimits,
            memory::{Int4FaithfulnessMapMemoryLimits, MIN_FAITHFULNESS_MAP_PREPARATION_BYTES}},
        source_planning::{SourcePlanningLimits,
            grouped_int4::{long::Int4SourceMapLimits, semantic::Int4SourceSemanticOptions}},
    },
    tokenizer::untrusted::SafeBpeWorkLimits,
};

mod corpus;
pub use corpus::int4_source_semantic_document_corpus_requirements;

/// Fixed process admission for the complete source, every final statement's
/// full-source review, and publication. Native work belongs to the sealed
/// prepared document; these byte reservations do not grant additional work.
#[derive(Clone, Copy, Debug)]
pub struct Int4SemanticSourceDocumentHostLimits {
    pub native: NativeLimits,
    pub preparation_reserve_bytes: u64,
    pub reduction_reserve_bytes: u64,
}

/// Simultaneous modeled owners. Resident weights, caller preparation and
/// runtime cleanup are separate. This is not an operating-system RSS claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4SemanticSourceDocumentRequirements {
    pub native: Int4MemoryRequirement,
    pub workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub output_reservation_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int4SemanticSourceDocumentRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.workspace_bytes, self.preparation_bytes,
            self.output_reservation_bytes, self.team_workspace_bytes])
    }
}

/// Quote after bounded fixed-options/question loading, before complete source
/// or model IO. The actual task's retained question capacity is charged. All
/// potential generation programs and complete statement-review maps coexist;
/// native KV, transient encoder storage and the fixed team are shared once.
#[allow(clippy::too_many_arguments)]
pub fn int4_semantic_source_document_requirements(width: usize, task: &Int4SourceDocumentTask,
    budget: TaskBudget, planning: SourcePlanningLimits, mapping: Int4SourceMapLimits,
    options: &Int4SourceSemanticOptions, judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    limits: Int4SemanticSourceDocumentHostLimits, compute_threads: Option<usize>)
    -> Result<Int4SemanticSourceDocumentRequirements, HostedError> {
    limits.native.run.validate()?;
    check_configuration(task, budget, planning, mapping, width, options,
        judge_planning, review, encoding, encoding_limits).map_err(document_error)?;
    let passes = source_passes(task, mapping.chunks.max_chunks)?;
    let generation = super::super::source_map::workspace::document_bytes(
        task, budget, mapping, limits.reduction_reserve_bytes)?;
    let question = task.retained_bytes().map_err(HostedError::BatchSetup)?;
    complete_document_requirements(width, budget, planning, mapping, passes, generation,
        question, options, judge_planning, review, encoding, encoding_limits, limits, compute_threads)
}

/// Common simultaneous ownership arithmetic after either a fixed-task or a
/// bounded per-record-question declaration has been independently checked.
#[allow(clippy::too_many_arguments)]
pub(super) fn complete_document_requirements(width: usize, budget: TaskBudget,
    planning: SourcePlanningLimits, mapping: Int4SourceMapLimits, source_passes: u64,
    generation: u64, question: u64, options: &Int4SourceSemanticOptions,
    judge_planning: JudgeLimits, review: Int4FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, encoding_limits: Option<SafeBpeWorkLimits>,
    limits: Int4SemanticSourceDocumentHostLimits, compute_threads: Option<usize>)
    -> Result<Int4SemanticSourceDocumentRequirements, HostedError> {
    limits.native.run.validate()?;
    if limits.preparation_reserve_bytes < MIN_FAITHFULNESS_MAP_PREPARATION_BYTES
        || limits.reduction_reserve_bytes == 0 || limits.native.allocator_reserve_bytes == 0
        || planning.max_context_tokens != limits.native.context_tokens
        || mapping.chunks.context_tokens > limits.native.context_tokens
        || review.chunks.context_tokens > limits.native.context_tokens {
        return Err(HostedError::Limits("INT4 semantic document preparation and physical context"));
    }
    let native = Int4MemoryRequirement::for_context(limits.native.context_tokens, width).map_err(native_error)?;
    if native.kv_bytes != budget.max_kv_bytes || native.kv_bytes > options.judge_budget.max_kv_bytes {
        return Err(HostedError::Limits("INT4 semantic document full native KV for both stages"));
    }
    let compiler = planning.compiler;
    let source = planning.source;
    if [compiler.max_schema_bytes, compiler.max_string_bytes, compiler.max_array_items,
        compiler.max_output_bytes, compiler.max_states, compiler.max_transitions,
        compiler.max_mask_bytes, source.index.max_source_bytes, source.index.max_index_bytes,
        source.index.max_matches].contains(&0) || source.index.max_build_steps == 0 {
        return Err(HostedError::Limits("INT4 semantic document retained source program"));
    }
    // The original preparation and its execution reconstruction can coexist.
    // This conservative bound also covers every permitted synthesis program;
    // early termination never discounts a still-possible allocation peak.
    let per_program = sum(&[
        product(compiler.max_schema_bytes as u64, 4)?,
        product(compiler.max_transitions as u64, 64)?,
        compiler.max_mask_bytes as u64, source.index.max_index_bytes as u64,
        product(u64::from(budget.max_input_tokens), 64)?,
        SOURCE_DOCUMENT_CHUNK_METADATA_BYTES, 65_536,
    ])?;
    let programs = product(product(source_passes, per_program)?, 2)?;
    let review_memory = Int4FaithfulnessMapMemoryLimits {
        context_tokens: limits.native.context_tokens,
        preparation_reserve_bytes: limits.preparation_reserve_bytes,
        allocator_reserve_bytes: limits.native.allocator_reserve_bytes,
    }.requirements_with_max_heads(width, options.judge_budget, judge_planning, review,
        options.judge_policy.max_evidence_windows as usize + 1).map_err(faithfulness_error)?;
    if review_memory.native != native {
        return Err(HostedError::Limits("INT4 semantic document native phase capacity"));
    }
    // One immutable judge compiler is shared; each complete statement retains
    // all its source windows, candidate programs and complete evidence result.
    let review_variable = review_memory.input_bytes.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT4 semantic document shared review reserve"))?;
    let reviews = product(options.limits.max_statements as u64,
        sum(&[review_variable, review_memory.output_reservation_bytes])?)?;
    let tokens = product(source_passes, u64::from(budget.max_output_tokens))?;
    let required = Int4SemanticSourceDocumentRequirements {
        native, workspace_bytes: review_memory.workspace_bytes,
        preparation_bytes: sum(&[
            limits.preparation_reserve_bytes, encoding_workspace(encoding, encoding_limits)?,
            product(mapping.chunks.max_input_bytes as u64, 4)?,
            product(question, 4)?, programs, generation, reviews,
            product(options.limits.max_total_claim_bytes as u64, 4)?,
            product(options.limits.max_statements as u64, 4096)?,
            product(std::mem::size_of::<Int4SourceSemanticOptions>() as u64, 2)?, 4096,
        ])?,
        output_reservation_bytes: sum(&[
            product(options.limits.max_output_bytes, 8)?, product(tokens, 8)?, 4096,
        ])?,
        team_workspace_bytes: compute_threads.map(|threads|
            int4_task_team_workspace_bytes(threads, width)).transpose()?.unwrap_or(0),
    };
    required.total_bytes()?;
    Ok(required)
}

fn source_passes(task: &Int4SourceDocumentTask, chunks: usize) -> Result<u64, HostedError> {
    let future = match task {
        Int4SourceDocumentTask::Summary { .. } => 0,
        Int4SourceDocumentTask::SummarySynthesis(_) | Int4SourceDocumentTask::QuestionSynthesis(_) => 1,
        Int4SourceDocumentTask::SummaryHierarchy { limits, .. } => limits.max_passes,
        Int4SourceDocumentTask::QuestionHierarchy { limits, .. } => limits.max_passes,
        _ => return Err(HostedError::Limits("INT4 semantic document supported final source result")),
    };
    (chunks as u64).checked_add(future as u64)
        .ok_or(HostedError::Limits("INT4 semantic document permitted source passes"))
}

fn encoding_workspace(policy: &UntrustedEncoding, complete: Option<SafeBpeWorkLimits>)
    -> Result<u64, HostedError> {
    match (policy, complete) {
        (UntrustedEncoding::ByteFallback, None) => Ok(0),
        (UntrustedEncoding::SafeBpeV1(call), Some(work)) => {
            work.validate().map_err(|_| HostedError::Limits("INT4 semantic document encoding allowance"))?;
            // The complete source operation and its inherited review alias
            // retain the same ledger; no per-statement workspace is added.
            sum(&[call.requirements().map_err(|_| HostedError::Limits(
                "INT4 semantic document encoding workspace"))?.workspace_bytes, 1024])
        }
        _ => Err(HostedError::Limits("INT4 semantic document complete encoding policy")),
    }
}

struct DocumentInput {
    prepared: PreparedInt4SemanticSourceDocument,
    vocabulary: Arc<ExtractionVocabulary>,
}
type DocumentOwners = SourceTeamOwners<DocumentInput>;

fn admit(host: &NlpEngine, prepared: PreparedInt4SemanticSourceDocument,
    vocabulary: Arc<ExtractionVocabulary>, required: Int4SemanticSourceDocumentRequirements)
    -> Result<Arc<DocumentOwners>, HostedError> {
    let lease = host.resources().acquire_lease();
    let input = Pending::reserve(&lease, MemoryClass::JobBuffers, required.preparation_bytes)?;
    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.workspace_bytes)?;
    let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_reservation_bytes)?;
    Ok(Arc::new(SourceTeamOwners {
        input: Mutex::new(DocumentInput { prepared, vocabulary }),
        output: Mutex::new(Some(output.commit()?)), _preparation: input.commit()?,
        _kv: kv.commit()?, _scratch: scratch.commit()?, _lease: lease,
    }))
}

impl NlpEngine {
    /// Execute an exact cited-summary union, flat/hierarchical summary, or
    /// flat/hierarchical answer followed by review of every final statement
    /// against the complete original source. No generation-only success is
    /// returned. The original source result and all provenance stay intact.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_semantic_source_document(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticSourceDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticSourceDocumentHostLimits, kernel: PackedInt4Kernel,
        cancellation: CancellationToken) -> Result<HostedOutput<Int4SemanticSourceDocumentRun>, HostedError> {
        dispatch::preflight(self, limits.native.run)?;
        let required = checked_requirements(self, model, &prepared, limits, None)?;
        let owners = admit(self, prepared, vocabulary, required)?;
        let running = Arc::clone(&owners);
        let model = model.clone();
        let result = dispatch::run(self, limits.native.run, cancellation, move |control| {
            let run = execute_admitted(&running, &model.inner.loaded.value, limits, required,
                kernel, None, control)?;
            checkpoint(control)?;
            running.finish(run)
        });
        drop(owners);
        result
    }

    /// One fixed numerical team spans discovery, every permitted synthesis
    /// pass, and all full-source statement reviews. Original source, question,
    /// compilers, vocabulary and charges remain retained through physical join,
    /// including callback refusal, cancellation and unwinding.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_semantic_source_document_with_threads(&self, model: &ResidentInt4,
        prepared: PreparedInt4SemanticSourceDocument, vocabulary: Arc<ExtractionVocabulary>,
        limits: Int4SemanticSourceDocumentHostLimits, kernel: PackedInt4Kernel,
        compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt4TeamResult<Int4SemanticSourceDocumentRun>, HostedError> {
        dispatch::preflight_int4_team(self, limits.native.run, compute_threads)?;
        let required = checked_requirements(self, model, &prepared, limits, Some(compute_threads))?;
        let owners = admit(self, prepared, vocabulary, required)?;
        let running = Arc::clone(&owners);
        let finishing = Arc::clone(&owners);
        let result = dispatch::run_int4_team_with_finalize(self, limits.native.run, cancellation,
            model.clone(), compute_threads, kernel, move |weights, control, team| {
                let run = execute_admitted(&running, weights, limits, required, kernel,
                    Some(&mut *team), control)?;
                let compute: Int4ComputeReceipt = team.stats().into();
                Ok((run, compute))
            }, move |(run, compute), control| {
                checkpoint(control)?;
                finishing.finish(run).map(|output| HostedInt4TeamResult::new(output, compute))
            });
        drop(owners);
        result
    }
}

fn checked_requirements(host: &NlpEngine, model: &ResidentInt4,
    prepared: &PreparedInt4SemanticSourceDocument, limits: Int4SemanticSourceDocumentHostLimits,
    threads: Option<usize>) -> Result<Int4SemanticSourceDocumentRequirements, HostedError> {
    if !Arc::ptr_eq(host.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
    for identity in [prepared.base_execution_identity(), prepared.judge_identity()] {
        constrained_int4::check_model(identity, model.model_identity()).map_err(|_| HostedError::ModelIdentity)?;
        constrained_int4::check_profile(identity, model.model_identity().group_width())
            .map_err(|_| HostedError::ModelIdentity)?;
    }
    if prepared.group_width() != model.model_identity().group_width() {
        return Err(HostedError::ModelIdentity);
    }
    let factory = prepared.factory();
    if factory.uses_native_cohorts() || factory.entity_reduction_limits().is_some()
        || prepared.source_bytes() == 0 || prepared.source_bytes() > factory.document_limits().chunks.max_input_bytes
        || prepared.reserved_mask_visits() == 0
        || prepared.reserved_mask_visits() > factory.document_limits().max_mask_visits
        || !fits(prepared.source_reserved_work(), prepared.options().max_model_work) {
        return Err(HostedError::Limits("INT4 semantic document sealed source admission"));
    }
    let mut required = int4_semantic_source_document_requirements(prepared.group_width(), factory.task(),
        factory.task_budget(), factory.planning_limits(), factory.document_limits(), prepared.options(),
        prepared.judge_planning_limits(), prepared.judge_mapping_limits(), prepared.input_encoding(),
        prepared.encoding_work_limits(), limits, threads)?;
    // A moved short source may retain a large original allocation. It remains
    // physically owned beside review copies and cannot hide behind its length.
    required.preparation_bytes = sum(&[required.preparation_bytes,
        prepared.source_capacity_bytes().saturating_sub(factory.document_limits().chunks.max_input_bytes) as u64])?;
    required.total_bytes()?;
    Ok(required)
}

#[allow(clippy::too_many_arguments)]
fn execute_admitted(owners: &DocumentOwners, weights: &Int4ModelWeights,
    limits: Int4SemanticSourceDocumentHostLimits, required: Int4SemanticSourceDocumentRequirements,
    kernel: PackedInt4Kernel, projection: Option<&mut dyn Int4ProjectionExecutor>,
    control: &mut RunControl) -> Result<Int4SemanticSourceDocumentRun, HostedError> {
    checkpoint(control)?;
    let input = owners.input.lock().map_err(|_| HostedError::Panicked)?;
    let prepared = &input.prepared;
    let factory = prepared.factory();
    let expected = prepared.preflight_metadata();
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(prepared.execution_identities().len())
        .map_err(|_| HostedError::Limits("INT4 semantic document identity storage"))?;
    for identity in prepared.execution_identities() {
        checkpoint(control)?;
        constrained_int4::check_model(identity, weights.identity()).map_err(|_| HostedError::ModelIdentity)?;
        constrained_int4::check_profile(identity, weights.group_width()).map_err(|_| HostedError::ModelIdentity)?;
        if identity.task_spec != factory.base_execution_identity().task_spec
            || identity.tokenizer_digest != factory.base_execution_identity().tokenizer_digest
            || identity.template_digest != factory.base_execution_identity().template_digest {
            return Err(HostedError::ModelIdentity);
        }
        admitted.push(identity.clone());
    }
    let mut native = StrictInt4Engine::new(weights, limits.native.context_tokens,
        Int4MemoryBudget { max_kv_bytes: required.native.kv_bytes,
            max_rope_bytes: required.native.rope_bytes,
            max_scratch_payload_bytes: required.native.scratch_payload_bound })
        .map_err(native_error)?.with_kernel(kernel);
    if let Some(team) = projection {
        native = native.with_projection_executor(team).map_err(native_error)?;
    }
    let result = prepared.execute_retained_with_control(&admitted, &mut native, &input.vocabulary, control)
        .map_err(document_error)?;
    expected.verify_completed_with_control(&result, control).map_err(document_error)?;
    if native.is_poisoned() || !native.kv_cache().all_slots_have_len(0) {
        return Err(document_error(Int4SemanticSourceDocumentError::Accounting));
    }
    checkpoint(control)?;
    drop(native);
    Ok(result)
}

fn faithfulness_error(error: Int4FaithfulnessMapError) -> HostedError {
    HostedError::Int4(Int4HostError::FaithfulnessMap(error))
}
fn document_error(error: Int4SemanticSourceDocumentError) -> HostedError {
    HostedError::Int4(Int4HostError::SemanticSourceDocument(error))
}

#[cfg(test)] mod tests;
