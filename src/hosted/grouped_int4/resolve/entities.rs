//! Raw-source NER and resolution share one charged physical invocation.
//! The optional chunked path keeps original document identities and coordinates.
use super::*;
use crate::corpus::entities_int4::{Int4EntityConfig, Int4EntityError, Int4EntityRun,
    PreparedInt4EntityCorpus, INT4_ENTITY_EXECUTION,
    cohort::{Int4EntitySchedule, Int4EntityCohortBudget, Int4EntityCohortRequirement,
        Int4EntityCohortRun, INT4_ENTITY_COHORT_EXECUTION}};

/// Componentwise phase peak for independently selected NER and pair windows.
/// The result excludes original input payload and resident weights. Extra NER
/// plans, shared graph storage, transient windows, output staging and cleanup
/// remain charged throughout the same physical invocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4EntityCohortHostRequirements {
    pub preparation_bytes: u64,
    pub temporary_bytes: u64,
    pub output_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub cleanup_bytes: u64,
    pub max_result_bytes: u64,
    pub(super) cohort: Int4EntityCohortRequirement,
}
impl Int4EntityCohortHostRequirements {
    #[allow(clippy::too_many_arguments)]
    pub fn for_config(task: &Int4EntityConfig, native: NativeLimits, preparation: u64,
        graph: u64, schedule: Int4EntitySchedule, width: usize) -> Result<Self, HostedError> {
        requirements(task, 0, native, preparation, graph, width)?;
        if schedule.ner_cohort_chunks.is_none() && schedule.pair_cohort_pairs.is_none() {
            return Err(HostedError::Limits("INT4 entity cohort phase required"));
        }
        let cohort = schedule.requirements(task, native.context_tokens, preparation, width).map_err(execution_error)?;
        let result = Self {
            preparation_bytes: sum(&[preparation, cohort.additional_preparation_bytes])?,
            temporary_bytes: sum(&[temporary_bytes(task, graph)?, cohort.workspace_bytes])?,
            output_bytes: super::cohort_output_bytes(cohort.max_result_bytes)?,
            kv_bytes: cohort.native.kv_bytes,
            scratch_bytes: sum(&[cohort.native.rope_bytes, cohort.native.scratch_payload_bound,
                native.allocator_reserve_bytes])?,
            cleanup_bytes: native.run.cleanup_reserve_bytes,
            max_result_bytes: cohort.max_result_bytes, cohort,
        };
        result.total_bytes()?;
        Ok(result)
    }
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.preparation_bytes, self.temporary_bytes, self.output_bytes,
            self.kv_bytes, self.scratch_bytes, self.cleanup_bytes])
    }
    pub(super) fn budget(self, context_tokens: usize, preparation_reserve_bytes: u64) -> Int4EntityCohortBudget {
        Int4EntityCohortBudget { context_tokens, preparation_reserve_bytes,
            native_memory: Int4MemoryBudget { max_kv_bytes: self.cohort.native.kv_bytes,
                max_rope_bytes: self.cohort.native.rope_bytes,
                max_scratch_payload_bytes: self.cohort.native.scratch_payload_bound },
            max_preparation_bytes: self.cohort.additional_preparation_bytes,
            max_workspace_bytes: self.cohort.workspace_bytes, max_result_bytes: self.max_result_bytes }
    }
}

struct Input { prepared: Option<PreparedInt4EntityCorpus>, vocabulary: Arc<ExtractionVocabulary> }

impl NlpEngine {
    /// Execute a consumed, model-bound raw-document corpus. Every NER chunk
    /// was preflighted and is rebuilt against its private witness; one native
    /// engine then scores the resulting complete graph. Preparation covers
    /// pinned planners/configuration/allocator overhead; graph reserve covers
    /// expanded mentions, all pair plans, receipts and clustering. These are
    /// explicit modeled commitments, not measurements of process RSS.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_entities(&self, model: &ResidentInt4, prepared: PreparedInt4EntityCorpus,
        vocabulary: Arc<ExtractionVocabulary>, native: NativeLimits, preparation_reserve_bytes: u64,
        graph_reserve_bytes: u64, kernel: PackedInt4Kernel, cancellation: CancellationToken)
        -> Result<HostedOutput<Int4EntityRun>, HostedError> {
        dispatch::preflight(self, native.run)?;
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
        constrained_int4::check_model(prepared.source_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        constrained_int4::check_model(prepared.resolution_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        let width = model.model_identity().group_width();
        if prepared.group_width() != width { return Err(HostedError::ModelIdentity); }
        let (required, scratch_bytes) = requirements(prepared.config(), prepared.required_ner_context_tokens(),
            native, preparation_reserve_bytes, graph_reserve_bytes, width)?;
        let input_bytes = sum(&[prepared.retained_input_bytes().map_err(execution_error)?, preparation_reserve_bytes,
            prepared.input_encoding_workspace_bytes().map_err(execution_error)?])?;
        let temporary_bytes = temporary_bytes(prepared.config(), graph_reserve_bytes)?;
        let output_bytes = prepared.config().max_result_bytes as u64;
        let expected = Expected { width, documents: prepared.document_count(), chunks: prepared.chunk_count(),
            ner_work: prepared.ner_reserved_work(), masks: prepared.reserved_mask_visits(),
            max_model_work: prepared.config().max_model_work, chunked: prepared.config().chunks.is_some() };
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, input_bytes)?,
            || Ok(Input { prepared: Some(prepared), vocabulary }))?;
        let model = model.clone();
        dispatch::run(self, native.run, cancellation, move |control| {
            // Moving the consumed plan must not release the charge that owns
            // its source/witness storage while NER and graph stages still run.
            let mut input = input;
            let temporary = Pending::reserve(&lease, MemoryClass::JobBuffers, temporary_bytes)?;
            let output = output_claim(&lease, output_bytes, 0)?;
            let result = if expected.documents == 0 {
                let prepared = input.value.prepared.take().ok_or(HostedError::CompletionMissing)?;
                allocate(output, || {
                    let result = prepared.finalize_without_model(control).map_err(execution_error)?;
                    check_result(&result, expected)?;
                    checkpoint(control)?;
                    Ok(result)
                })?
            } else {
                let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?;
                let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, scratch_bytes)?;
                let mut engine = allocate_native(kv, scratch, || {
                    StrictInt4Engine::new(&model.inner.loaded.value, native.context_tokens, Int4MemoryBudget {
                        max_kv_bytes: required.kv_bytes, max_rope_bytes: required.rope_bytes,
                        max_scratch_payload_bytes: required.scratch_payload_bound,
                    }).map(|engine| engine.with_kernel(kernel)).map_err(native_error)
                })?;
                let prepared = input.value.prepared.take().ok_or(HostedError::CompletionMissing)?;
                let result = allocate(output, || {
                    let result = prepared.execute_with_control(&mut engine.value, &input.value.vocabulary, control)
                        .map_err(execution_error)?;
                    check_result(&result, expected)?;
                    if engine.value.is_poisoned() || !engine.value.kv_cache().all_slots_have_len(0) {
                        return Err(execution_error(Int4EntityError::Accounting));
                    }
                    checkpoint(control)?;
                    Ok(result)
                })?;
                drop(engine);
                result
            };
            drop(temporary);
            drop(input);
            drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }
    /// Use one persistent numerical team for every original NER chunk and
    /// both orders of every required entity comparison. No worker is created
    /// per document, chunk or pair; all workers join before this returns.
    /// Independent native cohorts remain a separately selected execution.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_entities_with_threads(&self, model: &ResidentInt4, prepared: PreparedInt4EntityCorpus,
        vocabulary: Arc<ExtractionVocabulary>, native: NativeLimits, preparation_reserve_bytes: u64,
        graph_reserve_bytes: u64, kernel: PackedInt4Kernel, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt4TeamResult<Int4EntityRun>, HostedError> {
        dispatch::preflight_int4_team(self, native.run, compute_threads)?;
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
        constrained_int4::check_model(prepared.source_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        constrained_int4::check_model(prepared.resolution_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        let width = model.model_identity().group_width();
        if prepared.group_width() != width { return Err(HostedError::ModelIdentity); }
        let (required, scratch_bytes) = requirements(prepared.config(), prepared.required_ner_context_tokens(),
            native, preparation_reserve_bytes, graph_reserve_bytes, width)?;
        sum(&[scratch_bytes, int4_task_team_workspace_bytes(compute_threads, width)?])?;
        let input_bytes = sum(&[prepared.retained_input_bytes().map_err(execution_error)?, preparation_reserve_bytes,
            prepared.input_encoding_workspace_bytes().map_err(execution_error)?])?;
        let temporary_bytes = temporary_bytes(prepared.config(), graph_reserve_bytes)?;
        let output_bytes = prepared.config().max_result_bytes as u64;
        let expected = Expected { width, documents: prepared.document_count(), chunks: prepared.chunk_count(),
            ner_work: prepared.ner_reserved_work(), masks: prepared.reserved_mask_visits(),
            max_model_work: prepared.config().max_model_work, chunked: prepared.config().chunks.is_some() };
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, input_bytes)?,
            || Ok(Input { prepared: Some(prepared), vocabulary }))?;
        dispatch::run_int4_team(self, native.run, cancellation, model.clone(), compute_threads,
            kernel, move |weights, control, team| {
                let mut input = input;
                let temporary = Pending::reserve(&lease, MemoryClass::JobBuffers, temporary_bytes)?;
                let output = output_claim(&lease, output_bytes, 0)?;
                let result = if expected.documents == 0 {
                    let prepared = input.value.prepared.take().ok_or(HostedError::CompletionMissing)?;
                    allocate(output, || {
                        let result = prepared.finalize_without_model(control).map_err(execution_error)?;
                        check_result(&result, expected)?;
                        checkpoint(control)?;
                        Ok(result)
                    })?
                } else {
                    let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?;
                    let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, scratch_bytes)?;
                    let mut engine = allocate_native(kv, scratch, || {
                        StrictInt4Engine::new(weights, native.context_tokens, Int4MemoryBudget {
                            max_kv_bytes: required.kv_bytes, max_rope_bytes: required.rope_bytes,
                            max_scratch_payload_bytes: required.scratch_payload_bound,
                        }).map_err(native_error)?.with_kernel(kernel)
                            .with_projection_executor(team).map_err(native_error)
                    })?;
                    let prepared = input.value.prepared.take().ok_or(HostedError::CompletionMissing)?;
                    let result = allocate(output, || {
                        let result = prepared.execute_with_control(&mut engine.value, &input.value.vocabulary, control)
                            .map_err(execution_error)?;
                        check_result(&result, expected)?;
                        if engine.value.is_poisoned() || !engine.value.kv_cache().all_slots_have_len(0) {
                            return Err(execution_error(Int4EntityError::Accounting));
                        }
                        checkpoint(control)?;
                        Ok(result)
                    })?;
                    drop(engine);
                    result
                };
                drop(temporary);
                drop(input);
                let compute = team.stats().into();
                drop(lease);
                Ok(HostedInt4TeamResult::new(GuardedOutput::new(result.value, result._memory), compute))
            })
    }

    /// Run independently selected discovery and pair-scoring windows against
    /// one consumed source corpus. The complete declared phase peak is reserved
    /// before execution, and each core phase owns only the native engine it uses.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_entities_cohorts(&self, model: &ResidentInt4, prepared: PreparedInt4EntityCorpus,
        vocabulary: Arc<ExtractionVocabulary>, native: NativeLimits, preparation_reserve_bytes: u64,
        graph_reserve_bytes: u64, schedule: Int4EntitySchedule, kernel: PackedInt4Kernel,
        cancellation: CancellationToken) -> Result<HostedOutput<Int4EntityCohortRun>, HostedError> {
        dispatch::preflight(self, native.run)?;
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
        constrained_int4::check_model(prepared.source_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        constrained_int4::check_model(prepared.resolution_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        let width = model.model_identity().group_width();
        if prepared.group_width() != width { return Err(HostedError::ModelIdentity); }
        requirements(prepared.config(), prepared.required_ner_context_tokens(), native,
            preparation_reserve_bytes, graph_reserve_bytes, width)?;
        let required = Int4EntityCohortHostRequirements::for_config(prepared.config(), native,
            preparation_reserve_bytes, graph_reserve_bytes, schedule, width)?;
        let input_bytes = sum(&[prepared.retained_input_bytes().map_err(execution_error)?, required.preparation_bytes,
            prepared.input_encoding_workspace_bytes().map_err(execution_error)?])?;
        let expected = Expected { width, documents: prepared.document_count(), chunks: prepared.chunk_count(),
            ner_work: prepared.ner_reserved_work(), masks: prepared.reserved_mask_visits(),
            max_model_work: prepared.config().max_model_work, chunked: prepared.config().chunks.is_some() };
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, input_bytes)?,
            || Ok(Input { prepared: Some(prepared), vocabulary }))?;
        let model = model.clone();
        dispatch::run(self, native.run, cancellation, move |control| {
            let mut input = input;
            let temporary = Pending::reserve(&lease, MemoryClass::JobBuffers, required.temporary_bytes)?;
            let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_bytes)?;
            let phase_peak = if expected.documents == 0 { None } else {
                let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?;
                let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.scratch_bytes)?;
                Some((kv.commit()?, scratch.commit()?))
            };
            let prepared = input.value.prepared.take().ok_or(HostedError::CompletionMissing)?;
            let result = allocate(output, || {
                let result = prepared.execute_cohorts_with_control(&model.inner.loaded.value, &input.value.vocabulary,
                    kernel, schedule, required.budget(native.context_tokens, preparation_reserve_bytes), control)
                    .map_err(execution_error)?;
                check_cohort_result(&result, expected, schedule)?;
                checkpoint(control)?;
                Ok(result)
            })?;
            drop(phase_peak);
            drop(temporary);
            drop(input);
            drop(lease);
            Ok(GuardedOutput::new(result.value, result._memory))
        })
    }

    /// Combine independent discovery/pair windows with one fixed CPU team.
    /// The team covers both phases and scalar fallbacks. State and all peak
    /// reservations survive errors and cancellation until physical join.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_entities_cohorts_with_threads(&self, model: &ResidentInt4,
        prepared: PreparedInt4EntityCorpus, vocabulary: Arc<ExtractionVocabulary>,
        native: NativeLimits, preparation_reserve_bytes: u64, graph_reserve_bytes: u64,
        schedule: Int4EntitySchedule, kernel: PackedInt4Kernel, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt4TeamResult<Int4EntityCohortRun>, HostedError> {
        dispatch::preflight_int4_team(self, native.run, compute_threads)?;
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
        constrained_int4::check_model(prepared.source_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        constrained_int4::check_model(prepared.resolution_identity(), model.model_identity())
            .map_err(|_| HostedError::ModelIdentity)?;
        let width = model.model_identity().group_width();
        if prepared.group_width() != width { return Err(HostedError::ModelIdentity); }
        requirements(prepared.config(), prepared.required_ner_context_tokens(), native,
            preparation_reserve_bytes, graph_reserve_bytes, width)?;
        let required = Int4EntityCohortHostRequirements::for_config(prepared.config(), native,
            preparation_reserve_bytes, graph_reserve_bytes, schedule, width)?;
        let rows = schedule.max_projection_rows().map_err(execution_error)?;
        sum(&[required.total_bytes()?,
            int4_chat_prefill_team_workspace_bytes(compute_threads, width, rows)?])?;
        let input_bytes = sum(&[prepared.retained_input_bytes().map_err(execution_error)?, required.preparation_bytes,
            prepared.input_encoding_workspace_bytes().map_err(execution_error)?])?;
        let expected = Expected { width, documents: prepared.document_count(), chunks: prepared.chunk_count(),
            ner_work: prepared.ner_reserved_work(), masks: prepared.reserved_mask_visits(),
            max_model_work: prepared.config().max_model_work, chunked: prepared.config().chunks.is_some() };
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, input_bytes)?,
            || Ok(Input { prepared: Some(prepared), vocabulary }))?;
        let temporary = Pending::reserve(&lease, MemoryClass::JobBuffers, required.temporary_bytes)?;
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, required.output_bytes)?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.kv_bytes)?.commit()?;
        let scratch = Pending::reserve(&lease, MemoryClass::ActivationScratch, required.scratch_bytes)?.commit()?;
        let state = (input, temporary, Some(output), kv, scratch, lease);
        dispatch::run_int4_prefill_team_with_state_and_finalize(self, native.run, cancellation, model.clone(),
            compute_threads, kernel, rows, state,
            move |weights, state, control, team| {
                let input = &mut state.0.value;
                let prepared = input.prepared.take().ok_or(HostedError::CompletionMissing)?;
                let result = prepared.execute_cohorts_with_executor(weights, &input.vocabulary,
                    kernel, schedule, required.budget(native.context_tokens, preparation_reserve_bytes),
                    control, Some(&mut *team)).map_err(execution_error)?;
                check_cohort_result(&result, expected, schedule)?;
                checkpoint(control)?;
                Ok((result, team.stats().into()))
            },
            |(result, compute), state, control| {
                checkpoint(control)?;
                let result = allocate(state.2.take().ok_or(HostedError::CompletionMissing)?, || Ok(result))?;
                Ok(HostedInt4TeamResult::new(GuardedOutput::new(result.value, result._memory), compute))
            })
    }

}

pub(super) fn requirements(config: &Int4EntityConfig, ner_context: usize, native: NativeLimits,
    preparation: u64, graph: u64, width: usize) -> Result<(Int4MemoryRequirement, u64), HostedError> {
    native.run.validate()?;
    config.validate().map_err(execution_error)?;
    let required = Int4MemoryRequirement::for_context(native.context_tokens, width).map_err(native_error)?;
    if preparation == 0 || graph == 0 || native.allocator_reserve_bytes == 0
        || ner_context > native.context_tokens || config.source_planning.max_context_tokens > native.context_tokens
        || config.scoring.planning.max_context_tokens > native.context_tokens
        || required.kv_bytes > config.ner_budget.max_kv_bytes
        || required.kv_bytes > config.scoring.planning.per_head.max_kv_bytes {
        return Err(HostedError::Limits("INT4 entity preparation, graph or full resident context"));
    }
    let scratch = sum(&[required.rope_bytes, required.scratch_payload_bound, native.allocator_reserve_bytes])?;
    Ok((required, scratch))
}

pub(super) fn temporary_bytes(config: &Int4EntityConfig, graph: u64) -> Result<u64, HostedError> {
    // Serial NER storage is the shared baseline. Cohort admission adds its
    // simultaneous plans and native windows; graph storage owns mentions and
    // compact receipts, and the collector retains bounded document metadata.
    let result = config.ner_budget.max_output_bytes.checked_mul(4)
        .ok_or(HostedError::Limits("INT4 entity NER intermediate arithmetic"))?;
    let tokens = u64::from(config.ner_budget.max_output_tokens).checked_mul(8)
        .ok_or(HostedError::Limits("INT4 entity token arithmetic"))?;
    let collection = crate::corpus::entities_int4::collection_workspace_bytes(config.graph.max_documents)
        .map_err(execution_error)?;
    sum(&[result, tokens, graph, collection])
}

#[derive(Clone, Copy)]
pub(super) struct Expected {
    pub(super) width: usize, pub(super) documents: usize, pub(super) chunks: usize,
    pub(super) ner_work: Int4Work, pub(super) masks: u64,
    pub(super) max_model_work: Int4Work, pub(super) chunked: bool,
}

pub(super) fn check_result(result: &Int4EntityRun, expected: Expected) -> Result<(), HostedError> {
    let resolution = &result.resolution;
    let heads = resolution.result.judgments.len().checked_mul(2)
        .ok_or_else(|| execution_error(Int4EntityError::Accounting))?;
    super::check_result(resolution, expected.width, heads, resolution.planned_model_work)?;
    let reserved = expected.ner_work.checked_add(resolution.planned_model_work).map_err(native_error)?;
    let actual = result.ner_model_work.checked_add(resolution.model_work).map_err(native_error)?;
    let chunk_profile = expected.chunked.then_some(crate::tasks::mapreduce::CHUNK_PROFILE);
    if result.schema_version != 1 || result.execution != INT4_ENTITY_EXECUTION
        || result.numerics_profile != STRICT_INT4_PROFILE || result.group_width != expected.width
        || result.extraction_task != crate::tasks::ner::NER_TASK_VERSION || result.chunk_profile != chunk_profile
        || result.documents.len() != expected.documents || resolution.result.document_count != expected.documents
        || result.chunk_count != expected.chunks || result.ner_reserved_work != expected.ner_work
        || result.reserved_mask_node_visits != expected.masks || result.mask_node_visit_charge > expected.masks
        || result.reserved_model_work != reserved || result.model_work != actual {
        return Err(execution_error(Int4EntityError::Accounting));
    }
    super::check_work(result.ner_model_work, expected.ner_work)?;
    super::check_work(actual, reserved)?;
    super::check_work(reserved, expected.max_model_work)?;
    Ok(())
}


pub(super) fn check_cohort_result(result: &Int4EntityCohortRun, expected: Expected,
    schedule: Int4EntitySchedule) -> Result<(), HostedError> {
    check_result(&result.output, expected)?;
    let windows = |count: usize, width: Option<usize>, max: usize| -> Result<usize, HostedError> {
        match width {
            None => Ok(0),
            Some(width) if (1..=max).contains(&width) => Ok(count.div_ceil(width)),
            Some(_) => Err(execution_error(Int4EntityError::Accounting)),
        }
    };
    let ner = windows(expected.chunks, schedule.ner_cohort_chunks, 64)?;
    let pairs = windows(result.output.resolution.result.judgments.len(), schedule.pair_cohort_pairs, 32)?;
    let counters = |windows: usize, steps: u64, projections: u64, positions: u64| {
        (windows == 0) == (steps == 0) && (windows == 0) == (projections == 0)
            && projections <= steps && steps <= positions
    };
    if result.schema_version != 1 || result.execution != INT4_ENTITY_COHORT_EXECUTION
        || result.schedule != schedule
        || (schedule.ner_cohort_chunks.is_none() && schedule.pair_cohort_pairs.is_none())
        || result.ner_cohorts != ner || result.pair_cohorts != pairs
        || !counters(ner, result.ner_group_steps, result.ner_projection_groups, result.output.ner_model_work.forward_positions)
        || !counters(pairs, result.pair_group_steps, result.pair_projection_groups,
            result.output.resolution.model_work.forward_positions) {
        return Err(execution_error(Int4EntityError::Accounting));
    }
    Ok(())
}

pub(super) fn execution_error(error: Int4EntityError) -> HostedError { HostedError::Int4(Int4HostError::Entities(error)) }

#[cfg(test)]
mod tests;
