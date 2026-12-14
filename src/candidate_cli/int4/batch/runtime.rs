//! Complete fixed-cohort CLI execution through the existing charged INT4 host.
//! Input/plans and publication staging remain charged through write and flush.
use super::*;
use std::{fs::File, io::BufReader, time::{Duration, Instant}};
use crate::{NlpEngine, MemoryClass,
    hosted::{CancellationToken, Int4LoadLimits, RunLimits, ResidentInt4,
        grouped_int4::batch::{Int4BatchHostLimits, Int4ChatBatchMember}},
    native_engine::{decode::{DecodeCancellationKind, DecodeStepControl},
        strict_int4::{Int4ModelLoadBudget, weights::snapshot::INT4_SNAPSHOT_VERSION}},
    tasks::{ir::TaskBudget, chat::{ChatLimits, GenerateRequest, ChatRequest,
        grouped_int4::{Int4ChatPlanner, batch::Int4ChatBatchLimits}}}};

pub(super) fn execute(args: Int4Args, batch: BatchArgs, limits: BatchLimits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    // Recompute the private quote before IO, so stale programmatic admission
    // cannot weaken the expanded resource envelope or select another kernel.
    let fresh = batch.validate(&args)?;
    if fresh.common.minimum_memory_bytes != limits.common.minimum_memory_bytes
        || fresh.publication_bytes != limits.publication_bytes
        || fresh.common.compute != limits.common.compute
        || !super::super::prefill::matches(&args, limits.common)?
        || limits.common.kernel.kind() != args.kernel { return Err(CandidateError::Arguments); }
    let limits = fresh;
    let started = Instant::now(); let deadline = Duration::from_secs(args.timeout_seconds);
    let remaining = || deadline.checked_sub(started.elapsed()).filter(|d| !d.is_zero()).ok_or(CandidateError::Timeout);
    let engine = NlpEngine::builder().resource_config(compute::resource_config(limits.common))
        .build().map_err(|_| CandidateError::Runtime)?;
    let lease = engine.resources().acquire_lease();
    let _preparation = lease.reserve(MemoryClass::JobBuffers, limits.common.preparation_bytes)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    let records = if args.input.as_os_str() == "-" {
        batch.read(&mut BufReader::new(input), args.max_input_bytes, || remaining().map(|_| ()))?
    } else {
        remaining()?;
        let file = File::open(&args.input).map_err(|_| CandidateError::Input)?;
        batch.read(&mut BufReader::new(file), args.max_input_bytes, || remaining().map(|_| ()))?
    };
    remaining()?;
    let cancellation = CancellationToken::default();
    let model = load(&engine, &args, limits.common, remaining()?, cancellation.clone())?;
    remaining()?;
    let planner = planner(&model, &args, limits.common)?;
    let (members, items) = prepare(records, &planner, &args, limits.common, 1, || remaining().map(|_| ()))?;
    let identity = members.first().ok_or(CandidateError::Input)?.prepared.execution_identity().clone();
    let mut host_limits = Int4BatchHostLimits {
        task: Int4ChatBatchLimits { generation: limits.generation, max_result_bytes: limits.result_bytes },
        allocator_reserve_bytes: ALLOCATOR_BYTES,
        run: stage_run(remaining()?, args.max_checkpoints),
    };
    // Native/task bounds are checked on ALL real compiled plans before save
    // or execution. The host independently repeats these checks at reservation.
    match limits.common.prefill {
        None => host_limits.requirements(&members),
        Some(prefill) => host_limits.requirements_packed(&members, prefill),
    }.map_err(|_| CandidateError::Planning)?;
    let mut snapshot = limits.common.snapshot_pin.map(|_| Snapshot { operation: "loaded",
        format: INT4_SNAPSHOT_VERSION, file_bytes: limits.common.snapshot_need.file_bytes });
    if let Some(path) = &args.save_snapshot {
        let pin = engine.save_int4_snapshot(&model, path.clone(), limits.common.snapshot_budget(false)?,
            stage_run(remaining()?, args.snapshot_checkpoints), cancellation.clone()).map_err(|_| CandidateError::Model)?;
        if pin != model.model_identity().snapshot_pin() { return Err(CandidateError::Identity); }
        snapshot = Some(Snapshot { operation: "saved", format: INT4_SNAPSHOT_VERSION,
            file_bytes: limits.common.snapshot_need.file_bytes });
    }
    host_limits.run.max_elapsed = remaining()?;
    let result = if limits.common.compute.threads == 1 {
        match limits.common.prefill {
            None => engine.execute_int4_chat_batch(&model, members, host_limits, limits.common.kernel, cancellation),
            Some(prefill) => engine.execute_int4_chat_batch_packed(&model, members, host_limits,
                limits.common.kernel, prefill, cancellation),
        }.map(compute::Completion::serial)
    } else {
        match limits.common.prefill {
            None => engine.execute_int4_chat_batch_with_threads(&model, members, host_limits,
                limits.common.kernel, limits.common.compute.threads, cancellation),
            Some(prefill) => engine.execute_int4_chat_batch_packed_with_threads(&model, members, host_limits,
                limits.common.kernel, prefill, limits.common.compute.threads, cancellation),
        }.map(compute::Completion::Team)
    }.map_err(|_| CandidateError::Execution)?;
    remaining()?;
    // The guard is live while its result is borrowed for serialization. No
    // prefix is emitted if any member fails planning/execution/finalization.
    let content = identity.logical_model_digest.to_hex();
    let response = Response {
        schema_version: 1, protocol: PROTOCOL, scope: "real-source-current-candidate-int4",
        evidence: "non_authoritative", model_id: "Nanbeige4.2-3B",
        source_revision: &identity.source_revision, source_root_sha256: model.model_identity().source_root_sha256(),
        model_content_sha256: &content, candidate_format: &identity.artifact_format, quant_recipe: &identity.quant_recipe,
        group_width: args.group_width, integer_kernel: limits.common.kernel.kind().id(),
        items: &items, output: result.result(), snapshot,
    };
    let response = input_encoding::Response { response: &response,
        input_encoding: input_encoding::reported_policy(planner.document_encoding()) };
    let response = compute::Response { response: &response, compute: result.compute() };
    publish_checked(&response, limits.publication_bytes, output, &|| remaining().map(|_| ()))
}

pub(super) fn stage_run(remaining: Duration, checkpoints: u64) -> RunLimits {
    RunLimits { max_elapsed: remaining, max_checkpoints: checkpoints, cleanup_reserve_bytes: CLEANUP_BYTES }
}
pub(super) fn load(engine: &NlpEngine, args: &Int4Args, limits: Int4Limits, remaining: Duration,
    cancellation: CancellationToken) -> Result<ResidentInt4, CandidateError> {
    match (&args.snapshot, limits.snapshot_pin) {
        (Some(path), Some(pin)) => engine.load_int4_snapshot(path.clone(), pin, limits.snapshot_budget(true)?,
            ALLOCATOR_BYTES, stage_run(remaining, args.snapshot_checkpoints), cancellation),
        (None, None) => engine.load_source_candidate_int4(
            args.source_dir.clone().ok_or(CandidateError::Arguments)?,
            args.source_manifest.clone().ok_or(CandidateError::Arguments)?, args.group_width,
            Int4LoadLimits { model: Int4ModelLoadBudget { max_payload_bytes: limits.max_load_bytes,
                max_source_values: limits.load.source_values, max_groups: limits.load.groups,
                max_shard_revalidation_bytes: limits.load.shard_revalidation_bytes },
                source_preparation_bytes: limits.source_preparation_bytes, allocator_reserve_bytes: ALLOCATOR_BYTES,
                run: stage_run(remaining, args.load_checkpoints) }, cancellation),
        _ => return Err(CandidateError::Arguments),
    }.map_err(|_| CandidateError::Model)
}
fn task_budget(args: &Int4Args, limits: Int4Limits) -> Result<TaskBudget, CandidateError> {
    Ok(TaskBudget {
        max_input_tokens: u32::try_from(limits.max_prompt_tokens).map_err(|_| CandidateError::Arguments)?,
        max_output_tokens: u32::try_from(args.max_new_tokens).map_err(|_| CandidateError::Arguments)?,
        max_output_bytes: limits.result_bytes as u64, max_grammar_states: 1, max_kv_bytes: limits.native.kv_bytes,
    })
}
fn chat_limits(args: &Int4Args, limits: Int4Limits) -> ChatLimits {
    ChatLimits { max_messages: 128, max_message_bytes: args.max_input_bytes,
        max_total_message_bytes: args.max_input_bytes, generation: args.generation_limits(limits) }
}
pub(super) fn planner(model: &ResidentInt4, args: &Int4Args, limits: Int4Limits) -> Result<Int4ChatPlanner, CandidateError> {
    let policy = args.input_encoding.policy(args.max_input_bytes, limits.max_prompt_tokens)?;
    Int4ChatPlanner::for_model(model.model_identity(), task_budget(args, limits)?, chat_limits(args, limits))
        .and_then(|planner| planner.with_document_encoding(policy))
        .map_err(|_| CandidateError::Planning)
}
#[derive(Serialize)]
pub(super) struct Item { pub(super) id: String, pub(super) sample_index: u64, pub(super) request_seq: u64 }
/// Delivery positions may start after previous corpus windows. They never enter
/// the model-bound item/sample key. Check the complete range before planning.
pub(super) fn prepare(records: Vec<Record>, planner: &Int4ChatPlanner, args: &Int4Args, limits: Int4Limits,
    first_sequence: u64, mut checkpoint: impl FnMut() -> Result<(), CandidateError>)
    -> Result<(Vec<Int4ChatBatchMember>, Vec<Item>), CandidateError> {
    if records.is_empty() || records.len() > MAX_INT4_SEQUENCES || first_sequence == 0
        || first_sequence.checked_add(records.len() as u64 - 1).is_none() { return Err(CandidateError::Input); }
    if planner.document_encoding() != &args.input_encoding.policy(args.max_input_bytes, limits.max_prompt_tokens)? {
        return Err(CandidateError::Identity);
    }
    let mut members = Vec::new(); let mut items = Vec::new();
    members.try_reserve_exact(records.len()).map_err(|_| CandidateError::Memory)?;
    items.try_reserve_exact(records.len()).map_err(|_| CandidateError::Memory)?;
    let options = args.options(planner.eos_token_id())?; let budget = task_budget(args, limits)?;
    for (index, record) in records.into_iter().enumerate() {
        checkpoint()?;
        let request_seq = first_sequence.checked_add(index as u64).ok_or(CandidateError::Input)?;
        let mut control = PlanningControl { checkpoint: &mut checkpoint, failure: None };
        let prepared = match record.content {
            wire::Content::Generate(prompt) => planner.plan_generate_with_control(&GenerateRequest {
                item_id: record.id.clone(), sample_index: record.sample_index, prompt, generation: options.clone(), budget }, &mut control),
            wire::Content::Chat(messages) => planner.plan_chat_with_control(&ChatRequest {
                item_id: record.id.clone(), sample_index: record.sample_index, messages, generation: options.clone(), budget }, &mut control),
        }.map_err(|_| control.failure.unwrap_or(CandidateError::Planning))?;
        items.push(Item { id: record.id, sample_index: record.sample_index, request_seq });
        members.push(Int4ChatBatchMember { prepared, request_seq, context_tokens: args.context_tokens });
    }
    checkpoint()?;
    Ok((members, items))
}

/// Forward the caller's deadline/resource checkpoint into the encoder's bounded
/// inner loop. Preserve the first original CLI error; it must not be flattened
/// into a generic planning refusal or polled again after cancellation.
struct PlanningControl<'a, F> { checkpoint: &'a mut F, failure: Option<CandidateError> }
impl<F: FnMut() -> Result<(), CandidateError>> DecodeStepControl for PlanningControl<'_, F> {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        if self.failure.is_none() { self.failure = (self.checkpoint)().err(); }
        self.failure.map(|error| match error {
            CandidateError::Timeout => DecodeCancellationKind::Deadline,
            CandidateError::Memory => DecodeCancellationKind::ResourceUnavailable,
            _ => DecodeCancellationKind::FailFast,
        })
    }
}
#[derive(Clone, Copy, Serialize)]
pub(super) struct Snapshot {
    pub(super) operation: &'static str, pub(super) format: &'static str, pub(super) file_bytes: u64,
}
#[derive(Serialize)]
pub(super) struct Response<'a, T: Serialize> {
    pub(super) schema_version: u32, pub(super) protocol: &'static str,
    pub(super) scope: &'static str, pub(super) evidence: &'static str,
    pub(super) model_id: &'static str, pub(super) source_revision: &'a str, pub(super) source_root_sha256: &'a str,
    pub(super) model_content_sha256: &'a str, pub(super) candidate_format: &'a str, pub(super) quant_recipe: &'a str,
    pub(super) group_width: usize, pub(super) integer_kernel: &'static str,
    pub(super) items: &'a [Item], pub(super) output: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) snapshot: Option<Snapshot>,
}

#[cfg(test)] mod tests;
