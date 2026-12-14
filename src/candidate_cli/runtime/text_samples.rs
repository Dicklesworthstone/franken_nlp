//! Same complete prompt, one private prefill, independently addressed samples.
use super::*;
use super::source_tasks::Session;
use std::cell::Cell;
use crate::{CommittedMemory,
    batch::generation::GuardedOutput,
    candidate_cli::text_samples::{self as command, Args, Bounds, ALLOCATOR_BYTES, PAGE_TOKENS},
    hosted::{HostedOutput, prefix::{HostedPrefixError, PrefixRequest, PrefixHostLimits,
        Int8PrefixPreparationLimits, Int8PrefixGenerationLimits,
        int8_prefix_preparation_bytes, int8_prefix_generation_requirements}},
    native_engine::{decode::DecodeStepControl,
        generation::quantized::{Int8GenerationPlan, Int8GenerationError},
        kv::{KvPrefixBudget, KvPrefixError, KV_BYTES_PER_TOKEN},
        prefix::{PrefixNamespace, PrefixTokenRole, PrefixMask, PrefixError},
        strict_int8::{Int8Prefix, Int8PrefixBudget, Int8PrefixError,
            Int8MemoryBudget, Int8RunBudget, Int8Work, StrictInt8Error}},
    tasks::chat::quantized::{PreparedInt8Chat, Int8ChatResult, Int8ChatError}};

pub(in crate::candidate_cli) fn execute(task: Task, args: CandidateArgs, samples: Args,
    limits: Limits, bounds: Bounds, input: &mut impl Read, output: &mut impl Write)
    -> Result<(), CandidateError> {
    if command::admit(&args, samples)? != (limits, bounds) { return Err(CandidateError::Arguments); }
    let encoding = args.input_encoding_policy(limits)?;
    // This owner precedes every input, prompt, native plan and output buffer.
    let session = Session::new(&args, limits)?;
    let cancellation = CancellationToken::default();
    let mut control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
    control.check()?;
    let text = finish_stage(session.read(&args.input, input, args.max_input_bytes), &control)?;
    let messages = finish_stage(match task {
        Task::Chat => parse_messages(&text, args.max_input_bytes).map(Some),
        Task::Generate => Ok(None),
    }, &control)?;
    let facts = finish_stage(session.facts(&args), &control)?;
    let prepared = streaming::prepare(&args, limits, text, messages, &facts, &mut control);
    let prepared = finish_stage(prepared, &control)?;
    let positions = prepared.native_plan().prompt_tokens();
    let (tokens, roles) = prefix_input(&prepared, &mut control)?;
    // A fresh Session creates a distinct resource domain. The namespace is
    // explicit only in this opt-in route; it and its handle never escape the
    // invocation, enter an ambient registry, or become output provenance.
    let namespace = PrefixNamespace::new(Sha256Digest::of_bytes(
        b"fnlp-candidate-invocation-private-text-samples-v1").into_bytes());
    let request = PrefixRequest::new(prepared.execution_identity().clone(), namespace,
        tokens, roles, PrefixMask::Causal);
    let mut first = Some(sample_plan(&prepared, 0, args.generation_limits(limits), &mut control)?);
    let first_plan = first.as_ref().ok_or(CandidateError::Planning)?;
    let required_prefix = Int8Prefix::requirements(positions, PAGE_TOKENS).map_err(prefix_native_error)?;
    let preparation_work = Int8Work::for_sequence(0, positions, 0).map_err(native_error)?;
    let sample_work = first_plan.prefix_work(positions).map_err(generation_error)?;
    // Reserve the COMPLETE worst-case invocation once, before loading weights
    // or starting prefill. Early EOS cannot refund work to a later sample.
    let reserved_model_work = preparation_work.checked_add(command::repeat_work(sample_work, samples.samples)?)
        .map_err(native_error)?;
    if !command::fits(reserved_model_work, bounds.work) {
        return Err(CandidateError::cancelled(DecodeCancellationKind::CostBudget));
    }
    let host = PrefixHostLimits { allocator_reserve_bytes: ALLOCATOR_BYTES, run: control.run_limits()? };
    let preparation = Int8PrefixPreparationLimits { page_tokens: PAGE_TOKENS,
        native: Int8PrefixBudget { native: Int8RunBudget::exact(preparation_work),
            memory: memory(required_prefix.preparation),
            prefix: KvPrefixBudget { max_payload_bytes: required_prefix.retained_kv.payload_bytes,
                max_metadata_bytes: required_prefix.retained_kv.metadata_bytes },
            max_retained_bytes: required_prefix.total_retained_bytes() }, host };
    let suffix_capacity = args.max_new_tokens - 1;
    let mut private = Int8MemoryRequirement::for_context(positions.checked_add(suffix_capacity)
        .ok_or(CandidateError::Arguments)?).map_err(native_error)?;
    private.kv_bytes = (suffix_capacity as u64).checked_mul(KV_BYTES_PER_TOKEN as u64)
        .ok_or(CandidateError::Arguments)?;
    let generation = Int8PrefixGenerationLimits { suffix_capacity, memory: memory(private),
        native: Int8RunBudget::exact(sample_work), max_sampler_bytes: SAMPLER_BYTES, host };
    let quote = int8_prefix_generation_requirements(first_plan, positions, generation).map_err(prefix_error)?;
    let preparation_bytes = int8_prefix_preparation_bytes(&request, preparation).map_err(prefix_error)?;
    let prior_outputs = quote.output_reservation_bytes.checked_mul(samples.samples as u64 - 1)
        .ok_or(CandidateError::Memory)?;
    let peak = command::sum(&[command::model_bytes(limits)?, limits.preparation_bytes,
        preparation_bytes, quote.total_bytes().map_err(prefix_error)?, prior_outputs])?;
    if peak > limits.memory_bytes { return Err(CandidateError::Memory); }
    control.check()?;
    let model = finish_stage(session.load(&args, limits, &facts, cancellation.clone()), &control)?;
    let preparation = Int8PrefixPreparationLimits { host: PrefixHostLimits {
        run: control.start_native()?, ..preparation.host }, ..preparation };
    let prefix = session.engine.prepare_int8_prefix(&model, request,
        crate::native_engine::simd::config::process_kernel(), preparation, cancellation.clone())
        .map_err(prefix_error);
    let prefix = finish_stage(prefix, &control)?;
    if prefix.preparation_work() != preparation_work || prefix.positions() != positions {
        return Err(CandidateError::Execution);
    }
    let mut completed: Vec<HostedOutput<Int8ChatResult>> = Vec::new();
    completed.try_reserve_exact(samples.samples).map_err(|_| CandidateError::Memory)?;
    let mut model_work = preparation_work;
    for index in 0..samples.samples {
        control.check()?;
        let plan = match first.take() {
            Some(plan) => plan,
            None => sample_plan(&prepared, index as u64, args.generation_limits(limits), &mut control)?,
        };
        let current = int8_prefix_generation_requirements(&plan, positions, generation).map_err(prefix_error)?;
        if current.work != sample_work || current.total_bytes().map_err(prefix_error)? > quote.total_bytes().map_err(prefix_error)? {
            return Err(CandidateError::Memory);
        }
        let generation = Int8PrefixGenerationLimits { host: PrefixHostLimits {
            run: control.start_native()?, ..generation.host }, ..generation };
        let result = session.engine.execute_int8_prefix_generation(&prefix, plan, index as u64 + 1,
            generation, cancellation.clone()).map_err(prefix_error);
        let result = finish_stage(result, &control)?;
        if result.result().sequence.request_seq != index as u64 + 1
            || !command::fits(result.result().model_work, sample_work) {
            return Err(CandidateError::Execution);
        }
        // Transfer the actual output and its guard together. The finalizer
        // consumes the native vectors; no uncharged output clone is created.
        let (raw, guard) = result.into_parts();
        let result = prepared.finish_prefix_sample(raw, index as u64, positions, &mut control)
            .map_err(crate::candidate_cli::failure::chat);
        let result = finish_stage(result, &control)?;
        model_work = model_work.checked_add(result.model_work).map_err(native_error)?;
        completed.push(GuardedOutput::new(result, guard));
    }
    if control.native_calls_left.get() != 0 || !command::fits(model_work, reserved_model_work) {
        return Err(CandidateError::Execution);
    }
    let result = SamplesOutput { schema_version: 1, execution: "candidate-int8-private-prefix-samples-v1",
        item_id: "cli", sample_count: samples.samples,
        private_prefix: PrefixReport { ownership: "invocation_private", prompt_tokens: positions,
            preparations: 1, preparation_work },
        reserved_model_work, model_work,
        checkpoint_budget: CheckpointReport {
            scope: "prompt_planning_prefix_sampling_finalization_publication",
            artifact_io: "separately_bounded_by_checked_artifact_size", maximum: args.max_checkpoints,
            per_native_call: bounds.checkpoint_share, local_preparation_and_finalization: bounds.checkpoint_share,
            native_calls: samples.samples + 1, reserved: bounds.reserved_checkpoints },
        samples: &completed };
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &result };
    let response = input_encoding::Response { response: &response,
        input_encoding: input_encoding::reported_policy(&encoding) };
    // Every completed result guard, prefix/model owner and caller preparation
    // remains live through whole-response staging, delivery AND flush.
    publish_checked(&response, bounds.result_bytes, output, &|| control.check())
}

#[derive(Serialize)]
struct SamplesOutput<'a> {
    schema_version: u32, execution: &'static str, item_id: &'static str, sample_count: usize,
    private_prefix: PrefixReport, reserved_model_work: Int8Work, model_work: Int8Work,
    checkpoint_budget: CheckpointReport, samples: &'a [GuardedOutput<Int8ChatResult, CommittedMemory>],
}
#[derive(Serialize)]
struct PrefixReport { ownership: &'static str, prompt_tokens: usize, preparations: usize, preparation_work: Int8Work }
#[derive(Serialize)]
struct CheckpointReport { scope: &'static str, artifact_io: &'static str,
    maximum: u64, per_native_call: u64,
    local_preparation_and_finalization: u64, native_calls: usize, reserved: u64 }

/// Partition once, spend once. The original session owns the wall deadline;
/// this local share covers prompt planning, finalization and publication.
/// Every hosted call consumes its preassigned share in the existing runtime.
struct InvocationControl<'a> {
    session: &'a Session, cancellation: &'a CancellationToken,
    local_remaining: Cell<u64>, stopped: Cell<Option<DecodeCancellationKind>>,
    native_calls_left: Cell<usize>, checkpoint_share: u64,
}
impl<'a> InvocationControl<'a> {
    fn new(session: &'a Session, cancellation: &'a CancellationToken, samples: usize, bounds: Bounds) -> Self {
        Self { session, cancellation, local_remaining: Cell::new(bounds.checkpoint_share),
            stopped: Cell::new(None), native_calls_left: Cell::new(samples + 1), checkpoint_share: bounds.checkpoint_share }
    }
    fn check(&self) -> Result<(), CandidateError> {
        let cause = self.stopped.get().or_else(|| self.cancellation.cause())
            .or_else(|| self.session.remaining().err().and_then(CandidateError::cancellation))
            .or_else(|| (self.local_remaining.get() == 0).then_some(DecodeCancellationKind::PollQuota));
        if let Some(cause) = cause {
            self.stopped.set(Some(cause)); return Err(CandidateError::cancelled(cause));
        }
        self.local_remaining.set(self.local_remaining.get() - 1);
        Ok(())
    }
    fn run_limits(&self) -> Result<RunLimits, CandidateError> {
        Ok(RunLimits { max_elapsed: self.session.remaining()?, max_checkpoints: self.checkpoint_share,
            cleanup_reserve_bytes: 65_536 })
    }
    fn start_native(&self) -> Result<RunLimits, CandidateError> {
        self.check()?;
        let remaining = self.native_calls_left.get().checked_sub(1)
            .ok_or_else(|| CandidateError::cancelled(DecodeCancellationKind::PollQuota))?;
        let limits = self.run_limits()?;
        self.native_calls_left.set(remaining);
        Ok(limits)
    }
}
impl DecodeStepControl for InvocationControl<'_> {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.check().err().and_then(CandidateError::cancellation)
    }
}

fn finish_stage<T>(result: Result<T, CandidateError>, control: &InvocationControl<'_>) -> Result<T, CandidateError> {
    let terminal = control.check();
    if result.as_ref().err().is_some_and(|error| error.cancellation().is_some()) { return result; }
    terminal?;
    result
}

fn prefix_input(prepared: &PreparedInt8Chat, control: &mut impl DecodeStepControl)
    -> Result<(Vec<u32>, Vec<PrefixTokenRole>), CandidateError> {
    let count = prepared.native_plan().prompt_tokens();
    let mut tokens = Vec::new(); let mut roles = Vec::new();
    tokens.try_reserve_exact(count).map_err(|_| CandidateError::Memory)?;
    roles.try_reserve_exact(count).map_err(|_| CandidateError::Memory)?;
    for segment in prepared.task_plan().ir().prompt_segments() {
        for chunk in segment.token_ids().chunks(128) {
            if let Some(cause) = control.prefill_checkpoint(tokens.len()) { return Err(CandidateError::cancelled(cause)); }
            if tokens.len().checked_add(chunk.len()).is_none_or(|n| n > count) { return Err(CandidateError::Planning); }
            tokens.extend_from_slice(chunk);
            roles.extend(std::iter::repeat_n(PrefixTokenRole::from(segment.kind()), chunk.len()));
        }
    }
    if tokens.len() != count { return Err(CandidateError::Planning); }
    Ok((tokens, roles))
}

fn sample_plan(prepared: &PreparedInt8Chat, index: u64, limits: GenerationLimits,
    control: &mut impl DecodeStepControl) -> Result<Int8GenerationPlan, CandidateError> {
    let (tokens, _) = prefix_input(prepared, control)?;
    let plan = Int8GenerationPlan::compile(tokens, prepared.native_plan().options().clone(),
        prepared.execution_identity().clone(), "cli", index, limits).map_err(generation_error)?;
    if plan.execution_identity().prefix_cache_key().map_err(|_| CandidateError::Identity)?
        != prepared.execution_identity().prefix_cache_key().map_err(|_| CandidateError::Identity)? {
        return Err(CandidateError::Identity);
    }
    if index == 0 { plan.verify_identity(prepared.execution_identity()).map_err(generation_error)?; }
    Ok(plan)
}

fn memory(required: Int8MemoryRequirement) -> Int8MemoryBudget {
    Int8MemoryBudget { max_kv_bytes: required.kv_bytes, max_rope_bytes: required.rope_bytes,
        max_scratch_payload_bytes: required.scratch_payload_bound }
}
fn native_error(error: StrictInt8Error) -> CandidateError {
    generation_error(Int8GenerationError::Native(error))
}
fn generation_error(error: Int8GenerationError) -> CandidateError {
    crate::candidate_cli::failure::chat(Int8ChatError::Native(error))
}
fn prefix_native_error(error: Int8PrefixError) -> CandidateError {
    match error {
        Int8PrefixError::Cancelled(cause)
            | Int8PrefixError::Authority(PrefixError::Cancelled(cause))
            | Int8PrefixError::Storage(KvPrefixError::Cancelled(cause)) => CandidateError::cancelled(cause),
        Int8PrefixError::Native(error) => native_error(error),
        Int8PrefixError::ModelIdentity | Int8PrefixError::Authority(_) => CandidateError::Identity,
        Int8PrefixError::Memory | Int8PrefixError::Storage(_) => CandidateError::Memory,
    }
}
fn prefix_error(error: HostedPrefixError) -> CandidateError {
    match error {
        HostedPrefixError::Hosted(error) => CandidateError::from(error),
        HostedPrefixError::Cancelled(cause) => CandidateError::cancelled(cause),
        HostedPrefixError::Generation(error) => generation_error(error),
        HostedPrefixError::Int8(error) => prefix_native_error(error),
        HostedPrefixError::Memory => CandidateError::Memory,
        HostedPrefixError::Input => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}

#[cfg(test)] mod tests;
