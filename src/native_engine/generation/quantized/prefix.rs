//! Explicit generation from an authenticated, immutable INT8 prompt prefix.
//!
//! The original plan still binds the complete prompt and sampling history.
//! Only its native schedule changes: shared positions are not re-executed,
//! and attention for private positions starts at the retained absolute offset.

use super::*;
use crate::native_engine::prefix::PrefixInput;

pub const INT8_PREFIX_GENERATION_VERSION: &str = "portable-int8-addressed-generation-private-prefix-v1";

/// The prefix owner's charge covers immutable pages. This invocation admits
/// every private KV position, its complete native work and the same sampler
/// workspace as cold generation. It never claims shared pages are free.
#[derive(Clone, Copy, Debug)]
pub struct Int8PrefixGenerationBudget {
    pub native: Int8RunBudget,
    pub max_private_kv_bytes: u64,
    pub max_sampler_bytes: u64,
}

impl Int8GenerationPlan {
    /// Exact worst-case physical work after reusing this many leading prompt
    /// positions. This is a pure quote, not authority to import arbitrary KV.
    pub fn prefix_work(&self, prefix_positions: usize) -> Result<Int8Work, Int8GenerationError> {
        if prefix_positions == 0 || prefix_positions > self.prompt_tokens() {
            return Err(GenerationError::Contract("retained prompt length").into());
        }
        let positions = usize::try_from(self.plan.bound.forward_positions)
            .map_err(|_| StrictInt8Error::Work)?.checked_sub(prefix_positions)
            .ok_or(StrictInt8Error::Work)?;
        let rows = usize::try_from(self.plan.bound.projected_logits).map_err(|_| StrictInt8Error::Work)?;
        Ok(Int8Work::for_sequence(prefix_positions, positions, rows)?)
    }

    /// Check the full plan, its exact leading tokens and the native imported
    /// key before opening a mutable sequence. The existing cold preflight
    /// continues to reject a primed engine, including these imported prefixes.
    pub fn preflight_from_prefix<C: DecodeStepControl>(&self, admitted: &ExecutionIdentity,
        engine: &StrictInt8Engine<'_>, input: PrefixInput<'_>, budget: Int8PrefixGenerationBudget,
        control: &mut C) -> Result<(), Int8GenerationError> {
        self.verify_identity(admitted)?;
        check_model(admitted, engine.artifact_identity())?;
        if engine.profile() != STRICT_INT8_PROFILE || engine.is_poisoned() {
            return Err(StrictInt8Error::EngineUnavailable.into());
        }
        self.check_prefix_tokens(input.tokens, control)?;
        let positions = engine.validate_prefix_input(admitted, input, control)?;
        let work = self.prefix_work(positions)?;
        let allocation = engine.kv_cache().allocation().map_err(|_| StrictInt8Error::Cache)?;
        check_prefix_bounds(work, self.sampler_bytes(), positions,
            engine.kv_cache().capacity_positions(), allocation.private_payload_bytes, budget)
    }

    /// Generate using a native engine explicitly imported from the retained
    /// prefix. A complete retained prompt projects its final hidden state;
    /// it does not re-feed the final prompt token or create a dummy token.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_from_prefix<D: DecodeByteDecoder, C: DecodeStepControl>(&self,
        admitted: &ExecutionIdentity, engine: &mut StrictInt8Engine<'_>, input: PrefixInput<'_>,
        decoder: &D, request_seq: u64, budget: Int8PrefixGenerationBudget, control: &mut C)
        -> Result<Int8GenerationRun, Int8GenerationError> {
        self.execute_from_prefix_with_sink(admitted, engine, input, decoder, request_seq,
            budget, &mut Discard, control)
    }

    /// Streaming uses the existing two-phase sink and addressed sampler.
    /// Every failure aborts this private continuation; no token is retried and
    /// the immutable prefix remains owned independently of the failed engine.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_from_prefix_with_sink<D: DecodeByteDecoder, S: DecodeEventSink, C: DecodeStepControl>(
        &self, admitted: &ExecutionIdentity, engine: &mut StrictInt8Engine<'_>, input: PrefixInput<'_>,
        decoder: &D, request_seq: u64, budget: Int8PrefixGenerationBudget, sink: &mut S, control: &mut C)
        -> Result<Int8GenerationRun, Int8GenerationError> {
        self.preflight_from_prefix(admitted, engine, input, budget, control)?;
        let positions = input.tokens.len();
        let work = self.prefix_work(positions)?;
        let mut session = engine.prefix_session(budget.native, control)?;
        session.preflight(usize::try_from(work.forward_positions).map_err(|_| StrictInt8Error::Work)?,
            usize::try_from(work.projected_logits).map_err(|_| StrictInt8Error::Work)?)?;
        self.drive_from_prefix(positions, decoder, request_seq, sink, &mut session)
    }

    pub(crate) fn check_prefix_tokens<C: DecodeStepControl>(&self, tokens: &[u32], control: &mut C)
        -> Result<(), Int8GenerationError> {
        self.prefix_work(tokens.len())?;
        for (block, values) in tokens.chunks(128).enumerate() {
            let start = block * 128;
            if let Some(cause) = control.prefill_checkpoint(start) {
                return Err(GenerationError::Cancelled(cause).into());
            }
            if self.plan.prompt[start..start + values.len()] != *values {
                return Err(GenerationError::Contract("retained prompt tokens").into());
            }
        }
        if let Some(cause) = control.prefill_checkpoint(tokens.len()) {
            return Err(GenerationError::Cancelled(cause).into());
        }
        Ok(())
    }

    /// The only synthetic seam remains private; public execution requires the
    /// genuine imported native engine and its exact prefix key above.
    pub(super) fn drive_from_prefix<D: DecodeByteDecoder, S: DecodeEventSink, B: Driver>(&self,
        positions: usize, decoder: &D, request_seq: u64, sink: &mut S, driver: &mut B)
        -> Result<Int8GenerationRun, Int8GenerationError> {
        let result = (|| {
            self.prefix_work(positions)?;
            let mut row = cursor::Cursor::new(&self.plan, request_seq, INT8_PREFIX_GENERATION_VERSION)?;
            if row.resume_retained_prompt(positions)? {
                checkpoint(driver.control(), 0)?;
                let logits = driver.logits()?;
                row.emit_next(&logits, decoder, sink, driver.control())?;
            }
            while !row.done {
                row.before_forward(driver.control())?;
                let (token, needs_selection) = row.next_token()?;
                driver.append(token)?;
                if needs_selection {
                    let logits = driver.logits()?;
                    row.record_forward(true)?;
                    row.emit_next(&logits, decoder, sink, driver.control())?;
                } else { row.record_forward(false)?; }
            }
            let sequence = row.finish()?;
            let model_work = driver.work();
            let forwards = usize::try_from(sequence.native_work.forward_positions)
                .map_err(|_| Int8GenerationError::WorkMismatch)?;
            let rows = usize::try_from(sequence.native_work.projected_logits)
                .map_err(|_| Int8GenerationError::WorkMismatch)?;
            if model_work != Int8Work::for_sequence(positions, forwards, rows)? {
                return Err(Int8GenerationError::WorkMismatch);
            }
            Ok(Int8GenerationRun { schema_version: 1, sequence, model_work })
        })();
        if result.is_err() { driver.abort(); }
        result
    }

    /// Modeled retained payload, including spare Vec/String capacity. Tree
    /// nodes and allocator bookkeeping require the host's separate explicit
    /// allocator reserve; this is not a measured or enforced RSS bound.
    pub(crate) fn retained_payload_bytes(&self) -> Result<u64, Int8GenerationError> {
        let p = &self.plan;
        let mut bytes = size_of::<Self>();
        let mut add = |count: usize, width: usize| -> Result<(), Int8GenerationError> {
            bytes = count.checked_mul(width).and_then(|value| bytes.checked_add(value))
                .ok_or(GenerationError::Limit("retained generation payload"))?;
            Ok(())
        };
        add(p.prompt.capacity(), size_of::<u32>())?;
        add(p.options.eos_token_ids.capacity(), size_of::<u32>())?;
        add(p.options.banned_token_ids.capacity(), size_of::<u32>())?;
        add(p.options.stop_suffixes.capacity(), size_of::<Vec<u8>>())?;
        for suffix in &p.options.stop_suffixes { add(suffix.capacity(), 1)?; }
        add(p.options.logit_bias_milli.len(), size_of::<(u32, i32)>())?;
        for text in [&p.identity.source_revision, &p.identity.artifact_format, &p.identity.quant_recipe,
            &p.identity.task_spec, &p.identity.grammar_compiler_version, &p.identity.kv_dtype,
            &p.identity.sampler_version, &p.identity.backend_semantic_version] {
            add(text.capacity(), 1)?;
        }
        for text in [&p.identity.host_class, &p.identity.compiler_identity].into_iter().flatten() {
            add(text.capacity(), 1)?;
        }
        Ok(u64::try_from(bytes).map_err(|_| GenerationError::Limit("retained generation payload"))?)
    }
}

pub(super) fn check_prefix_bounds(work: Int8Work, sampler_bytes: u64, prefix_positions: usize,
    capacity: usize, private_bytes: u64, budget: Int8PrefixGenerationBudget)
    -> Result<(), Int8GenerationError> {
    let private_capacity = capacity.checked_sub(prefix_positions).ok_or(StrictInt8Error::Context)?;
    if work.forward_positions > u64::try_from(private_capacity).map_err(|_| StrictInt8Error::Context)? {
        return Err(StrictInt8Error::Context.into());
    }
    if private_bytes > budget.max_private_kv_bytes || sampler_bytes > budget.max_sampler_bytes {
        return Err(StrictInt8Error::Memory.into());
    }
    if work.forward_positions > budget.native.max_forward_positions
        || work.attention_pairs > budget.native.max_attention_pairs
        || !work.projections.fits(budget.native.max_projection_work) {
        return Err(StrictInt8Error::Work.into());
    }
    Ok(())
}
