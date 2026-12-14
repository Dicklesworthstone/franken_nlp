//! Explicit generation from an authenticated, immutable INT4 prompt prefix.
//!
//! The complete prompt and sampler identity remain unchanged. The retained
//! positions are skipped only in the native schedule; private attention keeps
//! their absolute offset and group-scaled work remains exact.

use super::*;
use crate::native_engine::prefix::PrefixInput;

pub const INT4_PREFIX_GENERATION_VERSION: &str = "grouped-int4-addressed-generation-private-prefix-v1";

/// The retained owner pays for immutable KV and hidden state. This invocation
/// admits its allocated private tail, all remaining work and the complete
/// sampler workspace; unused private capacity remains part of its charge.
#[derive(Clone, Copy, Debug)]
pub struct Int4PrefixGenerationBudget {
    pub native: Int4RunBudget,
    pub max_private_kv_bytes: u64,
    pub max_sampler_bytes: u64,
}

impl Int4GenerationPlan {
    /// Exact maximum physical work after reusing leading prompt positions.
    /// This pure quote grants no authority to import arbitrary KV. In
    /// particular, group width still comes from the immutable compiled plan.
    pub fn prefix_work(&self, prefix_positions: usize) -> Result<Int4Work, Int4GenerationError> {
        if prefix_positions == 0 || prefix_positions > self.prompt_tokens() {
            return Err(GenerationError::Contract("retained prompt length").into());
        }
        let positions = usize::try_from(self.plan.bound.forward_positions)
            .map_err(|_| StrictInt4Error::Work)?.checked_sub(prefix_positions)
            .ok_or(StrictInt4Error::Work)?;
        let rows = usize::try_from(self.plan.bound.projected_logits).map_err(|_| StrictInt4Error::Work)?;
        Ok(Int4Work::for_sequence(self.group_width, prefix_positions, positions, rows)?)
    }

    /// Authenticate the current full plan, exact leading tokens and imported
    /// prefix key before opening a session. Cold generation retains its
    /// existing refusal of already primed or imported native engines.
    pub fn preflight_from_prefix<C: DecodeStepControl>(&self, admitted: &ExecutionIdentity,
        engine: &StrictInt4Engine<'_>, input: PrefixInput<'_>, budget: Int4PrefixGenerationBudget,
        control: &mut C) -> Result<(), Int4GenerationError> {
        self.verify_identity(admitted)?;
        check_model(admitted, self.group_width, engine.model_identity())?;
        if engine.profile() != STRICT_INT4_PROFILE || engine.is_poisoned() {
            return Err(StrictInt4Error::EngineUnavailable.into());
        }
        self.check_prefix_tokens(input.tokens, control)?;
        let positions = engine.validate_prefix_input(admitted, input, control)?;
        let work = self.prefix_work(positions)?;
        let allocation = engine.kv_cache().allocation().map_err(|_| StrictInt4Error::Cache)?;
        check_prefix_bounds(work, self.sampler_bytes(), positions,
            engine.kv_cache().capacity_positions(), allocation.private_payload_bytes, budget)
    }

    /// Generate from an engine explicitly imported from a genuine prefix.
    /// When the complete prompt is retained, project its final hidden state
    /// directly; neither a repeated prompt token nor a dummy token is fed.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_from_prefix<D: DecodeByteDecoder, C: DecodeStepControl>(&self,
        admitted: &ExecutionIdentity, engine: &mut StrictInt4Engine<'_>, input: PrefixInput<'_>,
        decoder: &D, request_seq: u64, budget: Int4PrefixGenerationBudget, control: &mut C)
        -> Result<Int4GenerationRun, Int4GenerationError> {
        self.execute_from_prefix_with_sink(admitted, engine, input, decoder, request_seq,
            budget, &mut Discard, control)
    }

    /// Reuse the original addressed sampler and two-phase sink. Cancellation,
    /// decoder, native or delivery failure aborts this private continuation;
    /// no already delivered token is retried and the retained owner survives.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_from_prefix_with_sink<D: DecodeByteDecoder, S: DecodeEventSink, C: DecodeStepControl>(
        &self, admitted: &ExecutionIdentity, engine: &mut StrictInt4Engine<'_>, input: PrefixInput<'_>,
        decoder: &D, request_seq: u64, budget: Int4PrefixGenerationBudget, sink: &mut S, control: &mut C)
        -> Result<Int4GenerationRun, Int4GenerationError> {
        self.preflight_from_prefix(admitted, engine, input, budget, control)?;
        let positions = input.tokens.len();
        let work = self.prefix_work(positions)?;
        let mut session = engine.prefix_session(budget.native, control)?;
        session.preflight(usize::try_from(work.forward_positions).map_err(|_| StrictInt4Error::Work)?,
            usize::try_from(work.projected_logits).map_err(|_| StrictInt4Error::Work)?)?;
        self.drive_from_prefix(positions, decoder, request_seq, sink, &mut session)
    }

    pub(crate) fn check_prefix_tokens<C: DecodeStepControl>(&self, tokens: &[u32], control: &mut C)
        -> Result<(), Int4GenerationError> {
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

    // The synthetic driver seam stays private. Public execution above requires
    // the actual imported engine, exact group width and canonical prefix key.
    pub(super) fn drive_from_prefix<D: DecodeByteDecoder, S: DecodeEventSink, B: Driver>(&self,
        positions: usize, decoder: &D, request_seq: u64, sink: &mut S, driver: &mut B)
        -> Result<Int4GenerationRun, Int4GenerationError> {
        let result = (|| {
            self.prefix_work(positions)?;
            let mut row = cursor::Cursor::new(&self.plan, request_seq, INT4_PREFIX_GENERATION_VERSION)?;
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
                .map_err(|_| Int4GenerationError::WorkMismatch)?;
            let rows = usize::try_from(sequence.native_work.projected_logits)
                .map_err(|_| Int4GenerationError::WorkMismatch)?;
            if model_work != Int4Work::for_sequence(self.group_width, positions, forwards, rows)? {
                return Err(Int4GenerationError::WorkMismatch);
            }
            Ok(Int4GenerationRun { schema_version: 1, sequence, model_work })
        })();
        if result.is_err() { driver.abort(); }
        result
    }

    /// Retained modeled payload including spare allocation capacity. Tree
    /// node and allocator overhead require the host's explicit extra reserve;
    /// this count is not a measured or enforced resident-set bound.
    pub(crate) fn retained_payload_bytes(&self) -> Result<u64, Int4GenerationError> {
        let p = &self.plan;
        let mut bytes = size_of::<Self>();
        let mut add = |count: usize, width: usize| -> Result<(), Int4GenerationError> {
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

pub(super) fn check_prefix_bounds(work: Int4Work, sampler_bytes: u64, prefix_positions: usize,
    capacity: usize, private_bytes: u64, budget: Int4PrefixGenerationBudget)
    -> Result<(), Int4GenerationError> {
    let private_capacity = capacity.checked_sub(prefix_positions).ok_or(StrictInt4Error::Context)?;
    if work.forward_positions > u64::try_from(private_capacity).map_err(|_| StrictInt4Error::Context)? {
        return Err(StrictInt4Error::Context.into());
    }
    if private_bytes > budget.max_private_kv_bytes || sampler_bytes > budget.max_sampler_bytes {
        return Err(StrictInt4Error::Memory.into());
    }
    if work.forward_positions > budget.native.max_forward_positions
        || work.attention_pairs > budget.native.max_attention_pairs
        || !work.projections.fits(budget.native.max_projection_work) {
        return Err(StrictInt4Error::Work.into());
    }
    Ok(())
}
