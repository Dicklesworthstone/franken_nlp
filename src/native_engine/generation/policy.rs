//! Ordered processor stack and the existing pinned top-k/nucleus sampler.
use super::*;
use crate::native_engine::sampler::{DrawAddress, MAX_TOP_K, NucleusToken, TopK, WideTopK,
    SAMPLING_CHECKPOINT_STRIDE, SamplerError, SamplingCheckpoints, addressed_uniform, sample_nucleus_rows};

#[cfg(test)]
use crate::native_engine::sampler::Nucleus;

pub(super) fn validate(p: &GenerationOptions, limits: GenerationLimits) -> Result<(), GenerationError> {
    if p.max_new_tokens == 0 || p.max_new_tokens > limits.max_new_tokens || p.min_new_tokens > p.max_new_tokens
        || p.max_output_bytes == 0 || p.max_output_bytes > limits.max_output_bytes {
        return Err(GenerationError::Limit("output tokens or bytes"));
    }
    if p.eos_token_ids.is_empty() || p.eos_token_ids.len() > 256 || p.banned_token_ids.len() > NANBEIGE_VOCAB_SIZE
        || p.logit_bias_milli.len() > 4096 || p.stop_suffixes.len() > 64
        || p.stop_suffixes.iter().any(|s| s.is_empty() || s.len() > 4096) {
        return Err(GenerationError::Contract("EOS, banned, bias or stop set"));
    }
    if p.eos_token_ids.iter().chain(&p.banned_token_ids).chain(p.logit_bias_milli.keys())
        .any(|&id| id as usize >= NANBEIGE_VOCAB_SIZE) {
        return Err(GenerationError::Contract("processor token outside vocabulary"));
    }
    if !(100..=10_000).contains(&p.repetition_penalty_milli)
        || p.presence_penalty_milli.unsigned_abs() > 10_000 || p.frequency_penalty_milli.unsigned_abs() > 10_000
        || p.logit_bias_milli.values().any(|bias| bias.unsigned_abs() > 100_000) {
        return Err(GenerationError::Contract("penalty or bias range"));
    }
    if let GenerationSampling::Seeded { temperature_milli, top_k, top_p_ppm, .. } = &p.sampling {
        if !(1..=100_000).contains(temperature_milli) || !(1..=1_000_000).contains(top_p_ppm)
            || top_k.is_some_and(|k| !(1..=NANBEIGE_VOCAB_SIZE).contains(&k)) {
            return Err(GenerationError::Contract("temperature, top-k or top-p"));
        }
    }
    Ok(())
}

/// Worst-case counts plus the larger of the two admitted ranked workspaces.
pub(in crate::native_engine) fn workspace_bytes() -> Result<u64, GenerationError> {
    let rows = NANBEIGE_VOCAB_SIZE as u64;
    let widest = WideTopK::workspace_bytes(NANBEIGE_VOCAB_SIZE)
        .ok_or(GenerationError::Limit("sampler accounting"))?;
    Ok(rows * size_of::<u32>() as u64 + widest.max(rows * size_of::<NucleusToken>() as u64) + 4096)
}
fn tracks_frequencies(p: &GenerationOptions) -> bool {
    p.repetition_penalty_milli != 1000 || p.presence_penalty_milli != 0 || p.frequency_penalty_milli != 0
}

// Frequency penalties need the exact count. Repetition and presence penalties
// only distinguish previously seen token IDs, including IDs in the prompt.
fn history_words(p: &GenerationOptions) -> usize {
    if p.frequency_penalty_milli != 0 {
        NANBEIGE_VOCAB_SIZE
    } else if tracks_frequencies(p) {
        NANBEIGE_VOCAB_SIZE.div_ceil(u32::BITS as usize)
    } else {
        0
    }
}

/// No policy transformation can affect the raw greedy winner at this step.
pub(super) fn neutral_greedy(p: &GenerationOptions, step: usize) -> bool {
    matches!(p.sampling, GenerationSampling::Greedy) && step >= p.min_new_tokens
        && p.banned_token_ids.is_empty() && p.logit_bias_milli.is_empty() && !tracks_frequencies(p)
}

fn wide_top_k(p: &GenerationOptions) -> usize {
    match &p.sampling {
        GenerationSampling::Seeded { top_k: Some(k), .. } if *k > MAX_TOP_K => *k,
        _ => 0,
    }
}

/// Generation binds the complete processor policy before allocating a cursor.
/// Raw model logits and result storage are accounted for by the native caller.
pub(super) fn generation_workspace_bytes(p: &GenerationOptions) -> Result<u64, GenerationError> {
    let history_bytes = (history_words(p) * size_of::<u32>()) as u64;
    let nucleus_bytes = if matches!(p.sampling, GenerationSampling::Seeded { top_k: None, .. }) {
        (NANBEIGE_VOCAB_SIZE * size_of::<NucleusToken>()) as u64
    } else { 0 };
    // The fixed allowance covers the bounded top-k heap, ranked copy and
    // at most MAX_TOP_K conditional draw rows on the stack.
    history_bytes.checked_add(nucleus_bytes)
        .and_then(|bytes| bytes.checked_add(WideTopK::workspace_bytes(wide_top_k(p))?))
        .and_then(|bytes| bytes.checked_add(4096)).ok_or(GenerationError::Limit("sampler accounting"))
}

pub(in crate::native_engine) struct Workspace {
    history: Vec<u32>, membership_only: bool,
    nucleus_rows: Vec<NucleusToken>, nucleus_max: f32, last_selected_id: Option<u32>,
    greedy_best: Option<(u32, f32)>, bounded_top: TopK, wide_top: WideTopK,
}
impl Workspace {
    pub(in crate::native_engine) fn for_generation(prompt: &[u32], p: &GenerationOptions) -> Result<Self, GenerationError> {
        let words = history_words(p);
        let membership_only = p.frequency_penalty_milli == 0 && words > 0;
        let sampled_rows = match &p.sampling {
            GenerationSampling::Seeded { top_k: None, .. } => NANBEIGE_VOCAB_SIZE,
            _ => 0,
        };
        let mut history = reserved(words)?;
        history.resize(words, 0_u32);
        let mut result = Self { history, membership_only, nucleus_rows: reserved(sampled_rows)?, nucleus_max: f32::NEG_INFINITY,
            last_selected_id: None, greedy_best: None, bounded_top: TopK::empty(),
            wide_top: WideTopK::new(wide_top_k(p)).map_err(sampler_error)? };
        for &id in prompt { result.commit(id)?; }
        Ok(result)
    }
    pub fn commit(&mut self, token: u32) -> Result<(), GenerationError> {
        if token as usize >= NANBEIGE_VOCAB_SIZE { return Err(GenerationError::InvalidLogits); }
        if self.membership_only {
            self.history[(token / u32::BITS) as usize] |= 1_u32 << (token % u32::BITS);
        } else if let Some(count) = self.history.get_mut(token as usize) {
            *count = count.checked_add(1).ok_or(GenerationError::Limit("token frequency"))?;
        }
        Ok(())
    }

    fn previous_count(&self, id: u32) -> u32 {
        if self.membership_only {
            (self.history[(id / u32::BITS) as usize] >> (id % u32::BITS)) & 1
        } else {
            self.history.get(id as usize).copied().unwrap_or(0)
        }
    }
    pub fn select_with_control<C: DecodeStepControl + ?Sized>(&mut self, raw: &[f32],
        p: &GenerationOptions, key: StableRequestKey, sample_index: u64, step: usize,
        control: &mut C) -> Result<(u32, Option<f32>), GenerationError> {
        if raw.len() != NANBEIGE_VOCAB_SIZE { return Err(GenerationError::InvalidLogits); }
        // At a neutral greedy step the raw maximum is already the full decision,
        // including the first-ID tie policy for +0.0 and -0.0.
        let (selected, maximum) = if neutral_greedy(p, step) {
            let mut best = (0_u32, f32::NEG_INFINITY);
            for (block, rows) in raw.chunks(SAMPLING_CHECKPOINT_STRIDE).enumerate() {
                checkpoint(control, step)?;
                for (offset, &logit) in rows.iter().enumerate() {
                    if !logit.is_finite() { return Err(GenerationError::InvalidLogits); }
                    if logit > best.1 {
                        best = ((block * SAMPLING_CHECKPOINT_STRIDE + offset) as u32, logit);
                    }
                }
            }
            checkpoint(control, step)?;
            best
        } else if p.capture_logprobs {
            let mut maximum = f32::NEG_INFINITY;
            let selected = self.select_processed(raw, p, key, sample_index, step, |_| true,
                |value| maximum = maximum.max(value), control)?;
            (selected, maximum)
        } else {
            let selected = self.select_processed(raw, p, key, sample_index, step, |_| true, |_| {}, control)?;
            return Ok((selected, None));
        };
        let score = p.capture_logprobs.then(|| raw_logprob(raw, selected, maximum, control, step)).transpose()?;
        Ok((selected, score))
    }
    #[cfg(test)]
    fn select(&mut self, raw: &[f32], p: &GenerationOptions, key: StableRequestKey,
        sample_index: u64, step: u64) -> Result<u32, GenerationError> {
        self.select_with_control(raw, p, key, sample_index,
            usize::try_from(step).map_err(|_| GenerationError::Limit("decode step"))?, &mut Continue)
            .map(|(token, _)| token)
    }
    /// Exact external legality intersects the existing ordered processor
    /// stack before temperature, top-k and nucleus selection. The native
    /// owner checks its full vocabulary; a smaller finite width is admitted
    /// only for the closed decoder's synthetic differential fixtures.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::native_engine) fn select_legal_with_control<F: Fn(u32) -> bool,
        C: DecodeStepControl + ?Sized>(&mut self, raw: &[f32], p: &GenerationOptions,
        key: StableRequestKey, sample_index: u64, step: usize, legal: F, control: &mut C,
    ) -> Result<u32, GenerationError> {
        if raw.is_empty() || raw.len() > NANBEIGE_VOCAB_SIZE { return Err(GenerationError::InvalidLogits); }
        self.select_processed(raw, p, key, sample_index, step, legal, |_| {}, control)
    }
    #[cfg(test)]
    fn select_legal<F: Fn(u32) -> bool>(&mut self, raw: &[f32], p: &GenerationOptions,
        key: StableRequestKey, sample_index: u64, step: u64, legal: F) -> Result<u32, GenerationError> {
        self.select_legal_with_control(raw, p, key, sample_index,
            usize::try_from(step).map_err(|_| GenerationError::Limit("decode step"))?, legal, &mut Continue)
    }
    #[allow(clippy::too_many_arguments)]
    fn select_processed<F: Fn(u32) -> bool, C: DecodeStepControl + ?Sized>(
        &mut self, raw: &[f32], p: &GenerationOptions, key: StableRequestKey,
        sample_index: u64, step: usize, legal: F, mut observe_raw: impl FnMut(f32), control: &mut C,
    ) -> Result<u32, GenerationError> {
        self.begin_legal_rows();
        let scales = processor_scales(p);
        let mut checkpoints = SamplingCheckpoints::new(control, step);
        checkpoints.checkpoint().map_err(sampler_error)?;
        for (index, &raw_logit) in raw.iter().enumerate() {
            checkpoints.visit().map_err(sampler_error)?;
            // Illegal or banned rows must not conceal a corrupt projection.
            if !raw_logit.is_finite() { return Err(GenerationError::InvalidLogits); }
            observe_raw(raw_logit);
            let id = index as u32;
            if legal(id) { self.push_processed(id, raw_logit, p, step as u64, scales)?; }
        }
        checkpoints.checkpoint().map_err(sampler_error)?;
        self.finish_legal_rows_with_control(p, key, sample_index, step, control)
    }

    /// Start one exact selected-row step using the already admitted sampler
    /// buffers. The caller must supply EVERY legal row, in original ID order,
    /// before finishing; this private seam never invents absent logits.
    pub(in crate::native_engine) fn begin_legal_rows(&mut self) {
        self.nucleus_rows.clear(); self.nucleus_max = f32::NEG_INFINITY;
        self.last_selected_id = None; self.greedy_best = None;
        self.bounded_top.clear(); self.wide_top.clear();
    }

    /// Append a bounded projection block through the SAME ordered arithmetic
    /// as the full-head path. Ordering is checked across block boundaries, so
    /// compact positions retain the original-token-ID ranking and tie rules.
    pub(in crate::native_engine) fn extend_legal_rows(&mut self, rows: &[u32], raw: &[f32],
        p: &GenerationOptions, step: u64) -> Result<(), GenerationError> {
        if rows.is_empty() || rows.len() != raw.len()
            || rows.windows(2).any(|pair| pair[0] >= pair[1])
            || self.last_selected_id.is_some_and(|last| rows[0] <= last)
            || rows.last().is_some_and(|&id| id as usize >= NANBEIGE_VOCAB_SIZE)
            || raw.iter().any(|value| !value.is_finite()) {
            return Err(GenerationError::InvalidLogits);
        }
        let scales = processor_scales(p);
        for (&id, &logit) in rows.iter().zip(raw) { self.push_processed(id, logit, p, step, scales)?; }
        self.last_selected_id = rows.last().copied();
        Ok(())
    }

    fn push_processed(&mut self, id: u32, raw_logit: f32, p: &GenerationOptions, step: u64,
        (repetition, temperature): (f64, f64))
        -> Result<(), GenerationError> {
        // Static bans cannot be overridden by bias. EOS is additionally
        // absent until the required non-EOS output count has committed.
        if p.banned_token_ids.binary_search(&id).is_ok()
            || (step < p.min_new_tokens as u64 && p.eos_token_ids.binary_search(&id).is_ok()) {
            return Ok(());
        }
        let count = self.previous_count(id);
        let mut value = f64::from(raw_logit);
        if count > 0 {
            value = if value > 0.0 { value / repetition } else { value * repetition };
            value -= f64::from(p.presence_penalty_milli) / 1000.0;
            value -= f64::from(p.frequency_penalty_milli) * f64::from(count) / 1000.0;
        }
        value += f64::from(*p.logit_bias_milli.get(&id).unwrap_or(&0)) / 1000.0;
        let processed = (value / temperature) as f32;
        if !processed.is_finite() { return Err(GenerationError::InvalidLogits); }
        if matches!(&p.sampling, GenerationSampling::Greedy) {
            // Rows arrive in ID order. Exact equality keeps the first legal ID.
            if self.greedy_best.is_none_or(|(_, best)| processed > best) {
                self.greedy_best = Some((id, processed));
            }
            return Ok(());
        }
        if let GenerationSampling::Seeded { top_k: Some(k), .. } = &p.sampling {
            if *k > MAX_TOP_K {
                self.wide_top.offer(id, processed);
                return Ok(());
            }
            return self.bounded_top.offer(id as usize, processed, *k).map_err(sampler_error);
        }
        // Keep the original ID on the row through normalization, ranking and drawing.
        self.nucleus_max = self.nucleus_max.max(processed);
        self.nucleus_rows.push(NucleusToken::unweighted(id as usize, processed));
        Ok(())
    }

    /// Select only after the complete exact legal set has been projected.
    /// No native block, cap or physical schedule enters the addressed draw.
    pub(in crate::native_engine) fn finish_legal_rows_with_control<C: DecodeStepControl + ?Sized>(
        &mut self, p: &GenerationOptions, key: StableRequestKey, sample_index: u64, step: usize,
        control: &mut C) -> Result<u32, GenerationError> {
        checkpoint(control, step)?;
        let selected = match &p.sampling {
            GenerationSampling::Greedy => return self.greedy_best.map(|(id, _)| id)
                .ok_or(GenerationError::NoLegalToken),
            GenerationSampling::Seeded { effective_seed, top_k, top_p_ppm, .. } => {
                let uniform = addressed_uniform(Seed256::from(*effective_seed), key,
                    DrawAddress::new(sample_index, step as u64, 0));
                let p = f64::from(*top_p_ppm) / 1_000_000.0;
                if top_k.is_some_and(|k| k > MAX_TOP_K) {
                    let id = self.wide_top.select(p, uniform, control, step).map_err(|error| match error {
                        SamplerError::EmptyLogits => GenerationError::NoLegalToken,
                        other => sampler_error(other),
                    })?;
                    return u32::try_from(id).map_err(|_| GenerationError::InvalidLogits);
                }
                if top_k.is_some() {
                    let ranked = self.bounded_top.ranked_copy();
                    if ranked.as_slice().is_empty() { return Err(GenerationError::NoLegalToken); }
                    let id = ranked.select_top_p_with_control(p, uniform, control, step).map_err(sampler_error)?;
                    return u32::try_from(id).map_err(|_| GenerationError::InvalidLogits);
                }
                if self.nucleus_rows.is_empty() { return Err(GenerationError::NoLegalToken); }
                sample_nucleus_rows(&mut self.nucleus_rows, self.nucleus_max, p, uniform, control, step)
                    .map_err(sampler_error)?
            }
        };
        u32::try_from(selected).map_err(|_| GenerationError::InvalidLogits)
    }
    #[cfg(test)]
    fn finish_legal_rows(&mut self, p: &GenerationOptions, key: StableRequestKey,
        sample_index: u64, step: u64) -> Result<u32, GenerationError> {
        self.finish_legal_rows_with_control(p, key, sample_index,
            usize::try_from(step).map_err(|_| GenerationError::Limit("decode step"))?, &mut Continue)
    }
}
fn processor_scales(p: &GenerationOptions) -> (f64, f64) {
    let repetition = f64::from(p.repetition_penalty_milli) / 1000.0;
    let temperature = match &p.sampling { GenerationSampling::Greedy => 1.0,
        GenerationSampling::Seeded { temperature_milli, .. } => f64::from(*temperature_milli) / 1000.0 };
    (repetition, temperature)
}
pub(super) fn sampler_error(error: SamplerError) -> GenerationError {
    match error {
        SamplerError::Allocation => GenerationError::Allocation,
        SamplerError::Cancelled(cause) => GenerationError::Cancelled(cause),
        _ => GenerationError::InvalidLogits,
    }
}
#[cfg(test)]
struct Continue;
#[cfg(test)]
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
#[cfg(test)]
fn select_uniform(logits: &[f32], top_k: Option<usize>, p: f64, u: f64) -> Result<usize, GenerationError> {
    match top_k {
        Some(k) => {
            let top = TopK::select(logits, k).map_err(sampler_error)?;
            if p == 1.0 { return top.select_uniform(u).map_err(sampler_error); }
            let restricted: Vec<_> = top.as_slice().iter().map(|token| token.logit()).collect();
            let index = Nucleus::exact_top_p(&restricted, p).and_then(|n| n.select_uniform(u)).map_err(sampler_error)?;
            Ok(top.as_slice()[index].token_id())
        }
        None => Nucleus::exact_top_p(logits, p).and_then(|n| n.select_uniform(u)).map_err(sampler_error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nucleus_with_k_disabled_does_not_silently_use_twenty_rows() {
        let logits = vec![0.0; 100];
        assert_eq!(select_uniform(&logits, None, 1.0, 0.999).unwrap(), 99);
        assert_eq!(select_uniform(&logits, Some(20), 1.0, 0.999).unwrap(), 19);
    }
    #[test]
    fn k_precedes_conditional_nucleus_and_keeps_the_crossing_token() {
        let logits = [0.0, 0.0, 0.0, 0.0];
        assert_eq!(select_uniform(&logits, Some(2), 0.6, 0.9).unwrap(), 1);
        assert_eq!(select_uniform(&logits, None, 0.6, 0.9).unwrap(), 2);
    }
    #[test]
    fn processor_order_and_minimum_eos_are_not_bypassed_by_large_bias() {
        let mut p = GenerationOptions::greedy(4, 100, 0); p.min_new_tokens = 2;
        p.banned_token_ids = vec![1]; p.logit_bias_milli.insert(1, 100000);
        p.repetition_penalty_milli = 2000; p.frequency_penalty_milli = 1000;
        let mut workspace = Workspace::for_generation(&[2, 2], &p).unwrap();
        let mut logits = vec![-100.0; NANBEIGE_VOCAB_SIZE]; logits[0] = 100.0; logits[1] = 100.0; logits[2] = 8.0; logits[3] = 3.0;
        let key = StableRequestKey::from_canonical_digest([0; 32]);
        assert_eq!(workspace.select(&logits, &p, key, 0, 0).unwrap(), 3);
        assert_eq!(workspace.select(&logits, &p, key, 0, 2).unwrap(), 0);
    }
    #[test]
    fn nonfinite_raw_rows_are_never_hidden_by_bans() {
        let mut p = GenerationOptions::greedy(1, 100, 0); p.banned_token_ids = vec![1];
        let mut logits = vec![0.0; NANBEIGE_VOCAB_SIZE]; logits[1] = f32::NAN;
        assert!(Workspace::for_generation(&[0], &p).unwrap().select(&logits, &p, StableRequestKey::from_canonical_digest([0; 32]), 0, 0).is_err());
    }
    #[test]
    fn dense_greedy_preserves_signed_zero_ties_and_scores_against_every_raw_row() {
        let key = StableRequestKey::from_canonical_digest([3; 32]);
        let mut p = GenerationOptions::greedy(4, 1024, 0);
        p.capture_logprobs = true;
        let mut logits = vec![-12.0; NANBEIGE_VOCAB_SIZE];
        logits[SAMPLING_CHECKPOINT_STRIDE - 1] = -0.0;
        logits[SAMPLING_CHECKPOINT_STRIDE] = 0.0;
        let mut work = Workspace::for_generation(&[], &p).unwrap();
        let (token, score) = work.select_with_control(&logits, &p, key, 0, 0, &mut Continue).unwrap();
        assert_eq!(token as usize, SAMPLING_CHECKPOINT_STRIDE - 1);
        assert_eq!(token, work.select_legal(&logits, &p, key, 0, 0, |_| true).unwrap());
        let denominator: f64 = logits.iter().map(|&x| f64::from(x).exp()).sum();
        assert_eq!(score.unwrap().to_bits(), (-denominator.ln() as f32).to_bits());

        // The raw maximum is now banned. It must still own the normalization pivot.
        logits[0] = 1000.0;
        p.banned_token_ids = vec![0];
        let (same_token, score) = work.select_with_control(&logits, &p, key, 0, 0, &mut Continue).unwrap();
        assert_eq!(token, same_token);
        assert_eq!(score.unwrap().to_bits(), (-1000.0_f32).to_bits());
        p.banned_token_ids.clear();
        *logits.last_mut().unwrap() = f32::INFINITY;
        assert!(matches!(work.select_with_control(&logits, &p, key, 0, 0, &mut Continue),
            Err(GenerationError::InvalidLogits)));
    }
    #[test]
    fn universal_external_legality_preserves_the_existing_processor_stack() {
        let mut p = GenerationOptions::greedy(4, 100, 0);
        p.banned_token_ids = vec![1]; p.min_new_tokens = 1;
        p.repetition_penalty_milli = 1500; p.presence_penalty_milli = 200;
        p.frequency_penalty_milli = 100; p.logit_bias_milli.insert(3, 750);
        let mut logits = vec![-100.0; NANBEIGE_VOCAB_SIZE];
        logits[..5].copy_from_slice(&[4.0, 100.0, 3.0, 2.0, 1.0]);
        let key = StableRequestKey::from_canonical_digest([7; 32]);
        for sampling in [GenerationSampling::Greedy, GenerationSampling::Seeded {
            effective_seed: [11; 32], temperature_milli: 700, top_k: Some(3), top_p_ppm: 900_000,
        }, GenerationSampling::Seeded {
            effective_seed: [11; 32], temperature_milli: 1200, top_k: None, top_p_ppm: 800_000,
        }] {
            p.sampling = sampling;
            for step in 0..3 {
                let mut ordinary = Workspace::for_generation(&[2, 2], &p).unwrap();
                let mut masked = Workspace::for_generation(&[2, 2], &p).unwrap();
                assert_eq!(ordinary.select(&logits, &p, key, 8, step).unwrap(),
                    masked.select_legal(&logits, &p, key, 8, step, |_| true).unwrap());
            }
        }
    }
    #[test]
    fn selected_blocks_reuse_bit_exact_processor_order_and_original_id_draws() {
        let mut p = GenerationOptions::greedy(4, 100, 0);
        p.min_new_tokens = 1; p.banned_token_ids = vec![1, 9];
        p.repetition_penalty_milli = 1357; p.presence_penalty_milli = -217;
        p.frequency_penalty_milli = 399; p.logit_bias_milli.insert(7, 1319);
        let raw = [2.0, 999.0, -0.0, 0.0, -2.75, 1.25, 8.0, -1.0, -17.125, 999.0,
            f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 3.5, 0.75, -4.125, 0.25];
        let rows = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 13, 15];
        let key = StableRequestKey::from_canonical_digest([29; 32]);
        for sampling in [GenerationSampling::Greedy, GenerationSampling::Seeded {
            effective_seed: [61; 32], temperature_milli: 719, top_k: Some(4), top_p_ppm: 611_111,
        }, GenerationSampling::Seeded {
            effective_seed: [61; 32], temperature_milli: 1317, top_k: None, top_p_ppm: 1_000_000,
        }, GenerationSampling::Seeded {
            effective_seed: [61; 32], temperature_milli: 100_000, top_k: None, top_p_ppm: 700_001,
        }] {
            p.sampling = sampling;
            for step in 0..3 { for sample in 0..8 { for block in [1, 3, 8, rows.len()] {
                let mut dense = Workspace::for_generation(&[2, 2, 3, 7, 7, 7, 11], &p).unwrap();
                let expected = dense.select_legal(&raw, &p, key, sample, step,
                    |id| rows.binary_search(&id).is_ok()).unwrap();
                let mut selected = Workspace::for_generation(&[2, 2, 3, 7, 7, 7, 11], &p).unwrap();
                let capacities = (selected.nucleus_rows.capacity(), selected.history.capacity());
                selected.begin_legal_rows();
                for ids in rows.chunks(block) {
                    let logits: Vec<_> = ids.iter().map(|&id| raw[id as usize]).collect();
                    selected.extend_legal_rows(ids, &logits, &p, step).unwrap();
                }
                assert_eq!(selected.finish_legal_rows(&p, key, sample, step).unwrap(), expected);
                for (a, b) in selected.nucleus_rows.iter().zip(&dense.nucleus_rows) {
                    assert_eq!(a.token().token_id(), b.token().token_id());
                    assert_eq!(a.token().logit().to_bits(), b.token().logit().to_bits());
                    assert_eq!(a.probability().to_bits(), b.probability().to_bits());
                }
                assert_eq!(selected.nucleus_rows.len(), dense.nucleus_rows.len());
                assert_eq!((selected.nucleus_rows.capacity(), selected.history.capacity()), capacities);
            } } }
        }
    }
    #[test]
    fn selected_blocks_refuse_duplicates_reordering_shape_and_nonfinite_rows() {
        let p = GenerationOptions::greedy(2, 100, 0);
        let key = StableRequestKey::from_canonical_digest([0; 32]);
        let cases: &[(&[u32], &[f32])] = &[
            (&[], &[]), (&[2], &[]), (&[2, 2], &[1.0, 1.0]), (&[3, 2], &[1.0, 1.0]),
            (&[NANBEIGE_VOCAB_SIZE as u32], &[1.0]), (&[2], &[f32::NAN]),
            (&[2], &[f32::INFINITY]), (&[2], &[f32::NEG_INFINITY]),
        ];
        for &(ids, raw) in cases {
            let mut workspace = Workspace::for_generation(&[], &p).unwrap();
            workspace.begin_legal_rows();
            assert!(matches!(workspace.extend_legal_rows(ids, raw, &p, 0), Err(GenerationError::InvalidLogits)));
        }
        let mut workspace = Workspace::for_generation(&[], &p).unwrap();
        workspace.begin_legal_rows();
        assert!(matches!(workspace.finish_legal_rows(&p, key, 0, 0), Err(GenerationError::NoLegalToken)));
        workspace.extend_legal_rows(&[2, 4], &[1.0, 1.0], &p, 0).unwrap();
        assert!(workspace.extend_legal_rows(&[4, 5], &[1.0, 1.0], &p, 0).is_err());
        assert!(workspace.extend_legal_rows(&[3], &[1.0], &p, 0).is_err());
        workspace.begin_legal_rows();
        workspace.extend_legal_rows(&[1], &[1.0], &p, 0).unwrap();
        assert_eq!(workspace.finish_legal_rows(&p, key, 0, 0).unwrap(), 1);
    }

    #[test]
    fn processor_visits_are_bounded_even_when_every_row_is_illegal() {
        use std::cell::Cell;
        use crate::native_engine::sampler::SAMPLING_CHECKPOINT_STRIDE;
        struct Stop<'a> { visits: &'a Cell<usize>, cause: DecodeCancellationKind }
        impl DecodeStepControl for Stop<'_> {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                (self.visits.get() >= SAMPLING_CHECKPOINT_STRIDE).then_some(self.cause)
            }
        }
        let p = GenerationOptions::greedy(2, 100, 0);
        let key = StableRequestKey::from_canonical_digest([13; 32]);
        for cause in super::super::tests::CANCELLATION_KINDS {
            let visits = Cell::new(0);
            let mut control = Stop { visits: &visits, cause };
            let mut workspace = Workspace::for_generation(&[], &p).unwrap();
            let result = workspace.select_legal_with_control(&vec![0.0; 1025], &p, key, 0, 7,
                |_| { visits.set(visits.get() + 1); false }, &mut control);
            assert!(matches!(result, Err(GenerationError::Cancelled(actual)) if actual == cause));
            assert_eq!(visits.get(), SAMPLING_CHECKPOINT_STRIDE);
            assert!(workspace.nucleus_rows.is_empty());
        }
    }

    #[test]
    fn full_nucleus_reuses_its_reservation_across_sparse_rows_and_cancelled_draws() {
        let seed = [37; 32];
        let key = StableRequestKey::from_canonical_digest([91; 32]);
        let mut p = GenerationOptions::greedy(2, 100, 0);
        p.sampling = GenerationSampling::Seeded { effective_seed: seed, temperature_milli: 1000,
            top_k: None, top_p_ppm: 830_000 };
        let bytes = (NANBEIGE_VOCAB_SIZE * size_of::<NucleusToken>()) as u64 + 4096;
        assert_eq!(generation_workspace_bytes(&p).unwrap(), bytes);
        assert!(p.validate(GenerationLimits { max_sampler_bytes: bytes - 1, ..Default::default() }).is_err());
        let mut ws = Workspace::for_generation(&[], &p).unwrap();
        let allocation = ws.nucleus_rows.as_ptr();
        let ids: Vec<u32> = (0..1025).map(|i| 2 * i + 7).collect();
        let raw: Vec<_> = ids.iter().map(|id| ((*id * 7) % 13) as f32 - 6.0).collect();

        struct Deadline(usize);
        impl DecodeStepControl for Deadline {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                self.0 -= 1;
                (self.0 == 0).then_some(DecodeCancellationKind::Deadline)
            }
        }
        ws.begin_legal_rows();
        ws.extend_legal_rows(&ids, &raw, &p, 0).unwrap();
        assert!(matches!(ws.finish_legal_rows_with_control(&p, key, 0, 0, &mut Deadline(4)),
            Err(GenerationError::Cancelled(DecodeCancellationKind::Deadline))));

        for length in [3, ids.len(), 1, 257] {
            let reference = Nucleus::exact_top_p(&raw[..length], 0.83).unwrap();
            for sample in 0..12 {
                ws.begin_legal_rows();
                ws.extend_legal_rows(&ids[..length], &raw[..length], &p, 0).unwrap();
                let uniform = addressed_uniform(Seed256::from(seed), key, DrawAddress::new(sample, 0, 0));
                assert_eq!(ws.finish_legal_rows(&p, key, sample, 0).unwrap(),
                    ids[reference.select_uniform(uniform).unwrap()]);
                assert_eq!(ws.nucleus_rows.as_ptr(), allocation);
            }
        }
    }

    #[test]
    fn bounded_top_k_matches_dense_selection_over_filtered_original_ids() {
        let raw: Vec<_> = (0..769).map(|i| ((i * 37) % 19) as f32 - 8.0).collect();
        let allowed: Vec<_> = (0..raw.len()).filter(|id| id % 3 != 0).collect();
        let compact: Vec<_> = allowed.iter().map(|&id| raw[id]).collect();
        let key = StableRequestKey::from_canonical_digest([47; 32]);
        let seed = [23; 32];
        for k in [1, 7, MAX_TOP_K] { for top_p_ppm in [300_000, 950_000, 1_000_000] {
            let mut p = GenerationOptions::greedy(2, 100, 0);
            p.sampling = GenerationSampling::Seeded {
                effective_seed: seed, temperature_milli: 1000, top_k: Some(k), top_p_ppm,
            };
            let mut workspace = Workspace::for_generation(&[], &p).unwrap();
            assert_eq!(generation_workspace_bytes(&p).unwrap(), 4096);
            for sample in 0..32 {
                let u = addressed_uniform(Seed256::from(seed), key, DrawAddress::new(sample, 0, 0));
                let index = select_uniform(&compact, Some(k), f64::from(top_p_ppm) / 1_000_000.0, u).unwrap();
                let winner = workspace.select_legal(&raw, &p, key, sample, 0, |id| id % 3 != 0).unwrap();
                assert_eq!(winner as usize, allowed[index]);
            }
            assert_eq!(workspace.nucleus_rows.capacity(), 0);
        } }
    }

    #[test]
    fn wide_top_k_matches_sorted_legal_rows_and_its_admission_quote() {
        let raw: Vec<_> = (0..511).map(|i| ((i * 31) % 13) as f32 - 6.0).collect();
        let seed = [37; 32];
        let key = StableRequestKey::from_canonical_digest([2; 32]);
        for k in [21, 64, 512, NANBEIGE_VOCAB_SIZE] {
            let mut ranked: Vec<_> = (0..raw.len()).filter(|i| i % 3 != 1).collect();
            ranked.sort_unstable_by(|&a, &b| raw[b].total_cmp(&raw[a]).then(a.cmp(&b)));
            ranked.truncate(k);
            let logits: Vec<_> = ranked.iter().map(|&id| raw[id]).collect();
            for ppm in [1, 730_000, 1_000_000] {
                let mut options = GenerationOptions::greedy(1, 10, 0);
                options.sampling = GenerationSampling::Seeded { effective_seed: seed,
                    temperature_milli: 1000, top_k: Some(k), top_p_ppm: ppm };
                let bytes = generation_workspace_bytes(&options).unwrap();
                assert_eq!(bytes, 4096 + WideTopK::workspace_bytes(k).unwrap());
                assert!(bytes <= workspace_bytes().unwrap());
                assert!(options.validate(GenerationLimits { max_sampler_bytes: bytes, ..Default::default() }).is_ok());
                assert!(options.validate(GenerationLimits { max_sampler_bytes: bytes - 1, ..Default::default() }).is_err());
                let mut ws = Workspace::for_generation(&[], &options).unwrap();
                let nucleus = Nucleus::exact_top_p(&logits, f64::from(ppm) / 1_000_000.0).unwrap();
                for sample in 0..16 {
                    let u = addressed_uniform(Seed256::from(seed), key, DrawAddress::new(sample, 0, 0));
                    // With p=1 the frozen top-k path uses normalized weights
                    // directly. For p<1 it renormalizes the retained nucleus.
                    let index = if ppm == 1_000_000 {
                        let mut mass = 0.0;
                        nucleus.as_slice().iter().position(|entry| {
                            mass += entry.probability();
                            u < mass
                        }).unwrap_or(ranked.len() - 1)
                    } else {
                        nucleus.select_uniform(u).unwrap()
                    };
                    let actual = ws.select_legal(&raw, &options, key, sample, 0, |id| id % 3 != 1).unwrap();
                    assert_eq!(actual as usize, ranked[index]);
                }
                assert!(matches!(ws.select_legal(&raw, &options, key, 0, 0, |_| false), Err(GenerationError::NoLegalToken)));
            }
        }
    }

    #[test]
    fn greedy_workspace_tracks_only_active_penalties_and_retains_the_first_legal_maximum() {
        let mut p = GenerationOptions::greedy(2, 100, 0);
        p.banned_token_ids = vec![0];
        let key = StableRequestKey::from_canonical_digest([0; 32]);
        let raw = [100.0, 3.0, 3.0, -1.0];
        for (penalty, expected, count_rows) in [(1000, 1, 0), (2000, 2, NANBEIGE_VOCAB_SIZE.div_ceil(32))] {
            p.repetition_penalty_milli = penalty;
            let mut workspace = Workspace::for_generation(&[1], &p).unwrap();
            let expected_bytes = (count_rows * size_of::<u32>()) as u64 + 4096;
            assert_eq!(generation_workspace_bytes(&p).unwrap(), expected_bytes);
            assert!(p.validate(GenerationLimits { max_sampler_bytes: expected_bytes, ..Default::default() }).is_ok());
            assert!(p.validate(GenerationLimits { max_sampler_bytes: expected_bytes - 1, ..Default::default() }).is_err());
            assert_eq!(workspace.select_legal(&raw, &p, key, 0, 0, |_| true).unwrap(), expected);
            assert_eq!(workspace.nucleus_rows.capacity(), 0);
            assert_eq!(workspace.history.len(), count_rows);
            assert!(workspace.commit(NANBEIGE_VOCAB_SIZE as u32).is_err());
        }
    }

    #[test]
    fn history_tracks_prompt_and_generated_tokens_at_word_and_vocabulary_boundaries() {
        let ids = [0, 31, 32, 63, 64, NANBEIGE_VOCAB_SIZE as u32 - 1];
        for (presence, frequency, words) in [(0, 0, 0), (-250, 0, NANBEIGE_VOCAB_SIZE.div_ceil(32)),
            (0, 250, NANBEIGE_VOCAB_SIZE), (250, -250, NANBEIGE_VOCAB_SIZE)] {
            let mut p = GenerationOptions::greedy(16, 100, 1);
            p.presence_penalty_milli = presence;
            p.frequency_penalty_milli = frequency;
            let mut work = Workspace::for_generation(&ids[..3], &p).unwrap();
            assert_eq!(work.history.len(), words);
            for &id in &ids { work.commit(id).unwrap(); }
            for (i, &id) in ids.iter().enumerate() {
                let expected = if words == 0 { 0 } else if frequency != 0 && i < 3 { 2 } else { 1 };
                assert_eq!(work.previous_count(id), expected);
            }
            for id in [2, 30, 33, 62, 65, NANBEIGE_VOCAB_SIZE as u32 - 2] {
                assert_eq!(work.previous_count(id), 0);
            }
            let bytes = (words * size_of::<u32>()) as u64 + 4096;
            assert_eq!(generation_workspace_bytes(&p).unwrap(), bytes);
        }
    }

    #[test]
    fn sampler_allocation_and_cancellation_are_not_flattened_to_invalid_logits() {
        assert!(matches!(sampler_error(SamplerError::Allocation), GenerationError::Allocation));
        for cause in super::super::tests::CANCELLATION_KINDS {
            assert!(matches!(sampler_error(SamplerError::Cancelled(cause)),
                GenerationError::Cancelled(actual) if actual == cause));
        }
    }
}
