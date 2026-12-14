//! Prefix reuse must preserve the existing cursor's complete observable
//! semantics while removing only already executed prompt positions.

use super::*;
use super::super::prefix::check_prefix_bounds;

struct PrefixModel { inner: Model, positions: usize }
impl PrefixModel {
    fn new(positions: usize, preferred: &[u32]) -> Self {
        Self { inner: Model::new(preferred), positions }
    }
}
impl Driver for PrefixModel {
    type Control = Control;
    fn control(&mut self) -> &mut Control { &mut self.inner.control }
    fn append(&mut self, token: u32) -> Result<(), Int8GenerationError> { self.inner.append(token) }
    fn logits(&mut self) -> Result<Vec<f32>, Int8GenerationError> { self.inner.logits() }
    fn work(&self) -> Int8Work {
        let mut work = Int8Work::for_sequence(self.positions, self.inner.tokens.len(),
            self.inner.heads * NANBEIGE_VOCAB_SIZE).unwrap();
        if self.inner.forged_work { work.attention_pairs += 1; }
        work
    }
    fn abort(&mut self) { self.inner.abort(); }
}

fn same_sequence(cold: &Int8GenerationRun, reused: &Int8GenerationRun, positions: usize) {
    let mut expected = cold.sequence.clone();
    expected.execution = INT8_PREFIX_GENERATION_VERSION.to_owned();
    expected.native_work.forward_positions -= positions as u64;
    assert_eq!(serde_json::to_value(&expected).unwrap(), serde_json::to_value(&reused.sequence).unwrap());
    let saved = Int8Work::for_sequence(0, positions, 0).unwrap();
    assert_eq!(cold.model_work.forward_positions, saved.forward_positions + reused.model_work.forward_positions);
    assert_eq!(cold.model_work.attention_pairs, saved.attention_pairs + reused.model_work.attention_pairs);
    assert_eq!(cold.model_work.projected_logits, reused.model_work.projected_logits);
    assert_eq!(cold.model_work.projections.dot_products,
        saved.projections.dot_products + reused.model_work.projections.dot_products);
    assert_eq!(cold.model_work.projections.multiply_accumulates,
        saved.projections.multiply_accumulates + reused.model_work.projections.multiply_accumulates);
}

#[test]
fn empty_and_nonempty_prompt_suffixes_preserve_eos_scores_and_stream_bytes() {
    let mut options = GenerationOptions::greedy(5, 100, 0);
    options.min_new_tokens = 1;
    options.capture_logprobs = true;
    let p = plan(options);
    let mut cold_model = Model::new(&[1, 0]);
    let mut cold_sink = Sink::default();
    let cold = p.drive(&Decoder, 17, &mut cold_sink, &mut cold_model).unwrap();
    for positions in 1..=3 {
        let mut model = PrefixModel::new(positions, &[1, 0]);
        let mut sink = Sink::default();
        let reused = p.drive_from_prefix(positions, &Decoder, 17, &mut sink, &mut model).unwrap();
        same_sequence(&cold, &reused, positions);
        assert_eq!(model.inner.tokens, cold_model.tokens[positions..]);
        assert_eq!(serde_json::to_value(&sink.0).unwrap(), serde_json::to_value(&cold_sink.0).unwrap());
        assert_eq!(reused.sequence.token_logprobs.as_ref().unwrap().len(), 2);
        assert!(!model.inner.aborted);
    }
}

#[test]
fn fully_retained_single_decision_executes_no_private_forward_or_feedback() {
    let p = plan(GenerationOptions::greedy(1, 100, 0));
    for token in [0, 1] {
        let mut model = PrefixModel::new(3, &[token]);
        let run = p.drive_from_prefix(3, &Decoder, 1, &mut Discard, &mut model).unwrap();
        assert!(model.inner.tokens.is_empty());
        assert_eq!(model.inner.heads, 1);
        assert_eq!(run.model_work, Int8Work::for_sequence(3, 0, NANBEIGE_VOCAB_SIZE).unwrap());
        assert_eq!(run.sequence.native_work.forward_positions, 0);
        assert_eq!(run.sequence.token_ids, [token]);
    }
}

#[test]
fn retained_prompt_is_still_in_repetition_and_frequency_history() {
    let mut options = GenerationOptions::greedy(2, 100, 0);
    options.presence_penalty_milli = 3000;
    options.frequency_penalty_milli = 2000;
    options.repetition_penalty_milli = 1500;
    let p = plan(options);
    let mut cold_model = Model::new(&[1]); cold_model.flat = true;
    let cold = p.drive(&Decoder, 1, &mut Discard, &mut cold_model).unwrap();
    for positions in [1, 3] {
        let mut model = PrefixModel::new(positions, &[1]); model.inner.flat = true;
        let reused = p.drive_from_prefix(positions, &Decoder, 1, &mut Discard, &mut model).unwrap();
        same_sequence(&cold, &reused, positions);
        assert!(reused.sequence.token_ids.iter().all(|id| ![5, 6, 7].contains(id)));
    }
}

#[test]
fn addressed_samples_and_full_vocabulary_logprobs_equal_cold_across_prefix_lengths() {
    for top_k in [Some(20), None] {
        let mut options = GenerationOptions::greedy(5, 100, 0);
        options.banned_token_ids = vec![0];
        options.capture_logprobs = true;
        options.frequency_penalty_milli = 1000;
        options.sampling = GenerationSampling::Seeded { effective_seed: [19; 32],
            temperature_milli: 800, top_k, top_p_ppm: 950_000 };
        let p = plan(options);
        let mut cold_model = Model::new(&[1]); cold_model.flat = true;
        let cold = p.drive(&Decoder, 9, &mut Discard, &mut cold_model).unwrap();
        for positions in [1, 2, 3] {
            let mut model = PrefixModel::new(positions, &[1]); model.inner.flat = true;
            let reused = p.drive_from_prefix(positions, &Decoder, 9, &mut Discard, &mut model).unwrap();
            same_sequence(&cold, &reused, positions);
            assert_eq!(reused.sequence.native_work.sampled_steps, 5);
        }
    }
}

#[test]
fn exact_suffix_and_byte_limit_stops_do_not_refeed_terminal_proposals() {
    for byte_limit in [false, true] {
        let mut options = GenerationOptions::greedy(5, if byte_limit { 1 } else { 100 }, 0);
        if !byte_limit { options.stop_suffixes = vec![b"bc".to_vec()]; }
        let p = plan(options);
        let mut cold_model = Model::new(&[1, 2]);
        let cold = p.drive(&Decoder, 1, &mut Discard, &mut cold_model).unwrap();
        for positions in [1, 3] {
            let mut model = PrefixModel::new(positions, &[1, 2]);
            let reused = p.drive_from_prefix(positions, &Decoder, 1, &mut Discard, &mut model).unwrap();
            same_sequence(&cold, &reused, positions);
            assert_eq!(model.inner.tokens, cold_model.tokens[positions..]);
        }
    }
}

#[test]
fn exact_prefix_tokens_and_length_are_checked_before_native_entry() {
    let p = plan(GenerationOptions::greedy(2, 100, 0));
    for tokens in [vec![], vec![5, 6, 7, 8], vec![6], vec![5, 8], vec![5, 6, 8]] {
        assert!(p.check_prefix_tokens(&tokens, &mut Control::default()).is_err());
    }
    for tokens in [&[5][..], &[5, 6], &[5, 6, 7]] {
        p.check_prefix_tokens(tokens, &mut Control::default()).unwrap();
    }
    for positions in [0, 4, usize::MAX] { assert!(p.prefix_work(positions).is_err()); }
}

#[test]
fn canonical_prefix_authority_reuses_samples_but_refuses_a_changed_full_prompt() {
    use crate::native_engine::{prefix::{PrefixInput, PrefixKey, PrefixMask,
        PrefixNamespace, PrefixRoute, PrefixTokenRole}, simd::Int8Kernel};
    let original = plan(GenerationOptions::greedy(2, 100, 0));
    let namespace = PrefixNamespace::new([9; 32]);
    let input = PrefixInput { namespace: &namespace, tokens: &[5, 6],
        roles: &[PrefixTokenRole::GlobalPolicy, PrefixTokenRole::TaskInstruction], mask: PrefixMask::Causal };
    let route = PrefixRoute::strict_int8(Int8Kernel::scalar());
    let key = PrefixKey::for_prefill(original.execution_identity(), route, input, 2,
        &mut Control::default()).unwrap();
    let mut options = GenerationOptions::greedy(4, 100, 0);
    options.sampling = GenerationSampling::Seeded { effective_seed: [21; 32],
        temperature_milli: 900, top_k: Some(20), top_p_ppm: 950_000 };
    let sample = Int8GenerationPlan::compile(vec![5, 6, 7], options, identity(),
        "another-item", 42, GenerationLimits::default()).unwrap();
    key.check(sample.execution_identity(), route, input, 6, &mut Control::default()).unwrap();
    let changed = Int8GenerationPlan::compile(vec![5, 6, 8], original.options().clone(),
        identity(), "stable-item", 0, GenerationLimits::default()).unwrap();
    // Leading tokens still match; full plan authority must independently fail.
    changed.check_prefix_tokens(input.tokens, &mut Control::default()).unwrap();
    assert!(key.check(changed.execution_identity(), route, input, 6, &mut Control::default()).is_err());
}

#[test]
fn every_private_capacity_memory_and_work_axis_is_admitted_without_recharging_shared_kv() {
    let p = plan(GenerationOptions::greedy(4, 100, 0));
    let work = p.prefix_work(3).unwrap();
    let private = 3 * KV_BYTES_PER_TOKEN as u64;
    let budget = Int8PrefixGenerationBudget { native: Int8RunBudget::exact(work),
        max_private_kv_bytes: private, max_sampler_bytes: p.sampler_bytes() };
    check_prefix_bounds(work, p.sampler_bytes(), 3, 6, private, budget).unwrap();
    assert!(check_prefix_bounds(work, p.sampler_bytes(), 3, 5, private, budget).is_err());
    assert!(check_prefix_bounds(work, p.sampler_bytes(), 7, 6, private, budget).is_err());
    for axis in 0..6 {
        let mut short = budget;
        match axis {
            0 => short.native.max_forward_positions -= 1,
            1 => short.native.max_attention_pairs -= 1,
            2 => short.native.max_projection_work.dot_products -= 1,
            3 => short.native.max_projection_work.multiply_accumulates -= 1,
            4 => short.max_private_kv_bytes -= 1,
            _ => short.max_sampler_bytes -= 1,
        }
        assert!(check_prefix_bounds(work, p.sampler_bytes(), 3, 6, private, short).is_err());
    }
    let empty = plan(GenerationOptions::greedy(1, 100, 0));
    let work = empty.prefix_work(3).unwrap();
    check_prefix_bounds(work, empty.sampler_bytes(), 3, 3, 0,
        Int8PrefixGenerationBudget { native: Int8RunBudget::exact(work), max_private_kv_bytes: 0,
            max_sampler_bytes: empty.sampler_bytes() }).unwrap();
}

#[test]
fn all_cancellation_causes_survive_prefix_projection_decode_and_delivery() {
    let p = plan(GenerationOptions::greedy(1, 1, 0));
    for cause in CANCELLATION_KINDS {
        for positions in [1, 3] {
            for decoder_stop in [false, true] {
                let mut model = PrefixModel::new(positions, &[1]);
                let signal = model.inner.control.boundary.clone();
                let error = if decoder_stop {
                    p.drive_from_prefix(positions, &CancellingDecoder { signal, cause, bytes: b"bb".to_vec() },
                        1, &mut Discard, &mut model).err().unwrap()
                } else {
                    let mut sink = CancellingSink { signal, cause, events: Vec::new() };
                    let error = p.drive_from_prefix(positions, &Decoder, 1, &mut sink, &mut model).err().unwrap();
                    assert_eq!(sink.events.len(), 1);
                    error
                };
                assert_eq!(error.cancellation(), Some(cause));
                assert!(model.inner.aborted);
                assert_eq!(model.inner.heads, 1);
                assert_eq!(model.inner.tokens, [5, 6, 7][positions..]);
            }
        }
    }
}

#[test]
fn early_stop_bad_logits_failed_native_and_forged_offset_never_succeed() {
    let p = plan(GenerationOptions::greedy(3, 100, 0));
    for failure in 0..4 {
        let mut model = PrefixModel::new(3, &[1]);
        match failure {
            0 => model.inner.control.stop_token = Some(0),
            1 => model.inner.corrupt = true,
            2 => model.inner.fail_append = Some(0),
            _ => model.inner.forged_work = true,
        }
        assert!(p.drive_from_prefix(3, &Decoder, 1, &mut Discard, &mut model).is_err());
        assert!(model.inner.aborted);
        if failure == 0 { assert_eq!(model.inner.heads, 0); }
    }
}

#[test]
fn transferred_plan_payload_prices_spare_prompt_option_and_identity_capacity() {
    let p = plan(GenerationOptions::greedy(2, 100, 0));
    let mut larger = plan(GenerationOptions::greedy(2, 100, 0));
    let before = p.retained_payload_bytes().unwrap();
    larger.plan.prompt.reserve(100);
    larger.plan.options.eos_token_ids.reserve(20);
    larger.plan.identity.source_revision.reserve(100);
    assert!(larger.retained_payload_bytes().unwrap() >= before + 4 * 100);
    assert_eq!(p.prefix_work(1).unwrap(), Int8Work::for_sequence(1, 3, 2 * NANBEIGE_VOCAB_SIZE).unwrap());
}
