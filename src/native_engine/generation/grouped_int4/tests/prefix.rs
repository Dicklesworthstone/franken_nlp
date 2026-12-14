//! Cold-versus-retained cursor definitions use synthetic logits only.
//! Genuine model parity remains a separate controller-owned validation gate.

use super::*;
use super::super::prefix::check_prefix_bounds;

struct PrefixModel { inner: Model, positions: usize, width: usize }
impl PrefixModel {
    fn new(positions: usize, preferred: &[u32]) -> Self {
        Self { inner: Model::new(preferred), positions, width: 127 }
    }
}
impl Driver for PrefixModel {
    type Control = Control;
    fn control(&mut self) -> &mut Control { &mut self.inner.control }
    fn append(&mut self, token: u32) -> Result<(), Int4GenerationError> { self.inner.append(token) }
    fn logits(&mut self) -> Result<Vec<f32>, Int4GenerationError> { self.inner.logits() }
    fn work(&self) -> Int4Work {
        let mut work = Int4Work::for_sequence(self.width, self.positions, self.inner.tokens.len(),
            self.inner.heads * NANBEIGE_VOCAB_SIZE).unwrap();
        if self.inner.forged { work.projections.dot_products += 1; }
        work
    }
    fn abort(&mut self) { self.inner.abort(); }
}

fn same_sequence(cold: &Int4GenerationRun, reused: &Int4GenerationRun, positions: usize) {
    let mut expected = cold.sequence.clone();
    expected.execution = INT4_PREFIX_GENERATION_VERSION.to_owned();
    expected.native_work.forward_positions -= positions as u64;
    assert_eq!(serde_json::to_value(&expected).unwrap(), serde_json::to_value(&reused.sequence).unwrap());
    let prepared = Int4Work::for_sequence(127, 0, positions, 0).unwrap();
    assert_eq!(cold.model_work.forward_positions, prepared.forward_positions + reused.model_work.forward_positions);
    assert_eq!(cold.model_work.attention_pairs, prepared.attention_pairs + reused.model_work.attention_pairs);
    assert_eq!(cold.model_work.projected_logits, reused.model_work.projected_logits);
    assert_eq!(cold.model_work.projections.dot_products,
        prepared.projections.dot_products + reused.model_work.projections.dot_products);
    assert_eq!(cold.model_work.projections.multiply_accumulates,
        prepared.projections.multiply_accumulates + reused.model_work.projections.multiply_accumulates);
}

#[test]
fn retained_prompt_suffixes_preserve_eos_scores_and_stream_events() {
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
fn complete_prompt_single_decision_has_no_private_forward_or_feedback() {
    let p = plan(GenerationOptions::greedy(1, 100, 0));
    for token in [0, 1] {
        let mut model = PrefixModel::new(3, &[token]);
        let run = p.drive_from_prefix(3, &Decoder, 1, &mut Discard, &mut model).unwrap();
        assert!(model.inner.tokens.is_empty());
        assert_eq!(model.inner.heads, 1);
        assert_eq!(run.model_work, Int4Work::for_sequence(127, 3, 0, NANBEIGE_VOCAB_SIZE).unwrap());
        assert_eq!(run.sequence.native_work.forward_positions, 0);
        assert_eq!(run.sequence.token_ids, [token]);
    }
}

#[test]
fn retained_tokens_stay_in_complete_repetition_presence_and_frequency_history() {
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
fn addressed_draws_and_full_vocabulary_scores_equal_cold_at_every_prefix_length() {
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
fn byte_and_suffix_stops_do_not_refeed_terminal_proposals() {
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
fn exact_leading_tokens_and_retained_length_are_required_before_native_entry() {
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
fn canonical_prefix_reuses_samples_but_never_a_changed_complete_prompt_or_group() {
    use crate::native_engine::{int4::PackedInt4Kernel,
        prefix::{PrefixInput, PrefixKey, PrefixMask, PrefixNamespace, PrefixRoute, PrefixTokenRole}};
    let original = plan(GenerationOptions::greedy(2, 100, 0));
    let namespace = PrefixNamespace::new([9; 32]);
    let input = PrefixInput { namespace: &namespace, tokens: &[5, 6],
        roles: &[PrefixTokenRole::GlobalPolicy, PrefixTokenRole::TaskInstruction], mask: PrefixMask::Causal };
    let route = PrefixRoute::strict_int4(127, PackedInt4Kernel::scalar()).unwrap();
    let key = PrefixKey::for_prefill(original.execution_identity(), route, input, 2,
        &mut Control::default()).unwrap();
    let mut options = GenerationOptions::greedy(4, 100, 0);
    options.sampling = GenerationSampling::Seeded { effective_seed: [21; 32],
        temperature_milli: 900, top_k: Some(20), top_p_ppm: 950_000 };
    let sample = Int4GenerationPlan::compile(vec![5, 6, 7], options, identity(127), 127,
        "another-item", 42, GenerationLimits::default()).unwrap();
    key.check(sample.execution_identity(), route, input, 6, &mut Control::default()).unwrap();
    let changed = Int4GenerationPlan::compile(vec![5, 6, 8], original.options().clone(),
        identity(127), 127, "stable-item", 0, GenerationLimits::default()).unwrap();
    changed.check_prefix_tokens(input.tokens, &mut Control::default()).unwrap();
    assert!(key.check(changed.execution_identity(), route, input, 6, &mut Control::default()).is_err());
    let other_group = PrefixRoute::strict_int4(128, PackedInt4Kernel::scalar()).unwrap();
    assert!(key.check(original.execution_identity(), other_group, input, 6, &mut Control::default()).is_err());
    let other_namespace = PrefixNamespace::new([8; 32]);
    let swapped_namespace = PrefixInput { namespace: &other_namespace, ..input };
    let swapped_roles = PrefixInput { roles: &[PrefixTokenRole::TaskInstruction, PrefixTokenRole::GlobalPolicy], ..input };
    for swapped in [swapped_namespace, swapped_roles] {
        assert!(key.check(original.execution_identity(), route, swapped, 6, &mut Control::default()).is_err());
    }
}

#[test]
fn every_private_capacity_memory_and_work_axis_is_admitted() {
    let p = plan(GenerationOptions::greedy(4, 100, 0));
    let work = p.prefix_work(3).unwrap();
    let private = 3 * KV_BYTES_PER_TOKEN as u64;
    let budget = Int4PrefixGenerationBudget { native: Int4RunBudget::exact(work),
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
        Int4PrefixGenerationBudget { native: Int4RunBudget::exact(work), max_private_kv_bytes: 0,
            max_sampler_bytes: empty.sampler_bytes() }).unwrap();
}

#[test]
fn group_partition_changes_dot_counts_without_losing_absolute_attention() {
    let a = plan(GenerationOptions::greedy(4, 100, 0));
    let b = Int4GenerationPlan::compile(vec![5, 6, 7], a.options().clone(),
        identity(128), 128, "stable-item", 0, GenerationLimits::default()).unwrap();
    let wa = a.prefix_work(2).unwrap();
    let wb = b.prefix_work(2).unwrap();
    assert_eq!(wa, Int4Work::for_sequence(127, 2, 4, 4 * NANBEIGE_VOCAB_SIZE).unwrap());
    assert_eq!(wa.forward_positions, wb.forward_positions);
    assert_eq!(wa.attention_pairs, wb.attention_pairs);
    assert_eq!(wa.projected_logits, wb.projected_logits);
    assert_eq!(wa.projections.multiply_accumulates, wb.projections.multiply_accumulates);
    assert!(wa.projections.dot_products > wb.projections.dot_products);
    assert!(wa.attention_pairs > Int4Work::for_sequence(127, 0, 4, 4 * NANBEIGE_VOCAB_SIZE).unwrap().attention_pairs);
}

#[test]
fn every_cancellation_cause_survives_projection_decode_and_delivery_boundaries() {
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
fn early_cancellation_bad_logits_native_failure_and_forged_work_never_succeed() {
    let p = plan(GenerationOptions::greedy(3, 100, 0));
    for failure in 0..6 {
        let mut model = PrefixModel::new(3, &[1]);
        match failure {
            0 => model.inner.control.stop_token = Some(0),
            1 => model.inner.corrupt = true,
            2 => model.inner.fail_append = Some(0),
            3 => model.inner.forged = true,
            4 => model.positions = 0,
            _ => model.width = 128,
        }
        assert!(p.drive_from_prefix(3, &Decoder, 1, &mut Discard, &mut model).is_err());
        assert!(model.inner.aborted);
        if failure == 0 { assert_eq!(model.inner.heads, 0); }
    }
}

#[test]
fn retained_input_validation_polls_the_original_control_between_bounded_chunks() {
    let p = Int4GenerationPlan::compile(vec![7; 300], GenerationOptions::greedy(1, 100, 0),
        identity(127), 127, "stable-item", 0, GenerationLimits::default()).unwrap();
    let mut control = Control { stop_prompt: Some(128), ..Control::default() };
    let error = p.check_prefix_tokens(&[7; 300], &mut control).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::CostBudget));
}

#[test]
fn transferred_payload_counts_spare_prompt_options_and_identity_capacity() {
    let p = plan(GenerationOptions::greedy(2, 100, 0));
    let mut larger = plan(GenerationOptions::greedy(2, 100, 0));
    let before = p.retained_payload_bytes().unwrap();
    larger.plan.prompt.reserve(100);
    larger.plan.options.eos_token_ids.reserve(20);
    larger.plan.identity.source_revision.reserve(100);
    assert!(larger.retained_payload_bytes().unwrap() >= before + 4 * 100);
}
