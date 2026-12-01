use super::super::*;
use std::cell::Cell;

struct Control<'a>(&'a Cell<Option<DecodeCancellationKind>>);
impl DecodeStepControl for Control<'_> {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0.get() }
}

#[test]
fn eager_publication_retains_exactly_the_visible_prefix_when_callbacks_stop() {
    struct Permit<'a>(&'a Cell<usize>);
    impl Drop for Permit<'_> {
        fn drop(&mut self) { self.0.set(self.0.get() + 1); }
    }
    struct Sink<'a> {
        stopped: &'a Cell<Option<DecodeCancellationKind>>,
        drops: &'a Cell<usize>,
        stop_in_reserve: bool,
        fail: bool,
        visible: Vec<u32>,
    }
    impl<'a> DecodeEventSink for Sink<'a> {
        type Permit = Permit<'a>;
        type Error = &'static str;
        fn reserve(&mut self, _: &DecodeTokenEvent) -> Result<Self::Permit, Self::Error> {
            if self.stop_in_reserve {
                self.stopped.set(Some(DecodeCancellationKind::Deadline));
                if self.fail { return Err("reserve"); }
            }
            Ok(Permit(self.drops))
        }
        fn permit(&mut self, _: Self::Permit, event: DecodeTokenEvent) -> Result<(), Self::Error> {
            assert!(!self.stop_in_reserve);
            self.stopped.set(Some(DecodeCancellationKind::Deadline));
            if self.fail { return Err("permit"); }
            self.visible.push(event.token_id);
            Ok(())
        }
    }
    for stop_in_reserve in [true, false] {
        for fail in [false, true] {
            let stopped = Cell::new(None);
            let drops = Cell::new(0);
            let mut sink = Sink { stopped: &stopped, drops: &drops, stop_in_reserve, fail, visible: Vec::new() };
            let mut params = DecodeParams::hf_bf16_greedy(1, 2, 8);
            params.capture_logprobs = true;
            let mut output = empty_output(&params, "test").unwrap();
            let result = publish_token(&mut output, 8, 3, Some(-0.25), b"x", &mut sink, &mut Control(&stopped));
            assert_eq!(result, Err(DecodeError::Engine(HfBf16EagerError::Cancelled(DecodeCancellationKind::Deadline))));
            assert_eq!(drops.get(), usize::from(!(stop_in_reserve && fail)));
            assert_eq!(output.emitted_token_ids, sink.visible);
            if !stop_in_reserve && !fail {
                assert_eq!(output.emitted_token_ids, [3]);
                assert_eq!(output.decoded_bytes, b"x");
                assert_eq!(output.token_logprobs.unwrap(), [-0.25]);
            } else {
                assert!(output.decoded_bytes.is_empty() && output.token_logprobs.unwrap().is_empty());
            }
        }
    }
}

#[test]
fn eager_full_scores_poll_both_raw_vocabulary_passes() {
    let logits: Vec<_> = (0..1025).map(|id| (id % 19) as f32 / 4.0).collect();
    let maximum = logits.iter().copied().map(f64::from).fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&value| (f64::from(value) - maximum).exp()).sum();
    let mut calls = 0;
    let actual = full_vocabulary_logprob(&logits, 0, || { calls += 1; None }).unwrap();
    assert_eq!(actual.to_bits(), ((-maximum - sum.ln()) as f32).to_bits());
    assert!(calls >= 2 * logits.len().div_ceil(super::super::super::sampler::SAMPLING_CHECKPOINT_STRIDE));
    for stop in 1..=calls {
        let mut polls = 0;
        let result = full_vocabulary_logprob(&logits, 0, || {
            polls += 1;
            (polls == stop).then_some(DecodeCancellationKind::User)
        });
        assert_eq!(result, Err(DecodeError::Engine(HfBf16EagerError::Cancelled(DecodeCancellationKind::User))));
        assert_eq!(polls, stop);
    }
}
