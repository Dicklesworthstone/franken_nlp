//! Reject amplified complete responses before building canonical JSON storage.
use super::*;
use std::io::{self, Write};

pub(super) fn result<T: Serialize>(value: &T, cap: u64, control: &mut impl DecodeStepControl,
    next: usize) -> Result<(), ChatError> {
    use crate::native_engine::decode::DecodeCancellationKind;
    struct Counter<'a, C> {
        remaining: u64, overflow: bool, until_poll: usize, next: usize,
        control: &'a mut C, cancelled: Option<DecodeCancellationKind>,
    }
    impl<C: DecodeStepControl> Write for Counter<'_, C> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() >= self.until_poll {
                self.cancelled = self.control.checkpoint(self.next);
                if self.cancelled.is_some() { return Err(io::Error::other("cancelled response")); }
                self.until_poll = 16 * 1024;
            } else {
                self.until_poll -= bytes.len();
            }
            if bytes.len() as u64 > self.remaining {
                self.overflow = true; return Err(io::Error::other("bounded response"));
            }
            self.remaining -= bytes.len() as u64; Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> { Ok(()) }
    }
    completion_checkpoint(control, next)?;
    let mut count = Counter { remaining: cap, overflow: false, until_poll: 16 * 1024,
        next, control: &mut *control, cancelled: None };
    let sized = serde_json::to_writer(&mut count, value);
    if let Some(cause) = count.cancelled { return Err(GenerationError::Cancelled(cause).into()); }
    let overflow = count.overflow;
    completion_checkpoint(control, next)?;
    if sized.is_err() {
        return Err(if overflow { ChatError::Limit("complete result bytes") } else { ChatError::Serialization });
    }
    // Preserve canonical nonfinite-number rejection and verify the actual
    // canonical size. Never feed serde's serialized bytes back as authority.
    // The canonical encoder visits the value first to reject nonfinite
    // numbers, then to build its ordered representation. Poll after either
    // visitor returns, including when it failed.
    struct Checked<'a, T, C> {
        value: &'a T, control: std::cell::RefCell<&'a mut C>, next: usize,
        cancelled: std::cell::Cell<Option<DecodeCancellationKind>>,
    }
    impl<T: Serialize, C: DecodeStepControl> Serialize for Checked<'_, T, C> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let result = self.value.serialize(serializer);
            if let Some(cause) = self.control.borrow_mut().checkpoint(self.next) {
                self.cancelled.set(Some(cause));
                return Err(serde::ser::Error::custom("cancelled response"));
            }
            result
        }
    }
    let value = Checked { value, control: std::cell::RefCell::new(&mut *control), next,
        cancelled: std::cell::Cell::new(None) };
    let encoded = canonjson::canonical_bytes(&value);
    if let Some(cause) = value.cancelled.get() { return Err(GenerationError::Cancelled(cause).into()); }
    completion_checkpoint(control, next)?;
    if encoded.map_err(|_| ChatError::Serialization)?.len() as u64 > cap {
        return Err(ChatError::Limit("complete result bytes"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, collections::BTreeMap};
    #[test]
    fn oversized_value_stops_after_the_nonallocating_size_pass() {
        struct Counted<'a> { calls: &'a Cell<usize>, value: &'a str }
        impl Serialize for Counted<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.calls.set(self.calls.get() + 1); serializer.serialize_str(self.value)
            }
        }
        let calls = Cell::new(0); let text = "x".repeat(4096);
        assert!(matches!(result(&Counted { calls: &calls, value: &text }, 64, &mut PlanningContinue, 0), Err(ChatError::Limit("complete result bytes"))));
        assert_eq!(calls.get(), 1, "canonical storage must not be constructed for the oversized value");
    }
    #[test]
    fn complete_canonical_size_and_nonfinite_rejection_are_preserved() {
        let value = BTreeMap::from([("b", 1), ("a", 2)]);
        let bytes = canonjson::canonical_bytes(&value).unwrap();
        result(&value, bytes.len() as u64, &mut PlanningContinue, 0).unwrap();
        assert!(result(&value, bytes.len() as u64 - 1, &mut PlanningContinue, 0).is_err());
        assert!(matches!(result(&f64::NAN, 100, &mut PlanningContinue, 0), Err(ChatError::Serialization)));
    }
    #[test]
    fn every_serialization_pass_preserves_the_original_cause_even_on_failure() {
        use crate::native_engine::decode::DecodeCancellationKind;
        struct Control<'a>(&'a Cell<bool>);
        impl DecodeStepControl for Control<'_> {
            fn checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
                assert_eq!(step, 3);
                self.0.get().then_some(DecodeCancellationKind::Deadline)
            }
        }
        struct Signal<'a> { calls: Cell<usize>, trigger: usize, raised: &'a Cell<bool>, fail: bool }
        impl Serialize for Signal<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.calls.set(self.calls.get() + 1);
                if self.calls.get() == self.trigger {
                    self.raised.set(true);
                    if self.fail { return Err(serde::ser::Error::custom("fixture")); }
                }
                serializer.serialize_str("complete")
            }
        }
        for trigger in [1, 2, 3] { for fail in [false, true] {
            let raised = Cell::new(false);
            let value = Signal { calls: Cell::new(0), trigger, raised: &raised, fail };
            assert!(matches!(result(&value, 100, &mut Control(&raised), 3),
                Err(ChatError::Native(GenerationError::Cancelled(DecodeCancellationKind::Deadline)))));
            assert_eq!(value.calls.get(), trigger);
        } }
    }

}
