//! Transport fixtures only; no synthetic result is model-parity evidence.
use super::*;
use std::io::{self, Cursor};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
#[derive(Default)]
struct Echo { calls: usize }
impl BatchProcessor for Echo {
    type Args = (); type Prepared = String; type Output = String;
    fn prepare(&mut self, document: BatchDocument<()>) -> Result<String, BatchItemFailure> { Ok(document.text) }
    fn planned_work(&self, _: &String) -> BatchWork { BatchWork { forward_positions: 2, projected_logits: 3 } }
    fn execute<C: DecodeStepControl>(&mut self, text: String, _: &mut C) -> Result<String, BatchItemFailure> {
        self.calls += 1;
        if text == "fail" { Err(BatchItemFailure::reject(BatchCode::Execution)) } else { Ok(text) }
    }
}
const INPUT: &[u8] = b"{\"id\":\"a\",\"text\":\"fail\"}\n{\"flush\":true}\n{\"id\":\"a\",\"text\":\"second\"}\n{\"id\":\"b\",\"text\":\"over-budget\"}";

#[test]
fn deferred_footer_preserves_exact_records_epochs_and_nonrenewable_work() {
    let limits = BatchLimits { max_work: BatchWork { forward_positions: 4, projected_logits: 6 },
        ..BatchLimits::default() };
    let mut expected = Vec::new(); let mut serial = Echo::default();
    let summary = run_ndjson(&mut Cursor::new(INPUT), &mut expected, &mut serial, limits, &mut Continue).unwrap();
    let mut output = Vec::new(); let mut processor = Echo::default();
    let deferred = run_ndjson_deferred(&mut Cursor::new(INPUT), &mut output, &mut processor, limits, &mut Continue).unwrap();
    let provisional = std::str::from_utf8(&output).unwrap();
    assert!(!provisional.contains("run_complete"));
    assert!(provisional.contains("work_limit"));
    assert_eq!(processor.calls, 2); assert_eq!(processor.calls, serial.calls);
    assert_eq!(deferred.publish(&mut output, &mut Continue).unwrap(), summary);
    assert_eq!(summary.failed, 2); assert_eq!(summary.succeeded, 1); assert_eq!(summary.flushes, 2);
    assert_eq!(summary.reserved_work, limits.max_work);
    assert_eq!(output, expected, "only terminal publication timing may change");
}

#[test]
fn post_drain_cancellation_never_publishes_or_retries_success() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let mut output = Vec::new();
        let deferred = run_ndjson_deferred(&mut Cursor::new(INPUT), &mut output,
            &mut Echo::default(), BatchLimits::default(), &mut Continue).unwrap();
        let prefix = output.clone();
        let error = deferred.publish(&mut output, &mut Stop(cause)).unwrap_err();
        assert_eq!(error.fault, BatchFault::cancelled(cause));
        assert_eq!(error.summary.reserved_work.forward_positions, 6);
        assert_eq!(output, prefix);
        assert!(!std::str::from_utf8(&output).unwrap().contains("run_complete"));
    }
}

#[test]
fn deferred_transport_keeps_cumulative_output_refusal_and_terminal_error_bytes() {
    let input: Vec<u8> = (0..40).flat_map(|index|
        format!("{{\"id\":\"{index}\",\"text\":\"bounded\"}}\n").into_bytes()).collect();
    let limits = BatchLimits { max_output_bytes: 4096, ..BatchLimits::default() };
    let mut expected = Vec::new(); let mut serial = Echo::default();
    let error = run_ndjson(&mut Cursor::new(&input), &mut expected, &mut serial, limits, &mut Continue).unwrap_err();
    let mut output = Vec::new(); let mut processor = Echo::default();
    let deferred = run_ndjson_deferred(&mut Cursor::new(&input), &mut output, &mut processor, limits, &mut Continue);
    let Err(actual) = deferred else { panic!("deferred completion reset output authority"); };
    assert_eq!(actual, error); assert_eq!(error.fault.code, BatchCode::OutputLimit);
    assert_eq!(processor.calls, serial.calls); assert_eq!(output, expected);
    assert!(output.len() <= limits.max_output_bytes as usize);
}

#[test]
fn partial_terminal_write_and_failed_flush_are_terminal_without_error_append() {
    struct Writer { bytes: Vec<u8>, armed: bool, fail_flush: bool, attempts: usize, flushes: usize }
    impl Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.armed {
                self.attempts += 1;
                if !self.fail_flush {
                    self.bytes.extend_from_slice(&bytes[..bytes.len().min(7)]);
                    return Err(io::Error::other("fixture partial write"));
                }
            }
            self.bytes.extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            if self.armed { self.flushes += 1; return Err(io::Error::other("fixture flush")); }
            Ok(())
        }
    }
    for fail_flush in [false, true] {
        let mut writer = Writer { bytes: Vec::new(), armed: false, fail_flush, attempts: 0, flushes: 0 };
        let deferred = run_ndjson_deferred(&mut Cursor::new(b""), &mut writer,
            &mut Echo::default(), BatchLimits::default(), &mut Continue).unwrap();
        let prefix = writer.bytes.len(); writer.armed = true;
        let error = deferred.publish(&mut writer, &mut Continue).unwrap_err();
        assert_eq!(error.fault.code, BatchCode::OutputIo);
        assert_eq!(writer.attempts, 1); assert_eq!(writer.flushes, usize::from(fail_flush));
        assert!(!std::str::from_utf8(&writer.bytes).unwrap().contains("run_error"));
        if !fail_flush { assert_eq!(writer.bytes.len(), prefix + 7); }
    }
}


#[test]
fn deferred_footer_preserves_original_cancellation_after_write_and_flush_results() {
    use std::{cell::Cell, rc::Rc};
    struct Control(Rc<Cell<Option<DecodeCancellationKind>>>);
    impl DecodeStepControl for Control {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0.get() }
    }
    struct Writer {
        bytes: Vec<u8>, control: Rc<Cell<Option<DecodeCancellationKind>>>,
        cause: Option<DecodeCancellationKind>, at_flush: bool, fail: bool,
        writes: usize, flushes: usize,
    }
    impl Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            if !self.at_flush {
                self.control.set(self.cause);
                if self.fail { return Err(io::Error::other("private deferred write failure")); }
            }
            self.bytes.extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            if self.at_flush {
                self.control.set(self.cause);
                if self.fail { return Err(io::Error::other("private deferred flush failure")); }
            }
            Ok(())
        }
    }
    use DecodeCancellationKind::*;
    for cause in [None, Some(User), Some(Timeout), Some(Deadline), Some(PollQuota), Some(CostBudget),
        Some(FailFast), Some(RaceLost), Some(ParentCancelled), Some(ResourceUnavailable),
        Some(Shutdown), Some(LinkedExit)] {
        for at_flush in [false, true] {
            for fail in [false, true] {
                let mut prefix = Vec::new();
                let deferred = run_ndjson_deferred(&mut Cursor::new(INPUT), &mut prefix,
                    &mut Echo::default(), BatchLimits::default(), &mut Continue).unwrap();
                let expected_summary = deferred.summary;
                let frame = deferred.frame.clone();
                let state = Rc::new(Cell::new(None));
                let mut control = Control(Rc::clone(&state));
                let mut writer = Writer { bytes: prefix.clone(), control: state, cause, at_flush, fail,
                    writes: 0, flushes: 0 };
                let result = deferred.publish(&mut writer, &mut control);
                assert_eq!(writer.writes, 1, "a terminal record has exactly one publication attempt");
                let refused_write = !at_flush && (fail || cause.is_some());
                assert_eq!(writer.flushes, usize::from(!refused_write));
                if cause.is_none() && !fail {
                    assert_eq!(result.unwrap(), expected_summary);
                } else {
                    let error = result.unwrap_err();
                    assert_eq!(error.fault, cause.map(BatchFault::cancelled)
                        .unwrap_or_else(|| BatchCode::OutputIo.into()));
                    assert_eq!(error.summary, expected_summary,
                        "transport refusal never rewrites completed work or durable history");
                }
                if at_flush || !fail { prefix.extend_from_slice(&frame); }
                assert_eq!(writer.bytes, prefix,
                    "delivered bytes remain intact; no retries or contradictory error footer");
            }
        }
    }
}

#[derive(Default)]
struct GroupEcho { calls: Vec<Vec<u64>> }
impl grouped::GroupedBatchProcessor for GroupEcho {
    type Args = ();
    type Prepared = String;
    type Output = String;
    type Guard = ();
    fn max_group_size(&self) -> usize { 4 }
    fn prepare(&mut self, document: BatchDocument<()>) -> Result<String, BatchItemFailure> { Ok(document.text) }
    fn planned_work(&self, _: &String) -> Result<BatchWork, BatchItemFailure> {
        Ok(BatchWork { forward_positions: 2, projected_logits: 3 })
    }
    fn execute_group<C: DecodeStepControl>(&mut self, requests: Vec<grouped::GroupedRequest<String>>, _: &mut C)
        -> Result<grouped::GroupedOutput<String, ()>, BatchFault> {
        self.calls.push(requests.iter().map(|r| r.context.request_seq).collect());
        let rows = requests.into_iter().map(|r| grouped::GroupedRow {
            request_seq: r.context.request_seq,
            result: if r.prepared == "fail" { Err(BatchItemFailure::reject(BatchCode::Execution)) }
                else { Ok(r.prepared) },
        }).collect();
        Ok(grouped::GroupedOutput::new(rows, ()))
    }
}

#[test]
fn grouped_deferred_footer_preserves_windows_flushes_and_lifetime_work() {
    let input = b"{\"id\":\"a\",\"text\":\"first\"}\n{\"id\":\"b\",\"text\":\"fail\"}\n{\"flush\":true}\n{\"id\":\"a\",\"text\":\"second\"}\n{\"id\":\"c\",\"text\":\"over-budget\"}\n";
    let limits = BatchLimits { max_work: BatchWork { forward_positions: 6, projected_logits: 9 },
        ..BatchLimits::default() };
    for width in [1, 2, 4] {
        let groups = grouped::GroupLimits { max_records: width };
        let mut expected = Vec::new();
        let mut ordinary = GroupEcho::default();
        let summary = grouped::run_ndjson(&mut Cursor::new(input), &mut expected, &mut ordinary,
            limits, groups, &mut Continue).unwrap();
        let mut actual = Vec::new();
        let mut deferred = GroupEcho::default();
        let footer = run_grouped_ndjson_deferred(&mut Cursor::new(input), &mut actual, &mut deferred,
            limits, groups, &mut Continue).unwrap();
        assert!(!std::str::from_utf8(&actual).unwrap().contains("run_complete"));
        assert_eq!(deferred.calls, if width == 1 { vec![vec![1], vec![2], vec![4]] }
            else { vec![vec![1, 2], vec![4]] });
        assert_eq!(deferred.calls, ordinary.calls);
        assert_eq!(summary.succeeded, 2);
        assert_eq!(summary.failed, 2);
        assert_eq!(summary.flushes, 2);
        assert_eq!(summary.reserved_work, limits.max_work);
        assert_eq!(footer.publish(&mut actual, &mut Continue).unwrap(), summary);
        assert_eq!(actual, expected);
    }
}

#[test]
fn grouped_deferral_preserves_total_output_refusals() {
    let input: Vec<u8> = (0..40).flat_map(|index|
        format!("{{\"id\":\"{index}\",\"text\":\"bounded\"}}\n").into_bytes()).collect();
    let groups = grouped::GroupLimits { max_records: 4 };
    let limits = BatchLimits { max_output_bytes: 4096, ..BatchLimits::default() };
    let mut expected = Vec::new();
    let failure = grouped::run_ndjson(&mut Cursor::new(&input), &mut expected, &mut GroupEcho::default(),
        limits, groups, &mut Continue).unwrap_err();
    let mut actual = Vec::new();
    let Err(deferred) = run_grouped_ndjson_deferred(&mut Cursor::new(&input), &mut actual,
        &mut GroupEcho::default(), limits, groups, &mut Continue) else { panic!("footer bypassed output budget"); };
    assert_eq!(failure.fault.code, BatchCode::OutputLimit);
    assert_eq!(deferred, failure);
    assert_eq!(actual, expected);
    assert!(!std::str::from_utf8(&actual).unwrap().contains("run_complete"));
}

#[test]
fn grouped_footer_drops_without_publication_on_every_terminal_cancellation() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let mut bytes = Vec::new();
        let footer = run_grouped_ndjson_deferred(&mut Cursor::new(INPUT), &mut bytes,
            &mut GroupEcho::default(), BatchLimits::default(), grouped::GroupLimits { max_records: 4 },
            &mut Continue).unwrap();
        let before = bytes.clone();
        let error = footer.publish(&mut bytes, &mut Stop(cause)).unwrap_err();
        assert_eq!(error.fault, BatchFault::cancelled(cause));
        assert_eq!(error.summary.reserved_work.forward_positions, 6);
        assert_eq!(bytes, before);
    }
}
