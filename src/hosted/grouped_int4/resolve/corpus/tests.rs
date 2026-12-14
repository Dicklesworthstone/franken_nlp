//! Admission/accounting and transport tests construct no model or native
//! execution authority. The fixture processor exercises only the shared wire
//! protocol and the same nonrenewable ledger used by the resident adapter.
use super::*;
use std::{io::Cursor, sync::atomic::{AtomicUsize, Ordering}};
use crate::{batch::source::SourceMaskBudget, corpus::native_resolve::NativeResolveLimits,
    tasks::{ir::TaskBudget, source_planning::SourcePlanningLimits}};

fn work(n: u64) -> Int4Work {
    Int4Work { forward_positions: n, projected_logits: n, attention_pairs: n,
        projections: ProjectionWork { dot_products: n, multiply_accumulates: n } }
}
fn set_axis(work: &mut Int4Work, axis: usize, value: u64) {
    match axis {
        0 => work.forward_positions = value, 1 => work.projected_logits = value,
        2 => work.attention_pairs = value, 3 => work.projections.dot_products = value,
        4 => work.projections.multiply_accumulates = value, _ => unreachable!(),
    }
}
fn task() -> Int4EntityConfig {
    let budget = TaskBudget { max_input_tokens: 64, max_output_tokens: 16,
        max_output_bytes: 4096, max_grammar_states: 4096,
        max_kv_bytes: Int4MemoryRequirement::for_context(128, 32).unwrap().kv_bytes };
    let mut source_planning = SourcePlanningLimits::default(); source_planning.max_context_tokens = 128;
    let mut planning = NativeResolveLimits::default(); planning.max_context_tokens = 128; planning.per_head = budget;
    Int4EntityConfig { ner: Default::default(), ner_budget: budget, source_planning,
        masks: SourceMaskBudget { per_mask: Default::default(), max_visits_per_item: 10, max_visits_per_run: 100 },
        resolution: Default::default(), graph: Default::default(),
        scoring: Int4ResolveLimits { planning, max_model_work: work(100) },
        verification: GroundingBudget { max_fields: 100, max_matches: 100, max_scan_steps: 100 },
        max_model_work: work(100), max_result_bytes: 4096, chunks: None, max_snapshot_chunks: 256 }
}
fn native() -> NativeLimits {
    NativeLimits { context_tokens: 128, allocator_reserve_bytes: 4096,
        run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: 100,
            cleanup_reserve_bytes: 4096 } }
}
fn transport() -> EntityStreamLimits {
    EntityStreamLimits { max_line_bytes: 1024, max_document_bytes: 512, max_corpus_bytes: 4096,
        max_documents: 16, max_input_bytes: 65_536, max_records: 100, max_snapshots: 10,
        max_output_line_bytes: 8192, max_output_bytes: 65_536 }
}
fn quote(task: &Int4EntityConfig, transport: EntityStreamLimits) -> Result<Int4EntityCorpusHostRequirements, HostedError> {
    Int4EntityCorpusHostRequirements::for_config(task, transport, native(), 4096, 8192, 4096, 32)
}
fn charge() -> Charge {
    Charge { reserved: work(30), actual: work(2), scoring: work(1), masks_reserved: 40, masks_actual: 1,
        verification: EntityVerificationWork { fields: 2, matches: 3, scan_steps: 4 } }
}
fn zero_charge() -> Charge {
    Charge { reserved: work(0), actual: work(0), scoring: work(0), masks_reserved: 0, masks_actual: 0,
        verification: EntityVerificationWork::default() }
}

#[test]
fn quote_includes_stream_storage_full_native_capacity_and_independent_terminal() {
    let task = task(); let t = transport(); let q = quote(&task, t).unwrap();
    let actual = Int4MemoryRequirement::for_context(128, 32).unwrap();
    assert_eq!(q.input_payload_bytes, 4 * t.max_corpus_bytes as u64 + 512 * t.max_documents as u64
        + 256 * task.max_snapshot_chunks as u64);
    assert_eq!(q.retained_bytes, q.input_payload_bytes + 32 * t.max_line_bytes as u64 + 4096 + 4096);
    assert_eq!(q.temporary_bytes, 8192 + 4 * task.ner_budget.max_output_bytes
        + 8 * u64::from(task.ner_budget.max_output_tokens)
        + crate::corpus::entities_int4::collection_workspace_bytes(task.graph.max_documents).unwrap());
    assert_eq!(q.output_bytes, 4 * t.max_output_line_bytes as u64 + 4096 + 4 * FOOTER_BYTES + 4096);
    assert_eq!(q.kv_bytes, actual.kv_bytes);
    assert_eq!(q.scratch_bytes, actual.rope_bytes + actual.scratch_payload_bound + 4096);
    assert_eq!(q.total_bytes().unwrap(), q.retained_bytes + q.temporary_bytes + q.output_bytes
        + q.kv_bytes + q.scratch_bytes + q.cleanup_bytes);
    let mut reduced_line = t; reduced_line.max_output_line_bytes = 128;
    assert_eq!(quote(&task, reduced_line).unwrap().output_bytes,
        4 * task.max_result_bytes as u64 + 4096 + 4 * FOOTER_BYTES + 4096);
}

#[test]
fn invalid_transport_policy_and_full_kv_are_rejected_by_pure_admission() {
    for axis in 0..16 {
        let mut task = task(); let mut t = transport();
        match axis {
            0 => t.max_line_bytes = 0,
            1 => t.max_line_bytes = 64 * 1024 * 1024 + 1,
            2 => t.max_input_bytes = 0,
            3 => t.max_records = 0,
            4 => t.max_snapshots = 0,
            5 => t.max_output_line_bytes = 1,
            6 => t.max_output_bytes = FOOTER_BYTES,
            7 => t.max_documents = task.graph.max_documents + 1,
            8 => t.max_corpus_bytes = task.graph.max_input_bytes + 1,
            9 => t.max_document_bytes = task.source_planning.max_input_bytes + 1,
            10 => task.ner_budget.max_kv_bytes -= 1,
            11 => task.scoring.planning.per_head.max_kv_bytes -= 1,
            12 => task.resolution.minimum_margin_milli = 0,
            13 => task.graph.max_cluster_checks = 0,
            14 => task.source_planning.max_passages = 0,
            _ => task.max_snapshot_chunks = 0,
        }
        assert!(quote(&task, t).is_err(), "axis {axis}");
    }
    for (prep, graph, io) in [(0, 8192, 4096), (4096, 0, 4096), (4096, 8192, 0),
        (u64::MAX, 8192, 4096), (4096, u64::MAX, 4096), (4096, 8192, u64::MAX)] {
        assert!(Int4EntityCorpusHostRequirements::for_config(&task(), transport(), native(), prep, graph, io, 32).is_err());
    }
    let mut q = quote(&task(), transport()).unwrap(); q.cleanup_bytes = u64::MAX;
    assert!(q.total_bytes().is_err());
    assert!(product(u64::MAX, 2).is_err());
}

#[test]
fn reserved_native_and_mask_capacity_is_never_refunded_after_early_eos_or_flush() {
    let mut ledger = Ledger::new(&task());
    ledger.begin().unwrap(); ledger.complete(charge()).unwrap();
    let remaining = ledger.remaining;
    assert_eq!(remaining.work, work(70));
    assert_eq!(remaining.scoring, work(99));
    assert_eq!(remaining.masks, 60);
    assert_eq!(remaining.verification, GroundingBudget { max_fields: 98, max_matches: 97, max_scan_steps: 96 });
    ledger.acknowledge().unwrap();
    assert_eq!(ledger.remaining, remaining);
    assert_eq!(ledger.summary.reserved_model_work, work(30));
    assert_eq!(ledger.summary.model_work, work(2));
    ledger.begin().unwrap(); ledger.complete(charge()).unwrap(); ledger.acknowledge().unwrap();
    assert_eq!(ledger.remaining.work, work(40));
    assert_eq!(ledger.remaining.masks, 20);
    assert_eq!(ledger.summary.reserved_model_work, work(60));
    assert_eq!(ledger.summary.model_work, work(4));
    let before = ledger.remaining;
    ledger.begin().unwrap();
    assert!(ledger.complete(charge()).is_err());
    assert_eq!(ledger.remaining, before);
    assert_eq!(ledger.state, State::Failed);
    assert!(ledger.begin().is_err());
}

#[test]
fn every_cumulative_axis_is_atomic_and_an_exceeded_axis_permanently_closes_the_run() {
    for axis in 0..14 {
        let mut ledger = Ledger::new(&task()); let before = ledger.remaining;
        let mut c = zero_charge();
        match axis {
            0..=4 => set_axis(&mut c.reserved, axis, 101),
            5..=9 => set_axis(&mut c.scoring, axis - 5, 101),
            10 => c.masks_reserved = 101,
            11 => c.verification.fields = 101,
            12 => c.verification.matches = 101,
            _ => c.verification.scan_steps = 101,
        }
        ledger.begin().unwrap();
        assert!(ledger.complete(c).is_err(), "axis {axis}");
        assert_eq!(ledger.remaining, before, "axis {axis}");
        assert_eq!(ledger.summary, Int4EntityCorpusSummary::default(), "axis {axis}");
        assert_eq!(ledger.state, State::Failed);
        assert!(ledger.acknowledge().is_err());
        assert!(ledger.begin().is_err());
    }
}

#[test]
fn actual_work_cannot_exceed_a_reserved_axis_and_delivery_cannot_be_replayed() {
    for axis in 0..6 {
        let mut ledger = Ledger::new(&task()); let mut c = charge();
        if axis < 5 { set_axis(&mut c.actual, axis, 31); } else { c.masks_actual = 41; }
        ledger.begin().unwrap(); assert!(ledger.complete(c).is_err());
        assert_eq!(ledger.state, State::Failed);
    }
    for phase in 0..3 {
        let mut ledger = Ledger::new(&task());
        if phase > 0 { ledger.begin().unwrap(); }
        if phase > 1 { ledger.complete(charge()).unwrap(); }
        ledger.abandon();
        assert!(ledger.begin().is_err()); assert!(ledger.acknowledge().is_err());
    }
    let mut ledger = Ledger::new(&task());
    ledger.begin().unwrap(); ledger.complete(charge()).unwrap();
    assert!(ledger.begin().is_err());
    assert!(ledger.acknowledge().is_err());
}

#[test]
fn empty_flush_does_not_refill_exhausted_allowances_or_skip_nonempty_ner() {
    let mut ledger = Ledger::new(&task());
    let mut all = zero_charge(); all.reserved = work(100); all.scoring = work(100); all.masks_reserved = 100;
    all.verification = EntityVerificationWork { fields: 100, matches: 100, scan_steps: 100 };
    ledger.begin().unwrap(); ledger.complete(all).unwrap(); ledger.acknowledge().unwrap();
    let remaining = ledger.begin().unwrap();
    assert!(narrowed_task(&task(), remaining, false).is_err());
    let empty = narrowed_task(&task(), remaining, true).unwrap(); empty.validate().unwrap();
    assert_eq!(empty.max_model_work, work(0)); assert_eq!(empty.masks.max_visits_per_run, 0);
    assert_eq!(empty.verification, GroundingBudget { max_fields: 1, max_matches: 1, max_scan_steps: 1 });
    ledger.complete(zero_charge()).unwrap(); ledger.acknowledge().unwrap();
    assert_eq!(ledger.remaining, remaining);
}

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct OutputGuard(Arc<AtomicUsize>);
impl Drop for OutputGuard { fn drop(&mut self) { self.0.fetch_sub(1, Ordering::SeqCst); } }
#[derive(Serialize)]
struct FixtureSnapshot { fixture_only: bool, document_count: usize, cluster_scope: &'static str }
struct FixtureProcessor {
    ledger: Ledger, calls: usize, acknowledged: usize, abandoned: usize,
    ids: Vec<Vec<String>>, live: Arc<AtomicUsize>,
}
impl FixtureProcessor {
    fn new(live: Arc<AtomicUsize>) -> Self {
        Self { ledger: Ledger::new(&task()), calls: 0, acknowledged: 0, abandoned: 0, ids: Vec::new(), live }
    }
}
impl EntitySnapshotProcessor for FixtureProcessor {
    type Output = GuardedOutput<FixtureSnapshot, OutputGuard>;
    type Error = HostedError;
    fn execute_snapshot<C: DecodeStepControl>(&mut self, documents: Vec<EntityDocument>, _: &mut C)
        -> Result<Self::Output, Self::Error> {
        self.calls += 1;
        self.ledger.begin().map_err(entities::execution_error)?;
        let count = documents.len();
        self.ids.push(documents.into_iter().map(|d| d.id).collect());
        self.ledger.complete(if count == 0 { zero_charge() } else { charge() }).map_err(entities::execution_error)?;
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(GuardedOutput::new(FixtureSnapshot { fixture_only: true, document_count: count, cluster_scope: "epoch_local" },
            OutputGuard(Arc::clone(&self.live))))
    }
    fn acknowledge_snapshot(&mut self) -> Result<(), Self::Error> {
        assert_eq!(self.live.load(Ordering::SeqCst), 1);
        self.ledger.acknowledge().map_err(entities::execution_error)?;
        self.acknowledged += 1;
        Ok(())
    }
    fn abandon_snapshot(&mut self) { self.abandoned += 1; self.ledger.abandon(); }
}
struct Writer {
    bytes: Vec<u8>, live: Arc<AtomicUsize>, writes: usize, flushes: usize,
    fail_after: Option<usize>, fail_flush: bool,
}
impl Writer {
    fn new(live: Arc<AtomicUsize>) -> Self {
        Self { bytes: Vec::new(), live, writes: 0, flushes: 0, fail_after: None, fail_flush: false }
    }
}
impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        assert_eq!(self.live.load(Ordering::SeqCst), 1);
        self.writes += 1;
        let count = self.fail_after.map_or(bytes.len(), |cap| cap.saturating_sub(self.bytes.len()).min(bytes.len()));
        if count == 0 { return Err(std::io::Error::other("private writer fixture")); }
        self.bytes.extend_from_slice(&bytes[..count]);
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        assert_eq!(self.live.load(Ordering::SeqCst), 1);
        self.flushes += 1;
        if self.fail_flush { Err(std::io::Error::other("private flush fixture")) } else { Ok(()) }
    }
}
fn events(bytes: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(bytes).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect()
}

#[test]
fn shared_protocol_preserves_empty_flush_eof_and_epoch_local_ids_with_guards() {
    let bytes = b"\n{\"id\":\"a\",\"text\":\"Alpha\"}\r\n{\"flush\":true}\n{\"flush\":true}\n{\"id\":\"a\",\"text\":\"Again\"}";
    let live = Arc::new(AtomicUsize::new(0));
    let mut processor = FixtureProcessor::new(Arc::clone(&live)); let mut writer = Writer::new(Arc::clone(&live));
    let summary = entity_stream::run_ndjson(&mut Cursor::new(bytes), &mut writer, &mut processor, transport(), &mut Continue).unwrap();
    assert_eq!(summary.records, 4); assert_eq!(summary.snapshots, 3); assert_eq!(summary.documents, 2);
    assert_eq!(summary.input_bytes, bytes.len() as u64); assert_eq!(summary.output_bytes, writer.bytes.len() as u64);
    assert_eq!(processor.calls, 3); assert_eq!(processor.acknowledged, 3); assert_eq!(processor.abandoned, 0);
    assert_eq!(processor.ids, vec![vec!["a".to_owned()], Vec::<String>::new(), vec!["a".to_owned()]]);
    assert_eq!(processor.ledger.summary.reserved_model_work, work(60));
    assert_eq!(live.load(Ordering::SeqCst), 0);
    let frames = events(&writer.bytes);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(frame["protocol"], ENTITY_STREAM_PROTOCOL); assert_eq!(frame["event"], "corpus");
        assert_eq!(frame["epoch"], index + 1); assert_eq!(frame["result"]["cluster_scope"], "epoch_local");
    }
    assert_eq!(frames[0]["through_request_seq"], 2); assert_eq!(frames[1]["through_request_seq"], 3);
    assert_eq!(frames[2]["through_request_seq"], 4);
    assert_eq!(frames[0]["eof"], false); assert_eq!(frames[1]["eof"], false); assert_eq!(frames[2]["eof"], true);
    assert_eq!(frames[1]["result"]["document_count"], 0);
}

#[test]
fn eof_after_flush_and_empty_input_do_not_invent_an_extra_snapshot() {
    for (bytes, epochs, records) in [(b"".as_slice(), 0, 0), (b"{\"flush\":true}\n".as_slice(), 1, 1)] {
        let live = Arc::new(AtomicUsize::new(0)); let mut processor = FixtureProcessor::new(Arc::clone(&live));
        let mut writer = Writer::new(Arc::clone(&live));
        let summary = entity_stream::run_ndjson(&mut Cursor::new(bytes), &mut writer, &mut processor, transport(), &mut Continue).unwrap();
        assert_eq!(summary.snapshots, epochs); assert_eq!(summary.records, records); assert_eq!(summary.documents, 0);
        assert_eq!(processor.calls as u64, epochs);
        assert_eq!(processor.ledger.summary.reserved_model_work, work(0));
    }
}

#[test]
fn malformed_or_duplicate_late_record_cannot_publish_a_pending_epoch() {
    for invalid in ["{\"id\":\"a\",\"id\":\"b\",\"text\":\"x\"}", "{\"id\":\"a\",\"text\":\"duplicate\"}",
        "{\"flush\":true,\"extra\":1}", "{\"id\":\"b\",\"text\":\"x\",\"mentions\":[]}"] {
        let bytes = format!("{{\"id\":\"a\",\"text\":\"first\"}}\n{invalid}\n");
        let live = Arc::new(AtomicUsize::new(0)); let mut processor = FixtureProcessor::new(Arc::clone(&live));
        let mut writer = Writer::new(live);
        assert!(entity_stream::run_ndjson(&mut Cursor::new(bytes), &mut writer, &mut processor, transport(), &mut Continue).is_err());
        assert_eq!(processor.calls, 0); assert!(writer.bytes.is_empty());
    }
    let bytes = b"{\"id\":\"a\",\"text\":\"first\"}\n{\"flush\":true}\n{\"id\":\"b\",\"text\":\"pending\"}\nnot-json\n";
    let live = Arc::new(AtomicUsize::new(0)); let mut processor = FixtureProcessor::new(Arc::clone(&live));
    let mut writer = Writer::new(live);
    assert!(entity_stream::run_ndjson(&mut Cursor::new(bytes), &mut writer, &mut processor, transport(), &mut Continue).is_err());
    assert_eq!(processor.calls, 1); assert_eq!(processor.acknowledged, 1);
    assert_eq!(events(&writer.bytes).len(), 1);
    assert!(!String::from_utf8(writer.bytes).unwrap().contains("run_complete"));
}

#[test]
fn partial_write_flush_and_complete_output_cap_failure_abandon_without_retry_or_next_epoch() {
    let bytes = b"{\"id\":\"a\",\"text\":\"first\"}\n{\"flush\":true}\n{\"id\":\"b\",\"text\":\"second\"}\n";
    for failure in 0..3 {
        let live = Arc::new(AtomicUsize::new(0)); let mut processor = FixtureProcessor::new(Arc::clone(&live));
        let mut writer = Writer::new(Arc::clone(&live)); let mut limits = transport();
        match failure { 0 => writer.fail_after = Some(7), 1 => writer.fail_flush = true,
            _ => limits.max_output_bytes = 1 }
        let mut reader = Cursor::new(bytes);
        let result = entity_stream::run_ndjson(&mut reader, &mut writer, &mut processor, limits, &mut Continue);
        if failure < 2 { assert!(matches!(result, Err(EntityStreamError::OutputIo))); }
        else { assert!(matches!(result, Err(EntityStreamError::OutputLimit))); assert!(writer.bytes.is_empty()); }
        assert_eq!(processor.calls, 1); assert_eq!(processor.acknowledged, 0); assert_eq!(processor.abandoned, 1);
        assert_eq!(processor.ledger.state, State::Failed); assert!(processor.ledger.begin().is_err());
        assert_eq!(live.load(Ordering::SeqCst), 0); assert!(reader.position() < bytes.len() as u64);
        if failure == 0 { assert_eq!(writer.bytes.len(), 7); assert_eq!(writer.writes, 2); assert_eq!(writer.flushes, 0); }
        if failure == 1 { assert_eq!(writer.writes, 1); assert_eq!(writer.flushes, 1); }
    }
}

fn provenance() -> Provenance {
    Provenance { scope: "real-source-current-candidate-int4", evidence: "non_authoritative", task: "resolve-corpus",
        model_id: "fixture-only", source_revision: "fixture-only", source_root_sha256: "00".repeat(32),
        model_content_sha256: "01".repeat(32), candidate_format: "fixture-only".to_owned(),
        quant_recipe: "fixture-only".to_owned(), group_width: 32, integer_kernel: "fixture-only", cluster_scope: "epoch_local",
        input_encoding: None }
}
#[test]
fn footer_has_final_record_sequence_and_never_claims_a_global_snapshot() {
    let summary = Int4EntityCorpusSummary { transport: EntityStreamSummary {
        records: 4, snapshots: 2, documents: 2, input_bytes: 100, output_bytes: 999 }, ..Default::default() };
    let bytes = footer_bytes(&provenance(), &summary, summary.transport.output_bytes + FOOTER_BYTES).unwrap();
    let frames = events(&bytes); assert_eq!(frames.len(), 1);
    let frame = &frames[0];
    assert_eq!(frame["protocol"], ENTITY_STREAM_PROTOCOL); assert_eq!(frame["event"], "run_complete");
    assert_eq!(frame["epoch"], 2); assert_eq!(frame["through_request_seq"], 4); assert_eq!(frame["eof"], true);
    assert_eq!(frame["provenance"]["cluster_scope"], "epoch_local");
    assert_eq!(frame["provenance"]["evidence"], "non_authoritative");
    assert_eq!(frame["summary"]["transport"]["output_bytes"], 999);
    assert!(frame.get("result").is_none());
    let exact = summary.transport.output_bytes + bytes.len() as u64;
    assert!(footer_bytes(&provenance(), &summary, exact).is_ok());
    assert!(footer_bytes(&provenance(), &summary, exact - 1).is_err());
    let empty = footer_bytes(&provenance(), &Int4EntityCorpusSummary::default(), FOOTER_BYTES).unwrap();
    assert_eq!(events(&empty)[0]["epoch"], 0);
    let mut excessive = provenance(); excessive.source_root_sha256 = "x".repeat(FOOTER_BYTES as usize);
    assert!(footer_bytes(&excessive, &summary, u64::MAX).is_err());
}

#[test]
fn all_cancellation_causes_survive_native_transport_and_post_drain_terminal_checks() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let entity = || entities::execution_error(Int4EntityError::Graph(crate::corpus::resolve::ResolveError::Cancelled(cause)));
        for error in [Int4EntityCorpusError::Host(entity()), Int4EntityCorpusError::Transport(EntityStreamError::Handler(entity())),
            Int4EntityCorpusError::Transport(EntityStreamError::Resolution(crate::corpus::resolve::ResolveError::Cancelled(cause))),
            Int4EntityCorpusError::Host(native_error(StrictInt4Error::Cancelled(cause)))] {
            assert_eq!(error.cancellation(), Some(cause));
        }
        let token = CancellationToken::default(); token.cancel(cause);
        assert_eq!(terminal_checkpoint(Instant::now() + Duration::from_secs(1), &token).unwrap_err().cancellation(), Some(cause));
    }
    assert_eq!(terminal_checkpoint(Instant::now(), &CancellationToken::default()).unwrap_err().cancellation(), Some(Deadline));
    assert!(terminal_checkpoint(Instant::now() + Duration::from_secs(1), &CancellationToken::default()).is_ok());
    let scrubbed = Int4EntityCorpusError::Host(HostedError::Limits("private fixture diagnostic"));
    assert!(!format!("{scrubbed:?}").contains("private fixture"));
}

#[test]
fn owned_completion_and_errors_cross_the_physical_handoff() {
    fn send<T: Send + 'static>() {}
    send::<HostedInt4EntityCorpus<Vec<u8>>>();
    send::<Int4EntityCorpusError>();
    send::<Input<Cursor<Vec<u8>>, Vec<u8>>>();
}


fn cohort_schedule() -> Int4EntitySchedule {
    Int4EntitySchedule { ner_cohort_chunks: Some(3), pair_cohort_pairs: Some(2) }
}
fn physical_charge() -> Int4EntityCorpusCohortSummary {
    Int4EntityCorpusCohortSummary { schedule: cohort_schedule(), ner_cohorts: 1,
        ner_group_steps: 1, ner_projection_groups: 1, pair_cohorts: 1,
        pair_group_steps: 1, pair_projection_groups: 1 }
}

#[test]
fn corpus_cohorts_share_oneoff_phase_peak_and_keep_serial_quote_unchanged() {
    let task = task(); let t = transport(); let schedule = cohort_schedule();
    let serial = quote(&task, t).unwrap();
    assert_eq!(serial, Int4EntityCorpusHostRequirements::for_config_with_schedule(
        &task, t, native(), 4096, 8192, 4096, 32, None).unwrap());
    let host = Int4EntityCohortHostRequirements::for_config(&task, native(), 4096, 8192, schedule, 32).unwrap();
    let cohort = Int4EntityCorpusHostRequirements::for_config_with_schedule(
        &task, t, native(), 4096, 8192, 4096, 32, Some(schedule)).unwrap();
    assert_eq!(cohort.input_payload_bytes, serial.input_payload_bytes);
    assert_eq!(cohort.retained_bytes, serial.retained_bytes + host.preparation_bytes - 4096);
    assert_eq!(cohort.temporary_bytes, host.temporary_bytes);
    assert_eq!(cohort.kv_bytes, host.kv_bytes);
    assert_eq!(cohort.scratch_bytes, host.scratch_bytes);
    assert_eq!(cohort.cleanup_bytes, host.cleanup_bytes);
    assert_eq!(cohort.output_bytes, output_reserve((t.max_output_line_bytes as u64).max(host.max_result_bytes)).unwrap()
        + output_reserve(FOOTER_BYTES).unwrap());
    assert_eq!(cohort.total_bytes().unwrap(), cohort.retained_bytes + cohort.temporary_bytes
        + cohort.output_bytes + cohort.kv_bytes + cohort.scratch_bytes + cohort.cleanup_bytes);
    for stage in 0..2 {
        let mut capped = task.clone();
        if stage == 0 { capped.ner_budget.max_kv_bytes -= 1; }
        else { capped.scoring.planning.per_head.max_kv_bytes -= 1; }
        assert!(Int4EntityCorpusHostRequirements::for_config_with_schedule(
            &capped, t, native(), 4096, 8192, 4096, 32, Some(schedule)).is_err());
    }
    assert!(Int4EntityCorpusHostRequirements::for_config_with_schedule(
        &task, t, native(), 4096, 8192, 4096, 32, Some(Int4EntitySchedule::default())).is_err());
}

#[test]
fn cohort_epochs_and_empty_flush_accumulate_physical_work_without_renewing_any_allowance() {
    let schedule = cohort_schedule();
    let mut ledger = Ledger::with_schedule(&task(), Some(schedule));
    for count in 1..=2 {
        ledger.begin().unwrap();
        ledger.complete_with_cohort(charge(), Some(physical_charge())).unwrap();
        let before_delivery = ledger.remaining;
        ledger.acknowledge().unwrap();
        assert_eq!(ledger.remaining, before_delivery);
        assert_eq!(ledger.summary.cohort.unwrap().ner_cohorts, count);
        assert_eq!(ledger.summary.cohort.unwrap().pair_cohorts, count);
    }
    assert_eq!(ledger.remaining.work, work(40));
    assert_eq!(ledger.remaining.scoring, work(98));
    assert_eq!(ledger.remaining.masks, 20);
    assert_eq!(ledger.remaining.verification, GroundingBudget { max_fields: 96, max_matches: 94, max_scan_steps: 92 });
    assert_eq!(ledger.summary.reserved_model_work, work(60));
    assert_eq!(ledger.summary.model_work, work(4));
    let remaining = ledger.remaining; let summary = ledger.summary;
    ledger.begin().unwrap();
    ledger.complete_with_cohort(zero_charge(), Some(Int4EntityCorpusCohortSummary::empty(schedule))).unwrap();
    ledger.acknowledge().unwrap();
    assert_eq!(ledger.remaining, remaining);
    assert_eq!(ledger.summary, summary);
    ledger.begin().unwrap();
    assert!(ledger.complete_with_cohort(charge(), Some(physical_charge())).is_err());
    assert_eq!(ledger.state, State::Failed);
    assert_eq!(ledger.remaining, remaining);
    assert_eq!(ledger.summary, summary);
    assert!(ledger.begin().is_err());
}

#[test]
fn missing_or_different_cohort_schedule_and_physical_counter_overflow_fail_atomically() {
    let schedule = cohort_schedule();
    for axis in 0..9 {
        let mut ledger = Ledger::with_schedule(&task(), Some(schedule));
        let mut next = Some(physical_charge());
        match axis {
            0 => next = None,
            1 => next.as_mut().unwrap().schedule.ner_cohort_chunks = Some(1),
            2 => next.as_mut().unwrap().schedule.pair_cohort_pairs = None,
            3 => ledger.summary.cohort.as_mut().unwrap().ner_cohorts = u64::MAX,
            4 => ledger.summary.cohort.as_mut().unwrap().ner_group_steps = u64::MAX,
            5 => ledger.summary.cohort.as_mut().unwrap().ner_projection_groups = u64::MAX,
            6 => ledger.summary.cohort.as_mut().unwrap().pair_cohorts = u64::MAX,
            7 => ledger.summary.cohort.as_mut().unwrap().pair_group_steps = u64::MAX,
            _ => ledger.summary.cohort.as_mut().unwrap().pair_projection_groups = u64::MAX,
        }
        let remaining = ledger.remaining; let summary = ledger.summary;
        ledger.begin().unwrap();
        assert!(ledger.complete_with_cohort(charge(), next).is_err(), "axis {axis}");
        assert_eq!(ledger.state, State::Failed);
        assert_eq!(ledger.remaining, remaining);
        assert_eq!(ledger.summary, summary);
    }
    let mut serial = Ledger::new(&task());
    serial.begin().unwrap();
    assert!(serial.complete_with_cohort(zero_charge(), Some(physical_charge())).is_err());
    assert_eq!(serial.summary, Int4EntityCorpusSummary::default());
}

#[test]
fn serial_footer_omits_schedule_and_empty_cohort_footer_retains_the_selected_phases() {
    let serial = Int4EntityCorpusSummary::default();
    let serial_frame = events(&footer_bytes(&provenance(), &serial, FOOTER_BYTES).unwrap()).remove(0);
    assert!(serial_frame["summary"].get("cohort").is_none());
    let schedule = cohort_schedule();
    let ledger = Ledger::with_schedule(&task(), Some(schedule));
    let frame = events(&footer_bytes(&provenance(), &ledger.summary, FOOTER_BYTES).unwrap()).remove(0);
    assert_eq!(frame["epoch"], 0);
    assert_eq!(frame["summary"]["cohort"]["schedule"]["ner_cohort_chunks"], 3);
    assert_eq!(frame["summary"]["cohort"]["schedule"]["pair_cohort_pairs"], 2);
    for name in ["ner_cohorts", "ner_group_steps", "ner_projection_groups",
        "pair_cohorts", "pair_group_steps", "pair_projection_groups"] {
        assert_eq!(frame["summary"]["cohort"][name], 0);
    }
    assert_eq!(ledger.remaining.work, task().max_model_work);
    fn send<T: Send + 'static>() {}
    send::<Int4EntityCorpusCohortSummary>();
    send::<Int4EntityCorpusHostRequirements>();
}

#[test]
fn corpus_team_capacity_prices_both_orders_and_the_larger_discovery_phase() {
    assert_eq!(team_projection_rows(None).unwrap(), 1);
    assert_eq!(team_projection_rows(Some(cohort_schedule())).unwrap(), 4);
    assert_eq!(team_projection_rows(Some(Int4EntitySchedule {
        ner_cohort_chunks: Some(9), pair_cohort_pairs: Some(2) })).unwrap(), 9);
    for schedule in [
        Int4EntitySchedule { ner_cohort_chunks: Some(0), pair_cohort_pairs: None },
        Int4EntitySchedule { ner_cohort_chunks: Some(65), pair_cohort_pairs: None },
        Int4EntitySchedule { ner_cohort_chunks: None, pair_cohort_pairs: Some(33) },
    ] {
        assert!(team_projection_rows(Some(schedule)).is_err());
    }
}

#[test]
fn row_team_footer_has_one_physical_total_without_changing_semantic_work() {
    let mut ledger = Ledger::new(&task());
    ledger.begin().unwrap();
    ledger.complete(charge()).unwrap();
    ledger.acknowledge().unwrap();
    let semantic = ledger.summary;
    let receipt = Int4ComputeReceipt { schedule: "int4-output-row-team-v1", compute_threads: 3,
        completed_projections: 12, completed_rows: 60, completed_worker_rows: 40 };
    ledger.summary.compute = Some(receipt);
    let frame = events(&footer_bytes(&provenance(), &ledger.summary, FOOTER_BYTES).unwrap()).remove(0);
    assert_eq!(frame["summary"]["compute"], serde_json::to_value(receipt).unwrap());
    assert_eq!(frame["summary"]["model_work"], serde_json::to_value(semantic.model_work).unwrap());
    assert!(frame["summary"].get("cohort").is_none());
    let before = ledger.remaining;
    ledger.begin().unwrap();
    ledger.complete(zero_charge()).unwrap();
    ledger.acknowledge().unwrap();
    assert_eq!(ledger.remaining, before);
    assert_eq!(ledger.summary.compute, Some(receipt));

    let serial = events(&footer_bytes(&provenance(), &semantic, FOOTER_BYTES).unwrap()).remove(0);
    assert!(serial["summary"].get("compute").is_none());
    let empty = Int4EntityCorpusSummary {
        compute: Some(Int4ComputeReceipt { completed_projections: 0, completed_rows: 0,
            completed_worker_rows: 0, ..receipt }), ..Default::default()
    };
    let frame = events(&footer_bytes(&provenance(), &empty, FOOTER_BYTES).unwrap()).remove(0);
    assert_eq!(frame["summary"]["compute"]["completed_projections"], 0);
    assert_eq!(frame["summary"]["model_work"], serde_json::to_value(Int4Work::default()).unwrap());
}

#[test]
fn combined_corpus_footer_keeps_cohort_totals_and_one_compute_receipt_without_refunding_work() {
    let schedule = cohort_schedule();
    let mut ledger = Ledger::with_schedule(&task(), Some(schedule));
    ledger.begin().unwrap();
    ledger.complete_with_cohort(charge(), Some(physical_charge())).unwrap();
    ledger.acknowledge().unwrap();
    let receipt = Int4ComputeReceipt { schedule: "int4-output-row-team-v1", compute_threads: 4,
        completed_projections: 12, completed_rows: 60, completed_worker_rows: 45 };
    ledger.summary.compute = Some(receipt);
    let before = ledger.remaining;
    let summary = ledger.summary;
    ledger.begin().unwrap();
    ledger.complete_with_cohort(zero_charge(), Some(Int4EntityCorpusCohortSummary::empty(schedule))).unwrap();
    ledger.acknowledge().unwrap();
    assert_eq!(ledger.remaining, before);
    assert_eq!(ledger.summary, summary);
    let frame = events(&footer_bytes(&provenance(), &ledger.summary, FOOTER_BYTES).unwrap()).remove(0);
    assert_eq!(frame["summary"]["cohort"], serde_json::to_value(physical_charge()).unwrap());
    assert_eq!(frame["summary"]["compute"], serde_json::to_value(receipt).unwrap());
    assert_eq!(frame["summary"]["reserved_model_work"], serde_json::to_value(summary.reserved_model_work).unwrap());
}

#[test]
fn terminal_cancellation_during_flush_cannot_return_success_or_retry_the_writer() {
    struct CancelOnFlush {
        token: CancellationToken, bytes: Vec<u8>, flushes: usize,
    }
    impl Write for CancelOnFlush {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes += 1;
            self.token.cancel(DecodeCancellationKind::User);
            Ok(())
        }
    }
    let token = CancellationToken::default();
    let mut completed = Completed {
        writer: CancelOnFlush { token: token.clone(), bytes: Vec::new(), flushes: 0 },
        summary: Int4EntityCorpusSummary::default(), provenance: provenance(),
        max_output_bytes: FOOTER_BYTES, deadline: Instant::now() + Duration::from_secs(60),
        cancellation: token,
    };
    let error = finish_completed(&mut completed).unwrap_err();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::User));
    assert_eq!(completed.writer.flushes, 1);
    assert_eq!(events(&completed.writer.bytes)[0]["event"], "run_complete");
    let bytes = completed.writer.bytes.clone();
    assert_eq!(finish_completed(&mut completed).unwrap_err().cancellation(), Some(DecodeCancellationKind::User));
    assert_eq!(completed.writer.bytes, bytes);
    assert_eq!(completed.writer.flushes, 1);
}

fn encoding_planners(compact: bool, total_input: u64) -> (Arc<SourceTaskPlanner>, ResolutionPlanner) {
    use crate::tokenizer::{pinned_controls, untrusted::SafeBpeLimits};
    let registry = pinned_controls::pinned().unwrap();
    let eos = registry.template_controls().entries().iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END).unwrap().id;
    let source = SourceTaskPlanner::pinned(registry.template_controls(), eos).unwrap();
    let resolver = ResolutionPlanner::pinned(registry.template_controls(), eos).unwrap();
    if !compact { return (Arc::new(source), resolver); }
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 8192,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 29 });
    let complete = SafeBpeWorkLimits { max_input_bytes: total_input, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 30, max_pair_bytes: 1 << 33 };
    (Arc::new(source.with_map_document_encoding(policy.clone(), complete).unwrap()),
        resolver.with_document_encoding(policy, complete).unwrap())
}

#[test]
fn compact_corpus_workspace_is_additional_to_the_unchanged_native_and_transport_quote() {
    let quote = quote(&task(), transport()).unwrap();
    let (byte, byte_resolver) = encoding_planners(false, 1 << 20);
    assert_eq!(encoding_requirements(quote, &byte, &byte_resolver).unwrap(), quote);
    let (compact, resolver) = encoding_planners(true, 1 << 20);
    let extra = compact.map_document_encoding_workspace_bytes().unwrap()
        + resolver.document_encoding_workspace_bytes().unwrap();
    let admitted = encoding_requirements(quote, &compact, &resolver).unwrap();
    assert_eq!(admitted.retained_bytes, quote.retained_bytes + extra);
    assert_eq!(admitted.total_bytes().unwrap(), quote.total_bytes().unwrap() + extra);
    assert_eq!(admitted.native, quote.native);
    assert_eq!(admitted.input_payload_bytes, quote.input_payload_bytes);
    let mut overflow = quote; overflow.retained_bytes = u64::MAX;
    assert!(encoding_requirements(overflow, &compact, &resolver).is_err());
}

#[test]
fn compact_epochs_get_fresh_counters_but_chunk_reconstruction_cannot_renew_them() {
    let (base, _) = encoding_planners(true, 5);
    let first = source_snapshot(&base).unwrap();
    let second = source_snapshot(&base).unwrap();
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(first.template_digest(), second.template_digest());
    first.source_encoder().encode_with_control("Smith", 8192, 8192, &mut || None).unwrap();
    assert_eq!(first.map_document_encoding_work().unwrap().unwrap().input_bytes(), 5);
    assert!(first.source_encoder().encode_with_control("Smith", 8192, 8192, &mut || None).is_err());
    assert_eq!(base.map_document_encoding_work().unwrap().unwrap().input_bytes(), 0);
    assert_eq!(second.map_document_encoding_work().unwrap().unwrap().input_bytes(), 0);
    second.source_encoder().encode_with_control("Smith", 8192, 8192, &mut || None).unwrap();
    let (byte, _) = encoding_planners(false, 5);
    assert!(Arc::ptr_eq(&byte, &source_snapshot(&byte).unwrap()));
}

#[test]
fn compact_epoch_and_terminal_provenance_name_both_independent_phase_allowances() {
    let (source, resolver) = encoding_planners(true, 1 << 20);
    let configured = provenance().with_encoding(&source, &resolver);
    let value = serde_json::to_value(&configured).unwrap();
    let encoding = &value["input_encoding"];
    assert_eq!(encoding["scope"], "separate_ner_snapshot_and_resolution_graph_allowances_per_epoch");
    assert_eq!(encoding["ner"]["policy"], serde_json::to_value(source.document_encoding()).unwrap());
    assert_eq!(encoding["resolution"]["policy"], serde_json::to_value(resolver.document_encoding()).unwrap());
    assert_eq!(encoding["ner"]["complete_work_limits"],
        serde_json::to_value(source.map_document_encoding_limits().unwrap()).unwrap());
    assert_eq!(encoding["resolution"]["complete_work_limits"],
        serde_json::to_value(resolver.document_encoding_limits().unwrap()).unwrap());
    let footer = footer_bytes(&configured, &Int4EntityCorpusSummary::default(), FOOTER_BYTES).unwrap();
    assert_eq!(events(&footer)[0]["provenance"]["input_encoding"], *encoding);
    let (byte, resolver) = encoding_planners(false, 1 << 20);
    let bytes = serde_json::to_value(provenance().with_encoding(&byte, &resolver)).unwrap();
    assert!(bytes.get("input_encoding").is_none());
}

#[test]
fn compact_resolver_epochs_share_tables_without_sharing_work_counters() {
    let (_, resolver) = encoding_planners(true, 1 << 20);
    let resolver = Arc::new(resolver);
    let first = resolution_snapshot(&resolver).unwrap();
    let second = resolution_snapshot(&resolver).unwrap();
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(first.template_digest(), second.template_digest());
    assert_eq!(first.document_encoding_work().unwrap(), Some(crate::tokenizer::untrusted::SafeBpeWork::default()));
    assert_eq!(second.document_encoding_work().unwrap(), Some(crate::tokenizer::untrusted::SafeBpeWork::default()));
    let (_, byte) = encoding_planners(false, 1 << 20);
    let byte = Arc::new(byte);
    assert!(Arc::ptr_eq(&byte, &resolution_snapshot(&byte).unwrap()));
}
