//! Model-free admission, lifetime accounting and delivery regressions.
//! The wire fixture has no model, tokenizer, score or inference authority.
use super::*;
use std::{io::Cursor, sync::atomic::{AtomicUsize, Ordering}};
use crate::{batch::source::SourceMaskBudget, corpus::native_resolve::NativeResolveLimits,
    tasks::{ir::TaskBudget, source_planning::SourcePlanningLimits}};

fn work(n: u64) -> Int8Work {
    Int8Work { forward_positions: n, projected_logits: n, attention_pairs: n,
        projections: ProjectionWork { dot_products: n, multiply_accumulates: n } }
}
fn axis(value: &mut Int8Work, index: usize) -> &mut u64 {
    match index { 0 => &mut value.forward_positions, 1 => &mut value.projected_logits,
        2 => &mut value.attention_pairs, 3 => &mut value.projections.dot_products,
        _ => &mut value.projections.multiply_accumulates }
}
fn task() -> Int8EntityConfig {
    let budget = TaskBudget { max_input_tokens: 64, max_output_tokens: 16, max_output_bytes: 4096,
        max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(128).unwrap().kv_bytes };
    let mut source_planning = SourcePlanningLimits::default(); source_planning.max_context_tokens = 128;
    let mut planning = NativeResolveLimits::default(); planning.max_context_tokens = 128; planning.per_head = budget;
    Int8EntityConfig { ner: Default::default(), ner_budget: budget, source_planning,
        masks: SourceMaskBudget { per_mask: Default::default(), max_visits_per_item: 10, max_visits_per_run: 100 },
        resolution: Default::default(), graph: Default::default(),
        scoring: Int8ResolveLimits { planning, max_model_work: work(100) },
        verification: GroundingBudget { max_fields: 100, max_matches: 100, max_scan_steps: 100 },
        max_model_work: work(100), max_result_bytes: 4096 }
}
fn native() -> NativeLimits {
    NativeLimits { context_tokens: 128, allocator_reserve_bytes: 4096,
        run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: 100, cleanup_reserve_bytes: 4096 } }
}
fn transport() -> EntityStreamLimits {
    EntityStreamLimits { max_line_bytes: 1024, max_document_bytes: 512, max_corpus_bytes: 4096,
        max_documents: 16, max_input_bytes: 65_536, max_records: 100, max_snapshots: 10,
        max_output_line_bytes: 8192, max_output_bytes: 65_536 }
}
fn quote(task: &Int8EntityConfig, transport: EntityStreamLimits, prefill: Option<Int8PrefillLimits>)
    -> Result<Int8EntityCorpusHostRequirements, HostedError> {
    Int8EntityCorpusHostRequirements::for_config(task, None, 0, transport, native(), 4096, 8192, 4096, prefill)
}
fn charge() -> Charge {
    Charge { reserved: work(30), actual: work(2), scoring: work(1), masks_reserved: 40, masks_actual: 1,
        verification: EntityVerificationWork { fields: 2, matches: 3, scan_steps: 4 } }
}
fn zero() -> Charge {
    Charge { reserved: work(0), actual: work(0), scoring: work(0), masks_reserved: 0, masks_actual: 0,
        verification: EntityVerificationWork::default() }
}

#[test]
fn complete_quote_prices_originals_copies_hostile_json_native_prefill_and_footer() {
    let task = task(); let t = transport(); let q = quote(&task, t, None).unwrap();
    let native = Int8MemoryRequirement::for_context(128).unwrap();
    assert_eq!(q.input_payload_bytes, 4 * t.max_corpus_bytes as u64 + 1024 * t.max_documents as u64);
    assert_eq!(q.retained_bytes, q.input_payload_bytes + 32 * t.max_line_bytes as u64 + 4096 + 4096);
    assert_eq!(q.temporary_bytes, 8192 + 4 * task.ner_budget.max_output_bytes + 8 * u64::from(task.ner_budget.max_output_tokens));
    assert_eq!(q.output_bytes, 4 * t.max_output_line_bytes as u64 + 4096 + 4 * FOOTER_BYTES + 4096);
    assert_eq!(q.kv_bytes, native.kv_bytes);
    assert_eq!(q.scratch_bytes, native.rope_bytes + native.scratch_payload_bound + 4096);
    let prefill = Int8PrefillLimits { max_batch_rows: 3,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(3).unwrap() };
    let grouped = quote(&task, t, Some(prefill)).unwrap();
    assert_eq!(grouped.total_bytes().unwrap(), q.total_bytes().unwrap() + prefill.max_extra_scratch_bytes);
    let mut short = t; short.max_output_line_bytes = 128;
    assert_eq!(quote(&task, short, None).unwrap().output_bytes, 4 * task.max_result_bytes as u64 + 4096 + 4 * FOOTER_BYTES + 4096);
}

#[test]
fn invalid_geometry_is_refused_without_private_input_or_model_access() {
    for index in 0..13 {
        let mut task = task(); let mut t = transport();
        match index { 0 => t.max_line_bytes = 0, 1 => t.max_records = 0, 2 => t.max_snapshots = 0,
            3 => t.max_output_bytes = FOOTER_BYTES, 4 => t.max_output_line_bytes = 1,
            5 => t.max_documents = task.graph.max_documents + 1,
            6 => t.max_corpus_bytes = task.graph.max_input_bytes + 1,
            7 => t.max_document_bytes = task.source_planning.max_input_bytes + 1,
            8 => task.ner_budget.max_kv_bytes -= 1, 9 => task.scoring.planning.per_head.max_kv_bytes -= 1,
            10 => task.resolution.minimum_margin_milli = 0, 11 => task.graph.max_cluster_checks = 0,
            _ => task.source_planning.max_passages = 0 }
        assert!(quote(&task, t, None).is_err(), "axis {index}");
    }
    assert!(Int8EntityCorpusHostRequirements::for_config(&task(), None, 1, transport(), native(), 4096, 8192, 4096, None).is_err());
    for (prep, graph, io) in [(0, 8192, 4096), (4096, 0, 4096), (4096, 8192, 0), (u64::MAX, 8192, 4096)] {
        assert!(Int8EntityCorpusHostRequirements::for_config(&task(), None, 0, transport(), native(), prep, graph, io, None).is_err());
    }
    let mut q = quote(&task(), transport(), None).unwrap(); q.cleanup_bytes = u64::MAX;
    assert!(q.total_bytes().is_err());
}

#[test]
fn early_eos_and_successful_delivery_do_not_refund_model_mask_or_verification_work() {
    let mut ledger = Ledger::new(&task());
    for _ in 0..2 {
        ledger.begin().unwrap(); ledger.complete(charge()).unwrap();
        let reserved = ledger.remaining; ledger.acknowledge().unwrap(); assert_eq!(ledger.remaining, reserved);
    }
    assert_eq!(ledger.remaining.work, work(40)); assert_eq!(ledger.remaining.scoring, work(98));
    assert_eq!(ledger.remaining.masks, 20);
    assert_eq!(ledger.remaining.verification, GroundingBudget { max_fields: 96, max_matches: 94, max_scan_steps: 92 });
    assert_eq!(ledger.summary.reserved_model_work, work(60)); assert_eq!(ledger.summary.model_work, work(4));
    let before = ledger.remaining; ledger.begin().unwrap(); assert!(ledger.complete(charge()).is_err());
    assert_eq!(ledger.remaining, before); assert_eq!(ledger.state, State::Failed); assert!(ledger.begin().is_err());
}

#[test]
fn each_whole_invocation_axis_is_atomic_and_poisoned_on_overdraft() {
    for index in 0..14 {
        let mut ledger = Ledger::new(&task()); let before = ledger.remaining; let mut c = zero();
        match index { 0..=4 => *axis(&mut c.reserved, index) = 101,
            5..=9 => *axis(&mut c.scoring, index - 5) = 101, 10 => c.masks_reserved = 101,
            11 => c.verification.fields = 101, 12 => c.verification.matches = 101, _ => c.verification.scan_steps = 101 }
        ledger.begin().unwrap(); assert!(ledger.complete(c).is_err(), "axis {index}");
        assert_eq!(ledger.remaining, before); assert_eq!(ledger.summary, Int8EntityCorpusSummary::default());
        assert_eq!(ledger.state, State::Failed); assert!(ledger.acknowledge().is_err());
    }
    for index in 0..6 {
        let mut ledger = Ledger::new(&task()); let mut c = zero();
        if index < 5 { *axis(&mut c.actual, index) = 1; } else { c.masks_actual = 1; }
        ledger.begin().unwrap(); assert!(ledger.complete(c).is_err()); assert_eq!(ledger.state, State::Failed);
    }
}

#[test]
fn empty_flush_does_not_refill_exhausted_allowances_and_next_epoch_needs_delivery_ack() {
    let mut ledger = Ledger::new(&task()); let mut all = zero();
    all.reserved = work(100); all.scoring = work(100); all.masks_reserved = 100;
    all.verification = EntityVerificationWork { fields: 100, matches: 100, scan_steps: 100 };
    ledger.begin().unwrap(); ledger.complete(all).unwrap(); ledger.acknowledge().unwrap();
    let empty = ledger.begin().unwrap(); assert!(narrowed_task(&task(), empty, false).is_err());
    let narrowed = narrowed_task(&task(), empty, true).unwrap();
    assert_eq!(narrowed.max_model_work, work(0)); assert_eq!(narrowed.masks.max_visits_per_run, 0);
    ledger.complete(zero()).unwrap(); ledger.acknowledge().unwrap(); assert_eq!(ledger.remaining, empty);
    ledger.begin().unwrap(); ledger.complete(zero()).unwrap();
    assert!(ledger.begin().is_err()); assert_eq!(ledger.state, State::Failed);
}

struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
struct Guard(Arc<AtomicUsize>);
impl Drop for Guard { fn drop(&mut self) { self.0.fetch_sub(1, Ordering::SeqCst); } }
struct Fixture { ledger: Ledger, ids: Vec<Vec<String>>, acknowledged: usize, live: Arc<AtomicUsize> }
impl EntitySnapshotProcessor for Fixture {
    type Output = GuardedOutput<serde_json::Value, Guard>;
    type Error = HostedError;
    fn execute_snapshot<C: DecodeStepControl>(&mut self, documents: Vec<EntityDocument>, _: &mut C) -> Result<Self::Output, Self::Error> {
        self.ledger.begin().map_err(entity_error)?;
        let empty = documents.is_empty(); self.ids.push(documents.into_iter().map(|d| d.id).collect());
        self.ledger.complete(if empty { zero() } else { charge() }).map_err(entity_error)?;
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(GuardedOutput::new(serde_json::json!({"fixture_only":true}), Guard(Arc::clone(&self.live))))
    }
    fn acknowledge_snapshot(&mut self) -> Result<(), Self::Error> {
        assert_eq!(self.live.load(Ordering::SeqCst), 1);
        self.ledger.acknowledge().map_err(entity_error)?; self.acknowledged += 1; Ok(())
    }
    fn abandon_snapshot(&mut self) { self.ledger.state = State::Failed; }
}
struct Writer { bytes: Vec<u8>, live: Arc<AtomicUsize>, fail_flush: bool }
impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        assert_eq!(self.live.load(Ordering::SeqCst), 1); self.bytes.extend_from_slice(bytes); Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        assert_eq!(self.live.load(Ordering::SeqCst), 1);
        if self.fail_flush { Err(std::io::Error::other("private fixture")) } else { Ok(()) }
    }
}
fn fixture(fail_flush: bool) -> (Fixture, Writer) {
    let live = Arc::new(AtomicUsize::new(0));
    (Fixture { ledger: Ledger::new(&task()), ids: Vec::new(), acknowledged: 0, live: Arc::clone(&live) },
        Writer { bytes: Vec::new(), live, fail_flush })
}
#[test]
fn protocol_reuses_ids_only_after_complete_epochs_preserving_empty_flush_and_eof() {
    let bytes = b"{\"id\":\"a\",\"text\":\"Alice\"}\n{\"flush\":true}\n{\"flush\":true}\n{\"id\":\"a\",\"text\":\"Again\"}";
    let (mut processor, mut writer) = fixture(false);
    let summary = entity_stream::run_ndjson(&mut Cursor::new(bytes), &mut writer, &mut processor, transport(), &mut Continue).unwrap();
    assert_eq!(summary.snapshots, 3); assert_eq!(summary.records, 4); assert_eq!(summary.documents, 2);
    assert_eq!(processor.ids, vec![vec!["a".to_owned()], vec![], vec!["a".to_owned()]]);
    assert_eq!(processor.acknowledged, 3); assert_eq!(processor.live.load(Ordering::SeqCst), 0);
    assert_eq!(processor.ledger.summary.reserved_model_work, work(60));
    assert!(!String::from_utf8(writer.bytes).unwrap().contains("run_complete"));
}
#[test]
fn failed_flush_abandons_without_retry_and_late_invalid_record_keeps_only_completed_epoch() {
    let bytes = b"{\"id\":\"a\",\"text\":\"first\"}\n{\"flush\":true}\n{\"id\":\"b\",\"text\":\"second\"}\n";
    let (mut processor, mut writer) = fixture(true); let mut reader = Cursor::new(bytes);
    assert!(matches!(entity_stream::run_ndjson(&mut reader, &mut writer, &mut processor, transport(), &mut Continue), Err(EntityStreamError::OutputIo)));
    assert_eq!(processor.acknowledged, 0); assert_eq!(processor.ids.len(), 1); assert_eq!(processor.ledger.state, State::Failed);
    assert!(reader.position() < bytes.len() as u64); assert_eq!(processor.live.load(Ordering::SeqCst), 0);
    let bytes = b"{\"id\":\"a\",\"text\":\"first\"}\n{\"flush\":true}\n{\"id\":\"b\",\"text\":\"pending\",\"mentions\":[]}\n";
    let (mut processor, mut writer) = fixture(false);
    assert!(entity_stream::run_ndjson(&mut Cursor::new(bytes), &mut writer, &mut processor, transport(), &mut Continue).is_err());
    assert_eq!(processor.acknowledged, 1); assert_eq!(processor.ids.len(), 1);
    assert_eq!(std::str::from_utf8(&writer.bytes).unwrap().lines().count(), 1);
}
fn provenance() -> Provenance {
    Provenance { scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: "resolve-corpus",
        model_id: "fixture-only".into(), source_revision: "fixture-only".into(), logical_model_sha256: "00".repeat(32),
        quant_recipe: "fixture-only".into(), cluster_scope: "epoch_local", chunked: false, prefill_rows: None, input_encoding: None }
}
#[test]
fn footer_counts_delivered_epochs_and_exact_capacity_without_claiming_global_clusters() {
    let summary = Int8EntityCorpusSummary { transport: EntityStreamSummary { snapshots: 2, records: 4,
        documents: 2, input_bytes: 100, output_bytes: 999 }, ..Default::default() };
    let bytes = footer_bytes(&provenance(), &summary, 999 + FOOTER_BYTES).unwrap();
    let frame: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(frame["event"], "run_complete"); assert_eq!(frame["epoch"], 2); assert_eq!(frame["through_request_seq"], 4);
    assert_eq!(frame["provenance"]["cluster_scope"], "epoch_local"); assert!(frame.get("result").is_none());
    let exact = 999 + bytes.len() as u64;
    assert!(footer_bytes(&provenance(), &summary, exact).is_ok()); assert!(footer_bytes(&provenance(), &summary, exact - 1).is_err());
}
#[test]
fn terminal_delivery_stays_fallible_and_cancellation_retains_every_original_cause() {
    struct Refuse;
    impl Write for Refuse {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> { Err(std::io::Error::other("private fixture")) }
        fn flush(&mut self) -> std::io::Result<()> { panic!("no flush after write failure") }
    }
    let mut completed = Completed { writer: Refuse, summary: Int8EntityCorpusSummary::default(), provenance: provenance(),
        max_output_bytes: FOOTER_BYTES, deadline: Instant::now() + Duration::from_secs(1), cancellation: CancellationToken::default() };
    assert!(matches!(finish_completed(&mut completed), Err(Int8EntityCorpusError::OutputIo)));
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let native = Int8EntityCorpusError::Host(HostedError::Native(StrictInt8Error::Cancelled(cause)));
        assert_eq!(native.cancellation(), Some(cause));
        let token = CancellationToken::default(); token.cancel(cause);
        assert_eq!(terminal_checkpoint(Instant::now() + Duration::from_secs(1), &token).unwrap_err().cancellation(), Some(cause));
    }
}

