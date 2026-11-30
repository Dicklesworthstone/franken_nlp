//! Model-free regressions for the exact complete-source contract and ledgers.
use super::*;
use crate::{
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode, Sha256Digest},
    grammar::mask::MaskWorkLimits,
    native_engine::{decode::DecodeCancellationKind, strict_int8::STRICT_INT8_EXECUTION},
    tasks::{mapreduce::{ChunkLimits, ExecutionLimits}, ner::NerOptions,
        keyphrases::KeyphraseOptions},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls},
};
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}

#[test]
fn complete_memory_quote_prices_real_transport_frontier_and_final_output_owners() {
    use super::memory::Int8SourceDocumentMemoryLimits;
    for keyphrases in [false, true] { for reduce in [false, true] {
        let c = config(keyphrases, reduce);
        let transport = crate::batch::BatchLimits { max_line_bytes: 8192, max_document_bytes: 4096,
            max_id_bytes: 128, max_epoch_ids: 64, max_epoch_id_bytes: 8192, max_json_depth: 16,
            max_input_bytes: 1 << 20, max_requests: 64,
            max_output_line_bytes: c.mapping.reduction.max_result_bytes + 4096,
            max_output_bytes: 1 << 30,
            max_work: BatchWork { forward_positions: c.max_model_work.forward_positions,
                projected_logits: c.max_model_work.projected_logits } };
        let limits = Int8SourceDocumentMemoryLimits { context_tokens: 8192,
            allocator_reserve_bytes: 1 << 20, preparation_reserve_bytes: 1 << 20,
            io_reserve_bytes: 65536, reduction_reserve_bytes: 1 << 20, encoding_workspace_bytes: 12345 };
        let q = limits.requirements(&c, transport).unwrap();
        assert_eq!(q.input_bytes, 8192 * 8 + transport.max_output_line_bytes as u64 * 4
            + 64 * 128 + 8192 + (1 << 20) + 65536);
        assert_eq!(q.document_workspace_bytes, c.workspace_bytes(1 << 20).unwrap());
        assert_eq!(q.encoding_workspace_bytes, 12345);
        assert_eq!(q.max_output_tokens, c.max_output_tokens().unwrap());
        assert_eq!(q.output_reservation_bytes, q.max_output_bytes * 4 + q.max_output_tokens * 8 + 4096);
        for axis in 0..7 {
            let mut changed = limits; let mut t = transport;
            match axis { 0 => changed.context_tokens += 1, 1 => changed.preparation_reserve_bytes = 0,
                2 => changed.io_reserve_bytes = 0, 3 => changed.reduction_reserve_bytes = 0,
                4 => changed.encoding_workspace_bytes = u64::MAX,
                5 => t.max_document_bytes += 1,
                _ => t.max_output_line_bytes = c.mapping.reduction.max_result_bytes - 1 }
            assert!(changed.requirements(&c, t).is_err(), "axis {axis}");
        }
    }}
}
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn source_planner() -> Arc<SourceTaskPlanner> {
    let controls = pinned_controls::pinned().unwrap();
    Arc::new(SourceTaskPlanner::pinned(controls.template_controls(),
        EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap()).unwrap())
}
fn identity(p: &SourceTaskPlanner, task: &str) -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"private-source-document-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(), logical_model_digest: d,
        artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(), packing_set_digest: d,
        tokenizer_digest: p.tokenizer_digest(), template_digest: *p.template_digest(), task_spec: task.to_owned(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: "uncompiled".to_owned(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "uncompiled".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None }
}
fn config(keyphrases: bool, reduce: bool) -> Int8SourceDocumentBatchConfig {
    let one = constrained_int8::planned_work(8128, 64).unwrap();
    let work = (0..64).try_fold(Int8Work::default(), |sum, _| sum.checked_add(one)).unwrap();
    let planning = SourcePlanningLimits::default();
    let reduction = if !reduce { SourceDocumentReduction::Independent }
        else if keyphrases { SourceDocumentReduction::Keyphrases(Int8KeyphraseLimits::default()) }
        else { SourceDocumentReduction::Entities(Int8EntityLimits::default()) };
    Int8SourceDocumentBatchConfig {
        task: if keyphrases { SourceMapTask::Keyphrases(KeyphraseOptions::default()) }
            else { SourceMapTask::Ner(NerOptions::default()) },
        budget: TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
            max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(8192).unwrap().kv_bytes },
        planning,
        mapping: Int8SourceMapLimits { chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 6,
                max_chunk_tokens: 6, context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 1024 },
            reduction: ExecutionLimits { map_batch_chunks: 3, reduce_fan_in: 2, ..ExecutionLimits::default() },
            max_model_work: work, mask_limits: MaskWorkLimits::default(), mask_visits_per_chunk: 1000, max_mask_visits: 64_000 },
        reduction, max_model_work: work.checked_add(work).unwrap(), max_mask_visits: 128_000,
        max_verification: scale_verification(planning.source.verification, 128).unwrap(),
        max_reduction_scan_work: reduction.scan_reservation() * 2,
    }
}
fn factory(keyphrases: bool, reduce: bool) -> Int8SourceDocumentBatchPlanner {
    let p = source_planner(); let c = config(keyphrases, reduce); let id = identity(&p, c.task_spec());
    Int8SourceDocumentBatchPlanner::new(p, id, c).unwrap()
}
fn prepared(f: &Int8SourceDocumentBatchPlanner, source: &str) -> PreparedSourceDocument {
    f.prepare_with_control(BatchDocument { id: "opaque".to_owned(), text: source.to_owned(), task_args: None },
        &mut Continue).unwrap()
}
fn context(sequence: u64, epoch: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: sequence, epoch, input_line: sequence, byte_offset: sequence * 128 }
}
fn axis(work: &mut Int8Work, axis: usize) -> &mut u64 {
    match axis { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn records_cannot_replace_the_fixed_policy_or_inject_prepared_authority() {
    for args in [r#", "task_args":{}"#, r#", "task_args":null"#, ""] {
        let json = format!(r#"{{"id":"opaque","text":"private source"{args}}}"#);
        assert!(serde_json::from_str::<BatchDocument<SourceDocumentArgs>>(&json).is_ok());
    }
    for args in ["[]", "0", r#"{"task":"ner"}"#, r#"{"budget":{}}"#, r#"{"identities":[]}"#] {
        let json = format!(r#"{{"id":"opaque","text":"private source","task_args":{args}}}"#);
        assert!(serde_json::from_str::<BatchDocument<SourceDocumentArgs>>(&json).is_err());
    }
}

#[test]
fn every_mode_binds_the_complete_utf8_source_and_all_chunk_identities() {
    for keyphrases in [false, true] { for reduce in [false, true] {
        let f = factory(keyphrases, reduce); let item = prepared(&f, "Alice Bob café 北京 Dave");
        let plan = f.plan(&item.source, &mut Continue).unwrap();
        f.compare(&plan, &item).unwrap();
        assert!(item.chunk_count() > 1); assert_eq!(item.identities.len(), item.chunk_count());
        assert_eq!(item.expected.source_span().byte_start, 0);
        assert_eq!(item.expected.source_span().byte_end, item.source.len());
        let changed = f.plan("Carol Bob café 北京 Dave", &mut Continue).unwrap();
        assert_eq!(f.compare(&changed, &item).unwrap_err().fault.code, BatchCode::Admission);
        let other = factory(keyphrases, reduce);
        assert_eq!(other.compare(&plan, &item).unwrap_err().fault.code, BatchCode::Admission);
        let mut changed = prepared(&f, &item.source);
        changed.identities.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"last chunk changed");
        assert_eq!(f.compare(&plan, &changed).unwrap_err().fault.code, BatchCode::Admission);
    }}
}

#[test]
fn every_native_mask_verification_and_reducer_axis_accumulates_across_flush_epochs() {
    for keyphrases in [false, true] {
        let f = factory(keyphrases, true); let item = prepared(&f, "Alice Bob");
        let mut c = f.config.clone();
        c.max_model_work = item.planned_work().checked_add(item.planned_work()).unwrap();
        c.max_mask_visits = item.reserved_mask_visits() * 2;
        c.max_verification = scale_verification(c.verification_reservation().unwrap(), 2).unwrap();
        for index in 0..10 {
            let mut limited = c.clone();
            match index {
                0..=4 => *axis(&mut limited.max_model_work, index) -= 1,
                5 => limited.max_mask_visits -= 1,
                6 => limited.max_verification.max_fields -= 1,
                7 => limited.max_verification.max_matches -= 1,
                8 => limited.max_verification.max_scan_steps -= 1,
                _ => limited.max_reduction_scan_work -= 1,
            }
            let mut ledger = Ledger::default(); ledger.begin(&limited, &item, context(1, 1)).unwrap();
            let before = (ledger.model, ledger.masks, ledger.fields, ledger.matches, ledger.scans, ledger.reduction_scans);
            ledger.failed = false;
            assert_eq!(ledger.begin(&limited, &item, context(2, 2)).unwrap_err().fault.code, BatchCode::WorkLimit);
            assert_eq!((ledger.model, ledger.masks, ledger.fields, ledger.matches, ledger.scans, ledger.reduction_scans), before);
            assert!(ledger.failed); assert!(ledger.ready().is_err());
        }
    }
}

#[test]
fn mismatched_task_reducer_and_unfunded_original_document_refuse() {
    let mut c = config(false, true);
    c.reduction = SourceDocumentReduction::Keyphrases(Int8KeyphraseLimits::default());
    assert!(c.validate().is_err());
    let mut c = config(true, true);
    c.reduction = SourceDocumentReduction::Entities(Int8EntityLimits::default());
    assert!(c.validate().is_err());
    for index in 0..6 {
        let mut c = config(false, true);
        match index {
            0 => c.max_verification.max_fields = c.verification_reservation().unwrap().max_fields - 1,
            1 => c.max_mask_visits = c.mapping.max_mask_visits - 1,
            2 => c.max_reduction_scan_work = c.reduction.scan_reservation() - 1,
            3 => c.budget.max_kv_bytes -= 1,
            4 => c.mapping.chunks.max_chunks = 257,
            _ => c.task = SourceMapTask::Summarize(Default::default()),
        }
        assert!(c.validate().is_err(), "axis {index}");
    }
}

#[test]
fn cancellation_keeps_its_typed_cause_before_any_source_work() {
    let f = factory(false, false);
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit] {
        let error = f.prepare_with_control(BatchDocument { id: "opaque".to_owned(), text: "Alice".to_owned(),
            task_args: None }, &mut Stop(cause)).err().unwrap();
        assert_eq!(error.fault.cancellation, Some(cause));
    }
}

#[test]
fn live_memory_prices_one_active_document_without_multiplying_by_corpus_length() {
    let mut c = config(false, true); let before = c.workspace_bytes(1024).unwrap();
    c.max_model_work = c.max_model_work.checked_add(c.max_model_work).unwrap();
    c.max_mask_visits *= 2; c.max_verification = scale_verification(c.max_verification, 2).unwrap();
    c.max_reduction_scan_work *= 2;
    assert_eq!(c.workspace_bytes(1024).unwrap(), before);
    c.mapping.chunks.max_chunks /= 2;
    assert!(c.workspace_bytes(1024).unwrap() < before);
}

#[test]
fn bad_original_documents_are_local_but_failed_reconstruction_and_stale_context_are_terminal() {
    let f = factory(false, false);
    let error = f.plan("", &mut Continue).err().unwrap();
    assert_eq!(error.fault.code, BatchCode::DocumentLimit); assert!(!error.stop);
    assert!(f.plan_with_mode("", &mut Continue, true).err().unwrap().stop);
    let item = prepared(&f, "Alice Bob");
    for invalid in [context(1, 2), context(2, 1), BatchRequestContext { input_line: 1, ..context(2, 2) }] {
        let mut ledger = Ledger::default(); ledger.begin(&f.config, &item, context(1, 2)).unwrap();
        ledger.failed = false;
        assert_eq!(ledger.begin(&f.config, &item, invalid).unwrap_err().fault.code, BatchCode::InvalidExecution);
        assert!(ledger.ready().is_err());
    }
}

#[test]
fn compact_encoding_work_is_shared_by_probes_reconstruction_and_later_records() {
    use crate::tokenizer::untrusted::{SafeBpeLimits, SafeBpeWorkLimits, UntrustedEncoding};
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 8192,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 });
    let total = SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 28, max_pair_bytes: 1 << 32 };
    let p = Arc::try_unwrap(source_planner()).ok().unwrap().with_map_document_encoding(policy.clone(), total).unwrap();
    let id = identity(&p, "ner-v1");
    let f = Int8SourceDocumentBatchPlanner::new(Arc::new(p), id, config(false, false)).unwrap();
    let item = prepared(&f, "Alice met Bob in 北京. <think>");
    let once = f.planner.map_document_encoding_work().unwrap().unwrap();
    assert!(once.input_bytes() > item.source.len());
    let plan = f.plan(&item.source, &mut Continue).unwrap(); f.compare(&plan, &item).unwrap();
    assert_eq!(f.planner.map_document_encoding_work().unwrap().unwrap(), once.checked_add(once).unwrap());
    let _ = prepared(&f, &item.source);
    assert_eq!(f.planner.map_document_encoding_work().unwrap().unwrap(), once.checked_add(once).unwrap().checked_add(once).unwrap());
    let p = Arc::try_unwrap(source_planner()).ok().unwrap().with_document_encoding(policy).unwrap();
    let id = identity(&p, "ner-v1");
    assert!(Int8SourceDocumentBatchPlanner::new(Arc::new(p), id, config(false, false)).is_err());
}
