//! Real pinned planning and private accounting fixtures. These define source
//! and ownership regressions; no native/model quality evidence is fabricated.
use super::*;
use crate::{
    corpus::summarize::CorpusSummaryLimits,
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{decode::DecodeCancellationKind, strict_int8::STRICT_INT8_EXECUTION},
    tasks::mapreduce::{ChunkLimits, ExecutionLimits},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls, untrusted::SafeBpeLimits},
};
struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) } }
fn source_planner() -> Arc<SourceTaskPlanner> {
    let controls = pinned_controls::pinned().unwrap();
    Arc::new(SourceTaskPlanner::pinned(controls.template_controls(),
        EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap()).unwrap())
}
fn identity(p: &SourceTaskPlanner) -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"private-int8-summary-population-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(), logical_model_digest: d,
        artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(), packing_set_digest: d,
        tokenizer_digest: p.tokenizer_digest(), template_digest: *p.template_digest(), task_spec: SUMMARIZE_TASK_VERSION.to_owned(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: "uncompiled".to_owned(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "uncompiled".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None }
}
pub(super) fn model(id: &ExecutionIdentity) -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: id.source_revision.clone(),
        recipe_id: id.quant_recipe.clone(), source_root_sha256: Sha256Digest::of_bytes(b"fixture-source").to_hex(),
        logical_model_sha256: id.logical_model_digest.to_hex() }
}
pub(super) fn config(mode: usize) -> Int8SummaryDocumentBatchConfig {
    let one = constrained_int8::planned_work(8128, 64).unwrap();
    let item = (0..64).try_fold(Int8Work::default(), |sum, _| sum.checked_add(one)).unwrap();
    let verification = GroundingBudget { max_fields: 4096, max_matches: 16384, max_scan_steps: 67_108_864 };
    let mut planning = SourcePlanningLimits::default(); planning.source.verification = verification;
    Int8SummaryDocumentBatchConfig { options: SummaryOptions::default(), synthesis_options: SummaryOptions::default(),
        budget: TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
            max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(8192).unwrap().kv_bytes },
        planning,
        mapping: Int8SourceMapLimits { chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 6,
                max_chunk_tokens: 6, context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 1024 },
            reduction: ExecutionLimits { map_batch_chunks: 3, reduce_fan_in: 2, ..ExecutionLimits::default() },
            max_model_work: item, mask_limits: MaskWorkLimits::default(), mask_visits_per_chunk: 1000, max_mask_visits: 64_000 },
        aggregation: Int8SummaryLimits { aggregation: CorpusSummaryLimits { max_value_bytes: 1 << 20,
                ..CorpusSummaryLimits::default() }, max_bullets: 16, max_result_bytes: 1 << 20 },
        synthesis: (mode > 0).then_some(SummarySynthesisLimits {
            max_evidence_segments: 16, max_evidence_bytes: 1024, verification }),
        hierarchy: (mode > 1).then_some(SummaryHierarchyLimits {
            max_levels: 4, max_passes: 3, ..SummaryHierarchyLimits::default() }),
        max_model_work: item.checked_add(item).unwrap(), max_mask_visits: 128_000,
        max_verification: scale_verification(verification, 1024).unwrap(),
        max_synthesis_verification: scale_verification(verification, 2).unwrap(),
        max_summary_scan_steps: 2 * CorpusSummaryLimits::default().max_scan_steps }
}
pub(super) fn factory(mode: usize) -> Int8SummaryDocumentBatchPlanner {
    let p = source_planner(); let id = identity(&p);
    Int8SummaryDocumentBatchPlanner::for_model(&model(&id), p, id, config(mode)).unwrap()
}
fn prepared(f: &Int8SummaryDocumentBatchPlanner, source: &str) -> PreparedInt8SummaryDocument {
    f.prepare_with_control(source.to_owned(), SummaryDocumentArgs::default(), &mut Continue).unwrap()
}
fn rebuild(f: &Int8SummaryDocumentBatchPlanner, item: &PreparedInt8SummaryDocument) -> Result<(), BatchItemFailure> {
    f.owns(item)?;
    let plan = f.plan(&item.source, &item.operation, &mut Continue, true)?;
    f.compare(&plan, item, &mut Continue)
}
pub(super) fn context(sequence: u64, epoch: u64) -> BatchRequestContext {
    BatchRequestContext { request_seq: sequence, epoch, input_line: sequence, byte_offset: sequence * 128 }
}
pub(super) fn native_axis(work: &mut Int8Work, axis: usize) -> &mut u64 {
    match axis { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits, 2 => &mut work.attention_pairs,
        3 => &mut work.projections.dot_products, _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn source_only_records_cannot_override_the_fixed_summary_policy() {
    for args in [r#","task_args":{}"#, r#","task_args":null"#, ""] {
        let raw = format!(r#"{{"id":"opaque","text":"private complete source"{args}}}"#);
        assert!(serde_json::from_str::<BatchDocument<SummaryDocumentArgs>>(&raw).is_ok());
    }
    for args in ["[]", r#"["summary"]"#, r#"{"options":{}}"#, r#"{"synthesize_summary":true}"#,
        r#"{"question":"override"}"#, r#"{"budget":{}}"#, "0", r#""""#] {
        let raw = format!(r#"{{"id":"opaque","text":"source","task_args":{args}}}"#);
        assert!(serde_json::from_str::<BatchDocument<SummaryDocumentArgs>>(&raw).is_err(), "{raw}");
    }
}

#[test]
fn every_mode_binds_complete_original_source_and_all_discovery_identities() {
    for mode in 0..3 {
        let f = factory(mode); let item = prepared(&f, "Alice Bob Carol Dave");
        rebuild(&f, &item).unwrap();
        assert!(item.chunk_count() > 1); assert_eq!(item.execution_identities().len(), item.chunk_count());
        assert_eq!(item.native_chunks(), item.chunk_count());
        assert_eq!(item.expected.source_span().byte_start, 0);
        assert_eq!(item.expected.source_span().byte_end, item.source.len());
        let changed = f.plan("Carol Bob Alice Dave", &item.operation, &mut Continue, false).unwrap();
        assert_eq!(f.compare(&changed, &item, &mut Continue).unwrap_err().fault.code, BatchCode::Admission);
        assert!(factory(mode).owns(&item).is_err());
        let mut tampered = prepared(&f, "Alice Bob Carol Dave");
        tampered.identities.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"changed last chunk");
        assert_eq!(rebuild(&f, &tampered).unwrap_err().fault.code, BatchCode::Admission);
    }
}

#[test]
fn native_reservations_include_every_continuation_and_retained_discovery_transcript() {
    let source = "Alice Bob Carol Dave";
    let exact = factory(0); let discovery = prepared(&exact, source);
    assert_eq!(exact.max_output_tokens(), 0);
    assert_eq!(exact.max_result_bytes(), exact.config.aggregation.max_result_bytes as u64);
    for mode in 1..3 {
        let f = factory(mode); let item = prepared(&f, source); let c = f.config;
        let pass = constrained_int8::planned_work(8128, 64).unwrap();
        let total = (0..c.continuation_passes()).try_fold(discovery.planned_work(),
            |work, _| work.checked_add(pass)).unwrap();
        assert_eq!(item.planned_work(), total);
        assert_eq!(item.reserved_mask_visits(), discovery.reserved_mask_visits()
            + c.continuation_passes() as u64 * c.mapping.mask_visits_per_chunk);
        assert_eq!(f.max_output_tokens(), (c.mapping.chunks.max_chunks + c.continuation_passes()) as u64 * 64);
        assert_eq!(c.retained_output_tokens().unwrap(), f.max_output_tokens());
        assert_eq!(c.summary_scan_reservation(), 0);
        assert_eq!(c.synthesis_verification_reservation(), c.synthesis.unwrap().verification);
        assert_eq!(c.source_verification_reservation().unwrap(),
            scale_verification(c.planning.source.verification, c.mapping.chunks.max_chunks + c.continuation_passes()).unwrap());
    }
}

#[test]
fn source_policy_and_composition_caps_are_committed_to_the_prepared_request() {
    for axis in 0..10 {
        let mut f = factory(2); let item = prepared(&f, "Alice Bob Carol Dave");
        match axis {
            0 => f.config.options.max_bullets += 1,
            1 => f.config.synthesis_options.max_bullets += 1,
            2 => f.config.synthesis.as_mut().unwrap().max_evidence_segments += 1,
            3 => f.config.synthesis.as_mut().unwrap().max_evidence_bytes += 1,
            4 => f.config.synthesis.as_mut().unwrap().verification.max_matches += 1,
            5 => f.config.planning.source.verification.max_scan_steps += 1,
            6 => f.config.hierarchy.as_mut().unwrap().max_passes += 1,
            7 => f.config.hierarchy.as_mut().unwrap().max_tokenizer_bytes += 1,
            8 => f.config.hierarchy = None,
            _ => { f.config.hierarchy = None; f.config.synthesis = None; }
        }
        let changed = f.plan(&item.source, &item.operation, &mut Continue, false).unwrap();
        assert_eq!(f.compare(&changed, &item, &mut Continue).unwrap_err().fault.code, BatchCode::Admission, "axis {axis}");
    }
    let mut f = factory(0); let item = prepared(&f, "Alice Bob");
    f.config.aggregation.max_bullets += 1;
    assert_eq!(rebuild(&f, &item).unwrap_err().fault.code, BatchCode::Admission);
}

#[test]
fn all_native_mask_source_evidence_and_reducer_caps_debit_atomically_across_epochs() {
    for mode in 0..3 {
        let f = factory(mode); let item = prepared(&f, "Alice Bob"); let mut c = f.config;
        c.max_model_work = item.planned_work().checked_add(item.planned_work()).unwrap();
        c.max_mask_visits = item.reserved_mask_visits() * 2;
        c.max_verification = scale_verification(c.source_verification_reservation().unwrap(), 2).unwrap();
        c.max_synthesis_verification = scale_verification(c.synthesis_verification_reservation(), 2).unwrap();
        c.max_summary_scan_steps = c.summary_scan_reservation() * 2;
        for axis in 0..13 {
            if (mode == 0 && (9..12).contains(&axis)) || (mode > 0 && axis == 12) { continue; }
            let mut limited = c;
            match axis {
                0..=4 => *native_axis(&mut limited.max_model_work, axis) -= 1,
                5 => limited.max_mask_visits -= 1,
                6 => limited.max_verification.max_fields -= 1,
                7 => limited.max_verification.max_matches -= 1,
                8 => limited.max_verification.max_scan_steps -= 1,
                9 => limited.max_synthesis_verification.max_fields -= 1,
                10 => limited.max_synthesis_verification.max_matches -= 1,
                11 => limited.max_synthesis_verification.max_scan_steps -= 1,
                _ => limited.max_summary_scan_steps -= 1,
            }
            let mut ledger = Ledger::default(); ledger.begin(&limited, item.expected, context(1, 1)).unwrap();
            let before = (ledger.work, ledger.masks, ledger.verification, ledger.synthesis_verification, ledger.summary_scan_steps);
            ledger.failed = false;
            assert_eq!(ledger.begin(&limited, item.expected, context(2, 2)).unwrap_err().fault.code, BatchCode::WorkLimit);
            assert_eq!((ledger.work, ledger.masks, ledger.verification, ledger.synthesis_verification, ledger.summary_scan_steps), before);
            assert!(ledger.failed); assert!(ledger.ready().is_err());
        }
    }
}

#[test]
fn invalid_modes_and_unfunded_complete_attempts_refuse_before_source_io() {
    let f = factory(2);
    for axis in 0..8 {
        let mut c = f.config;
        match axis {
            0 => c.synthesis = None,
            1 => c.synthesis.as_mut().unwrap().max_evidence_bytes = 0,
            2 => c.hierarchy.as_mut().unwrap().max_passes = 0,
            3 => c.max_verification.max_fields = c.source_verification_reservation().unwrap().max_fields - 1,
            4 => c.max_synthesis_verification.max_matches = c.synthesis.unwrap().verification.max_matches - 1,
            5 => c.mapping.max_mask_visits = c.mapping.mask_visits_per_chunk * c.continuation_passes() as u64,
            6 => c.budget.max_kv_bytes -= 1,
            _ => c.aggregation.aggregation.max_value_bytes = c.mapping.reduction.max_value_bytes + 1,
        }
        assert!(c.validate().is_err(), "axis {axis}");
    }
    let mut c = config(0); c.max_summary_scan_steps = c.summary_scan_reservation() - 1;
    assert!(c.validate().is_err());
    c = config(0); c.max_synthesis_verification = zero_verification(); assert!(c.validate().is_ok());
    let pass = constrained_int8::planned_work(8128, 64).unwrap();
    let reserve = (0..f.config.continuation_passes()).try_fold(Int8Work::default(), |w, _| w.checked_add(pass)).unwrap();
    for axis in 0..5 {
        let mut c = f.config; let mut work = reserve;
        *native_axis(&mut c.mapping.max_model_work, axis) = *native_axis(&mut work, axis) - 1;
        assert!(c.validate().is_err(), "work axis {axis}");
    }
}

#[test]
fn private_compact_operation_survives_preparation_reconstruction_and_owner_reset() {
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 8192,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 });
    let allowance = SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 28, max_pair_bytes: 1 << 32 };
    for mode in 0..3 {
        let f = factory(mode).with_map_document_encoding(policy.clone(), allowance).unwrap();
        let item = prepared(&f, "Alice met Bob in 上海. Carol saw Alice. <think>");
        let once = item.map_document_encoding_work().unwrap().unwrap();
        assert!(once.input_bytes() > item.source.len());
        rebuild(&f, &item).unwrap();
        assert_eq!(item.map_document_encoding_work().unwrap().unwrap(), once.checked_add(once).unwrap());
        assert_eq!(f.planner.map_document_encoding_work().unwrap(), Some(SafeBpeWork::default()));
        let other = prepared(&f, &item.source);
        assert_eq!(other.map_document_encoding_work().unwrap().unwrap(), once);
        assert!(!Arc::ptr_eq(&item.operation, &other.operation));
        let changed = f.with_map_document_encoding(policy.clone(), allowance).unwrap();
        assert!(changed.owns(&item).is_err());
    }
}

#[test]
fn all_original_cancellation_causes_and_stale_sequence_refusals_are_preserved() {
    use DecodeCancellationKind::*;
    for mode in 0..3 {
        let f = factory(mode); let item = prepared(&f, "PRIVATE SOURCE Alice");
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
            ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            let error = f.plan(&item.source, &item.operation, &mut Stop(cause), true).err().unwrap();
            assert_eq!(error.fault, BatchFault::cancelled(cause)); assert!(error.stop);
            assert_eq!(summary_failure(Int8CorpusSummaryError::Source(Int8SourceError::Cancelled(cause)), false).fault,
                BatchFault::cancelled(cause));
        }
        assert!(!format!("{:?}", item.expected).contains("PRIVATE SOURCE"));
        let mut ledger = Ledger::default(); ledger.begin(&f.config, item.expected, context(1, 1)).unwrap();
        ledger.failed = false;
        assert_eq!(ledger.begin(&f.config, item.expected, context(1, 2)).unwrap_err().fault.code, BatchCode::InvalidExecution);
        assert_eq!(ledger.work, item.planned_work());
    }
}
