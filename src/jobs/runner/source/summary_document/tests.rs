//! Pinned summary plans and authenticated resume authority; no native results
//! are fabricated or substituted by these planning-only regression definitions.
use super::*;
use crate::{canonjson,
    execution_identity::{NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField,
        summary_document::tests::{config, limits, fund_lifetimes}},
    native_engine::{artifact_bridge::ArtifactIdentity, decode::DecodeCancellationKind,
        lmhead::NANBEIGE_VOCAB_SIZE, strict_int8::STRICT_INT8_EXECUTION},
    tasks::summarize::SUMMARIZE_TASK_VERSION,
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls, untrusted::SafeBpeLimits}};

pub(super) const SOURCE: &str = "Alice and Bob met in 上海. The final é tail names Carol.";
struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) } }
pub(super) fn compiler(config: Int8SummaryDocumentBatchConfig) -> Int8SummaryDocumentBatchPlanner {
    let controls = pinned_controls::pinned().unwrap();
    let planner = Arc::new(SourceTaskPlanner::pinned(controls.template_controls(),
        EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap()).unwrap());
    let d = Sha256Digest::of_bytes(b"int8-summary-job-fixture-not-model-authority");
    let identity = ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(), logical_model_digest: d,
        artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(), packing_set_digest: d,
        tokenizer_digest: planner.tokenizer_digest(), template_digest: *planner.template_digest(), task_spec: SUMMARIZE_TASK_VERSION.to_owned(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: "uncompiled".to_owned(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "uncompiled".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None };
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: identity.source_revision.clone(),
        recipe_id: identity.quant_recipe.clone(), source_root_sha256: d.to_hex(), logical_model_sha256: d.to_hex() };
    Int8SummaryDocumentBatchPlanner::for_model(&model, planner, identity, config).unwrap()
}

fn factory(mode: usize) -> Int8SummaryDocumentJobPlanner {
    let config = config(mode); Int8SummaryDocumentJobPlanner::new(compiler(config), limits(config)).unwrap()
}
pub(super) fn document(source: &str) -> BatchDocument<SummaryDocumentArgs> {
    BatchDocument { id: "opaque".to_owned(), text: source.to_owned(), task_args: None }
}
pub(super) fn record(source: &str) -> Vec<u8> {
    canonjson::canonical_bytes(&serde_json::json!({"id":"document","text":source})).unwrap()
}
fn frozen(planner: &Int8SummaryDocumentJobPlanner, input: &[u8]) -> FrozenManifest {
    FrozenManifest::freeze(&JobSecret::from_bytes([7; 32]), JobContract { job_id: JobId([9; 16]),
        execution: planner.execution_identity(), recipe: planner.job_recipe(), limits: planner.job_limits() },
        [JobInput { id: "document", original: input, normalized: input }], &mut Continue).unwrap()
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn all_modes_freeze_whole_documents_and_reserve_every_continuation_before_execution() {
    for mode in 0..3 {
        let planner = factory(mode);
        let prepared = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
        assert!(prepared.native_chunks() > 1);
        assert_eq!(prepared.native_chunks(), prepared.chunk_count());
        let work = planner.durable_work(&prepared).unwrap();
        assert_eq!(work, JobWork { model: prepared.planned_work(), mask_node_visits: prepared.reserved_mask_visits() });
        let passes = prepared.native_chunks() + planner.config().continuation_passes();
        assert_eq!(work.model.projected_logits,
            passes as u64 * u64::from(planner.task_budget().max_output_tokens) * NANBEIGE_VOCAB_SIZE as u64);
        assert_eq!(work.mask_node_visits, passes as u64 * planner.document_limits().mask_visits_per_chunk);
        assert_eq!(factory(mode).durable_work(&prepared).unwrap_err().fault.code, BatchCode::Admission);
        let expected_tokens = if mode == 0 { 0 } else {
            (planner.document_limits().chunks.max_chunks + planner.config().continuation_passes()) as u64
                * u64::from(planner.task_budget().max_output_tokens)
        };
        assert_eq!(planner.max_output_tokens(), expected_tokens);
        let recipe = serde_json::to_value(planner.job_recipe()).unwrap();
        assert_eq!(recipe["execution"], match mode { 0 => INT8_CORPUS_SUMMARY_EXECUTION,
            1 => INT8_SUMMARY_SYNTHESIS_EXECUTION, _ => INT8_SUMMARY_HIERARCHY_EXECUTION });
        assert_eq!(recipe["source"]["defaults"], serde_json::Value::Null);
    }
}

#[test]
fn original_source_and_fixed_modes_are_authenticated_without_content_disclosure() {
    let input = record(SOURCE); let original = factory(0); let manifest = frozen(&original, &input);
    let changed = record("Alice and Bob met in 上海. The final é tail names Dave.");
    assert_eq!(manifest.binding.compare(&frozen(&original, &changed).binding), Err(JobError::Mismatch(MismatchField::Population)));
    for mode in [1, 2] {
        assert_eq!(manifest.binding.compare(&frozen(&factory(mode), &input).binding), Err(JobError::Mismatch(MismatchField::Recipe)));
    }
    let metadata = String::from_utf8(canonjson::canonical_bytes(&(&manifest.binding, &manifest.items, original.job_recipe())).unwrap()).unwrap();
    assert!(!metadata.contains(SOURCE)); assert!(!metadata.contains("names Carol"));
}

#[test]
fn both_summary_options_exact_aggregation_and_every_neural_policy_bind_resume() {
    let input = record(SOURCE);
    for mode in 0..3 {
        let original = frozen(&factory(mode), &input).binding;
        for field in 0..27 {
            let mut config = config(mode);
            match field {
                0 => config.options.max_bullets -= 1,
                1 => config.options.max_bullet_scalars -= 1,
                2 => config.options.max_citations_per_bullet -= 1,
                3 => config.options.max_quote_scalars -= 1,
                4 => config.synthesis_options.max_bullets -= 1,
                5 => config.synthesis_options.max_bullet_scalars -= 1,
                6 => config.synthesis_options.max_citations_per_bullet -= 1,
                7 => config.synthesis_options.max_quote_scalars -= 1,
                8 => config.aggregation.max_bullets -= 1,
                9 => config.aggregation.aggregation.max_unique_bullets -= 1,
                10 => config.aggregation.aggregation.max_citations -= 1,
                11 => config.aggregation.aggregation.max_evidence_spans -= 1,
                12 => config.aggregation.aggregation.max_scan_steps -= 1,
                13 => config.mapping.chunks.max_chunk_bytes += 1,
                14 => config.mapping.mask_limits.checkpoint_interval_nodes += 1,
                15 => config.planning.compiler.max_schema_bytes -= 1,
                16 => config.planning.source.verification.max_scan_steps -= 1,
                17 if mode != 0 => config.synthesis.as_mut().unwrap().max_evidence_segments -= 1,
                18 if mode != 0 => config.synthesis.as_mut().unwrap().max_evidence_bytes -= 1,
                19 if mode != 0 => config.synthesis.as_mut().unwrap().verification.max_fields -= 1,
                20 if mode != 0 => config.synthesis.as_mut().unwrap().verification.max_matches -= 1,
                21 if mode != 0 => config.synthesis.as_mut().unwrap().verification.max_scan_steps -= 1,
                22 if mode == 2 => config.hierarchy.as_mut().unwrap().max_levels -= 1,
                23 if mode == 2 => config.hierarchy.as_mut().unwrap().max_passes -= 1,
                24 if mode == 2 => config.hierarchy.as_mut().unwrap().max_tokenizer_calls -= 1,
                25 if mode == 2 => config.hierarchy.as_mut().unwrap().max_tokenizer_bytes -= 1,
                26 => config.aggregation.max_result_bytes -= 1,
                _ => continue,
            }
            fund_lifetimes(&mut config, 4);
            let changed = Int8SummaryDocumentJobPlanner::new(compiler(config), limits(config)).unwrap();
            assert_eq!(original.compare(&frozen(&changed, &input).binding),
                Err(JobError::Mismatch(MismatchField::Recipe)), "mode {mode}, field {field}");
        }
    }
}

#[test]
fn prompt_schedule_invalidates_prepared_owners_and_is_authenticated() {
    let compiler = compiler(config(2));
    let old = compiler.prepare_with_control(SOURCE.to_owned(), SummaryDocumentArgs::default(), &mut Continue).unwrap();
    let planner = Int8SummaryDocumentJobPlanner::new(compiler, limits(config(2))).unwrap()
        .with_layer_major_prefill(prefill(4)).unwrap();
    assert_eq!(planner.durable_work(&old).unwrap_err().fault.code, BatchCode::Admission);
    let current = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
    planner.durable_work(&current).unwrap();
    let input = record(SOURCE);
    assert_eq!(frozen(&factory(2), &input).binding.compare(&frozen(&planner, &input).binding), Err(JobError::Mismatch(MismatchField::Recipe)));
    let other = factory(2).with_layer_major_prefill(prefill(2)).unwrap();
    assert_eq!(frozen(&other, &input).binding.compare(&frozen(&planner, &input).binding), Err(JobError::Mismatch(MismatchField::Recipe)));
}

#[test]
fn compact_encoding_and_each_complete_allowance_bind_authenticated_resume() {
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    let total = SafeBpeWorkLimits { max_input_bytes: 1 << 24, max_output_tokens: 1 << 24,
        max_pair_checks: 1 << 32, max_pair_bytes: 1 << 36 };
    let planner = factory(2).with_map_document_encoding(policy.clone(), total).unwrap();
    let input = record(SOURCE);
    assert_eq!(frozen(&factory(2), &input).binding.compare(&frozen(&planner, &input).binding), Err(JobError::Mismatch(MismatchField::Execution)));
    for field in 0..4 {
        let mut work = total;
        match field { 0 => work.max_input_bytes -= 1, 1 => work.max_output_tokens -= 1,
            2 => work.max_pair_checks -= 1, _ => work.max_pair_bytes -= 1 }
        let changed = factory(2).with_map_document_encoding(policy.clone(), work).unwrap();
        assert_eq!(frozen(&planner, &input).binding.compare(&frozen(&changed, &input).binding), Err(JobError::Mismatch(MismatchField::Recipe)));
    }
    let prepared = planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
    planner.durable_work(&prepared).unwrap();
}

#[test]
fn optional_empty_arguments_whole_source_caps_and_all_cancellation_causes_are_preserved() {
    let planner = factory(0);
    planner.prepare_with_control(document(SOURCE), &mut Continue).unwrap();
    let mut explicit = document(SOURCE); explicit.task_args = Some(SummaryDocumentArgs::default());
    planner.prepare_with_control(explicit, &mut Continue).unwrap();
    assert!(serde_json::from_str::<SummaryDocumentArgs>(r#"{"max_bullets":1}"#).is_err());
    assert!(serde_json::from_str::<SummaryDocumentArgs>("[]").is_err());
    assert_eq!(planner.checked_document(document(&"x".repeat(planner.job_limits().max_input_bytes_per_item + 1)))
        .err().unwrap().fault.code, BatchCode::DocumentLimit);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = planner.prepare_with_control(document(SOURCE), &mut Stop(cause)).err().unwrap();
        assert_eq!(error.fault, BatchFault::cancelled(cause)); assert!(error.stop);
    }
}
