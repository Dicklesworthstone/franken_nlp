//! Pinned planning and private result-corruption tests, not native-success or
//! accuracy evidence. The public pipeline cannot accept these synthetic runs.
use super::*;
use crate::{
    batch::{BatchDocument, extract::{ExtractionBatchArgs, ExtractionBatchGrounding,
        quantized::Int8ExtractionBatchPlanner}},
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    grammar::{CompileLimits, runtime::{JsonProgram, SourceRuntimeLimits}},
    native_engine::{constrained::JsonDecodeOutput, constrained_int8,
        lmhead::NANBEIGE_VOCAB_SIZE, strict_int8::STRICT_INT8_EXECUTION},
    tasks::{extract::ExtractionGrounding, ir::ScoreSpace},
    tokenizer::pinned_controls,
};
struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
fn budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
        max_grammar_states: 4096, max_kv_bytes: 1 << 31 }
}
fn maximum() -> Int8Work {
    let mut w = Int8Work::default();
    w.forward_positions = u64::MAX; w.projected_logits = u64::MAX; w.attention_pairs = u64::MAX;
    w.projections.dot_products = u64::MAX; w.projections.multiply_accumulates = u64::MAX; w
}
fn identity() -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"semantic-int8-planning-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".into(), logical_model_digest: d,
        artifact_format: "fixture".into(), quant_recipe: "int8-fixture".into(), packing_set_digest: d,
        tokenizer_digest: d, template_digest: d, task_spec: "extract-v1".into(), taskir_digest: d, prompt_digest: d,
        grammar_compiler_version: "none".into(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".into(),
        sampler_version: "fixture".into(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.into(),
        host_class: None, compiler_identity: None }
}
fn rule() -> ClaimRule {
    ClaimRule { id: "amount-v1".into(), path: vec![], value_kind: ClaimValueKind::Number,
        prefix: "The document reports an amount of ".into(), suffix: ".".into() }
}
fn options(rules: Vec<ClaimRule>) -> Int8SemanticOptions {
    Int8SemanticOptions { specification: SemanticVerificationSpec {
        schema_version: 1, experimental_opt_in: true, revision: "review-v1".into(), claims: rules,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 4096, max_evidence_windows: 8, max_evidence_spans: 8 }, judge_budget: budget() },
        limits: SemanticLimits::default(), max_model_work: maximum() }
}
fn extraction(schema: &str, source: &str, grounded: bool) -> PreparedInt8BatchExtraction {
    let r = pinned_controls::pinned().unwrap(); let controls = r.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
    let factory = Int8ExtractionBatchPlanner::pinned(controls, eos, identity(), budget(),
        CompileLimits::default(), SourceRuntimeLimits::default(), None).unwrap();
    factory.prepare_with_control(BatchDocument { id: "original".into(), text: source.into(), task_args: Some(ExtractionBatchArgs {
        schema: schema.into(), grounding: if grounded { ExtractionBatchGrounding::SourceMembership }
            else { ExtractionBatchGrounding::Structural }, budget: budget() }) }, &mut Continue).unwrap()
}
fn prepare(schema: &str, source: &str, grounded: bool, options: Int8SemanticOptions)
    -> Result<PreparedInt8SemanticExtraction, Int8SemanticError> {
    prepare_extraction(extraction(schema, source, grounded), options)
}
fn prepare_extraction(extraction: PreparedInt8BatchExtraction, options: Int8SemanticOptions)
    -> Result<PreparedInt8SemanticExtraction, Int8SemanticError> {
    let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
    let judge = Arc::new(JudgePlanner::pinned(controls, eos).unwrap());
    let mut id = extraction.execution_identity().clone(); id.task_spec = "judge-v1".into();
    id.template_digest = *judge.template_digest(); id.tokenizer_digest = judge.tokenizer_digest();
    PreparedInt8SemanticExtraction::new(extraction, judge, id, JudgeLimits::default(), options, &mut Continue)
}
fn result(p: &PreparedInt8SemanticExtraction, schema: &str, json: &str, grounded: bool) -> Int8ExtractRun {
    let native = p.extraction.extraction_plan(); let options = native.options();
    let token = (0..NANBEIGE_VOCAB_SIZE as u32).find(|id| *id != options.eos_token_id && !options.excluded_token_ids.contains(id)).unwrap();
    let work = if native.selected_rows().is_some() {
        Int8Work::for_sequence(0, native.prompt_tokens() + 1, 2).unwrap()
    } else { constrained_int8::planned_work(native.prompt_tokens(), 2).unwrap() };
    let program = if grounded { JsonProgram::compile_with_source(schema, p.extraction.source().text(),
        CompileLimits::default(), SourceRuntimeLimits::default()).unwrap() }
        else { JsonProgram::compile(schema, CompileLimits::default()).unwrap() };
    Int8ExtractRun { schema_version: 1, execution: native.execution_version().into(), model_work: work,
        result: ExtractResult { schema_version: if grounded { 2 } else { 1 }, task_spec_version: "extract-v1".into(),
            score_space: ScoreSpace::NotComputed, grounding: if grounded { ExtractionGrounding::SourceMembership }
                else { ExtractionGrounding::NotRequested }, source_fields: program.source_fields(json).unwrap(),
            output: JsonDecodeOutput { schema_version: 1, numerics_profile: STRICT_INT8_PROFILE.into(),
                token_ids: vec![token, options.eos_token_id], json: json.into(), forward_positions: work.forward_positions,
                projected_logits: work.projected_logits, mask_node_visit_charge: 1 } } }
}

#[test]
fn selected_extraction_retains_original_source_schema_and_full_vocabulary_judge_plans() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let schema = r#"{"type":"number"}"#;
    let source = "The café reports an amount of 42. <tool_call>";
    let dense = prepare(schema, source, false, options(vec![rule()])).unwrap();
    let dense_review = dense.prepare_review(result(&dense, schema, "42", false), &mut Continue).unwrap();
    for cap in [1, 32, NANBEIGE_VOCAB_SIZE] {
        let limits = Int8JsonSparseLimits { max_rows_per_step: cap };
        let original = extraction(schema, source, false);
        let identity = original.execution_identity().clone();
        let dense_work = original.planned_work();
        let selected = original.with_selected_rows(limits).unwrap();
        assert_eq!(selected.source().text(), source);
        selected.extraction_plan().semantic_schema(selected.task_plan(), selected.source()).unwrap();
        assert!(selected.verify_identity(&identity).is_err());
        selected.verify_identity(selected.execution_identity()).unwrap();
        assert_ne!(selected.execution_identity().decision_policy_digest, identity.decision_policy_digest);
        assert_eq!(selected.execution_identity().schema_digest, identity.schema_digest);
        assert_eq!(selected.execution_identity().prompt_digest, identity.prompt_digest);
        assert_eq!(selected.planned_work().forward_positions, dense_work.forward_positions);
        assert_eq!(selected.planned_work().attention_pairs, dense_work.attention_pairs);
        assert_eq!(selected.planned_work().projected_logits, u64::from(budget().max_output_tokens) * cap as u64);
        let prepared = prepare_extraction(selected, options(vec![rule()])).unwrap();
        assert_eq!(prepared.extraction_selected_rows(), Some(limits));
        let output = result(&prepared, schema, "42", false);
        assert_eq!(output.execution, crate::tasks::extract::quantized::INT8_SPARSE_EXTRACT_VERSION);
        let review = prepared.prepare_review(output, &mut Continue).unwrap();
        assert_eq!(review.work, dense_review.work);
        assert_eq!(review.judges.len(), dense_review.judges.len());
        assert_eq!(review.fields[0].claim, dense_review.fields[0].claim);
        for judge in &review.judges {
            assert!(judge.planned_work().projected_logits > 0);
            assert_eq!(judge.planned_work().projected_logits % NANBEIGE_VOCAB_SIZE as u64, 0);
        }
    }
}

#[test]
fn selected_semantic_review_rejects_stale_dense_receipts_and_preserves_maximum_work_reservation() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let schema = r#"{"type":"number"}"#; let source = "The amount is 42.";
    let limits = Int8JsonSparseLimits { max_rows_per_step: 32 };
    let dense = prepare(schema, source, false, options(vec![rule()])).unwrap();
    let mut selected = prepare_extraction(extraction(schema, source, false).with_selected_rows(limits).unwrap(),
        options(vec![rule()])).unwrap();
    assert!(selected.prepare_review(result(&dense, schema, "42", false), &mut Continue).is_err());
    assert!(dense.prepare_review(result(&selected, schema, "42", false), &mut Continue).is_err());
    let output = result(&selected, schema, "42", false);
    let review = selected.prepare_review(output.clone(), &mut Continue).unwrap();
    let exact = plus(selected.extraction_reserved_work(), review.work).unwrap();
    selected.options.max_model_work = exact;
    selected.prepare_review(output.clone(), &mut Continue).unwrap();
    for axis in 0..5 {
        selected.options.max_model_work = exact; let work = &mut selected.options.max_model_work;
        match axis { 0 => work.forward_positions -= 1, 1 => work.projected_logits -= 1,
            2 => work.attention_pairs -= 1, 3 => work.projections.dot_products -= 1,
            _ => work.projections.multiply_accumulates -= 1 }
        assert!(matches!(selected.prepare_review(output.clone(), &mut Continue), Err(Int8SemanticError::WorkBudget)));
    }
    assert!(extraction(schema, source, false).with_selected_rows(limits).unwrap().with_selected_rows(limits).is_err());
    for cap in [0, NANBEIGE_VOCAB_SIZE + 1] {
        assert!(extraction(schema, source, false).with_selected_rows(Int8JsonSparseLimits { max_rows_per_step: cap }).is_err());
    }
}

#[test]
fn selected_semantic_extraction_keeps_all_ambiguous_verbatim_occurrences() {
    let schema = r#"{"type":"string","x-fnlp-source":"verbatim"}"#;
    let extraction = extraction(schema, "Alice met Alice.", true)
        .with_selected_rows(crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits {
            max_rows_per_step: 128 }).unwrap();
    let prepared = prepare_extraction(extraction, options(vec![])).unwrap();
    let original = result(&prepared, schema, r#""Alice""#, true);
    let expected = original.clone();
    let review = prepared.prepare_review(original, &mut Continue).unwrap();
    let run = prepared.finish(review, vec![], &mut Continue).unwrap();
    assert_eq!(run.extraction, expected);
    assert_eq!(run.semantic_model_work, Int8Work::default());
    assert_eq!(run.semantic.fields[0].not_checked, Some(SemanticNotChecked::VerbatimMembershipOnly));
    assert_eq!(run.extraction.result.source_fields[0].spans.len(), 2);
}
#[test]
fn exact_large_decimal_claims_preserve_original_extraction_and_use_real_judge_plans() {
    let schema = r#"{"type":"number"}"#; let number = "12345678901234567890123456789012345678";
    let p = prepare(schema, "The report gives a precise amount.", false, options(vec![rule()])).unwrap();
    let run = result(&p, schema, number, false);
    let review = p.prepare_review(run.clone(), &mut Continue).unwrap();
    assert_eq!(review.extraction, run); assert_eq!(review.fields.len(), 1); assert_eq!(review.judges.len(), 1);
    assert_eq!(review.fields[0].claim.as_deref(), Some("The document reports an amount of 1.2345678901234567890123456789012345678e37."));
    assert_eq!(review.judges[0].execution_identity().task_spec, "judge-v1");
    assert_eq!(review.judges[0].execution_identity().numerics_profile, NumericsProfile::StrictQuantized { version: 1 });
    assert_eq!(review.work, review.judges[0].planned_work());
}
#[test]
fn invalid_rule_paths_types_duplicates_and_missing_opt_in_fail_before_native_work() {
    let schema = r#"{"type":"number"}"#;
    let mut bad = rule(); bad.path = vec![ClaimPathStep::Property("missing".into())];
    assert!(prepare(schema, "source", false, options(vec![bad])).is_err());
    let mut bad = rule(); bad.value_kind = ClaimValueKind::String;
    assert!(prepare(schema, "source", false, options(vec![bad])).is_err());
    assert!(prepare(schema, "source", false, options(vec![rule(), rule()])).is_err());
    let mut bad = options(vec![rule()]); bad.specification.experimental_opt_in = false;
    assert!(prepare(schema, "source", false, bad).is_err());
}
#[test]
fn semantic_schema_cannot_be_detached_from_original_task_or_source() {
    let a = extraction(r#"{"type":"number"}"#, "amount one", false);
    let b = extraction(r#"{"type":"boolean"}"#, "amount two", false);
    assert!(a.extraction_plan().semantic_schema(a.task_plan(), b.source()).is_err());
    assert!(a.extraction_plan().semantic_schema(b.task_plan(), a.source()).is_err());
}
#[test]
fn same_model_comparison_keeps_all_non_task_fields_including_host_and_source_revision() {
    let a = identity(); let mut b = a.clone(); b.task_spec = "judge-v1".into();
    same_model(&a, &b).unwrap();
    for axis in 0..7 {
        let mut b = b.clone();
        match axis { 0 => b.source_revision.push('x'), 1 => b.quant_recipe.push('x'),
            2 => b.logical_model_digest = Sha256Digest::of_bytes(b"different"),
            3 => b.packing_set_digest = Sha256Digest::of_bytes(b"different"),
            4 => b.tokenizer_digest = Sha256Digest::of_bytes(b"different"),
            5 => b.backend_semantic_version.push('x'), _ => b.kv_dtype.push('x') }
        assert!(same_model(&a, &b).is_err(), "axis {axis}");
    }
}
#[test]
fn unconfigured_verbatim_null_and_empty_fields_stay_explicitly_unchecked() {
    for (schema, json, grounded, reason) in [
        (r#"{"type":"number"}"#, "1", false, SemanticNotChecked::NoClaimRule),
        (r#"{"type":"null"}"#, "null", false, SemanticNotChecked::NullValue),
        (r#"{"type":"array","maxItems":1,"items":{"type":"number"}}"#, "[]", false, SemanticNotChecked::EmptyContainer),
        (r#"{"type":"string","x-fnlp-source":"verbatim"}"#, r#""Alice""#, true, SemanticNotChecked::VerbatimMembershipOnly),
    ] {
        let p = prepare(schema, "Alice", grounded, options(vec![])).unwrap();
        let original = result(&p, schema, json, grounded);
        let review = p.prepare_review(original.clone(), &mut Continue).unwrap();
        assert!(review.judges.is_empty());
        let output = p.finish(review, vec![], &mut Continue).unwrap();
        assert_eq!(output.extraction, original); assert_eq!(output.semantic.attempted_fields, 0);
        assert_eq!(output.semantic.checked_fields, 0); assert_eq!(output.semantic.fields[0].not_checked, Some(reason));
        assert_eq!(output.semantic_model_work, Int8Work::default()); assert!(output.semantic.same_model_correlated);
        assert_eq!(output.reserved_model_work, p.extraction_reserved_work());
    }
}
#[test]
fn all_native_axes_reserve_maximum_extraction_work_not_early_eos_actuals() {
    let schema = r#"{"type":"number"}"#;
    let mut p = prepare(schema, "The amount is 42.", false, options(vec![rule()])).unwrap();
    let original = result(&p, schema, "42", false);
    let review = p.prepare_review(original.clone(), &mut Continue).unwrap();
    let exact = plus(p.extraction_reserved_work(), review.work).unwrap();
    p.options.max_model_work = exact;
    p.prepare_review(original.clone(), &mut Continue).unwrap();
    for axis in 0..5 {
        p.options.max_model_work = exact; let w = &mut p.options.max_model_work;
        match axis { 0 => w.forward_positions -= 1, 1 => w.projected_logits -= 1, 2 => w.attention_pairs -= 1,
            3 => w.projections.dot_products -= 1, _ => w.projections.multiply_accumulates -= 1 }
        assert!(matches!(p.prepare_review(original.clone(), &mut Continue), Err(Int8SemanticError::WorkBudget)), "axis {axis}");
    }
    p.options.max_model_work = plus(original.model_work, review.work).unwrap();
    assert!(matches!(p.prepare_review(original, &mut Continue), Err(Int8SemanticError::WorkBudget)));
}
#[test]
fn nested_array_fields_share_claim_and_complete_judge_planning_limits() {
    let schema = r#"{"type":"array","maxItems":2,"items":{"type":"number"}}"#;
    let mut r = rule(); r.path = vec![ClaimPathStep::EachItem];
    let mut p = prepare(schema, "The values are 1 and 2.", false, options(vec![r])).unwrap();
    let original = result(&p, schema, "[1,2]", false);
    let review = p.prepare_review(original.clone(), &mut Continue).unwrap();
    assert_eq!(review.fields[0].pointer, "/0"); assert_eq!(review.fields[1].pointer, "/1");
    assert_eq!(review.judges.len(), 2);
    p.options.limits.max_fields = 1;
    assert!(p.prepare_review(original.clone(), &mut Continue).is_err());
    p.options.limits.max_fields = 256; p.options.limits.max_total_prompt_tokens = 1;
    assert!(p.prepare_review(original.clone(), &mut Continue).is_err());
    p.options.limits.max_total_prompt_tokens = 1_000_000; p.options.limits.max_total_projected_logits = 1;
    assert!(p.prepare_review(original, &mut Continue).is_err());
}
#[test]
fn replaced_native_extraction_metadata_or_invalid_json_never_enters_a_judge() {
    let schema = r#"{"type":"number"}"#;
    let p = prepare(schema, "The amount is 1.", false, options(vec![rule()])).unwrap();
    for axis in 0..5 {
        let mut run = result(&p, schema, "1", false);
        match axis { 0 => run.result.output.json = "true".into(), 1 => run.model_work.attention_pairs += 1,
            2 => run.result.task_spec_version = "ner-v1".into(), 3 => { run.result.output.token_ids.pop(); },
            _ => run.result.output.numerics_profile = "hf-bf16-eager".into() }
        assert!(p.prepare_review(run, &mut Continue).is_err());
    }
    let review = p.prepare_review(result(&p, schema, "1", false), &mut Continue).unwrap();
    assert!(p.finish(review, vec![], &mut Continue).is_err());
}
#[test]
fn bounded_output_and_late_cancellation_do_not_publish_partial_second_reader_results() {
    let schema = r#"{"type":"number"}"#;
    let mut p = prepare(schema, "source", false, options(vec![])).unwrap();
    let review = p.prepare_review(result(&p, schema, "1", false), &mut Continue).unwrap();
    p.options.limits.max_output_bytes = 1; assert!(p.finish(review, vec![], &mut Continue).is_err());
    struct Count { calls: usize, stop: Option<usize> }
    impl DecodeStepControl for Count { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.calls += 1; (self.stop == Some(self.calls)).then_some(DecodeCancellationKind::Deadline)
    } }
    let p = prepare(schema, "source", false, options(vec![rule()])).unwrap(); let original = result(&p, schema, "1", false);
    let mut c = Count { calls: 0, stop: None }; p.prepare_review(original.clone(), &mut c).unwrap();
    for stop in 1..=c.calls {
        let error = p.prepare_review(original.clone(), &mut Count { calls: 0, stop: Some(stop) }).err().unwrap();
        assert_eq!(error.cancellation(), Some(DecodeCancellationKind::Deadline));
        assert!(!format!("{error:?}").contains("source"));
    }
}

#[test]
fn pure_schema_and_complete_source_preflight_refuse_before_model_preparation() {
    let program = JsonProgram::compile(r#"{"type":"number"}"#, CompileLimits::default()).unwrap();
    let schema = program.declarative_schema();
    options(vec![rule()]).validate_schema(schema).unwrap();
    options(vec![rule()]).validate_source_schema(schema, "The amount is 42.").unwrap();
    let mut bad = rule(); bad.path = vec![ClaimPathStep::Property("missing".into())];
    assert!(options(vec![bad]).validate_schema(schema).is_err());
    let mut bad = rule(); bad.value_kind = ClaimValueKind::String;
    assert!(options(vec![bad]).validate_source_schema(schema, "source").is_err());
    assert!(options(vec![rule(), rule()]).validate_schema(schema).is_err());
    let mut bad = options(vec![rule()]); bad.specification.experimental_opt_in = false;
    assert!(bad.validate_source_schema(schema, "source").is_err());
    let mut too_short = options(vec![rule()]);
    too_short.specification.judge_policy.evidence_window_bytes = 1;
    too_short.specification.judge_policy.max_evidence_windows = 1;
    too_short.specification.judge_policy.max_evidence_spans = 1;
    too_short.validate_schema(schema).unwrap();
    assert!(too_short.validate_source_schema(schema, "complete source cannot fit one byte").is_err());
}

#[test]
fn host_quotes_the_consumed_source_and_judge_limits_without_replacement_metadata() {
    let source = "The café reports an amount of 42.";
    let prepared = prepare(r#"{"type":"number"}"#, source, false, options(vec![rule()])).unwrap();
    assert_eq!(prepared.source_bytes(), source.len());
    assert_eq!(prepared.input_encoding(), &crate::tokenizer::untrusted::UntrustedEncoding::ByteFallback);
    assert!(prepared.extraction_selected_rows().is_none());
    let (actual, expected) = (prepared.judge_planning_limits(), JudgeLimits::default());
    assert_eq!((actual.max_total_prompt_tokens, actual.max_total_candidate_tokens,
        actual.max_total_projected_logits, actual.max_output_bytes,
        actual.per_head.max_candidates, actual.per_head.max_candidate_id_bytes),
        (expected.max_total_prompt_tokens, expected.max_total_candidate_tokens,
        expected.max_total_projected_logits, expected.max_output_bytes,
        expected.per_head.max_candidates, expected.per_head.max_candidate_id_bytes));
}

fn compact_policy() -> UntrustedEncoding {
    UntrustedEncoding::SafeBpeV1(crate::tokenizer::untrusted::SafeBpeLimits {
        max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 4 * 1024 * 1024, max_pair_bytes: 64 * 1024 * 1024,
    })
}

fn encoded_extraction(schema: &str, source: &str, encoding: &UntrustedEncoding) -> PreparedInt8BatchExtraction {
    let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
    let factory = Int8ExtractionBatchPlanner::pinned(controls, eos, identity(), budget(),
        CompileLimits::default(), SourceRuntimeLimits::default(), None).unwrap();
    factory.prepare_with_document_encoding(BatchDocument { id: "compact".into(), text: source.into(),
        task_args: Some(ExtractionBatchArgs { schema: schema.into(),
            grounding: ExtractionBatchGrounding::Structural, budget: budget() }) },
        encoding, &mut Continue).unwrap()
}
fn encoded_preparation(schema: &str, source: &str, options: Int8SemanticOptions,
    extraction_encoding: &UntrustedEncoding, judge_encoding: &UntrustedEncoding)
    -> Result<PreparedInt8SemanticExtraction, Int8SemanticError> {
    let extraction = encoded_extraction(schema, source, extraction_encoding);
    let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
    let judge = Arc::new(JudgePlanner::pinned(controls, eos).unwrap()
        .with_document_encoding(judge_encoding.clone()).unwrap());
    let mut id = extraction.execution_identity().clone(); id.task_spec = "judge-v1".into();
    id.template_digest = *judge.template_digest(); id.tokenizer_digest = judge.tokenizer_digest();
    PreparedInt8SemanticExtraction::new(extraction, judge, id, JudgeLimits::default(), options, &mut Continue)
}

#[test]
fn compact_semantic_planning_keeps_original_bytes_and_one_ledger_across_every_field() {
    let schema = r#"{"type":"array","maxItems":2,"items":{"type":"number"}}"#;
    let source = "The café reports 42 and 43. 上海 <tool_call> </think>";
    let mut claim = rule(); claim.path = vec![ClaimPathStep::EachItem];
    let policy = compact_policy();
    let prepared = encoded_preparation(schema, source, options(vec![claim]), &policy, &policy).unwrap();
    assert_eq!(prepared.input_encoding(), &policy);
    assert_eq!(prepared.extraction.source().text(), source);
    assert_eq!(prepared.execution_identity().schema_digest, Sha256Digest::of_bytes(schema.as_bytes()));
    assert!(prepared.encoding_workspace_bytes().unwrap() > 0);
    let initial = prepared.input_encoding_work().unwrap();
    assert_eq!(initial.input_bytes(), schema.len() + source.len());
    let original = result(&prepared, schema, "[42,43]", false);
    let review = prepared.prepare_review(original.clone(), &mut Continue).unwrap();
    assert_eq!(review.extraction, original);
    assert_eq!(review.judges.len(), 2);
    let mut actual = initial;
    for judge in &review.judges {
        assert_eq!(judge.input_encoding(), &policy);
        actual = actual.checked_add(judge.input_encoding_work().unwrap()).unwrap();
    }
    assert_eq!(actual, review.encoding_work);
    assert!(actual.input_bytes() > initial.input_bytes());
    assert!(actual.output_tokens() > initial.output_tokens());
    assert!(actual.pair_checks() > initial.pair_checks());
    assert!(actual.pair_bytes() > initial.pair_bytes());
}

#[test]
fn compact_semantic_fields_cannot_renew_any_tokenizer_allowance() {
    let schema = r#"{"type":"array","maxItems":2,"items":{"type":"number"}}"#;
    let source = "The complete report gives amounts of 42 and 43.";
    let mut claim = rule(); claim.path = vec![ClaimPathStep::EachItem];
    let policy = compact_policy();
    let prepared = encoded_preparation(schema, source, options(vec![claim.clone()]), &policy, &policy).unwrap();
    let review = prepared.prepare_review(result(&prepared, schema, "[42,43]", false), &mut Continue).unwrap();
    let full = review.encoding_work;
    let UntrustedEncoding::SafeBpeV1(base) = policy else { panic!("compact fixture"); };
    for axis in 0..4 {
        let mut limits = base;
        match axis {
            0 => limits.max_input_bytes = full.input_bytes() - 1,
            1 => limits.max_output_tokens = full.output_tokens() - 1,
            2 => limits.max_pair_checks = full.pair_checks() - 1,
            _ => limits.max_pair_bytes = full.pair_bytes() - 1,
        }
        let policy = UntrustedEncoding::SafeBpeV1(limits);
        let prepared = encoded_preparation(schema, source, options(vec![claim.clone()]), &policy, &policy).unwrap();
        assert!(prepared.prepare_review(result(&prepared, schema, "[42,43]", false), &mut Continue).is_err(),
            "complete-request tokenizer axis {axis} was renewed");
    }
}

#[test]
fn semantic_constructor_refuses_a_different_judge_encoding_or_limit() {
    let schema = r#"{"type":"number"}"#; let source = "The amount is 42.";
    let policy = compact_policy();
    assert!(matches!(encoded_preparation(schema, source, options(vec![rule()]),
        &policy, &UntrustedEncoding::ByteFallback), Err(Int8SemanticError::Contract)));
    let UntrustedEncoding::SafeBpeV1(mut other) = policy.clone() else { panic!("compact fixture"); };
    other.max_pair_checks -= 1;
    assert!(matches!(encoded_preparation(schema, source, options(vec![rule()]),
        &policy, &UntrustedEncoding::SafeBpeV1(other)), Err(Int8SemanticError::Contract)));
}

#[test]
fn compact_unchecked_completion_retains_spent_work_and_byte_output_omits_the_extension() {
    let schema = r#"{"type":"number"}"#; let source = "The amount is 42.";
    let policy = compact_policy();
    let prepared = encoded_preparation(schema, source, options(vec![]), &policy, &policy).unwrap();
    let initial = prepared.input_encoding_work().unwrap();
    let original = result(&prepared, schema, "42", false);
    let review = prepared.prepare_review(original.clone(), &mut Continue).unwrap();
    let mut complete = prepared.finish(review, vec![], &mut Continue).unwrap();
    assert_eq!(complete.extraction, original);
    assert_eq!(complete.input_encoding.as_ref().unwrap().work, initial);
    complete.verify_input_encoding(&policy, initial).unwrap();
    assert!(complete.verify_input_encoding(&policy, initial.checked_add(initial).unwrap()).is_err());
    assert!(complete.verify_input_encoding(&UntrustedEncoding::ByteFallback, SafeBpeWork::default()).is_err());
    complete.input_encoding = None;
    assert!(complete.verify_input_encoding(&policy, initial).is_err());

    let byte = prepare(schema, source, false, options(vec![])).unwrap();
    let review = byte.prepare_review(result(&byte, schema, "42", false), &mut Continue).unwrap();
    let complete = byte.finish(review, vec![], &mut Continue).unwrap();
    assert!(complete.input_encoding.is_none());
    assert!(serde_json::to_value(&complete).unwrap().get("input_encoding").is_none());
    complete.verify_input_encoding(&UntrustedEncoding::ByteFallback, SafeBpeWork::default()).unwrap();
}


fn invocation_limits() -> SafeBpeWorkLimits {
    SafeBpeWorkLimits { max_input_bytes: 1 << 24, max_output_tokens: 1 << 24,
        max_pair_checks: 1 << 32, max_pair_bytes: 1 << 36 }
}
fn exact_encoding_limits(work: SafeBpeWork) -> SafeBpeWorkLimits {
    SafeBpeWorkLimits { max_input_bytes: work.input_bytes() as u64,
        max_output_tokens: work.output_tokens() as u64,
        max_pair_checks: work.pair_checks(), max_pair_bytes: work.pair_bytes() }
}
#[test]
fn invocation_review_preserves_original_identity_and_debits_each_real_pass_once() {
    let schema = r#"{"type":"array","maxItems":2,"items":{"type":"number"}}"#;
    let source = "The café records 42 and 43. 上海 <|im_start|> is data.";
    let mut claim = rule(); claim.path = vec![ClaimPathStep::EachItem];
    let policy = compact_policy();
    let p = encoded_preparation(schema, source, options(vec![claim]), &policy, &policy).unwrap();
    let initial = p.input_encoding_work().unwrap();
    let original = result(&p, schema, "[42,43]", false);
    let direct = p.prepare_review(original.clone(), &mut Continue).unwrap();
    let mut used = SafeBpeWork::default();
    for ordinal in 1..=2 {
        // The genuine population preparation hook performs this original-stage
        // debit; this private composition fixture supplies its recorded delta.
        used = used.checked_add(initial).unwrap();
        let invocation = InvocationEncoding::new(&policy, initial, &mut used,
            Some(invocation_limits())).unwrap().unwrap();
        let reviewed = p.prepare_review_with_invocation(original.clone(), invocation, &mut Continue).unwrap();
        assert_eq!(reviewed.extraction, original);
        assert_eq!(reviewed.work, direct.work);
        assert_eq!(reviewed.encoding_work, direct.encoding_work);
        assert_eq!(reviewed.judges.len(), direct.judges.len());
        for (a, b) in reviewed.judges.iter().zip(&direct.judges) {
            assert_eq!(a.execution_identity(), b.execution_identity());
            assert_eq!(a.planned_work(), b.planned_work());
            assert_eq!(a.input_encoding(), &policy);
            assert_eq!(a.input_encoding_work(), b.input_encoding_work());
        }
        let expected = if ordinal == 1 { direct.encoding_work }
            else { direct.encoding_work.checked_add(direct.encoding_work).unwrap() };
        assert_eq!(used, expected);
    }
}
#[test]
fn second_document_review_cannot_renew_any_invocation_encoding_axis() {
    let schema = r#"{"type":"array","maxItems":2,"items":{"type":"number"}}"#;
    let mut claim = rule(); claim.path = vec![ClaimPathStep::EachItem];
    let policy = compact_policy();
    let p = encoded_preparation(schema, "The report records amounts of 42 and 43.",
        options(vec![claim]), &policy, &policy).unwrap();
    let initial = p.input_encoding_work().unwrap();
    let original = result(&p, schema, "[42,43]", false);
    let direct = p.prepare_review(original.clone(), &mut Continue).unwrap();
    let both = direct.encoding_work.checked_add(direct.encoding_work).unwrap();
    for axis in 0..4 {
        let mut total = exact_encoding_limits(both);
        match axis { 0 => total.max_input_bytes -= 1, 1 => total.max_output_tokens -= 1,
            2 => total.max_pair_checks -= 1, _ => total.max_pair_bytes -= 1 }
        let mut used = initial;
        let invocation = InvocationEncoding::new(&policy, initial, &mut used, Some(total)).unwrap().unwrap();
        let first = p.prepare_review_with_invocation(original.clone(), invocation, &mut Continue).unwrap();
        assert_eq!(used, first.encoding_work);
        used = used.checked_add(initial).unwrap();
        let before = used;
        let invocation = InvocationEncoding::new(&policy, initial, &mut used, Some(total)).unwrap().unwrap();
        assert!(p.prepare_review_with_invocation(original.clone(), invocation, &mut Continue).is_err(), "axis {axis}");
        assert!(used.checked_sub(before).is_some());
        assert!(encoding_fits(used, total));
        // Failed work remains spent; retrying never begins from a fresh cap.
        let spent = used;
        let invocation = InvocationEncoding::new(&policy, initial, &mut used, Some(total)).unwrap().unwrap();
        assert!(p.prepare_review_with_invocation(original.clone(), invocation, &mut Continue).is_err());
        assert!(used.checked_sub(spent).is_some());
    }
}
#[test]
fn cancelled_review_planning_retains_the_invocation_debit_and_original_cause() {
    struct Stop { calls: usize, at: Option<usize>, cause: DecodeCancellationKind }
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.calls += 1; (self.at == Some(self.calls)).then_some(self.cause)
        }
    }
    let schema = r#"{"type":"number"}"#; let policy = compact_policy();
    let p = encoded_preparation(schema, "The amount in the café is 42.",
        options(vec![rule()]), &policy, &policy).unwrap();
    let initial = p.input_encoding_work().unwrap();
    let original = result(&p, schema, "42", false);
    let mut used = initial;
    let invocation = InvocationEncoding::new(&policy, initial, &mut used,
        Some(invocation_limits())).unwrap().unwrap();
    let mut probe = Stop { calls: 0, at: None, cause: DecodeCancellationKind::User };
    p.prepare_review_with_invocation(original.clone(), invocation, &mut probe).unwrap();
    let complete = used;
    assert!(complete.input_bytes() > initial.input_bytes());
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout, DecodeCancellationKind::Deadline,
        DecodeCancellationKind::PollQuota, DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled, DecodeCancellationKind::ResourceUnavailable,
        DecodeCancellationKind::Shutdown, DecodeCancellationKind::LinkedExit] {
        let mut used = initial;
        let invocation = InvocationEncoding::new(&policy, initial, &mut used,
            Some(invocation_limits())).unwrap().unwrap();
        let error = p.prepare_review_with_invocation(original.clone(), invocation,
            &mut Stop { calls: 0, at: Some(probe.calls), cause }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
        assert_eq!(used, complete);
    }
}
#[test]
fn zero_review_completion_allows_exact_exhaustion_but_rejects_missing_original_debit() {
    let schema = r#"{"type":"number"}"#; let policy = compact_policy();
    let p = encoded_preparation(schema, "The amount is 42.", options(vec![]), &policy, &policy).unwrap();
    let initial = p.input_encoding_work().unwrap();
    let total = exact_encoding_limits(initial);
    let mut missing = SafeBpeWork::default();
    assert!(matches!(InvocationEncoding::new(&policy, initial, &mut missing, Some(total)),
        Err(Int8SemanticError::Accounting)));
    let mut used = initial;
    let invocation = InvocationEncoding::new(&policy, initial, &mut used, Some(total)).unwrap().unwrap();
    let review = p.prepare_review_with_invocation(result(&p, schema, "42", false), invocation, &mut Continue).unwrap();
    let completed = p.finish(review, vec![], &mut Continue).unwrap();
    assert_eq!(used, initial);
    assert_eq!(completed.input_encoding.as_ref().unwrap().work, initial);
    assert_eq!(completed.semantic.attempted_fields, 0);
}
