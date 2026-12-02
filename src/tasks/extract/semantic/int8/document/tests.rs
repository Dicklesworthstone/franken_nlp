//! Real pinned planning and native result finalizers with private synthetic
//! numerical boundaries. These are contract regressions, not model evidence.
use super::*;
use crate::{
    batch::extract::{ExtractionBatchArgs, ExtractionBatchGrounding,
        quantized::{Int8ExtractionBatchPlanner, long::{Int8ExtractionMapLimits,
            object::Int8ObjectExtractionPlanner}}},
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    grammar::{CompileLimits, mask::MaskWorkLimits, runtime::SourceRuntimeLimits},
    native_engine::{portable_int8::ProjectionWork, strict_int8::STRICT_INT8_EXECUTION},
    tasks::{extract::{object_reconcile::RootObjectLimits,
            semantic::{ClaimPathStep, ClaimRule, ClaimValueKind}},
        judge::FaithfulnessAggregationPolicy, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::quantized::long::Int8SourceMapLimits},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls, untrusted::SafeBpeLimits},
    validation::grounded_fields::GroundingBudget,
};
use crate::batch::extract::quantized::long::object::tests::semantic_composition_fixture as object_fixture;
use crate::tasks::judge::quantized::faithfulness_map::tests::semantic_composition_fixture as map_fixture;

const SCHEMA: &str = r#"{"type":"object","additionalProperties":false,"properties":{"amount":{"type":"number"},"name":{"type":"string","maxLength":16}},"required":["amount","name"]}"#;
const SOURCE: &str = "The amount is 7.\r\nThe name is Alice. Café 上海 😀 <think> stays literal.";
struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn causes() -> [DecodeCancellationKind; 11] {
    [DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
        DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
        DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
        DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
        DecodeCancellationKind::LinkedExit]
}
fn budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 8192, max_output_tokens: 64,
        max_output_bytes: 1 << 20, max_grammar_states: 4096, max_kv_bytes: 1 << 31 }
}
fn maximum() -> Int8Work {
    Int8Work { forward_positions: u64::MAX, projected_logits: u64::MAX, attention_pairs: u64::MAX,
        projections: ProjectionWork { dot_products: u64::MAX, multiply_accumulates: u64::MAX } }
}
fn compact_limits() -> SafeBpeLimits {
    SafeBpeLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 29 }
}
fn planner(encoding: UntrustedEncoding) -> Int8ObjectExtractionPlanner {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let digest = Sha256Digest::of_bytes(b"synthetic-int8-semantic-document");
    let identity = ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(),
        logical_model_digest: digest, artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(),
        packing_set_digest: digest, tokenizer_digest: digest, template_digest: digest,
        task_spec: "extract-v1".to_owned(), taskir_digest: digest, prompt_digest: digest,
        grammar_compiler_version: "none".to_owned(), schema_digest: digest,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "fixture".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: digest, decision_policy_digest: digest,
        backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(), host_class: None, compiler_identity: None };
    let inner = Int8ExtractionBatchPlanner::pinned(controls.template_controls(), eos, identity, budget(),
        CompileLimits::default(), SourceRuntimeLimits::default(), None).unwrap();
    let object = Int8ObjectExtractionPlanner::new(inner).unwrap();
    match encoding {
        UntrustedEncoding::ByteFallback => object,
        UntrustedEncoding::SafeBpeV1(limits) => object.with_map_document_encoding(
            UntrustedEncoding::SafeBpeV1(limits), SafeBpeWorkLimits {
                max_input_bytes: limits.max_input_bytes as u64, max_output_tokens: limits.max_output_tokens as u64,
                max_pair_checks: limits.max_pair_checks, max_pair_bytes: limits.max_pair_bytes,
            }).unwrap(),
    }
}
fn judge(object: &Int8ObjectExtractionPlanner, encoding: UntrustedEncoding)
    -> (Arc<JudgePlanner>, ExecutionIdentity) {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let judge = Arc::new(JudgePlanner::pinned(controls.template_controls(), eos).unwrap()
        .with_document_encoding(encoding).unwrap());
    let mut identity = object.base_execution_identity().clone();
    identity.task_spec = "judge-v1".to_owned(); identity.template_digest = *judge.template_digest();
    (judge, identity)
}
fn request(schema: &str, grounding: ExtractionBatchGrounding) -> ExtractionBatchArgs {
    ExtractionBatchArgs { schema: schema.to_owned(), grounding, budget: budget() }
}
fn extraction_limits() -> Int8ObjectExtractionMapLimits {
    Int8ObjectExtractionMapLimits { mapping: Int8ExtractionMapLimits {
        mapping: Int8SourceMapLimits {
            chunks: ChunkLimits { max_input_bytes: 8192, max_chunk_bytes: 16,
                max_chunk_tokens: 8192, context_tokens: 8192, reserved_tokens: 64,
                max_chunks: 64, max_tokenizer_calls: 4096 },
            reduction: ExecutionLimits { map_batch_chunks: 2, reduce_fan_in: 2,
                max_value_bytes: 4 << 20, max_result_bytes: 8 << 20, ..ExecutionLimits::default() },
            max_model_work: maximum(), mask_limits: MaskWorkLimits::default(),
            mask_visits_per_chunk: 10_000, max_mask_visits: 640_000,
        }, verification: GroundingBudget::default(),
    }, reconciliation: RootObjectLimits { max_properties: 32, max_origins: 4096,
        max_input_bytes: 4 << 20, max_json_bytes: 1 << 20, max_nodes: 65536, max_result_bytes: 2 << 20 } }
}
fn judge_mapping() -> Int8FaithfulnessMapLimits {
    Int8FaithfulnessMapLimits {
        chunks: ChunkLimits { max_input_bytes: 8192, max_chunk_bytes: 16,
            max_chunk_tokens: 8192, context_tokens: 8192, reserved_tokens: 1,
            max_chunks: 64, max_tokenizer_calls: 4096 },
        max_model_work: maximum(), max_retained_result_bytes: 4 << 20,
        max_result_bytes: 8 << 20, aggregation: FaithfulnessAggregationPolicy::default(),
    }
}
fn rule(name: &str, value_kind: ClaimValueKind) -> ClaimRule {
    ClaimRule { id: format!("{name}-v1"), path: vec![ClaimPathStep::Property(name.to_owned())],
        value_kind, prefix: format!("The document reports {name} as "), suffix: ".".to_owned() }
}
fn options() -> Int8SemanticOptions {
    Int8SemanticOptions { specification: SemanticVerificationSpec {
        schema_version: 1, experimental_opt_in: true, revision: "document-review-v1".to_owned(),
        claims: vec![rule("amount", ClaimValueKind::Number), rule("name", ClaimValueKind::String)],
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 600_000,
            minimum_margin_milli: 100, evidence_window_bytes: 16,
            max_evidence_windows: 8, max_evidence_spans: 8 }, judge_budget: budget(),
    }, limits: SemanticLimits::default(), max_model_work: maximum() }
}
fn prepare<'s>(source: &'s str, schema: &str, encoding: UntrustedEncoding,
    selected: Int8SemanticOptions) -> PreparedInt8SemanticObjectDocument<'s> {
    let planner = planner(encoding.clone());
    let (judge, identity) = judge(&planner, encoding);
    let object = planner.plan_document_with_control(source,
        &request(schema, ExtractionBatchGrounding::Structural), extraction_limits(), &mut Continue).unwrap();
    PreparedInt8SemanticObjectDocument::new(object, judge, identity, JudgeLimits::default(),
        selected, judge_mapping(), &mut Continue).unwrap()
}

/// Shared population fixture retains the genuine pinned compilers and exact
/// one-document contracts, without fabricating native execution authority.
pub(crate) fn population_fixture(encoding: UntrustedEncoding) -> (Int8ObjectExtractionPlanner,
    ExtractionBatchArgs, Arc<JudgePlanner>, ExecutionIdentity, JudgeLimits, Int8SemanticOptions,
    Int8ObjectExtractionMapLimits, Int8FaithfulnessMapLimits) {
    let object = planner(encoding.clone());
    let (judge, identity) = judge(&object, encoding);
    let mut extraction = extraction_limits(); extraction.mapping.mapping.reduction.map_batch_chunks = 1;
    let mut options = options();
    options.max_model_work = Int8Work { forward_positions: u64::MAX / 4, projected_logits: u64::MAX / 4,
        attention_pairs: u64::MAX / 4, projections: ProjectionWork { dot_products: u64::MAX / 4, multiply_accumulates: u64::MAX / 4 } };
    let mut review = judge_mapping(); review.chunks.max_input_bytes += options.limits.max_claim_bytes;
    (object, request(SCHEMA, ExtractionBatchGrounding::Structural), judge, identity,
        JudgeLimits::default(), options, extraction, review)
}

#[test]
fn actual_population_counter_spans_prior_records_and_all_complete_source_reviews() {
    let fixture = standard(SOURCE, UntrustedEncoding::SafeBpeV1(compact_limits()));
    let requests = review_requests(SOURCE, &fields(&fixture), &fixture.options, &mut Continue).unwrap();
    let baseline = reviews(&fixture, &requests);
    let prior = baseline.encoding_work;
    let initial = fixture.expected.initial_encoding_work;
    let mut used = prior.checked_add(initial).unwrap();
    let call = compact_limits();
    let total = SafeBpeWorkLimits { max_input_bytes: 2 * call.max_input_bytes as u64,
        max_output_tokens: 2 * call.max_output_tokens as u64,
        max_pair_checks: 2 * call.max_pair_checks, max_pair_bytes: 2 * call.max_pair_bytes };
    let invocation = InvocationEncoding::new(&fixture.expected.encoding, initial, &mut used, Some(total)).unwrap();
    let actual = prepare_reviews_with_invocation(&fixture.judge, &fixture.identity, JudgeLimits::default(),
        &requests, &fixture.expected, &fixture.options, fixture.mapping, invocation, &mut Continue).unwrap();
    assert_eq!(used, prior.checked_add(baseline.encoding_work).unwrap());
    assert_eq!(actual.encoding_work, baseline.encoding_work);
    assert_eq!(actual.work, baseline.work); assert_eq!(actual.prompt_tokens, baseline.prompt_tokens);
    assert_eq!(actual.maps.len(), baseline.maps.len());
    for (bounded, original) in actual.maps.iter().zip(&baseline.maps) {
        assert_eq!(bounded.preflight_metadata(), original.preflight_metadata());
        assert_eq!(bounded.identities().unwrap(), original.identities().unwrap());
    }
}

#[test]
fn exhausted_population_review_keeps_every_completed_encoding_debit() {
    let fixture = standard(SOURCE, UntrustedEncoding::SafeBpeV1(compact_limits()));
    let requests = review_requests(SOURCE, &fields(&fixture), &fixture.options, &mut Continue).unwrap();
    let baseline = reviews(&fixture, &requests);
    let all = baseline.encoding_work;
    let exact = SafeBpeWorkLimits { max_input_bytes: all.input_bytes() as u64,
        max_output_tokens: all.output_tokens() as u64, max_pair_checks: all.pair_checks(),
        max_pair_bytes: all.pair_bytes() };
    for axis in 0..4 {
        let mut total = exact;
        match axis { 0 => total.max_input_bytes -= 1, 1 => total.max_output_tokens -= 1,
            2 => total.max_pair_checks -= 1, _ => total.max_pair_bytes -= 1 }
        let initial = fixture.expected.initial_encoding_work;
        let mut used = initial;
        let invocation = InvocationEncoding::new(&fixture.expected.encoding, initial, &mut used, Some(total)).unwrap();
        let actual = prepare_reviews_with_invocation(&fixture.judge, &fixture.identity, JudgeLimits::default(),
            &requests, &fixture.expected, &fixture.options, fixture.mapping, invocation, &mut Continue);
        assert!(actual.is_err(), "axis {axis}");
        assert!(used.checked_sub(initial).is_some(), "axis {axis}");
        assert_ne!(used, initial, "axis {axis}");
        assert!(encoding_fits(used, total), "axis {axis}");
    }
}

#[test]
fn genuine_preparation_retains_complete_source_and_both_task_contracts() {
    let prepared = prepare(SOURCE, SCHEMA, UntrustedEncoding::ByteFallback, options());
    assert!(prepared.extraction_preflight().chunk_count() > 1);
    assert_eq!(prepared.execution_identities().len(), prepared.extraction_preflight().chunk_count());
    assert_eq!(prepared.source_bytes(), SOURCE.len());
    assert_eq!(prepared.extraction_budget(), budget()); assert_eq!(prepared.judge_budget(), budget());
    assert_eq!(prepared.judge_identity().task_spec, "judge-v1");
    assert_eq!(prepared.max_model_work(), maximum());
    assert_eq!(prepared.input_encoding(), &UntrustedEncoding::ByteFallback);
    assert_eq!(prepared.input_encoding_work(), None);
    assert_eq!(prepared.encoding_workspace_bytes().unwrap(), 0);
}

#[test]
fn over_context_source_does_not_have_to_fit_a_single_evidence_partition() {
    let source = "Alice reports 7.\n".repeat(24);
    let selected = options();
    assert!(partition_evidence(&source, selected.specification.judge_policy).is_err());
    let prepared = prepare(&source, SCHEMA, UntrustedEncoding::ByteFallback, selected);
    assert_eq!(prepared.source_bytes(), source.len());
    assert!(prepared.extraction_preflight().chunk_count() > 1);
}

#[test]
fn original_required_set_and_equal_length_source_changes_have_distinct_authority() {
    let original = prepare(SOURCE, SCHEMA, UntrustedEncoding::ByteFallback, options());
    let changed = SOURCE.replace("Alice", "Elise"); assert_eq!(changed.len(), SOURCE.len());
    let source = prepare(&changed, SCHEMA, UntrustedEncoding::ByteFallback, options());
    assert_ne!(source.preflight_metadata(), original.preflight_metadata());
    let changed = SCHEMA.replace(r#""required":["amount","name"]"#, r#""required":["amount"]"#);
    let schema = prepare(SOURCE, &changed, UntrustedEncoding::ByteFallback, options());
    assert_ne!(schema.preflight_metadata(), original.preflight_metadata());
    let mut selected = options(); selected.specification.claims[0].prefix.push_str("exactly ");
    let policy = prepare(SOURCE, SCHEMA, UntrustedEncoding::ByteFallback, selected);
    assert_ne!(policy.preflight_metadata(), original.preflight_metadata());
}

#[test]
fn consent_claim_types_and_exact_original_schema_are_checked_before_any_forward() {
    let planner = planner(UntrustedEncoding::ByteFallback);
    let (judge, identity) = judge(&planner, UntrustedEncoding::ByteFallback);
    for mutation in 0..5 {
        let object = planner.plan_document_with_control(SOURCE,
            &request(SCHEMA, ExtractionBatchGrounding::Structural), extraction_limits(), &mut Continue).unwrap();
        let mut selected = options();
        match mutation {
            0 => selected.specification.experimental_opt_in = false,
            1 => selected.specification.claims[0].path = vec![ClaimPathStep::Property("absent".to_owned())],
            2 => selected.specification.claims[0].value_kind = ClaimValueKind::Boolean,
            3 => selected.specification.claims.push(selected.specification.claims[0].clone()),
            _ => selected.limits.max_fields = 1,
        }
        assert!(PreparedInt8SemanticObjectDocument::new(object, Arc::clone(&judge), identity.clone(),
            JudgeLimits::default(), selected, judge_mapping(), &mut Continue).is_err(), "mutation {mutation}");
    }
}

#[test]
fn every_native_axis_reserves_maximum_extraction_before_claims_exist() {
    for axis in 0..5 {
        let planner = planner(UntrustedEncoding::ByteFallback);
        let (judge, identity) = judge(&planner, UntrustedEncoding::ByteFallback);
        let object = planner.plan_document_with_control(SOURCE,
            &request(SCHEMA, ExtractionBatchGrounding::Structural), extraction_limits(), &mut Continue).unwrap();
        let mut selected = options(); selected.max_model_work = object.preflight_metadata().planned_work();
        lower(&mut selected.max_model_work, axis);
        assert!(PreparedInt8SemanticObjectDocument::new(object, judge, identity, JudgeLimits::default(),
            selected, judge_mapping(), &mut Continue).is_err(), "axis {axis}");
    }
}
fn lower(work: &mut Int8Work, axis: usize) {
    match axis { 0 => work.forward_positions -= 1, 1 => work.projected_logits -= 1,
        2 => work.attention_pairs -= 1, 3 => work.projections.dot_products -= 1,
        _ => work.projections.multiply_accumulates -= 1 }
}

#[test]
fn wrong_model_and_each_encoding_policy_axis_are_refused_before_generation() {
    for mutation in 0..6 {
        let encoding = UntrustedEncoding::SafeBpeV1(compact_limits());
        let planner = planner(encoding.clone());
        let mut changed = compact_limits();
        match mutation { 1 => changed.max_input_bytes -= 1, 2 => changed.max_output_tokens -= 1,
            3 => changed.max_pair_checks -= 1, 4 => changed.max_pair_bytes -= 1, _ => {} }
        let review_encoding = if mutation == 5 { UntrustedEncoding::ByteFallback }
            else { UntrustedEncoding::SafeBpeV1(changed) };
        let (judge, mut identity) = judge(&planner, review_encoding);
        if mutation == 0 { identity.logical_model_digest = Sha256Digest::of_bytes(b"another model"); }
        let object = planner.plan_document_with_control(SOURCE,
            &request(SCHEMA, ExtractionBatchGrounding::Structural), extraction_limits(), &mut Continue).unwrap();
        assert!(PreparedInt8SemanticObjectDocument::new(object, judge, identity, JudgeLimits::default(),
            options(), judge_mapping(), &mut Continue).is_err(), "mutation {mutation}");
    }
}

#[test]
fn all_original_cancellation_causes_survive_preparation() {
    let planner = planner(UntrustedEncoding::ByteFallback);
    let (judge, identity) = judge(&planner, UntrustedEncoding::ByteFallback);
    for cause in causes() {
        let object = planner.plan_document_with_control(SOURCE,
            &request(SCHEMA, ExtractionBatchGrounding::Structural), extraction_limits(), &mut Continue).unwrap();
        let result = PreparedInt8SemanticObjectDocument::new(object, Arc::clone(&judge), identity.clone(),
            JudgeLimits::default(), options(), judge_mapping(), &mut Stop(cause));
        assert_eq!(result.err().unwrap().cancellation(), Some(cause));
    }
}

struct Composition<'s> {
    source: &'s str, schema: RootObjectSchema, extraction: Int8ObjectExtractionMapRun,
    judge: Arc<JudgePlanner>, identity: ExecutionIdentity, options: Int8SemanticOptions,
    mapping: Int8FaithfulnessMapLimits, expected: Int8SemanticObjectDocumentPreflight,
}
fn composition<'s>(source: &'s str, schema: &str, grounding: ExtractionBatchGrounding,
    encoding: UntrustedEncoding, selected: Int8SemanticOptions,
    values: impl FnOnce(usize) -> Vec<String>) -> Composition<'s> {
    let planner = planner(encoding.clone());
    let (judge, identity) = judge(&planner, encoding);
    let object = planner.plan_document_with_control(source, &request(schema, grounding),
        extraction_limits(), &mut Continue).unwrap();
    let count = object.preflight_metadata().chunk_count();
    let prepared = PreparedInt8SemanticObjectDocument::new(object, judge, identity, JudgeLimits::default(),
        selected, judge_mapping(), &mut Continue).unwrap();
    let PreparedInt8SemanticObjectDocument { extraction, source, judge, judge_identity: identity,
        options, judge_mapping: mapping, expected, .. } = prepared;
    let (extraction, schema) = object_fixture(extraction, values(count), &mut Continue).unwrap();
    Composition { source, schema, extraction, judge, identity, options, mapping, expected }
}
fn standard(source: &str, encoding: UntrustedEncoding) -> Composition<'_> {
    composition(source, SCHEMA, ExtractionBatchGrounding::Structural, encoding, options(), |count| {
        assert!(count > 1); let mut values = vec!["{}".to_owned(); count];
        values[0] = r#"{"amount":7}"#.to_owned(); values[count - 1] = r#"{"name":"Alice"}"#.to_owned(); values
    })
}
fn fields(fixture: &Composition<'_>) -> Vec<RenderedField> {
    prepare_fields(&fixture.schema, &fixture.extraction, &fixture.expected, &fixture.options, &mut Continue).unwrap()
}
fn reviews<'a>(fixture: &Composition<'_>, requests: &'a [JudgeRequest]) -> PreparedReviews<'a> {
    prepare_reviews(&fixture.judge, &fixture.identity, JudgeLimits::default(), requests,
        &fixture.expected, &fixture.options, fixture.mapping, &mut Continue).unwrap()
}
fn synthetic_results(reviews: &PreparedReviews<'_>, favorite: Option<&str>) -> Vec<Int8FaithfulnessMapRun> {
    reviews.maps.iter().map(|plan| map_fixture(plan, favorite, &mut Continue).unwrap()).collect()
}
fn complete(fixture: Composition<'_>, favorite: Option<&str>) -> Int8SemanticObjectDocumentRun {
    let fields = fields(&fixture);
    let requests = review_requests(fixture.source, &fields, &fixture.options, &mut Continue).unwrap();
    let reviews = reviews(&fixture, &requests);
    let results = synthetic_results(&reviews, favorite);
    finish_combined(fixture.extraction, fields, &reviews, results, fixture.expected,
        &fixture.options, &mut Continue).unwrap()
}

#[test]
fn original_object_stays_unchanged_and_every_claim_reviews_the_complete_original_source() {
    let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback);
    let expected = fixture.expected.clone(); let original = canonjson::canonical_bytes(&fixture.extraction).unwrap();
    assert_eq!(fixture.extraction.object.json(), r#"{"amount":7,"name":"Alice"}"#);
    let fields = fields(&fixture);
    assert_eq!(fields[0].claim.as_deref(), Some("The document reports amount as 7."));
    assert_eq!(fields[1].claim.as_deref(), Some("The document reports name as \"Alice\"."));
    for request in review_requests(SOURCE, &fields, &fixture.options, &mut Continue).unwrap() {
        let JudgeRequest::Faithfulness { source, .. } = request else { panic!("faithfulness only"); };
        assert_eq!(source, SOURCE);
    }
    let run = complete(fixture, Some("unsupported"));
    expected.verify_completed_with_control(&run, &mut Continue).unwrap();
    assert_eq!(canonjson::canonical_bytes(&run.extraction).unwrap(), original);
    assert_eq!(run.semantic.attempted_fields, 2); assert_eq!(run.semantic.checked_fields, 2);
    assert_eq!(run.semantic.not_checked_fields, 0); assert!(!run.semantic.single_context_equivalence);
    assert!(run.semantic.same_model_correlated); assert_eq!(run.semantic.calibration, CALIBRATION);
    for field in &run.semantic.fields {
        let review = field.review.as_ref().unwrap();
        assert!(review.chunks.len() > 1); assert_eq!(review.source_span.byte_end, SOURCE.len());
        assert_eq!(review.source_span.scalar_end, SOURCE.chars().count());
        assert_eq!(review.aggregate.relation, Some(FaithfulnessRelation::Unsupported));
    }
    assert_eq!(run.reserved_model_work, run.extraction_reserved_work.checked_add(run.semantic_model_work).unwrap());
    assert_eq!(run.model_work, run.extraction.partial_map.model_work.checked_add(run.semantic_model_work).unwrap());
    assert!(run.model_work.forward_positions < run.reserved_model_work.forward_positions);
}

#[test]
fn absent_null_empty_and_verbatim_fields_do_not_become_supported_claims() {
    let schema = r#"{"type":"object","additionalProperties":false,"properties":{"amount":{"type":"number"},"absent":{"type":"number"},"nothing":{"type":"null"},"quote":{"type":"string","maxLength":16,"x-fnlp-source":"verbatim"},"empty":{"type":"array","maxItems":1,"items":{"type":"number"}}},"required":["amount","nothing","quote","empty"]}"#;
    let mut selected = options();
    selected.specification.claims = vec![rule("amount", ClaimValueKind::Number), rule("absent", ClaimValueKind::Number)];
    let fixture = composition("Alice 7.\nAlice 7.\nAlice 7.", schema,
        ExtractionBatchGrounding::SourceMembership, UntrustedEncoding::ByteFallback, selected, |count| {
            let mut values = vec!["{}".to_owned(); count];
            values[0] = r#"{"amount":7,"nothing":null,"quote":"Alice","empty":[]}"#.to_owned(); values
        });
    let rendered = fields(&fixture); assert_eq!(rendered.len(), 4);
    assert!(!rendered.iter().any(|field| field.pointer == "/absent"));
    let run = complete(fixture, None);
    assert_eq!(run.semantic.attempted_fields, 1); assert_eq!(run.semantic.checked_fields, 0);
    assert_eq!(run.semantic.not_checked_fields, 4);
    for (pointer, reason) in [("/nothing", SemanticNotChecked::NullValue),
        ("/quote", SemanticNotChecked::VerbatimMembershipOnly), ("/empty", SemanticNotChecked::EmptyContainer),
        ("/amount", SemanticNotChecked::JudgeAbstained)] {
        assert_eq!(run.semantic.fields.iter().find(|field| field.json_pointer == pointer).unwrap().not_checked, Some(reason));
    }
}

#[test]
fn all_review_maps_share_every_native_axis_and_no_early_eos_reservation_is_refunded() {
    let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback);
    let requests = review_requests(SOURCE, &fields(&fixture), &fixture.options, &mut Continue).unwrap();
    let prepared = reviews(&fixture, &requests);
    let complete = fixture.expected.extraction.planned_work().checked_add(prepared.work).unwrap();
    let first = fixture.expected.extraction.planned_work().checked_add(prepared.maps[0].planned_work()).unwrap();
    for axis in 0..5 {
        let mut selected = fixture.options.clone(); selected.max_model_work = complete;
        lower(&mut selected.max_model_work, axis); assert!(fits(first, selected.max_model_work));
        assert!(prepare_reviews(&fixture.judge, &fixture.identity, JudgeLimits::default(), &requests,
            &fixture.expected, &selected, fixture.mapping, &mut Continue).is_err(), "axis {axis}");
    }
    let mut selected = fixture.options.clone();
    selected.max_model_work = fixture.extraction.partial_map.model_work.checked_add(prepared.work).unwrap();
    assert!(!fits(complete, selected.max_model_work));
    assert!(prepare_reviews(&fixture.judge, &fixture.identity, JudgeLimits::default(), &requests,
        &fixture.expected, &selected, fixture.mapping, &mut Continue).is_err());
}

#[test]
fn review_prompt_and_full_vocabulary_logit_limits_never_renew_per_field() {
    let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback);
    let requests = review_requests(SOURCE, &fields(&fixture), &fixture.options, &mut Continue).unwrap();
    let prepared = reviews(&fixture, &requests);
    for axis in 0..2 {
        let mut selected = fixture.options.clone();
        if axis == 0 { selected.limits.max_total_prompt_tokens = prepared.prompt_tokens - 1; }
        else { selected.limits.max_total_projected_logits = prepared.work.projected_logits - 1; }
        assert!(prepare_reviews(&fixture.judge, &fixture.identity, JudgeLimits::default(), &requests,
            &fixture.expected, &selected, fixture.mapping, &mut Continue).is_err());
    }
}

#[test]
fn compact_schema_probes_reconstruction_and_every_review_share_the_complete_allowance() {
    let encoding = UntrustedEncoding::SafeBpeV1(compact_limits());
    let planner = planner(encoding.clone()); let (judge, identity) = judge(&planner, encoding.clone());
    let args = request(SCHEMA, ExtractionBatchGrounding::Structural);
    let first = planner.plan_document_with_control(SOURCE, &args, extraction_limits(), &mut Continue).unwrap();
    let first = PreparedInt8SemanticObjectDocument::new(first, Arc::clone(&judge), identity.clone(),
        JudgeLimits::default(), options(), judge_mapping(), &mut Continue).unwrap();
    let prior = first.input_encoding_work().unwrap(); assert!(prior.input_bytes() > SOURCE.len());
    let authority = first.preflight_metadata();
    let second = planner.plan_document_with_control(SOURCE, &args, extraction_limits(), &mut Continue).unwrap();
    let second = PreparedInt8SemanticObjectDocument::new(second, judge, identity, JudgeLimits::default(),
        options(), judge_mapping(), &mut Continue).unwrap();
    assert_eq!(second.preflight_metadata(), authority);
    let second = second.with_prior_preparation_encoding_work(prior).unwrap();
    assert_eq!(second.input_encoding_work(), Some(prior.checked_add(prior).unwrap()));
    assert_eq!(planner.map_document_encoding_work().unwrap(), second.input_encoding_work());
    let fixture = standard(SOURCE, encoding);
    let initial = fixture.expected.initial_encoding_work;
    let run = complete(fixture, Some("unsupported"));
    let sum = run.semantic.fields.iter().filter_map(|field| field.review.as_ref())
        .try_fold(initial, |total, run| total.checked_add(run.input_encoding.as_ref().unwrap().work)).unwrap();
    assert_eq!(run.input_encoding.as_ref().unwrap().work, sum);
    assert!(sum.input_bytes() > initial.input_bytes());
}

#[test]
fn compact_prior_preparation_cannot_be_forged_into_byte_default_execution() {
    let compact = prepare(SOURCE, SCHEMA, UntrustedEncoding::SafeBpeV1(compact_limits()), options());
    let spent = compact.input_encoding_work().unwrap();
    let byte = prepare(SOURCE, SCHEMA, UntrustedEncoding::ByteFallback, options());
    assert!(byte.with_prior_preparation_encoding_work(spent).is_err());
}

#[test]
fn corrupted_missing_or_reordered_review_results_never_become_a_partial_success() {
    for mutation in 0..4 {
        let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback); let fields = fields(&fixture);
        let requests = review_requests(SOURCE, &fields, &fixture.options, &mut Continue).unwrap();
        let prepared = reviews(&fixture, &requests); let mut results = synthetic_results(&prepared, Some("unsupported"));
        match mutation { 0 => { results.pop(); }, 1 => results.reverse(),
            2 => results[1].model_work.forward_positions += 1,
            _ => results[1].aggregate.source_bytes += 1 }
        assert!(finish_combined(fixture.extraction, fields, &prepared, results, fixture.expected,
            &fixture.options, &mut Continue).is_err(), "mutation {mutation}");
    }
}

#[test]
fn exact_result_binding_covers_diagnostics_native_counters_and_nested_source_results() {
    for mutation in 0..11 {
        let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback); let expected = fixture.expected.clone();
        let mut run = complete(fixture, Some("unsupported"));
        match mutation {
            0 => run.semantic.fields[0].rendered_claim.as_mut().unwrap().push('!'),
            1 => run.semantic.fields[0].json_pointer.push('x'),
            2 => run.semantic.fields[0].review.as_mut().unwrap().source_span.byte_end -= 1,
            3 => run.model_work.forward_positions += 1,
            4 => run.reserved_model_work.projected_logits -= 1,
            5 => run.mask_node_visit_charge += 1,
            6 => run.review_prompt_tokens += 1,
            7 => run.judge_head_count += 1,
            8 => run.semantic.checked_fields -= 1,
            9 => run.semantic.same_model_correlated = false,
            _ => run.semantic.single_context_equivalence = true,
        }
        assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err(), "mutation {mutation}");
    }
}

#[test]
fn same_geometry_reviews_from_another_source_cannot_be_substituted() {
    let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback); let expected = fixture.expected.clone();
    let mut run = complete(fixture, Some("unsupported"));
    let changed = SOURCE.replace("Alice", "Elise");
    let mut other = complete(standard(&changed, UntrustedEncoding::ByteFallback), Some("unsupported"));
    std::mem::swap(&mut run.semantic.fields[0].review, &mut other.semantic.fields[0].review);
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
    // Even recomputing the outer private seal in this test cannot grant the
    // nested request's expected source/claim authority to the substituted map.
    run.result_binding = result_binding(&run, options().limits.max_output_bytes, &mut Continue).unwrap();
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
}

#[test]
fn full_envelope_bound_and_private_association_cancellation_are_fail_closed() {
    let run = complete(standard(SOURCE, UntrustedEncoding::ByteFallback), Some("unsupported"));
    let bytes = serde_json::to_vec(&run).unwrap().len() as u64;
    assert!(result_binding(&run, bytes, &mut Continue).is_ok());
    assert!(matches!(result_binding(&run, bytes - 1, &mut Continue), Err(Int8SemanticObjectDocumentError::OutputBudget)));
    for cause in causes() {
        assert_eq!(result_binding(&run, u64::MAX, &mut Stop(cause)).err().unwrap().cancellation(), Some(cause));
    }
    let wire = serde_json::to_string(&run).unwrap();
    for hidden in ["request_binding", "result_binding", "completion_binding"] { assert!(!wire.contains(hidden)); }
}

#[test]
fn completed_authority_preserves_cancellation_and_hides_private_fingerprints() {
    let fixture = standard(SOURCE, UntrustedEncoding::ByteFallback); let expected = fixture.expected.clone();
    let run = complete(fixture, Some("unsupported"));
    for cause in causes() {
        assert_eq!(expected.verify_completed_with_control(&run, &mut Stop(cause)).err().unwrap().cancellation(), Some(cause));
    }
    let debug = format!("{expected:?}"); assert!(!debug.contains("request_binding"));
    assert!(!debug.contains(SOURCE)); assert!(!debug.contains("Alice"));
}

#[test]
fn conflicts_or_missing_required_values_stop_before_any_semantic_review() {
    for conflicting in [false, true] {
        let planner = planner(UntrustedEncoding::ByteFallback);
        let object = planner.plan_document_with_control(SOURCE,
            &request(SCHEMA, ExtractionBatchGrounding::Structural), extraction_limits(), &mut Continue).unwrap();
        let mut values = vec!["{}".to_owned(); object.preflight_metadata().chunk_count()];
        values[0] = r#"{"amount":7}"#.to_owned();
        if conflicting { values[1] = r#"{"amount":8,"name":"Alice"}"#.to_owned(); }
        assert!(object_fixture(object, values, &mut Continue).is_err());
    }
}
