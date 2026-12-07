//! Real pinned planning and genuine native completion seals with scripted
//! numerical boundaries. No model execution or semantic-quality claim.
use super::*;
use crate::{
    corpus::summarize::CorpusSummaryLimits,
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{portable_int8::ProjectionWork, strict_int8::STRICT_INT8_EXECUTION},
    tasks::{judge::FaithfulnessAggregationPolicy, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::quantized::long::summary::tests::semantic_composition_fixture as summary_fixture,
        judge::quantized::faithfulness_map::tests::semantic_composition_fixture as review_fixture},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls, untrusted::SafeBpeLimits},
};
pub(crate) const SOURCE: &str = "Alice met βob.\r\nCarol met Dave. Café 上海 😀 <think> stays literal.";
struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn maximum() -> Int8Work {
    Int8Work { forward_positions: u64::MAX / 4, projected_logits: u64::MAX / 4, attention_pairs: u64::MAX / 4,
        projections: ProjectionWork { dot_products: u64::MAX / 4, multiply_accumulates: u64::MAX / 4 } }
}
fn compact_policy() -> UntrustedEncoding {
    UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 29 })
}
fn total_encoding() -> SafeBpeWorkLimits {
    SafeBpeWorkLimits { max_input_bytes: 1 << 26, max_output_tokens: 1 << 24,
        max_pair_checks: 1 << 32, max_pair_bytes: 1 << 35 }
}
fn identity(planner: &SourceTaskPlanner) -> ExecutionIdentity {
    let digest = Sha256Digest::of_bytes(b"private-semantic-summary-document-planning-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(),
        logical_model_digest: digest, artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(),
        packing_set_digest: digest, tokenizer_digest: planner.tokenizer_digest(), template_digest: *planner.template_digest(),
        task_spec: SUMMARIZE_TASK_VERSION.to_owned(), taskir_digest: digest, prompt_digest: digest,
        grammar_compiler_version: "uncompiled".to_owned(), schema_digest: digest,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "uncompiled".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: digest, decision_policy_digest: digest,
        backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(), host_class: None, compiler_identity: None }
}
fn configuration(mode: usize) -> Int8SummaryDocumentBatchConfig {
    let verification = GroundingBudget { max_fields: 4096, max_matches: 16384, max_scan_steps: 67_108_864 };
    let mut planning = SourcePlanningLimits::default(); planning.source.verification = verification;
    Int8SummaryDocumentBatchConfig {
        options: SummaryOptions::default(), synthesis_options: SummaryOptions::default(),
        budget: TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
            max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(8192).unwrap().kv_bytes },
        planning, mapping: Int8SourceMapLimits {
            chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 16, max_chunk_tokens: 8192,
                context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 4096 },
            reduction: ExecutionLimits { map_batch_chunks: 2, reduce_fan_in: 2,
                max_value_bytes: 4 << 20, max_result_bytes: 8 << 20, ..ExecutionLimits::default() },
            max_model_work: maximum(), mask_limits: MaskWorkLimits::default(),
            mask_visits_per_chunk: 1000, max_mask_visits: 64_000,
        },
        aggregation: Int8SummaryLimits { aggregation: CorpusSummaryLimits { max_value_bytes: 1 << 20,
                ..CorpusSummaryLimits::default() }, max_bullets: 16, max_result_bytes: 8 << 20 },
        synthesis: (mode > 0).then_some(SummarySynthesisLimits {
            max_evidence_segments: 64, max_evidence_bytes: 4096, verification }),
        hierarchy: (mode > 1).then_some(SummaryHierarchyLimits {
            max_levels: 4, max_passes: 3, ..SummaryHierarchyLimits::default() }),
        max_model_work: maximum(), max_mask_visits: 64_000,
        max_verification: scale_verification(verification, 128).unwrap(),
        max_synthesis_verification: verification,
        max_summary_scan_steps: CorpusSummaryLimits::default().max_scan_steps,
    }
}
fn options(config: Int8SummaryDocumentBatchConfig) -> Int8SourceSemanticOptions {
    Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 600_000, minimum_margin_milli: 100,
            evidence_window_bytes: 16, max_evidence_windows: 8, max_evidence_spans: 8 },
        judge_budget: config.budget,
        limits: SourceSemanticLimits { max_statements: 32, max_source_bytes: 4096, max_claim_bytes: 4096,
            max_total_claim_bytes: 1 << 20, max_total_prompt_tokens: 1_000_000,
            max_total_projected_logits: u64::MAX / 4, max_output_bytes: 64 << 20 },
        max_model_work: maximum() }
}
fn review_limits() -> Int8FaithfulnessMapLimits {
    Int8FaithfulnessMapLimits { chunks: ChunkLimits { max_input_bytes: 8192,
            max_chunk_bytes: 16, max_chunk_tokens: 8192, context_tokens: 8192, reserved_tokens: 1,
            max_chunks: 64, max_tokenizer_calls: 4096 },
        max_model_work: maximum(), max_retained_result_bytes: 4 << 20,
        max_result_bytes: 8 << 20, aggregation: FaithfulnessAggregationPolicy::default() }
}
fn factory(mode: usize, compact: bool) -> Arc<Int8SummaryDocumentBatchPlanner> {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let planner = Arc::new(SourceTaskPlanner::pinned(controls.template_controls(), eos).unwrap());
    let identity = identity(&planner);
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: identity.source_revision.clone(), recipe_id: identity.quant_recipe.clone(),
        source_root_sha256: Sha256Digest::of_bytes(b"fixture-source").to_hex(),
        logical_model_sha256: identity.logical_model_digest.to_hex() };
    let factory = Int8SummaryDocumentBatchPlanner::for_model(&model, planner, identity, configuration(mode)).unwrap();
    Arc::new(if compact { factory.with_map_document_encoding(compact_policy(), total_encoding()).unwrap() } else { factory })
}
fn prepare(factory: Arc<Int8SummaryDocumentBatchPlanner>, source: String,
    mut alter: impl FnMut(&mut Int8SourceSemanticOptions, &mut Int8FaithfulnessMapLimits))
    -> Result<PreparedInt8SemanticSummaryDocument, Int8SemanticSummaryDocumentError> {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let judge = Arc::new(JudgePlanner::pinned(controls.template_controls(), eos).unwrap()
        .with_document_encoding(factory.document_encoding().clone()).unwrap());
    let mut identity = factory.execution_identity().clone();
    identity.task_spec = "judge-v1".to_owned(); identity.template_digest = *judge.template_digest();
    let mut options = options(*factory.config()); let mut review = review_limits();
    alter(&mut options, &mut review);
    PreparedInt8SemanticSummaryDocument::new(factory, source, judge, identity, JudgeLimits::default(),
        options, review, &mut Continue)
}
/// Shared hosted fixture retains real pinned compilers, source ownership and
/// all opaque original-document commitments without executing a model.
pub(crate) fn fixture(mode: usize, compact: bool) -> PreparedInt8SemanticSummaryDocument {
    fixture_with_source(mode, compact, SOURCE.to_owned())
}
pub(crate) fn fixture_with_source(mode: usize, compact: bool, source: String) -> PreparedInt8SemanticSummaryDocument {
    prepare(factory(mode, compact), source, |_, _| {}).unwrap()
}
fn aggregate(prepared: &PreparedInt8SemanticSummaryDocument, empty: bool) -> Int8SummaryDocumentRun {
    let plan = prepared.factory.plan(&prepared.source.source, &prepared.source.operation, &mut Continue, true).unwrap();
    prepared.factory.compare(&plan, &prepared.source, &mut Continue).unwrap();
    let NativePlan::Aggregated { plan, limits, .. } = plan else { panic!("aggregate fixture only") };
    Int8SummaryDocumentRun::Aggregated(summary_fixture(plan, limits, empty).unwrap())
}
fn complete(prepared: &PreparedInt8SemanticSummaryDocument, empty: bool, favorite: Option<&str>)
    -> Int8SemanticSummaryDocumentRun {
    let summary = aggregate(prepared, empty);
    let statements = prepare_statements(&summary, &prepared.expected, &mut Continue).unwrap();
    let requests = prepared.review_requests(&statements, &mut Continue).unwrap();
    let reviews = prepared.prepare_reviews(&requests, &mut Continue).unwrap();
    let results = reviews.maps.iter().map(|plan| review_fixture(plan, favorite, &mut Continue).unwrap()).collect();
    prepared.finish(summary, statements, &reviews, results, &mut Continue).unwrap()
}
fn axis(work: &mut Int8Work, index: usize) -> &mut u64 {
    match index { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn genuine_all_mode_plans_keep_original_owners_and_complete_continuation_reservations() {
    fn send_sync<T: Send + Sync + 'static>() {}
    send_sync::<PreparedInt8SemanticSummaryDocument>();
    for mode in 0..3 { for compact in [false, true] {
        let prepared = fixture(mode, compact);
        let config = prepared.generation_config();
        assert_eq!(prepared.source.source, SOURCE);
        assert!(Arc::ptr_eq(&prepared.factory.planner, &prepared.factory.retained_owners()));
        assert_eq!(prepared.execution_identities().len(), prepared.preflight_metadata().chunk_count());
        assert!(prepared.execution_identities().len() > 1);
        assert_eq!(prepared.preflight_metadata().source_span().byte_end, SOURCE.len());
        assert_eq!(prepared.preflight_metadata().source_span().scalar_end, SOURCE.chars().count());
        assert_eq!(prepared.source_reserved_work(), prepared.source.expected.work);
        check_source_authority(config, prepared.source.expected).unwrap();
        let plan = prepared.factory.plan(SOURCE, &prepared.source.operation, &mut Continue, true).unwrap();
        prepared.factory.compare(&plan, &prepared.source, &mut Continue).unwrap();
        assert_eq!(plan.expected().unwrap(), prepared.source.expected);
        assert_eq!(prepared.input_encoding_work().unwrap().is_some(), compact);
        assert_eq!(config.continuation_passes(), [0, 1, 3][mode]);
        assert_eq!(prepared.max_result_bytes(), prepared.options().limits.max_output_bytes);
    } }
}

#[test]
fn every_final_bullet_reviews_the_complete_unicode_source_and_leaves_summary_unchanged() {
    for favorite in [Some("entailed"), Some("contradicted"), Some("unsupported"), None] {
        let prepared = fixture(0, false);
        let source_summary = aggregate(&prepared, false);
        let exact = crate::canonjson::canonical_bytes(&source_summary).unwrap();
        let statements = prepare_statements(&source_summary, &prepared.expected, &mut Continue).unwrap();
        let requests = prepared.review_requests(&statements, &mut Continue).unwrap();
        for request in &requests {
            let JudgeRequest::Faithfulness { source, claim, .. } = request else { panic!("review") };
            assert_eq!(source, SOURCE);
            assert!(statements.iter().any(|row| row.claim.as_ref() == Some(claim)));
        }
        let reviews = prepared.prepare_reviews(&requests, &mut Continue).unwrap();
        for plan in &reviews.maps {
            assert_eq!(plan.preflight_metadata().source_span(), prepared.expected.source.source_span());
            assert!(plan.chunk_count() > 1);
        }
        let outputs = reviews.maps.iter().map(|plan| review_fixture(plan, favorite, &mut Continue).unwrap()).collect();
        let run = prepared.finish(source_summary, statements, &reviews, outputs, &mut Continue).unwrap();
        assert_eq!(crate::canonjson::canonical_bytes(&run.summary).unwrap(), exact);
        assert_eq!(run.semantic.attempted_statements, bullet_count(&run.summary));
        assert_eq!(run.semantic.evidence_scope, SEMANTIC_SUMMARY_DOCUMENT_SCOPE);
        assert!(!run.semantic.single_context_equivalence);
        for (index, row) in run.semantic.statements.iter().enumerate() {
            assert_eq!(row.target, SourceSemanticTarget::SummaryBullet { index });
            assert_eq!(row.claim.as_deref(), bullet_text(&run.summary, index));
            assert_eq!(row.review.as_ref().unwrap().source_span, prepared.expected.source.source_span());
        }
        prepared.preflight_metadata().verify_completed_with_control(&run, &mut Continue).unwrap();
    }
}

#[test]
fn empty_summary_retains_real_generation_but_makes_no_review_request_or_refund() {
    let prepared = fixture(0, false);
    let run = complete(&prepared, true, None);
    assert_eq!(bullet_count(&run.summary), 0);
    assert_eq!(run.semantic.attempted_statements, 0);
    assert_eq!(run.semantic.not_checked_statements, 1);
    assert_eq!(run.semantic.statements.len(), 1);
    assert_eq!(run.semantic.statements[0].target, SourceSemanticTarget::EmptySummary);
    assert_eq!(run.semantic.statements[0].not_checked, Some(SourceSemanticNoCheck::EmptySummary));
    assert!(run.semantic.statements[0].review.is_none());
    assert_eq!(run.semantic_model_work, Int8Work::default());
    assert_eq!(run.source_reserved_work, run.reserved_model_work);
    assert_ne!(summary_work(&run.summary), Int8Work::default());
}

#[test]
fn all_five_combined_axes_charge_full_generation_reservation_without_early_eos_refunds() {
    let prepared = fixture(0, false);
    let run = complete(&prepared, false, Some("entailed"));
    let reserved = add(prepared.source_reserved_work(), run.semantic_model_work).unwrap();
    assert_eq!(reserved, run.reserved_model_work);
    assert!(run.source_reserved_work.forward_positions > summary_work(&run.summary).forward_positions);
    for index in 0..5 {
        let mut short = reserved; *axis(&mut short, index) -= 1;
        assert!(reserve_combined(prepared.source_reserved_work(), run.semantic_model_work, short).is_err());
    }
    // A larger full semantic allowance does not widen the configured source
    // map/continuation authority or any independent source verification axis.
    for index in 0..5 {
        let mut wider = *prepared.generation_config();
        let mut required = prepared.source_reserved_work();
        *axis(&mut wider.max_model_work, index) = *axis(&mut required, index) - 1;
        assert!(check_source_authority(&wider, prepared.source.expected).is_err());
    }
    let mut wider = *prepared.generation_config(); wider.max_mask_visits = prepared.reserved_mask_visits() - 1;
    assert!(check_source_authority(&wider, prepared.source.expected).is_err());
    for index in 0..3 {
        let mut wider = *prepared.generation_config();
        let required = wider.source_verification_reservation().unwrap();
        match index { 0 => wider.max_verification.max_fields = required.max_fields - 1,
            1 => wider.max_verification.max_matches = required.max_matches - 1,
            _ => wider.max_verification.max_scan_steps = required.max_scan_steps - 1 }
        assert!(check_source_authority(&wider, prepared.source.expected).is_err());
    }
}

#[test]
fn late_claim_work_or_shape_failure_cannot_return_a_partially_reviewed_summary() {
    for index in 0..4 {
        let prepared = fixture(0, false);
        let summary = aggregate(&prepared, false);
        let mut statements = prepare_statements(&summary, &prepared.expected, &mut Continue).unwrap();
        assert!(statements.len() > 1);
        let requests = prepared.review_requests(&statements, &mut Continue).unwrap();
        let reviews = prepared.prepare_reviews(&requests, &mut Continue).unwrap();
        let mut outputs: Vec<_> = reviews.maps.iter()
            .map(|plan| review_fixture(plan, Some("entailed"), &mut Continue).unwrap()).collect();
        match index { 0 => { outputs.pop(); }, 1 => { outputs.swap(0, 1); },
            2 => { outputs.last_mut().unwrap().source_span.byte_end -= 1; },
            _ => { statements.last_mut().unwrap().claim = Some("substituted final claim".to_owned()); } }
        assert!(prepared.finish(summary, statements, &reviews, outputs, &mut Continue).is_err());
    }
}

#[test]
fn original_source_review_policy_claims_and_complete_payload_are_bound() {
    let prepared = fixture(0, false);
    let mut run = complete(&prepared, false, Some("entailed"));
    let other = fixture_with_source(0, false, SOURCE.replace("Alice", "Elsie"));
    assert_eq!(other.preflight_metadata().source_span(), prepared.preflight_metadata().source_span());
    assert!(other.preflight_metadata().verify_completed_with_control(&run, &mut Continue).is_err());
    let changed = prepare(factory(0, false), SOURCE.to_owned(), |options, _| {
        options.judge_policy.minimum_margin_milli += 1;
    }).unwrap();
    assert!(changed.preflight_metadata().verify_completed_with_control(&run, &mut Continue).is_err());
    let expected = prepared.preflight_metadata();
    run.semantic.statements[0].claim.as_mut().unwrap().push('!');
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
    run.semantic.statements[0].claim.as_mut().unwrap().pop();
    expected.verify_completed_with_control(&run, &mut Continue).unwrap();
    run.reserved_model_work.forward_positions -= 1;
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
    run.reserved_model_work.forward_positions += 1;
    let Int8SummaryDocumentRun::Aggregated(summary) = &mut run.summary else { panic!("aggregate") };
    summary.summary.bullets[0].evidence[0].citations[0].spans[0].byte_end += 1;
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
}

#[test]
fn compact_source_reconstruction_and_all_reviews_share_actual_nonrenewable_work() {
    let prepared = fixture(0, true);
    let initial = prepared.input_encoding_work().unwrap().unwrap();
    let run = complete(&prepared, false, Some("entailed"));
    let encoding = run.input_encoding.as_ref().unwrap();
    assert!(encoding.generation_work.input_bytes() > initial.input_bytes());
    assert!(encoding.review_work.input_bytes() > 0);
    assert_eq!(encoding.work, encoding.generation_work.checked_add(encoding.review_work).unwrap());
    assert_eq!(Some(encoding.work), prepared.input_encoding_work().unwrap());
    let mut sum = SafeBpeWork::default();
    for statement in &run.semantic.statements {
        sum = sum.checked_add(statement.review.as_ref().unwrap().input_encoding.as_ref().unwrap().work).unwrap();
    }
    assert_eq!(sum, encoding.review_work);
    prepared.preflight_metadata().verify_completed_with_control(&run, &mut Continue).unwrap();
    let baseline = encoding.work;
    for index in 0..4 {
        let mut limits = encoding.limits;
        match index { 0 => limits.max_input_bytes = baseline.input_bytes() as u64 - 1,
            1 => limits.max_output_tokens = baseline.output_tokens() as u64 - 1,
            2 => limits.max_pair_checks = baseline.pair_checks() - 1,
            _ => limits.max_pair_bytes = baseline.pair_bytes() - 1 }
        assert!(check_encoding_work(&encoding.policy, Some(limits), baseline).is_err());
    }
}

#[test]
fn failed_or_cancelled_review_preparation_keeps_its_actual_encoding_debit_and_attempt_owner() {
    struct CancelAfter { polls: usize, after: usize }
    impl DecodeStepControl for CancelAfter {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.polls += 1; (self.polls == self.after).then_some(DecodeCancellationKind::PollQuota)
        }
    }
    let probe = fixture(0, true);
    let statements = vec![Statement { target: SourceSemanticTarget::SummaryBullet { index: 0 },
        claim: Some("Alice met βob.".to_owned()), not_checked: None }];
    let requests = probe.review_requests(&statements, &mut Continue).unwrap();
    let mut counter = CancelAfter { polls: 0, after: usize::MAX };
    probe.prepare_reviews(&requests, &mut counter).unwrap();
    assert!(counter.polls > 10);
    let prepared = fixture(0, true);
    prepared.claim_attempt().unwrap();
    let before = prepared.input_encoding_work().unwrap().unwrap();
    let mut stopped = CancelAfter { polls: 0, after: counter.polls - 1 };
    let failed = prepared.prepare_reviews(&requests, &mut stopped).err().unwrap();
    assert_eq!(failed.cancellation(), Some(DecodeCancellationKind::PollQuota));
    let after = prepared.input_encoding_work().unwrap().unwrap();
    assert!(after.input_bytes() > before.input_bytes());
    assert!(matches!(prepared.claim_attempt(), Err(Int8SemanticSummaryDocumentError::AlreadyExecuted)));
    assert_eq!(prepared.input_encoding_work().unwrap(), Some(after));
}

#[test]
fn final_caps_apply_to_final_bullets_and_full_review_geometry_before_source_execution() {
    for mode in 0..3 {
        for axis in 0..4 {
            assert!(prepare(factory(mode, false), SOURCE.to_owned(), |options, review| {
                match axis { 0 => options.limits.max_statements = 1,
                    1 => options.limits.max_source_bytes = 1,
                    2 => review.chunks.max_input_bytes = SOURCE.len(),
                    _ => options.judge_budget.max_kv_bytes -= 1 }
            }).is_err());
        }
    }
}

#[test]
fn all_terminal_causes_survive_source_review_and_complete_result_binding() {
    use DecodeCancellationKind::*;
    let prepared = fixture(0, false);
    let run = complete(&prepared, false, None);
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert_eq!(prepared.preflight_metadata().verify_completed_with_control(&run, &mut Stop(cause))
            .err().unwrap().cancellation(), Some(cause));
        let first = Int8SemanticSummaryDocumentError::Source(BatchFault::cancelled(cause));
        let preserved: Result<(), _> = terminal(Err(first), &mut Stop(Shutdown));
        assert_eq!(preserved.err().unwrap().cancellation(), Some(cause));
    }
}

#[test]
fn output_budget_is_exact_and_private_native_seals_are_not_wire_data() {
    let prepared = fixture(0, false);
    let run = complete(&prepared, false, Some("entailed"));
    let bytes = serde_json::to_vec(&run).unwrap();
    assert!(result_binding(&run, bytes.len() as u64, &mut Continue).is_ok());
    assert!(matches!(result_binding(&run, bytes.len() as u64 - 1, &mut Continue),
        Err(Int8SemanticSummaryDocumentError::OutputBudget)));
    let wire = String::from_utf8(bytes).unwrap();
    for forbidden in ["request_binding", "result_binding", "initial_encoding_work"] {
        assert!(!wire.contains(forbidden));
    }
    let debug = format!("{:?}", prepared.preflight_metadata());
    assert!(!debug.contains(SOURCE)); assert!(!debug.contains("request_binding"));
}

#[test]
fn nested_summary_budget_errors_remain_resource_failures_with_original_cancellation() {
    use crate::native_engine::{constrained::JsonDecodeError, constrained_int8::Int8JsonError,
        strict_int8::StrictInt8Error};
    use crate::tasks::extract::{ExtractError, quantized::Int8ExtractError};
    for error in [MapReduceError::ChunkBudget, MapReduceError::TokenBudget, MapReduceError::TokenizerBudget] {
        assert_eq!(map_failure(Int8SourceMapError::Chunk(error), false).fault.code, BatchCode::WorkLimit);
    }
    let work = Int8SourceError::Extraction(Int8ExtractError::Native(Int8JsonError::Native(StrictInt8Error::Work)));
    assert_eq!(source_failure(work, true).fault.code, BatchCode::WorkLimit);
    let encoded = Int8SourceError::Planning(SourcePlanningError::Extraction(
        ExtractError::Contract("cumulative source encoding budget exceeded")));
    assert_eq!(source_failure(encoded, true).fault.code, BatchCode::WorkLimit);
    let mask = Int8SourceError::Extraction(Int8ExtractError::Native(Int8JsonError::Decode(
        JsonDecodeError::Mask(crate::grammar::mask::MaskOracleError::WorkBudgetExceeded { max_trie_node_visits: 1 }))));
    assert_eq!(source_failure(mask, true).fault.code, BatchCode::WorkLimit);
    assert_eq!(map_failure(Int8SourceMapError::Reduction(ExecutionError::WorkBudget), false).fault.code, BatchCode::WorkLimit);
    for error in [ExecutionError::<Int8SourceError>::ValueBudget, ExecutionError::LiveValueBudget,
        ExecutionError::TotalValueBudget, ExecutionError::ResultBudget] {
        assert_eq!(map_failure(Int8SourceMapError::Reduction(error), false).fault.code, BatchCode::OutputLineLimit);
    }
    let cancelled = Int8SourceError::Extraction(Int8ExtractError::Extraction(
        ExtractError::Decode(JsonDecodeError::Cancelled(DecodeCancellationKind::RaceLost))));
    assert_eq!(source_failure(cancelled, true).fault.cancellation, Some(DecodeCancellationKind::RaceLost));
}


/// Shared resident adapter fixture; all production constructors and exact
/// original-document seals remain in use.
pub(crate) fn population_factory(mode: usize, compact: bool)
    -> crate::batch::source::quantized::semantic::document::Int8SemanticSourceDocumentBatchPlanner {
    use crate::batch::source::quantized::semantic::document::{
        Int8SemanticSourceDocumentBatchPlanner, Int8SemanticSourceDocumentBatchLimits};
    let prepared = fixture(mode, compact);
    let encoding = prepared.encoding_work_limits().map(|v| SafeBpeWorkLimits {
        max_input_bytes: v.max_input_bytes * 2, max_output_tokens: v.max_output_tokens * 2,
        max_pair_checks: v.max_pair_checks * 2, max_pair_bytes: v.max_pair_bytes * 2 });
    Int8SemanticSourceDocumentBatchPlanner::summary(Arc::clone(&prepared.factory),
        Arc::clone(&prepared.judge), prepared.judge_identity.clone(), prepared.judge_limits,
        prepared.options.clone(), prepared.review,
        Int8SemanticSourceDocumentBatchLimits { max_model_work: maximum(), max_encoding_work: encoding }).unwrap()
}
pub(crate) fn population_completion(prepared: &PreparedInt8SemanticSummaryDocument)
    -> Int8SemanticSummaryDocumentRun {
    complete(prepared, false, Some("entailed"))
}
