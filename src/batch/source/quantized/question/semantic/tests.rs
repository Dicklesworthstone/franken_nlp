//! Pinned planning and genuine completion seals with scripted numerical
//! boundaries. These regressions do not assert neural quality or calibration.
use super::*;
use crate::{
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{portable_int8::ProjectionWork, strict_int8::STRICT_INT8_EXECUTION},
    tasks::{judge::FaithfulnessAggregationPolicy, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::quantized::long::question::synthesis::tests::semantic_composition_fixture as answer_fixture,
        judge::quantized::faithfulness_map::tests::semantic_composition_fixture as review_fixture},
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls, untrusted::SafeBpeLimits},
};
pub(crate) const SOURCE: &str =
    "上海 meeting.\r\nIt was later cancelled. Café βob 😀 <think> stays literal.";
pub(crate) const QUESTION: &str = "Where was the meeting? PRIVATE_QUESTION";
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
    let digest = Sha256Digest::of_bytes(b"private-semantic-question-document-planning-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(),
        logical_model_digest: digest, artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(),
        packing_set_digest: digest, tokenizer_digest: planner.tokenizer_digest(), template_digest: *planner.template_digest(),
        task_spec: ANSWER_TASK_VERSION.to_owned(), taskir_digest: digest, prompt_digest: digest,
        grammar_compiler_version: "uncompiled".to_owned(), schema_digest: digest,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "uncompiled".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: digest, decision_policy_digest: digest,
        backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(), host_class: None, compiler_identity: None }
}
fn configuration(hierarchical: bool) -> Int8QuestionDocumentBatchConfig {
    let verification = GroundingBudget { max_fields: 4096, max_matches: 16384, max_scan_steps: 67_108_864 };
    let mut planning = SourcePlanningLimits::default();
    planning.source.verification = verification; planning.max_passages = 64;
    Int8QuestionDocumentBatchConfig {
        options: AnswerOptions::default(),
        budget: TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
            max_grammar_states: 4096, max_kv_bytes: Int8MemoryRequirement::for_context(8192).unwrap().kv_bytes },
        planning, mapping: Int8SourceMapLimits {
            chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 16, max_chunk_tokens: 8192,
                context_tokens: 8192, reserved_tokens: 64, max_chunks: 64, max_tokenizer_calls: 4096 },
            reduction: ExecutionLimits { map_batch_chunks: 2, reduce_fan_in: 2,
                max_value_bytes: 4 << 20, max_result_bytes: 8 << 20, ..ExecutionLimits::default() },
            max_model_work: maximum(), mask_limits: MaskWorkLimits::default(),
            mask_visits_per_chunk: 1000, max_mask_visits: 128_000,
        },
        verification, synthesis: Some(QuestionSynthesisLimits { max_evidence_passages: 64, max_evidence_bytes: 4096 }),
        hierarchy: hierarchical.then_some(QuestionHierarchyLimits {
            max_levels: 4, max_passes: 3, ..QuestionHierarchyLimits::default() }),
        max_question_bytes: 1024, max_model_work: maximum(), max_mask_visits: 128_000, max_verification: verification,
    }
}
fn options(config: Int8QuestionDocumentBatchConfig) -> Int8SourceSemanticOptions {
    Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 600_000, minimum_margin_milli: 100,
            evidence_window_bytes: 16, max_evidence_windows: 8, max_evidence_spans: 8 },
        judge_budget: config.budget,
        limits: SourceSemanticLimits { max_statements: 1, max_source_bytes: 4096, max_claim_bytes: 4096,
            max_total_claim_bytes: 4096, max_total_prompt_tokens: 1_000_000,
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
fn factory(hierarchical: bool, compact: bool) -> Arc<Int8QuestionDocumentBatchPlanner> {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let planner = Arc::new(SourceTaskPlanner::pinned(controls.template_controls(), eos).unwrap());
    let identity = identity(&planner);
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: identity.source_revision.clone(), recipe_id: identity.quant_recipe.clone(),
        source_root_sha256: Sha256Digest::of_bytes(b"fixture-source").to_hex(),
        logical_model_sha256: identity.logical_model_digest.to_hex() };
    let factory = Int8QuestionDocumentBatchPlanner::for_model(&model, planner, identity, configuration(hierarchical)).unwrap();
    Arc::new(if compact { factory.with_map_document_encoding(compact_policy(), total_encoding()).unwrap() } else { factory })
}
fn prepare(factory: Arc<Int8QuestionDocumentBatchPlanner>, source: String, question: String,
    mut alter: impl FnMut(&mut Int8SourceSemanticOptions, &mut Int8FaithfulnessMapLimits))
    -> Result<PreparedInt8SemanticQuestionDocument, Int8SemanticQuestionDocumentError> {
    let controls = pinned_controls::pinned().unwrap();
    let eos = EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap();
    let judge = Arc::new(JudgePlanner::pinned(controls.template_controls(), eos).unwrap()
        .with_document_encoding(factory.document_encoding().clone()).unwrap());
    let mut identity = factory.execution_identity().clone();
    identity.task_spec = "judge-v1".to_owned(); identity.template_digest = *judge.template_digest();
    let mut options = options(*factory.config()); let mut review = review_limits();
    alter(&mut options, &mut review);
    PreparedInt8SemanticQuestionDocument::new(factory, source, question, judge, identity, JudgeLimits::default(),
        options, review, &mut Continue)
}
pub(crate) fn fixture(hierarchical: bool, compact: bool) -> PreparedInt8SemanticQuestionDocument {
    fixture_with_input(hierarchical, compact, SOURCE.to_owned(), QUESTION.to_owned())
}
/// Retain real pinned compiler owners and the actual supplied String capacity.
pub(crate) fn fixture_with_input(hierarchical: bool, compact: bool, source: String, question: String)
    -> PreparedInt8SemanticQuestionDocument {
    prepare(factory(hierarchical, compact), source, question, |_, _| {}).unwrap()
}
fn answer(prepared: &PreparedInt8SemanticQuestionDocument, no_evidence: bool, abstain: bool) -> Int8QuestionDocumentRun {
    let plan = prepared.factory.plan(&prepared.source.source, &prepared.source.question,
        &prepared.source.operation, &mut Continue, true).unwrap();
    prepared.factory.compare(&plan, &prepared.source, &mut Continue).unwrap();
    let NativePlan::Synthesized(plan) = plan else { panic!("flat synthesis fixture only") };
    Int8QuestionDocumentRun::Synthesized(answer_fixture(plan, no_evidence, abstain, &mut Continue).unwrap())
}
fn complete(prepared: &PreparedInt8SemanticQuestionDocument, no_evidence: bool, abstain: bool,
    favorite: Option<&str>) -> Int8SemanticQuestionDocumentRun {
    let answer = answer(prepared, no_evidence, abstain);
    let claim = prepare_claim(&answer, &prepared.expected, &mut Continue).unwrap();
    let request = prepared.review_request(claim.as_deref(), &mut Continue).unwrap();
    let review = prepared.prepare_review(request.as_ref(), &mut Continue).unwrap();
    let output = review.as_ref().map(|plan| review_fixture(plan, favorite, &mut Continue).unwrap());
    prepared.finish(answer, claim, review.as_ref(), output, &mut Continue).unwrap()
}
fn axis(work: &mut Int8Work, index: usize) -> &mut u64 {
    match index { 0 => &mut work.forward_positions, 1 => &mut work.projected_logits,
        2 => &mut work.attention_pairs, 3 => &mut work.projections.dot_products,
        _ => &mut work.projections.multiply_accumulates }
}

#[test]
fn flat_and_hierarchical_planning_keep_original_question_source_and_continuation_authority() {
    fn send_sync<T: Send + Sync + 'static>() {}
    send_sync::<PreparedInt8SemanticQuestionDocument>();
    for hierarchical in [false, true] { for compact in [false, true] {
        let prepared = fixture(hierarchical, compact);
        assert_eq!(prepared.source.source, SOURCE);
        assert_eq!(prepared.source.question, QUESTION);
        assert_eq!(prepared.expected.question.as_ref(), QUESTION);
        assert_eq!(prepared.source_bytes(), SOURCE.len());
        assert_eq!(prepared.question_bytes(), QUESTION.len());
        assert_eq!(prepared.execution_identities().len(), prepared.preflight_metadata().native_chunks());
        assert!(prepared.execution_identities().len() > 1);
        assert_eq!(prepared.preflight_metadata().source_span().byte_end, SOURCE.len());
        assert_eq!(prepared.preflight_metadata().source_span().scalar_end, SOURCE.chars().count());
        check_source_authority(prepared.generation_config(), prepared.source.expected).unwrap();
        let plan = prepared.factory.plan(SOURCE, QUESTION, &prepared.source.operation, &mut Continue, true).unwrap();
        prepared.factory.compare(&plan, &prepared.source, &mut Continue).unwrap();
        assert_eq!(plan.expected().unwrap(), prepared.source.expected);
        assert_eq!(prepared.input_encoding_work().unwrap().is_some(), compact);
        assert_eq!(prepared.generation_config().continuation_passes(), if hierarchical { 3 } else { 1 });
    } }
}

#[test]
fn final_answer_reviews_all_original_chunks_including_unselected_counterevidence() {
    for favorite in [Some("entailed"), Some("contradicted"), Some("unsupported"), None] {
        let prepared = fixture(false, false);
        let answer = answer(&prepared, false, false);
        let unchanged = crate::canonjson::canonical_bytes(&answer).unwrap();
        let claim = prepare_claim(&answer, &prepared.expected, &mut Continue).unwrap();
        let request = prepared.review_request(claim.as_deref(), &mut Continue).unwrap();
        let JudgeRequest::Faithfulness { source, claim: actual, .. } = request.as_ref().unwrap() else { panic!("review") };
        assert_eq!(source, SOURCE);
        assert!(source.contains("cancelled"));
        assert!(!source.contains("PRIVATE_QUESTION"));
        assert!(actual.contains(QUESTION));
        assert_eq!(actual, claim.as_ref().unwrap());
        let review = prepared.prepare_review(request.as_ref(), &mut Continue).unwrap().unwrap();
        assert_eq!(review.preflight_metadata().source_span(), prepared.expected.source_span());
        assert!(review.preflight_metadata().chunk_count() > 1);
        let output = review_fixture(&review, favorite, &mut Continue).unwrap();
        let expected_status = shared::review_status(&output);
        let run = prepared.finish(answer, claim, Some(&review), Some(output), &mut Continue).unwrap();
        assert_eq!(crate::canonjson::canonical_bytes(&run.answer).unwrap(), unchanged);
        assert_eq!(run.semantic.attempted_statements, 1);
        assert_eq!(run.semantic.statements[0].status, expected_status);
        assert_eq!(run.semantic.evidence_scope, SEMANTIC_QUESTION_DOCUMENT_SCOPE);
        assert!(!run.semantic.single_context_equivalence);
        assert_eq!(run.semantic.statements[0].review.as_ref().unwrap().source_span.byte_end, SOURCE.len());
        prepared.preflight_metadata().verify_completed_with_control(&run, &mut Continue).unwrap();
    }
}

#[test]
fn abstention_and_missing_evidence_skip_review_without_refunding_generation() {
    for (no_evidence, abstain) in [(true, false), (false, true)] {
        let prepared = fixture(false, false);
        let run = complete(&prepared, no_evidence, abstain, None);
        assert_eq!(run.semantic.attempted_statements, 0);
        assert_eq!(run.semantic.not_checked_statements, 1);
        assert_eq!(run.semantic.statements.len(), 1);
        let statement = &run.semantic.statements[0];
        assert_eq!(statement.target, SourceSemanticTarget::Answer);
        assert_eq!(statement.status, SourceSemanticStatus::NotChecked);
        assert_eq!(statement.not_checked, Some(SourceSemanticNoCheck::AnswerAbstained));
        assert!(statement.claim.is_none() && statement.review.is_none());
        assert_eq!(run.semantic_model_work, Int8Work::default());
        assert_eq!(run.source_reserved_work, run.reserved_model_work);
        assert_ne!(answer_work(&run.answer), Int8Work::default());
    }
}

#[test]
fn canonical_question_answer_claim_counts_escaped_bytes_and_keeps_question_out_of_evidence() {
    let question = "Where \"exactly\"?\nPRIVATE\t上海";
    let answer = "Café\r\n\u{0001}\\quoted";
    let body = serde_json::json!({ "question": question, "answer": answer });
    let canonical = format!("The proposed answer to this question is supported by the source: {}",
        crate::canonjson::canonical_string(&body).unwrap());
    assert_eq!(answer_claim(question, answer, canonical.len(), &mut Continue).unwrap(), canonical);
    assert!(matches!(answer_claim(question, answer, canonical.len() - 1, &mut Continue),
        Err(Int8SemanticQuestionDocumentError::ClaimBudget)));
    assert!(matches!(answer_claim(question, answer, 1, &mut Continue),
        Err(Int8SemanticQuestionDocumentError::ClaimBudget)));
    assert_eq!(answer_claim(question, answer, canonical.len(), &mut Stop(DecodeCancellationKind::RaceLost))
        .unwrap_err().cancellation(), Some(DecodeCancellationKind::RaceLost));
}

#[test]
fn all_five_native_axes_charge_full_source_reservation_and_original_source_authority() {
    let prepared = fixture(false, false);
    let run = complete(&prepared, false, false, Some("entailed"));
    let reserved = shared::add(prepared.source_reserved_work(), run.semantic_model_work).unwrap();
    assert_eq!(reserved, run.reserved_model_work);
    assert!(run.source_reserved_work.forward_positions > answer_work(&run.answer).forward_positions);
    for index in 0..5 {
        let mut short = reserved; *axis(&mut short, index) -= 1;
        assert!(shared::reserve_combined(prepared.source_reserved_work(), run.semantic_model_work, short).is_err());
        let mut config = *prepared.generation_config();
        let mut required = prepared.source_reserved_work();
        *axis(&mut config.max_model_work, index) = *axis(&mut required, index) - 1;
        assert!(check_source_authority(&config, prepared.source.expected).is_err());
    }
    let mut config = *prepared.generation_config(); config.max_mask_visits = prepared.reserved_mask_visits() - 1;
    assert!(check_source_authority(&config, prepared.source.expected).is_err());
    for index in 0..3 {
        let mut config = *prepared.generation_config();
        match index { 0 => config.max_verification.max_fields = config.verification.max_fields - 1,
            1 => config.max_verification.max_matches = config.verification.max_matches - 1,
            _ => config.max_verification.max_scan_steps = config.verification.max_scan_steps - 1 }
        assert!(check_source_authority(&config, prepared.source.expected).is_err());
    }
}

#[test]
fn compact_reconstruction_synthesis_and_review_share_actual_nonrenewable_work() {
    let prepared = fixture(false, true);
    let initial = prepared.input_encoding_work().unwrap().unwrap();
    let run = complete(&prepared, false, false, Some("entailed"));
    let encoding = run.input_encoding.as_ref().unwrap();
    assert!(encoding.generation_work.input_bytes() > initial.input_bytes());
    assert!(encoding.review_work.input_bytes() > 0);
    assert_eq!(encoding.work, encoding.generation_work.checked_add(encoding.review_work).unwrap());
    assert_eq!(Some(encoding.work), prepared.input_encoding_work().unwrap());
    assert_eq!(run.semantic.statements[0].review.as_ref().unwrap().input_encoding.as_ref().unwrap().work,
        encoding.review_work);
    prepared.preflight_metadata().verify_completed_with_control(&run, &mut Continue).unwrap();
    for index in 0..4 {
        let mut limits = encoding.limits;
        match index { 0 => limits.max_input_bytes = encoding.work.input_bytes() as u64 - 1,
            1 => limits.max_output_tokens = encoding.work.output_tokens() as u64 - 1,
            2 => limits.max_pair_checks = encoding.work.pair_checks() - 1,
            _ => limits.max_pair_bytes = encoding.work.pair_bytes() - 1 }
        assert!(shared::check_encoding_work(&encoding.policy, Some(limits), encoding.work).is_err());
    }
}

#[test]
fn cancelled_review_keeps_actual_encoding_debit_and_single_attempt_owner() {
    struct CancelAfter { polls: usize, after: usize }
    impl DecodeStepControl for CancelAfter {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.polls += 1; (self.polls == self.after).then_some(DecodeCancellationKind::PollQuota)
        }
    }
    let probe = fixture(false, true);
    let claim = answer_claim(QUESTION, "The meeting was in 上海.", 4096, &mut Continue).unwrap();
    let request = probe.review_request(Some(&claim), &mut Continue).unwrap();
    let mut counter = CancelAfter { polls: 0, after: usize::MAX };
    probe.prepare_review(request.as_ref(), &mut counter).unwrap();
    assert!(counter.polls > 10);
    let prepared = fixture(false, true);
    prepared.claim_attempt().unwrap();
    let before = prepared.input_encoding_work().unwrap().unwrap();
    let mut stopped = CancelAfter { polls: 0, after: counter.polls - 1 };
    let error = prepared.prepare_review(request.as_ref(), &mut stopped).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::PollQuota));
    let after = prepared.input_encoding_work().unwrap().unwrap();
    assert!(after.input_bytes() > before.input_bytes());
    assert!(matches!(prepared.claim_attempt(), Err(Int8SemanticQuestionDocumentError::AlreadyExecuted)));
    assert_eq!(prepared.input_encoding_work().unwrap(), Some(after));
}

#[test]
fn source_question_policy_claim_review_and_answer_mutations_are_rejected() {
    let prepared = fixture(false, false);
    let mut run = complete(&prepared, false, false, Some("entailed"));
    let changed_source = fixture_with_input(false, false, SOURCE.replace("later", "never"), QUESTION.to_owned());
    assert_eq!(changed_source.preflight_metadata().source_span(), prepared.preflight_metadata().source_span());
    assert!(changed_source.preflight_metadata().verify_completed_with_control(&run, &mut Continue).is_err());
    let changed_question = fixture_with_input(false, false, SOURCE.to_owned(), QUESTION.replace("Where", "Which"));
    assert!(changed_question.preflight_metadata().verify_completed_with_control(&run, &mut Continue).is_err());
    let changed_policy = prepare(factory(false, false), SOURCE.to_owned(), QUESTION.to_owned(), |options, _| {
        options.judge_policy.minimum_margin_milli += 1;
    }).unwrap();
    assert!(changed_policy.preflight_metadata().verify_completed_with_control(&run, &mut Continue).is_err());
    let expected = prepared.preflight_metadata();
    run.semantic.statements[0].claim.as_mut().unwrap().push('!');
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
    run.semantic.statements[0].claim.as_mut().unwrap().pop();
    expected.verify_completed_with_control(&run, &mut Continue).unwrap();
    run.semantic.statements[0].review.as_mut().unwrap().source_span.byte_end -= 1;
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
    run.semantic.statements[0].review.as_mut().unwrap().source_span.byte_end += 1;
    expected.verify_completed_with_control(&run, &mut Continue).unwrap();
    let Int8QuestionDocumentRun::Synthesized(answer) = &mut run.answer else { panic!("flat synthesis") };
    answer.synthesis.answer.as_mut().unwrap().push('!');
    assert!(expected.verify_completed_with_control(&run, &mut Continue).is_err());
}

#[test]
fn failed_final_review_cannot_publish_a_partial_answer() {
    for malformed in [false, true] {
        let prepared = fixture(false, false);
        let answer = answer(&prepared, false, false);
        let claim = prepare_claim(&answer, &prepared.expected, &mut Continue).unwrap();
        let request = prepared.review_request(claim.as_deref(), &mut Continue).unwrap();
        let review = prepared.prepare_review(request.as_ref(), &mut Continue).unwrap().unwrap();
        let output = if malformed {
            let mut output = review_fixture(&review, Some("entailed"), &mut Continue).unwrap();
            output.source_span.byte_end -= 1; Some(output)
        } else { None };
        assert!(prepared.finish(answer, claim, Some(&review), output, &mut Continue).is_err());
    }
}

#[test]
fn independent_qa_and_impossible_review_declarations_refuse_before_generation() {
    let independent = fixture(false, false);
    let mut config = *independent.generation_config(); config.synthesis = None;
    let factory = Int8QuestionDocumentBatchPlanner::configured(Arc::clone(&independent.factory.planner),
        independent.factory.execution_identity().clone(), config).unwrap();
    assert!(prepare(Arc::new(factory), SOURCE.to_owned(), QUESTION.to_owned(), |_, _| {}).is_err());
    for hierarchical in [false, true] {
        for index in 0..7 {
            assert!(prepare(self::factory(hierarchical, false), SOURCE.to_owned(), QUESTION.to_owned(), |options, review| {
                match index { 0 => options.limits.max_statements = 0,
                    1 => options.limits.max_source_bytes = 1,
                    2 => options.limits.max_claim_bytes = 1023,
                    3 => options.limits.max_total_claim_bytes = 1023,
                    4 => review.chunks.max_input_bytes = SOURCE.len(),
                    5 => options.judge_budget.max_kv_bytes -= 1,
                    _ => review.chunks.context_tokens -= 1 }
            }).is_err());
        }
    }
    assert!(prepare(self::factory(false, false), String::new(), QUESTION.to_owned(), |_, _| {}).is_err());
    assert!(prepare(self::factory(false, false), SOURCE.to_owned(), " \r\n\t".to_owned(), |_, _| {}).is_err());
}

#[test]
fn every_terminal_cause_survives_result_verification_and_error_precedence() {
    use DecodeCancellationKind::*;
    let prepared = fixture(false, false);
    let run = complete(&prepared, false, false, None);
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert_eq!(prepared.preflight_metadata().verify_completed_with_control(&run, &mut Stop(cause))
            .err().unwrap().cancellation(), Some(cause));
        let first = Int8SemanticQuestionDocumentError::Source(BatchFault::cancelled(cause));
        let preserved: Result<(), _> = terminal(Err(first), &mut Stop(Shutdown));
        assert_eq!(preserved.err().unwrap().cancellation(), Some(cause));
    }
}

#[test]
fn exact_output_bound_and_private_completion_fields_are_preserved() {
    let prepared = fixture(false, false);
    let run = complete(&prepared, false, false, Some("entailed"));
    let bytes = serde_json::to_vec(&run).unwrap();
    assert!(result_binding(&run, bytes.len() as u64, &mut Continue).is_ok());
    assert!(matches!(result_binding(&run, bytes.len() as u64 - 1, &mut Continue),
        Err(Int8SemanticQuestionDocumentError::OutputBudget)));
    let wire = String::from_utf8(bytes).unwrap();
    for forbidden in ["request_binding", "result_binding", "initial_encoding_work"] {
        assert!(!wire.contains(forbidden));
    }
    let debug = format!("{:?}", prepared.preflight_metadata());
    assert!(!debug.contains(SOURCE) && !debug.contains(QUESTION) && !debug.contains("request_binding"));
}

/// Shared resident adapter fixture using the original private question/source
/// owner and genuine synthesis/review completion seals.
pub(crate) fn population_factory(hierarchical: bool, compact: bool)
    -> crate::batch::source::quantized::semantic::document::Int8SemanticSourceDocumentBatchPlanner {
    use crate::batch::source::quantized::semantic::document::{
        Int8SemanticSourceDocumentBatchPlanner, Int8SemanticSourceDocumentBatchLimits};
    let prepared = fixture(hierarchical, compact);
    let encoding = prepared.encoding_work_limits().map(|v| SafeBpeWorkLimits {
        max_input_bytes: v.max_input_bytes * 2, max_output_tokens: v.max_output_tokens * 2,
        max_pair_checks: v.max_pair_checks * 2, max_pair_bytes: v.max_pair_bytes * 2 });
    Int8SemanticSourceDocumentBatchPlanner::question(Arc::clone(&prepared.factory),
        Arc::clone(&prepared.judge), prepared.judge_identity.clone(), prepared.judge_limits,
        prepared.options.clone(), prepared.review,
        Int8SemanticSourceDocumentBatchLimits { max_model_work: maximum(), max_encoding_work: encoding }).unwrap()
}
pub(crate) fn population_completion(prepared: &PreparedInt8SemanticQuestionDocument)
    -> Int8SemanticQuestionDocumentRun {
    complete(prepared, false, false, Some("entailed"))
}
