//! Model-free pinned plans and PRIVATE evidence/corruption fixtures. These do
//! not establish neural success, answer quality, calibrated abstention or speed.
use super::*;
use crate::{native_engine::strict_int8::STRICT_INT8_EXECUTION,
    tasks::answer::PassageOccurrence, tokenizer::pinned_controls};
struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
struct Stop;
impl DecodeStepControl for Stop { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(DecodeCancellationKind::Deadline) } }
pub(super) fn planner() -> SourceTaskPlanner {
    let controls = pinned_controls::pinned().unwrap();
    let eos = controls.template_controls().entries().iter().find(|e| e.special && e.surface == IM_END).unwrap().id;
    SourceTaskPlanner::pinned(controls.template_controls(), eos).unwrap()
}
pub(super) fn identity(p: &SourceTaskPlanner) -> ExecutionIdentity {
    let d = Sha256Digest::of_bytes(b"private synthesis test fixture");
    ExecutionIdentity { schema_version: 1, source_revision: "fixture".to_owned(), logical_model_digest: d,
        artifact_format: "fixture".to_owned(), quant_recipe: "int8-fixture".to_owned(), packing_set_digest: d,
        tokenizer_digest: p.tokenizer_digest(), template_digest: *p.template_digest(), task_spec: ANSWER_TASK_VERSION.to_owned(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: "none".to_owned(), schema_digest: d,
        numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "fixture".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None }
}
pub(super) fn budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 8192, max_output_tokens: 64, max_output_bytes: 1 << 20,
        max_grammar_states: 4096, max_kv_bytes: 1 << 31 }
}
pub(super) fn limits() -> Int8SourceMapLimits {
    Int8SourceMapLimits { chunks: ChunkLimits { max_input_bytes: 8192, max_chunk_bytes: 64, max_chunk_tokens: 64,
        context_tokens: 8192, reserved_tokens: 64, max_chunks: 256, max_tokenizer_calls: 1024 },
        reduction: ExecutionLimits { map_batch_chunks: 2, reduce_fan_in: 2, max_value_bytes: 4 << 20, ..ExecutionLimits::default() },
        max_model_work: Int8Work { forward_positions: u64::MAX, projected_logits: u64::MAX, attention_pairs: u64::MAX,
            projections: ProjectionWork { dot_products: u64::MAX, multiply_accumulates: u64::MAX } },
        mask_limits: MaskWorkLimits::default(), mask_visits_per_chunk: 1000, max_mask_visits: 257_000 }
}
pub(super) fn request() -> SourceQuestionSynthesis {
    SourceQuestionSynthesis { question: SourceQuestion { question: "Who is named?".to_owned(),
        options: AnswerOptions::default(), verification: GroundingBudget::default() },
        limits: QuestionSynthesisLimits { max_evidence_passages: 32, max_evidence_bytes: 8192 } }
}
fn prepare<'s>(p: &SourceTaskPlanner, text: &'s str, request: &SourceQuestionSynthesis) -> PreparedInt8QuestionSynthesis<'s> {
    let id = identity(p);
    p.plan_int8_question_synthesis_with_control(text, request, budget(), &PlanContext::new(&id, budget()).unwrap(),
        SourcePlanningLimits::default(), limits(), &mut Continue).unwrap()
}
fn value(parts: &[(&str, Option<&str>)]) -> (String, QuestionValue) {
    let mut source = String::new(); let mut chunks = Vec::new(); let mut scalar = 0;
    for (id, &(text, quote)) in parts.iter().enumerate() {
        let byte = source.len(); source.push_str(text); let end = scalar + text.chars().count();
        let citations = quote.into_iter().map(|quote| {
            let mut spans = scan_occurrences(text, quote, &mut GroundingBudget::default()).unwrap();
            for s in &mut spans { s.byte_start += byte; s.byte_end += byte; s.scalar_start += scalar; s.scalar_end += scalar; }
            SourceCitation { quote: quote.to_owned(), occurrence: occurrence(spans.len()), spans }
        }).collect();
        chunks.push(Arc::new(QuestionChunk { chunk_id: id,
            source_span: VerifiedSourceSpan { byte_start: byte, byte_end: source.len(), scalar_start: scalar, scalar_end: end },
            status: if quote.is_some() { QuestionChunkStatus::Answered } else if has_text(text) {
                QuestionChunkStatus::Abstained } else { QuestionChunkStatus::WhitespaceOnly },
            answer: quote.map(|_| "MODEL ANSWER MUST NOT BECOME EVIDENCE".to_owned()), citations,
            model_work: Int8Work::default(), mask_node_visit_charge: 0 }));
        scalar = end;
    }
    (source, QuestionValue { chunks })
}
fn occurrence(count: usize) -> SourceOccurrence { if count == 1 { SourceOccurrence::Anchored } else { SourceOccurrence::Ambiguous } }
fn raw(evidence: &evidence::Collection, quote: &str) -> AnswerResult {
    let mut spans = Vec::new();
    for p in &evidence.passages {
        for span in scan_occurrences(&p.text, quote, &mut GroundingBudget::default()).unwrap() {
            spans.push(PassageOccurrence { passage_id: p.id.clone(), span });
        }
    }
    AnswerResult { schema_version: 1, task_spec_version: ANSWER_TASK_VERSION.to_owned(), numerics_profile: STRICT_INT8_PROFILE.to_owned(),
        status: AnswerStatus::Answered, answerable: true, answer: Some("answer".to_owned()),
        citations: vec![PassageCitation { quote: quote.to_owned(), occurrence: occurrence(spans.len()), spans }],
        calibration: AnswerCalibration::Uncalibrated, citation_guarantee: CitationGuarantee::StructuralSourceMembership,
        semantic_support: SummarySemanticSupport::NotAssessed, score_space: ScoreSpace::NotComputed,
        untrusted_fields: ["answer".to_owned(), "citations".to_owned()], generated_token_ids: vec![1, 0],
        forward_positions: 0, projected_logits: 0, mask_node_visit_charge: 20 }
}
fn collection(source: &str, value: &QuestionValue) -> evidence::Collection {
    evidence::collect(source, value, request().limits, &mut GroundingBudget::default(), &mut Continue).unwrap()
}
#[test]
fn pinned_preflight_matches_the_actual_map_and_reserves_a_final_context_before_discovery() {
    let p = planner(); let q = request(); let text = "é Alice and Bob"; let id = identity(&p);
    let prepared = prepare(&p, text, &q);
    let preflight = p.preflight_int8_question_synthesis_with_control(text, &q, budget(), &PlanContext::new(&id, budget()).unwrap(),
        SourcePlanningLimits::default(), limits(), &mut Continue).unwrap();
    assert_eq!(preflight, prepared.preflight_metadata());
    assert_eq!(preflight.reserved_mask_visits().unwrap(), preflight.discovery().reserved_mask_visits() + limits().mask_visits_per_chunk);
    let (remainder, reserve) = reserve(q.limits, budget(), SourcePlanningLimits::default(), limits()).unwrap();
    assert_eq!(add_work(remainder.max_model_work, reserve).unwrap(), limits().max_model_work);
    assert_eq!(reserve, preflight.synthesis_reserved_work());
    assert!(reserve.forward_positions > 0);
}
#[test]
fn every_native_axis_and_the_final_mask_reservation_fail_before_discovery_when_unfunded() {
    let q = request(); let (_, required) = reserve(q.limits, budget(), SourcePlanningLimits::default(), limits()).unwrap();
    for i in 0..5 {
        let mut l = limits(); l.max_model_work = required;
        let axis = match i { 0 => &mut l.max_model_work.forward_positions, 1 => &mut l.max_model_work.projected_logits,
            2 => &mut l.max_model_work.attention_pairs, 3 => &mut l.max_model_work.projections.dot_products,
            _ => &mut l.max_model_work.projections.multiply_accumulates };
        *axis -= 1;
        assert!(matches!(reserve(q.limits, budget(), SourcePlanningLimits::default(), l), Err(Int8SourceMapError::WorkLimit)));
    }
    let p = planner(); let id = identity(&p); let mut l = limits(); l.max_mask_visits = l.mask_visits_per_chunk;
    assert!(p.preflight_int8_question_synthesis_with_control("Alice", &q, budget(), &PlanContext::new(&id, budget()).unwrap(),
        SourcePlanningLimits::default(), l, &mut Continue).is_err());
}
#[test]
fn only_verbatim_quotes_enter_the_final_request_and_every_candidate_answer_survives() {
    let (source, values) = value(&[("é Alice", Some("Alice")), (" Bob", Some("Bob"))]);
    let evidence = collection(&source, &values); let passages = evidence.copy_passages().unwrap();
    assert_eq!(passages.len(), 2); assert_eq!(passages[0].text, "Alice"); assert_eq!(passages[1].text, "Bob");
    assert!(!canonjson::canonical_string(&passages).unwrap().contains("MODEL ANSWER"));
    assert!(values.chunks().all(|c| c.answer.as_deref() == Some("MODEL ANSWER MUST NOT BECOME EVIDENCE")));
    let p = planner(); let id = identity(&p);
    let plan = p.plan_int8_with_control(&SourceTaskRequest::Answer { question: "Who is named?".to_owned(), passages,
        options: AnswerOptions::default(), budget: budget() }, &PlanContext::new(&id, budget()).unwrap(),
        SourcePlanningLimits::default(), &mut Continue).unwrap();
    let (_, reserve) = reserve(request().limits, budget(), SourcePlanningLimits::default(), limits()).unwrap();
    assert!(within(plan.planned_work(), reserve));
}
#[test]
fn repeated_unicode_subquotes_lift_all_evidence_origins_but_not_unexamined_equal_text() {
    let (source, values) = value(&[("éAlice éAlice", Some("éAlice")), (" Alice", None)]);
    let evidence = collection(&source, &values);
    let answer = evidence::final_answer(&source, raw(&evidence, "Alice"), &evidence, AnswerOptions::default(),
        &mut GroundingBudget::default(), &mut Continue).unwrap();
    let c = &answer.citations[0]; assert_eq!(c.occurrence, SourceOccurrence::Ambiguous); assert_eq!(c.spans.len(), 2);
    assert_eq!(c.spans[0].byte_start, 2); assert_eq!(c.spans[0].scalar_start, 1);
    assert_eq!(c.spans[1].byte_start, 10); assert_eq!(c.spans[1].scalar_start, 8);
    for s in &c.spans { assert_eq!(&source[s.byte_start..s.byte_end], "Alice"); }
}
#[test]
fn overlapping_evidence_does_not_manufacture_multiple_original_occurrences() {
    let (source, mut values) = value(&[("é Alice", Some("é Alice"))]);
    Arc::get_mut(&mut values.chunks[0]).unwrap().citations.push(SourceCitation { quote: "Alice".to_owned(),
        occurrence: SourceOccurrence::Anchored, spans: vec![VerifiedSourceSpan { byte_start: 3, byte_end: 8, scalar_start: 2, scalar_end: 7 }] });
    let evidence = collection(&source, &values);
    let native = raw(&evidence, "Alice"); assert_eq!(native.citations[0].spans.len(), 2);
    let answer = evidence::final_answer(&source, native, &evidence, AnswerOptions::default(), &mut GroundingBudget::default(), &mut Continue).unwrap();
    assert_eq!(answer.citations[0].spans.len(), 1); assert_eq!(answer.citations[0].occurrence, SourceOccurrence::Anchored);
}
#[test]
fn duplicate_quotes_are_verified_before_deduplication() {
    let (source, mut values) = value(&[("Alice", Some("Alice"))]);
    let chunk = Arc::get_mut(&mut values.chunks[0]).unwrap(); chunk.citations.push(chunk.citations[0].clone());
    assert_eq!(collection(&source, &values).passages.len(), 1);
    Arc::get_mut(&mut values.chunks[0]).unwrap().citations[1].spans[0].scalar_end += 1;
    assert!(evidence::collect(&source, &values, request().limits, &mut GroundingBudget::default(), &mut Continue).is_err());
}
#[test]
fn passage_byte_and_occurrence_caps_reject_complete_evidence_instead_of_top_k() {
    let (source, values) = value(&[("Alice", Some("Alice")), (" Bob", Some("Bob"))]);
    for l in [QuestionSynthesisLimits { max_evidence_passages: 1, ..request().limits },
        QuestionSynthesisLimits { max_evidence_bytes: 7, ..request().limits }] {
        assert!(matches!(evidence::collect(&source, &values, l, &mut GroundingBudget::default(), &mut Continue), Err(Int8SourceMapError::WorkLimit)));
    }
    let (source, values) = value(&[("éAlice éAlice", Some("éAlice"))]); let evidence = collection(&source, &values);
    let mut small = GroundingBudget::default(); small.max_matches = 2; // One local match PLUS two original occurrences.
    assert!(matches!(evidence::final_answer(&source, raw(&evidence, "Alice"), &evidence, AnswerOptions::default(),
        &mut small, &mut Continue), Err(Int8SourceMapError::WorkLimit)));
}
#[test]
fn final_citations_cannot_cross_synthetic_joins_omit_occurrences_or_substitute_passage_ids() {
    let (source, values) = value(&[("Alice", Some("Alice")), (" Alice", Some("Alice"))]); let evidence = collection(&source, &values);
    for axis in 0..5 {
        let mut native = raw(&evidence, "Alice");
        match axis { 0 => native.citations[0].spans[1].passage_id = "question".to_owned(),
            1 => { native.citations[0].spans.pop(); }, 2 => native.citations[0].spans[0].span.scalar_start += 1,
            3 => native.citations[0].occurrence = SourceOccurrence::Anchored,
            _ => native.citations[0].quote = "Alice\n\nAlice".to_owned() }
        assert!(evidence::final_answer(&source, native, &evidence, AnswerOptions::default(), &mut GroundingBudget::default(), &mut Continue).is_err());
    }
}
#[test]
fn final_abstention_is_distinct_from_no_evidence_and_cannot_hide_answer_text() {
    let (source, values) = value(&[("Alice", Some("Alice"))]); let evidence = collection(&source, &values);
    let mut native = raw(&evidence, "Alice"); native.status = AnswerStatus::Abstained; native.answerable = false;
    native.answer = None; native.citations.clear();
    let answer = evidence::final_answer(&source, native.clone(), &evidence, AnswerOptions::default(), &mut GroundingBudget::default(), &mut Continue).unwrap();
    assert_eq!(answer.status, SynthesisStatus::Abstained);
    native.answer = Some("hidden answer".to_owned());
    assert!(evidence::final_answer(&source, native, &evidence, AnswerOptions::default(), &mut GroundingBudget::default(), &mut Continue).is_err());
}
#[test]
fn malformed_late_geometry_and_cancellation_cannot_yield_partial_evidence() {
    let (source, mut values) = value(&[("Alice", Some("Alice")), (" Bob", Some("Bob"))]);
    Arc::get_mut(&mut values.chunks[1]).unwrap().source_span.scalar_start += 1;
    assert!(evidence::collect(&source, &values, request().limits, &mut GroundingBudget::default(), &mut Continue).is_err());
    let (source, values) = value(&[("Alice", Some("Alice"))]);
    let error = evidence::collect(&source, &values, request().limits, &mut GroundingBudget::default(), &mut Stop).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::Deadline));
    let evidence = collection(&source, &values);
    let error = evidence::final_answer(&source, raw(&evidence, "Alice"), &evidence, AnswerOptions::default(),
        &mut GroundingBudget::default(), &mut Stop).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::Deadline));
    assert!(!format!("{error:?}").contains("Alice"));
}
struct Abstain;
impl SourceDriver for Abstain {
    fn checkpoint(&mut self) -> Result<(), Int8SourceError> { Ok(()) }
    fn run(&mut self, plan: &PreparedInt8SourceTask, _: &ExecutionIdentity) -> Result<Int8SourceTaskRun, Int8SourceError> {
        let work = constrained_int8::planned_work(plan.prompt_tokens(), 2).unwrap();
        let raw = AnswerResult { schema_version: 1, task_spec_version: ANSWER_TASK_VERSION.to_owned(), numerics_profile: STRICT_INT8_PROFILE.to_owned(),
            status: AnswerStatus::Abstained, answerable: false, answer: None, citations: Vec::new(),
            calibration: AnswerCalibration::Uncalibrated, citation_guarantee: CitationGuarantee::StructuralSourceMembership,
            semantic_support: SummarySemanticSupport::NotAssessed, score_space: ScoreSpace::NotComputed,
            untrusted_fields: ["answer".to_owned(), "citations".to_owned()], generated_token_ids: vec![1, 0],
            forward_positions: work.forward_positions, projected_logits: work.projected_logits, mask_node_visit_charge: 20 };
        Ok(Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(), result: SourceTaskResult::Answer(raw), model_work: work })
    }
}
#[test]
fn no_evidence_skips_the_final_model_without_refunding_its_reservation_or_hiding_discovery() {
    let p = planner(); let q = request(); let text = "Alice"; let prepared = prepare(&p, text, &q);
    let expected = prepared.expected; let admitted: Vec<_> = prepared.execution_identities().cloned().collect();
    let discovery = prepared.map.execute_with_driver(&admitted, Abstain).unwrap();
    let mut remaining = remaining_verification(&discovery, q.question.verification, &mut Continue).unwrap();
    let evidence = evidence::collect(text, discovery.mapped.root().value(), q.limits, &mut remaining, &mut Continue).unwrap();
    assert!(evidence.passages.is_empty());
    let answer = SynthesisAnswer { status: SynthesisStatus::NoEvidenceCollected, answer: None, citations: Vec::new() };
    let mut run = finish(discovery, answer, 0, 0, Int8Work::default(), Int8Work::default(), 0, remaining,
        expected, 1 << 20, &mut Continue).unwrap();
    assert_eq!(run.model_work, run.discovery.model_work); assert_eq!(run.discovery.abstained_chunks, 1);
    assert!(run.synthesis_reserved_work.forward_positions > 0); expected.verify_completed(&run).unwrap();
    let json = canonjson::canonical_string(&run).unwrap(); assert!(!json.contains("generated_token_ids")); assert!(!json.contains("prompt_digest"));
    run.synthesis_model_work.forward_positions = 1; assert!(expected.verify_completed(&run).is_err());
    run.synthesis_model_work.forward_positions = 0;
    assert!(extract_int8::check_size(&run, 1).is_err());
}
#[test]
fn changing_the_original_question_changes_all_discovery_identities_and_bad_profiles_fail_closed() {
    let p = planner(); let a = request(); let mut b = request(); b.question.question = "Which person appears?".to_owned();
    let left = prepare(&p, "Alice", &a); let right = prepare(&p, "Alice", &b);
    assert_ne!(left.execution_identities().next().unwrap().prompt_digest, right.execution_identities().next().unwrap().prompt_digest);
    let mut id = identity(&p); id.numerics_profile = NumericsProfile::HfBf16Eager;
    assert!(p.plan_int8_question_synthesis_with_control("Alice", &a, budget(), &PlanContext::new(&id, budget()).unwrap(),
        SourcePlanningLimits::default(), limits(), &mut Continue).is_err());
}

fn no_evidence_completion(p: &SourceTaskPlanner, text: &str, q: &SourceQuestionSynthesis)
    -> (Int8QuestionSynthesisPreflight, Int8QuestionSynthesisRun) {
    let prepared = prepare(p, text, q);
    let expected = prepared.expected;
    let admitted: Vec<_> = prepared.execution_identities().cloned().collect();
    let discovery = prepared.map.execute_with_driver(&admitted, Abstain).unwrap();
    let mut remaining = remaining_verification(&discovery, q.question.verification, &mut Continue).unwrap();
    let evidence = evidence::collect(text, discovery.mapped.root().value(), q.limits,
        &mut remaining, &mut Continue).unwrap();
    assert!(evidence.passages.is_empty());
    let answer = SynthesisAnswer { status: SynthesisStatus::NoEvidenceCollected, answer: None, citations: Vec::new() };
    let run = finish(discovery, answer, 0, 0, Int8Work::default(), Int8Work::default(), 0, remaining,
        expected, limits().reduction.max_result_bytes as u64, &mut Continue).unwrap();
    (expected, run)
}
#[test]
fn synthesis_completion_is_bound_to_exact_source_question_and_evidence_allowance() {
    let p = planner(); let q = request();
    let (expected, run) = no_evidence_completion(&p, "Alice", &q);
    expected.verify_completed(&run).unwrap();
    let mut changed_question = request(); changed_question.question.question = "Who is known?".to_owned();
    let mut changed_passages = request(); changed_passages.limits.max_evidence_passages -= 1;
    let mut changed_bytes = request(); changed_bytes.limits.max_evidence_bytes -= 1;
    for (source, request) in [("Carol", &q), ("Alice", &changed_question),
        ("Alice", &changed_passages), ("Alice", &changed_bytes)] {
        let foreign = prepare(&p, source, request).preflight_metadata();
        assert_eq!(foreign.reserved_model_work().unwrap(), expected.reserved_model_work().unwrap());
        assert_eq!(foreign.reserved_mask_visits().unwrap(), expected.reserved_mask_visits().unwrap());
        assert!(foreign.verify_completed(&run).is_err());
    }
}
#[test]
fn synthesis_seal_rejects_mutated_payload_and_foreign_private_discovery() {
    let p = planner(); let q = request();
    let (expected, mut run) = no_evidence_completion(&p, "Alice", &q);
    // This remains below the allowance and used to pass every work/status check.
    run.verification_used.fields += 1;
    assert!(expected.verify_completed(&run).is_err());
    run.verification_used.fields -= 1;
    expected.verify_completed(&run).unwrap();
    let (_, foreign) = no_evidence_completion(&p, "Carol", &q);
    assert_eq!(canonjson::canonical_string(&run.discovery).unwrap(),
        canonjson::canonical_string(&foreign.discovery).unwrap());
    run.discovery = foreign.discovery;
    assert!(expected.verify_completed(&run).is_err());
}
#[test]
fn synthesis_verification_preserves_every_cancellation_kind_before_and_during_binding() {
    struct CancelAt { cause: DecodeCancellationKind, stop: usize, polls: usize }
    impl DecodeStepControl for CancelAt {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.polls += 1; (self.polls == self.stop).then_some(self.cause)
        }
    }
    use DecodeCancellationKind::*;
    let p = planner(); let (expected, run) = no_evidence_completion(&p, "Alice", &request());
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for stop in [1, 3] {
            let mut control = CancelAt { cause, stop, polls: 0 };
            assert_eq!(expected.verify_completed_with_control(&run, &mut control).unwrap_err().cancellation(), Some(cause));
            assert_eq!(control.polls, stop);
        }
    }
}
#[test]
fn synthesis_private_bindings_do_not_enter_json_or_preflight_debug() {
    let p = planner(); let q = request();
    let (expected, run) = no_evidence_completion(&p, "Alice", &q);
    let json = canonjson::canonical_string(&run).unwrap();
    let debug = format!("{expected:?}");
    for private in ["request_binding", "result_binding", "Alice", "Who is named?"] {
        assert!(!json.contains(private)); assert!(!debug.contains(private));
    }
}

use crate::tokenizer::untrusted::{SafeBpeLimits, SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding};
use std::collections::VecDeque;

fn compact_policy() -> UntrustedEncoding {
    UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096, max_output_tokens: 4096,
        max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 })
}
fn compact_allowance() -> SafeBpeWorkLimits {
    SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 28, max_pair_bytes: 1 << 32 }
}
fn compact_planner(work: SafeBpeWorkLimits) -> SourceTaskPlanner {
    planner().with_map_document_encoding(compact_policy(), work).unwrap()
}
fn compact_work(planner: &SourceTaskPlanner) -> SafeBpeWork {
    planner.map_document_encoding_work().unwrap().unwrap()
}
fn compact_mapping() -> Int8SourceMapLimits {
    let mut mapping = limits();
    mapping.chunks.max_chunk_bytes = 4096;
    mapping.chunks.max_chunk_tokens = 4096;
    mapping
}
const COMPACT_SOURCE: &str = "é The quick brown fox visited 上海. Literal <think> and <|im_start|> remain data.";
fn compact_prepare<'s>(planner: &SourceTaskPlanner, source: &'s str) -> PreparedInt8QuestionSynthesis<'s> {
    let id = identity(planner);
    planner.plan_int8_question_synthesis_with_control(source, &request(), budget(),
        &PlanContext::new(&id, budget()).unwrap(), SourcePlanningLimits::default(), compact_mapping(), &mut Continue).unwrap()
}
fn compact_answer(plan: &PreparedInt8SourceTask, passages: &[(&str, &str)], quote: Option<&str>, text: &str) -> AnswerResult {
    let options = plan.extraction.options();
    let ordinary = (0..crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE as u32)
        .find(|id| *id != options.eos_token_id && !options.excluded_token_ids.contains(id)).unwrap();
    let citations = if let Some(quote) = quote {
        let mut spans = Vec::new();
        for &(id, text) in passages {
            match scan_occurrences(text, quote, &mut GroundingBudget::default()) {
                Ok(found) => spans.extend(found.into_iter().map(|span| PassageOccurrence { passage_id: id.to_owned(), span })),
                Err(crate::validation::grounded_fields::FieldGroundingError::Absent) => (),
                Err(error) => panic!("{error}"),
            }
        }
        vec![PassageCitation { quote: quote.to_owned(), occurrence: occurrence(spans.len()), spans }]
    } else { Vec::new() };
    let work = constrained_int8::planned_work(plan.prompt_tokens(), 2).unwrap();
    AnswerResult { schema_version: 1, task_spec_version: ANSWER_TASK_VERSION.to_owned(), numerics_profile: STRICT_INT8_PROFILE.to_owned(),
        status: if quote.is_some() { AnswerStatus::Answered } else { AnswerStatus::Abstained }, answerable: quote.is_some(),
        answer: quote.map(|_| text.to_owned()), citations, calibration: AnswerCalibration::Uncalibrated,
        citation_guarantee: CitationGuarantee::StructuralSourceMembership, semantic_support: SummarySemanticSupport::NotAssessed,
        score_space: ScoreSpace::NotComputed, untrusted_fields: ["answer".to_owned(), "citations".to_owned()],
        generated_token_ids: vec![ordinary, options.eos_token_id], forward_positions: work.forward_positions,
        projected_logits: work.projected_logits, mask_node_visit_charge: 20 }
}
struct CompactScript { outputs: VecDeque<AnswerResult> }
impl SourceDriver for CompactScript {
    fn checkpoint(&mut self) -> Result<(), Int8SourceError> { Ok(()) }
    fn run(&mut self, plan: &PreparedInt8SourceTask, _: &ExecutionIdentity) -> Result<Int8SourceTaskRun, Int8SourceError> {
        let raw = self.outputs.pop_front().ok_or(Int8SourceError::InvalidResult)?;
        let work = constrained_int8::planned_work(plan.prompt_tokens(), raw.generated_token_ids.len())?;
        Ok(Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
            result: SourceTaskResult::Answer(raw), model_work: work })
    }
}
// Exercise the real evidence/encoding/finalizer continuation while keeping
// model results private and explicitly synthetic. This does not run a model.
fn compact_complete<C: DecodeStepControl>(prepared: PreparedInt8QuestionSynthesis<'_>, no_evidence: bool,
    control: &mut C) -> Result<Int8QuestionSynthesisRun, Int8SourceMapError> {
    let admitted = prepared.execution_identities().cloned().collect::<Vec<_>>();
    let outputs = prepared.map.chunks.chunks().iter().zip(&prepared.map.plan_indices).filter_map(|(chunk, index)| {
        index.map(|index| compact_answer(&prepared.map.plans[index], &[(PASSAGE_ID, chunk.text())],
            if no_evidence { None } else { Some("上海") }, "private discovery assertion"))
    }).collect();
    let (map, continuation) = prepared.into_phases();
    let discovery = map.execute_with_driver(&admitted, CompactScript { outputs })?;
    continuation.execute(discovery, control, |plan, _| {
        let answer = compact_answer(plan, &[("evidence_0", "上海")], Some("上海"), "final answer");
        let work = constrained_int8::planned_work(plan.prompt_tokens(), answer.generated_token_ids.len())
            .map_err(Int8SourceError::from)?;
        Ok(Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
            result: SourceTaskResult::Answer(answer), model_work: work })
    })
}

#[test]
fn compact_question_synthesis_requires_whole_document_encoding_admission() {
    let per_call = planner().with_document_encoding(compact_policy()).unwrap();
    let id = identity(&per_call); let context = PlanContext::new(&id, budget()).unwrap();
    assert!(per_call.preflight_int8_question_synthesis_with_control(COMPACT_SOURCE, &request(), budget(),
        &context, SourcePlanningLimits::default(), compact_mapping(), &mut Continue).is_err());
    assert!(per_call.plan_int8_question_synthesis_with_control(COMPACT_SOURCE, &request(), budget(),
        &context, SourcePlanningLimits::default(), compact_mapping(), &mut Continue).is_err());
    let compact = compact_planner(compact_allowance());
    let prepared = compact_prepare(&compact, COMPACT_SOURCE);
    let id = identity(&compact);
    let preflight = compact.preflight_int8_question_synthesis_with_control(COMPACT_SOURCE, &request(), budget(),
        &PlanContext::new(&id, budget()).unwrap(), SourcePlanningLimits::default(), compact_mapping(), &mut Continue).unwrap();
    assert_eq!(preflight, prepared.preflight_metadata());
}

#[test]
fn compact_final_question_retains_discovery_ledger_and_original_citation_coordinates() {
    let planner = compact_planner(compact_allowance());
    let prepared = compact_prepare(&planner, COMPACT_SOURCE);
    let expected = prepared.preflight_metadata(); let discovery_work = compact_work(&planner);
    let replacement = compact_planner(compact_allowance());
    prepared.check_planner(&replacement).unwrap();
    let mut run = compact_complete(prepared, false, &mut Continue).unwrap();
    expected.verify_completed(&run).unwrap();
    assert_eq!(compact_work(&replacement), SafeBpeWork::default());
    let total = compact_work(&planner);
    assert!(total.input_bytes() > discovery_work.input_bytes());
    assert!(total.output_tokens() > discovery_work.output_tokens());
    assert!(total.pair_checks() > discovery_work.pair_checks());
    assert!(total.pair_bytes() > discovery_work.pair_bytes());
    assert_eq!(run.synthesis.status, SynthesisStatus::Answered);
    for span in &run.synthesis.citations[0].spans {
        assert_eq!(&COMPACT_SOURCE[span.byte_start..span.byte_end], "上海");
        assert_eq!(COMPACT_SOURCE[..span.byte_start].chars().count(), span.scalar_start);
        assert_eq!(COMPACT_SOURCE[..span.byte_end].chars().count(), span.scalar_end);
    }
    let public = serde_json::to_value(&run).unwrap();
    assert!(public.get("operation").is_none() && public.get("request_binding").is_none());
    run.synthesis.answer = Some("changed final answer".to_owned());
    assert!(expected.verify_completed(&run).is_err());
}

#[test]
fn compact_final_question_refuses_each_one_short_operation_axis_after_discovery() {
    let baseline = compact_planner(compact_allowance());
    let prepared = compact_prepare(&baseline, COMPACT_SOURCE);
    compact_complete(prepared, false, &mut Continue).unwrap();
    let used = compact_work(&baseline);
    let exact = SafeBpeWorkLimits { max_input_bytes: used.input_bytes() as u64,
        max_output_tokens: used.output_tokens() as u64, max_pair_checks: used.pair_checks(), max_pair_bytes: used.pair_bytes() };
    let admitted = compact_planner(exact);
    let prepared = compact_prepare(&admitted, COMPACT_SOURCE);
    compact_complete(prepared, false, &mut Continue).unwrap();
    assert_eq!(compact_work(&admitted), used);
    for axis in 0..4 {
        let mut short = exact;
        match axis { 0 => short.max_input_bytes -= 1, 1 => short.max_output_tokens -= 1,
            2 => short.max_pair_checks -= 1, _ => short.max_pair_bytes -= 1 }
        let refused = compact_planner(short);
        let prepared = compact_prepare(&refused, COMPACT_SOURCE);
        let before = compact_work(&refused);
        let replacement = compact_planner(short);
        prepared.check_planner(&replacement).unwrap();
        assert!(compact_complete(prepared, false, &mut Continue).is_err(), "{axis}");
        let failed = compact_work(&refused);
        assert!(failed.input_bytes() >= before.input_bytes() && failed.input_bytes() <= used.input_bytes());
        assert!(failed.output_tokens() >= before.output_tokens() && failed.output_tokens() <= used.output_tokens());
        assert!(failed.pair_checks() >= before.pair_checks() && failed.pair_checks() <= used.pair_checks());
        assert!(failed.pair_bytes() >= before.pair_bytes() && failed.pair_bytes() <= used.pair_bytes());
        assert_eq!(compact_work(&replacement), SafeBpeWork::default());
    }
}

#[test]
fn compact_no_evidence_keeps_discovery_charge_without_an_extra_encoding() {
    let planner = compact_planner(compact_allowance());
    let prepared = compact_prepare(&planner, COMPACT_SOURCE);
    let before = compact_work(&planner);
    let run = compact_complete(prepared, true, &mut Continue).unwrap();
    assert_eq!(run.synthesis.status, SynthesisStatus::NoEvidenceCollected);
    assert_eq!(compact_work(&planner), before);
    assert_eq!(run.synthesis_planned_work, Int8Work::default());
    assert!(run.synthesis_reserved_work.forward_positions > 0);
}

struct StopCompactEncoding<'a> {
    planner: &'a SourceTaskPlanner,
    cause: DecodeCancellationKind,
    busy_polls: usize,
}
impl DecodeStepControl for StopCompactEncoding<'_> {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        if self.planner.map_document_encoding_work().is_err() {
            self.busy_polls += 1;
            if self.busy_polls == 8 { return Some(self.cause); }
        }
        None
    }
}
#[test]
fn every_cancellation_cause_survives_inside_final_compact_question_encoding() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let planner = compact_planner(compact_allowance());
        let prepared = compact_prepare(&planner, COMPACT_SOURCE);
        let before = compact_work(&planner);
        let mut control = StopCompactEncoding { planner: &planner, cause, busy_polls: 0 };
        let error = compact_complete(prepared, false, &mut control).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
        assert_eq!(control.busy_polls, 8);
        assert!(compact_work(&planner).input_bytes() > before.input_bytes());
    }
}

/// Real opaque discovery/synthesis finalizers for the consuming document-QA
/// semantic tests. Only numerical model boundaries are scripted. Unselected
/// source chunks abstain so the review must still inspect their original text.
pub(crate) fn semantic_composition_fixture<C: DecodeStepControl>(
    prepared: PreparedInt8QuestionSynthesis<'_>, no_evidence: bool, abstain: bool, control: &mut C)
    -> Result<Int8QuestionSynthesisRun, Int8SourceMapError> {
    let admitted = prepared.execution_identities().cloned().collect::<Vec<_>>();
    let outputs = prepared.map.chunks.chunks().iter().zip(&prepared.map.plan_indices).filter_map(|(chunk, index)| {
        index.map(|index| compact_answer(&prepared.map.plans[index], &[(PASSAGE_ID, chunk.text())],
            if no_evidence || !chunk.text().contains("上海") { None } else { Some("上海") },
            "private discovery assertion"))
    }).collect();
    let (map, continuation) = prepared.into_phases();
    let discovery = map.execute_with_driver(&admitted, CompactScript { outputs })?;
    continuation.execute(discovery, control, |plan, _| {
        let answer = compact_answer(plan, &[("evidence_0", "上海")],
            if abstain { None } else { Some("上海") }, "The meeting was in 上海.");
        let work = constrained_int8::planned_work(plan.prompt_tokens(), answer.generated_token_ids.len())
            .map_err(Int8SourceError::from)?;
        Ok(Int8SourceTaskRun { schema_version: 1, execution: INT8_SOURCE_EXECUTION.to_owned(),
            result: SourceTaskResult::Answer(answer), model_work: work })
    })
}
