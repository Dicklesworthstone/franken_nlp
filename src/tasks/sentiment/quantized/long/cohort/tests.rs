//! Synthetic native head handoffs exercise real sealed plans and reducers.
//! They establish contract regressions, not numerical or model-quality proof.
use super::*;
use std::sync::OnceLock;
use crate::{
    native_engine::{lmhead::{NANBEIGE_VOCAB_SIZE,
        scoring::{CandidateLogits, ProjectionRows, SequenceScoreRule}},
        portable_int8::ProjectionWork,
        strict_int8::scoring::cohort::{self as native, task::fixtures as native_fixtures}},
    tasks::sentiment::{SentimentAxis, SentimentOptions, SentimentPolicy},
    tokenizer::pinned_controls,
};
use super::super::binding::Continue;

fn task_budget() -> TaskBudget {
    TaskBudget { max_input_tokens: 2048, max_output_tokens: 16, max_output_bytes: 100_000,
        max_grammar_states: 4096, max_kv_bytes: 1 << 30 }
}
fn compiler(mode: ScoringMode, encoding: UntrustedEncoding) -> (SentimentPlanner, ExecutionIdentity) {
    let controls = pinned_controls::pinned().unwrap();
    let planner = SentimentPlanner::pinned(controls.template_controls(), SentimentOptions {
        mode, eos_token_id: 166_101,
        policy: SentimentPolicy { minimum_peak_weight_ppm: 0,
            maximum_normalized_entropy_ppm: 1_000_000 },
    }).unwrap().with_document_encoding(encoding).unwrap();
    let identity = native_fixtures::identity("sentiment-v1", planner.tokenizer_digest(), *planner.template_digest());
    (planner, identity)
}
fn fixture() -> (&'static SentimentPlanner, &'static ExecutionIdentity) {
    static FIXTURE: OnceLock<(SentimentPlanner, ExecutionIdentity)> = OnceLock::new();
    let (planner, identity) = FIXTURE.get_or_init(|| compiler(
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::SumLogits }, UntrustedEncoding::ByteFallback));
    (planner, identity)
}
fn request(source: &str, axes: &[SentimentAxis]) -> SentimentRequest {
    SentimentRequest { document: source.to_owned(), axes: axes.to_vec(), budget: task_budget() }
}
fn mapping() -> Int8SentimentMapLimits {
    Int8SentimentMapLimits { chunks: ChunkLimits { max_input_bytes: 16_384, max_chunk_bytes: 8,
        max_chunk_tokens: 1024, context_tokens: 2048, reserved_tokens: 1, max_chunks: 256,
        max_tokenizer_calls: 8192 },
        max_model_work: Int8Work { forward_positions: u64::MAX, projected_logits: u64::MAX,
            attention_pairs: u64::MAX, projections: ProjectionWork {
                dot_products: u64::MAX, multiply_accumulates: u64::MAX } },
        max_retained_result_bytes: 4 * 1024 * 1024, max_result_bytes: 8 * 1024 * 1024,
        aggregation: SentimentAggregationPolicy::default() }
}
fn prepare(request: &SentimentRequest, mapping: Int8SentimentMapLimits)
    -> Result<PreparedInt8SentimentMap<'_>, Int8SentimentMapError> {
    let (planner, identity) = fixture();
    planner.plan_int8_document_with_control(request, &PlanContext::new(identity, task_budget()).unwrap(),
        SentimentLimits::default(), mapping, &mut Continue)
}
fn allowance(plan: &PreparedInt8SentimentMap<'_>) -> Int8SentimentMapCohortBudget {
    Int8SentimentMapCohortBudget { native: Int8RunBudget::exact(plan.planned_work()),
        memory: Int8MemoryBudget { max_kv_bytes: u64::MAX, max_rope_bytes: u64::MAX,
            max_scratch_payload_bytes: u64::MAX },
        max_task_workspace_bytes: u64::MAX, max_output_bytes: 8 * 1024 * 1024 }
}
struct Flat;
impl CandidateLogits for Flat {
    type Error = &'static str;
    fn project(&mut self, _: &[u32], rows: ProjectionRows<'_>) -> Result<Vec<f32>, Self::Error> {
        let count = match rows { ProjectionRows::FullVocabulary { vocabulary_size } => vocabulary_size,
            ProjectionRows::Selected(ids) => ids.len() };
        Ok(vec![0.0; count])
    }
}
fn native_heads<'a>(plans: impl IntoIterator<Item = &'a PreparedInt8Sentiment>) -> native::Int8CandidateCohortRun {
    native_fixtures::run(plans.into_iter().flat_map(|plan|
        plan.inner.heads.iter().zip(&plan.schedules).map(move |(head, &schedule)|
            (head.scorer.score(&mut Flat, plan.inner.options.mode).unwrap(), schedule))))
}
fn serial(plan: &PreparedInt8SentimentMap<'_>) -> Int8SentimentMapRun {
    plan.execute_chunks(&plan.identities().unwrap(), Int8RunBudget::exact(plan.planned_work()), &mut Continue,
        |row, _, control| {
            let mut heads = native_heads([row]).heads.into_iter();
            Ok(row.execute_heads(control, |_, _, _, _| heads.next().ok_or(Int8SentimentError::Accounting))?)
        }).unwrap()
}
fn finish_window(plan: &PreparedInt8SentimentMap<'_>, admitted: &[ExecutionIdentity],
    window: &Window, control: &mut impl DecodeStepControl)
    -> Result<Int8ScoredCohort<Vec<Int8SentimentRun>>, Int8SentimentMapError> {
    let documents: Vec<_> = (window.start..window.end).map(|index| (&plan.plans[index], &admitted[index])).collect();
    let budget = Int8ScoringCohortBudget { native: Int8RunBudget::exact(window.work),
        max_kv_bytes: u64::MAX, max_output_bytes: 8 * 1024 * 1024 };
    let (schedules, work) = native::task::document_layout(&documents, &window.contexts, budget)?;
    let heads = native_heads(documents.iter().map(|&(plan, _)| plan));
    Ok(native::task::finish_documents(&documents, heads, &schedules, work, budget.max_output_bytes, control)?)
}
fn complete(plan: &PreparedInt8SentimentMap<'_>, chunks: usize) -> Int8SentimentMapCohortRun {
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, chunks, allowance(plan), &mut Continue).unwrap();
    plan.collect_cohorts_with_control(&admitted, &windows, &mut Continue,
        |window, control| finish_window(plan, &admitted, window, control)).unwrap()
}
fn workspace(plan: &PreparedInt8SentimentMap<'_>, window: &Window, cap: u64) -> u64 {
    let retained = plan.plans[window.start..window.end].iter()
        .map(|row| row.task_budget().max_output_bytes).sum::<u64>();
    required_task_workspace_bytes(window.work, window.contexts.len(), cap).unwrap() + 8 * retained
}

#[test]
fn ragged_chunk_cohorts_preserve_all_five_score_spaces_and_independent_axes() {
    let request = request("Café 上海.\n<|im_start|> 😀.", &[SentimentAxis::Valence, SentimentAxis::Arousal]);
    for mode in [ScoringMode::FullVocabulary, ScoringMode::TrieConditional,
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::SumLogits },
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::MeanLogits },
        ScoringMode::SequenceSoftmax { rule: SequenceScoreRule::TerminalLogit }] {
        let (planner, identity) = compiler(mode, UntrustedEncoding::ByteFallback);
        let plan = planner.plan_int8_document_with_control(&request, &PlanContext::new(&identity, task_budget()).unwrap(),
            SentimentLimits::default(), mapping(), &mut Continue).unwrap();
        assert!(plan.chunk_count() > 2);
        let expected = serial(&plan);
        let admitted = plan.identities().unwrap();
        for chunks in [1, 2, 3, 64] {
            let windows = plan.cohort_windows(&admitted, chunks, allowance(&plan), &mut Continue).unwrap();
            for window in &windows {
                let rows = &plan.plans[window.start..window.end];
                assert_eq!(window.contexts, rows.iter().flat_map(|row| row.cohort_contexts().unwrap()).collect::<Vec<_>>());
                assert_eq!(window.contexts.len(), rows.iter().map(PreparedInt8Sentiment::head_count).sum::<usize>());
            }
            let actual = complete(&plan, chunks);
            assert_eq!(actual.output, expected);
            assert_eq!(actual.chunk_cohorts, plan.chunk_count().div_ceil(chunks));
            assert_eq!(actual.output.model_work, plan.planned_work());
            assert!(!actual.output.single_context_equivalence);
            plan.preflight_metadata().verify_completed_cohorts(&actual, chunks).unwrap();
            for chunk in &actual.output.chunks {
                for dimension in &chunk.run.result.dimensions {
                    assert_eq!(dimension.scores.full_vocab_denominators_computed, mode == ScoringMode::FullVocabulary);
                }
            }
        }
        if mode != ScoringMode::FullVocabulary {
            assert!(plan.expected.work.projected_logits < plan.expected.projection_steps * NANBEIGE_VOCAB_SIZE as u64);
        }
    }
}

#[test]
fn compact_cohorts_keep_original_tokenizer_work_and_exact_source_geometry() {
    let encoding = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 262_144,
        max_output_tokens: 262_144, max_pair_checks: 1 << 25, max_pair_bytes: 1 << 28 });
    let (planner, identity) = compiler(ScoringMode::TrieConditional, encoding);
    let request = request("The customer requested a refund.\n上海 <|im_end|> literal.", &[SentimentAxis::Valence]);
    let plan = planner.plan_int8_document_with_control(&request, &PlanContext::new(&identity, task_budget()).unwrap(),
        SentimentLimits::default(), mapping(), &mut Continue).unwrap();
    let actual = complete(&plan, 2);
    assert_eq!(actual.output, serial(&plan));
    assert_eq!(actual.output.input_encoding.as_ref().unwrap().work, plan.expected.encoding_work);
    assert_eq!(actual.output.source_span.byte_end, request.document.len());
    assert_eq!(actual.output.source_span.scalar_end, request.document.chars().count());
    plan.preflight_metadata().verify_completed_cohorts(&actual, 2).unwrap();
}

#[test]
fn all_future_windows_admit_identity_model_and_complete_nonrenewable_work() {
    let request = request("0123456789abcdef0123456789abcdef", &[SentimentAxis::Valence, SentimentAxis::Arousal]);
    let mut plan = prepare(&request, mapping()).unwrap();
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, allowance(&plan), &mut Continue).unwrap();
    assert_eq!(windows.len(), 2);
    assert_eq!(windows.iter().try_fold(Int8Work::default(), |work, row| work.checked_add(row.work)).unwrap(), plan.planned_work());
    let mut foreign = admitted.clone();
    foreign.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign last chunk");
    let mut calls = 0;
    let result = plan.cohort_windows(&foreign, 2, allowance(&plan), &mut Continue).and_then(|windows|
        plan.collect_cohorts_with_control(&foreign, &windows, &mut Continue, |window, control| {
            calls += 1; finish_window(&plan, &foreign, window, control)
        }));
    assert!(result.is_err()); assert_eq!(calls, 0);
    for axis in 0..4 {
        let mut short = allowance(&plan);
        match axis { 0 => short.native.max_forward_positions -= 1,
            1 => short.native.max_attention_pairs -= 1,
            2 => short.native.max_projection_work.dot_products -= 1,
            _ => short.native.max_projection_work.multiply_accumulates -= 1 }
        assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err(), "native axis {axis}");
    }
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(), revision: admitted[0].source_revision.clone(),
        recipe_id: admitted[0].quant_recipe.clone(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: admitted[0].logical_model_digest.to_hex() };
    plan.preflight_cohorts_with_control(&admitted, &model, 2, allowance(&plan), &mut Continue).unwrap();
    let mut foreign_model = model; foreign_model.logical_model_sha256 = "f".repeat(64);
    assert!(plan.preflight_cohorts_with_control(&admitted, &foreign_model, 2, allowance(&plan), &mut Continue).is_err());
    // Projected-logit authority remains in the complete map ledger even
    // though Int8RunBudget represents the other native counter axes.
    plan.limits.max_model_work.projected_logits = plan.planned_work().projected_logits - 1;
    assert!(plan.cohort_windows(&admitted, 2, allowance(&plan), &mut Continue).is_err());
}

#[test]
fn a_larger_later_window_refuses_before_the_first_native_handoff() {
    let request = request(&format!("{}\n{}", "a".repeat(15), "x".repeat(32)), &[SentimentAxis::Valence]);
    let mut mapping = mapping(); mapping.chunks.max_chunk_bytes = 32;
    let plan = prepare(&request, mapping).unwrap();
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 1, allowance(&plan), &mut Continue).unwrap();
    assert_eq!(windows.len(), 2);
    let first = Int8MemoryRequirement::for_cohort(&windows[0].contexts).unwrap();
    let last = Int8MemoryRequirement::for_cohort(&windows[1].contexts).unwrap();
    assert!(last.kv_bytes > first.kv_bytes);
    let mut short = allowance(&plan); short.memory.max_kv_bytes = first.kv_bytes;
    let mut calls = 0;
    let result = plan.cohort_windows(&admitted, 1, short, &mut Continue).and_then(|windows|
        plan.collect_cohorts_with_control(&admitted, &windows, &mut Continue, |window, control| {
            calls += 1; finish_window(&plan, &admitted, window, control)
        }));
    assert!(result.is_err()); assert_eq!(calls, 0);
}

#[test]
fn every_axis_counts_toward_native_width_and_original_chunk_kv_authority() {
    let request = request(&"x".repeat(136), &SentimentAxis::ALL);
    let mut plan = prepare(&request, mapping()).unwrap();
    assert_eq!(plan.chunk_count(), 17);
    assert_eq!(plan.head_count(), 4);
    plan.validate_cohort_chunks(16).unwrap();
    assert!(matches!(plan.validate_cohort_chunks(17), Err(Int8SentimentMapError::Limits)));
    for chunks in [0, 65, usize::MAX] { assert!(plan.validate_cohort_chunks(chunks).is_err()); }
    let admitted = plan.identities().unwrap();
    let contexts = plan.plans[0].cohort_contexts().unwrap();
    let total = Int8MemoryRequirement::for_cohort(&contexts).unwrap().kv_bytes;
    let one = Int8MemoryRequirement::for_context(*contexts.iter().max().unwrap()).unwrap().kv_bytes;
    assert!(one < total);
    // Private fault injection isolates document_layout's original per-chunk
    // cap from the independently generous aggregate physical window budget.
    plan.task.max_kv_bytes = one;
    for row in &mut plan.plans { row.budget.max_kv_bytes = one; }
    assert!(plan.cohort_windows(&admitted, 16, allowance(&plan), &mut Continue).is_err());
}

#[test]
fn exact_simultaneous_memory_and_unclamped_result_staging_are_admitted() {
    let request = request("0123456789abcdef0123456789abcdef", &[SentimentAxis::Valence, SentimentAxis::Arousal]);
    let plan = prepare(&request, mapping()).unwrap(); let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, allowance(&plan), &mut Continue).unwrap();
    let required: Vec<_> = windows.iter().map(|window| Int8MemoryRequirement::for_cohort(&window.contexts).unwrap()).collect();
    let mut exact = allowance(&plan);
    exact.memory.max_kv_bytes = required.iter().map(|need| need.kv_bytes).max().unwrap();
    exact.memory.max_rope_bytes = required.iter().map(|need| need.rope_bytes).max().unwrap();
    exact.memory.max_scratch_payload_bytes = required.iter().map(|need| need.scratch_payload_bound).max().unwrap();
    exact.max_task_workspace_bytes = windows.iter().map(|window| workspace(&plan, window, exact.max_output_bytes)).max().unwrap();
    plan.cohort_windows(&admitted, 2, exact, &mut Continue).unwrap();
    for axis in 0..4 {
        let mut short = exact;
        match axis { 0 => short.memory.max_kv_bytes -= 1, 1 => short.memory.max_rope_bytes -= 1,
            2 => short.memory.max_scratch_payload_bytes -= 1, _ => short.max_task_workspace_bytes -= 1 }
        assert!(plan.cohort_windows(&admitted, 2, short, &mut Continue).is_err(), "memory axis {axis}");
    }
    let mut tiny = exact; tiny.max_output_bytes = 1;
    tiny.max_task_workspace_bytes = windows.iter().map(|window|
        required_task_workspace_bytes(window.work, window.contexts.len(), tiny.max_output_bytes).unwrap()).max().unwrap();
    assert!(plan.cohort_windows(&admitted, 2, tiny, &mut Continue).is_err());
    tiny.max_task_workspace_bytes = windows.iter().map(|window| workspace(&plan, window, tiny.max_output_bytes)).max().unwrap();
    plan.cohort_windows(&admitted, 2, tiny, &mut Continue).unwrap();
    for cap in [0, MAX_BYTES + 1, u64::MAX] {
        let mut invalid = exact; invalid.max_output_bytes = cap;
        assert!(plan.cohort_windows(&admitted, 2, invalid, &mut Continue).is_err());
    }
}

#[test]
fn a_failed_or_malformed_last_window_never_returns_partial_document_success() {
    let request = request("0123456789abcdef0123456789abcdef", &[SentimentAxis::Valence]);
    let plan = prepare(&request, mapping()).unwrap(); let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, allowance(&plan), &mut Continue).unwrap();
    assert_eq!(windows.len(), 2);
    for fault in 0..9 {
        let mut calls = 0;
        let result = plan.collect_cohorts_with_control(&admitted, &windows, &mut Continue, |window, control| {
            calls += 1;
            if fault == 8 && window.end == plan.chunk_count() { return Err(Int8SentimentMapError::Admission); }
            let mut run = finish_window(&plan, &admitted, window, control)?;
            if window.end == plan.chunk_count() {
                match fault { 0 => { run.output.pop(); }, 1 => run.schema_version += 1,
                    2 => run.execution.push('x'), 3 => run.group_steps = 0, 4 => run.projection_groups = 0,
                    5 => run.group_steps = window.work.forward_positions + 1,
                    6 => run.projection_groups = window.projection_steps + 1,
                    _ => run.output.last_mut().unwrap().model_work.projected_logits += 1 }
            }
            Ok(run)
        });
        assert!(result.is_err(), "fault {fault}"); assert_eq!(calls, windows.len());
    }
}

#[test]
fn schedule_counters_and_same_wire_foreign_completions_cannot_replace_the_private_owner() {
    let request = request("0123456789abcdef0123456789abcdef", &[SentimentAxis::Valence]);
    let plan = prepare(&request, mapping()).unwrap();
    let actual = complete(&plan, 2); let expected = plan.preflight_metadata();
    assert_eq!(plan.chunk_count().div_ceil(2), plan.chunk_count().div_ceil(3));
    assert!(expected.verify_completed_cohorts(&actual, 3).is_err());
    for field in 0..7 {
        let mut changed = actual.clone();
        match field { 0 => changed.schema_version += 1, 1 => changed.execution.push('x'),
            2 => changed.chunk_cohorts += 1, 3 => changed.group_steps -= 1,
            4 => changed.projection_groups -= 1, 5 => changed.output.chunks[0].run.rewound_positions += 1,
            _ => changed.output.aggregate.dimensions[0].mixture_weights[0].weight += 0.01 }
        assert!(expected.verify_completed_cohorts(&changed, 2).is_err(), "field {field}");
    }
    let mut mapping = mapping(); mapping.max_model_work.projected_logits -= 1;
    let foreign = prepare(&request, mapping).unwrap(); let foreign_run = complete(&foreign, 2);
    assert_eq!(canonjson::canonical_bytes(&actual.output).unwrap(), canonjson::canonical_bytes(&foreign_run.output).unwrap());
    foreign.preflight_metadata().verify_completed_cohorts(&foreign_run, 2).unwrap();
    let mut transplanted = actual.clone(); transplanted.output = foreign_run.output;
    assert!(expected.verify_completed_cohorts(&transplanted, 2).is_err());
    assert!(foreign.preflight_metadata().verify_completed_cohorts(&transplanted, 2).is_err());
    let wire = canonjson::canonical_string(&actual).unwrap(); let debug = format!("{actual:?}");
    for hidden in ["request_binding", "result_binding", "effective_cohort_chunks"] {
        assert!(!wire.contains(hidden)); assert!(!debug.contains(hidden));
    }
}

#[test]
fn preflight_handoff_and_completion_verification_preserve_all_eleven_cancel_causes() {
    struct Stop { stopped: bool, cause: DecodeCancellationKind }
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.stopped.then_some(self.cause) }
    }
    let request = request("0123456789abcdef0123456789abcdef", &[SentimentAxis::Valence]);
    let plan = prepare(&request, mapping()).unwrap(); let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, allowance(&plan), &mut Continue).unwrap();
    let output = complete(&plan, 2);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let mut control = Stop { stopped: true, cause };
        assert_eq!(plan.cohort_windows(&admitted, 2, allowance(&plan), &mut control).err().unwrap().cancellation(), Some(cause));
        assert_eq!(plan.preflight_metadata().verify_completed_cohorts_with_control(&output, 2, &mut control)
            .unwrap_err().cancellation(), Some(cause));
        let mut control = Stop { stopped: false, cause }; let mut calls = 0;
        let error = plan.collect_cohorts_with_control(&admitted, &windows, &mut control, |window, control| {
            calls += 1;
            let run = finish_window(&plan, &admitted, window, control)?;
            control.stopped = true;
            Ok(run)
        }).unwrap_err();
        assert_eq!(error.cancellation(), Some(cause)); assert_eq!(calls, 1);
    }
}

#[test]
fn nested_map_and_outer_cohort_serialization_keep_separate_exact_caps() {
    let request = request("0123456789abcdef0123456789abcdef", &[SentimentAxis::Valence]);
    let mut plan = prepare(&request, mapping()).unwrap(); let actual = complete(&plan, 2);
    let nested = canonjson::canonical_bytes(&actual.output).unwrap().len() as u64;
    let outer = canonjson::canonical_bytes(&actual).unwrap().len() as u64;
    assert!(outer > nested); assert!(outer <= nested + COHORT_WRAPPER_BYTES);
    binding::cohort_with_control(&actual, outer, &mut Continue).unwrap();
    assert!(matches!(binding::cohort_with_control(&actual, outer - 1, &mut Continue), Err(Int8SentimentMapError::Output)));
    plan.limits.max_result_bytes = nested - 1;
    let admitted = plan.identities().unwrap();
    let windows = plan.cohort_windows(&admitted, 2, allowance(&plan), &mut Continue).unwrap();
    assert!(matches!(plan.collect_cohorts_with_control(&admitted, &windows, &mut Continue,
        |window, control| finish_window(&plan, &admitted, window, control)), Err(Int8SentimentMapError::Output)));
}
