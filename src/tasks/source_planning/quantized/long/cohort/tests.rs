//! Real pinned preparation and private scripted completion boundaries.
//! These tests define source/accounting contracts, not model or speed evidence.
use super::*;
use super::super::tests::{self as fixtures, Continue};
use std::cell::Cell;
use crate::{grammar::runtime::JsonProgram, native_engine::constrained::JsonDecodeOutput,
    tasks::{extract::ExtractionGrounding, ir::ScoreSpace}};

mod aggregate;

fn selected(rows: usize) -> constrained_int8::sparse::Int8JsonSparseLimits {
    constrained_int8::sparse::Int8JsonSparseLimits { max_rows_per_step: rows }
}
fn limits(width: usize) -> Int8SourceMapLimits {
    let mut limits = fixtures::limits();
    limits.reduction.map_batch_chunks = width;
    limits.mask_visits_per_chunk = 1_000_000_000;
    limits.max_mask_visits = limits.mask_visits_per_chunk * limits.chunks.max_chunks as u64;
    limits
}
fn prepare<'s>(planner: &SourceTaskPlanner, source: &'s str, task: &SourceMapTask, width: usize)
    -> PreparedInt8SourceMap<'s> {
    let identity = fixtures::identity(planner, task);
    planner.plan_int8_map_selected_with_control(source, task, fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        limits(width), selected(8), &mut Continue).unwrap()
}
fn ids(prepared: &PreparedInt8SourceMap<'_>) -> Vec<ExecutionIdentity> {
    prepared.execution_identities().cloned().collect()
}
fn budget(prepared: &PreparedInt8SourceMap<'_>) -> Int8SourceMapCohortBudget {
    let quote = prepared.cohort_requirements(8192).unwrap();
    Int8SourceMapCohortBudget { context_limit: 8192, native_memory: Int8MemoryBudget {
        max_kv_bytes: quote.native.kv_bytes, max_rope_bytes: quote.native.rope_bytes,
        max_scratch_payload_bytes: quote.native.scratch_payload_bound },
        max_workspace_bytes: quote.workspace_bytes, max_result_bytes: quote.max_result_bytes }
}
fn row(plan: &PreparedInt8SourceTask, task: &SourceMapTask, source: &str, eos: u32) -> Int8SourceTaskRun {
    let text = source.chars().next().unwrap().to_string();
    let (schema, json) = match task {
        SourceMapTask::Ner(options) => (options.schema_source().unwrap(),
            serde_json::json!([{"text":text,"type":"person"}]).to_string()),
        SourceMapTask::Keyphrases(options) => (options.schema_source().unwrap(),
            serde_json::json!([text]).to_string()),
        SourceMapTask::Summarize(options) => (options.schema_source().unwrap(),
            serde_json::json!([{"text":"A cited observation.","citations":[text]}]).to_string()),
    };
    let grammar = JsonProgram::compile_with_source(&schema, source, CompileLimits::default(),
        SourceRuntimeLimits::default()).unwrap();
    let work = plan.extraction.completed_work(2, 3).unwrap();
    let raw = Int8ExtractRun { schema_version: 1, execution: plan.extraction.execution_version().to_owned(),
        model_work: work, result: ExtractResult { schema_version: 2,
            task_spec_version: task.request(String::new(), fixtures::budget()).task().spec().identity(),
            score_space: ScoreSpace::NotComputed, grounding: ExtractionGrounding::SourceMembership,
            source_fields: grammar.source_fields(&json).unwrap(), output: JsonDecodeOutput {
                schema_version: 1, numerics_profile: STRICT_INT8_PROFILE.to_owned(), token_ids: vec![1, eos],
                json, forward_positions: work.forward_positions, projected_logits: work.projected_logits,
                mask_node_visit_charge: 20 } } };
    plan.finish(raw).unwrap()
}
fn scripted(prepared: &PreparedInt8SourceMap<'_>, task: &SourceMapTask, window: &Window, eos: u32)
    -> Int8SourceCohortRun {
    let mut sequences = Vec::new(); let mut work = Int8Work::default(); let mut longest = 0;
    for index in window.start..window.end {
        let value = row(&prepared.plans[index], task, prepared.chunks.chunks()[index].text(), eos);
        work = add_work(work, value.model_work).unwrap(); longest = longest.max(value.model_work.forward_positions);
        sequences.push(value);
    }
    Int8SourceCohortRun { schema_version: 1, execution: INT8_SOURCE_COHORT_EXECUTION.to_owned(),
        sequences, group_steps: longest, planned_work: window.work, model_work: work }
}
struct Serial<'a, 's> { prepared: &'a PreparedInt8SourceMap<'s>, task: &'a SourceMapTask, eos: u32 }
impl SourceDriver for Serial<'_, '_> {
    fn checkpoint(&mut self) -> Result<(), Int8SourceError> { Ok(()) }
    fn run(&mut self, plan: &PreparedInt8SourceTask, _: &ExecutionIdentity) -> Result<Int8SourceTaskRun, Int8SourceError> {
        let index = self.prepared.plans.iter().position(|candidate| std::ptr::eq(candidate, plan)).unwrap();
        Ok(row(plan, self.task, self.prepared.chunks.chunks()[index].text(), self.eos))
    }
}

#[test]
fn static_source_quote_matches_extraction_and_rejects_invalid_or_overflowed_bounds() {
    for width in [1, 2, 4, 64] {
        let bounds = Int8SourceMapCohortMemoryLimits { max_chunks: width, context_tokens: 8192,
            max_output_tokens_per_chunk: 64, max_result_bytes_per_chunk: 4096 };
        let source = bounds.requirements().unwrap();
        let extraction = Int8ExtractionMapCohortMemoryLimits { max_chunks: width, context_tokens: 8192,
            max_output_tokens_per_chunk: 64, max_result_bytes_per_chunk: 4096 }.requirements().unwrap();
        assert_eq!(source.native, extraction.native);
        assert_eq!(source.workspace_bytes, extraction.workspace_bytes);
        assert_eq!(source.max_result_bytes, width as u64 * 4096 + COHORT_ENVELOPE_BYTES + width as u64);
        assert_eq!(source.native.kv_bytes, width as u64 * 8192 * KV_BYTES_PER_TOKEN as u64);
    }
    for (width, tokens, bytes) in [(0, 1, 1), (65, 1, 1), (2, 0, 1), (2, 8193, 1), (2, 1, 0), (2, 1, u64::MAX)] {
        assert!(Int8SourceMapCohortMemoryLimits { max_chunks: width, context_tokens: 8192,
            max_output_tokens_per_chunk: tokens, max_result_bytes_per_chunk: bytes }.requirements().is_err());
    }
}

#[test]
fn selected_strategy_is_admitted_before_aggregate_work_and_bound_by_sizing() {
    let planner = fixtures::planner(); let task = SourceMapTask::Ner(NerOptions::default());
    let identity = fixtures::identity(&planner, &task); let context = PlanContext::new(&identity, fixtures::budget()).unwrap();
    let prepared = prepare(&planner, "Alice Bob Carol Dave", &task, 2);
    let mut mapping = limits(2); mapping.max_model_work = prepared.planned_work();
    let selected = planner.plan_int8_map_selected_with_control("Alice Bob Carol Dave", &task, fixtures::budget(),
        &context, SourcePlanningLimits::default(), mapping, selected(8), &mut Continue).unwrap();
    let expected = planner.preflight_int8_map_selected_with_control("Alice Bob Carol Dave", &task, fixtures::budget(),
        &context, SourcePlanningLimits::default(), mapping,
        constrained_int8::sparse::Int8JsonSparseLimits { max_rows_per_step: 8 }, &mut Continue).unwrap();
    assert_eq!(selected.preflight_metadata(), expected);
    assert!(matches!(planner.plan_int8_map_with_control("Alice Bob Carol Dave", &task, fixtures::budget(),
        &context, SourcePlanningLimits::default(), mapping, &mut Continue), Err(Int8SourceMapError::WorkLimit)));
    let dense = planner.preflight_int8_map_with_control("Alice Bob Carol Dave", &task, fixtures::budget(),
        &context, SourcePlanningLimits::default(), limits(2), &mut Continue).unwrap();
    assert_ne!(dense, expected);
    assert!(selected.plans.iter().all(|plan| plan.selected_rows().is_some()));
}

#[test]
fn all_source_tasks_keep_exact_semantics_and_original_unicode_evidence_across_ragged_windows() {
    let planner = fixtures::planner(); let source = "éééééééééééééééééé";
    for task in [SourceMapTask::Ner(NerOptions::default()), SourceMapTask::Keyphrases(KeyphraseOptions::default()),
        SourceMapTask::Summarize(SummaryOptions::default())] {
        let mut previous = None;
        for width in [1, 2, 4] {
            let prepared = prepare(&planner, source, &task, width); let admitted = ids(&prepared);
            if let Some(ids) = &previous { assert_eq!(ids, &admitted); }
            previous = Some(admitted.clone());
            let expected = prepared.preflight_metadata(); let windows = prepared.cohort_windows(8192).unwrap();
            let calls = Cell::new(0);
            let serial = prepared.execute_with_driver(&admitted, Serial { prepared: &prepared, task: &task, eos: planner.eos }).unwrap();
            let grouped = prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
                calls.set(calls.get() + 1); Ok(scripted(&prepared, &task, window, planner.eos))
            }).unwrap();
            expected.verify_completed_cohorts(&grouped).unwrap();
            assert_eq!(calls.get(), prepared.chunk_count().div_ceil(width));
            assert_eq!(crate::canonjson::canonical_bytes(&serial).unwrap(), crate::canonjson::canonical_bytes(&grouped.document).unwrap());
            assert_eq!(grouped.cohorts.chunks, prepared.chunk_count() as u64);
            for chunk in grouped.document.mapped.root().value().chunks() {
                assert!(!chunk.original_spans.is_empty());
                for field in &chunk.original_spans { for span in &field.spans {
                    assert_eq!(&source[span.byte_start..span.byte_end], "é");
                    assert_eq!(source[..span.byte_start].chars().count(), span.scalar_start);
                    assert_eq!(source[..span.byte_end].chars().count(), span.scalar_end);
                } }
            }
        }
    }
}

#[test]
fn actual_quote_prices_every_window_without_padding_or_discounting_retained_results() {
    let planner = fixtures::planner(); let task = SourceMapTask::Ner(NerOptions::default());
    let mut prepared = prepare(&planner, "ééééAlice東京 Bob Carol Dave End", &task, 4);
    prepared.limits.reduction.max_result_bytes = 1024;
    let windows = prepared.cohort_windows(8192).unwrap(); assert!(windows.len() > 1);
    let mut expected = windows[0].requirement;
    for window in &windows {
        let contexts: Vec<_> = prepared.plans[window.start..window.end].iter()
            .map(|plan| plan.planned_work().forward_positions as usize).collect();
        assert_eq!(window.contexts, contexts);
        assert_eq!(window.requirement.native, Int8MemoryRequirement::for_cohort(&contexts).unwrap());
        assert_eq!(window.requirement.max_result_bytes,
            (window.end - window.start) as u64 * fixtures::budget().max_output_bytes
                + COHORT_ENVELOPE_BYTES + (window.end - window.start) as u64);
        expected = peak(expected, window.requirement);
    }
    assert_eq!(prepared.cohort_requirements(8192).unwrap(), expected);
    let mut budget = budget(&prepared); budget.max_result_bytes = 1024;
    assert!(expected.check(budget).is_err());
    assert!(prepared.cohort_requirements(1).is_err());
    prepared.plans.last_mut().unwrap().budget.max_kv_bytes = 1;
    assert!(prepared.cohort_requirements(8192).is_err());
}

#[test]
fn model_free_preflight_checks_every_identity_and_native_or_retained_memory_axis() {
    use sha2::{Digest, Sha256};
    let planner = fixtures::planner(); let task = SourceMapTask::Ner(NerOptions::default());
    let prepared = prepare(&planner, "éééééééééééééééééé", &task, 2);
    let vocabulary = ExtractionVocabulary::pinned(&planner.controls).unwrap();
    let mut admitted = ids(&prepared); let budget = budget(&prepared);
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "int8-fixture".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: format!("{:x}", Sha256::digest(b"synthetic source-map fixture")) };
    prepared.preflight_cohorts_with_control(&admitted, &model, &vocabulary, budget, &mut Continue).unwrap();
    for axis in 0..5 {
        let mut denied = budget;
        match axis {
            0 => denied.native_memory.max_kv_bytes -= 1,
            1 => denied.native_memory.max_rope_bytes -= 1,
            2 => denied.native_memory.max_scratch_payload_bytes -= 1,
            3 => denied.max_workspace_bytes -= 1,
            _ => denied.max_result_bytes -= 1,
        }
        assert!(prepared.preflight_cohorts_with_control(&admitted, &model, &vocabulary,
            denied, &mut Continue).is_err());
    }
    let mut foreign = model.clone(); foreign.logical_model_sha256 = "0".repeat(64);
    assert!(prepared.preflight_cohorts_with_control(&admitted, &foreign, &vocabulary, budget, &mut Continue).is_err());
    admitted.last_mut().unwrap().decision_policy_digest = Sha256Digest::of_bytes(b"wrong selected-row authority");
    assert!(prepared.preflight_cohorts_with_control(&admitted, &model, &vocabulary, budget, &mut Continue).is_err());
}

#[test]
fn final_identity_and_each_group_counter_refuse_without_publishing_a_partial_map() {
    let planner = fixtures::planner(); let task = SourceMapTask::Ner(NerOptions::default());
    let prepared = prepare(&planner, "éééééééééééééééééé", &task, 2);
    let mut admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap(); let calls = Cell::new(0);
    admitted.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"tampered last chunk");
    assert!(prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
        calls.set(calls.get() + 1); Ok(scripted(&prepared, &task, window, planner.eos))
    }).is_err());
    assert_eq!(calls.get(), 0);
    let admitted = ids(&prepared);
    for axis in 0..7 {
        let result = prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
            let mut run = scripted(&prepared, &task, window, planner.eos);
            if window.start > 0 {
                match axis {
                    0 => { run.sequences.pop(); },
                    1 => run.group_steps += 1,
                    2 => run.planned_work.projected_logits += 1,
                    3 => run.model_work.projections.multiply_accumulates += 1,
                    4 => run.execution.push('x'),
                    5 => run.sequences[0].model_work.attention_pairs += 1,
                    _ => return Err(Int8SourceError::Cancelled(DecodeCancellationKind::Deadline)),
                }
            }
            Ok(run)
        });
        let error = result.err().unwrap();
        if axis == 6 { assert_eq!(error.cancellation(), Some(DecodeCancellationKind::Deadline)); }
    }
}

#[test]
fn completion_binding_authenticates_schedule_and_cancellation_after_all_native_work() {
    let planner = fixtures::planner(); let task = SourceMapTask::Ner(NerOptions::default());
    let prepared = prepare(&planner, "éééééééééééééééééé", &task, 2);
    let expected = prepared.preflight_metadata(); let admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap();
    let mut result = prepared.collect_cohorts(&admitted, &windows, &mut Continue,
        |window, _| Ok(scripted(&prepared, &task, window, planner.eos))).unwrap();
    expected.verify_completed_cohorts(&result).unwrap();
    result.cohorts.group_steps += 1;
    assert!(expected.verify_completed_cohorts(&result).is_err()); result.cohorts.group_steps -= 1;
    result.cohort_chunks += 1;
    assert!(expected.verify_completed_cohorts(&result).is_err()); result.cohort_chunks -= 1;
    let foreign = prepare(&planner, "àààààààààààààààààà", &task, 2).preflight_metadata();
    assert!(foreign.verify_completed_cohorts(&result).is_err());
    let json = serde_json::to_string(&result).unwrap();
    assert!(!json.contains("request_binding")); assert!(!json.contains("result_binding"));
    struct Cancel(bool);
    impl DecodeStepControl for Cancel {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.0.then_some(DecodeCancellationKind::PollQuota)
        }
    }
    let mut control = Cancel(false);
    let error = prepared.collect_cohorts(&admitted, &windows, &mut control, |window, control| {
        let run = scripted(&prepared, &task, window, planner.eos);
        if window.end == prepared.chunk_count() { control.0 = true; }
        Ok(run)
    }).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::PollQuota));
}

#[test]
fn terminal_checkpoint_preserves_an_earlier_native_cancellation_cause() {
    let planner = fixtures::planner(); let task = SourceMapTask::Ner(NerOptions::default());
    let prepared = prepare(&planner, "éééééééééééééééééé", &task, 2);
    let admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap();
    struct LaterDeadline(bool);
    impl DecodeStepControl for LaterDeadline {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.0.then_some(DecodeCancellationKind::Deadline)
        }
    }
    let error = prepared.collect_cohorts(&admitted, &windows, &mut LaterDeadline(false), |window, control| {
        if window.start > 0 {
            control.0 = true;
            return Err(Int8SourceError::Cancelled(DecodeCancellationKind::PollQuota));
        }
        Ok(scripted(&prepared, &task, window, planner.eos))
    }).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::PollQuota));
}

// Synthesis fixtures use the same private window collector and source
// finalizers. These scripted rows make no native execution or quality claim.
pub(in crate::tasks::source_planning::quantized::long)
fn complete_summary(prepared: &PreparedInt8SourceMap<'_>, options: SummaryOptions,
    eos: u32, empty: bool) -> Int8SourceMapCohortRun {
    let admitted = ids(prepared); let windows = prepared.cohort_windows(8192).unwrap();
    let task = SourceMapTask::Summarize(options);
    prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
        let mut run = scripted(prepared, &task, window, eos);
        if empty {
            for row in &mut run.sequences {
                let SourceTaskResult::Summarize(raw) = &mut row.result else { panic!("summary") };
                raw.bullets.clear();
            }
        }
        Ok(run)
    }).unwrap()
}
