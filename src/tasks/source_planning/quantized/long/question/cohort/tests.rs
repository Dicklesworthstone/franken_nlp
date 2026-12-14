//! Real pinned preparation plus private scripted cohort completions.
//! Definitions cover admission/accounting/citation contracts, not native model
//! correctness, answer quality, throughput, or physical thread-drain evidence.
use super::*;
use super::super::tests as fixtures;
use std::cell::Cell;
use crate::native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
    strict_int8::Int8MemoryBudget};

struct Continue;
impl DecodeStepControl for Continue { fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None } }
fn selected() -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: 8 } }
fn limits(width: usize) -> Int8SourceMapLimits {
    let mut limits = fixtures::limits();
    limits.reduction.map_batch_chunks = width;
    limits.mask_visits_per_chunk = 1_000_000_000;
    limits.max_mask_visits = limits.mask_visits_per_chunk * limits.chunks.max_chunks as u64;
    limits
}
fn prepare<'s>(planner: &SourceTaskPlanner, source: &'s str, question: &SourceQuestion, width: usize)
    -> PreparedInt8Question<'s> {
    let identity = fixtures::identity(planner);
    planner.plan_int8_question_selected_with_control(source, question, fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        limits(width), selected(), &mut Continue).unwrap()
}
fn ids(prepared: &PreparedInt8Question<'_>) -> Vec<ExecutionIdentity> {
    prepared.execution_identities().cloned().collect()
}
fn budget(prepared: &PreparedInt8Question<'_>) -> Int8SourceMapCohortBudget {
    let required = prepared.cohort_requirements(8192).unwrap();
    Int8SourceMapCohortBudget { context_limit: 8192, native_memory: Int8MemoryBudget {
        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
        max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes }
}
fn row(prepared: &PreparedInt8Question<'_>, index: usize) -> Int8SourceTaskRun {
    let logical = prepared.plan_indices.iter().position(|entry| *entry == Some(index)).unwrap();
    let plan = &prepared.plans[index];
    let mut result = fixtures::raw(&prepared.chunks.chunks()[logical]);
    let work = plan.extraction.completed_work(result.generated_token_ids.len(), 3).unwrap();
    result.forward_positions = work.forward_positions; result.projected_logits = work.projected_logits;
    Int8SourceTaskRun { schema_version: 1, execution: plan.execution_version().to_owned(),
        result: SourceTaskResult::Answer(result), model_work: work }
}
fn scripted(prepared: &PreparedInt8Question<'_>, window: &Window) -> Int8SourceCohortRun {
    let mut sequences = Vec::new(); let mut work = Int8Work::default(); let mut longest = 0;
    for index in window.start..window.end {
        let row = row(prepared, index);
        work = add_work(work, row.model_work).unwrap(); longest = longest.max(row.model_work.forward_positions);
        sequences.push(row);
    }
    Int8SourceCohortRun { schema_version: 1, execution: INT8_SOURCE_COHORT_EXECUTION.to_owned(),
        sequences, group_steps: longest, planned_work: window.work, model_work: work }
}
fn complete(prepared: &PreparedInt8Question<'_>) -> Int8QuestionCohortRun {
    let admitted = ids(prepared); let windows = prepared.cohort_windows(8192).unwrap();
    prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| Ok(scripted(prepared, window))).unwrap()
}
struct Serial<'a, 's>(&'a PreparedInt8Question<'s>);
impl SourceDriver for Serial<'_, '_> {
    fn checkpoint(&mut self) -> Result<(), Int8SourceError> { Ok(()) }
    fn run(&mut self, plan: &PreparedInt8SourceTask, _: &ExecutionIdentity) -> Result<Int8SourceTaskRun, Int8SourceError> {
        let index = self.0.plans.iter().position(|expected| std::ptr::eq(expected, plan)).unwrap();
        Ok(row(self.0, index))
    }
}

#[test]
fn selected_question_policy_precedes_aggregate_work_admission_and_matches_exact_sizing() {
    let planner = fixtures::planner(); let question = fixtures::question(); let identity = fixtures::identity(&planner);
    let context = PlanContext::new(&identity, fixtures::budget()).unwrap();
    let prepared = prepare(&planner, "éAéA                  éAéA", &question, 2);
    let mut mapping = limits(2); mapping.max_model_work = prepared.preflight_metadata().planned_work();
    let actual = planner.plan_int8_question_selected_with_control("éAéA                  éAéA", &question,
        fixtures::budget(), &context, SourcePlanningLimits::default(), mapping, selected(), &mut Continue).unwrap();
    let expected = planner.preflight_int8_question_selected_with_control("éAéA                  éAéA", &question,
        fixtures::budget(), &context, SourcePlanningLimits::default(), mapping, selected(), &mut Continue).unwrap();
    assert_eq!(expected, actual.preflight_metadata());
    assert_eq!(expected.chunk_count(), 5); assert_eq!(expected.native_chunks(), 2); assert_eq!(expected.whitespace_chunks(), 3);
    assert!(actual.plans.iter().all(|plan| plan.selected_rows()
        .is_some_and(|limits| limits.max_rows_per_step == selected().max_rows_per_step)));
    assert!(matches!(planner.plan_int8_question_with_control("éAéA                  éAéA", &question,
        fixtures::budget(), &context, SourcePlanningLimits::default(), mapping, &mut Continue), Err(Int8SourceMapError::WorkLimit)));
    assert!(planner.preflight_int8_question_selected_with_control("Alice", &question, fixtures::budget(), &context,
        SourcePlanningLimits::default(), limits(2), Int8JsonSparseLimits { max_rows_per_step: 0 }, &mut Continue).is_err());
    assert!(planner.plan_int8_question_selected_with_control("                  ", &question, fixtures::budget(), &context,
        SourcePlanningLimits::default(), limits(2), selected(), &mut Continue).is_err());
}

#[test]
fn blank_only_logical_windows_make_no_native_call_and_citations_keep_original_unicode_coordinates() {
    let planner = fixtures::planner(); let question = fixtures::question();
    let source = "éAéA                  éAéA";
    let prepared = prepare(&planner, source, &question, 2); let admitted = ids(&prepared);
    let windows = prepared.cohort_windows(8192).unwrap(); let calls = Cell::new(0);
    assert_eq!(windows.len(), 2); assert!(windows.iter().all(|window| window.contexts.len() == 1));
    let serial = prepared.execute_with_driver(&admitted, Serial(&prepared)).unwrap();
    let result = prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
        calls.set(calls.get() + 1); Ok(scripted(&prepared, window))
    }).unwrap();
    prepared.preflight_metadata().verify_completed_cohorts(&result).unwrap();
    assert_eq!(calls.get(), 2); assert_eq!(result.cohorts.chunks, 2); assert_eq!(result.cohorts.cohorts, 2);
    assert_eq!(result.document.mapped.map_batches(), 3);
    assert_eq!(result.document.whitespace_chunks, 3);
    assert_eq!(canonjson::canonical_bytes(&serial).unwrap(), canonjson::canonical_bytes(&result.document).unwrap());
    let chunks: Vec<_> = result.document.mapped.root().value().chunks().collect();
    for chunk in &chunks[1..4] {
        assert_eq!(chunk.status, QuestionChunkStatus::WhitespaceOnly);
        assert!(chunk.answer.is_none()); assert!(chunk.citations.is_empty());
        assert_eq!(chunk.model_work, Int8Work::default()); assert_eq!(chunk.mask_node_visit_charge, 0);
    }
    assert_eq!(chunks[4].citations[0].spans[0].byte_start, 24);
    assert_eq!(chunks[4].citations[0].spans[0].scalar_start, 22);
    for chunk in chunks { for citation in &chunk.citations { for span in &citation.spans {
        assert_eq!(&source[span.byte_start..span.byte_end], citation.quote);
        assert_eq!(source[..span.byte_start].chars().count(), span.scalar_start);
        assert_eq!(source[..span.byte_end].chars().count(), span.scalar_end);
    } } }
}

#[test]
fn native_windows_are_ragged_and_all_actual_contexts_fit_the_pure_static_quote() {
    use crate::tasks::source_planning::quantized::long::cohort::Int8SourceMapCohortMemoryLimits;
    let planner = fixtures::planner(); let question = fixtures::question();
    for width in [1, 2, 4] {
        let prepared = prepare(&planner, "éAéA            Alice Bob End", &question, width);
        let windows = prepared.cohort_windows(8192).unwrap();
        let mut expected = windows[0].requirement;
        for window in &windows {
            let contexts: Vec<_> = prepared.plans[window.start..window.end].iter()
                .map(|plan| plan.planned_work().forward_positions as usize).collect();
            assert_eq!(contexts, window.contexts);
            assert_eq!(window.requirement.native, Int8MemoryRequirement::for_cohort(&contexts).unwrap());
            assert_eq!(window.requirement.max_result_bytes,
                contexts.len() as u64 * fixtures::budget().max_output_bytes + COHORT_ENVELOPE_BYTES + contexts.len() as u64);
            expected = peak(expected, window.requirement);
        }
        assert_eq!(prepared.cohort_requirements(8192).unwrap(), expected);
        let ceiling = Int8SourceMapCohortMemoryLimits { max_chunks: width, context_tokens: 8192,
            max_output_tokens_per_chunk: u64::from(fixtures::budget().max_output_tokens),
            max_result_bytes_per_chunk: fixtures::budget().max_output_bytes }.requirements().unwrap();
        assert_eq!(peak(expected, ceiling), ceiling);
        assert!(prepared.cohort_requirements(1).is_err());
    }
    let mut prepared = prepare(&planner, "éAéAéAéAéAéA", &question, 2);
    prepared.plans.last_mut().unwrap().budget.max_kv_bytes = 1;
    assert!(prepared.cohort_requirements(8192).is_err());
}

#[test]
fn every_future_identity_policy_and_capacity_is_checked_before_native_execution() {
    use sha2::{Digest, Sha256};
    let planner = fixtures::planner(); let question = fixtures::question();
    let prepared = prepare(&planner, "éAéAéAéAéAéA", &question, 2);
    let vocabulary = ExtractionVocabulary::pinned(&planner.controls).unwrap();
    let mut admitted = ids(&prepared); let budget = budget(&prepared);
    let model = ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "int8-fixture".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: format!("{:x}", Sha256::digest(b"private question-map test fixture")) };
    prepared.preflight_cohorts_with_control(&admitted, &model, &vocabulary, budget, &mut Continue).unwrap();
    for axis in 0..5 {
        let mut denied = budget;
        match axis { 0 => denied.native_memory.max_kv_bytes -= 1, 1 => denied.native_memory.max_rope_bytes -= 1,
            2 => denied.native_memory.max_scratch_payload_bytes -= 1, 3 => denied.max_workspace_bytes -= 1,
            _ => denied.max_result_bytes -= 1 }
        assert!(prepared.preflight_cohorts_with_control(&admitted, &model, &vocabulary, denied, &mut Continue).is_err());
    }
    let mut foreign = model.clone(); foreign.revision.push('x');
    assert!(prepared.preflight_cohorts_with_control(&admitted, &foreign, &vocabulary, budget, &mut Continue).is_err());
    admitted.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"wrong final question");
    assert!(prepared.preflight_cohorts_with_control(&admitted, &model, &vocabulary, budget, &mut Continue).is_err());
    let windows = prepared.cohort_windows(8192).unwrap(); let calls = Cell::new(0);
    assert!(prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
        calls.set(calls.get() + 1); Ok(scripted(&prepared, window))
    }).is_err());
    assert_eq!(calls.get(), 0);
}

#[test]
fn final_native_counter_or_citation_corruption_discards_the_complete_document() {
    let planner = fixtures::planner(); let question = fixtures::question();
    let prepared = prepare(&planner, "éAéAéAéAéAéA", &question, 2);
    let admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap();
    for axis in 0..8 {
        let result = prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
            let mut run = scripted(&prepared, window);
            if window.start > 0 {
                match axis {
                    0 => { run.sequences.pop(); }, 1 => run.group_steps += 1,
                    2 => run.planned_work.projected_logits += 1,
                    3 => run.model_work.projections.multiply_accumulates += 1,
                    4 => run.execution.push('x'), 5 => run.sequences[0].model_work.attention_pairs += 1,
                    _ => { let SourceTaskResult::Answer(raw) = &mut run.sequences[0].result else { panic!("answer") };
                        if axis == 6 { raw.citations[0].spans.pop(); }
                        else { raw.citations[0].spans[0].passage_id = "question".to_owned(); } }
                }
            }
            Ok(run)
        });
        assert!(result.is_err(), "{axis}");
    }
}

#[test]
fn independent_answers_abstentions_and_verification_grants_survive_grouping_without_voting() {
    let planner = fixtures::planner(); let question = fixtures::question();
    let prepared = prepare(&planner, "éAéA      éAéAéAéA", &question, 2);
    let admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap();
    let result = prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
        let mut run = scripted(&prepared, window);
        if window.start > 0 {
            let SourceTaskResult::Answer(a) = &mut run.sequences[0].result else { panic!("answer") };
            a.answer = Some("a different answer".to_owned());
            let SourceTaskResult::Answer(a) = &mut run.sequences[1].result else { panic!("answer") };
            a.status = AnswerStatus::Abstained; a.answerable = false; a.answer = None; a.citations.clear();
        }
        Ok(run)
    }).unwrap();
    assert_eq!(result.document.outcome, QuestionOutcome::MultipleAnswerTexts);
    assert_eq!(result.document.answered_chunks, 2); assert_eq!(result.document.abstained_chunks, 1);
    assert_eq!(result.document.whitespace_chunks, 1);
    assert_eq!(result.document.calibration, AnswerCalibration::Uncalibrated);
    let mut question = fixtures::question(); question.verification.max_matches = 3;
    let prepared = prepare(&planner, "éAéA                  éAéA", &question, 2);
    let admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap();
    assert!(prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| Ok(scripted(&prepared, window))).is_err());
}

#[test]
fn completion_seal_binds_original_question_source_width_document_and_all_public_schedule_counters() {
    let planner = fixtures::planner(); let question = fixtures::question();
    let prepared = prepare(&planner, "éAéA                  éAéA", &question, 2);
    let expected = prepared.preflight_metadata();
    for axis in 0..8 {
        let mut run = complete(&prepared);
        match axis { 0 => run.cohorts.cohorts += 1, 1 => run.cohorts.chunks += 1,
            2 => run.cohorts.group_steps += 1, 3 => run.cohorts.planned_work.projected_logits += 1,
            4 => run.cohorts.model_work.forward_positions += 1, 5 => run.cohort_chunks += 1,
            6 => run.schema_version += 1, _ => run.document.verification_scan_steps = 0 }
        assert!(expected.verify_completed_cohorts(&run).is_err(), "{axis}");
    }
    let run = complete(&prepared);
    let mut other_question = fixtures::question(); other_question.question = "What is named?".to_owned();
    assert!(prepare(&planner, "éAéA                  éAéA", &other_question, 2)
        .preflight_metadata().verify_completed_cohorts(&run).is_err());
    assert!(prepare(&planner, "àAàA                  àAàA", &question, 2)
        .preflight_metadata().verify_completed_cohorts(&run).is_err());
    assert!(prepare(&planner, "éAéA                  éAéA", &question, 3)
        .preflight_metadata().verify_completed_cohorts(&run).is_err());
    let json = serde_json::to_string(&run).unwrap();
    assert!(!json.contains("request_binding")); assert!(!json.contains("result_binding"));
    assert!(!json.contains("private-question-token"));
}

#[test]
fn all_typed_native_cancellations_survive_a_later_deadline_and_final_verification() {
    struct Stop(Option<DecodeCancellationKind>);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0 }
    }
    let planner = fixtures::planner(); let question = fixtures::question();
    let prepared = prepare(&planner, "éAéA                  éAéA", &question, 2);
    let admitted = ids(&prepared); let windows = prepared.cohort_windows(8192).unwrap();
    let completed = complete(&prepared);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = prepared.collect_cohorts(&admitted, &windows, &mut Stop(None), |window, control| {
            if window.start > 0 { control.0 = Some(Deadline); return Err(Int8SourceError::Cancelled(cause)); }
            Ok(scripted(&prepared, window))
        }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
        assert_eq!(prepared.preflight_metadata().verify_completed_cohorts_with_control(&completed, &mut Stop(Some(cause)))
            .unwrap_err().cancellation(), Some(cause));
    }
    let error = prepared.collect_cohorts(&admitted, &windows, &mut Stop(None), |window, control| {
        let run = scripted(&prepared, window);
        if window.end == prepared.plans.len() { control.0 = Some(PollQuota); }
        Ok(run)
    }).err().unwrap();
    assert_eq!(error.cancellation(), Some(PollQuota));
}

// The original logical-window collector retains blank rows and excludes them
// from native accounting. Scripted completions are not native engine evidence.
pub(in crate::tasks::source_planning::quantized::long)
fn complete_synthesis(prepared: &PreparedInt8Question<'_>, abstain: bool) -> Int8QuestionCohortRun {
    let admitted = ids(prepared); let windows = prepared.cohort_windows(8192).unwrap();
    prepared.collect_cohorts(&admitted, &windows, &mut Continue, |window, _| {
        let mut run = scripted(prepared, window);
        if abstain {
            for row in &mut run.sequences {
                let SourceTaskResult::Answer(raw) = &mut row.result else { panic!("answer") };
                raw.status = AnswerStatus::Abstained; raw.answerable = false;
                raw.answer = None; raw.citations.clear();
            }
        }
        Ok(run)
    }).unwrap()
}
