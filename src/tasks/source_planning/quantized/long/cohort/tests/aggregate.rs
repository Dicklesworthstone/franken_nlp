//! Actual cohort driver plus original complete-candidate reducers. The native
//! boundary is private/scripted; these definitions do not claim model parity.
use super::*;
use crate::tasks::source_planning::quantized::long::{
    keyphrase_reduction::{self as keyphrases, Int8KeyphraseLimits, Int8CorpusKeyphraseCohortRun,
        Int8CorpusKeyphraseError},
    summary::{self, Int8SummaryLimits, Int8CorpusSummaryCohortRun, Int8CorpusSummaryError},
};

const SOURCE: &str = "AéAéBéBéCéCéDéDéEéEé";

fn prepare_aggregate<'s>(planner: &SourceTaskPlanner, source: &'s str, task: &SourceMapTask, width: usize)
    -> PreparedInt8SourceMap<'s> {
    let identity = fixtures::identity(planner, task);
    let mut mapping = limits(width);
    mapping.chunks.max_chunk_bytes = 6;
    mapping.chunks.max_chunk_tokens = 6;
    planner.plan_int8_map_selected_with_control(source, task, fixtures::budget(),
        &PlanContext::new(&identity, fixtures::budget()).unwrap(), SourcePlanningLimits::default(),
        mapping, selected(8), &mut Continue).unwrap()
}

fn aggregate_row(prepared: &PreparedInt8SourceMap<'_>, task: &SourceMapTask, index: usize, eos: u32)
    -> Int8SourceTaskRun {
    let plan = &prepared.plans[index]; let source = prepared.chunks.chunks()[index].text();
    let local = source.chars().next().unwrap().to_string();
    let (schema, json) = match task {
        SourceMapTask::Summarize(options) => (options.schema_source().unwrap(), serde_json::json!([
            {"text":format!("local-{index}"), "citations":[local]},
            {"text":"shared", "citations":["é"]}
        ]).to_string()),
        SourceMapTask::Keyphrases(options) => (options.schema_source().unwrap(),
            serde_json::json!([local,"é"]).to_string()),
        _ => panic!("aggregate fixture task"),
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

fn aggregate_window(prepared: &PreparedInt8SourceMap<'_>, task: &SourceMapTask, window: &Window, eos: u32)
    -> Int8SourceCohortRun {
    let mut sequences = Vec::new(); let mut work = Int8Work::default(); let mut longest = 0;
    for index in window.start..window.end {
        let row = aggregate_row(prepared, task, index, eos);
        work = add_work(work, row.model_work).unwrap(); longest = longest.max(row.model_work.forward_positions);
        sequences.push(row);
    }
    Int8SourceCohortRun { schema_version: 1, execution: INT8_SOURCE_COHORT_EXECUTION.to_owned(),
        sequences, group_steps: longest, planned_work: window.work, model_work: work }
}

struct AggregateSerial<'a, 's> { prepared: &'a PreparedInt8SourceMap<'s>, task: &'a SourceMapTask, eos: u32 }
impl SourceDriver for AggregateSerial<'_, '_> {
    fn checkpoint(&mut self) -> Result<(), Int8SourceError> { Ok(()) }
    fn run(&mut self, plan: &PreparedInt8SourceTask, _: &ExecutionIdentity) -> Result<Int8SourceTaskRun, Int8SourceError> {
        let index = self.prepared.plans.iter().position(|candidate| std::ptr::eq(candidate, plan)).unwrap();
        Ok(aggregate_row(self.prepared, self.task, index, self.eos))
    }
}

fn summary_run<C: DecodeStepControl, F>(prepared: &PreparedInt8SourceMap<'_>,
    limits: Int8SummaryLimits, control: &mut C, run_window: F)
    -> Result<Int8CorpusSummaryCohortRun, Int8CorpusSummaryError>
    where F: FnMut(&Window, &mut C) -> Result<Int8SourceCohortRun, Int8SourceError> {
    let admitted = ids(prepared); let expected = prepared.preflight_metadata().summary_with_control(limits, control)?;
    let windows = prepared.cohort_windows(8192)?; let mut stats = Int8SourceMapCohortStats::default();
    let driver = CohortDriver { plans: &prepared.plans, windows, control: &mut *control, run_window,
        next_row: 0, next_window: 0, pending: Vec::new().into_iter(), stats: &mut stats,
        mask_cap: prepared.limits.mask_visits_per_chunk };
    let document = prepared.execute_summary_with_driver(&admitted, limits, driver)?;
    summary::finish_cohorts(document, stats, expected, control)
}

fn keyphrase_run<C: DecodeStepControl, F>(prepared: &PreparedInt8SourceMap<'_>,
    limits: Int8KeyphraseLimits, control: &mut C, run_window: F)
    -> Result<Int8CorpusKeyphraseCohortRun, Int8CorpusKeyphraseError>
    where F: FnMut(&Window, &mut C) -> Result<Int8SourceCohortRun, Int8SourceError> {
    let admitted = ids(prepared); let expected = prepared.preflight_metadata().keyphrases_with_control(limits, control)?;
    let windows = prepared.cohort_windows(8192)?; let mut stats = Int8SourceMapCohortStats::default();
    let driver = CohortDriver { plans: &prepared.plans, windows, control: &mut *control, run_window,
        next_row: 0, next_window: 0, pending: Vec::new().into_iter(), stats: &mut stats,
        mask_cap: prepared.limits.mask_visits_per_chunk };
    let document = prepared.execute_keyphrases_with_driver(&admitted, limits, driver)?;
    keyphrases::finish_cohorts(document, stats, expected, control)
}

#[test]
fn summary_cohorts_keep_every_candidate_until_final_top_k_and_preserve_exact_source_evidence() {
    let planner = fixtures::planner(); let task = SourceMapTask::Summarize(SummaryOptions::default());
    let limits = Int8SummaryLimits { max_bullets: 1, ..Int8SummaryLimits::default() };
    let mut semantic = None;
    for width in [1, 2, 4] {
        let prepared = prepare_aggregate(&planner, SOURCE, &task, width); assert_eq!(prepared.chunk_count(), 5);
        let expected = prepared.preflight_metadata().summary_with_control(limits, &mut Continue).unwrap();
        let serial = prepared.execute_summary_with_driver(&ids(&prepared), limits,
            AggregateSerial { prepared: &prepared, task: &task, eos: planner.eos }).unwrap();
        let calls = Cell::new(0);
        let run = summary_run(&prepared, limits, &mut Continue, |window, _| {
            calls.set(calls.get() + 1); Ok(aggregate_window(&prepared, &task, window, planner.eos))
        }).unwrap();
        expected.verify_completed_cohorts(&run).unwrap();
        assert_eq!(calls.get(), 5_usize.div_ceil(width)); assert_eq!(run.cohorts.chunks, 5);
        assert_eq!(canonjson::canonical_bytes(&serial).unwrap(), canonjson::canonical_bytes(&run.document).unwrap());
        let result = &run.document.summary; let bytes = canonjson::canonical_bytes(result).unwrap();
        if let Some(previous) = &semantic { assert_eq!(previous, &bytes); } else { semantic = Some(bytes); }
        assert_eq!(result.bullets.len(), 1); assert_eq!(result.omitted_bullets, 5);
        assert_eq!(result.bullets[0].text, "shared"); assert_eq!(result.bullets[0].evidence.len(), 5);
        for evidence in &result.bullets[0].evidence { for citation in &evidence.citations { for span in &citation.spans {
            assert_eq!(&SOURCE[span.byte_start..span.byte_end], citation.quote);
            assert_eq!(SOURCE[..span.byte_start].chars().count(), span.scalar_start);
        } } }
        let json = serde_json::to_string(&run).unwrap();
        assert!(!json.contains("request_binding")); assert!(!json.contains("result_binding"));
    }
}

#[test]
fn keyphrase_cohorts_keep_late_support_and_rank_only_after_the_complete_union() {
    let planner = fixtures::planner(); let task = SourceMapTask::Keyphrases(KeyphraseOptions::default());
    let limits = Int8KeyphraseLimits { max_phrases: 1, ..Int8KeyphraseLimits::default() };
    let mut semantic = None;
    for width in [1, 2, 4] {
        let prepared = prepare_aggregate(&planner, SOURCE, &task, width); assert_eq!(prepared.chunk_count(), 5);
        let expected = prepared.preflight_metadata().keyphrases_with_control(limits, &mut Continue).unwrap();
        let serial = prepared.execute_keyphrases_with_driver(&ids(&prepared), limits,
            AggregateSerial { prepared: &prepared, task: &task, eos: planner.eos }).unwrap();
        let run = keyphrase_run(&prepared, limits, &mut Continue,
            |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
        expected.verify_completed_cohorts(&run).unwrap();
        assert_eq!(run.cohorts.cohorts, 5_usize.div_ceil(width) as u64);
        assert_eq!(canonjson::canonical_bytes(&serial).unwrap(), canonjson::canonical_bytes(&run.document).unwrap());
        let result = &run.document.keyphrases; let bytes = canonjson::canonical_bytes(result).unwrap();
        if let Some(previous) = &semantic { assert_eq!(previous, &bytes); } else { semantic = Some(bytes); }
        assert_eq!(result.phrases.len(), 1); assert_eq!(result.omitted_candidates, 5);
        let phrase = &result.phrases[0]; assert_eq!(phrase.text, "é"); assert_eq!(phrase.evidence.len(), 5);
        for evidence in &phrase.evidence { assert_eq!(evidence.local_rank, 2); for span in &evidence.spans {
            assert_eq!(&SOURCE[span.byte_start..span.byte_end], phrase.text);
            assert_eq!(SOURCE[..span.byte_start].chars().count(), span.scalar_start);
        } }
    }
}

#[test]
fn aggregate_summary_seal_binds_payload_source_reducer_limits_and_schedule() {
    let planner = fixtures::planner(); let task = SourceMapTask::Summarize(SummaryOptions::default());
    let prepared = prepare_aggregate(&planner, SOURCE, &task, 2);
    let limits = Int8SummaryLimits { max_bullets: 1, ..Int8SummaryLimits::default() };
    let expected = prepared.preflight_metadata().summary_with_control(limits, &mut Continue).unwrap();
    for axis in 0..8 {
        let mut run = summary_run(&prepared, limits, &mut Continue,
            |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
        match axis {
            0 => run.document.summary.bullets[0].text.push('x'),
            1 => run.document.summary.omitted_bullets += 1,
            2 => run.document.summary.bullets[0].evidence[0].citations[0].spans[0].byte_start += 1,
            3 => run.document.model_work.attention_pairs += 1,
            4 => run.cohorts.group_steps += 1,
            5 => run.cohorts.chunks += 1,
            6 => run.cohorts.model_work.projections.dot_products += 1,
            _ => run.execution = "unsealed",
        }
        assert!(expected.verify_completed_cohorts(&run).is_err());
    }
    let run = summary_run(&prepared, limits, &mut Continue,
        |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
    let foreign = prepare_aggregate(&planner, "FéFéGéGéHéHéIéIéJéJé", &task, 2);
    assert!(foreign.preflight_metadata().summary_with_control(limits, &mut Continue).unwrap()
        .verify_completed_cohorts(&run).is_err());
    let rescheduled = prepare_aggregate(&planner, SOURCE, &task, 4);
    assert!(rescheduled.preflight_metadata().summary_with_control(limits, &mut Continue).unwrap()
        .verify_completed_cohorts(&run).is_err());
    for axis in 0..4 {
        let mut changed = limits;
        match axis { 0 => changed.max_bullets += 1, 1 => changed.aggregation.max_scan_steps -= 1,
            2 => changed.aggregation.max_evidence_spans -= 1, _ => changed.max_result_bytes -= 1 }
        assert!(prepared.preflight_metadata().summary_with_control(changed, &mut Continue).unwrap()
            .verify_completed_cohorts(&run).is_err());
    }
}

#[test]
fn aggregate_keyphrase_seal_binds_rank_evidence_omitted_count_policy_and_schedule() {
    let planner = fixtures::planner(); let task = SourceMapTask::Keyphrases(KeyphraseOptions::default());
    let prepared = prepare_aggregate(&planner, SOURCE, &task, 2);
    let limits = Int8KeyphraseLimits { max_phrases: 1, ..Int8KeyphraseLimits::default() };
    let expected = prepared.preflight_metadata().keyphrases_with_control(limits, &mut Continue).unwrap();
    for axis in 0..8 {
        let mut run = keyphrase_run(&prepared, limits, &mut Continue,
            |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
        match axis {
            0 => run.document.keyphrases.phrases[0].text.push('x'),
            1 => run.document.keyphrases.omitted_candidates += 1,
            2 => run.document.keyphrases.phrases[0].evidence[0].spans[0].scalar_start += 1,
            3 => run.document.keyphrases.phrases[0].rank_sum += 1,
            4 => run.cohorts.group_steps += 1,
            5 => run.cohorts.planned_work.projected_logits += 1,
            6 => run.cohorts.cohorts += 1,
            _ => run.schema_version += 1,
        }
        assert!(expected.verify_completed_cohorts(&run).is_err());
    }
    let run = keyphrase_run(&prepared, limits, &mut Continue,
        |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
    for width in [1, 4] {
        let other = prepare_aggregate(&planner, SOURCE, &task, width);
        assert!(other.preflight_metadata().keyphrases_with_control(limits, &mut Continue).unwrap()
            .verify_completed_cohorts(&run).is_err());
    }
    let foreign = prepare_aggregate(&planner, "FéFéGéGéHéHéIéIéJéJé", &task, 2);
    assert!(foreign.preflight_metadata().keyphrases_with_control(limits, &mut Continue).unwrap()
        .verify_completed_cohorts(&run).is_err());
    for axis in 0..4 {
        let mut changed = limits;
        match axis { 0 => changed.max_phrases += 1, 1 => changed.aggregation.max_scan_work -= 1,
            2 => changed.aggregation.max_evidence_spans -= 1, _ => changed.max_result_bytes -= 1 }
        assert!(prepared.preflight_metadata().keyphrases_with_control(changed, &mut Continue).unwrap()
            .verify_completed_cohorts(&run).is_err());
    }
}

#[test]
fn late_window_corruption_never_publishes_a_partial_aggregate() {
    let planner = fixtures::planner();
    for task in [SourceMapTask::Summarize(SummaryOptions::default()), SourceMapTask::Keyphrases(KeyphraseOptions::default())] {
        let prepared = prepare_aggregate(&planner, SOURCE, &task, 2);
        for axis in 0..6 {
            let execute = |window: &Window, _: &mut Continue| {
                let mut run = aggregate_window(&prepared, &task, window, planner.eos);
                if window.end == prepared.chunk_count() {
                    match axis {
                        0 => { run.sequences.pop(); }, 1 => run.group_steps += 1,
                        2 => run.planned_work.projected_logits += 1,
                        3 => run.model_work.projections.multiply_accumulates += 1,
                        4 => run.sequences[0].model_work.attention_pairs += 1,
                        _ => run.execution.push('x'),
                    }
                }
                Ok(run)
            };
            match task {
                SourceMapTask::Summarize(_) => assert!(summary_run(&prepared, Int8SummaryLimits::default(),
                    &mut Continue, execute).is_err()),
                _ => assert!(keyphrase_run(&prepared, Int8KeyphraseLimits::default(), &mut Continue, execute).is_err()),
            }
        }
    }
}

#[test]
fn independent_reducer_scan_exhaustion_is_not_relaxed_by_cohort_execution() {
    let planner = fixtures::planner(); let task = SourceMapTask::Summarize(SummaryOptions::default());
    let prepared = prepare_aggregate(&planner, SOURCE, &task, 2);
    let mut summary = Int8SummaryLimits::default(); summary.aggregation.max_scan_steps = 1;
    assert!(summary_run(&prepared, summary, &mut Continue,
        |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).is_err());
    let task = SourceMapTask::Keyphrases(KeyphraseOptions::default());
    let prepared = prepare_aggregate(&planner, SOURCE, &task, 2);
    let mut keyphrase = Int8KeyphraseLimits::default(); keyphrase.aggregation.max_scan_work = 1;
    assert!(keyphrase_run(&prepared, keyphrase, &mut Continue,
        |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).is_err());
}

#[test]
fn every_typed_cancellation_survives_late_native_failure_and_completed_result_verification() {
    use DecodeCancellationKind::*;
    struct Cancel(Option<DecodeCancellationKind>);
    impl DecodeStepControl for Cancel {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0 }
    }
    let planner = fixtures::planner();
    for task in [SourceMapTask::Summarize(SummaryOptions::default()), SourceMapTask::Keyphrases(KeyphraseOptions::default())] {
        let prepared = prepare_aggregate(&planner, SOURCE, &task, 2);
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
            ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            let execute = |window: &Window, control: &mut Cancel| {
                if window.end == prepared.chunk_count() {
                    control.0 = Some(Deadline); return Err(Int8SourceError::Cancelled(cause));
                }
                Ok(aggregate_window(&prepared, &task, window, planner.eos))
            };
            match task {
                SourceMapTask::Summarize(_) => {
                    let limits = Int8SummaryLimits::default();
                    let error = summary_run(&prepared, limits, &mut Cancel(None), execute).err().unwrap();
                    assert_eq!(error.cancellation(), Some(cause));
                    let expected = prepared.preflight_metadata().summary_with_control(limits, &mut Continue).unwrap();
                    let run = summary_run(&prepared, limits, &mut Continue,
                        |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
                    assert_eq!(expected.verify_completed_cohorts_with_control(&run, &mut Cancel(Some(cause)))
                        .err().unwrap().cancellation(), Some(cause));
                }
                _ => {
                    let limits = Int8KeyphraseLimits::default();
                    let error = keyphrase_run(&prepared, limits, &mut Cancel(None), execute).err().unwrap();
                    assert_eq!(error.cancellation(), Some(cause));
                    let expected = prepared.preflight_metadata().keyphrases_with_control(limits, &mut Continue).unwrap();
                    let run = keyphrase_run(&prepared, limits, &mut Continue,
                        |window, _| Ok(aggregate_window(&prepared, &task, window, planner.eos))).unwrap();
                    assert_eq!(expected.verify_completed_cohorts_with_control(&run, &mut Cancel(Some(cause)))
                        .err().unwrap().cancellation(), Some(cause));
                }
            }
        }
    }
}

#[test]
fn aggregate_workspace_quotes_price_all_candidates_and_occurrences_before_final_top_k() {
    let summary = Int8SummaryLimits::default(); let a = summary.aggregation;
    let spans = std::mem::size_of::<VerifiedSourceSpan>() as u64;
    let expected = a.max_value_bytes as u64 * 8 + a.max_unique_bullets as u64 * 512
        + a.max_citations as u64 * 256 + a.max_evidence_spans as u64 * spans * 2;
    assert_eq!(summary.cohort_reduction_workspace_bytes().unwrap(), expected);
    let mut fewer = summary; fewer.max_bullets = 1;
    assert_eq!(fewer.cohort_reduction_workspace_bytes().unwrap(), expected);
    for axis in 0..6 {
        let mut invalid = summary;
        match axis { 0 => invalid.max_bullets = 0, 1 => invalid.max_result_bytes = 0,
            2 => invalid.aggregation.max_value_bytes = usize::MAX,
            3 => invalid.aggregation.max_unique_bullets = usize::MAX,
            4 => invalid.aggregation.max_citations = usize::MAX,
            _ => invalid.aggregation.max_evidence_spans = usize::MAX }
        assert!(invalid.cohort_reduction_workspace_bytes().is_err());
    }
    let keyphrase = Int8KeyphraseLimits::default(); let a = keyphrase.aggregation;
    let expected = a.max_value_bytes as u64 * 8 + a.max_unique_phrases as u64 * 512
        + a.max_evidence_spans as u64 * spans * 2;
    assert_eq!(keyphrase.cohort_reduction_workspace_bytes().unwrap(), expected);
    let mut fewer = keyphrase; fewer.max_phrases = 1;
    assert_eq!(fewer.cohort_reduction_workspace_bytes().unwrap(), expected);
    for axis in 0..5 {
        let mut invalid = keyphrase;
        match axis { 0 => invalid.max_phrases = 0, 1 => invalid.max_result_bytes = 0,
            2 => invalid.aggregation.max_value_bytes = usize::MAX,
            3 => invalid.aggregation.max_unique_phrases = usize::MAX,
            _ => invalid.aggregation.max_evidence_spans = usize::MAX }
        assert!(invalid.cohort_reduction_workspace_bytes().is_err());
    }
}
