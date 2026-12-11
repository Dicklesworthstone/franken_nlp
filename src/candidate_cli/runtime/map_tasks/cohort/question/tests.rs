//! Pinned question/source planning and all-window admission without model IO.
use super::*;
use super::super::tests::{facts, continuing, Control};
use crate::candidate_cli::map::tests::command;

const SOURCE: &str = "éAéA                  éAéA";
struct Fixture {
    command: MapCommand, planner: SourceTaskPlanner, identity: ExecutionIdentity,
    budget: TaskBudget, task: SourceQuestion, mapping: Int8SourceMapLimits,
    selected: Int8JsonSparseLimits, facts: ArtifactIdentity, vocabulary: ExtractionVocabulary,
    native: Int8SourceMapCohortBudget,
}
fn fixture(compact: bool) -> Fixture {
    let mut flags = vec!["--question", "q", "--cohort-chunks", "2", "--max-selected-rows", "256",
        "--max-chunk-bytes", "6", "--max-new-tokens", "16"];
    if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
    let mut command = command("answer", &flags);
    command.host.memory_mib = 32768;
    let (_, limits) = command.validate().unwrap();
    let (mut planner, vocabulary) = planner().unwrap();
    if let Some(encoding) = command.encoding.limits(&command).unwrap() {
        planner = planner.with_map_document_encoding(encoding.policy(), encoding.complete).unwrap();
    }
    let facts = facts();
    let identity = source_identity(&facts, &planner, BuiltInTask::Answer).unwrap();
    let budget = command.host.task_budget(limits);
    let task = command.question.task("Who is named?".to_owned(), None).unwrap();
    let mapping = command.question_mapping().unwrap();
    let selected = command.cohort_selection().unwrap().unwrap();
    let native = source_budget(command.host.context_tokens, command.cohort_requirements(limits).unwrap().unwrap());
    Fixture { command, planner, identity, budget, task, mapping, selected, facts, vocabulary, native }
}
impl Fixture {
    fn preflight(&self, control: &mut impl DecodeStepControl) -> Result<Int8QuestionPreflight, CandidateError> {
        preflight_question(SOURCE, &self.task, &self.planner, &self.command,
            &PlanContext::new(&self.identity, self.budget).unwrap(), self.mapping, self.budget,
            self.selected, &self.facts, &self.vocabulary, self.native, control)
    }
}

#[test]
fn question_cli_preflights_real_nonblank_rows_and_keeps_complete_source_coverage() {
    let mut fixture = fixture(false);
    let expected = fixture.preflight(&mut continuing()).unwrap();
    assert_eq!(expected.chunk_count(), 5);
    assert_eq!(expected.native_chunks(), 2);
    assert_eq!(expected.whitespace_chunks(), 3);
    assert_eq!(expected.source_span().byte_end, SOURCE.len());
    assert_eq!(expected.source_span().scalar_end, SOURCE.chars().count());
    assert_eq!(expected.reserved_mask_visits(), 2 * fixture.mapping.mask_visits_per_chunk);
    fixture.mapping.max_model_work = expected.planned_work();
    fixture.mapping.max_mask_visits = expected.reserved_mask_visits();
    let tight = fixture.preflight(&mut continuing()).unwrap();
    assert_eq!(tight.planned_work(), expected.planned_work());
    assert_eq!(tight.reserved_mask_visits(), expected.reserved_mask_visits());
    assert_eq!(tight.source_span(), expected.source_span());
    assert_eq!(tight.chunk_count(), expected.chunk_count());
    assert_eq!(tight.native_chunks(), expected.native_chunks());
    // A new grant cannot impersonate the original request's completion seal.
    assert_ne!(tight, expected);
    let context = PlanContext::new(&fixture.identity, fixture.budget).unwrap();
    assert!(fixture.planner.plan_int8_question_with_control(SOURCE, &fixture.task, fixture.budget,
        &context, fixture.command.host.planning(), fixture.mapping, &mut continuing()).is_err());
    for axis in 0..6 {
        let mut mapping = fixture.mapping;
        match axis {
            0 => mapping.max_model_work.forward_positions -= 1,
            1 => mapping.max_model_work.projected_logits -= 1,
            2 => mapping.max_model_work.attention_pairs -= 1,
            3 => mapping.max_model_work.projections.dot_products -= 1,
            4 => mapping.max_model_work.projections.multiply_accumulates -= 1,
            _ => mapping.max_mask_visits -= 1,
        }
        assert!(preflight_question(SOURCE, &fixture.task, &fixture.planner, &fixture.command, &context,
            mapping, fixture.budget, fixture.selected, &fixture.facts, &fixture.vocabulary,
            fixture.native, &mut continuing()).is_err(), "{axis}");
    }
}

#[test]
fn question_cli_refuses_each_underfunded_native_window_before_weights() {
    let fixture = fixture(false);
    let context = PlanContext::new(&fixture.identity, fixture.budget).unwrap();
    let prepared = fixture.planner.plan_int8_question_selected_with_control(SOURCE, &fixture.task,
        fixture.budget, &context, fixture.command.host.planning(), fixture.mapping, fixture.selected,
        &mut continuing()).unwrap();
    let required = prepared.cohort_requirements(fixture.native.context_limit).unwrap();
    let exact = Int8SourceMapCohortBudget { context_limit: fixture.native.context_limit,
        native_memory: Int8MemoryBudget { max_kv_bytes: required.native.kv_bytes,
            max_rope_bytes: required.native.rope_bytes, max_scratch_payload_bytes: required.native.scratch_payload_bound },
        max_workspace_bytes: required.workspace_bytes, max_result_bytes: required.max_result_bytes };
    for axis in 0..5 {
        let mut native = exact;
        match axis {
            0 => native.native_memory.max_kv_bytes -= 1,
            1 => native.native_memory.max_rope_bytes -= 1,
            2 => native.native_memory.max_scratch_payload_bytes -= 1,
            3 => native.max_workspace_bytes -= 1,
            _ => native.max_result_bytes -= 1,
        }
        assert!(preflight_question(SOURCE, &fixture.task, &fixture.planner, &fixture.command, &context,
            fixture.mapping, fixture.budget, fixture.selected, &fixture.facts, &fixture.vocabulary,
            native, &mut continuing()).is_err(), "{axis}");
    }
}

#[test]
fn question_cli_binds_original_question_and_uses_one_compact_operation_ledger() {
    let mut fixture = fixture(true);
    let expected = fixture.preflight(&mut continuing()).unwrap();
    let first = fixture.planner.map_document_encoding_work().unwrap().unwrap();
    let prepared = fixture.planner.plan_int8_question_selected_with_control(SOURCE, &fixture.task,
        fixture.budget, &PlanContext::new(&fixture.identity, fixture.budget).unwrap(),
        fixture.command.host.planning(), fixture.mapping, fixture.selected, &mut continuing()).unwrap();
    assert_eq!(prepared.preflight_metadata(), expected);
    assert_eq!(fixture.planner.map_document_encoding_work().unwrap().unwrap(), first.checked_add(first).unwrap());
    drop(prepared);
    fixture.task.question = "Which person?".to_owned();
    let changed = fixture.preflight(&mut continuing()).unwrap();
    assert_eq!(changed.source_span(), expected.source_span());
    assert_ne!(changed, expected);
}

#[test]
fn question_cli_preserves_each_original_cause_through_final_preweight_checkpoint() {
    let fixture = fixture(false);
    let mut complete = continuing();
    fixture.preflight(&mut complete).unwrap();
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for stop_at in [1, complete.calls] {
            let mut stop = Control { calls: 0, stop_at, cause };
            assert_eq!(fixture.preflight(&mut stop).unwrap_err().cancellation(), Some(cause));
        }
    }
}
