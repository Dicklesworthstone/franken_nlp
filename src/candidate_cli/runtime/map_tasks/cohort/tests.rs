//! Pre-weight admission and pinned planning regressions, not model fixtures.
use super::*;
use crate::candidate_cli::map::tests::command;

struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private input read") }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("output written") }
    fn flush(&mut self) -> io::Result<()> { panic!("output flushed") }
}

fn selected(task: &str) -> MapCommand {
    let mut flags = vec!["--cohort-chunks", "3", "--compute-threads", "4"];
    if task == "extract" { flags.extend(["--schema", "private-schema.json"]); }
    if task == "answer" { flags.extend(["--question", "private-question.txt"]); }
    let mut command = command(task, &flags);
    command.host.memory_mib = 32768;
    command
}

#[test]
fn runtime_rechecks_cohort_peak_and_schedule_before_any_private_io() {
    for (task, object) in [("extract", false), ("extract", true), ("ner", false),
        ("keyphrases", false), ("summarize", false), ("answer", false)] {
        for corrupt in 0..4 {
            let mut command = selected(task);
            command.extraction.reconcile_object = object;
            let (mut args, mut limits) = command.validate().unwrap();
            match corrupt {
                0 => limits.compute.workspace_bytes -= 1,
                1 => limits.memory_bytes = command.extraction.schedule_peak_bytes(&command, &args, limits).unwrap() - 1,
                2 => args.compute = compute::Args::default(),
                _ => command.cohort_chunks = Some(4),
            }
            assert_eq!(execute(command, args, limits, &mut NoIo, &mut NoIo),
                Err(CandidateError::Arguments), "{task}, {corrupt}");
        }
    }
}

#[test]
fn runtime_rechecks_changed_task_semantics_before_private_io() {
    for corrupt in 0..4 {
        let mut command = selected(if corrupt == 0 { "answer" } else { "extract" });
        let (args, limits) = command.validate().unwrap();
        match corrupt {
            0 => command.question.synthesis.synthesize_answer = true,
            1 => command.options = Some("private-options.json".into()),
            2 => command.task = "answer".to_owned(),
            _ => command.task = "ner".to_owned(),
        }
        assert_eq!(execute(command, args, limits, &mut NoIo, &mut NoIo),
            Err(CandidateError::Arguments), "{corrupt}");
    }
}

pub(super) struct Control { pub(super) calls: usize, pub(super) stop_at: usize,
    pub(super) cause: DecodeCancellationKind }
impl DecodeStepControl for Control {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.calls += 1;
        (self.calls >= self.stop_at).then_some(self.cause)
    }
}
pub(super) fn continuing() -> Control {
    Control { calls: 0, stop_at: usize::MAX, cause: DecodeCancellationKind::PollQuota }
}
pub(super) fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "metadata-only-cohort-planning-fixture".to_owned(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}

#[test]
fn every_cancellation_cause_survives_preflight_completion_and_host_boundaries() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let source = || Int8SourceMapError::Source(Int8SourceError::Cancelled(cause));
        assert_eq!(planning_error(source()).cancellation(), Some(cause));
        assert_eq!(completion_error(source()).cancellation(), Some(cause));
        assert_eq!(CandidateError::from(HostedError::SourceMap(source())).cancellation(), Some(cause));
        let mut control = Control { calls: 0, stop_at: 1, cause };
        assert_eq!(checkpoint(&mut control).unwrap_err().cancellation(), Some(cause));
    }
}

#[test]
fn selected_extraction_preflight_binds_every_chunk_before_weight_materialization() {
    let mut command = command("extract", &["--schema", "s", "--cohort-chunks", "3",
        "--max-selected-rows", "256", "--max-chunk-bytes", "16", "--max-new-tokens", "16"]);
    command.host.memory_mib = 32768;
    let (_, limits) = command.validate().unwrap();
    let facts = facts();
    let planner = compiler::planner(&facts, &command.host, limits, None).unwrap();
    let vocabulary = compiler::vocabulary().unwrap();
    let request = schema::arguments(r#"{"type":"string","enum":["é","上海"]}"#.to_owned(),
        false, command.host.task_budget(limits)).unwrap();
    let source = "é\r\n上海 <tool_call> another paragraph and a final window\r\n";
    let selected = command.cohort_selection().unwrap().unwrap();
    let required = command.cohort_requirements(limits).unwrap().unwrap();
    let budget = extraction_budget(command.host.context_tokens, required);
    let mut mapping = command.extraction_mapping().unwrap();
    let expected = extraction_preflight(source, &request, &planner, mapping, selected,
        &facts, &vocabulary, budget, &mut continuing()).unwrap();
    assert!(expected.chunk_count() > 3);
    assert_eq!(expected.source_span().byte_end, source.len());
    assert_eq!(expected.source_span().scalar_end, source.chars().count());
    mapping.mapping.max_model_work = expected.planned_work();
    mapping.mapping.max_mask_visits = expected.reserved_mask_visits();
    let mut all = continuing();
    let tight = extraction_preflight(source, &request, &planner, mapping, selected,
        &facts, &vocabulary, budget, &mut all).unwrap();
    assert_eq!(tight.planned_work(), expected.planned_work());
    assert_eq!(tight.chunk_count(), expected.chunk_count());
    assert!(planner.plan_document_with_control(source, &request, mapping, &mut continuing()).is_err());
    let mut stopped = Control { calls: 0, stop_at: all.calls, cause: DecodeCancellationKind::ResourceUnavailable };
    assert_eq!(extraction_preflight(source, &request, &planner, mapping, selected,
        &facts, &vocabulary, budget, &mut stopped).unwrap_err().cancellation(),
        Some(DecodeCancellationKind::ResourceUnavailable));
}
