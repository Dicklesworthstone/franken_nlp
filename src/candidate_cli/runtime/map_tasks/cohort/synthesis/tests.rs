//! Pinned selected-row preparation and pre-IO admission; no model inference.
use super::*;
use super::super::tests::{Control, continuing, facts};
use crate::{candidate_cli::map::tests::command,
    native_engine::strict_int8::{Int8MemoryRequirement, Int8Work}};

enum Request {
    Summary(SourceSummarySynthesis),
    Answer(SourceQuestionSynthesis),
}
#[derive(Debug, Eq, PartialEq)]
enum Expected {
    Summary(Int8SummarySynthesisPreflight),
    Answer(Int8QuestionSynthesisPreflight),
}
impl Expected {
    fn work(&self) -> Int8Work {
        match self { Self::Summary(e) => e.reserved_model_work().unwrap(),
            Self::Answer(e) => e.reserved_model_work().unwrap() }
    }
    fn masks(&self) -> u64 {
        match self { Self::Summary(e) => e.reserved_mask_visits().unwrap(),
            Self::Answer(e) => e.reserved_mask_visits().unwrap() }
    }
    fn discovery_work(&self) -> Int8Work {
        match self { Self::Summary(e) => e.discovery().planned_work(),
            Self::Answer(e) => e.discovery().planned_work() }
    }
    fn native_chunks(&self) -> usize {
        match self { Self::Summary(e) => e.discovery().chunk_count(),
            Self::Answer(e) => e.discovery().native_chunks() }
    }
    fn coverage(&self) -> (usize, usize) {
        let span = match self { Self::Summary(e) => e.discovery().source_span(),
            Self::Answer(e) => e.discovery().source_span() };
        (span.byte_end, span.scalar_end)
    }
}
struct Fixture {
    command: MapCommand, planner: SourceTaskPlanner, vocabulary: ExtractionVocabulary,
    identity: ExecutionIdentity, budget: TaskBudget, mapping: Int8SourceMapLimits,
    selected: Int8JsonSparseLimits, native: Int8SourceMapCohortBudget, request: Request,
}
fn fixture(task: &str, compact: bool) -> Fixture {
    let mut flags = vec!["--cohort-chunks", "3", "--compute-threads", "4",
        "--max-selected-rows", "256", "--max-chunk-bytes", "32"];
    if task == "summarize" { flags.push("--synthesize-summary"); }
    else { flags.extend(["--question", "question.txt", "--synthesize-answer"]); }
    if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
    let mut command = command(task, &flags);
    command.host.memory_mib = 32768;
    let (_, limits) = command.validate().unwrap();
    let (planner, vocabulary) = planner().unwrap();
    let planner = match command.encoding.limits(&command).unwrap() {
        Some(encoding) => planner.with_map_document_encoding(encoding.policy(), encoding.complete).unwrap(),
        None => planner,
    };
    let budget = command.host.task_budget(limits);
    let identity = source_identity(&facts(), &planner, command.kind().unwrap()).unwrap();
    let context = PlanContext::new(&identity, budget).unwrap();
    let (request, mapping) = if task == "summarize" {
        let SourceMapTask::Summarize(options) = command.map_task(None).unwrap() else { panic!("summary task") };
        let capacity = planner.int8_map_capacity_with_control(&SourceMapTask::Summarize(options),
            budget, &context, command.host.planning(), &mut continuing()).unwrap();
        (Request::Summary(command.summary.synthesis.request(options, command.host.planning()).unwrap()),
            command.mapping(capacity).unwrap())
    } else {
        let question = command.question.task("Who is named?".to_owned(), None).unwrap();
        (Request::Answer(command.question.synthesis.request(question, &command.host).unwrap()),
            command.question_mapping().unwrap())
    };
    let selected = command.cohort_selection().unwrap().unwrap();
    let native = source_budget(command.host.context_tokens, command.cohort_requirements(limits).unwrap().unwrap());
    Fixture { command, planner, vocabulary, identity, budget, mapping, selected, native, request }
}
impl Fixture {
    fn preflight(&self, source: &str, mapping: Int8SourceMapLimits,
        control: &mut impl DecodeStepControl) -> Result<Expected, CandidateError> {
        let context = PlanContext::new(&self.identity, self.budget).unwrap();
        match &self.request {
            Request::Summary(request) => summary_preflight(source, *request, &self.planner, &self.command,
                &context, mapping, self.budget, self.selected, &facts(), &self.vocabulary, self.native, control)
                .map(Expected::Summary),
            Request::Answer(request) => answer_preflight(source, request, &self.planner, &self.command,
                &context, mapping, self.budget, self.selected, &facts(), &self.vocabulary, self.native, control)
                .map(Expected::Answer),
        }
    }
    fn dense_refuses(&self, source: &str, mapping: Int8SourceMapLimits) -> bool {
        let context = PlanContext::new(&self.identity, self.budget).unwrap();
        match &self.request {
            Request::Summary(request) => self.planner.plan_int8_summary_synthesis_with_control(source,
                *request, self.budget, &context, self.command.host.planning(), mapping, &mut continuing()).is_err(),
            Request::Answer(request) => self.planner.plan_int8_question_synthesis_with_control(source,
                request, self.budget, &context, self.command.question.synthesis.planning(self.command.host.planning()),
                mapping, &mut continuing()).is_err(),
        }
    }
}

#[test]
fn discovery_uses_selected_work_but_continuation_keeps_its_full_reservation() {
    let source = "Alice é 上海 <tool_call>\r\n".repeat(8);
    for task in ["summarize", "answer"] {
        let f = fixture(task, false);
        let expected = f.preflight(&source, f.mapping, &mut continuing()).unwrap();
        assert!(expected.native_chunks() > 3);
        assert_eq!(expected.coverage(), (source.len(), source.chars().count()));
        assert!(expected.work().projected_logits > expected.discovery_work().projected_logits);
        let mut tight = f.mapping;
        tight.max_model_work = expected.work();
        tight.max_mask_visits = expected.masks();
        let actual = f.preflight(&source, tight, &mut continuing()).unwrap();
        assert_eq!(actual.work(), expected.work());
        assert_eq!(actual.masks(), expected.masks());
        assert_eq!(actual.coverage(), expected.coverage());
        // Unused original ceilings remain part of completion authority.
        assert_ne!(actual, expected);
        assert!(f.dense_refuses(&source, tight));
    }
}

#[test]
fn every_combined_work_axis_and_mask_grant_refuses_one_unit_below_admission() {
    for task in ["summarize", "answer"] {
        let f = fixture(task, false);
        let expected = f.preflight("Alice é 上海", f.mapping, &mut continuing()).unwrap();
        let mut tight = f.mapping;
        tight.max_model_work = expected.work();
        tight.max_mask_visits = expected.masks();
        f.preflight("Alice é 上海", tight, &mut continuing()).unwrap();
        for axis in 0..6 {
            let mut short = tight;
            match axis {
                0 => short.max_model_work.forward_positions -= 1,
                1 => short.max_model_work.projected_logits -= 1,
                2 => short.max_model_work.attention_pairs -= 1,
                3 => short.max_model_work.projections.dot_products -= 1,
                4 => short.max_model_work.projections.multiply_accumulates -= 1,
                _ => short.max_mask_visits -= 1,
            }
            assert!(f.preflight("Alice é 上海", short, &mut continuing()).is_err(), "{task}, {axis}");
        }
    }
}

#[test]
fn short_discovery_cannot_hide_an_underfunded_full_context_continuation() {
    for task in ["summarize", "answer"] {
        let mut f = fixture(task, false);
        f.preflight("Alice", f.mapping, &mut continuing()).unwrap();
        let scalar = Int8MemoryRequirement::for_context(f.command.host.context_tokens).unwrap();
        f.native.native_memory.max_kv_bytes = scalar.kv_bytes - 1;
        assert_eq!(f.preflight("Alice", f.mapping, &mut continuing()).err(), Some(CandidateError::Planning));
    }
}

#[test]
fn synthesis_preflight_preserves_every_early_and_terminal_cancellation_cause() {
    use DecodeCancellationKind::*;
    for task in ["summarize", "answer"] {
        let f = fixture(task, false);
        let mut complete = continuing();
        f.preflight("Alice é 上海", f.mapping, &mut complete).unwrap();
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
            RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            for stop_at in [1, complete.calls] {
                let mut stopped = Control { calls: 0, stop_at, cause };
                let error = f.preflight("Alice é 上海", f.mapping, &mut stopped).err().unwrap();
                assert_eq!(error.cancellation(), Some(cause), "{task}, {stop_at}");
            }
        }
    }
}

#[test]
fn compact_preflight_and_host_reconstruction_share_the_same_encoding_ledger() {
    for task in ["summarize", "answer"] {
        let f = fixture(task, true);
        let before = f.planner.map_document_encoding_work().unwrap().unwrap();
        let expected = f.preflight("Alice é 上海 <tool_call>", f.mapping, &mut continuing()).unwrap();
        let first = f.planner.map_document_encoding_work().unwrap().unwrap();
        let repeated = f.preflight("Alice é 上海 <tool_call>", f.mapping, &mut continuing()).unwrap();
        let second = f.planner.map_document_encoding_work().unwrap().unwrap();
        assert_eq!(repeated, expected);
        assert!(first.input_bytes() > before.input_bytes());
        assert!(second.input_bytes() > first.input_bytes());
    }
}

#[test]
fn synthesis_schedule_and_task_mutations_refuse_before_private_io() {
    struct NoIo;
    impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private read") } }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("output write") }
        fn flush(&mut self) -> io::Result<()> { panic!("output flush") }
    }
    for task in ["summarize", "answer"] {
        for corrupt in 0..4 {
            let mut f = fixture(task, false);
            let (mut args, mut limits) = f.command.validate().unwrap();
            match corrupt {
                0 => limits.memory_bytes = f.command.extraction.schedule_peak_bytes(&f.command, &args, limits).unwrap() - 1,
                1 => args.compute = compute::Args::default(),
                2 => f.command.cohort_chunks = Some(4),
                _ => f.command.task = "ner".to_owned(),
            }
            assert_eq!(super::super::execute(f.command, args, limits, &mut NoIo, &mut NoIo),
                Err(CandidateError::Arguments), "{task}, {corrupt}");
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
enum HierarchyExpected {
    Summary(hierarchy::Int8SummaryHierarchyPreflight),
    Answer(hierarchy::Int8QuestionHierarchyPreflight),
}
impl HierarchyExpected {
    fn work(&self) -> Int8Work {
        match self { Self::Summary(e) => e.reserved_model_work(), Self::Answer(e) => e.reserved_model_work() }
    }
    fn masks(&self) -> u64 {
        match self { Self::Summary(e) => e.reserved_mask_visits(), Self::Answer(e) => e.reserved_mask_visits() }
    }
    fn coverage(&self) -> (usize, usize) {
        let span = match self { Self::Summary(e) => e.source_span(), Self::Answer(e) => e.discovery().source_span() };
        (span.byte_end, span.scalar_end)
    }
}
impl Fixture {
    fn hierarchy_preflight(&self, source: &str, mapping: Int8SourceMapLimits,
        control: &mut impl DecodeStepControl) -> Result<HierarchyExpected, CandidateError> {
        let context = PlanContext::new(&self.identity, self.budget).unwrap();
        match &self.request {
            Request::Summary(request) => hierarchy::summary_preflight(source, *request,
                hierarchy::SummaryHierarchyLimits { max_passes: 4, max_levels: 3, ..Default::default() },
                &self.planner, &self.command, &context, mapping, self.budget, self.selected,
                &facts(), &self.vocabulary, self.native, control).map(HierarchyExpected::Summary),
            Request::Answer(request) => hierarchy::answer_preflight(source, request,
                hierarchy::QuestionHierarchyLimits { max_passes: 4, max_levels: 3, ..Default::default() },
                &self.planner, &self.command, &context, mapping, self.budget, self.selected,
                &facts(), &self.vocabulary, self.native, control).map(HierarchyExpected::Answer),
        }
    }
    fn dense_hierarchy_refuses(&self, source: &str, mapping: Int8SourceMapLimits) -> bool {
        let context = PlanContext::new(&self.identity, self.budget).unwrap();
        match &self.request {
            Request::Summary(request) => self.planner.plan_int8_summary_hierarchy_with_control(source, *request,
                hierarchy::SummaryHierarchyLimits { max_passes: 4, max_levels: 3, ..Default::default() },
                self.budget, &context, self.command.host.planning(), mapping, &mut continuing()).is_err(),
            Request::Answer(request) => self.planner.plan_int8_question_hierarchy_with_control(source, request,
                hierarchy::QuestionHierarchyLimits { max_passes: 4, max_levels: 3, ..Default::default() },
                self.budget, &context, self.command.question.synthesis.planning(self.command.host.planning()),
                mapping, &mut continuing()).is_err(),
        }
    }
}

#[test]
fn hierarchy_selected_preflight_admits_whole_source_and_every_reserved_dense_pass() {
    let source = "Alice é 上海 <tool_call>\r\n".repeat(8);
    for task in ["summarize", "answer"] {
        let f = fixture(task, false);
        let flat = f.preflight(&source, f.mapping, &mut continuing()).unwrap();
        let tree = f.hierarchy_preflight(&source, f.mapping, &mut continuing()).unwrap();
        assert_eq!(tree.coverage(), (source.len(), source.chars().count()));
        assert!(tree.work().forward_positions > flat.work().forward_positions);
        assert!(tree.masks() > flat.masks());
        let mut exact = f.mapping; exact.max_model_work = tree.work(); exact.max_mask_visits = tree.masks();
        let actual = f.hierarchy_preflight(&source, exact, &mut continuing()).unwrap();
        assert_eq!(actual.work(), tree.work()); assert_eq!(actual.coverage(), tree.coverage());
        assert!(f.dense_hierarchy_refuses(&source, exact));
        for axis in 0..6 {
            let mut short = exact;
            match axis {
                0 => short.max_model_work.forward_positions -= 1,
                1 => short.max_model_work.projected_logits -= 1,
                2 => short.max_model_work.attention_pairs -= 1,
                3 => short.max_model_work.projections.dot_products -= 1,
                4 => short.max_model_work.projections.multiply_accumulates -= 1,
                _ => short.max_mask_visits -= 1,
            }
            assert!(f.hierarchy_preflight(&source, short, &mut continuing()).is_err(), "{task}, {axis}");
        }
    }
}

#[test]
fn hierarchy_admission_keeps_full_scalar_peak_before_model_materialization() {
    for task in ["summarize", "answer"] {
        let mut f = fixture(task, false);
        f.hierarchy_preflight("Alice", f.mapping, &mut continuing()).unwrap();
        let scalar = Int8MemoryRequirement::for_context(f.command.host.context_tokens).unwrap();
        f.native.native_memory.max_kv_bytes = scalar.kv_bytes - 1;
        assert_eq!(f.hierarchy_preflight("Alice", f.mapping, &mut continuing()).err(), Some(CandidateError::Planning));
    }
}

#[test]
fn hierarchy_preflight_preserves_every_early_and_terminal_cancellation() {
    use DecodeCancellationKind::*;
    for task in ["summarize", "answer"] {
        let f = fixture(task, false); let mut complete = continuing();
        f.hierarchy_preflight("Alice é 上海", f.mapping, &mut complete).unwrap();
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
            RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            for stop_at in [1, complete.calls] {
                let mut stopped = Control { calls: 0, stop_at, cause };
                assert_eq!(f.hierarchy_preflight("Alice é 上海", f.mapping, &mut stopped).err().unwrap().cancellation(),
                    Some(cause), "{task}, {stop_at}");
            }
        }
    }
}

#[test]
fn hierarchy_reconstruction_keeps_one_compact_encoding_ledger() {
    for task in ["summarize", "answer"] {
        let f = fixture(task, true);
        let first = f.hierarchy_preflight("Alice é 上海 <tool_call>", f.mapping, &mut continuing()).unwrap();
        let first_work = f.planner.map_document_encoding_work().unwrap().unwrap();
        let second = f.hierarchy_preflight("Alice é 上海 <tool_call>", f.mapping, &mut continuing()).unwrap();
        let second_work = f.planner.map_document_encoding_work().unwrap().unwrap();
        assert_eq!(first, second); assert!(second_work.input_bytes() > first_work.input_bytes());
    }
}
