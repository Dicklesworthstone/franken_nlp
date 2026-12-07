//! Pure admission and ownership regressions; these definitions do not execute
//! native inference or manufacture a successful semantic document result.
use super::*;
use crate::{
    batch::source::grouped_int4::document::semantic::tests::fixture,
    native_engine::decode::DecodeCancellationKind,
};

const MIB: u64 = 1 << 20;

struct Declaration<'a> {
    width: usize,
    task: &'a Int4SourceDocumentTask,
    budget: TaskBudget,
    planning: SourcePlanningLimits,
    mapping: Int4SourceMapLimits,
    options: Int4SourceSemanticOptions,
    judge: JudgeLimits,
    review: Int4FaithfulnessMapLimits,
    encoding: UntrustedEncoding,
    encoding_limits: Option<SafeBpeWorkLimits>,
    host: Int4SemanticSourceDocumentHostLimits,
}
impl<'a> Declaration<'a> {
    fn new(prepared: &'a PreparedInt4SemanticSourceDocument) -> Self {
        let factory = prepared.factory();
        Self {
            width: prepared.group_width(), task: factory.task(), budget: factory.task_budget(),
            planning: factory.planning_limits(), mapping: factory.document_limits(),
            options: prepared.options().clone(), judge: prepared.judge_planning_limits(),
            review: prepared.judge_mapping_limits(), encoding: prepared.input_encoding().clone(),
            encoding_limits: prepared.encoding_work_limits(),
            host: Int4SemanticSourceDocumentHostLimits {
                native: NativeLimits { context_tokens: factory.planning_limits().max_context_tokens,
                    allocator_reserve_bytes: MIB,
                    run: RunLimits { max_elapsed: Duration::from_secs(120),
                        max_checkpoints: 1_000_000, cleanup_reserve_bytes: 65_536 } },
                preparation_reserve_bytes: 128 * MIB, reduction_reserve_bytes: MIB,
            },
        }
    }
    fn quote(&self, team: Option<usize>) -> Result<Int4SemanticSourceDocumentRequirements, HostedError> {
        int4_semantic_source_document_requirements(self.width, self.task, self.budget, self.planning,
            self.mapping, &self.options, self.judge, self.review, &self.encoding, self.encoding_limits,
            self.host, team)
    }
}

#[test]
fn all_five_complete_document_modes_admit_one_native_cache_and_all_original_owners() {
    for compact in [false, true] {
        for mode in 0..5 {
            let prepared = fixture(mode, compact);
            let declaration = Declaration::new(&prepared);
            let quote = declaration.quote(None).unwrap();
            let native = Int4MemoryRequirement::for_context(
                declaration.host.native.context_tokens, declaration.width).unwrap();
            assert_eq!(quote.native, native);
            assert_eq!(quote.workspace_bytes, native.rope_bytes + native.scratch_payload_bound
                + declaration.host.native.allocator_reserve_bytes);
            let source = super::super::super::source_map::workspace::document_bytes(declaration.task,
                declaration.budget, declaration.mapping, declaration.host.reduction_reserve_bytes).unwrap();
            assert!(quote.preparation_bytes > declaration.host.preparation_reserve_bytes + source);
            assert!(quote.output_reservation_bytes > declaration.options.limits.max_output_bytes * 8);
            assert_eq!(quote.team_workspace_bytes, 0);
            assert_eq!(quote.total_bytes().unwrap(), quote.native.kv_bytes + quote.workspace_bytes
                + quote.preparation_bytes + quote.output_reservation_bytes);
        }
    }
}

#[test]
fn each_final_statement_retains_its_entire_original_source_review_before_execution() {
    for mode in 0..5 {
        let prepared = fixture(mode, false);
        let mut declaration = Declaration::new(&prepared);
        let baseline = declaration.quote(None).unwrap();
        let review = Int4FaithfulnessMapMemoryLimits {
            context_tokens: declaration.host.native.context_tokens,
            preparation_reserve_bytes: declaration.host.preparation_reserve_bytes,
            allocator_reserve_bytes: declaration.host.native.allocator_reserve_bytes,
        }.requirements_with_max_heads(declaration.width, declaration.options.judge_budget,
            declaration.judge, declaration.review,
            declaration.options.judge_policy.max_evidence_windows as usize + 1).unwrap();
        declaration.options.limits.max_statements += 3;
        let more = declaration.quote(None).unwrap();
        assert_eq!(more.preparation_bytes - baseline.preparation_bytes,
            3 * (review.input_bytes - declaration.host.preparation_reserve_bytes
                + review.output_reservation_bytes + 4096));
        assert_eq!(more.native, baseline.native);
        assert_eq!(more.workspace_bytes, baseline.workspace_bytes);
        assert_eq!(more.output_reservation_bytes, baseline.output_reservation_bytes);
    }
}

#[test]
fn one_complete_encoder_and_one_team_are_shared_across_all_generation_and_review_passes() {
    for mode in 0..5 {
        let prepared = fixture(mode, true);
        let mut declaration = Declaration::new(&prepared);
        let compact = declaration.quote(None).unwrap();
        let workspace = encoding_workspace(&declaration.encoding, declaration.encoding_limits).unwrap();
        declaration.encoding = UntrustedEncoding::ByteFallback;
        declaration.encoding_limits = None;
        let byte = declaration.quote(None).unwrap();
        assert_eq!(compact.preparation_bytes - byte.preparation_bytes, workspace);
        assert!(workspace > 1024);
        assert_eq!(compact.native, byte.native);
        assert_eq!(compact.workspace_bytes, byte.workspace_bytes);
        assert_eq!(compact.output_reservation_bytes, byte.output_reservation_bytes);
        for threads in [2, 4, 64] {
            let team = declaration.quote(Some(threads)).unwrap();
            let workers = int4_task_team_workspace_bytes(threads, declaration.width).unwrap();
            assert_eq!(team.team_workspace_bytes, workers);
            assert_eq!(team.total_bytes().unwrap() - byte.total_bytes().unwrap(), workers);
            assert_eq!(team.preparation_bytes, byte.preparation_bytes);
            assert_eq!(team.output_reservation_bytes, byte.output_reservation_bytes);
        }
        for threads in [0, 1, 65, usize::MAX] {
            assert!(declaration.quote(Some(threads)).is_err());
        }
    }
}

#[test]
fn declared_source_programs_and_complete_generation_tokens_do_not_recycle_at_chunk_boundaries() {
    let prepared = fixture(0, false);
    let mut declaration = Declaration::new(&prepared);
    let baseline = declaration.quote(None).unwrap();
    let chunks = declaration.mapping.chunks.max_chunks as u64;
    declaration.planning.compiler.max_transitions *= 2;
    let larger_programs = declaration.quote(None).unwrap();
    assert_eq!(larger_programs.preparation_bytes - baseline.preparation_bytes,
        2 * chunks * declaration.planning.compiler.max_transitions as u64 / 2 * 64);
    assert_eq!(larger_programs.native, baseline.native);
    assert_eq!(larger_programs.output_reservation_bytes, baseline.output_reservation_bytes);
}

#[test]
fn actual_private_question_capacity_is_charged_independently_of_visible_question_length() {
    for mode in [3, 4] {
        let prepared = fixture(mode, false);
        let declaration = Declaration::new(&prepared);
        use crate::tasks::source_planning::grouped_int4::long::question::{
            SourceQuestion, synthesis::SourceQuestionSynthesis};
        let copy = |request: &SourceQuestionSynthesis| SourceQuestionSynthesis {
            question: SourceQuestion { question: request.question.question.clone(),
                options: request.question.options, verification: request.question.verification },
            limits: request.limits,
        };
        let mut task = match declaration.task {
            Int4SourceDocumentTask::QuestionSynthesis(request) =>
                Int4SourceDocumentTask::QuestionSynthesis(copy(request)),
            Int4SourceDocumentTask::QuestionHierarchy { request, limits } =>
                Int4SourceDocumentTask::QuestionHierarchy { request: copy(request), limits: *limits },
            _ => unreachable!(),
        };
        let before_capacity = task.retained_bytes().unwrap();
        let before = int4_semantic_source_document_requirements(declaration.width, &task,
            declaration.budget, declaration.planning, declaration.mapping, &declaration.options,
            declaration.judge, declaration.review, &declaration.encoding, declaration.encoding_limits,
            declaration.host, None).unwrap();
        match &mut task {
            Int4SourceDocumentTask::QuestionSynthesis(request)
            | Int4SourceDocumentTask::QuestionHierarchy { request, .. } =>
                request.question.question.reserve(65_536),
            _ => unreachable!(),
        }
        let after_capacity = task.retained_bytes().unwrap();
        let after = int4_semantic_source_document_requirements(declaration.width, &task,
            declaration.budget, declaration.planning, declaration.mapping, &declaration.options,
            declaration.judge, declaration.review, &declaration.encoding, declaration.encoding_limits,
            declaration.host, None).unwrap();
        assert_eq!(after.preparation_bytes - before.preparation_bytes,
            4 * (after_capacity - before_capacity));
        assert_eq!(after.native, before.native);
        assert_eq!(after.output_reservation_bytes, before.output_reservation_bytes);
    }
}

#[test]
fn missing_source_coverage_stage_kv_or_physical_ownership_refuses_before_native_work() {
    let prepared = fixture(0, false);
    for axis in 0..14 {
        let mut declaration = Declaration::new(&prepared);
        match axis {
            0 => declaration.width = 0,
            1 => declaration.budget.max_kv_bytes -= 1,
            2 => declaration.options.judge_budget.max_kv_bytes -= 1,
            3 => declaration.host.native.context_tokens += 1,
            4 => declaration.host.preparation_reserve_bytes = 0,
            5 => declaration.host.reduction_reserve_bytes = 0,
            6 => declaration.host.native.allocator_reserve_bytes = 0,
            7 => declaration.options.experimental_opt_in = false,
            8 => declaration.options.limits.max_statements = 0,
            9 => declaration.review.chunks.max_input_bytes = 1,
            10 => declaration.planning.compiler.max_transitions = 0,
            11 => declaration.options.max_model_work.forward_positions = 0,
            12 => declaration.options.limits.max_output_bytes = 1,
            _ => declaration.mapping.chunks.max_chunks = 0,
        }
        assert!(declaration.quote(None).is_err(), "axis {axis}");
    }
}

#[test]
fn complete_compact_policy_and_arithmetic_cannot_be_weakened_by_a_local_quote() {
    let prepared = fixture(0, true);
    let mut declaration = Declaration::new(&prepared);
    let valid = declaration.quote(None).unwrap();
    declaration.encoding_limits = None;
    assert!(declaration.quote(None).is_err());
    let mut declaration = Declaration::new(&prepared);
    declaration.encoding = UntrustedEncoding::ByteFallback;
    assert!(declaration.quote(None).is_err());
    let mut declaration = Declaration::new(&prepared);
    declaration.host.preparation_reserve_bytes = u64::MAX;
    assert!(declaration.quote(None).is_err());
    assert!(Int4SemanticSourceDocumentRequirements {
        preparation_bytes: u64::MAX, ..valid
    }.total_bytes().is_err());
}

#[test]
fn every_original_cancellation_cause_survives_the_private_safe_host_error_chain() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = document_error(Int4SemanticSourceDocumentError::Cancelled(cause));
        let HostedError::Int4(error) = error else { panic!("wrong host error"); };
        assert_eq!(error.to_string(), format!("{error:?}"));
        assert!(std::error::Error::source(&error).is_some());
        let Int4HostError::SemanticSourceDocument(error) = error else { panic!("lost semantic document cause"); };
        assert_eq!(error.cancellation(), Some(cause));
    }
}

#[test]
fn original_source_factory_vocabulary_and_result_cross_one_owned_blocking_boundary() {
    fn send<T: Send + 'static>() {}
    send::<DocumentInput>();
    send::<Arc<DocumentOwners>>();
    send::<Int4SemanticSourceDocumentRun>();
    let _serial = NlpEngine::execute_int4_semantic_source_document;
    let _team = NlpEngine::execute_int4_semantic_source_document_with_threads;
}
