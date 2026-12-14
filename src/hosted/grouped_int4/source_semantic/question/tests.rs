//! Pure admission, actual factory correspondence and public Send surfaces.
//! These definitions make no native parity, quality or performance claim.
use super::*;
use std::{io::Cursor, time::Duration};
use crate::{
    batch::{BatchLimits, BatchWork, source::grouped_int4::question::semantic::{
        Int4SemanticQuestionDocumentBatchPlanner, tests as question_fixture}},
    hosted::{RunLimits, RunControl},
};

pub(crate) fn limits(planner: &Int4SemanticQuestionDocumentBatchPlanner) -> CorpusLimits {
    let config = planner.config();
    let source = config.mapping.chunks.max_input_bytes;
    let output = planner.max_result_bytes() as usize + 4096;
    let work = planner.limits().max_model_work;
    CorpusLimits {
        native: NativeLimits { context_tokens: config.planning.max_context_tokens,
            allocator_reserve_bytes: 65_536, run: RunLimits { max_elapsed: Duration::from_secs(120),
                max_checkpoints: 1_000_000, cleanup_reserve_bytes: 65_536 } },
        transport: BatchLimits { max_line_bytes: source + config.max_question_bytes + 4096,
            max_document_bytes: source, max_output_line_bytes: output,
            max_output_bytes: output as u64 * 8,
            max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits },
            ..BatchLimits::default() },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 65_536,
    }
}
fn quote(planner: &Int4SemanticQuestionDocumentBatchPlanner, config: Int4QuestionDocumentBatchConfig,
    limits: CorpusLimits, threads: Option<usize>) -> Result<Int4SourceSemanticCorpusRequirements, HostedError> {
    int4_semantic_question_document_corpus_requirements(planner.group_width(), config, planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, 1 << 20, threads)
}

#[test]
fn dynamic_questions_keep_complete_original_and_active_copy_ownership_with_one_native_context() {
    for hierarchy in [false, true] { for compact in [false, true] {
        let planner = question_fixture::planner(hierarchy, compact, 2);
        let config = *planner.config();
        let limits = limits(&planner);
        let population = quote(&planner, config, limits, None).unwrap();
        let document = int4_semantic_question_document_requirements(planner.group_width(), config, planner.options(),
            planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
            planner.encoding_work_limits(), planner.limits(), Int4SemanticSourceDocumentHostLimits {
                native: limits.native, preparation_reserve_bytes: limits.preparation_reserve_bytes,
                reduction_reserve_bytes: 1 << 20 }, None).unwrap();
        let backup = original_capacity_bound(config.mapping.chunks.max_input_bytes).unwrap() as u64
            + original_capacity_bound(config.max_question_bytes).unwrap() as u64;
        let logical = (config.mapping.chunks.max_input_bytes + config.max_question_bytes) as u64;
        assert_eq!(population.native, document.native);
        assert_eq!(population.workspace_bytes, document.workspace_bytes);
        assert_eq!(population.preparation_bytes, document.preparation_bytes + backup + backup - logical + 4096);
        assert_eq!(population.input_bytes, population.preparation_bytes + limits.reservation_bytes().unwrap()
            - limits.preparation_reserve_bytes);
        assert_eq!(population.output_reservation_bytes, document.output_reservation_bytes);
        assert_eq!(population.total_bytes().unwrap(), population.native.kv_bytes + population.workspace_bytes
            + population.input_bytes + population.output_reservation_bytes);
        let prepared = question_fixture::prepare(&planner, question_fixture::FIRST);
        assert!(planner.retained_input_capacity_bytes().unwrap() <= backup * 2);
        assert_eq!(prepared.question_bytes(), question_fixture::FIRST.len());
    } }
}

#[test]
fn maximum_question_capacity_is_charged_without_allocating_private_text() {
    let planner = question_fixture::planner(true, true, 2);
    let mut small = *planner.config(); small.max_question_bytes = 128;
    let large = *planner.config();
    let smaller = quote(&planner, small, limits(&planner), None).unwrap();
    let larger = quote(&planner, large, limits(&planner), None).unwrap();
    assert_eq!(smaller.native, larger.native);
    assert_eq!(smaller.workspace_bytes, larger.workspace_bytes);
    assert_eq!(smaller.output_reservation_bytes, larger.output_reservation_bytes);
    assert!(larger.input_bytes > smaller.input_bytes);
    assert!(larger.preparation_bytes > smaller.preparation_bytes);
    assert_eq!(planner.retained_input_capacity_bytes().unwrap(), 0);
}

#[test]
fn record_count_and_attempt_allowances_do_not_multiply_native_or_document_memory() {
    let one = question_fixture::planner(false, true, 1);
    let many = question_fixture::planner(false, true, 2);
    let first = quote(&one, *one.config(), limits(&one), None).unwrap();
    let mut transport = limits(&many); transport.transport.max_requests *= 2;
    let second = quote(&many, *many.config(), transport, None).unwrap();
    assert_eq!(first, second);
    assert_ne!(one.limits().max_model_work, many.limits().max_model_work);
    assert_ne!(one.limits().max_encoding_work, many.limits().max_encoding_work);
}

#[test]
fn team_workspace_is_one_shared_peak_and_invalid_widths_refuse() {
    let planner = question_fixture::planner(true, true, 2);
    let serial = quote(&planner, *planner.config(), limits(&planner), None).unwrap();
    for width in [2, 4, 64] {
        let team = quote(&planner, *planner.config(), limits(&planner), Some(width)).unwrap();
        assert_eq!(serial.native, team.native);
        assert_eq!(serial.input_bytes, team.input_bytes);
        assert_eq!(serial.workspace_bytes, team.workspace_bytes);
        assert_eq!(serial.output_reservation_bytes, team.output_reservation_bytes);
        assert_eq!(team.team_workspace_bytes, int4_task_team_workspace_bytes(width, planner.group_width()).unwrap());
        assert_eq!(team.total_bytes().unwrap() - serial.total_bytes().unwrap(), team.team_workspace_bytes);
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(quote(&planner, *planner.config(), limits(&planner), Some(width)).is_err());
    }
}

#[test]
fn incomplete_envelopes_source_caps_and_native_work_refuse_before_private_io() {
    let planner = question_fixture::planner(false, false, 1);
    for axis in 0..8 {
        let mut limits = limits(&planner);
        match axis {
            0 => limits.transport.max_document_bytes -= 1,
            1 => limits.transport.max_line_bytes = planner.config().mapping.chunks.max_input_bytes
                + planner.config().max_question_bytes - 1,
            2 => limits.transport.max_output_line_bytes = planner.max_result_bytes() as usize - 1,
            3 => limits.transport.max_work.forward_positions -= 1,
            4 => limits.transport.max_work.projected_logits -= 1,
            5 => limits.native.context_tokens -= 1,
            6 => limits.preparation_reserve_bytes = 0,
            _ => limits.io_reserve_bytes = 0,
        }
        assert!(quote(&planner, *planner.config(), limits, None).is_err());
    }
    let mut config = *planner.config(); config.max_question_bytes = usize::MAX;
    assert!(quote(&planner, config, limits(&planner), None).is_err());
}

#[test]
fn complete_compact_allowance_cannot_be_omitted_or_renewed_per_record() {
    let planner = question_fixture::planner(true, true, 2);
    let mut work = planner.limits(); work.max_encoding_work = None;
    assert!(int4_semantic_question_document_corpus_requirements(planner.group_width(), *planner.config(),
        planner.options(), planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), work, limits(&planner), 1 << 20, None).is_err());
}

#[test]
fn public_corpus_apis_accept_owned_send_io_and_keep_control_outside_the_model() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Int4SemanticQuestionDocumentBatchPlanner>();
    let _serial = NlpEngine::corpus_int4_semantic_question_documents::<Cursor<Vec<u8>>, Vec<u8>>;
    let _team = NlpEngine::corpus_int4_semantic_question_documents_with_threads::<Cursor<Vec<u8>>, Vec<u8>>;
    let _control = std::mem::size_of::<RunControl>();
}
