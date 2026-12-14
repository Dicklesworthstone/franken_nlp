//! Pure complete-document peak and transport admission. Native numerical and
//! semantic behavior remain model-present validation gates.
use super::*;
use std::time::Duration;
use crate::batch::{BatchLimits, BatchWork,
    source::grouped_int4::document::semantic::corpus::tests::planner};

pub(crate) fn limits(planner: &Int4SemanticSourceDocumentBatchPlanner) -> CorpusLimits {
    let factory = planner.factory();
    let source = factory.document_limits().chunks.max_input_bytes;
    let output = planner.max_result_bytes() as usize + 4096;
    let work = planner.limits().max_model_work;
    CorpusLimits {
        native: NativeLimits { context_tokens: factory.planning_limits().max_context_tokens,
            allocator_reserve_bytes: 65_536, run: RunLimits { max_elapsed: Duration::from_secs(120),
                max_checkpoints: 1_000_000, cleanup_reserve_bytes: 65_536 } },
        transport: BatchLimits { max_line_bytes: source + 4096, max_document_bytes: source,
            max_output_line_bytes: output, max_output_bytes: output as u64 * 8,
            max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits },
            ..BatchLimits::default() },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 65_536,
    }
}

#[test]
fn every_complete_document_mode_keeps_one_native_cache_and_original_source_frontier() {
    for mode in 0..5 { for compact in [false, true] {
        let planner = planner(mode, compact, 2);
        let limits = limits(&planner);
        let factory = planner.factory();
        let population = planner_requirements(&planner, limits, 1 << 20, None).unwrap();
        let document = int4_semantic_source_document_requirements(factory.group_width(), factory.task(),
            factory.task_budget(), factory.planning_limits(), factory.document_limits(), planner.options(),
            planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
            planner.encoding_work_limits(), Int4SemanticSourceDocumentHostLimits { native: limits.native,
                preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes: 1 << 20 }, None).unwrap();
        let bytes = factory.document_limits().chunks.max_input_bytes as u64;
        let backup = original_capacity_bound(bytes as usize).unwrap() as u64;
        assert_eq!(population.native, document.native);
        assert_eq!(population.workspace_bytes, document.workspace_bytes);
        assert_eq!(population.preparation_bytes, document.preparation_bytes + backup + (backup - bytes) + 4096);
        assert_eq!(population.input_bytes, population.preparation_bytes + limits.reservation_bytes().unwrap()
            - limits.preparation_reserve_bytes);
        assert_eq!(population.output_reservation_bytes, document.output_reservation_bytes);
        assert_eq!(population.total_bytes().unwrap(), population.native.kv_bytes + population.workspace_bytes
            + population.input_bytes + population.output_reservation_bytes);
    } }
}

#[test]
fn fixed_team_scratch_is_shared_by_all_records_and_reviews() {
    let planner = planner(4, true, 2);
    let limits = limits(&planner);
    let serial = planner_requirements(&planner, limits, 1 << 20, None).unwrap();
    for width in [2, 4, 64] {
        let team = planner_requirements(&planner, limits, 1 << 20, Some(width)).unwrap();
        assert_eq!(team.native, serial.native);
        assert_eq!(team.workspace_bytes, serial.workspace_bytes);
        assert_eq!(team.preparation_bytes, serial.preparation_bytes);
        assert_eq!(team.input_bytes, serial.input_bytes);
        assert_eq!(team.output_reservation_bytes, serial.output_reservation_bytes);
        assert_eq!(team.team_workspace_bytes,
            int4_task_team_workspace_bytes(width, planner.factory().group_width()).unwrap());
        assert_eq!(team.total_bytes().unwrap() - serial.total_bytes().unwrap(), team.team_workspace_bytes);
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(planner_requirements(&planner, limits, 1 << 20, Some(width)).is_err());
    }
}

#[test]
fn larger_population_allowances_do_not_multiply_the_resident_frontier() {
    let first = planner(4, true, 1);
    let second = planner(4, true, 2);
    let one = planner_requirements(&first, limits(&first), 1 << 20, None).unwrap();
    let mut many_limits = limits(&second);
    many_limits.transport.max_requests *= 2;
    let many = planner_requirements(&second, many_limits, 1 << 20, None).unwrap();
    assert_eq!(one, many);
    assert_ne!(first.limits().max_model_work, second.limits().max_model_work);
    assert_ne!(first.limits().max_encoding_work, second.limits().max_encoding_work);
}

#[test]
fn impossible_transport_context_and_complete_work_refuse_before_private_io() {
    let planner = planner(3, false, 1);
    for axis in 0..7 {
        let mut limits = limits(&planner);
        match axis {
            0 => limits.transport.max_document_bytes -= 1,
            1 => limits.transport.max_output_line_bytes = planner.max_result_bytes() as usize - 1,
            2 => limits.transport.max_work.forward_positions -= 1,
            3 => limits.transport.max_work.projected_logits -= 1,
            4 => limits.native.context_tokens -= 1,
            5 => limits.preparation_reserve_bytes = 0,
            _ => limits.io_reserve_bytes = 0,
        }
        assert!(planner_requirements(&planner, limits, 1 << 20, None).is_err());
    }
}

#[test]
fn no_population_can_silently_renew_a_missing_compact_allowance() {
    let planner = planner(2, true, 1);
    let factory = planner.factory();
    let mut work = planner.limits();
    work.max_encoding_work = None;
    assert!(int4_source_semantic_document_corpus_requirements(factory.group_width(), factory.task(),
        factory.task_budget(), factory.planning_limits(), factory.document_limits(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), work, limits(&planner), 1 << 20, None).is_err());
}
