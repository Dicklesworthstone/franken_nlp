//! Pure resident memory/admission checks using real pinned prepared documents.
//! Numerical parity and semantic quality remain model-present gates.
use super::*;
use std::time::Duration;
use crate::{
    batch::{BatchWork, source::quantized::semantic::document::tests as planning},
    hosted::source_semantic::{document::int8_semantic_summary_document_requirements,
        question::int8_semantic_question_document_requirements},
};

pub(crate) fn limits(planner: &Int8SemanticSourceDocumentBatchPlanner) -> CorpusLimits {
    let config = planner.config();
    let work = planner.limits().max_model_work;
    let line = config.source_bytes() + config.question_bytes() + 4096;
    let output = planner.max_result_bytes() as usize + 4096;
    CorpusLimits {
        native: NativeLimits { context_tokens: config.context_tokens(), allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        transport: BatchLimits { max_line_bytes: line, max_document_bytes: config.source_bytes(),
            max_output_line_bytes: output, max_output_bytes: output as u64 * 8,
            max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits },
            ..BatchLimits::default() },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 65_536,
    }
}
fn quote(planner: &Int8SemanticSourceDocumentBatchPlanner, limits: CorpusLimits,
    prefill: Option<Int8PrefillLimits>, width: Option<usize>) -> Result<Int8SourceSemanticCorpusRequirements, HostedError> {
    planner_requirements(planner, limits, 1 << 20, prefill, width)
}
fn prefill() -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: 2,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(2).unwrap() }
}

#[test]
fn all_complete_generation_modes_keep_one_native_and_one_document_frontier() {
    for (question, mode) in [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1)] {
        let planner = planning::fixture(question, mode, false);
        let limits = limits(&planner);
        let required = quote(&planner, limits, None, None).unwrap();
        let (native, workspace, preparation, output) = match planner.config() {
            Int8SemanticSourceDocumentConfig::Summary(config) => {
                let q = int8_semantic_summary_document_requirements(config, planner.options(),
                    planner.document_encoding(), planner.encoding_work_limits(),
                    Int8SemanticSummaryDocumentHostLimits { native: limits.native,
                        judge_planning: planner.judge_planning_limits(), review: planner.review_limits(),
                        preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes: 1 << 20 },
                    None, None).unwrap();
                (q.native, q.workspace_bytes, q.preparation_bytes, q.output_reservation_bytes)
            }
            Int8SemanticSourceDocumentConfig::Question(config) => {
                let q = int8_semantic_question_document_requirements(config, planner.options(),
                    planner.document_encoding(), planner.encoding_work_limits(),
                    Int8SemanticQuestionDocumentHostLimits { native: limits.native,
                        judge_planning: planner.judge_planning_limits(), review: planner.review_limits(),
                        preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes: 1 << 20 },
                    None, None).unwrap();
                (q.native, q.workspace_bytes, q.preparation_bytes, q.output_reservation_bytes)
            }
        };
        let declared = (planner.config().source_bytes() + planner.config().question_bytes()) as u64;
        let backup = (original_capacity_bound(planner.config().source_bytes()).unwrap()
            + original_capacity_bound(planner.config().question_bytes()).unwrap()) as u64;
        assert_eq!(required.native, native);
        assert_eq!(required.native_workspace_bytes, workspace);
        assert_eq!(required.preparation_bytes, preparation + backup + (backup - declared) + 4096);
        assert_eq!(required.input_bytes, required.preparation_bytes + limits.reservation_bytes().unwrap()
            - limits.preparation_reserve_bytes);
        assert_eq!(required.output_bytes, output);
        assert_eq!(required.total_bytes().unwrap(), native.kv_bytes + workspace + required.input_bytes + output);
    }
}

#[test]
fn serial_team_and_layer_major_quotes_preserve_the_same_complete_task_owners() {
    for question in [false, true] {
        let planner = planning::fixture(question, 1, true);
        let limits = limits(&planner);
        let cold = quote(&planner, limits, None, None).unwrap();
        let team = quote(&planner, limits, None, Some(2)).unwrap();
        let layer = quote(&planner, limits, Some(prefill()), None).unwrap();
        let both = quote(&planner, limits, Some(prefill()), Some(2)).unwrap();
        assert_eq!(cold.native, both.native);
        assert_eq!(cold.preparation_bytes, both.preparation_bytes);
        assert_eq!(cold.input_bytes, both.input_bytes);
        assert_eq!(cold.output_bytes, both.output_bytes);
        assert_eq!(cold.native_workspace_bytes, team.native_workspace_bytes);
        assert_eq!(layer.native_workspace_bytes - cold.native_workspace_bytes, prefill().validate().unwrap());
        assert_eq!(both.native_workspace_bytes, layer.native_workspace_bytes);
        assert_eq!(team.team_workspace_bytes, dispatch::int8_prefill_team_workspace_bytes(2, 1).unwrap());
        assert_eq!(both.team_workspace_bytes, dispatch::int8_prefill_team_workspace_bytes(2, 2).unwrap());
    }
}

#[test]
fn population_work_allowances_do_not_multiply_resident_memory_or_refresh_document_policy() {
    let planner = planning::fixture(true, 0, true);
    let mut limits = limits(&planner);
    let before = quote(&planner, limits, None, None).unwrap();
    let mut work = planner.limits();
    work.max_model_work = work.max_model_work.checked_add(work.max_model_work).unwrap();
    let mut encoding = work.max_encoding_work.unwrap();
    encoding.max_input_bytes *= 2; encoding.max_output_tokens *= 2;
    encoding.max_pair_checks *= 2; encoding.max_pair_bytes *= 2;
    work.max_encoding_work = Some(encoding);
    limits.transport.max_work = BatchWork { forward_positions: work.max_model_work.forward_positions,
        projected_logits: work.max_model_work.projected_logits };
    limits.transport.max_requests *= 2;
    let after = int8_source_semantic_document_corpus_requirements(planner.config(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), work, limits, 1 << 20, None, None).unwrap();
    assert_eq!(before, after);
    assert_ne!(work.max_encoding_work, planner.encoding_work_limits());
}

#[test]
fn impossible_transport_and_combined_work_are_refused_from_declarations_alone() {
    for question in [false, true] {
        let planner = planning::fixture(question, 0, false);
        for axis in 0..5 {
            let mut limits = limits(&planner);
            match axis {
                0 => limits.transport.max_document_bytes -= 1,
                1 => limits.transport.max_output_line_bytes = planner.max_result_bytes() as usize - 1,
                2 => limits.transport.max_work.forward_positions -= 1,
                3 => limits.transport.max_work.projected_logits -= 1,
                _ => limits.native.context_tokens -= 1,
            }
            assert!(quote(&planner, limits, None, None).is_err());
        }
        let mut work = planner.limits(); work.max_model_work.attention_pairs -= 1;
        assert!(int8_source_semantic_document_corpus_requirements(planner.config(), planner.options(),
            planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
            planner.encoding_work_limits(), work, limits(&planner), 1 << 20, None, None).is_err());
    }
}

#[test]
fn compact_population_requires_its_separate_complete_reservation_ceiling() {
    let planner = planning::fixture(false, 0, true);
    let limits = limits(&planner);
    for missing in [true, false] {
        let mut work = planner.limits();
        if missing { work.max_encoding_work = None; }
        else {
            let mut small = planner.encoding_work_limits().unwrap();
            small.max_pair_bytes -= 1;
            work.max_encoding_work = Some(small);
        }
        assert!(int8_source_semantic_document_corpus_requirements(planner.config(), planner.options(),
            planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
            planner.encoding_work_limits(), work, limits, 1 << 20, None, None).is_err());
    }
}

#[test]
fn admission_requires_the_actual_current_prepared_owner_and_complete_envelope() {
    for question in [false, true] {
        let planner = planning::fixture(question, 0, false);
        let limits = limits(&planner);
        let required = quote(&planner, limits, None, None).unwrap();
        let p = planning::prepared(&planner);
        let request = Int8SemanticSourceDocumentAdmission { prepared: &p,
            kv_reservation_bytes: required.native.kv_bytes };
        check_request(&planner, required, limits, required.native.kv_bytes,
            limits.transport.max_output_line_bytes as u64, &request).unwrap();
        let other = planning::fixture(question, 0, false);
        assert_eq!(check_request(&other, required, limits, required.native.kv_bytes,
            limits.transport.max_output_line_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        assert_eq!(check_request(&planner, required, limits, required.native.kv_bytes - 1,
            limits.transport.max_output_line_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        assert_eq!(check_request(&planner, required, limits, required.native.kv_bytes,
            p.max_result_bytes() - 1, &request).err().unwrap().fault.code, BatchCode::OutputLineLimit);
        let replacement = planning::prepared(&planner);
        assert_eq!(check_request(&planner, required, limits, required.native.kv_bytes,
            limits.transport.max_output_line_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        let request = Int8SemanticSourceDocumentAdmission { prepared: &replacement,
            kv_reservation_bytes: required.native.kv_bytes };
        check_request(&planner, required, limits, required.native.kv_bytes,
            limits.transport.max_output_line_bytes as u64, &request).unwrap();
    }
}

#[test]
fn one_byte_source_and_question_price_both_minimum_capacity_owners() {
    for question in [false, true] {
        let planner = planning::fixture(question, 0, false);
        let mut config = planner.config();
        match &mut config {
            Int8SemanticSourceDocumentConfig::Summary(c) => {
                c.mapping.chunks.max_input_bytes = 1; c.mapping.chunks.max_chunk_bytes = 1;
            }
            Int8SemanticSourceDocumentConfig::Question(c) => {
                c.mapping.chunks.max_input_bytes = 1; c.mapping.chunks.max_chunk_bytes = 1;
                c.max_question_bytes = 1;
            }
        }
        let mut limits = limits(&planner); limits.transport.max_document_bytes = 1;
        let required = int8_source_semantic_document_corpus_requirements(config, planner.options(),
            planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
            planner.encoding_work_limits(), planner.limits(), limits, 1 << 20, None, None).unwrap();
        let single_preparation = match config {
            Int8SemanticSourceDocumentConfig::Summary(c) =>
                int8_semantic_summary_document_requirements(c, planner.options(), planner.document_encoding(),
                    None, Int8SemanticSummaryDocumentHostLimits { native: limits.native,
                        judge_planning: planner.judge_planning_limits(), review: planner.review_limits(),
                        preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes: 1 << 20 },
                    None, None).unwrap().preparation_bytes,
            Int8SemanticSourceDocumentConfig::Question(c) =>
                int8_semantic_question_document_requirements(c, planner.options(), planner.document_encoding(),
                    None, Int8SemanticQuestionDocumentHostLimits { native: limits.native,
                        judge_planning: planner.judge_planning_limits(), review: planner.review_limits(),
                        preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes: 1 << 20 },
                    None, None).unwrap().preparation_bytes,
        };
        // Each byte has an 8-byte original and 8-byte active owner; the single
        // document quote already paid for one byte of the active owner.
        assert_eq!(required.preparation_bytes - single_preparation,
            4096 + if question { 30 } else { 15 });
    }
}
