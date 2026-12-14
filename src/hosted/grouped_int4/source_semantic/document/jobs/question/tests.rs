//! Pure admission and genuine source/question preparation ownership. These
//! definitions do not run native inference, worker teams or storage IO.
use super::*;
use std::{io::Cursor, time::Duration};
use crate::{
    batch::{BatchLimits, BatchWork, source::grouped_int4::question::semantic::tests as resident},
    hosted::corpus::CorpusLimits,
    jobs::{JobWork, population::PopulationReadLimits,
        runner::source::grouped_int4::semantic::question_document::tests as durable_fixtures},
};

fn limits(planner: &Int4SemanticQuestionDocumentBatchPlanner) -> JobHostLimits {
    JobHostLimits {
        native: NativeLimits { context_tokens: planner.config().planning.max_context_tokens,
            allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        transport: PopulationReadLimits { max_stream_bytes: 16 << 20, max_lines: 100 },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 131_072,
        journal_reserve_bytes: 4 << 20, serialization_reserve_bytes: 4 << 20,
    }
}
fn quote(planner: &Int4SemanticQuestionDocumentJobPlanner, host: JobHostLimits,
    input: JobInputMemory, threads: Option<usize>) -> Int4SemanticSourceDocumentJobRequirements {
    planner_requirements(planner.batch_planner(), host, planner.job_limits(), input, 1 << 20, threads).unwrap()
}
fn resident_quote(planner: &Int4SemanticQuestionDocumentBatchPlanner, host: JobHostLimits,
    threads: Option<usize>) -> Int4SourceSemanticCorpusRequirements {
    let config = *planner.config();
    let work = planner.limits().max_model_work;
    let output = planner.max_result_bytes() as usize + 4096;
    let limits = CorpusLimits { native: host.native, transport: BatchLimits {
        max_line_bytes: config.mapping.chunks.max_input_bytes + config.max_question_bytes + 4096,
        max_document_bytes: config.mapping.chunks.max_input_bytes,
        max_output_line_bytes: output, max_output_bytes: output as u64 * 8,
        max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits },
        ..BatchLimits::default() }, preparation_reserve_bytes: host.preparation_reserve_bytes,
        io_reserve_bytes: host.io_reserve_bytes };
    crate::hosted::int4_semantic_question_document_corpus_requirements(planner.group_width(), config,
        planner.options(), planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, 1 << 20, threads).unwrap()
}

#[test]
fn both_modes_price_originals_active_copies_recipe_owners_and_exact_storage_lifetime() {
    for hierarchy in [false, true] { for compact in [false, true] {
        let planner = durable_fixtures::fixture(hierarchy, compact);
        let host = limits(planner.batch_planner());
        for threads in [None, Some(2), Some(4)] {
            let corpus = resident_quote(planner.batch_planner(), host, threads);
            for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
                let required = quote(&planner, host, input, threads);
                assert_eq!(required.native, corpus.native);
                assert_eq!(required.workspace_bytes, corpus.workspace_bytes);
                assert_eq!(required.output_reservation_bytes, corpus.output_reservation_bytes);
                assert_eq!(required.team_workspace_bytes, corpus.team_workspace_bytes);
                assert_eq!(required.preparation_bytes, corpus.preparation_bytes
                    + 3 * INT4_SEMANTIC_QUESTION_DOCUMENT_JOB_RECIPE_BYTES as u64);
                assert_eq!(required.input_bytes - required.preparation_bytes,
                    host.required_buffer_bytes_for_input(planner.job_limits(), input).unwrap()
                        - host.preparation_reserve_bytes);
                assert_eq!(required.total_bytes().unwrap(), required.native.kv_bytes + required.workspace_bytes
                    + required.input_bytes + required.output_reservation_bytes + required.team_workspace_bytes);
            }
        }
        let complete = quote(&planner, host, JobInputMemory::CompletePopulation, None);
        let retained = quote(&planner, host, JobInputMemory::RetainedRecord, None);
        assert_eq!(complete.input_bytes - retained.input_bytes, 2 * planner.job_limits().max_snapshot_bytes);
        assert_eq!(complete.preparation_bytes, retained.preparation_bytes);
        assert_eq!(complete.output_reservation_bytes, retained.output_reservation_bytes);
    } }
}

#[test]
fn all_journal_axes_private_input_sum_and_unfunded_attempts_refuse_before_model_io() {
    let planner = durable_fixtures::fixture(true, true);
    let compiler = planner.batch_planner();
    let host = limits(compiler);
    let run = |config, work, job, review| int4_semantic_question_document_job_requirements(
        compiler.group_width(), config, compiler.options(), compiler.judge_planning_limits(),
        review, compiler.document_encoding(), compiler.encoding_work_limits(), work,
        host, job, JobInputMemory::RetainedRecord, 1 << 20, Some(2));
    for selected in 0..6 {
        let mut job = planner.job_limits();
        let mut model = job.max_work.int4_model_work();
        match selected { 0 => model.forward_positions -= 1, 1 => model.projected_logits -= 1,
            2 => model.attention_pairs -= 1, 3 => model.projections.dot_products -= 1,
            4 => model.projections.multiply_accumulates -= 1, _ => job.max_work.mask_node_visits -= 1 }
        job.max_work = JobWork::from_int4(model, job.max_work.mask_node_visits);
        assert!(run(*compiler.config(), compiler.limits(), job, compiler.review_limits()).is_err());
    }
    let mut job = planner.job_limits();
    job.max_input_bytes_per_item = compiler.config().mapping.chunks.max_input_bytes
        + compiler.config().max_question_bytes - 1;
    assert!(run(*compiler.config(), compiler.limits(), job, compiler.review_limits()).is_err());
    let mut job = planner.job_limits(); job.max_attempts += 1;
    assert!(run(*compiler.config(), compiler.limits(), job, compiler.review_limits()).is_err());
    let mut work = compiler.limits(); work.max_encoding_work = None;
    assert!(run(*compiler.config(), work, planner.job_limits(), compiler.review_limits()).is_err());
    let mut review = compiler.review_limits(); review.chunks.max_input_bytes = 1;
    assert!(run(*compiler.config(), compiler.limits(), planner.job_limits(), review).is_err());
    let mut config = *compiler.config(); config.synthesis = None;
    assert!(run(config, compiler.limits(), planner.job_limits(), compiler.review_limits()).is_err());
}

#[test]
fn current_original_question_owner_full_output_and_combined_native_geometry_are_required() {
    for hierarchy in [false, true] {
        let planner = durable_fixtures::fixture(hierarchy, true);
        let compiler = planner.batch_planner();
        let required = quote(&planner, limits(compiler), JobInputMemory::RetainedRecord, Some(2));
        let prepared = resident::prepare(compiler, resident::FIRST);
        let request = Int4SemanticSourceDocumentAdmission {
            prepared: &prepared, kv_reservation_bytes: required.native.kv_bytes };
        check_request(compiler, required, planner.job_limits(), &request).unwrap();
        let foreign = durable_fixtures::fixture(hierarchy, true);
        assert_eq!(check_request(foreign.batch_planner(), required, planner.job_limits(), &request)
            .err().unwrap().fault.code, BatchCode::Admission);
        let mut short = required; short.native.kv_bytes -= 1;
        assert_eq!(check_request(compiler, short, planner.job_limits(), &request)
            .err().unwrap().fault.code, BatchCode::Admission);
        let mut short = required; short.output_reservation_bytes = prepared.max_result_bytes() - 1;
        assert_eq!(check_request(compiler, short, planner.job_limits(), &request)
            .err().unwrap().fault.code, BatchCode::OutputLineLimit);
        let mut short = planner.job_limits(); short.max_work.mask_node_visits = prepared.reserved_mask_visits() - 1;
        assert_eq!(check_request(compiler, required, short, &request)
            .err().unwrap().fault.code, BatchCode::Admission);
        let mut short = planner.job_limits();
        short.max_input_bytes_per_item = prepared.source_bytes() + prepared.question_bytes() - 1;
        assert!(short.max_input_bytes_per_item >= prepared.source_bytes());
        assert!(short.max_input_bytes_per_item >= prepared.question_bytes());
        assert_eq!(check_request(compiler, required, short, &request)
            .err().unwrap().fault.code, BatchCode::Admission);
        let next = resident::prepare(compiler, resident::SECOND);
        assert_eq!(check_request(compiler, required, planner.job_limits(), &request)
            .err().unwrap().fault.code, BatchCode::Admission);
        check_request(compiler, required, planner.job_limits(), &Int4SemanticSourceDocumentAdmission {
            prepared: &next, kv_reservation_bytes: required.native.kv_bytes }).unwrap();
    }
}

#[test]
fn one_physical_team_peak_is_independent_of_durable_population_storage() {
    let planner = durable_fixtures::fixture(true, true);
    let host = limits(planner.batch_planner());
    let serial = quote(&planner, host, JobInputMemory::RetainedRecord, None);
    for width in [2, 4, 64] {
        let team = quote(&planner, host, JobInputMemory::RetainedRecord, Some(width));
        assert_eq!(team.native, serial.native);
        assert_eq!(team.input_bytes, serial.input_bytes);
        assert_eq!(team.workspace_bytes, serial.workspace_bytes);
        assert_eq!(team.output_reservation_bytes, serial.output_reservation_bytes);
        assert_eq!(team.team_workspace_bytes,
            int4_task_team_workspace_bytes(width, planner.batch_planner().group_width()).unwrap());
        assert_eq!(team.total_bytes().unwrap() - serial.total_bytes().unwrap(), team.team_workspace_bytes);
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(planner_requirements(planner.batch_planner(), host, planner.job_limits(),
            JobInputMemory::RetainedRecord, 1 << 20, Some(width)).is_err());
    }
}

#[test]
fn public_job_apis_accept_owned_send_input() {
    let _serial = NlpEngine::job_int4_semantic_question_documents::<Cursor<Vec<u8>>>;
    let _team = NlpEngine::job_int4_semantic_question_documents_with_threads::<Cursor<Vec<u8>>>;
}
