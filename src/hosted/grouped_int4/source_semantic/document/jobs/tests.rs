//! Pure admission and genuine pinned preparation ownership. These fixtures
//! perform no native inference and make no runtime or numerical-parity claim.
use super::*;
use std::time::Duration;
use crate::{
    batch::{BatchLimits, BatchWork,
        source::grouped_int4::document::semantic::corpus::tests as resident},
    hosted::corpus::CorpusLimits,
    jobs::{JobWork, population::PopulationReadLimits,
        runner::source::grouped_int4::semantic::document::tests as durable_fixtures},
};

fn limits(planner: &Int4SemanticSourceDocumentBatchPlanner) -> JobHostLimits {
    JobHostLimits {
        native: NativeLimits { context_tokens: planner.factory().planning_limits().max_context_tokens,
            allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        transport: PopulationReadLimits { max_stream_bytes: 16 << 20, max_lines: 100 },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 131_072,
        journal_reserve_bytes: 4 << 20, serialization_reserve_bytes: 4 << 20,
    }
}
fn quote(planner: &Int4SemanticSourceDocumentJobPlanner, host: JobHostLimits,
    input: JobInputMemory, threads: Option<usize>) -> Int4SemanticSourceDocumentJobRequirements {
    planner_requirements(planner.batch_planner(), host, planner.job_limits(), input, 1 << 20, threads).unwrap()
}
fn resident_quote(planner: &Int4SemanticSourceDocumentBatchPlanner, host: JobHostLimits,
    threads: Option<usize>) -> Int4SourceSemanticCorpusRequirements {
    let factory = planner.factory();
    let work = planner.limits().max_model_work;
    let output = planner.max_result_bytes() as usize + 4096;
    let limits = CorpusLimits { native: host.native, transport: BatchLimits {
        max_line_bytes: factory.document_limits().chunks.max_input_bytes + 4096,
        max_document_bytes: factory.document_limits().chunks.max_input_bytes,
        max_output_line_bytes: output, max_output_bytes: output as u64 * 8,
        max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits },
        ..BatchLimits::default() }, preparation_reserve_bytes: host.preparation_reserve_bytes,
        io_reserve_bytes: host.io_reserve_bytes };
    super::super::corpus::int4_source_semantic_document_corpus_requirements(factory.group_width(), factory.task(),
        factory.task_budget(), factory.planning_limits(), factory.document_limits(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, 1 << 20, threads).unwrap()
}

#[test]
fn all_five_modes_retain_full_frontier_two_recipe_buffers_and_storage_owners() {
    for mode in 0..5 { for compact in [false, true] {
        let factory = durable_fixtures::fixture(mode, compact);
        let host = limits(factory.batch_planner());
        for threads in [None, Some(2), Some(4)] {
            let corpus = resident_quote(factory.batch_planner(), host, threads);
            for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
                let required = quote(&factory, host, input, threads);
                assert_eq!(required.native, corpus.native);
                assert_eq!(required.workspace_bytes, corpus.workspace_bytes);
                assert_eq!(required.output_reservation_bytes, corpus.output_reservation_bytes);
                assert_eq!(required.team_workspace_bytes, corpus.team_workspace_bytes);
                assert_eq!(required.preparation_bytes, corpus.preparation_bytes
                    + 2 * INT4_SEMANTIC_SOURCE_DOCUMENT_JOB_RECIPE_BYTES as u64);
                assert_eq!(required.input_bytes - required.preparation_bytes,
                    host.required_buffer_bytes_for_input(factory.job_limits(), input).unwrap()
                        - host.preparation_reserve_bytes);
                assert_eq!(required.total_bytes().unwrap(), required.native.kv_bytes + required.workspace_bytes
                    + required.input_bytes + required.output_reservation_bytes + required.team_workspace_bytes);
            }
        }
        let complete = quote(&factory, host, JobInputMemory::CompletePopulation, None);
        let retained = quote(&factory, host, JobInputMemory::RetainedRecord, None);
        assert_eq!(complete.input_bytes - retained.input_bytes, 2 * factory.job_limits().max_snapshot_bytes);
        assert_eq!(complete.preparation_bytes, retained.preparation_bytes);
        assert_eq!(complete.output_reservation_bytes, retained.output_reservation_bytes);
    } }
}

#[test]
fn pre_model_declaration_rejects_renewed_source_work_and_unfunded_attempts() {
    let planner = durable_fixtures::fixture(0, true);
    let compiler = planner.batch_planner();
    let factory = compiler.factory();
    let host = limits(compiler);
    let run = |source, work, job, review| int4_semantic_source_document_job_requirements(
        factory.group_width(), factory.task(), factory.task_budget(), factory.planning_limits(),
        factory.document_limits(), source, compiler.options(), compiler.judge_planning_limits(),
        review, compiler.document_encoding(), compiler.encoding_work_limits(), work,
        host, job, JobInputMemory::RetainedRecord, 1 << 20, Some(2));
    for selected in 0..6 {
        let mut job = planner.job_limits();
        let mut model = job.max_work.int4_model_work();
        match selected { 0 => model.forward_positions -= 1, 1 => model.projected_logits -= 1,
            2 => model.attention_pairs -= 1, 3 => model.projections.dot_products -= 1,
            4 => model.projections.multiply_accumulates -= 1, _ => job.max_work.mask_node_visits -= 1 }
        job.max_work = JobWork::from_int4(model, job.max_work.mask_node_visits);
        assert!(run(factory.run_limits(), compiler.limits(), job, compiler.review_limits()).is_err());
    }
    let mut source = factory.run_limits(); source.max_model_work.attention_pairs -= 1;
    assert!(run(source, compiler.limits(), planner.job_limits(), compiler.review_limits()).is_err());
    let mut source = factory.run_limits(); source.max_summary_scan_steps -= 1;
    assert!(run(source, compiler.limits(), planner.job_limits(), compiler.review_limits()).is_err());
    let mut job = planner.job_limits(); job.max_attempts += 1;
    assert!(run(factory.run_limits(), compiler.limits(), job, compiler.review_limits()).is_err());
    let mut work = compiler.limits(); work.max_encoding_work = None;
    assert!(run(factory.run_limits(), work, planner.job_limits(), compiler.review_limits()).is_err());
    let mut review = compiler.review_limits(); review.chunks.max_input_bytes = 1;
    assert!(run(factory.run_limits(), compiler.limits(), planner.job_limits(), review).is_err());
}

#[test]
fn actual_original_owner_combined_output_and_native_geometry_are_required_at_admission() {
    for mode in 0..5 {
        let planner = durable_fixtures::fixture(mode, true);
        let compiler = planner.batch_planner();
        let required = quote(&planner, limits(compiler), JobInputMemory::RetainedRecord, Some(2));
        let prepared = resident::prepare(compiler, "Alice met Bob. Carol met Dave.");
        let request = Int4SemanticSourceDocumentAdmission {
            prepared: &prepared, kv_reservation_bytes: required.native.kv_bytes };
        check_request(compiler, required, planner.job_limits(), &request).unwrap();
        let foreign = durable_fixtures::fixture(mode, true);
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
    }
}
