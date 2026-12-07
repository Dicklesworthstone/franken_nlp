//! Pure durable admission with genuine pinned complete-document preparations.
//! These fixtures do not execute native weights or establish numerical parity.
use super::*;
use std::time::Duration;
use crate::{
    batch::{BatchLimits, BatchWork, source::quantized::semantic::document::tests as planning},
    hosted::corpus::source_semantic::document::int8_source_semantic_document_corpus_requirements,
    jobs::runner::source::semantic::document::tests as durable_fixtures,
};

fn limits(planner: &Int8SemanticSourceDocumentBatchPlanner) -> JobHostLimits {
    JobHostLimits {
        native: NativeLimits { context_tokens: planner.config().context_tokens(),
            allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                cleanup_reserve_bytes: 65_536 } },
        transport: PopulationReadLimits { max_stream_bytes: 16 << 20, max_lines: 100 },
        preparation_reserve_bytes: 128 << 20, io_reserve_bytes: 131_072,
        journal_reserve_bytes: 4 << 20, serialization_reserve_bytes: 4 << 20,
    }
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}
fn quote(factory: &Int8SemanticSourceDocumentJobPlanner, limits: JobHostLimits,
    input: JobInputMemory, prompt: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SourceSemanticDocumentJobRequirements, HostedJobError> {
    planner_requirements(factory.batch_planner(), limits, factory.job_limits(), input, 1 << 20, prompt, threads)
}
fn resident_quote(planner: &Int8SemanticSourceDocumentBatchPlanner, limits: JobHostLimits,
    prompt: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> crate::hosted::corpus::source_semantic::Int8SourceSemanticCorpusRequirements {
    let config = planner.config();
    let work = planner.limits().max_model_work;
    let output = planner.max_result_bytes() as usize + 4096;
    let resident = CorpusLimits { native: limits.native,
        transport: BatchLimits {
            max_line_bytes: config.source_bytes() + config.question_bytes() + 4096,
            max_document_bytes: config.source_bytes(), max_output_line_bytes: output,
            max_output_bytes: output as u64 * 8,
            max_work: BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits },
            ..BatchLimits::default() },
        preparation_reserve_bytes: limits.preparation_reserve_bytes, io_reserve_bytes: limits.io_reserve_bytes };
    int8_source_semantic_document_corpus_requirements(config, planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), resident, 1 << 20, prompt, threads).unwrap()
}

#[test]
fn every_generation_mode_keeps_the_complete_frontier_both_recipe_buffers_and_actual_input_owner() {
    for (question, mode) in [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1)] {
        for compact in [false, true] {
            let factory = durable_fixtures::fixture(question, mode, compact);
            let host = limits(factory.batch_planner());
            let job = factory.job_limits();
            for prompt in [None, Some(prefill(4))] { for threads in [None, Some(2)] {
                let resident = resident_quote(factory.batch_planner(), host, prompt, threads);
                for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
                    let required = quote(&factory, host, input, prompt, threads).unwrap();
                    assert_eq!(required.native, resident.native);
                    assert_eq!(required.native_workspace_bytes, resident.native_workspace_bytes);
                    assert_eq!(required.output_bytes, resident.output_bytes);
                    assert_eq!(required.team_workspace_bytes, resident.team_workspace_bytes);
                    assert_eq!(required.preparation_bytes, resident.preparation_bytes
                        + 2 * SOURCE_SEMANTIC_DOCUMENT_JOB_RECIPE_BYTES as u64);
                    assert_eq!(required.input_bytes - required.preparation_bytes,
                        host.required_buffer_bytes_for_input(job, input).unwrap() - host.preparation_reserve_bytes);
                    assert_eq!(required.total_bytes().unwrap(), required.native.kv_bytes
                        + required.native_workspace_bytes + required.input_bytes
                        + required.output_bytes + required.team_workspace_bytes);
                }
            } }
            let complete = quote(&factory, host, JobInputMemory::CompletePopulation, None, None).unwrap();
            let retained = quote(&factory, host, JobInputMemory::RetainedRecord, None, None).unwrap();
            assert_eq!(complete.input_bytes - retained.input_bytes, 2 * job.max_snapshot_bytes);
            assert_eq!(complete.preparation_bytes, retained.preparation_bytes);
            assert_eq!(complete.output_bytes, retained.output_bytes);
        }
    }
}

#[test]
fn public_quote_equals_the_physical_dispatcher_for_all_prompt_and_team_schedules() {
    for question in [false, true] {
        let factory = durable_fixtures::fixture(question, 1, true);
        let host = limits(factory.batch_planner());
        for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
            for prompt in [None, Some(prefill(1)), Some(prefill(7))] {
                for threads in [None, Some(2), Some(4)] {
                    let required = quote(&factory, host, input, prompt, threads).unwrap();
                    let dispatched = scored::quote(host, factory.job_limits(), input, required.native,
                        required.preparation_bytes - host.preparation_reserve_bytes,
                        0, prompt, threads).unwrap();
                    assert_eq!(dispatched.native, required.native);
                    assert_eq!(dispatched.input_bytes, required.input_bytes);
                    assert_eq!(dispatched.scratch_bytes, required.native_workspace_bytes);
                    assert_eq!(dispatched.worker_bytes, required.team_workspace_bytes);
                }
            }
        }
    }
}

#[test]
fn every_journal_axis_and_attempt_funding_are_checked_before_private_io() {
    for question in [false, true] {
        let factory = durable_fixtures::fixture(question, 1, false);
        let planner = factory.batch_planner();
        let host = limits(planner);
        for axis in 0..6 { for increase in [false, true] {
            let mut job = factory.job_limits();
            let value = match axis {
                0 => &mut job.max_work.model.forward_positions,
                1 => &mut job.max_work.model.projected_logits,
                2 => &mut job.max_work.model.attention_pairs,
                3 => &mut job.max_work.model.projections.dot_products,
                4 => &mut job.max_work.model.projections.multiply_accumulates,
                _ => &mut job.max_work.mask_node_visits,
            };
            if increase { *value += 1; } else { *value -= 1; }
            assert!(planner_requirements(planner, host, job, JobInputMemory::RetainedRecord,
                1 << 20, None, None).is_err(), "axis {axis}, increase {increase}");
        } }
        let mut more_attempts = factory.job_limits(); more_attempts.max_attempts += 1;
        assert!(planner_requirements(planner, host, more_attempts, JobInputMemory::RetainedRecord,
            1 << 20, None, None).is_err());
        let mut input = factory.job_limits();
        input.max_input_bytes_per_item = planner.config().source_bytes()
            + planner.config().question_bytes() - 1;
        assert!(planner_requirements(planner, host, input, JobInputMemory::CompletePopulation,
            1 << 20, None, None).is_err());
        let mut output = factory.job_limits(); output.max_result_bytes = planner.max_result_bytes() as usize - 1;
        assert!(planner_requirements(planner, host, output, JobInputMemory::RetainedRecord,
            1 << 20, None, None).is_err());
        let mut id = factory.job_limits(); id.max_id_bytes = 257;
        assert!(planner_requirements(planner, host, id, JobInputMemory::RetainedRecord,
            1 << 20, None, None).is_err());
    }
}

#[test]
fn compact_document_work_and_invocation_reservations_cannot_be_interchanged() {
    for question in [false, true] {
        let factory = durable_fixtures::fixture(question, 0, true);
        let planner = factory.batch_planner();
        let host = limits(planner);
        for axis in 0..5 {
            let mut work = planner.limits();
            if axis == 4 { work.max_encoding_work = None; }
            else {
                let mut short = planner.encoding_work_limits().unwrap();
                match axis {
                    0 => short.max_input_bytes -= 1,
                    1 => short.max_output_tokens -= 1,
                    2 => short.max_pair_checks -= 1,
                    _ => short.max_pair_bytes -= 1,
                }
                work.max_encoding_work = Some(short);
            }
            assert!(int8_source_semantic_document_job_requirements(planner.config(), planner.options(),
                planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
                planner.encoding_work_limits(), work, host, factory.job_limits(),
                JobInputMemory::RetainedRecord, 1 << 20, None, None).is_err());
        }
        let work = planner.limits();
        assert!(int8_source_semantic_document_job_requirements(planner.config(), planner.options(),
            planner.judge_planning_limits(), planner.review_limits(), &UntrustedEncoding::ByteFallback,
            planner.encoding_work_limits(), work, host, factory.job_limits(),
            JobInputMemory::RetainedRecord, 1 << 20, None, None).is_err());
    }
}

#[test]
fn incomplete_native_and_storage_owners_refuse_before_population_ingestion() {
    let factory = durable_fixtures::fixture(true, 1, false);
    for axis in 0..5 {
        let mut host = limits(factory.batch_planner());
        match axis {
            0 => host.native.context_tokens -= 1,
            1 => host.preparation_reserve_bytes = 0,
            2 => host.journal_reserve_bytes = 0,
            3 => host.serialization_reserve_bytes = u64::MAX,
            _ => host.io_reserve_bytes = 0,
        }
        assert!(quote(&factory, host, JobInputMemory::RetainedRecord, None, None).is_err(), "axis {axis}");
    }
    let host = limits(factory.batch_planner());
    let mut short = prefill(4); short.max_extra_scratch_bytes -= 1;
    assert!(quote(&factory, host, JobInputMemory::CompletePopulation, Some(short), None).is_err());
    assert!(quote(&factory, host, JobInputMemory::RetainedRecord, None, Some(1)).is_err());
}

#[test]
fn admission_requires_the_same_current_preparation_full_kv_and_combined_result() {
    for question in [false, true] {
        let factory = durable_fixtures::fixture(question, 0, false);
        let planner = factory.batch_planner();
        let host = limits(planner);
        let job = factory.job_limits();
        let required = quote(&factory, host, JobInputMemory::RetainedRecord, None, None).unwrap();
        let p = planning::prepared(planner);
        let request = Int8SemanticSourceDocumentAdmission { prepared: &p,
            kv_reservation_bytes: required.native.kv_bytes };
        check_request(planner, required, job, required.native.kv_bytes,
            job.max_result_bytes as u64, &request).unwrap();
        let other = durable_fixtures::fixture(question, 0, false);
        assert_eq!(check_request(other.batch_planner(), required, job, required.native.kv_bytes,
            job.max_result_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        assert_eq!(check_request(planner, required, job, required.native.kv_bytes - 1,
            job.max_result_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        assert_eq!(check_request(planner, required, job, required.native.kv_bytes,
            p.max_result_bytes() - 1, &request).err().unwrap().fault.code, BatchCode::OutputLineLimit);
        let mut short = job; short.max_input_bytes_per_item = p.source_bytes() + p.question_bytes() - 1;
        assert_eq!(check_request(planner, required, short, required.native.kv_bytes,
            job.max_result_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        let replacement = planning::prepared(planner);
        assert_eq!(check_request(planner, required, job, required.native.kv_bytes,
            job.max_result_bytes as u64, &request).err().unwrap().fault.code, BatchCode::Admission);
        let request = Int8SemanticSourceDocumentAdmission { prepared: &replacement,
            kv_reservation_bytes: required.native.kv_bytes };
        check_request(planner, required, job, required.native.kv_bytes,
            job.max_result_bytes as u64, &request).unwrap();
    }
}

#[test]
fn actual_original_owner_remains_reachable_through_retained_private_recipe() {
    for question in [false, true] {
        let factory = durable_fixtures::fixture(question, 0, false);
        let prepared = planning::prepared(factory.batch_planner());
        let weak = Arc::downgrade(&prepared);
        let retained = factory.retain_recipe();
        drop(prepared);
        drop(factory);
        assert!(weak.upgrade().is_some());
        drop(retained);
        assert!(weak.upgrade().is_none());
    }
}

#[test]
fn actual_compiler_output_and_recipe_owners_cross_the_owned_job_boundary() {
    fn send<T: Send + 'static>() {}
    send::<DocumentJob>();
    send::<Int8SemanticSourceDocumentJobPlanner>();
    send::<Arc<Assets>>();
    let _ = NlpEngine::job_int8_semantic_source_documents::<std::io::Cursor<Vec<u8>>>;
    let _ = NlpEngine::job_int8_semantic_source_documents_scheduled::<std::io::Cursor<Vec<u8>>>;
}
