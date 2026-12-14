//! Shared durable-host memory quotations and immutable summary lifetimes.
use super::*;
use crate::jobs::summary_document::{Int8SummaryDocumentJobMemoryLimits,
    tests::{config, limits}};
use std::time::Duration;

fn host() -> JobHostLimits {
    JobHostLimits { native: NativeLimits { context_tokens: 8192, allocator_reserve_bytes: 64 << 20,
        run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1_000_000,
            cleanup_reserve_bytes: 1 << 20 } },
        transport: PopulationReadLimits { max_stream_bytes: 8 << 20, max_lines: 100 },
        preparation_reserve_bytes: 1 << 30, io_reserve_bytes: 128 << 10,
        journal_reserve_bytes: 64 << 20, serialization_reserve_bytes: 16 << 20 }
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn hosted_summary_jobs_reuse_feature_independent_quotes_in_all_modes_and_input_lifetimes() {
    for mode in 0..3 {
        let config = config(mode); let job = limits(config); let host = host();
        for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
            let direct = Int8SummaryDocumentJobMemoryLimits {
                document: Int8SummaryDocumentMemoryLimits { context_tokens: host.native.context_tokens,
                    allocator_reserve_bytes: host.native.allocator_reserve_bytes,
                    preparation_reserve_bytes: host.preparation_reserve_bytes,
                    io_reserve_bytes: host.io_reserve_bytes, reduction_reserve_bytes: 64 << 20 },
                transport: host.transport, journal_reserve_bytes: host.journal_reserve_bytes,
                serialization_reserve_bytes: host.serialization_reserve_bytes,
            }.requirements(config, job, input).unwrap();
            let serial = int8_summary_document_job_requirements(config, job, host, input, 64 << 20, None, None).unwrap();
            assert_eq!(serial.document, direct.document);
            assert_eq!(serial.population_buffer_bytes, direct.population_buffer_bytes);
            assert_eq!(serial.population_buffer_bytes, host.required_buffer_bytes_for_input(job, input).unwrap());
            assert_eq!(serial.team_workspace_bytes, 0);
            assert_eq!(serial.document.max_output_bytes, config.max_result_bytes());
            let scheduled = int8_summary_document_job_requirements(config, job, host, input, 64 << 20,
                Some(prefill(4)), Some(2)).unwrap();
            assert_eq!(scheduled.document.input_bytes, serial.document.input_bytes);
            assert_eq!(scheduled.document.document_workspace_bytes, serial.document.document_workspace_bytes);
            assert_eq!(scheduled.document.output_reservation_bytes, serial.document.output_reservation_bytes);
            assert_eq!(scheduled.document.max_output_tokens, serial.document.max_output_tokens);
            assert_eq!(scheduled.total_bytes().unwrap() - serial.total_bytes().unwrap(),
                scheduled.document.workspace_bytes - serial.document.workspace_bytes + scheduled.team_workspace_bytes);
            assert!(scheduled.team_workspace_bytes > 0);
        }
    }
}

#[test]
fn retained_replay_saves_only_original_population_storage() {
    let config = config(2); let job = limits(config); let host = host();
    let complete = int8_summary_document_job_requirements(config, job, host,
        JobInputMemory::CompletePopulation, 64 << 20, None, None).unwrap();
    let retained = int8_summary_document_job_requirements(config, job, host,
        JobInputMemory::RetainedRecord, 64 << 20, None, None).unwrap();
    assert_eq!(complete.document.input_bytes - retained.document.input_bytes, 2 * job.max_snapshot_bytes);
    assert_eq!(complete.document.document_workspace_bytes, retained.document.document_workspace_bytes);
    assert_eq!(complete.document.output_reservation_bytes, retained.document.output_reservation_bytes);
    assert_eq!(complete.document.native, retained.document.native);
    assert!(retained.document.max_output_tokens > config.continuation_passes() as u64 * u64::from(config.budget.max_output_tokens));
}

#[test]
fn host_refuses_any_underfunded_resume_pool_or_incompatible_schedule_before_io() {
    for mode in 0..3 {
        let config = config(mode); let job = limits(config);
        let mut attempts = job; attempts.max_attempts += 1;
        assert!(int8_summary_document_job_requirements(config, attempts, host(),
            JobInputMemory::RetainedRecord, 64 << 20, None, None).is_err());
        let mut source_short = config; source_short.max_verification.max_scan_steps -= 1;
        assert!(int8_summary_document_job_requirements(source_short, job, host(),
            JobInputMemory::CompletePopulation, 64 << 20, None, None).is_err());
        let mut reduced_short = config;
        if mode == 0 { reduced_short.max_summary_scan_steps -= 1; }
        else { reduced_short.max_synthesis_verification.max_scan_steps -= 1; }
        assert!(int8_summary_document_job_requirements(reduced_short, job, host(),
            JobInputMemory::RetainedRecord, 64 << 20, None, None).is_err());
    }
    let config = config(2); let job = limits(config);
    for width in [0, 65] {
        assert!(int8_summary_document_job_requirements(config, job, host(),
            JobInputMemory::CompletePopulation, 64 << 20, None, Some(width)).is_err());
    }
    let mut short = prefill(4); short.max_extra_scratch_bytes -= 1;
    assert!(int8_summary_document_job_requirements(config, job, host(),
        JobInputMemory::CompletePopulation, 64 << 20, Some(short), None).is_err());
    let mut overflow = host(); overflow.preparation_reserve_bytes = u64::MAX;
    assert!(int8_summary_document_job_requirements(config, job, overflow,
        JobInputMemory::CompletePopulation, 64 << 20, None, None).is_err());
}

#[test]
fn cohort_job_host_prices_every_row_and_one_population_for_all_summary_modes() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    for mode in 0..3 {
        for rows in [1, 3, 8] {
            let mut config = config(mode); config.mapping.reduction.map_batch_chunks = rows;
            let job = limits(config); let host = host();
            let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
            for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
                let direct = Int8SummaryDocumentJobMemoryLimits {
                    document: Int8SummaryDocumentMemoryLimits { context_tokens: host.native.context_tokens,
                        allocator_reserve_bytes: host.native.allocator_reserve_bytes,
                        preparation_reserve_bytes: host.preparation_reserve_bytes,
                        io_reserve_bytes: host.io_reserve_bytes, reduction_reserve_bytes: 64 << 20 },
                    transport: host.transport, journal_reserve_bytes: host.journal_reserve_bytes,
                    serialization_reserve_bytes: host.serialization_reserve_bytes,
                }.cohort_requirements(config, job, input, selected).unwrap();
                let serial = cohort::int8_summary_document_cohort_job_requirements(config, job, host,
                    input, 64 << 20, selected, None).unwrap();
                let team = cohort::int8_summary_document_cohort_job_requirements(config, job, host,
                    input, 64 << 20, selected, Some(4)).unwrap();
                assert_eq!(serial.document, direct.document);
                assert_eq!(serial.cohort, direct.cohort);
                assert_eq!(serial.population_buffer_bytes, host.required_buffer_bytes_for_input(job, input).unwrap());
                assert_eq!(team.document, serial.document);
                assert_eq!(team.cohort, serial.cohort);
                assert_eq!(team.team_workspace_bytes, dispatch::int8_prefill_team_workspace_bytes(4, rows).unwrap());
                assert_eq!(team.total_bytes().unwrap() - serial.total_bytes().unwrap(), team.team_workspace_bytes);
                assert_eq!(serial.document.native, serial.cohort.native);
            }
        }
    }
}

#[test]
fn cohort_job_host_rejects_short_durable_result_caps_and_invalid_rows_before_io() {
    use crate::native_engine::constrained_int8::sparse::Int8JsonSparseLimits;
    let config = config(2); let job = limits(config);
    let selected = Int8JsonSparseLimits { max_rows_per_step: 4096 };
    let mut short = job; short.max_result_bytes = config.max_result_bytes() as usize;
    assert!(cohort::int8_summary_document_cohort_job_requirements(config, short, host(),
        JobInputMemory::RetainedRecord, 64 << 20, selected, Some(4)).is_err());
    for rows in [0, crate::native_engine::lmhead::NANBEIGE_VOCAB_SIZE + 1] {
        assert!(cohort::int8_summary_document_cohort_job_requirements(config, job, host(),
            JobInputMemory::CompletePopulation, 64 << 20,
            Int8JsonSparseLimits { max_rows_per_step: rows }, None).is_err());
    }
    for width in [0, 65] {
        assert!(cohort::int8_summary_document_cohort_job_requirements(config, job, host(),
            JobInputMemory::RetainedRecord, 64 << 20, selected, Some(width)).is_err());
    }
}
