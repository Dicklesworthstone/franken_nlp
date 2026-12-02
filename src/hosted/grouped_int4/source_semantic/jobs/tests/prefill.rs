//! Prompt scratch is physical admission, never new durable work authority.
use super::*;

#[test]
fn packed_jobs_price_one_peak_workspace_and_one_team_across_all_pending_reviews() {
    for answer in [false, true] { for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
        let (mut config, job, host) = fixture(answer);
        for statements in [3, 64] {
            config.options.limits.max_statements = statements;
            let base = quote(&config, job, host, input, None).unwrap();
            assert_eq!(quote_with_prefill(&config, job, host, input, None, None).unwrap(), base);
            for rows in [1, 3, 64] {
                let schedule = prefill(rows); let packed = schedule.validate().unwrap();
                for threads in [None, Some(2), Some(4), Some(64)] {
                    let required = quote_with_prefill(&config, job, host, input, threads, Some(schedule)).unwrap();
                    let workers = threads.map(|threads|
                        int4_chat_prefill_team_workspace_bytes(threads, WIDTH, rows).unwrap()).unwrap_or(0);
                    assert_eq!(required.native, base.native);
                    assert_eq!(required.workspace_bytes, base.workspace_bytes + packed);
                    assert_eq!(required.preparation_bytes, base.preparation_bytes);
                    assert_eq!(required.input_bytes, base.input_bytes);
                    assert_eq!(required.output_reservation_bytes, base.output_reservation_bytes);
                    assert_eq!(required.team_workspace_bytes, workers);
                    assert_eq!(required.total_bytes().unwrap(), base.total_bytes().unwrap() + packed + workers);
                    let mut generous = schedule; generous.max_extra_scratch_bytes = u64::MAX;
                    assert_eq!(quote_with_prefill(&config, job, host, input, threads, Some(generous)).unwrap(), required);
                }
            }
        }
    } }
}

#[test]
fn invalid_or_short_prompt_admission_cannot_be_absorbed_by_large_job_reservations() {
    let (config, job, host) = fixture(false);
    let good = prefill(3);
    for bad in [Int4PrefillLimits { max_batch_rows: 0, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_batch_rows: 65, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_extra_scratch_bytes: good.max_extra_scratch_bytes - 1, ..good }] {
        for threads in [None, Some(4)] {
            assert!(quote_with_prefill(&config, job, host, JobInputMemory::RetainedRecord, threads, Some(bad)).is_err());
        }
    }
    for threads in [0, 1, 65, usize::MAX] {
        assert!(quote_with_prefill(&config, job, host, JobInputMemory::RetainedRecord,
            Some(threads), Some(good)).is_err());
    }
}

#[test]
fn dynamic_job_admission_requires_the_exact_new_physical_workspace() {
    for answer in [false, true] {
        let (config, job, host) = fixture(answer);
        let old = quote(&config, job, host, JobInputMemory::RetainedRecord, None).unwrap();
        let schedule = prefill(3);
        let required = quote_with_prefill(&config, job, host, JobInputMemory::RetainedRecord,
            None, Some(schedule)).unwrap();
        let source = identity(&config.task.built_in().spec().identity()); let judge = identity("judge-v1");
        let request = Int4SemanticSourceAdmission {
            identity: &source, judge_identity: &judge, group_width: WIDTH,
            model_work: config.options.max_model_work, source_reserved_work: planned_work(WIDTH, 64, 8).unwrap(),
            mask_node_visits: config.work.masks.max_visits_per_item, mask_limits: config.work.masks.per_mask,
            kv_reservation_bytes: required.native.kv_bytes, max_result_bytes: config.options.limits.max_output_bytes,
            source_budget: config.task.budget(), judge_budget: config.options.judge_budget,
            semantic_limits: config.options.limits, judge_planning_limits: config.judge_planning,
            input_facts: input_ceiling(&config, host, job).unwrap(), input_encoding: &config.encoding,
        };
        check_request(WIDTH, &config, host, job, required, Some(schedule), &request).unwrap();
        assert!(check_request(WIDTH, &config, host, job, old, Some(schedule), &request).is_err());
        let mut short = required; short.workspace_bytes -= 1;
        assert!(check_request(WIDTH, &config, host, job, short, Some(schedule), &request).is_err());
        assert!(check_request(WIDTH, &config, host, job, required, Some(prefill(4)), &request).is_err());
    }
}
