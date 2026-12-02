//! Durable admission uses original-document, recipe and physical-owner peaks.
//! These fixtures do not execute a model or authorize numerical parity.
use super::*;
use crate::{
    hosted::semantic::document::tests::population_fixture,
    tokenizer::untrusted::SafeBpeLimits,
    validation::grounded_fields::GroundingBudget,
};

fn fixture() -> (TaskBudget, Int8SemanticOptions, Int8SemanticObjectDocumentJobHostLimits,
    Int8SemanticObjectDocumentBatchLimits, JobLimits) {
    let (request, options, document) = population_fixture();
    let per = document.extraction.mapping.verification;
    let work = Int8SemanticObjectDocumentBatchLimits {
        max_model_work: options.max_model_work.checked_add(options.max_model_work).unwrap(),
        max_mask_node_visits: document.extraction.mapping.mapping.max_mask_visits * 2,
        max_verification: GroundingBudget { max_fields: per.max_fields * 2,
            max_matches: per.max_matches * 2, max_scan_steps: per.max_scan_steps * 2 },
    };
    let job = JobLimits { max_items: 2, max_id_bytes: 128,
        max_input_bytes_per_item: document.extraction.mapping.mapping.chunks.max_input_bytes,
        max_snapshot_bytes: 1 << 20, max_result_bytes: options.limits.max_output_bytes as usize,
        max_spool_bytes: 16 << 20, max_materialized_bytes: 16 << 20,
        max_journal_bytes: 4 << 20, max_attempts: 2,
        max_work: JobWork { model: work.max_model_work, mask_node_visits: work.max_mask_node_visits } };
    let host = Int8SemanticObjectDocumentJobHostLimits { document,
        transport: PopulationReadLimits { max_stream_bytes: 4 << 20, max_lines: 100 },
        io_reserve_bytes: 131_072, journal_reserve_bytes: 4 << 20,
        serialization_reserve_bytes: 4 << 20 };
    (request.budget, options, host, work, job)
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}
fn quote(task: TaskBudget, options: &Int8SemanticOptions,
    host: Int8SemanticObjectDocumentJobHostLimits, work: Int8SemanticObjectDocumentBatchLimits,
    job: JobLimits, input: JobInputMemory)
    -> Result<Int8SemanticObjectDocumentJobRequirements, HostedJobError> {
    int8_semantic_object_job_requirements(task, options, &UntrustedEncoding::ByteFallback,
        None, work, host, job, input, None, None)
}

#[test]
fn every_schedule_keeps_original_population_both_recipe_buffers_and_complete_reviews() {
    let (task, options, host, work, job) = fixture();
    for prompt in [None, Some(prefill(1)), Some(prefill(4))] {
        for threads in [None, Some(2), Some(4)] {
            let document = int8_semantic_object_document_requirements(task, &options,
                &UntrustedEncoding::ByteFallback, host.document, prompt, threads).unwrap();
            for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
                let required = int8_semantic_object_job_requirements(task, &options,
                    &UntrustedEncoding::ByteFallback, None, work, host, job, input, prompt, threads).unwrap();
                assert_eq!(required.native, document.native);
                assert_eq!(required.native_workspace_bytes, document.workspace_bytes);
                assert_eq!(required.output_bytes, document.output_reservation_bytes);
                assert_eq!(required.team_workspace_bytes, document.team_workspace_bytes);
                assert!(required.preparation_bytes > document.preparation_bytes
                    + 2 * SEMANTIC_OBJECT_JOB_RECIPE_BYTES as u64);
                assert_eq!(required.input_bytes - required.preparation_bytes,
                    host.storage().required_buffer_bytes_for_input(job, input).unwrap()
                        - host.document.preparation_reserve_bytes);
                assert_eq!(required.total_bytes().unwrap(), document.native.kv_bytes
                    + document.workspace_bytes + required.input_bytes
                    + document.output_reservation_bytes + document.team_workspace_bytes);
            }
        }
    }
    let complete = quote(task, &options, host, work, job, JobInputMemory::CompletePopulation).unwrap();
    let retained = quote(task, &options, host, work, job, JobInputMemory::RetainedRecord).unwrap();
    assert_eq!(complete.input_bytes - retained.input_bytes, 2 * job.max_snapshot_bytes);
    assert_eq!(complete.preparation_bytes, retained.preparation_bytes);
    assert_eq!(complete.output_bytes, retained.output_bytes);
}

#[test]
fn native_masks_original_input_and_complete_output_are_exact_before_any_private_io() {
    let (task, options, host, work, job) = fixture();
    for axis in 0..6 { for increase in [false, true] {
        let mut changed = job;
        let value = match axis {
            0 => &mut changed.max_work.model.forward_positions,
            1 => &mut changed.max_work.model.projected_logits,
            2 => &mut changed.max_work.model.attention_pairs,
            3 => &mut changed.max_work.model.projections.dot_products,
            4 => &mut changed.max_work.model.projections.multiply_accumulates,
            _ => &mut changed.max_work.mask_node_visits,
        };
        if increase { *value += 1; } else { *value -= 1; }
        assert!(quote(task, &options, host, work, changed, JobInputMemory::CompletePopulation).is_err(),
            "axis {axis}, increase {increase}");
    } }
    let mut incomplete = job; incomplete.max_result_bytes -= 1;
    assert!(quote(task, &options, host, work, incomplete, JobInputMemory::RetainedRecord).is_err());
    let mut oversized = job; oversized.max_input_bytes_per_item += 1;
    assert!(quote(task, &options, host, work, oversized, JobInputMemory::RetainedRecord).is_err());
}

#[test]
fn every_allowed_attempt_must_fit_all_three_nonrenewable_grounding_declarations() {
    let (task, options, host, work, job) = fixture();
    for axis in 0..3 {
        let mut changed = work;
        match axis {
            0 => changed.max_verification.max_fields -= 1,
            1 => changed.max_verification.max_matches -= 1,
            _ => changed.max_verification.max_scan_steps -= 1,
        }
        assert!(quote(task, &options, host, changed, job, JobInputMemory::RetainedRecord).is_err());
    }
    let mut changed = job; changed.max_attempts += 1;
    assert!(quote(task, &options, host, work, changed, JobInputMemory::RetainedRecord).is_err());
    let mut overflowing = host;
    overflowing.document.extraction.mapping.verification.max_scan_steps = u64::MAX;
    let mut generous = work; generous.max_verification.max_scan_steps = u64::MAX;
    assert!(quote(task, &options, overflowing, generous, job, JobInputMemory::RetainedRecord).is_err());
}

#[test]
fn one_compact_invocation_ledger_coexists_with_all_retained_document_and_recipe_owners() {
    let (task, options, host, work, job) = fixture();
    let call = SafeBpeLimits { max_input_bytes: 65_536, max_output_tokens: 8192,
        max_pair_checks: 1_000_000, max_pair_bytes: 4_000_000 };
    let encoding = UntrustedEncoding::SafeBpeV1(call);
    let total = SafeBpeWorkLimits { max_input_bytes: 1 << 24, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 28, max_pair_bytes: 1 << 30 };
    for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
        for prompt in [None, Some(prefill(4))] { for threads in [None, Some(2)] {
            let byte = int8_semantic_object_job_requirements(task, &options,
                &UntrustedEncoding::ByteFallback, None, work, host, job, input, prompt, threads).unwrap();
            let compact = int8_semantic_object_job_requirements(task, &options, &encoding,
                Some(total), work, host, job, input, prompt, threads).unwrap();
            assert_eq!(compact.preparation_bytes - byte.preparation_bytes,
                call.requirements().unwrap().workspace_bytes + 1024);
            assert_eq!(compact.native, byte.native);
            assert_eq!(compact.native_workspace_bytes, byte.native_workspace_bytes);
            assert_eq!(compact.output_bytes, byte.output_bytes);
            assert_eq!(compact.team_workspace_bytes, byte.team_workspace_bytes);
        } }
    }
    assert!(int8_semantic_object_job_requirements(task, &options, &encoding, None,
        work, host, job, JobInputMemory::RetainedRecord, None, None).is_err());
    assert!(int8_semantic_object_job_requirements(task, &options, &UntrustedEncoding::ByteFallback,
        Some(total), work, host, job, JobInputMemory::RetainedRecord, None, None).is_err());
}

#[test]
fn recipe_and_original_compiler_owners_can_cross_the_physical_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<DocumentJob>();
    send::<Int8SemanticObjectDocumentJobPlanner>();
    send::<Arc<DocumentAssets>>();
}

