//! Pure admission tests: no model, hidden IO or claimed native parity.
use super::*;
use crate::jobs::summary_document::tests::config;
use super::super::tests::{identity, limits};

fn quote(mode: usize, rows: usize, threads: Option<usize>)
    -> (Int8SummaryDocumentBatchConfig, Int8JsonSparseLimits, Int8SummaryDocumentCohortCorpusRequirements) {
    let mut config = config(mode);
    config.mapping.reduction.map_batch_chunks = rows;
    let selected = Int8JsonSparseLimits { max_rows_per_step: 32 };
    let required = int8_summary_document_cohort_corpus_requirements(config,
        limits(config), 1 << 20, selected, threads).unwrap();
    (config, selected, required)
}

fn request<'a>(config: Int8SummaryDocumentBatchConfig, selected: Int8JsonSparseLimits,
    required: Int8SummaryDocumentCohortCorpusRequirements, identities: &'a [ExecutionIdentity])
    -> Int8SummaryDocumentAdmission<'a> {
    let mut request = super::super::tests::request(config, identities);
    request.model_work.projected_logits = (2 * selected.max_rows_per_step as u64
        + config.continuation_passes() as u64 * NANBEIGE_VOCAB_SIZE as u64)
        * u64::from(config.budget.max_output_tokens);
    request.kv_reservation_bytes = required.document.native.kv_bytes;
    request.max_result_bytes = required.document.max_output_bytes;
    request.max_output_tokens = required.document.max_output_tokens;
    request
}

#[test]
fn discovery_width_and_worker_width_price_distinct_simultaneous_storage() {
    for mode in 0..3 {
        let (_, _, one) = quote(mode, 1, None);
        let (config, selected, two) = quote(mode, 2, None);
        let (_, _, team) = quote(mode, 2, Some(4));
        assert!(two.document.native.kv_bytes >= one.document.native.kv_bytes);
        assert!(two.cohort.native.kv_bytes > one.cohort.native.kv_bytes);
        assert!(two.cohort.workspace_bytes > one.cohort.workspace_bytes);
        assert_eq!(team.document, two.document);
        assert_eq!(team.cohort, two.cohort);
        assert_eq!(team.total_bytes().unwrap() - two.total_bytes().unwrap(), team.team_workspace_bytes);
        assert_eq!(team.team_workspace_bytes,
            dispatch::int8_prefill_team_workspace_bytes(4, 2).unwrap());
        assert_eq!(two.document.max_output_bytes, config.max_result_bytes() + COHORT_ENVELOPE_BYTES);
        let mut too_small = limits(config);
        too_small.transport.max_output_line_bytes = config.max_result_bytes() as usize;
        assert!(int8_summary_document_cohort_corpus_requirements(config, too_small,
            1 << 20, selected, None).is_err());
    }
}

#[test]
fn native_peak_and_complete_continuation_work_are_admitted_together() {
    let base = identity(); let identities = [base.clone(), base.clone()];
    for mode in 0..3 {
        let (config, selected, required) = quote(mode, 2, None);
        let valid = request(config, selected, required, &identities);
        check_request(&base, config, selected, required, &valid).unwrap();
        for field in 0..8 {
            let mut changed = request(config, selected, required, &identities);
            match field {
                0 => changed.model_work.projected_logits -= 1,
                1 => changed.kv_reservation_bytes -= 1,
                2 => changed.mask_node_visits -= 1,
                3 => changed.max_result_bytes -= COHORT_ENVELOPE_BYTES,
                4 => changed.chunk_count += 1,
                5 => changed.model_work.forward_positions = 0,
                6 => changed.model_work.projections.dot_products = 0,
                _ => changed.model_work.projections.multiply_accumulates = 0,
            }
            assert!(check_request(&base, config, selected, required, &changed).is_err(),
                "mode {mode}, field {field}");
        }
        if mode != 0 {
            let mut missing = request(config, selected, required, &identities);
            missing.model_work.projected_logits = 2 * selected.max_rows_per_step as u64
                * u64::from(config.budget.max_output_tokens);
            assert!(check_request(&base, config, selected, required, &missing).is_err());
        }
    }
}

#[test]
fn complete_source_identity_and_output_authority_survive_cohort_admission() {
    let base = identity(); let (config, selected, required) = quote(2, 2, Some(2));
    for field in 0..3 {
        let mut wrong = base.clone();
        match field {
            0 => wrong.task_spec = "answer-v1".to_owned(),
            1 => wrong.tokenizer_digest = Sha256Digest::of_bytes(b"different tokenizer"),
            _ => wrong.template_digest = Sha256Digest::of_bytes(b"different template"),
        }
        let identities = [base.clone(), wrong];
        let request = request(config, selected, required, &identities);
        assert!(check_request(&base, config, selected, required, &request).is_err());
    }
    let identities = [base.clone(), base.clone()];
    let mut request = request(config, selected, required, &identities);
    request.max_output_tokens -= 1;
    assert!(check_request(&base, config, selected, required, &request).is_err());
    for width in [0, 65] {
        assert!(int8_summary_document_cohort_corpus_requirements(config, limits(config),
            1 << 20, selected, Some(width)).is_err());
    }
}
