//! Model-free owned-admission and checked-capacity contracts. These definitions
//! are not native execution, physical join, memory-peak or answer-quality proof.
use super::*;
use super::super::tests as fixtures;
use crate::{execution_identity::NumericsProfile, native_engine::decode::DecodeCancellationKind};

fn selected() -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: 256 } }
fn fixture() -> (SourceTaskPlanner, SourceMapConfig<SourceQuestion>) {
    let planner = fixtures::planner(); let mut config = fixtures::config();
    config.identity.tokenizer_digest = planner.tokenizer_digest();
    config.identity.template_digest = *planner.template_digest();
    config.budget.max_kv_bytes = requirements(config.native).unwrap().kv_bytes;
    config.mapping.reduction.map_batch_chunks = 3;
    (planner, config)
}

#[test]
fn question_cohorts_preserve_per_passage_kv_while_pricing_every_simultaneous_row() {
    let (planner, mut config) = fixture();
    let original = config.budget;
    let row = requirements(config.native).unwrap();
    let quote = request_requirements(&config, 16, &planner, selected(), None).unwrap();
    assert_eq!(quote.native.kv_bytes, row.kv_bytes * 3);
    assert_eq!(quote.native.rope_bytes, row.rope_bytes);
    assert_eq!(quote.max_result_bytes, original.max_output_bytes * 3 + COHORT_ENVELOPE_BYTES + 3);
    assert!(quote.workspace_bytes > original.max_output_bytes * 3);
    assert_eq!(config.budget, original);
    config.budget.max_kv_bytes -= 1;
    assert!(request_requirements(&config, 16, &planner, selected(), None).is_err());
}

#[test]
fn selected_question_admission_uses_its_own_work_ceiling_without_the_full_head_floor() {
    let (planner, mut config) = fixture();
    let row = requirements(config.native).unwrap();
    config.mapping.max_model_work.projected_logits = 512;
    validate_selected(&config, 16, row.kv_bytes, planner.document_encoding(), selected()).unwrap();
    assert!(matches!(validate_question(&config, 16, row.kv_bytes, planner.document_encoding()),
        Err(HostedError::Limits("source map full-vocabulary work"))));
    for rows in [0, 166_145, usize::MAX] {
        assert!(validate_selected(&config, 16, row.kv_bytes, planner.document_encoding(),
            Int8JsonSparseLimits { max_rows_per_step: rows }).is_err());
    }
}

#[test]
fn selected_question_path_keeps_task_source_question_and_asset_admission() {
    for axis in 0..11 {
        let (planner, mut config) = fixture(); let mut bytes = 16;
        match axis {
            0 => bytes = 0, 1 => bytes = config.mapping.chunks.max_input_bytes + 1,
            2 => config.task.question = " \r\n".to_owned(),
            3 => config.task.question = "q".repeat(config.budget.max_input_tokens as usize + 1),
            4 => config.task.verification.max_matches = 1_000_001,
            5 => config.task.options.max_citations = 0,
            6 => config.identity.task_spec = "ner-v1".to_owned(),
            7 => config.identity.numerics_profile = NumericsProfile::HfBf16Eager,
            8 => config.identity.tokenizer_digest = Sha256Digest::of_bytes(b"foreign tokenizer"),
            9 => config.identity.template_digest = Sha256Digest::of_bytes(b"foreign template"),
            _ => config.preparation_reserve_bytes = 0,
        }
        assert!(request_requirements(&config, bytes, &planner, selected(), None).is_err(), "{axis}");
    }
}

#[test]
fn independent_evidence_scanning_is_charged_alongside_all_logical_chunks() {
    let (_, mut config) = fixture();
    config.task.verification.max_fields = 917;
    config.task.verification.max_matches = 8191;
    let fields = 917 * std::mem::size_of::<SourceFieldEvidence>() as u64;
    let spans = 2 * 8191 * std::mem::size_of::<VerifiedSourceSpan>() as u64;
    let logical_chunks = 7;
    let quote = question_reduction_bytes(&config, logical_chunks).unwrap();
    assert_eq!(quote, reduction_bytes(&config, logical_chunks).unwrap() + fields + spans);
    config.mapping.reduction.map_batch_chunks = 1;
    assert_eq!(question_reduction_bytes(&config, logical_chunks).unwrap(), quote);
    config.mapping.reduction.map_batch_chunks = 4;
    assert_eq!(question_reduction_bytes(&config, logical_chunks).unwrap(), quote);
    assert!(question_reduction_bytes(&config, 0).is_err());
    assert!(question_reduction_bytes(&config, config.mapping.chunks.max_chunks + 1).is_err());
    config.task.verification.max_matches = usize::MAX;
    assert!(question_reduction_bytes(&config, logical_chunks).is_err());
    config.task.verification.max_matches = 8191;
    config.task.verification.max_fields = usize::MAX;
    assert!(question_reduction_bytes(&config, logical_chunks).is_err());
}

#[test]
fn all_declared_peak_components_and_worker_widths_are_independent() {
    let (planner, config) = fixture(); let ceiling = config.cohort_requirements().unwrap();
    check_peak(ceiling, ceiling).unwrap();
    for axis in 0..5 {
        let mut required = ceiling;
        match axis { 0 => required.native.kv_bytes += 1, 1 => required.native.rope_bytes += 1,
            2 => required.native.scratch_payload_bound += 1, 3 => required.workspace_bytes += 1,
            _ => required.max_result_bytes += 1 }
        assert!(check_peak(required, ceiling).is_err());
    }
    for threads in [2, 7, 64] {
        assert_eq!(request_requirements(&config, 16, &planner, selected(), Some(threads)).unwrap(), ceiling);
        assert!(dispatch::int8_prefill_team_workspace_bytes(threads, 3).unwrap()
            > dispatch::int8_prefill_team_workspace_bytes(threads, 1).unwrap());
    }
    for threads in [0, 1, 65, usize::MAX] {
        assert!(request_requirements(&config, 16, &planner, selected(), Some(threads)).is_err());
    }
}

#[test]
fn native_window_declarations_refuse_invalid_or_overflowed_shapes_before_io() {
    let (_, mut config) = fixture();
    for width in [0, 17, 65, usize::MAX] {
        config.mapping.reduction.map_batch_chunks = width;
        assert!(config.cohort_requirements().is_err());
    }
    config.mapping.reduction.map_batch_chunks = 2;
    config.budget.max_output_bytes = u64::MAX;
    assert!(config.cohort_requirements().is_err());
    config.budget.max_output_bytes = 4096;
    config.budget.max_output_tokens = config.native.context_tokens as u32 + 1;
    assert!(config.cohort_requirements().is_err());
}

#[test]
fn complete_question_owners_and_guarded_results_can_survive_the_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Admission>(); send::<Int8QuestionCohortRun>();
    send::<HostedOutput<Int8QuestionCohortRun>>(); send::<HostedInt8TeamResult<Int8QuestionCohortRun>>();
    let _ = NlpEngine::answer_int8_document_cohorts;
    let _ = NlpEngine::answer_int8_document_cohorts_with_threads;
}

#[test]
fn all_stop_causes_preserve_the_original_question_boundary_without_private_text() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = poll(&mut Stop(cause)).unwrap_err();
        assert_eq!(format!("{error}"), "hosted native source map failed");
        let HostedError::SourceMap(inner) = error else { panic!("source boundary") };
        assert_eq!(inner.cancellation(), Some(cause));
    }
}
