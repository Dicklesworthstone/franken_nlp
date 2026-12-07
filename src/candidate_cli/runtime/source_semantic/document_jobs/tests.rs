//! Actual factory/quote agreement, pre-IO admission and public metadata.
use super::*;
use crate::{
    candidate_cli::source_semantic::document_jobs::tests::{command, options, lifetime, SUMMARY, QUESTION},
    hosted::{NativeLimits, RunLimits},
};

fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "semantic-document-job-metadata-only-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn host(document: &DocumentLimits, envelope: JobEnvelope) -> JobHostLimits {
    JobHostLimits { native: NativeLimits { context_tokens: document.common().context_tokens,
        allocator_reserve_bytes: 64 * MIB,
        run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1000,
            cleanup_reserve_bytes: 65_536 } },
        transport: envelope.transport, preparation_reserve_bytes: envelope.preparation_bytes,
        io_reserve_bytes: envelope.io_bytes, journal_reserve_bytes: envelope.journal_bytes,
        serialization_reserve_bytes: envelope.serialization_bytes }
}

#[test]
fn actual_summary_and_qa_job_factories_match_all_admitted_schedules_and_storage_modes() {
    for name in [SUMMARY, QUESTION] { for compact in [false, true] {
        let mut recipe = None;
        for flags in [&[][..], &["--prefill-rows", "3"][..], &["--compute-threads", "4"][..],
            &["--prefill-rows", "3", "--compute-threads", "4"][..]] {
            let mut flags = flags.to_vec();
            if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
            let c = command(name, "resume", &flags);
            let document = c.validate().unwrap(); let options = options(&document);
            let job = lifetime(&document, &options);
            let envelope = c.lifetime_limits(&document, None, &options, job).unwrap();
            let host = host(&document, envelope);
            let (factory, _) = planner(&facts(), &document, options.clone(), envelope, job).unwrap();
            assert_eq!(factory.execution_identity().logical_model_digest, factory.judge_identity().logical_model_digest);
            assert_eq!(factory.judge_identity().task_spec, "judge-v1");
            assert_eq!(factory.job_limits(), job);
            let bytes = crate::canonjson::canonical_bytes(factory.job_recipe()).unwrap();
            if let Some(previous) = &recipe { assert_eq!(&bytes, previous, "physical schedule changed recipe"); }
            recipe = Some(bytes);
            for input in [JobInputMemory::CompletePopulation, JobInputMemory::RetainedRecord] {
                let expected = requirements(&document, &options, envelope, host, job, input).unwrap();
                let actual = check_factory(&document, &options, envelope, host, job, input, &factory).unwrap();
                assert_eq!(actual, expected, "{name} compact={compact} flags={flags:?} input={input:?}");
                let minimum = minimum_memory(document.common(), document.shared(), actual, document.prefill()).unwrap();
                let mut short = document.shared(); short.memory_bytes = minimum - 1;
                assert_eq!(admit_memory(document.common(), short, actual, document.prefill()), Err(CandidateError::Memory));
                let mut exact = document.shared(); exact.memory_bytes = minimum;
                admit_memory(document.common(), exact, actual, document.prefill()).unwrap();
            }
        }
    } }
}

#[test]
fn equal_sized_policy_and_review_changes_cannot_substitute_the_actual_factory() {
    for name in [SUMMARY, QUESTION] {
        let c = command(name, "resume", &["--input-encoding", "safe-bpe-v1"]);
        let document = c.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        let envelope = c.lifetime_limits(&document, None, &options, job).unwrap();
        let host = host(&document, envelope);
        let (factory, _) = planner(&facts(), &document, options.clone(), envelope, job).unwrap();
        let mut policy = options.clone(); policy.judge_policy.minimum_margin_milli += 1;
        assert_eq!(check_factory(&document, &policy, envelope, host, job,
            JobInputMemory::CompletePopulation, &factory).unwrap_err().code,
            "semantic_document_job_factory_mismatch");
        let mut changed = envelope; changed.review.chunks.max_tokenizer_calls += 1;
        assert_eq!(check_factory(&document, &options, changed, host, job,
            JobInputMemory::CompletePopulation, &factory).unwrap_err().code,
            "semantic_document_job_factory_mismatch");
        let mut changed = envelope;
        match &mut changed.config {
            Int8SemanticSourceDocumentConfig::Summary(c) => c.max_verification.max_scan_steps += 1,
            Int8SemanticSourceDocumentConfig::Question(c) => c.max_verification.max_scan_steps += 1,
        }
        assert_eq!(check_factory(&document, &options, changed, host, job,
            JobInputMemory::CompletePopulation, &factory).unwrap_err().code,
            "semantic_document_job_factory_mismatch");
        let mut changed = envelope;
        changed.work.max_encoding_work.as_mut().unwrap().max_pair_bytes += 1;
        assert_eq!(check_factory(&document, &options, changed, host, job,
            JobInputMemory::CompletePopulation, &factory).unwrap_err().code,
            "semantic_document_job_factory_mismatch");
    }
}

#[test]
fn every_complete_generation_mode_uses_the_same_exact_job_quote() {
    for (name, flags) in [(SUMMARY, &[][..]), (SUMMARY, &["--synthesize-summary"][..]),
        (SUMMARY, &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]),
        (QUESTION, &[][..]), (QUESTION, &["--hierarchical-answer", "--answer-max-passes", "4"][..])] {
        let c = command(name, "start", flags);
        let document = c.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        let envelope = c.lifetime_limits(&document, None, &options, job).unwrap();
        let host = host(&document, envelope);
        let (factory, _) = planner(&facts(), &document, options.clone(), envelope, job).unwrap();
        assert_eq!(requirements(&document, &options, envelope, host, job, JobInputMemory::RetainedRecord).unwrap(),
            check_factory(&document, &options, envelope, host, job, JobInputMemory::RetainedRecord, &factory).unwrap());
        assert_eq!(factory.batch_planner().config().max_source_model_work(), job.max_work.model);
        assert_eq!(factory.batch_planner().limits().max_model_work, job.max_work.model);
    }
}

#[test]
fn stale_admission_refuses_before_any_private_read_or_output() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> { panic!("stale admission read private input"); }
    }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> { panic!("stale admission wrote private output"); }
        fn flush(&mut self) -> std::io::Result<()> { panic!("stale admission flushed output"); }
    }
    for name in [SUMMARY, QUESTION] {
        let c = command(name, "resume", &["--input-encoding", "safe-bpe-v1",
            "--prefill-rows", "4", "--compute-threads", "4"]);
        let mut admitted = c.validate().unwrap();
        match &mut admitted {
            DocumentLimits::Summary(d) => d.shared.memory_bytes -= 1,
            DocumentLimits::Question(d) => d.shared.memory_bytes -= 1,
        }
        assert_eq!(execute(c, admitted, NoIo, &mut NoIo).unwrap_err().code,
            "semantic_document_job_schedule_admission");
    }
}

#[test]
fn metadata_names_the_complete_durable_unit_and_never_contains_private_policy() {
    for name in [SUMMARY, QUESTION] { for compact in [false, true] {
        let flags = if compact { &["--input-encoding", "safe-bpe-v1", "--prefill-rows", "3",
            "--compute-threads", "4"][..] } else { &[][..] };
        let c = command(name, "start", flags);
        let document = c.validate().unwrap(); let options = options(&document);
        let job = lifetime(&document, &options);
        let envelope = c.lifetime_limits(&document, None, &options, job).unwrap();
        let progress = serde_json::json!({"committed":0,"attempts":0});
        let value = serde_json::to_value(metadata(&progress, &document, envelope)).unwrap();
        assert_eq!(value["protocol"], command::PROTOCOL);
        assert_eq!(value["durable_unit"], "complete_original_document_with_generation_and_review");
        assert_eq!(value["same_model_correlated"], true);
        assert_eq!(value["evidence_scope"], if name == SUMMARY {
            SEMANTIC_SUMMARY_DOCUMENT_SCOPE } else { SEMANTIC_QUESTION_DOCUMENT_SCOPE });
        assert_eq!(value.get("input_encoding").is_some(), compact);
        assert_eq!(value.get("document_encoding_work_limits").is_some(), compact);
        assert_eq!(value.get("invocation_encoding_work_limits").is_some(), compact);
        assert_eq!(value.get("encoding_work_accounting").is_some(), compact);
        assert_eq!(value.get("compute_threads").is_some(), compact);
        assert_eq!(value.get("prefill_rows").is_some(), compact);
        let text = serde_json::to_string(&value).unwrap();
        for private in ["private-review", "private-key", "private-job", "judge_policy", "recipe_digest", "question_text"] {
            assert!(!text.contains(private));
        }
    } }
}
