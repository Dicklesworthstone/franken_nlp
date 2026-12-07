//! Model-free admission, immutable factory and provenance regressions.
use super::*;
use crate::candidate_cli::source_semantic::document_corpus::tests::{command, options};

const SUMMARY: &str = "summarize-semantic-map-corpus";
const QUESTION: &str = "answer-semantic-map-corpus";

fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "semantic-document-corpus-metadata-only-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn host(document: &DocumentLimits, envelope: BatchEnvelope) -> CorpusLimits {
    CorpusLimits {
        native: NativeLimits { context_tokens: document.common().context_tokens,
            allocator_reserve_bytes: 64 * MIB,
            run: RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: 1000,
                cleanup_reserve_bytes: 65_536 } },
        transport: envelope.transport, preparation_reserve_bytes: document.shared().preparation_bytes,
        io_reserve_bytes: envelope.io_bytes,
    }
}

#[test]
fn pinned_complete_factories_match_declared_quotes_for_both_tasks_and_all_schedules() {
    for name in [SUMMARY, QUESTION] {
        for compact in [false, true] {
            let mut identity = None;
            for flags in [&[][..], &["--prefill-rows", "3"][..], &["--compute-threads", "4"][..],
                &["--compute-threads", "4", "--prefill-rows", "3"][..]] {
                let mut flags = flags.to_vec();
                if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
                let command = command(name, &flags);
                let document = command.validate().unwrap();
                let options = options(&document);
                let envelope = command.policy_limits(&document, None, &options).unwrap();
                let host = host(&document, envelope);
                let expected = requirements(&document, &options, envelope, host).unwrap();
                let (factory, _) = planner(&facts(), &document, options.clone(), envelope).unwrap();
                let actual = check_factory(&document, &options, envelope, host, &factory).unwrap();
                assert_eq!(actual, expected, "{name} compact={compact} flags={flags:?}");
                assert_eq!(factory.base_execution_identity().logical_model_digest,
                    factory.judge_identity().logical_model_digest);
                assert_eq!(factory.judge_identity().task_spec, "judge-v1");
                assert_eq!(factory.base_execution_identity().task_spec,
                    (if name == SUMMARY { BuiltInTask::Summarize } else { BuiltInTask::Answer }).spec().identity());
                if let Some(identity) = &identity { assert_eq!(factory.base_execution_identity(), identity); }
                identity = Some(factory.base_execution_identity().clone());
                assert_eq!(factory.encoding_work_limits(), document.encoding_work());
                assert_eq!(factory.limits().max_encoding_work, envelope.work.max_encoding_work);
            }
        }
    }
}

#[test]
fn factory_comparison_rejects_review_policy_and_population_budget_substitution() {
    for name in [SUMMARY, QUESTION] {
        let command = command(name, &["--input-encoding", "safe-bpe-v1"]);
        let document = command.validate().unwrap();
        let options = options(&document);
        let envelope = command.policy_limits(&document, None, &options).unwrap();
        let host = host(&document, envelope);
        let (factory, _) = planner(&facts(), &document, options.clone(), envelope).unwrap();
        let mut changed_policy = options.clone();
        changed_policy.judge_policy.minimum_margin_milli += 1;
        assert_eq!(check_factory(&document, &changed_policy, envelope, host, &factory)
            .unwrap_err().code, "semantic_document_corpus_factory_mismatch");
        let mut changed = envelope;
        changed.work.max_model_work.attention_pairs += 1;
        assert_eq!(check_factory(&document, &options, changed, host, &factory)
            .unwrap_err().code, "semantic_document_corpus_factory_mismatch");
        let mut changed = envelope;
        changed.work.max_encoding_work.as_mut().unwrap().max_pair_bytes += 1;
        assert_eq!(check_factory(&document, &options, changed, host, &factory)
            .unwrap_err().code, "semantic_document_corpus_factory_mismatch");
    }
}

#[test]
fn complete_population_memory_floor_prices_retained_generation_review_transport_and_team() {
    for (name, flags) in [
        (SUMMARY, vec![]),
        (SUMMARY, vec!["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4",
            "--compute-threads", "3", "--prefill-rows", "2"]),
        (QUESTION, vec![]),
        (QUESTION, vec!["--hierarchical-answer", "--compute-threads", "3", "--prefill-rows", "2"]),
    ] {
        let command = command(name, &flags);
        let document = command.validate().unwrap();
        let options = options(&document);
        let envelope = command.policy_limits(&document, None, &options).unwrap();
        let quote = requirements(&document, &options, envelope, host(&document, envelope)).unwrap();
        let args = document.common();
        let mut limits = document.shared();
        let required = minimum_memory(args, limits, quote, document.prefill()).unwrap();
        assert!(quote.input_bytes >= quote.preparation_bytes);
        assert!(quote.preparation_bytes >= limits.preparation_bytes);
        assert_eq!(quote.team_workspace_bytes, limits.compute.workspace_bytes);
        assert!(required > limits.weight_bytes + limits.preparation_bytes + quote.preparation_bytes);
        limits.memory_bytes = required;
        admit_memory(args, limits, quote, document.prefill()).unwrap();
        limits.memory_bytes -= 1;
        assert_eq!(admit_memory(args, limits, quote, document.prefill()), Err(CandidateError::Memory));
        let mut changed = quote; changed.native.kv_bytes -= 1;
        assert!(minimum_memory(args, limits, changed, document.prefill()).is_err());
        let mut changed = quote; changed.team_workspace_bytes += 1;
        assert!(minimum_memory(args, limits, changed, document.prefill()).is_err());
        let mut changed = quote; changed.preparation_bytes = 0;
        assert!(minimum_memory(args, limits, changed, document.prefill()).is_err());
        let mut changed = quote; changed.output_bytes = u64::MAX;
        assert!(minimum_memory(args, limits, changed, document.prefill()).is_err());
    }
}

#[test]
fn complete_document_provenance_discloses_evidence_and_nonrefundable_reservations() {
    let facts = facts();
    for name in [SUMMARY, QUESTION] {
        for compact in [false, true] {
            let flags = if compact { vec!["--input-encoding", "safe-bpe-v1",
                "--compute-threads", "3", "--prefill-rows", "2"] } else { vec![] };
            let command = command(name, &flags);
            let document = command.validate().unwrap();
            let options = options(&document);
            let envelope = command.policy_limits(&document, None, &options).unwrap();
            let value = serde_json::to_value(provenance(&command, &document, &facts, envelope)).unwrap();
            assert_eq!(value["protocol"], command::PROTOCOL);
            assert_eq!(value["execution"], INT8_SEMANTIC_SOURCE_DOCUMENT_CORPUS_EXECUTION);
            assert_eq!(value["source_mode"], "complete_document");
            assert_eq!(value["evidence_scope"], if name == SUMMARY {
                SEMANTIC_SUMMARY_DOCUMENT_SCOPE
            } else { SEMANTIC_QUESTION_DOCUMENT_SCOPE });
            assert_eq!(value["same_model_correlated"], true);
            assert_eq!(value["native_work_accounting"],
                "nonrefundable-complete-document-reservations-before-admission-v1");
            assert_eq!(value["corpus_native_work_limits"], serde_json::to_value(envelope.work.max_model_work).unwrap());
            if compact {
                assert_eq!(value["encoding_work_accounting"], SEMANTIC_DOCUMENT_POPULATION_ENCODING_ACCOUNTING);
                assert_eq!(value["document_encoding_work_limits"],
                    serde_json::to_value(document.encoding_work().unwrap()).unwrap());
                assert_eq!(value["corpus_encoding_work_limits"],
                    serde_json::to_value(envelope.work.max_encoding_work.unwrap()).unwrap());
                assert_eq!(value["compute_threads"], 3);
                assert_eq!(value["prefill_rows"], 2);
            } else {
                for key in ["input_encoding", "encoding_work_accounting", "document_encoding_work_limits",
                    "corpus_encoding_work_limits", "compute_threads", "prefill_rows"] {
                    assert!(value.get(key).is_none(), "{key}");
                }
            }
            for key in ["actual_corpus_tokenizer_work", "independently_verified", "accepted", "question", "source_text"] {
                assert!(value.get(key).is_none(), "{key}");
            }
        }
    }
}
