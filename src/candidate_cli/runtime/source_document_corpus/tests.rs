//! Real pinned planning and independent host admission; no artifact inference.
use super::*;
use crate::{batch::{BatchDocument, source::quantized::document::SourceDocumentArgs},
    native_engine::decode::DecodeStepControl};

fn selected(task: &str, flags: &[&str]) -> (SourceDocumentCorpusCommand, Admitted) {
    let mut argv = vec![task, "--model", "never-opened.fnlpq", "--memory-mib", "65536"];
    argv.extend_from_slice(flags);
    let definition = command::definitions().into_iter().find(|c| c.get_name() == task).unwrap();
    let command = SourceDocumentCorpusCommand::from_matches(task, &definition.try_get_matches_from(argv).unwrap()).unwrap();
    let admitted = command.admit().unwrap();
    (command, admitted)
}
#[test]
fn host_and_cli_agree_on_every_simultaneous_owner_and_physical_schedule() {
    for task in ["ner-corpus", "keyphrases-corpus"] {
        for width in ["1", "4", "64"] {
            for rows in [None, Some("4")] {
                for encoding in ["byte-fallback", "safe-bpe-v1"] {
                    let mut flags = vec!["--compute-threads", width, "--input-encoding", encoding];
                    if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
                    let (_, a) = selected(task, &flags);
                    assert_eq!(admit(&a).unwrap(), command::validate_peak(&a).unwrap());
                    let host = corpus_limits(&a, Duration::from_secs(1));
                    let quote = int8_source_document_corpus_requirements(&a.config, host,
                        a.reduction_reserve_bytes, a.memory.encoding_workspace_bytes, a.prefill,
                        (a.shared.compute.threads > 1).then_some(a.shared.compute.threads)).unwrap();
                    assert_eq!(quote.document.input_bytes, a.memory.input_bytes);
                    assert_eq!(quote.document.document_workspace_bytes, a.config.workspace_bytes(a.reduction_reserve_bytes).unwrap());
                    assert_eq!(quote.team_workspace_bytes, a.shared.compute.workspace_bytes);
                    assert_eq!(quote.document.workspace_bytes, a.memory.workspace_bytes
                        + a.prefill.map(|p| p.validate().unwrap()).unwrap_or(0));
                    assert_eq!(quote.document.output_reservation_bytes, a.memory.output_reservation_bytes);
                }
            }
        }
    }
}
#[test]
fn complete_quote_refuses_missing_owner_or_crossed_geometry_before_private_io() {
    for axis in 0..9 {
        let (_, mut a) = selected("ner-corpus", &["--compute-threads", "4", "--prefill-rows", "4",
            "--input-encoding", "safe-bpe-v1"]);
        match axis { 0 => a.memory.input_bytes -= 1, 1 => a.memory.document_workspace_bytes -= 1,
            2 => a.memory.encoding_workspace_bytes -= 1, 3 => a.memory.output_reservation_bytes -= 1,
            4 => a.memory.workspace_bytes -= 1, 5 => a.memory.native.kv_bytes -= 1,
            6 => a.shared.compute.workspace_bytes -= 1, 7 => a.config.planning.max_context_tokens += 1,
            _ => a.shared.memory_bytes = command::validate_peak(&a).unwrap() - 1 }
        assert_eq!(admit(&a), Err(CandidateError::Arguments), "axis {axis}");
    }
}

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "nanbeige42-int8-v1".to_owned(), source_root_sha256: "0".repeat(64),
        logical_model_sha256: "1".repeat(64) }
}
#[test]
fn actual_cli_factories_prepare_complete_unicode_sources_and_share_compact_work() {
    for task in ["ner-corpus", "keyphrases-corpus"] {
        let (cmd, a) = selected(task, &["--context-tokens", "8192", "--max-new-tokens", "64",
            "--max-chunk-bytes", "8", "--input-encoding", "safe-bpe-v1"]);
        let (planner, _) = source_tasks::planner().unwrap();
        let planner = Arc::new(planner.with_map_document_encoding(a.encoding.clone(), a.encoding_work.unwrap()).unwrap());
        assert_eq!(planner.map_document_encoding_workspace_bytes().unwrap(), a.memory.encoding_workspace_bytes);
        let identity = source_tasks::source_identity(&facts(), &planner, cmd.task()).unwrap();
        let factory = Int8SourceDocumentBatchPlanner::new(Arc::clone(&planner), identity, a.config).unwrap();
        let document = || BatchDocument::<SourceDocumentArgs> { id: "opaque".to_owned(),
            text: "é Alice\r\nBob 上海".to_owned(), task_args: None };
        let first = factory.prepare_with_control(document(), &mut Continue).unwrap();
        let spent = planner.map_document_encoding_work().unwrap().unwrap();
        let second = factory.prepare_with_control(document(), &mut Continue).unwrap();
        let later = planner.map_document_encoding_work().unwrap().unwrap();
        assert!(first.chunk_count() > 1);
        assert_eq!(first.chunk_count(), second.chunk_count());
        assert_eq!(first.planned_work(), second.planned_work());
        assert!(spent.input_bytes() > 0 && later.input_bytes() > spent.input_bytes());
        assert!(later.output_tokens() > spent.output_tokens());
        assert_eq!(planner.map_document_encoding_limits(), a.encoding_work);
    }
}

#[test]
fn all_eleven_cancellation_causes_survive_failed_stages_and_physical_completion() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for error in [HostedError::BatchSetup(BatchFault::cancelled(cause)),
            HostedError::Source(Int8SourceError::Cancelled(cause)),
            HostedError::Native(StrictInt8Error::Cancelled(cause)),
            HostedError::Model(CurrentCandidateInt8Error::Artifact(ArtifactBridgeError::Cancelled(cause)))] {
            let failure = checked_stage::<(), _>(Err(error), || Err(CandidateError::Timeout), host_failure).unwrap_err();
            assert_eq!(failure.cancellation, Some(cause)); assert_eq!(failure.exit, cancelled(cause).exit);
        }
        assert_eq!(session_failure(SessionStageError::Artifact(ArtifactBridgeError::Cancelled(cause))).cancellation, Some(cause));
    }
    for result in [Ok(()), Err(CandidateError::Input)] {
        let failure = checked_stage(result, || Err(CandidateError::Timeout), setup_failure).unwrap_err();
        assert_eq!(failure.cancellation, Some(Deadline)); assert_eq!(failure.exit, ErrorCode::BudgetOrTimeout);
    }
    for cause in [FailFast, LinkedExit] {
        let failure = host_failure(HostedError::Stopped {
            stop: crate::hosted::RunStop { kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
            task_error: Some(Box::new(HostedError::BatchSetup(BatchCode::WorkLimit.into()))),
        });
        assert_eq!(failure.exit, ErrorCode::BudgetOrTimeout); assert_eq!(failure.cancellation, Some(cause));
    }
}

#[test]
fn provenance_names_invocation_encoding_and_keeps_source_content_private() {
    let (cmd, a) = selected("ner-corpus", &["--reduce-entities", "--input-encoding", "safe-bpe-v1"]);
    let p = Provenance { protocol: "fnlp-candidate-int8-source-corpus-v1", schema_version: 1,
        scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: cmd.name(),
        source_mode: "complete_document", reduction: command::reduction_name(a.config.reduction),
        model_id: "public-model", source_revision: "public-revision", source_root_sha256: "public-source",
        logical_model_sha256: "public-model", quant_recipe: "public-recipe",
        input_encoding: input_encoding::reported_policy(&a.encoding), invocation_encoding_work_limits: a.encoding_work,
        prefill_rows: None, compute_threads: None };
    let value = serde_json::to_value(p).unwrap();
    assert_eq!(value["source_mode"], "complete_document");
    assert_eq!(value["reduction"], "exact_surface_type_union");
    assert!(value.get("invocation_encoding_work_limits").is_some());
    for key in ["source", "text", "prompt_digest", "taskir_digest", "document_encoding_work_limits", "recipe_fingerprint"] {
        assert!(value.get(key).is_none(), "{key}");
    }
}
