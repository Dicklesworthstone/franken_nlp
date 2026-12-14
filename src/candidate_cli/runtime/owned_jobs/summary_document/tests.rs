//! Host quotes, fixed policy and typed terminal delivery without model IO.
use super::*;
use std::io;
use crate::{
    batch::BatchFault,
    candidate_cli::jobs::summary_document::{self as command, SummaryDocumentJobCommand},
    jobs::JobWork, native_engine::decode::DecodeCancellationKind,
};

fn parsed(flags: &[&str]) -> SummaryDocumentJobCommand {
    let mut words = vec!["summarize-job", "resume", "--model", "never-opened.fnlpq", "--memory-mib", "131072",
        "--job-dir", "never-opened-job", "--key-file", "never-opened-key", "--limits", "never-opened-limits",
        "--job-id", "0123456789abcdef0123456789abcdef", "--store-results"];
    words.extend_from_slice(flags);
    SummaryDocumentJobCommand::from_matches(&command::definition().try_get_matches_from(words).unwrap()).unwrap()
}
fn lifetime(document: &SummaryDocumentLimits) -> JobLimits {
    let work = document.mapping.max_model_work;
    JobLimits { max_items: 3, max_id_bytes: 128,
        max_input_bytes_per_item: document.common.max_input_bytes + 4096,
        max_snapshot_bytes: 4 * MIB, max_result_bytes: document.mapping.reduction.max_result_bytes,
        max_spool_bytes: 256 * MIB, max_materialized_bytes: 256 * MIB, max_journal_bytes: 64 * MIB,
        max_attempts: 6, max_work: JobWork { model: work.checked_add(work).unwrap(),
            mask_node_visits: document.mapping.max_mask_visits * 2 } }
}
struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused runtime read private input"); }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused runtime published metadata"); }
    fn flush(&mut self) -> io::Result<()> { panic!("refused runtime flushed metadata"); }
}

#[test]
fn all_modes_and_retained_replay_match_complete_host_quotes_with_compact_team_prefill() {
    for mode in 0..3 {
        for retained in [false, true] {
            let mut flags = vec!["--input-encoding", "safe-bpe-v1", "--compute-threads", "4", "--prefill-rows", "7"];
            if mode > 0 { flags.push("--synthesize-summary"); }
            if mode == 2 { flags.extend(["--hierarchical-summary", "--summary-max-passes", "4"]); }
            if retained { flags.extend(["--use-retained-input", "--max-retained-input-mib", "8"]); }
            let selected = parsed(&flags);
            let document = selected.args.validate().unwrap(); let fixed = lifetime(&document);
            let limits = selected.args.lifetime_limits(document, fixed, summary::parse_options(None).unwrap()).unwrap();
            let remaining = Duration::from_millis(17_321);
            check_host_quote(&selected.args, &limits, fixed, remaining).unwrap();
            let host = host_limits(&limits, remaining);
            assert_eq!(host.native.run.max_elapsed, remaining);
            assert_eq!(limits.config.max_model_work, fixed.max_work.model);
            assert_eq!(limits.config.max_mask_visits, fixed.max_work.mask_node_visits);
            let calls = limits.config.mapping.chunks.max_chunks + limits.config.continuation_passes();
            let tokens = if mode == 0 { 0 } else { calls as u64 * u64::from(limits.config.budget.max_output_tokens) };
            assert_eq!(limits.memory.document.max_output_tokens, tokens);
            for field in 0..5 {
                let mut short = selected.args.lifetime_limits(selected.args.validate().unwrap(), fixed,
                    summary::parse_options(None).unwrap()).unwrap();
                match field {
                    0 => short.memory.document.document_workspace_bytes -= 1,
                    1 => short.memory.document.output_reservation_bytes -= 1,
                    2 => short.memory.document.max_output_tokens = tokens + 1,
                    3 => short.memory.population_buffer_bytes -= 1,
                    _ => short.document.shared.compute.workspace_bytes += 1,
                }
                assert_eq!(check_host_quote(&selected.args, &short, fixed, remaining).unwrap_err().code,
                    "int8_summary_document_job_host_quote");
            }
            if mode == 2 {
                let mut drift = limits;
                let old = drift.memory;
                drift.config.hierarchy.as_mut().unwrap().max_tokenizer_calls -= 1;
                assert_eq!(drift.memory, old);
                assert_eq!(check_host_quote(&selected.args, &drift, fixed, remaining).unwrap_err().code,
                    "int8_summary_document_job_host_quote");
            }
        }
    }
}

#[test]
fn runtime_revalidates_storage_and_policy_before_configuration_io() {
    for fault in 0..3 {
        let mut selected = parsed(&[]); let admitted = selected.args.validate().unwrap();
        match fault {
            0 => selected.args.storage.store_results = false,
            1 => selected.args.document.host.max_input_bytes = 0,
            _ => { selected.args.storage.input_retention.spool_input = true;
                selected.args.storage.input_retention.max_retained_input_mib = Some(8); }
        }
        assert_eq!(execute(selected.mode, selected.args, admitted, NoIo, &mut NoIo).unwrap_err().exit,
            ErrorCode::Usage);
    }
    assert_eq!(read_config(std::path::Path::new("never-opened.json"), job_cli::LIMIT_BYTES,
        &|| Err(CandidateError::Timeout)).unwrap_err().cancellation, Some(DecodeCancellationKind::Deadline));
}

#[test]
fn original_cancellation_survives_job_mapping_and_prevents_metadata_serialization() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, LinkedExit, Shutdown] {
        for error in [HostedJobError::Job(JobRunError::Storage(JobError::Cancelled(cause))),
            HostedJobError::Job(JobRunError::Processor(BatchFault::cancelled(cause))),
            HostedJobError::Host(HostedError::BatchSetup(BatchFault::cancelled(cause)))] {
            assert_eq!(job_failure(error).cancellation, Some(cause));
        }
        let cancellation = CancellationToken::default(); cancellation.cancel(cause);
        let failure = publish_report(&NoSerialize, &mut NoIo,
            &|| panic!("original cause precedes a later deadline"), &cancellation).unwrap_err();
        assert_eq!(failure.cancellation, Some(cause));
        assert_eq!(failure.exit, cancelled(cause).exit);
    }
}
struct NoSerialize;
impl Serialize for NoSerialize {
    fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        panic!("stopped metadata must not serialize");
    }
}

#[test]
fn mode_metadata_exposes_only_public_policy_and_preserves_terminal_flush_cancellation() {
    for flags in [&[][..], &["--synthesize-summary"][..],
        &["--synthesize-summary", "--hierarchical-summary", "--summary-max-passes", "4"][..]] {
        let selected = parsed(flags); let document = selected.args.validate().unwrap();
        let response = Response {
            protocol: "fnlp-candidate-int8-summary-document-job-v1", schema_version: 1,
            scope: "real-artifact-current-candidate", evidence: "non_authoritative", task: "summarize",
            execution: document.execution(), durable_unit: "complete_original_document",
            model_id: "fixture", source_revision: "fixture", source_root_sha256: "fixture",
            logical_model_sha256: "fixture", candidate_format: "fixture", quant_recipe: "fixture",
            summary_synthesis: document.synthesis.map(summary::SynthesisPolicy::from),
            summary_hierarchy: document.hierarchy, input_encoding: None,
            document_encoding_work_limits: None, document_encoding_work_scope: None,
            compute_threads: None, prefill_schedule: None, cohort_chunks: None, max_selected_rows: None,
            output: &true,
        };
        let value = serde_json::to_value(response).unwrap();
        assert_eq!(value["execution"], document.execution());
        assert_eq!(value.get("summary_synthesis").is_some(), document.synthesis.is_some());
        assert_eq!(value.get("summary_hierarchy").is_some(), document.hierarchy.is_some());
        for key in ["text", "source", "document", "bullets", "citations", "quotes", "results", "recipe", "key", "job_dir"] {
            assert!(value.get(key).is_none(), "{key}");
        }
    }
    struct CancelOnFlush { cancellation: CancellationToken, bytes: Vec<u8> }
    impl Write for CancelOnFlush {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { self.bytes.extend_from_slice(bytes); Ok(bytes.len()) }
        fn flush(&mut self) -> io::Result<()> {
            self.cancellation.cancel(DecodeCancellationKind::ParentCancelled);
            Err(io::Error::other("private output failure"))
        }
    }
    let cancellation = CancellationToken::default();
    let mut output = CancelOnFlush { cancellation: cancellation.clone(), bytes: Vec::new() };
    assert_eq!(publish_report(&true, &mut output, &|| Ok(Duration::from_secs(1)), &cancellation)
        .unwrap_err().cancellation, Some(DecodeCancellationKind::ParentCancelled));
    assert_eq!(output.bytes, b"true\n");
}

#[test]
fn cohort_runtime_quotes_match_all_modes_without_dense_native_or_population_double_charge() {
    for mode in 0..3 {
        for retained in [false, true] {
            let mut flags = vec!["--cohort-chunks", "3", "--max-selected-rows", "4096",
                "--compute-threads", "4", "--input-encoding", "safe-bpe-v1"];
            if mode > 0 { flags.push("--synthesize-summary"); }
            if mode == 2 { flags.extend(["--hierarchical-summary", "--summary-max-passes", "4"]); }
            if retained { flags.extend(["--use-retained-input", "--max-retained-input-mib", "8"]); }
            let selected = parsed(&flags);
            let document = selected.args.validate().unwrap(); let mut fixed = lifetime(&document);
            fixed.max_result_bytes += crate::tasks::source_planning::quantized::long::cohort::COHORT_ENVELOPE_BYTES as usize;
            let remaining = Duration::from_millis(17_321);
            let make = || selected.args.lifetime_limits(selected.args.validate().unwrap(), fixed,
                summary::parse_options(None).unwrap()).unwrap();
            let limits = make();
            check_host_quote(&selected.args, &limits, fixed, remaining).unwrap();
            assert_eq!(limits.memory.document.native, limits.cohort.unwrap().cohort.native);
            assert_eq!(limits.memory.document, limits.cohort.unwrap().document);
            for axis in 0..6 {
                let mut short = make();
                match axis {
                    0 => short.memory.document.native.kv_bytes -= 1,
                    1 => short.memory.document.document_workspace_bytes -= 1,
                    2 => short.memory.population_buffer_bytes -= 1,
                    3 => short.document.shared.compute.workspace_bytes -= 1,
                    4 => short.selected.as_mut().unwrap().max_rows_per_step += 1,
                    _ => short.cohort = None,
                }
                assert!(check_host_quote(&selected.args, &short, fixed, remaining).is_err());
            }
        }
    }
}
