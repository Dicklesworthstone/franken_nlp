//! Pure resident quote checks, including the actual serial/team distinction.
use super::*;
use crate::candidate_cli::sampled_sentiment::map::corpus::{self as command, Command};

fn admitted(extra: &[&str]) -> (SampledSentimentMapCommand, MapLimits, Envelope) {
    let mut argv = vec!["sentiment-sampled-corpus", "--model", "never-opened.fnlpq",
        "--memory-mib", "65536",
        "--seed", "4545454545454545454545454545454545454545454545454545454545454545"];
    argv.extend_from_slice(extra);
    Command::from_matches(&command::definition().try_get_matches_from(argv).unwrap())
        .unwrap().admit().unwrap()
}

#[test]
fn independent_host_quote_covers_transport_encoder_prefill_and_every_worker() {
    for width in ["1", "2", "4", "64"] {
        for rows in [None, Some("4")] {
            for encoding in ["byte-fallback", "safe-bpe-v1"] {
                let mut args = vec!["--compute-threads", width, "--input-encoding", encoding];
                if let Some(rows) = rows { args.extend(["--prefill-rows", rows]); }
                let (command, limits, envelope) = admitted(&args);
                let host = configuration(&command, &limits, &envelope).unwrap();
                check_quote(&limits, &envelope, &host, false).unwrap();
                let base = host.requirements().unwrap();
                assert_eq!(base.input_bytes, limits.memory.input_bytes + envelope.transport_bytes);
                let extra = limits.prefill.map(|p| p.validate().unwrap()).unwrap_or(0);
                assert_eq!(base.workspace_bytes, limits.memory.workspace_bytes + extra);
                if width != "1" {
                    let team = host.requirements_with_threads(width.parse().unwrap()).unwrap();
                    assert_eq!(team.workspace_bytes, base.workspace_bytes + limits.shared.compute.workspace_bytes);
                    assert_eq!(team.input_bytes, base.input_bytes);
                    assert_eq!(team.output_reservation_bytes, base.output_reservation_bytes);
                }
            }
        }
    }
}

#[test]
fn mismatched_admission_refuses_dropped_transport_output_or_prompt_storage() {
    let args = ["--compute-threads", "4", "--prefill-rows", "4", "--input-encoding", "safe-bpe-v1"];
    for axis in 0..7 {
        let (command, mut limits, mut envelope) = admitted(&args);
        let host = configuration(&command, &limits, &envelope).unwrap();
        match axis {
            0 => envelope.transport_bytes -= 1,
            1 => limits.memory.input_bytes -= 1,
            2 => limits.memory.workspace_bytes -= 1,
            3 => limits.memory.output_reservation_bytes -= 1,
            4 => limits.memory.max_output_tokens -= 1,
            5 => limits.memory.max_output_bytes -= 1,
            _ => limits.minimum_memory_bytes = limits.shared.memory_bytes + 1,
        }
        assert_eq!(check_quote(&limits, &envelope, &host, false).unwrap_err().exit,
            ErrorCode::Usage, "axis {axis}");
    }
    let (command, limits, envelope) = admitted(&args);
    let mut host = configuration(&command, &limits, &envelope).unwrap();
    host.document.prefill = None;
    assert_eq!(check_quote(&limits, &envelope, &host, false).unwrap_err().exit, ErrorCode::Usage);
}

#[test]
fn item_caps_and_population_allowance_are_not_interchanged_by_host_configuration() {
    let (command, limits, envelope) = admitted(&[
        "--max-document-forward-positions", "32768",
        "--max-document-mask-node-visits", "10000000"]);
    let host = configuration(&command, &limits, &envelope).unwrap();
    check_quote(&limits, &envelope, &host, false).unwrap();
    assert_eq!(host.document.mapping.max_model_work.forward_positions, 32768);
    assert_eq!(host.max_model_work.forward_positions, 1_048_576);
    assert_eq!(host.document.max_mask_node_visits, 10_000_000);
    assert_eq!(host.max_mask_node_visits, 1_000_000_000_000);
    assert_eq!(host.transport.max_work.forward_positions, host.max_model_work.forward_positions);
    assert_eq!(host.task, limits.task);
    assert_eq!(host.encoding, limits.encoding);
}

#[test]
fn selected_projection_reaches_resident_document_configuration_and_keeps_full_storage() {
    let (command, limits, envelope) = admitted(&["--max-selected-rows", "4096",
        "--compute-threads", "4", "--prefill-rows", "7"]);
    let host = configuration(&command, &limits, &envelope).unwrap();
    assert_eq!(host.document.selected_rows, command.sampled.selected_rows().unwrap());
    check_quote(&limits, &envelope, &host, false).unwrap();
    let mut dense = host.clone(); dense.document.selected_rows = None;
    assert_eq!(host.requirements_with_threads(4).unwrap(), dense.requirements_with_threads(4).unwrap());
}

#[test]
fn terminal_cancellation_remains_typed_through_population_error_classification() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
        RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let error = HostedError::BatchSetup(crate::batch::BatchFault::cancelled(cause));
        let failure = map_host_failure(error);
        assert_eq!(failure.cancellation, Some(cause));
        assert_eq!(failure.exit, cancelled(cause).exit);
    }
}

#[test]
fn reused_resident_quotes_compose_with_both_native_schedules_and_projection_profiles() {
    use crate::native_engine::constrained_int8::json_sampling_reuse_workspace_bytes;
    for width in ["1", "4"] {
        for rows in [None, Some("4")] {
            for encoding in ["byte-fallback", "safe-bpe-v1"] {
                for selected in [false, true] {
                    let mut flags = vec!["--compute-threads", width, "--input-encoding", encoding,
                        "--max-document-forward-positions", "32768",
                        "--max-document-mask-node-visits", "10000000"];
                    if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
                    if selected { flags.extend(["--max-selected-rows", "4096"]); }
                    let (cold, cold_limits, cold_envelope) = admitted(&flags);
                    let cold_host = configuration(&cold, &cold_limits, &cold_envelope).unwrap();
                    check_quote(&cold_limits, &cold_envelope, &cold_host, false).unwrap();
                    assert!(check_quote(&cold_limits, &cold_envelope, &cold_host, true).is_err());
                    flags.push("--reuse-prefill");
                    let (command, limits, envelope) = admitted(&flags);
                    let host = configuration(&command, &limits, &envelope).unwrap();
                    assert!(command.sampled.reuse_prefill);
                    assert_eq!(host.document.max_sampler_bytes,
                        json_sampling_reuse_workspace_bytes(host.document.options.samples).unwrap());
                    check_quote(&limits, &envelope, &host, true).unwrap();
                    let base = host.requirements_reusing_prefill().unwrap();
                    let prefill = limits.prefill.map(|p| p.validate().unwrap()).unwrap_or(0);
                    assert_eq!(base.input_bytes, limits.memory.input_bytes + envelope.transport_bytes);
                    assert_eq!(base.workspace_bytes, limits.memory.workspace_bytes + prefill);
                    let scheduled = if width == "1" { base }
                        else { host.requirements_reusing_prefill_with_threads(width.parse().unwrap()).unwrap() };
                    assert_eq!(scheduled.workspace_bytes,
                        base.workspace_bytes + limits.shared.compute.workspace_bytes);
                    assert_eq!(scheduled.input_bytes, base.input_bytes);
                    assert_eq!(scheduled.output_reservation_bytes, base.output_reservation_bytes);
                    assert_eq!(host.document.mapping.max_model_work, cold_host.document.mapping.max_model_work);
                    assert_eq!(host.max_model_work, cold_host.max_model_work);
                    assert_eq!(host.document.max_mask_node_visits, cold_host.document.max_mask_node_visits);
                    assert_eq!(host.max_mask_node_visits, cold_host.max_mask_node_visits);
                    assert_eq!(host.transport, cold_host.transport);
                    assert_eq!(host.encoding, cold_host.encoding);
                    assert_eq!(super::super::map_execution(&host.document, true), if selected {
                        INT8_SAMPLED_SENTIMENT_MAP_SPARSE_REUSED_PREFILL_EXECUTION
                    } else { INT8_SAMPLED_SENTIMENT_MAP_REUSED_PREFILL_EXECUTION });
                    let mut short = host.clone(); short.document.max_sampler_bytes -= 1;
                    assert!(check_quote(&limits, &envelope, &short, true).is_err());
                }
            }
        }
    }
}

struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        panic!("refused reused population read input");
    }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        panic!("refused reused population wrote output");
    }
    fn flush(&mut self) -> std::io::Result<()> {
        panic!("refused reused population flushed output");
    }
}

#[test]
fn reuse_cannot_be_enabled_after_a_smaller_resident_admission() {
    for width in ["1", "4"] {
        let (mut command, limits, envelope) = admitted(&["--compute-threads", width, "--prefill-rows", "4"]);
        command.sampled.reuse_prefill = true;
        let failure = execute(command, limits, envelope, NoIo, NoIo).unwrap_err();
        assert_eq!(failure.exit, ErrorCode::Usage);
        assert_eq!(failure.code, "int8_sampled_sentiment_corpus_memory_quote");
    }
}
