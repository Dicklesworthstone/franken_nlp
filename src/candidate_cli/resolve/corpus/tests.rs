//! Parse, fixed-policy and complete memory boundaries; no native execution.
use super::*;
use serde_json::json;

pub(in crate::candidate_cli) fn command(extra: &[&str]) -> ResolveCorpusCommand {
    parsed(extra).unwrap()
}
fn parsed(extra: &[&str]) -> Result<ResolveCorpusCommand, clap::Error> {
    let mut argv = vec!["resolve-corpus", "--discover-entities", "--policy", "private-policy.json",
        "--model", "private-model.fnlpq", "--memory-mib", "16384", "--graph-reserve-mib", "256"];
    argv.extend_from_slice(extra);
    ResolveCorpusCommand::from_matches(&definition().try_get_matches_from(argv)?)
}
pub(in crate::candidate_cli) fn policy() -> Policy {
    Policy::parse(&json!({"ner":{"types":["person","organization"],"max_entities":8,"max_mention_scalars":64},
        "options":{"blocking":"exact_surface","context_scalars":128,"minimum_margin_milli":1000}}).to_string()).unwrap()
}
struct NoIo;
impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private source read") } }
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("private output written") }
    fn flush(&mut self) -> io::Result<()> { panic!("private output flushed") }
}

#[test]
fn explicit_discovery_and_fixed_policy_are_required_and_generation_overrides_are_absent() {
    for extra in [vec![], vec!["--discover-entities"], vec!["--policy", "policy.json"]] {
        let mut argv = vec!["resolve-corpus", "--model", "model.fnlpq", "--memory-mib", "16384"];
        argv.extend(extra); assert!(definition().try_get_matches_from(argv).is_err());
    }
    for flags in [vec!["--seed", "1"], vec!["--schema", "private"], vec!["--stop", "END"],
        vec!["--think"], vec!["--cohort-pairs", "2"], vec!["--max-new-tokens", "8"]] {
        assert!(parsed(&flags).is_err());
    }
    let cmd = command(&[]); let (_, limits) = cmd.validate().unwrap();
    assert_eq!(limits.transport.max_corpus_bytes, 1_048_576);
    assert_eq!(limits.transport.max_document_bytes, 1_048_576);
}

#[test]
fn duplicate_unknown_and_omitted_policy_fields_cannot_override_execution_authority() {
    let good = json!({"ner":{"types":["person"],"max_entities":8,"max_mention_scalars":64},
        "options":{"blocking":"exact_surface","context_scalars":128,"minimum_margin_milli":1000}});
    for field in ["documents", "mentions", "scores", "work", "budget", "model", "compute_threads", "schedule"] {
        let mut changed = good.clone(); changed[field] = json!({}); assert!(Policy::parse(&changed.to_string()).is_err());
    }
    for missing in ["ner", "options"] {
        let mut changed = good.clone(); changed.as_object_mut().unwrap().remove(missing);
        assert!(Policy::parse(&changed.to_string()).is_err());
    }
    for text in ["{}", "[]", "null", r#"{"ner":{},"ner":{},"options":{}}"#,
        r#"{"ner":{},"\u006eer":{},"options":{}}"#] { assert!(Policy::parse(text).is_err()); }
    for (field, value) in [("context_scalars", 2049), ("minimum_margin_milli", 0), ("minimum_margin_milli", 1_000_001)] {
        let mut changed = good.clone(); changed["options"][field] = json!(value); assert!(Policy::parse(&changed.to_string()).is_err());
    }
    assert_eq!(Policy::parse(&" ".repeat(POLICY_BYTES + 1)).err().unwrap().code, "entity_corpus_policy_bytes");
}

#[test]
fn epochs_chunks_workers_and_prefill_never_multiply_whole_invocation_allowances() {
    let plain = command(&[]); let (_, a) = plain.validate().unwrap(); let base = plain.configuration(a.common, policy()).unwrap();
    let mut scheduled = command(&["--chunked", "--compute-threads", "4", "--prefill-rows", "3"]);
    scheduled.stream.max_records = 100_000; scheduled.stream.max_snapshots = 100_000;
    let (_, b) = scheduled.validate().unwrap(); let task = scheduled.configuration(b.common, policy()).unwrap();
    assert_eq!(task.max_model_work, base.max_model_work); assert_eq!(task.scoring.max_model_work, base.scoring.max_model_work);
    assert_eq!(task.masks.max_visits_per_run, base.masks.max_visits_per_run); assert_eq!(task.verification, base.verification);
    assert_eq!(b.common.compute.threads, 4);
    assert_eq!(scheduled.resolution.prefill.limits().unwrap().unwrap().max_batch_rows, 3);
    let (chunks, max_chunks) = scheduled.chunks(&task).unwrap(); assert_eq!(chunks.unwrap().max_chunks, 64); assert_eq!(max_chunks, 1024);
    assert_eq!(task.scoring.planning.per_head.max_output_tokens, 2); assert_eq!(task.ner_budget.max_output_tokens, 256);
}

#[test]
fn compact_phase_ledgers_are_explicit_lifetime_caps_and_byte_default_has_no_workspace() {
    let plain = command(&[]); assert_eq!(plain.encoding_limits().unwrap(), None); assert_eq!(plain.encoding_workspace().unwrap(), 0);
    for flag in ["--max-total-tokenizer-input-bytes", "--max-total-tokenizer-output-tokens",
        "--max-total-tokenizer-pair-checks", "--max-total-tokenizer-pair-bytes", "--max-tokenizer-pair-checks"] {
        assert!(parsed(&[flag, "1"]).is_err());
    }
    let cmd = command(&["--input-encoding", "safe-bpe-v1", "--max-tokenizer-input-bytes", "4096",
        "--max-tokenizer-output-tokens", "2048", "--max-tokenizer-pair-checks", "1024", "--max-tokenizer-pair-bytes", "8192",
        "--max-total-tokenizer-input-bytes", "1000000", "--max-total-tokenizer-output-tokens", "500000",
        "--max-total-tokenizer-pair-checks", "2000000", "--max-total-tokenizer-pair-bytes", "10000000"]);
    assert_eq!(cmd.encoding_limits().unwrap().unwrap(), SafeBpeWorkLimits { max_input_bytes: 1_000_000,
        max_output_tokens: 500_000, max_pair_checks: 2_000_000, max_pair_bytes: 10_000_000 });
    assert!(cmd.encoding_workspace().unwrap() > 0); cmd.validate().unwrap();
    for flag in ["--max-total-tokenizer-input-bytes", "--max-total-tokenizer-output-tokens",
        "--max-total-tokenizer-pair-checks", "--max-total-tokenizer-pair-bytes"] {
        assert!(parsed(&["--input-encoding", "safe-bpe-v1", flag, "0"]).is_err());
        assert!(parsed(&["--input-encoding", "safe-bpe-v1", flag, "18446744073709551615"]).is_err());
    }
}

#[test]
fn malformed_transport_or_schedule_is_refused_before_any_reader_or_writer_use() {
    for flags in [vec!["--max-records", "0"], vec!["--max-snapshots", "0"], vec!["--max-total-input-bytes", "0"],
        vec!["--max-total-output-bytes", "1"], vec!["--max-line-bytes", "0"], vec!["--max-document-bytes", "1048577"],
        vec!["--max-grounding-fields", "0"], vec!["--max-grounding-matches", "0"], vec!["--max-grounding-scan-steps", "0"],
        vec!["--compute-threads", "0"], vec!["--compute-threads", "65"], vec!["--prefill-rows", "0"]] {
        let cmd = command(&flags); assert!(cmd.execute_owned(NoIo, NoIo).is_err(), "{flags:?}");
    }
}
#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn disabled_profile_refuses_owned_io_without_partial_output() {
    assert_eq!(command(&[]).execute_owned(NoIo, NoIo).unwrap_err().code, "entity_corpus_profile_unavailable");
}

