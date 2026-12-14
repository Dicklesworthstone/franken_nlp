//! Admission and command contracts only; no synthetic native success.
use super::*;

fn command(task: &str, count: &str, extra: &[&str]) -> CandidateCommand {
    let mut argv = vec!["candidate", task, "--model", "private-model.fnlpq",
        "--memory-mib", "8192", "--samples", count, "--private-prefix", "--seed", "42"];
    argv.extend_from_slice(extra);
    let matches = super::super::definition().try_get_matches_from(argv).unwrap();
    CandidateCommand::from_matches(&matches).unwrap()
}

fn selected(count: &str, extra: &[&str]) -> (CandidateArgs, Args) {
    let CandidateCommand::TextSamples { args, samples, .. } = command("generate", count, extra)
        else { panic!("expected the explicit repeated-sample route") };
    (args, samples)
}

struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private IO before admission") }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("publication before completion") }
    fn flush(&mut self) -> io::Result<()> { panic!("flush before completion") }
}

#[test]
fn retention_and_multiple_samples_require_explicit_opt_in_and_replay_seed() {
    for extra in [
        vec!["--samples", "2", "--seed", "42"],
        vec!["--private-prefix"],
        vec!["--samples", "2", "--private-prefix"],
        vec!["--max-total-forward-positions", "1000"],
    ] {
        let mut argv = vec!["candidate", "generate", "--model", "private.fnlpq", "--memory-mib", "8192"];
        argv.extend(extra);
        assert!(super::super::definition().try_get_matches_from(argv).is_err());
    }
    for task in ["generate", "chat"] {
        let CandidateCommand::TextSamples { task: actual, args, samples } = command(task, "3", &[])
            else { panic!("sample route absent") };
        assert_eq!(actual, if task == "generate" { Task::Generate } else { Task::Chat });
        assert_eq!(samples.samples, 3);
        assert!(admit(&args, samples).is_ok());
    }
    let matches = super::super::definition().try_get_matches_from([
        "candidate", "generate", "--model", "private.fnlpq", "--memory-mib", "8192", "--seed", "42",
    ]).unwrap();
    assert!(matches!(CandidateCommand::from_matches(&matches).unwrap(), CandidateCommand::Text { .. }));
}

#[test]
fn unsupported_streaming_and_missing_retention_never_silently_choose_cold_execution() {
    assert!(super::super::definition().try_get_matches_from([
        "candidate", "stream", "generate", "--model", "private.fnlpq", "--memory-mib", "8192",
        "--samples", "2", "--private-prefix", "--seed", "42",
    ]).is_err());
    for extra in [vec!["--compute-threads", "2"], vec!["--prefill-rows", "1"],
        vec!["--prefill-rows", "8", "--compute-threads", "4"]] {
        assert!(matches!(command("generate", "2", &extra).execute(&mut NoIo, &mut NoIo),
            Err(CandidateError::Arguments)));
    }
}

#[test]
fn sample_count_quota_and_zero_work_axes_refuse_before_private_io() {
    for count in ["0", "33", "18446744073709551615"] {
        let parsed = super::super::definition().try_get_matches_from([
            "candidate", "generate", "--model", "private.fnlpq", "--memory-mib", "8192",
            "--samples", count, "--private-prefix", "--seed", "42",
        ]);
        if let Ok(matches) = parsed {
            assert!(matches!(CandidateCommand::from_matches(&matches).unwrap()
                .execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments)));
        }
    }
    for extra in [
        vec!["--max-checkpoints", "7"],
        vec!["--max-total-forward-positions", "0"],
        vec!["--max-total-projected-logits", "0"],
        vec!["--max-total-attention-pairs", "0"],
        vec!["--max-total-dot-products", "0"],
        vec!["--max-total-multiply-accumulates", "0"],
    ] {
        assert!(matches!(command("chat", "2", &extra).execute(&mut NoIo, &mut NoIo),
            Err(CandidateError::Arguments)));
    }
}

#[test]
fn the_original_checkpoint_allowance_is_partitioned_once_without_rounding_up() {
    let (mut args, samples) = selected("3", &[]);
    args.max_checkpoints = 103;
    let (_, bounds) = admit(&args, samples).unwrap();
    assert_eq!(bounds.checkpoint_share, 20);
    assert_eq!(bounds.reserved_checkpoints, 100);
    assert!(bounds.reserved_checkpoints <= args.max_checkpoints);
    // One planning/finalization share, one prefix preparation, and three
    // independent continuations. The unused remainder is never renewed.
    assert_eq!(bounds.reserved_checkpoints, bounds.checkpoint_share * (samples.samples as u64 + 2));
}

#[test]
fn native_admission_counts_one_prefill_and_every_continuation_on_all_axes() {
    let (args, samples) = selected("4", &[]);
    let (limits, bounds) = admit(&args, samples).unwrap();
    let prefill = Int8Work::for_sequence(0, limits.max_prompt_tokens, 0).unwrap();
    let suffix = Int8Work::for_sequence(limits.max_prompt_tokens, args.max_new_tokens - 1,
        args.max_new_tokens * NANBEIGE_VOCAB_SIZE).unwrap();
    assert_eq!(bounds.work, prefill.checked_add(repeat_work(suffix, 4).unwrap()).unwrap());
    assert_eq!(bounds.work.forward_positions, limits.max_prompt_tokens as u64 + 4 * (args.max_new_tokens as u64 - 1));
    assert_eq!(bounds.work.projected_logits, 4 * args.max_new_tokens as u64 * NANBEIGE_VOCAB_SIZE as u64);
    assert!(bounds.work.attention_pairs > prefill.attention_pairs);
    assert!(bounds.work.projections.multiply_accumulates > prefill.projections.multiply_accumulates);
}

#[test]
fn each_total_native_axis_can_tighten_the_original_invocation_without_affecting_other_axes() {
    let (args, samples) = selected("4", &[]);
    let (_, original) = admit(&args, samples).unwrap();
    for flag in ["--max-total-forward-positions", "--max-total-projected-logits",
        "--max-total-attention-pairs", "--max-total-dot-products", "--max-total-multiply-accumulates"] {
        let (args, samples) = selected("4", &[flag, "1"]);
        let (_, tightened) = admit(&args, samples).unwrap();
        assert!(!fits(original.work, tightened.work));
        assert!(fits(tightened.work, original.work));
    }
}

#[test]
fn one_token_samples_pay_heads_without_fabricating_private_forward_positions() {
    let (args, samples) = selected("32", &["--max-new-tokens", "1", "--context-tokens", "128"]);
    let (limits, bounds) = admit(&args, samples).unwrap();
    assert_eq!(bounds.work.forward_positions, limits.max_prompt_tokens as u64);
    assert_eq!(bounds.work.projected_logits, 32 * NANBEIGE_VOCAB_SIZE as u64);
    assert_eq!(bounds.work.attention_pairs,
        Int8Work::for_sequence(0, limits.max_prompt_tokens, 0).unwrap().attention_pairs);
}

#[test]
fn complete_retained_results_and_whole_response_staging_are_admitted_together() {
    let (mut args, mut samples) = selected("1", &["--max-output-bytes", "1048576"]);
    let (_, one) = admit(&args, samples).unwrap();
    samples.samples = 32;
    assert!(matches!(admit(&args, samples), Err(CandidateError::Arguments)));
    args.preparation_mib = 1024;
    args.memory_mib = 16384;
    let (limits, many) = admit(&args, samples).unwrap();
    assert_eq!(many.result_bytes, limits.result_bytes * 32 + 8192);
    assert!(many.result_bytes > one.result_bytes * 16);
    args.memory_mib = args.max_weight_mib;
    assert!(matches!(admit(&args, samples), Err(CandidateError::Arguments)));
}

#[test]
fn native_multiplication_and_memory_sum_cannot_wrap() {
    let mut work = Int8Work::default();
    for axis in 0..5 {
        match axis {
            0 => work.forward_positions = u64::MAX,
            1 => work.projected_logits = u64::MAX,
            2 => work.attention_pairs = u64::MAX,
            3 => work.projections.dot_products = u64::MAX,
            _ => work.projections.multiply_accumulates = u64::MAX,
        }
        assert!(repeat_work(work, 2).is_err());
        work = Int8Work::default();
    }
    assert!(sum(&[u64::MAX, 1]).is_err());
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn the_default_build_refuses_even_a_valid_explicit_sample_request_before_io() {
    assert!(matches!(command("generate", "2", &[]).execute(&mut NoIo, &mut NoIo),
        Err(CandidateError::Unavailable)));
}
