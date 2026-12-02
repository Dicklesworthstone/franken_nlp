//! Model-free CLI/host admission boundaries. No session, model file, clock or
//! numerical provider is needed to price and refuse a composed request.
use super::*;
use crate::{
    candidate_cli::source_semantic::tests as fixtures,
    native_engine::strict_int8::StrictInt8Error,
    tasks::{judge::quantized::Int8JudgeError, source_planning::quantized::Int8SourceError},
};

fn quote(command: &SourceSemanticCommand, args: &CandidateArgs, limits: Limits,
    facts: SourceSemanticInputFacts) -> Int8SourceSemanticHostRequirements {
    let options = fixtures::options(limits);
    let host = Int8SourceSemanticHostLimits {
        native: NativeLimits { context_tokens: args.context_tokens, allocator_reserve_bytes: 64 * MIB,
            run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: args.max_checkpoints,
                cleanup_reserve_bytes: 65_536 } },
        masks: command.args.host.masks(), max_mask_node_visits: command.args.host.max_mask_node_visits,
        preparation_reserve_bytes: limits.preparation_bytes,
    };
    host.requirements_with_schedule(command.args.host.task_budget(limits), options.judge_budget,
        options.limits, command::judge_limits(&options), facts,
        &command.encoding_policy().unwrap(), command.prefill().unwrap()).unwrap()
}

#[test]
fn exact_process_boundary_keeps_caller_source_review_and_output_owners_live() {
    for name in ["summarize-semantic", "answer-semantic"] {
        let command = fixtures::command(name, &[]);
        let (args, mut limits) = command.validate().unwrap();
        let facts = command.input_ceiling(&fixtures::options(limits));
        let quoted = quote(&command, &args, limits, facts);
        let required = minimum_memory(&args, limits, quoted, None).unwrap();
        assert!(required > limits.weight_bytes + limits.preparation_bytes + quoted.preparation_bytes);
        limits.memory_bytes = required;
        admit_memory(&args, limits, quoted, None).unwrap();
        limits.memory_bytes -= 1;
        assert_eq!(admit_memory(&args, limits, quoted, None), Err(CandidateError::Arguments));

        // Each separately retained owner must increase the same peak. A source
        // result cannot refund the caller's owner or finance its own review.
        let mut larger = quoted; larger.preparation_bytes += 17;
        assert_eq!(minimum_memory(&args, limits, larger, None).unwrap(), required + 17);
        larger = quoted; larger.output_bytes += 23;
        assert_eq!(minimum_memory(&args, limits, larger, None).unwrap(), required + 23);
        let mut caller = limits; caller.preparation_bytes += 31;
        assert_eq!(minimum_memory(&args, caller, quoted, None).unwrap(), required + 31);
        let mut resident = limits; resident.weight_bytes += 43;
        assert_eq!(minimum_memory(&args, resident, quoted, None).unwrap(), required + 43);
    }
}

#[test]
fn prompt_morsels_and_persistent_workers_require_their_own_complete_quote() {
    for compact in [false, true] {
        let mut flags = vec!["--preparation-mib", "1024"];
        if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
        let serial = fixtures::command("answer-semantic", &flags);
        let (serial_args, serial_limits) = serial.validate().unwrap();
        let facts = serial.input_ceiling(&fixtures::options(serial_limits));
        let serial_quote = quote(&serial, &serial_args, serial_limits, facts);
        let base = minimum_memory(&serial_args, serial_limits, serial_quote, None).unwrap();

        flags.extend(["--compute-threads", "4", "--prefill-rows", "4"]);
        let command = fixtures::command("answer-semantic", &flags);
        let (args, mut limits) = command.validate().unwrap();
        let prefill = command.prefill().unwrap();
        let quoted = quote(&command, &args, limits, facts);
        let coordinator = prefill.unwrap().validate().unwrap();
        assert_eq!(quoted.native, serial_quote.native);
        assert_eq!(quoted.preparation_bytes, serial_quote.preparation_bytes);
        assert_eq!(quoted.output_bytes, serial_quote.output_bytes);
        assert_eq!(quoted.native_workspace_bytes - serial_quote.native_workspace_bytes, coordinator);
        let required = minimum_memory(&args, limits, quoted, prefill).unwrap();
        assert_eq!(required - base, coordinator + limits.compute.workspace_bytes);
        limits.memory_bytes = required;
        admit_memory(&args, limits, quoted, prefill).unwrap();
        limits.memory_bytes -= 1;
        assert_eq!(admit_memory(&args, limits, quoted, prefill), Err(CandidateError::Arguments));
        assert_eq!(minimum_memory(&args, limits, serial_quote, prefill), Err(CandidateError::Arguments));
        let mut missing_children = limits; missing_children.compute.workspace_bytes -= 1;
        assert_eq!(minimum_memory(&args, missing_children, quoted, prefill), Err(CandidateError::Arguments));
        assert_eq!(minimum_memory(&args, limits, quoted, None), Err(CandidateError::Arguments));
    }
}

#[test]
fn selected_generation_keeps_the_complete_dense_memory_quote_for_every_schedule() {
    for name in ["summarize-semantic", "answer-semantic"] {
        for compact in [false, true] {
            for (threads, rows) in [("1", None), ("3", None), ("1", Some("4")), ("3", Some("4"))] {
                let mut flags = vec!["--preparation-mib", "1024", "--compute-threads", threads];
                if let Some(rows) = rows { flags.extend(["--prefill-rows", rows]); }
                if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
                let dense = fixtures::command(name, &flags);
                let (dense_args, dense_limits) = dense.validate().unwrap();
                let facts = dense.input_ceiling(&fixtures::options(dense_limits));
                let dense_quote = quote(&dense, &dense_args, dense_limits, facts);
                flags.extend(["--selected-rows", "32"]);
                let selected = fixtures::command(name, &flags);
                let (args, limits) = selected.validate().unwrap();
                let selected_quote = quote(&selected, &args, limits, facts);
                assert_eq!(selected_quote, dense_quote);
                assert_eq!(minimum_memory(&args, limits, selected_quote, selected.prefill().unwrap()).unwrap(),
                    minimum_memory(&dense_args, dense_limits, dense_quote, dense.prefill().unwrap()).unwrap());
            }
        }
    }
}

#[test]
fn a_changed_generation_row_cap_refuses_before_starting_the_invocation() {
    struct NoInput;
    impl Read for NoInput {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> { panic!("private input opened"); }
    }
    for cap in [0, 166_145, usize::MAX] {
        let mut command = fixtures::command("answer-semantic", &[]);
        let (args, limits) = command.validate().unwrap();
        command.args.head.selected_rows = Some(cap);
        let mut output = Vec::new();
        assert_eq!(execute(command, args, limits, &mut NoInput, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}

#[test]
fn native_geometry_scratch_and_overflow_cannot_be_hidden_by_a_large_memory_ceiling() {
    let command = fixtures::command("summarize-semantic", &[]);
    let (args, mut limits) = command.validate().unwrap();
    let facts = command.input_ceiling(&fixtures::options(limits));
    let quoted = quote(&command, &args, limits, facts);
    limits.memory_bytes = u64::MAX;
    for axis in 0..4 {
        let mut bad = quoted;
        match axis { 0 => bad.native.kv_bytes -= 1, 1 => bad.native.rope_bytes -= 1,
            2 => bad.native.scratch_payload_bound -= 1, _ => bad.native_workspace_bytes -= 1 }
        assert_eq!(minimum_memory(&args, limits, bad, None), Err(CandidateError::Arguments), "axis {axis}");
    }
    let mut wrong_kv = limits; wrong_kv.kv_bytes -= 1;
    assert_eq!(minimum_memory(&args, wrong_kv, quoted, None), Err(CandidateError::Arguments));
    for axis in 0..5 {
        let mut bad = quoted; let mut overflowing = limits;
        match axis { 0 => bad.preparation_bytes = u64::MAX, 1 => bad.output_bytes = u64::MAX,
            2 => bad.native_workspace_bytes = u64::MAX, 3 => overflowing.weight_bytes = u64::MAX,
            _ => overflowing.preparation_bytes = u64::MAX }
        assert_eq!(minimum_memory(&args, overflowing, bad, None), Err(CandidateError::Arguments), "axis {axis}");
    }
    let invalid = Int8PrefillLimits { max_batch_rows: 0, max_extra_scratch_bytes: 0 };
    assert_eq!(minimum_memory(&args, limits, quoted, Some(invalid)), Err(CandidateError::Arguments));
}

#[test]
fn actual_source_geometry_may_tighten_but_never_replace_any_admitted_axis() {
    let command = fixtures::command("answer-semantic", &[]);
    let (args, limits) = command.validate().unwrap();
    let ceiling = command.input_ceiling(&fixtures::options(limits));
    let actual = SourceSemanticInputFacts { source_bytes: 64, question_bytes: 12, passage_count: 2 };
    assert!(input_fits(actual, ceiling)); assert!(input_fits(ceiling, ceiling));
    let upper = quote(&command, &args, limits, ceiling);
    let smaller = quote(&command, &args, limits, actual);
    assert!(quote_fits(smaller, upper)); assert!(quote_fits(upper, upper));
    assert!(smaller.preparation_bytes < upper.preparation_bytes);
    assert!(!quote_fits(upper, smaller));
    for axis in 0..3 {
        let mut escaped = actual;
        match axis { 0 => escaped.source_bytes = ceiling.source_bytes + 1,
            1 => escaped.question_bytes = ceiling.question_bytes + 1,
            _ => escaped.passage_count = ceiling.passage_count + 1 }
        assert!(!input_fits(escaped, ceiling), "axis {axis}");
    }
    for axis in 0..4 {
        let mut escaped = smaller;
        match axis { 0 => escaped.native.kv_bytes -= 1,
            1 => escaped.native_workspace_bytes = upper.native_workspace_bytes + 1,
            2 => escaped.preparation_bytes = upper.preparation_bytes + 1,
            _ => escaped.output_bytes = upper.output_bytes + 1 }
        assert!(!quote_fits(escaped, upper), "axis {axis}");
    }
}

#[test]
fn changed_compute_admission_refuses_before_session_options_input_or_model_io() {
    struct NoInput;
    impl Read for NoInput {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> { panic!("private input opened"); }
    }
    for axis in 0..3 {
        let command = fixtures::command("summarize-semantic", &[]);
        let (mut args, mut limits) = command.validate().unwrap();
        match axis { 0 => limits.compute.threads += 1, 1 => limits.compute.workspace_bytes += 1,
            _ => args.compute = fixtures::command("summarize-semantic", &["--compute-threads", "2"])
                .validate().unwrap().0.compute }
        let mut output = Vec::new();
        assert_eq!(execute(command, args, limits, &mut NoInput, &mut output), Err(CandidateError::Arguments));
        assert!(output.is_empty());
    }
}

#[test]
fn selected_source_response_reports_the_exact_cap_and_dense_output_stays_unchanged() {
    let original = serde_json::json!({"schema_version": 1, "scope": "real-artifact-current-candidate",
        "evidence": "non_authoritative", "output": {"fixture": "no native model run"}});
    let dense = SourceSemanticResponse { response: &original, max_selected_rows: None };
    assert_eq!(serde_json::to_vec(&dense).unwrap(), serde_json::to_vec(&original).unwrap());
    for cap in [1, 32, 166_144] {
        let selected = SourceSemanticResponse { response: &original, max_selected_rows: Some(cap) };
        let mut expected = original.clone(); expected["max_selected_rows"] = cap.into();
        assert_eq!(serde_json::to_value(&selected).unwrap(), expected);
        assert!(serde_json::to_value(&selected).unwrap().get("response").is_none());
    }
}

#[test]
fn source_and_reviewer_cancellation_survives_physical_scope_wrapping() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let expected = if matches!(cause, Timeout | Deadline) { CandidateError::Timeout } else { CandidateError::Execution };
        for stage in 0..3 {
            let error = || match stage {
                0 => Int8SourceSemanticError::Cancelled(cause),
                1 => Int8SourceSemanticError::Source(Int8SourceError::Cancelled(cause)),
                _ => Int8SourceSemanticError::Judge(Int8JudgeError::Cancelled(cause)),
            };
            assert_eq!(planning_error(error()), expected);
            let wrapped = HostedError::Scope {
                source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                physical_error: Some(Box::new(HostedError::Scope {
                    source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                    physical_error: Some(Box::new(HostedError::SourceSemantic(error()))),
                })),
            };
            assert_eq!(execution_error(wrapped), expected);
        }
        assert_eq!(execution_error(HostedError::Native(StrictInt8Error::Cancelled(cause))), expected);
        let stopped = HostedError::Stopped { stop: crate::hosted::RunStop {
            kind: cause, runtime_reason: None, runtime_checkpoint_error: None,
        }, task_error: Some(Box::new(HostedError::SourceSemantic(Int8SourceSemanticError::Accounting))) };
        assert_eq!(execution_error(stopped), expected);
    }
    assert_eq!(planning_error(Int8SourceSemanticError::InputMismatch), CandidateError::Planning);
    assert_eq!(execution_error(HostedError::SourceSemantic(Int8SourceSemanticError::Accounting)), CandidateError::Execution);
    assert_eq!(execution_error(HostedError::ModelIdentity), CandidateError::Identity);
    assert_eq!(execution_error(HostedError::ResourceDomain), CandidateError::Identity);
    assert_eq!(execution_error(HostedError::Reservation(crate::ReservationError::ArithmeticOverflow)), CandidateError::Memory);
}
