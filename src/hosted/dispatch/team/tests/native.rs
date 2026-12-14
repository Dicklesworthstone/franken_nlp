//! Actual pinned scoped workers and the actual persistent command loop.
//! Tiny projection fixtures are not whole-model quality/parity evidence.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::native_engine::{portable_int8::{ActivationBuffer, LinearRows, ProjectionLedger},
    strict_int4::{weights::projection_fixture, projection::Int4ProjectionKind}};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
fn limits(checkpoints: u64) -> RunLimits {
    RunLimits { max_elapsed: Duration::from_secs(60), max_checkpoints: checkpoints, cleanup_reserve_bytes: 65536 }
}
fn expected(weights: &Int4ModelWeights, operation: Int4ProjectionOp, input: &ActivationBuffer,
    rows: LinearRows<'_>) -> (Vec<f32>, Vec<Bf16>) {
    let linear = weights.projection(operation).unwrap();
    let count = rows.checked_count(linear.rows()).unwrap();
    let mut floats = vec![0.0; count];
    let mut bf16 = vec![Bf16::default(); count];
    let mut scratch = vec![0; linear.scratch_len()];
    let work = linear.planned_work(rows).unwrap();
    linear.project_f32_into(input, rows, &mut floats, &mut scratch,
        &mut ProjectionLedger::new(work), &mut Continue).unwrap();
    linear.project_bf16_into(input, rows, &mut bf16, &mut scratch,
        &mut ProjectionLedger::new(work), &mut Continue).unwrap();
    (floats, bf16)
}
fn track_children(workspace: &mut Workspace) -> Arc<AtomicUsize> {
    let dropped = Arc::new(AtomicUsize::new(0));
    for child in &mut workspace.children { child.observe_drop(Arc::clone(&dropped)); }
    dropped
}

#[test]
fn admitted_state_survives_every_real_worker_until_join_on_success_refusal_cancel_and_panic() {
    struct State { children: Arc<AtomicUsize>, dropped: Arc<AtomicUsize>, expected: usize }
    impl Drop for State {
        fn drop(&mut self) {
            assert_eq!(self.children.load(Ordering::SeqCst), self.expected,
                "input/native/output admission must outlive every physical worker buffer");
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }
    #[derive(Clone, Copy, Debug)]
    enum Exit { Success, Refusal, Cancellation, WorkerPanic, CoordinatorPanic, DrainCancellation,
        PreCancelled, FinalizerRefusal, FinalizerPanic }
    for exit in [Exit::Success, Exit::Refusal, Exit::Cancellation, Exit::WorkerPanic,
        Exit::CoordinatorPanic, Exit::DrainCancellation, Exit::PreCancelled,
        Exit::FinalizerRefusal, Exit::FinalizerPanic] {
        for batch_rows in [1, 3] {
            let (weights, _) = projection_fixture(4); let width = 3;
            let mut workspace = Workspace::with_batch_rows(width, 4, batch_rows).unwrap();
            if matches!(exit, Exit::WorkerPanic) { workspace.panic_worker = Some(1); }
            let token = CancellationToken::default();
            if matches!(exit, Exit::DrainCancellation) {
                workspace.cancel_on_exit = Some((token.clone(), DecodeCancellationKind::Deadline));
            }
            if matches!(exit, Exit::PreCancelled) { token.cancel(DecodeCancellationKind::Deadline); }
            let children = track_children(&mut workspace);
            let dropped = Arc::new(AtomicUsize::new(0));
            let state = State { children: Arc::clone(&children), dropped: Arc::clone(&dropped), expected: width - 1 };
            let shared = RunShared::new(limits(100_000), token.clone()).unwrap();
            let outcome = catch_unwind(AssertUnwindSafe(|| run_scope_with_state(&Cx::for_testing(),
                &weights, &mut workspace, width, PackedInt4Kernel::scalar(), shared, state,
                |_, state, control, executor| {
                    assert!(!matches!(exit, Exit::PreCancelled), "cancelled formation entered native work");
                    assert_eq!(state.dropped.load(Ordering::SeqCst), 0);
                    let mut output = vec![Bf16::default(); 3 * batch_rows];
                    executor.project_batch_bf16_into(Int4ProjectionOp::Head, &batch_inputs(batch_rows),
                        LinearRows::Selected(&[0, 3, 5]), &mut output, control).map_err(native_error)?;
                    match exit {
                        Exit::Refusal => Err(HostedError::Limits("injected owned-state refusal")),
                        Exit::Cancellation => { token.cancel(DecodeCancellationKind::Deadline); Ok(()) },
                        Exit::CoordinatorPanic => panic!("injected owned-state coordinator panic"),
                        _ => Ok(()),
                    }
                }, |value, state| {
                    assert_eq!(children.load(Ordering::SeqCst), width - 1);
                    assert_eq!(dropped.load(Ordering::SeqCst), 0,
                        "state remains owned through the post-join finalizer");
                    assert_eq!(state.expected, width - 1);
                    if matches!(exit, Exit::FinalizerRefusal) {
                        return Err(HostedError::Limits("injected terminal writer refusal"));
                    }
                    if matches!(exit, Exit::FinalizerPanic) { panic!("injected terminal writer panic"); }
                    Ok(value)
                })));
            assert_eq!(children.load(Ordering::SeqCst), width - 1, "{exit:?}");
            assert_eq!(dropped.load(Ordering::SeqCst), 1, "{exit:?}");
            match exit {
                Exit::Success => outcome.unwrap().unwrap(),
                Exit::CoordinatorPanic | Exit::FinalizerPanic => assert!(outcome.is_err()),
                Exit::Refusal => assert!(matches!(outcome.unwrap(),
                    Err(HostedError::Limits("injected owned-state refusal")))),
                Exit::FinalizerRefusal => assert!(matches!(outcome.unwrap(),
                    Err(HostedError::Limits("injected terminal writer refusal")))),
                Exit::WorkerPanic => assert!(matches!(outcome.unwrap(), Err(HostedError::Scope { .. }))),
                _ => assert!(matches!(outcome.unwrap(), Err(HostedError::Stopped {
                    stop: RunStop { kind: DecodeCancellationKind::Deadline, .. }, .. }))),
            }
        }
    }
}

#[test]
fn one_team_reuses_real_workers_for_full_selected_and_both_projection_rails() {
    for width in [2, 3, 7, 16] {
        let (weights, input) = projection_fixture(4);
        let mut workspace = Workspace::new(width, 4).unwrap();
        let dropped = track_children(&mut workspace);
        let shared = RunShared::new(limits(100_000), CancellationToken::default()).unwrap();
        let stats = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
            PackedInt4Kernel::scalar(), shared, |weights, control, executor| {
            let selected = [0, 3, 5];
            let operations = [Int4ProjectionOp::Head,
                Int4ProjectionOp::Layer { layer: 3, kind: Int4ProjectionKind::Gate },
                Int4ProjectionOp::Layer { layer: 17, kind: Int4ProjectionKind::Query }];
            for _ in 0..4 {
                for operation in operations {
                    for rows in [LinearRows::All, LinearRows::Selected(&selected)] {
                        let (expected_float, expected_bf16) = expected(weights, operation, &input, rows);
                        let mut actual_float = vec![f32::NAN; expected_float.len()];
                        let mut actual_bf16 = vec![Bf16::from_bits(0xffff); expected_bf16.len()];
                        executor.project_f32_into(operation, &input, rows, &mut actual_float, control).map_err(native_error)?;
                        executor.project_bf16_into(operation, &input, rows, &mut actual_bf16, control).map_err(native_error)?;
                        assert_eq!(actual_float.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected_float.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                        assert_eq!(actual_bf16, expected_bf16);
                    }
                }
            }
            assert_eq!(dropped.load(Ordering::SeqCst), 0, "one buffer set per persistent child must survive all operators");
            Ok(executor.stats())
        }).unwrap();
        assert_eq!(stats.team_width, width);
        assert_eq!(stats.completed_projections, 48);
        assert_eq!(stats.completed_rows, 248);
        assert_eq!(stats.completed_worker_rows, match width { 2 => 112, 3 => 160, 7 => 192, 16 => 200, _ => unreachable!() });
        assert_eq!(dropped.load(Ordering::SeqCst), width - 1, "every child buffer drains before the scope returns");
    }
}

fn batch_inputs(rows: usize) -> Vec<ActivationBuffer> {
    (0..rows).map(|lane| {
        let mut input = ActivationBuffer::try_new(6).unwrap();
        let values: Vec<_> = (0..6).map(|i| Bf16::from_f32(
            ((i * 7 + lane * 11) % 17) as f32 - 8.0)).collect();
        input.encode_bf16(&values).unwrap(); input
    }).collect()
}

#[test]
fn one_sealed_team_composes_batch_morsels_selected_rows_and_single_row_decode() {
    for width in [2, 3, 7, 16] {
        let (weights, input) = projection_fixture(4);
        let mut workspace = Workspace::with_batch_rows(width, 4, 5).unwrap();
        let dropped = track_children(&mut workspace);
        let shared = RunShared::new(limits(100_000), CancellationToken::default()).unwrap();
        let stats = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
            PackedInt4Kernel::scalar(), shared, |weights, control, executor| {
            assert_eq!(executor.max_batch_rows(), 5);
            let selected = [0, 3, 5];
            let operations = [Int4ProjectionOp::Head,
                Int4ProjectionOp::Layer { layer: 3, kind: Int4ProjectionKind::Gate },
                Int4ProjectionOp::Layer { layer: 17, kind: Int4ProjectionKind::Query }];
            for copies in [1, 3, 5] {
                let inputs = batch_inputs(copies);
                for operation in operations {
                    for rows in [LinearRows::All, LinearRows::Selected(&selected)] {
                        let reference: Vec<_> = inputs.iter().flat_map(|input|
                            expected(weights, operation, input, rows).1).collect();
                        let mut actual = vec![Bf16::from_bits(0xffff); reference.len()];
                        executor.project_batch_bf16_into(operation, &inputs, rows, &mut actual,
                            control).map_err(native_error)?;
                        assert_eq!(actual, reference);
                    }
                }
                let rows = LinearRows::Selected(&selected);
                let (reference, _) = expected(weights, Int4ProjectionOp::Head, &input, rows);
                let mut actual = [f32::NAN; 3];
                executor.project_f32_into(Int4ProjectionOp::Head, &input, rows, &mut actual,
                    control).map_err(native_error)?;
                let expected_bits: Vec<_> = reference.iter().map(|v| v.to_bits()).collect();
                assert_eq!(actual.map(f32::to_bits).as_slice(), expected_bits.as_slice());
                assert_eq!(dropped.load(Ordering::SeqCst), 0);
            }
            Ok(executor.stats())
        }).unwrap();
        assert_eq!(stats.team_width, width); assert_eq!(stats.completed_projections, 21);
        assert_eq!(stats.completed_rows, 288);
        assert_eq!(stats.completed_worker_rows, match width { 2 => 129, 3 => 186, 7 => 222, 16 => 231, _ => unreachable!() });
        assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
    }
}

#[test]
fn oversized_batch_refuses_without_math_and_still_drains_the_sealed_team() {
    let (weights, _) = projection_fixture(4); let width = 3;
    let mut workspace = Workspace::with_batch_rows(width, 4, 2).unwrap();
    let dropped = track_children(&mut workspace);
    let shared = RunShared::new(limits(10_000), CancellationToken::default()).unwrap();
    let result = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
        PackedInt4Kernel::scalar(), shared, |_, control, executor| {
        let sentinel = Bf16::from_bits(0x4111); let mut output = [sentinel; 30];
        let result = executor.project_batch_bf16_into(Int4ProjectionOp::Head, &batch_inputs(3),
            LinearRows::All, &mut output, control);
        assert_eq!(result, Err(StrictInt4Error::ProjectionExecutor));
        assert_eq!(executor.stats().completed_projections, 0); assert_eq!(output, [sentinel; 30]);
        result.map_err(native_error)
    });
    assert!(result.is_err()); assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
}

#[test]
fn batched_worker_panic_drains_all_owned_input_and_output_rows() {
    let (weights, _) = projection_fixture(4); let width = 4;
    let mut workspace = Workspace::with_batch_rows(width, 4, 5).unwrap();
    workspace.panic_worker = Some(1);
    let dropped = track_children(&mut workspace);
    let shared = RunShared::new(limits(10_000), CancellationToken::default()).unwrap();
    let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
        PackedInt4Kernel::scalar(), shared, |_, control, executor| {
        executor.project_batch_bf16_into(Int4ProjectionOp::Head, &batch_inputs(5),
            LinearRows::All, &mut [Bf16::default(); 50], control).map_err(native_error)
    }).unwrap_err();
    assert!(matches!(error, HostedError::Scope {
        source: asupersync::cx::ScopedCpuError::ChildPanicked { .. }, .. }));
    assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
}

#[test]
fn every_precancelled_cause_refuses_before_formation_and_survives_drain() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let (weights, _) = projection_fixture(4);
        let mut workspace = Workspace::new(3, 4).unwrap();
        let dropped = track_children(&mut workspace);
        let token = CancellationToken::default(); token.cancel(cause);
        let shared = RunShared::new(limits(1000), token).unwrap();
        let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, 3,
            PackedInt4Kernel::scalar(), shared, |_, _, _| -> Result<(), HostedError> {
                panic!("pre-cancelled team entered task work")
            }).unwrap_err();
        match error {
            HostedError::Stopped { stop, .. } => assert_eq!(stop.kind, cause),
            other => panic!("wrong cancellation outcome: {other}"),
        }
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
    }
}

#[test]
fn every_cause_during_physical_drain_suppresses_completed_projection_output() {
    #[derive(Debug)]
    struct Completed {
        children: Arc<AtomicUsize>, results: Arc<AtomicUsize>, expected_children: usize,
    }
    impl Drop for Completed {
        fn drop(&mut self) {
            assert_eq!(self.children.load(Ordering::SeqCst), self.expected_children,
                "completed output must remain owned through physical worker drain");
            self.results.fetch_add(1, Ordering::SeqCst);
        }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for batch_rows in [1, 3] {
            let (weights, _) = projection_fixture(4);
            let width = 3;
            let mut workspace = Workspace::with_batch_rows(width, 4, batch_rows).unwrap();
            let token = CancellationToken::default();
            // Workers cannot leave the idle command loop until the coordinator
            // has made its last pre-join checkpoint and disconnected the lanes.
            workspace.cancel_on_exit = Some((token.clone(), cause));
            let children = track_children(&mut workspace);
            let results = Arc::new(AtomicUsize::new(0));
            let completed_rows = AtomicUsize::new(0);
            let shared = RunShared::new(limits(100_000), token.clone()).unwrap();
            let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
                PackedInt4Kernel::scalar(), shared, |_, control, executor| {
                    let mut output = vec![Bf16::default(); 3 * batch_rows];
                    executor.project_batch_bf16_into(Int4ProjectionOp::Head, &batch_inputs(batch_rows),
                        LinearRows::Selected(&[0, 3, 5]), &mut output, control).map_err(native_error)?;
                    assert_eq!(executor.stats().completed_projections, 1);
                    completed_rows.store(executor.stats().completed_rows as usize, Ordering::SeqCst);
                    assert_eq!(token.cause(), None, "cancellation belongs to physical drain");
                    assert_eq!(children.load(Ordering::SeqCst), 0);
                    Ok((Completed { children: Arc::clone(&children), results: Arc::clone(&results),
                        expected_children: width - 1 }, output))
                }).and_then(|_| -> Result<(), HostedError> {
                    panic!("cancelled joined team reached successful output publication")
                }).unwrap_err();
            assert!(matches!(error, HostedError::Stopped { stop: RunStop { kind, .. }, task_error: None }
                if kind == cause));
            assert_eq!(token.cause(), Some(cause));
            assert_eq!(completed_rows.load(Ordering::SeqCst), 3 * batch_rows);
            assert_eq!(children.load(Ordering::SeqCst), width - 1);
            assert_eq!(results.load(Ordering::SeqCst), 1);
        }
    }
}

#[test]
fn joined_team_spends_the_original_terminal_checkpoint_without_renewing_it() {
    for width in [2, 3, 7] {
        for batch_rows in [1, 3] {
            for terminal_allowance in [0, 1] {
                let (weights, _) = projection_fixture(4);
                let mut workspace = Workspace::with_batch_rows(width, 4, batch_rows).unwrap();
                let dropped = track_children(&mut workspace);
                // One formation and one ready checkpoint per child, followed
                // by task entry and the last coordinator check before join.
                let before_join = 2 * (width as u64 - 1) + 2;
                let shared = RunShared::new(limits(before_join + terminal_allowance),
                    CancellationToken::default()).unwrap();
                let original_deadline = shared.deadline;
                let result = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
                    PackedInt4Kernel::scalar(), Arc::clone(&shared), |_, control, _| {
                        assert!(Arc::ptr_eq(&control.shared, &shared));
                        assert_eq!(control.shared.deadline, original_deadline);
                        assert_eq!(control.shared.state.lock().unwrap().remaining, terminal_allowance + 1);
                        assert_eq!(dropped.load(Ordering::SeqCst), 0);
                        Ok(width)
                    });
                if terminal_allowance == 0 {
                    assert!(matches!(result, Err(HostedError::Stopped {
                        stop: RunStop { kind: DecodeCancellationKind::PollQuota, .. }, task_error: None })));
                } else {
                    assert_eq!(result.unwrap(), width);
                }
                assert_eq!(shared.state.lock().unwrap().remaining, 0);
                assert_eq!(shared.deadline, original_deadline);
                assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
            }
        }
    }
}

#[test]
fn post_join_observation_preserves_the_original_stop_and_task_failure() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let (weights, _) = projection_fixture(4);
        let mut workspace = Workspace::new(3, 4).unwrap();
        let token = CancellationToken::default();
        let later_cause = if cause == Shutdown { User } else { Shutdown };
        workspace.cancel_on_exit = Some((token.clone(), later_cause));
        let dropped = track_children(&mut workspace);
        let shared = RunShared::new(limits(100_000), token.clone()).unwrap();
        let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, 3,
            PackedInt4Kernel::scalar(), shared, |_, control, _| -> Result<(), HostedError> {
                control.shared.stop(cause);
                assert_eq!(control.checkpoint(0), Some(cause));
                Err(HostedError::Limits("injected task refusal"))
            }).unwrap_err();
        let HostedError::Stopped { stop, task_error: Some(error) } = error else {
            panic!("physical drain lost the original task refusal");
        };
        assert_eq!(stop.kind, cause);
        assert!(matches!(*error, HostedError::Limits("injected task refusal")));
        assert_eq!(token.cause(), Some(later_cause));
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
    }
}

#[test]
fn ordinary_task_failure_keeps_its_type_after_completed_projections_and_join() {
    for width in [2, 3, 7] {
        let (weights, input) = projection_fixture(4);
        let mut workspace = Workspace::new(width, 4).unwrap();
        let dropped = track_children(&mut workspace);
        let token = CancellationToken::default();
        let shared = RunShared::new(limits(100_000), token.clone()).unwrap();
        let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
            PackedInt4Kernel::scalar(), Arc::clone(&shared), |_, control, executor| {
                executor.project_f32_into(Int4ProjectionOp::Head, &input,
                    LinearRows::Selected(&[0, 3, 5]), &mut [0.0; 3], control).map_err(native_error)?;
                assert_eq!(executor.stats().completed_projections, 1);
                assert_eq!(dropped.load(Ordering::SeqCst), 0);
                Err::<(), _>(HostedError::Limits("injected task refusal"))
            }).unwrap_err();
        assert!(matches!(error, HostedError::Limits("injected task refusal")),
            "ordinary task errors must not become fabricated FailFast cancellation");
        assert_eq!(token.cause(), None);
        assert!(shared.state.lock().unwrap().stopped.is_none());
        assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
    }
}

#[test]
fn task_failure_does_not_mask_a_first_caller_stop_during_physical_drain() {
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let (weights, input) = projection_fixture(4);
        let mut workspace = Workspace::new(3, 4).unwrap();
        let token = CancellationToken::default();
        workspace.cancel_on_exit = Some((token.clone(), cause));
        let dropped = track_children(&mut workspace);
        let shared = RunShared::new(limits(100_000), token.clone()).unwrap();
        let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, 3,
            PackedInt4Kernel::scalar(), shared, |_, control, executor| {
                executor.project_f32_into(Int4ProjectionOp::Head, &input,
                    LinearRows::Selected(&[0, 3, 5]), &mut [0.0; 3], control).map_err(native_error)?;
                assert_eq!(token.cause(), None);
                Err::<(), _>(HostedError::Limits("injected task refusal"))
            }).unwrap_err();
        let HostedError::Stopped { stop, task_error: Some(error) } = error else {
            panic!("physical drain must retain both caller cancellation and the task failure");
        };
        assert_eq!(stop.kind, cause);
        assert!(matches!(*error, HostedError::Limits("injected task refusal")));
        assert_eq!(token.cause(), Some(cause));
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
    }
}

#[test]
fn worker_checkpoints_share_one_monotone_request_allowance_and_first_cause() {
    let cx = Cx::for_testing().restrict::<cap::None>();
    let token = CancellationToken::default();
    let shared = RunShared::new(limits(7), token.clone()).unwrap();
    let successful = AtomicUsize::new(0);
    cx.scoped_cpu(3, |scope| {
        for _ in 0..3 {
            let shared = Arc::clone(&shared);
            let leaf = cx.clone();
            let successful = &successful;
            scope.spawn(move |cpu| loop {
                match shared.checkpoint(&leaf, || cpu.checkpoint()) {
                    None => { successful.fetch_add(1, Ordering::SeqCst); }
                    Some(cause) => { assert_eq!(cause, DecodeCancellationKind::PollQuota); break; }
                }
            }).unwrap();
        }
    }).unwrap();
    assert_eq!(successful.load(Ordering::SeqCst), 7);
    token.cancel(DecodeCancellationKind::User);
    assert_eq!(shared.checkpoint(&cx, || cx.checkpoint()), Some(DecodeCancellationKind::PollQuota));
    let error = shared.finish::<()>(Some(Ok(()))).unwrap_err();
    assert!(matches!(error, HostedError::Stopped { stop: RunStop { kind: DecodeCancellationKind::PollQuota, .. }, .. }));
}

#[test]
fn cancellation_during_formation_never_enters_the_task_or_leaves_gated_workers() {
    for checkpoints in [2, 3] {
        let (weights, _) = projection_fixture(4);
        let width = 7;
        let mut workspace = Workspace::new(width, 4).unwrap();
        let dropped = track_children(&mut workspace);
        let shared = RunShared::new(limits(checkpoints), CancellationToken::default()).unwrap();
        let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
            PackedInt4Kernel::scalar(), shared, |_, _, _| -> Result<(), HostedError> {
                panic!("formation cancellation entered task work")
            }).unwrap_err();
        assert!(matches!(error, HostedError::Stopped { stop: RunStop { kind: DecodeCancellationKind::PollQuota, .. }, .. }));
        assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
    }
}

#[test]
fn worker_panic_disconnects_its_reply_and_drains_all_inflight_siblings_before_completion() {
    let (weights, input) = projection_fixture(4);
    let width = 4;
    let mut workspace = Workspace::new(width, 4).unwrap();
    workspace.panic_worker = Some(1);
    let dropped = track_children(&mut workspace);
    let shared = RunShared::new(limits(10_000), CancellationToken::default()).unwrap();
    let error = run_scope(&Cx::for_testing(), &weights, &mut workspace, width,
        PackedInt4Kernel::scalar(), shared, |_, control, executor| {
            let mut output = vec![0.0; 10];
            executor.project_f32_into(Int4ProjectionOp::Head, &input, LinearRows::All,
                &mut output, control).map_err(native_error)?;
            Ok(())
        }).unwrap_err();
    assert!(matches!(error, HostedError::Scope {
        source: asupersync::cx::ScopedCpuError::ChildPanicked { .. }, .. }));
    assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
    // The same completion handoff used by run_blocking only becomes visible
    // after the real scope returned its joined-child panic.
    let (sender, receiver) = mpsc::sync_channel(1);
    Completion { cleanup: None, tracking: None, sender: Some(sender) }.finish(Err::<(), _>(error));
    assert!(receiver.recv().unwrap().unwrap().is_err());
    assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
}

#[test]
fn coordinator_panic_after_dispatch_disconnects_workers_before_implicit_join() {
    struct PanicOnSecond<'a> { inner: &'a mut RunControl, calls: usize }
    impl DecodeStepControl for PanicOnSecond<'_> {
        fn checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
            self.calls += 1;
            assert_ne!(self.calls, 2, "injected coordinator panic after command dispatch");
            self.inner.checkpoint(step)
        }
    }
    let (weights, input) = projection_fixture(4);
    let width = 4;
    let mut workspace = Workspace::new(width, 4).unwrap();
    let dropped = track_children(&mut workspace);
    let shared = RunShared::new(limits(10_000), CancellationToken::default()).unwrap();
    let outcome = catch_unwind(AssertUnwindSafe(|| run_scope(&Cx::for_testing(), &weights,
        &mut workspace, width, PackedInt4Kernel::scalar(), shared, |_, control, executor| {
            let mut output = vec![0.0; 10];
            executor.project_f32_into(Int4ProjectionOp::Head, &input, LinearRows::All,
                &mut output, &mut PanicOnSecond { inner: control, calls: 0 }).map_err(native_error)?;
            Ok(())
        })));
    assert!(outcome.is_err());
    assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
}

#[test]
fn terminal_publication_waits_for_real_workers_and_keeps_native_reentry_guard() {
    use std::io::{self, Write};
    struct Writer { dropped: Arc<AtomicUsize>, bytes: Vec<u8>, children: usize }
    impl Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            assert_eq!(self.dropped.load(Ordering::SeqCst), self.children,
                "terminal IO must follow every physical worker exit");
            assert!(matches!(NativeEntry::enter(), Err(HostedError::Reentrant)),
                "post-join writer callbacks must not reenter the hosted runtime");
            self.bytes.extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> { Ok(()) }
    }
    let _entry = NativeEntry::enter().unwrap();
    let (weights, input) = projection_fixture(4);
    let mut workspace = Workspace::new(3, 4).unwrap();
    let dropped = track_children(&mut workspace);
    let cx = Cx::for_testing();
    let shared = RunShared::new(limits(100_000), CancellationToken::default()).unwrap();
    let writer = run_scope(&cx, &weights, &mut workspace, 3, PackedInt4Kernel::scalar(),
        Arc::clone(&shared), |_, control, executor| {
            let mut output = vec![0.0; 10];
            executor.project_f32_into(Int4ProjectionOp::Head, &input, LinearRows::All,
                &mut output, control).map_err(native_error)?;
            assert_eq!(dropped.load(Ordering::SeqCst), 0);
            assert!(executor.stats().completed_worker_rows > 0);
            Ok(Writer { dropped: Arc::clone(&dropped), bytes: Vec::new(), children: 2 })
        }).unwrap();
    let remaining = shared.state.lock().unwrap().remaining;
    let deadline = shared.deadline;
    let writer = finalize_after_join(&cx, &shared, writer, |mut writer, control| {
        assert_eq!(control.shared.deadline, deadline);
        assert_eq!(control.shared.state.lock().unwrap().remaining, remaining - 1);
        writer.write_all(b"terminal after join\n").unwrap(); writer.flush().unwrap();
        Ok(writer)
    }).unwrap();
    assert_eq!(shared.state.lock().unwrap().remaining, remaining - 2);
    assert_eq!(writer.bytes, b"terminal after join\n");
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
}

#[test]
fn batched_projection_completion_reuses_original_control_and_joins_before_finalization() {
    let _entry = NativeEntry::enter().unwrap();
    let (weights, input) = projection_fixture(4);
    let width = 3;
    let mut workspace = Workspace::with_batch_rows(width, 4, 3).unwrap();
    let dropped = track_children(&mut workspace);
    let cx = Cx::for_testing();
    let shared = RunShared::new(limits(100_000), CancellationToken::default()).unwrap();
    let result = run_scope(&cx, &weights, &mut workspace, width, PackedInt4Kernel::scalar(),
        Arc::clone(&shared), |_, control, executor| {
            let mut prompt = vec![Bf16::default(); 30];
            executor.project_batch_bf16_into(Int4ProjectionOp::Head, &batch_inputs(3),
                LinearRows::All, &mut prompt, control).map_err(native_error)?;
            let mut candidate = vec![0.0; 10];
            executor.project_f32_into(Int4ProjectionOp::Head, &input, LinearRows::All,
                &mut candidate, control).map_err(native_error)?;
            assert_eq!(dropped.load(Ordering::SeqCst), 0);
            assert_eq!(executor.stats().completed_projections, 2);
            Ok((prompt, candidate))
        }).unwrap();
    let remaining = shared.state.lock().unwrap().remaining;
    let deadline = shared.deadline;
    let (prompt, candidate) = finalize_after_join(&cx, &shared, result, |result, control| {
        assert_eq!(dropped.load(Ordering::SeqCst), width - 1);
        assert!(matches!(NativeEntry::enter(), Err(HostedError::Reentrant)));
        assert_eq!(control.shared.deadline, deadline);
        assert_eq!(control.shared.state.lock().unwrap().remaining, remaining - 1);
        Ok(result)
    }).unwrap();
    assert_eq!(prompt.len(), 30); assert_eq!(candidate.len(), 10);
    assert_eq!(shared.state.lock().unwrap().remaining, remaining - 2);
}

#[test]
fn cancellation_before_post_join_publication_drops_owned_value_without_calling_writer() {
    struct Owned(Arc<AtomicUsize>);
    impl Drop for Owned { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }
    use DecodeCancellationKind::*;
    for cause in [User, Deadline, PollQuota, Shutdown] {
        let cx = Cx::for_testing();
        let token = CancellationToken::default();
        let shared = RunShared::new(limits(100), token.clone()).unwrap();
        let dropped = Arc::new(AtomicUsize::new(0));
        token.cancel(cause);
        let error = finalize_after_join(&cx, &shared, Owned(Arc::clone(&dropped)), |_, _| -> Result<(), HostedError> {
            panic!("cancelled post-join publication reached the writer");
        }).unwrap_err();
        assert!(matches!(error, HostedError::Stopped { stop: RunStop { kind, .. }, .. } if kind == cause));
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn post_join_finalizer_never_renews_quota_and_late_flush_cancellation_remains_fatal() {
    let cx = Cx::for_testing();
    let shared = RunShared::new(limits(1), CancellationToken::default()).unwrap();
    let error = finalize_after_join(&cx, &shared, (), |(), control| {
        assert_eq!(control.checkpoint(0), Some(DecodeCancellationKind::PollQuota));
        Ok(())
    }).unwrap_err();
    assert!(matches!(error, HostedError::Stopped { stop: RunStop { kind: DecodeCancellationKind::PollQuota, .. }, .. }));

    let token = CancellationToken::default();
    let shared = RunShared::new(limits(100), token.clone()).unwrap();
    let error = finalize_after_join(&cx, &shared, (), |(), _| -> Result<(), HostedError> {
        token.cancel(DecodeCancellationKind::User);
        Err(HostedError::BatchSetup(crate::batch::BatchCode::OutputIo.into()))
    }).unwrap_err();
    let HostedError::Stopped { stop, task_error: Some(error) } = error else { panic!("late stop lost its task error"); };
    assert_eq!(stop.kind, DecodeCancellationKind::User);
    assert!(matches!(error.as_ref(), HostedError::BatchSetup(fault)
        if fault.code == crate::batch::BatchCode::OutputIo));
}
