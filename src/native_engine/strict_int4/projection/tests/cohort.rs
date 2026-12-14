//! Exact cohort routing and refusal boundaries with tiny projection fixtures.
use super::*;
use crate::native_engine::strict_int4::{cohort::{Int4CohortEngine, packed::Int4TokenRun},
    prefill::Int4PrefillLimits};

fn work_for(matrix: &GroupedInt4Matrix, rows: LinearRows<'_>, copies: usize) -> ProjectionWork {
    let one = matrix.as_linear().planned_work(rows).unwrap();
    ProjectionWork { dot_products: one.dot_products * copies as u64,
        multiply_accumulates: one.multiply_accumulates * copies as u64 }
}
fn memory(contexts: &[usize], group_width: usize) -> Int4MemoryBudget {
    let need = Int4MemoryRequirement::for_cohort(contexts, group_width).unwrap();
    Int4MemoryBudget { max_kv_bytes: need.kv_bytes, max_rope_bytes: need.rope_bytes,
        max_scratch_payload_bytes: need.scratch_payload_bound }
}

#[test]
fn cohort_heads_preserve_sequence_order_exact_bits_and_one_complete_debit() {
    for group_width in [3, 4] {
        let (model, _) = projection_fixture(group_width); let matrix = &model.head;
        for copies in [1, 3, 5] { for rows in [LinearRows::All, LinearRows::Selected(&[0, 3, 9])] {
            let mut inputs = activation_batch(copies); inputs.reverse();
            let count = rows.checked_count(matrix.rows()).unwrap();
            let work = work_for(matrix, rows, copies);
            let mut expected = vec![0.0; copies * count]; let mut actual = vec![f32::NAN; copies * count];
            let mut serial = ProjectionLedger::new(work); let mut ledger = ProjectionLedger::new(work);
            project_cohort_f32(&mut None, matrix, &inputs, rows, &mut expected,
                &mut vec![0; group_width], PackedInt4Kernel::scalar(), &mut serial, &mut Continue).unwrap();
            let mut executor = PartitionExecutor::new(&model); executor.max_batch_rows = copies;
            {
                let mut installed: Option<&mut dyn Int4ProjectionExecutor> = Some(&mut executor);
                project_cohort_f32(&mut installed, matrix, &inputs, rows, &mut actual,
                    &mut [], PackedInt4Kernel::scalar(), &mut ledger, &mut Continue).unwrap();
                assert!(project_cohort_f32(&mut installed, matrix, &inputs, rows, &mut actual,
                    &mut [], PackedInt4Kernel::scalar(), &mut ledger, &mut Continue).is_err());
            }
            assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(ledger.reserved(), work); assert_eq!(ledger.reserved(), serial.reserved());
            assert_eq!(ledger.remaining(), ProjectionWork::default());
            assert_eq!(executor.calls, copies); assert_eq!(executor.stats.completed_projections, copies as u64);
            assert_eq!(executor.stats.completed_rows, (copies * count) as u64);
        } }
    }
}

#[test]
fn head_preflight_checks_every_sequence_before_any_dispatch_or_output_write() {
    let (model, _) = projection_fixture(4); let matrix = &model.head;
    let work = work_for(matrix, LinearRows::All, 3);
    for case in 0..7 {
        let mut inputs = activation_batch(3); let mut capacity = 3; let mut budget = work;
        let mut length = 30; let mut rows = LinearRows::All;
        match case {
            0 => capacity = 2,
            1 => inputs[2] = ActivationBuffer::try_new(6).unwrap(),
            2 => length -= 1,
            3 => budget.dot_products -= 1,
            4 => budget.multiply_accumulates -= 1,
            5 => { rows = LinearRows::Selected(&[10]); length = 3; },
            _ => inputs.clear(),
        }
        let mut executor = PartitionExecutor::new(&model); executor.max_batch_rows = capacity;
        let mut ledger = ProjectionLedger::new(budget); let mut output = vec![91.0; length];
        {
            let mut installed: Option<&mut dyn Int4ProjectionExecutor> = Some(&mut executor);
            assert!(project_cohort_f32(&mut installed, matrix, &inputs, rows, &mut output,
                &mut [], PackedInt4Kernel::scalar(), &mut ledger, &mut Continue).is_err(), "case {case}");
        }
        assert_eq!(executor.calls, 0); assert!(output.iter().all(|value| *value == 91.0));
        assert_eq!(ledger.reserved(), ProjectionWork::default()); assert_eq!(ledger.remaining(), budget);
    }
}

#[test]
fn later_head_cancellation_keeps_the_whole_debit_without_publishing_later_sequences() {
    let (model, _) = projection_fixture(4); let matrix = &model.head;
    let inputs = activation_batch(3); let rows = LinearRows::Selected(&[1, 6, 9]);
    let work = work_for(matrix, rows, inputs.len());
    let mut executor = PartitionExecutor::new(&model);
    executor.stop_call = Some((2, DecodeCancellationKind::Deadline));
    let mut output = [91.0; 9]; let mut ledger = ProjectionLedger::new(work);
    {
        let mut installed: Option<&mut dyn Int4ProjectionExecutor> = Some(&mut executor);
        assert_eq!(project_cohort_f32(&mut installed, matrix, &inputs, rows, &mut output,
            &mut [], PackedInt4Kernel::scalar(), &mut ledger, &mut Continue),
            Err(StrictInt4Error::Cancelled(DecodeCancellationKind::Deadline)));
    }
    assert_eq!(executor.calls, 2); assert_eq!(executor.stats.completed_projections, 1);
    assert_eq!(executor.stats.completed_rows, 3); assert_eq!(&output[3..], &[91.0; 6]);
    assert_eq!(ledger.reserved(), work); assert_eq!(ledger.remaining(), ProjectionWork::default());
}

#[test]
fn cohort_team_binding_refuses_wrong_models_and_insufficient_resident_capacity() {
    let (model, _) = projection_fixture(4); let (other, _) = projection_fixture(3);
    let mut wrong = PartitionExecutor::new(&other);
    assert!(matches!(Int4CohortEngine::new(&model, &[1, 1], memory(&[1, 1], 4)).unwrap()
        .with_projection_executor(&mut wrong), Err(StrictInt4Error::ProjectionExecutor)));
    let mut small = PartitionExecutor::new(&model); small.max_batch_rows = 1;
    assert!(matches!(Int4CohortEngine::new(&model, &[1, 1], memory(&[1, 1], 4)).unwrap()
        .with_projection_executor(&mut small), Err(StrictInt4Error::ProjectionExecutor)));
    assert_eq!(wrong.calls, 0); assert_eq!(small.calls, 0);
}

#[test]
fn packed_and_refilling_capacity_refusals_leave_work_unspent_and_preserve_abort_semantics() {
    let (model, _) = projection_fixture(4);
    let prefill = Int4PrefillLimits { max_batch_rows: 3,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(3).unwrap() };
    let work = Int4Work::for_sequence(4, 0, 3, 0).unwrap();
    let runs = [Int4TokenRun { sequence: 0, tokens: &[1, 2, 3] }];
    for refill in [false, true] {
        let mut executor = PartitionExecutor::new(&model); executor.max_batch_rows = 2;
        let mut engine = Int4CohortEngine::new(&model, &[4, 4], memory(&[4, 4], 4)).unwrap()
            .with_projection_executor(&mut executor).unwrap();
        {
            let mut control = Continue;
            let budgets = [Int4RunBudget::exact(work); 2];
            if refill {
                let mut session = engine.refill_session(&budgets, &mut control).unwrap();
                assert_eq!(session.admit_next().unwrap().unwrap().sequence, 0);
                assert_eq!(session.append_packed(&runs, prefill), Err(StrictInt4Error::ProjectionExecutor));
                assert_eq!(session.work(0).unwrap(), Int4Work::default());
            } else {
                let mut session = engine.session(&budgets, &mut control).unwrap();
                assert_eq!(session.append_packed(&runs, prefill), Err(StrictInt4Error::ProjectionExecutor));
                for sequence in 0..2 {
                    assert_eq!(session.position(sequence).unwrap(), 0);
                    assert_eq!(session.work(sequence).unwrap(), Int4Work::default());
                }
            }
        }
        // An unfinished refill epoch remains an abort even when the refused
        // pack did no math. The ordinary fixed session stays reusable.
        if refill { assert!(engine.is_poisoned()); } else { engine.check_idle().unwrap(); }
        drop(engine); assert_eq!(executor.calls, 0);
    }
}
