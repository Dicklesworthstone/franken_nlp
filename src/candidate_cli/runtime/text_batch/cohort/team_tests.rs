//! Physical worker admission must not change exact corpus plans or wire data.
use super::*;
use std::io::Cursor;

fn command(extra: &[&str]) -> TextBatchCommand {
    let mut args = vec!["text-batch", "--model", "never-opened.fnlpq", "--memory-mib", "32768",
        "--cohort-rows", "4", "--preparation-mib", "512"];
    args.extend_from_slice(extra);
    TextBatchCommand::from_matches(&wire::definition().try_get_matches_from(args).unwrap()).unwrap()
}

#[test]
fn fixed_and_refilling_worker_capacity_keeps_tail_plans_and_whole_window_work_identical() {
    let facts = ArtifactIdentity { model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(), recipe_id: "metadata-only-unit-fixture".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) };
    let serial = command(&["--seed", "17"]);
    let reference = Planner::new(&serial.common, serial.validate().unwrap(), &facts).unwrap();
    let line = |id| format!("{}\n", serde_json::json!({"id": id, "sample_index": 7, "prompt": "hello é"}));
    for extra in [vec!["--compute-threads", "2"],
        vec!["--compute-threads", "2", "--prefill-rows", "1"],
        vec!["--compute-threads", "2", "--active-rows", "3"],
        vec!["--compute-threads", "2", "--active-rows", "1", "--prefill-rows", "8"]] {
        let mut flags = extra; flags.extend_from_slice(&["--seed", "17"]);
        let selected = command(&flags); let limits = selected.validate().unwrap();
        assert_eq!(limits.compute, selected.common.compute.admit_prefill(
            selected.runtime_projection_capacity().unwrap()).unwrap());
        let planner = Planner::new(&selected.common, limits, &facts).unwrap();
        let mut input = Cursor::new(line("a") + &line("b"));
        let mut bytes = 0; let mut ledger = Ledger::default();
        let first = read_record(&mut input, &selected, &mut bytes).unwrap().unwrap();
        let batch = collect(first, &mut input, &planner, &selected, &mut ledger, &mut bytes,
            4, &mut NeverCancelled).unwrap();
        assert!(batch.eof); assert_eq!(batch.ids, ["a", "b"]);
        let mut expected_work = Int8Work::default();
        for (id, plan) in batch.ids.iter().zip(&batch.prepared) {
            let row = wire::parse_record(serial.task, &line(id), serial.common.max_input_bytes).unwrap();
            let (_, expected) = reference.prepare(row).unwrap();
            assert_eq!(plan.execution_identity(), expected.execution_identity());
            assert_eq!(plan.planned_work(), expected.planned_work());
            expected_work = expected_work.checked_add(expected.planned_work()).unwrap();
        }
        assert_eq!(ledger.work, expected_work);
        assert_eq!(ledger.execution_checkpoints, selected.common.max_checkpoints);
        if let Some((active, _)) = selected.refill_strategy(2).unwrap() {
            assert!(active <= 2, "the final tail uses its actual live membership");
        }
    }
}

#[test]
fn tampered_worker_quote_is_refused_at_session_entry_before_private_io() {
    struct NoIo;
    impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("unadmitted input") } }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("unadmitted output") }
        fn flush(&mut self) -> io::Result<()> { panic!("unadmitted flush") }
    }
    for extra in [vec!["--compute-threads", "2"],
        vec!["--compute-threads", "2", "--prefill-rows", "1"],
        vec!["--compute-threads", "2", "--active-rows", "3"]] {
        let selected = command(&extra); let mut limits = selected.validate().unwrap();
        limits.compute.workspace_bytes -= 1;
        assert_eq!(super::super::execute(selected, limits, &mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
}

#[test]
fn optional_cohort_compute_receipt_keeps_serial_frames_byte_identical() {
    // Transport fixture only: no successful native result is fabricated.
    let frame = serde_json::json!({"protocol": PROTOCOL, "schema_version": 1, "event": "result",
        "id": "a", "request_seq": 1, "response": {"framing_fixture": true}});
    let mut legacy = Vec::new(); publish_checked(&frame, 8192, &mut legacy, &|| Ok(())).unwrap();
    let mut serial = Vec::new();
    publish_checked(&compute::Response { response: &frame, compute: None }, 8192, &mut serial, &|| Ok(())).unwrap();
    assert_eq!(serial, legacy);
    let receipt = crate::hosted::Int8ComputeReceipt { schedule: "int8-output-row-team-v1",
        compute_threads: 2, completed_projections: 5, completed_rows: 17, completed_worker_rows: 8 };
    let with_receipt = serde_json::to_value(compute::Response { response: &frame, compute: Some(&receipt) }).unwrap();
    assert_eq!(with_receipt["response"], frame["response"]);
    assert_eq!(with_receipt["compute"], serde_json::to_value(receipt).unwrap());
}

#[test]
#[ignore = "controller-only fresh runtime: empty input verifies cohort team setup, never model inference"]
fn empty_cohort_input_accepts_the_declared_team_capacity_without_opening_model() {
    assert!(crate::installed_process_resources().is_none(), "requires a fresh runtime process");
    for extra in [vec!["--compute-threads", "2"],
        vec!["--compute-threads", "2", "--prefill-rows", "1"],
        vec!["--compute-threads", "2", "--active-rows", "3"],
        vec!["--compute-threads", "2", "--active-rows", "1", "--prefill-rows", "8"]] {
        let selected = command(&extra); let limits = selected.validate().unwrap();
        let mut output = Vec::new();
        super::super::execute(selected, limits, &mut Cursor::new(Vec::<u8>::new()), &mut output).unwrap();
        let footer: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(footer["event"], "batch_complete"); assert_eq!(footer["records"], 0);
        assert!(footer.get("compute").is_none(), "empty input never forms a native team");
        let resources = crate::installed_process_resources().unwrap();
        assert_eq!(resources.memory_snapshot().reserved_bytes, 0);
        assert_eq!(resources.memory_snapshot().recorded_leaks, 0);
        assert_eq!(resources.outstanding_closure_snapshot().active_closures, 0);
    }
}
