//! Pure CLI and ownership admission; no model or input is opened.
use super::*;

#[test]
fn packed_cohorts_keep_each_task_and_work_budget_and_quote_extra_scratch_once() {
    let (base, mut base_args) = arguments(&["--cohort-documents", "3"]);
    base_args.memory_mib = 262_144;
    let ordinary = base.validate(&base_args).unwrap();
    for rows in [1, 2, 64] {
        let cap = rows.to_string();
        let (batch, mut args) = arguments(&["--cohort-documents", "3", "--prefill-rows", &cap]);
        args.memory_mib = 262_144;
        let admitted = batch.validate(&args).unwrap();
        let prefill = admitted.common.prefill.unwrap();
        assert_eq!(prefill.max_batch_rows, rows);
        assert_eq!(admitted.common.native, ordinary.common.native);
        assert_eq!(admitted.native.max_model_work, ordinary.native.max_model_work);
        assert_eq!(admitted.native.masks.per_mask, ordinary.native.masks.per_mask);
        assert_eq!(admitted.native.masks.max_visits_per_item, ordinary.native.masks.max_visits_per_item);
        assert_eq!(admitted.native.masks.max_visits_per_run, ordinary.native.masks.max_visits_per_run);
        assert_eq!(admitted.transport, ordinary.transport);
        assert_eq!(batch.extraction.budget(&args, admitted.common), base.extraction.budget(&base_args, ordinary.common));
        let memory = Int4ExtractionCohortMemoryLimits { max_documents: 3, context_tokens: args.context_tokens,
            preparation_reserve_bytes: admitted.preparation_reserve_bytes, io_reserve_bytes: admitted.io_bytes,
            allocator_reserve_bytes: ALLOCATOR_BYTES };
        let reference = memory.requirements(args.group_width, admitted.native, admitted.transport).unwrap();
        let packed = memory.requirements_packed(args.group_width, admitted.native, admitted.transport, prefill).unwrap();
        assert_eq!(packed.workspace_bytes, reference.workspace_bytes + prefill.validate().unwrap());
        let execution = packed.native.kv_bytes + packed.workspace_bytes + packed.input_bytes + packed.output_reservation_bytes;
        assert_eq!(admitted.common.minimum_memory_bytes, grouped_memory_floor(&args, admitted.common, execution).unwrap());
        args.memory_mib = admitted.common.minimum_memory_bytes.div_ceil(MIB);
        batch.validate(&args).unwrap();
        args.memory_mib -= 1;
        assert_eq!(batch.execute_owned(args, NoRead, NoWrite), Err(CandidateError::Arguments));
    }
}

#[test]
fn independent_prompt_morsels_and_teams_preserve_task_authority_and_price_both_workspaces() {
    for selected in [None, Some("7")] {
        let mut flags = vec!["--max-requests", "8"];
        if let Some(cap) = selected { flags.extend(["--max-selected-rows", cap]); }
        let (base, mut args) = arguments(&flags);
        args.memory_mib = 262_144;
        for snapshot in [false, true] {
            if snapshot {
                args.source_dir = None; args.source_manifest = None;
                args.snapshot = Some(PathBuf::from("private.snapshot"));
                args.expected_model_sha256 = Some("ab".repeat(32));
            }
            let ordinary = base.validate(&args).unwrap();
            for (rows, threads) in [(1, 1), (3, 2), (64, 4), (3, 64)] {
                let mut scheduled = args.clone();
                let rows_text = rows.to_string(); let threads_text = threads.to_string();
                let mut scheduled_flags = flags.clone();
                scheduled_flags.extend(["--prefill-rows", &rows_text, "--compute-threads", &threads_text]);
                let (batch, parsed) = arguments(&scheduled_flags);
                scheduled.policy = parsed.policy;
                scheduled.compute = parsed.compute;
                let admitted = batch.validate(&scheduled).unwrap();
                let prefill = admitted.common.prefill.unwrap();
                let workers = if threads == 1 { 0 } else {
                    crate::native_engine::strict_int4::projection::int4_prefill_team_workspace_bytes(
                        threads, scheduled.group_width, rows).unwrap()
                };
                assert_eq!(admitted.cohort_documents, None);
                assert_eq!(admitted.common.compute.workspace_bytes, workers);
                let extra = prefill.validate().unwrap() + workers;
                if snapshot {
                    assert_eq!(admitted.common.minimum_memory_bytes, ordinary.common.minimum_memory_bytes + extra);
                } else {
                    // Source conversion may dominate the peak, but cannot
                    // hide or duplicate either execution workspace.
                    assert!(admitted.common.minimum_memory_bytes >= ordinary.common.minimum_memory_bytes);
                    assert!(admitted.common.minimum_memory_bytes <= ordinary.common.minimum_memory_bytes + extra);
                }
                assert_eq!(admitted.common.native, ordinary.common.native);
                assert_eq!(admitted.common.load, ordinary.common.load);
                assert_eq!(admitted.native.max_model_work, ordinary.native.max_model_work);
                assert_eq!(admitted.native.masks.max_visits_per_run, ordinary.native.masks.max_visits_per_run);
                assert_eq!(admitted.transport, ordinary.transport);
                assert_eq!(admitted.selected_rows, ordinary.selected_rows);
                assert_eq!(batch.extraction.budget(&scheduled, admitted.common),
                    base.extraction.budget(&args, ordinary.common));
                scheduled.memory_mib = admitted.common.minimum_memory_bytes.div_ceil(MIB);
                batch.validate(&scheduled).unwrap(); scheduled.memory_mib -= 1;
                assert_eq!(batch.execute_owned(scheduled, NoRead, NoWrite), Err(CandidateError::Arguments));
            }
        }
    }
}

#[test]
fn cohort_teams_price_the_larger_live_row_capacity_and_preserve_each_task_budget() {
    for (selected, compact) in [(None, false), (Some("7"), false), (None, true), (Some("7"), true)] {
        let mut flags = vec!["--max-requests", "8", "--max-result-bytes", "65536"];
        if let Some(cap) = selected { flags.extend(["--max-selected-rows", cap]); }
        if compact { flags.extend(["--input-encoding", "safe-bpe-v1"]); }
        let (base, mut original) = arguments(&flags);
        original.memory_mib = 262_144;
        for snapshot in [false, true] {
            if snapshot {
                original.source_dir = None; original.source_manifest = None;
                original.snapshot = Some(PathBuf::from("private.snapshot"));
                original.expected_model_sha256 = Some("ab".repeat(32));
            }
            let serial = base.validate(&original).unwrap();
            for (documents, rows, threads) in [(1, None, 2), (8, None, 4), (8, Some(2), 4),
                (2, Some(8), 4), (3, Some(3), 64), (64, Some(1), 2), (1, Some(64), 4)] {
                let documents_text = documents.to_string(); let threads_text = threads.to_string();
                let rows_text = rows.map(|rows| rows.to_string());
                let mut scheduled_flags = flags.clone();
                scheduled_flags.extend(["--cohort-documents", &documents_text, "--compute-threads", &threads_text]);
                if let Some(rows) = rows_text.as_deref() { scheduled_flags.extend(["--prefill-rows", rows]); }
                let (batch, parsed) = arguments(&scheduled_flags);
                let mut args = original.clone(); args.policy = parsed.policy; args.compute = parsed.compute;
                let admitted = batch.validate(&args).unwrap();
                let capacity = documents.max(rows.unwrap_or(1));
                let workers = crate::native_engine::strict_int4::projection::int4_prefill_team_workspace_bytes(
                    threads, args.group_width, capacity).unwrap();
                assert_eq!(admitted.cohort_documents, Some(documents));
                assert_eq!(admitted.common.prefill.map(|prefill| prefill.max_batch_rows), rows);
                assert_eq!(admitted.common.compute, compute::Admission { threads, workspace_bytes: workers });
                assert_eq!(admitted.common.native, serial.common.native);
                assert_eq!(admitted.common.load, serial.common.load);
                assert_eq!(admitted.native.max_model_work, serial.native.max_model_work);
                assert_eq!(admitted.native.masks.per_mask, serial.native.masks.per_mask);
                assert_eq!(admitted.native.masks.max_visits_per_item, serial.native.masks.max_visits_per_item);
                assert_eq!(admitted.native.masks.max_visits_per_run, serial.native.masks.max_visits_per_run);
                assert_eq!(admitted.transport, serial.transport);
                assert_eq!(admitted.selected_rows, serial.selected_rows);
                assert_eq!(admitted.encoding_workspace_bytes, serial.encoding_workspace_bytes);
                assert_eq!(batch.extraction.budget(&args, admitted.common), base.extraction.budget(&original, serial.common));
                let encoding = batch.extraction.encoding_policy(&args, admitted.common.max_prompt_tokens).unwrap();
                let quote = Int4ExtractionCohortMemoryLimits { max_documents: documents,
                    context_tokens: args.context_tokens, preparation_reserve_bytes: admitted.preparation_reserve_bytes,
                    io_reserve_bytes: admitted.io_bytes, allocator_reserve_bytes: ALLOCATOR_BYTES,
                }.requirements_for_execution_with_document_encoding(args.group_width, admitted.native,
                    admitted.transport, admitted.selected_rows, admitted.common.prefill, &encoding).unwrap();
                assert_eq!(quote.native.kv_bytes, documents as u64 * serial.common.native.kv_bytes);
                let execution = quote.native.kv_bytes + quote.workspace_bytes + quote.input_bytes
                    + quote.output_reservation_bytes + workers;
                assert_eq!(admitted.common.minimum_memory_bytes, grouped_memory_floor(&args, admitted.common, execution).unwrap());
                args.memory_mib = admitted.common.minimum_memory_bytes.div_ceil(MIB);
                batch.validate(&args).unwrap(); args.memory_mib -= 1;
                assert_eq!(batch.execute_owned(args, NoRead, NoWrite), Err(CandidateError::Arguments));
            }
        }
    }
}

#[test]
fn packed_caps_refuse_before_private_io_with_or_without_a_cohort_team() {
    assert!(definition().try_get_matches_from(["extract-batch", "--source-dir", "source",
        "--source-manifest", "manifest", "--memory-mib", "8192", "--schema", "schema.json",
        "--prefill-rows", "1"]).is_ok());
    for rows in [0, 65, usize::MAX] {
        for cohort in [false, true] {
            let text = rows.to_string(); let mut flags = vec!["--prefill-rows", &text];
            if cohort { flags.extend(["--cohort-documents", "3"]); }
            flags.extend(["--compute-threads", "4"]);
            let (batch, args) = arguments(&flags);
            assert_eq!(batch.execute_owned(args, NoRead, NoWrite), Err(CandidateError::Arguments));
        }
    }
}
