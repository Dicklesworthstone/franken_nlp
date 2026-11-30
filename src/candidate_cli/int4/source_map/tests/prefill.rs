//! Complete-map schedule admission, independent of private model/input IO.
use super::*;
use crate::native_engine::strict_int4::{prefill::Int4PrefillLimits,
    projection::int4_prefill_team_workspace_bytes};

const MODES: [(Kind, &[&str]); 5] = [
    (Kind::Ner, &[]), (Kind::Keyphrases, &[]),
    (Kind::Keyphrases, &["--reduce-keyphrases"]), (Kind::Summarize, &[]),
    (Kind::Answer, &["--question", "private-question.txt"]),
];

#[test]
fn bounded_prompt_rows_and_workers_preserve_complete_document_authority() {
    for (kind, mode) in MODES {
        for encoding in [&[][..], &["--input-encoding", "safe-bpe-v1"][..]] {
            let mut flags = mode.to_vec(); flags.extend_from_slice(encoding);
            let (original, mut args) = arguments(kind, &flags); args.memory_mib = 262_144;
            let serial = original.validate(&args).unwrap();
            for (rows, threads) in [(1, 1), (4, 1), (1, 3), (4, 3), (64, 2)] {
                let row_text = rows.to_string(); let thread_text = threads.to_string();
                let mut scheduled = flags.clone();
                scheduled.extend_from_slice(&["--prefill-rows", &row_text, "--compute-threads", &thread_text]);
                let (map, mut args) = arguments(kind, &scheduled); args.memory_mib = 262_144;
                let admitted = map.validate(&args).unwrap();
                let prompt_bytes = Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
                let workers = if threads == 1 { 0 } else {
                    int4_prefill_team_workspace_bytes(threads, args.group_width, rows).unwrap()
                };
                assert_eq!(map, original);
                assert_eq!(admitted.common.prefill.unwrap().max_batch_rows, rows);
                assert_eq!(admitted.common.prefill.unwrap().max_extra_scratch_bytes, prompt_bytes);
                assert_eq!(admitted.common.compute.threads, threads);
                assert_eq!(admitted.common.compute.workspace_bytes, workers);
                assert_eq!(admitted.common.native, serial.common.native);
                assert_eq!(admitted.mapping.chunks, serial.mapping.chunks);
                assert_eq!(admitted.mapping.reduction, serial.mapping.reduction);
                assert_eq!(admitted.mapping.max_model_work, serial.mapping.max_model_work);
                assert_eq!(admitted.mapping.mask_visits_per_chunk, serial.mapping.mask_visits_per_chunk);
                assert_eq!(admitted.mapping.max_mask_visits, serial.mapping.max_mask_visits);
                assert_eq!(admitted.mapping.verification, serial.mapping.verification);
                assert_eq!(admitted.encoding, serial.encoding);
                assert_eq!(admitted.workspace_bytes, serial.workspace_bytes);
                assert_eq!(map.source.budget(&args, admitted.common), original.source.budget(&args, serial.common));
                assert!(admitted.common.minimum_memory_bytes >= serial.common.minimum_memory_bytes);
                assert!(admitted.common.minimum_memory_bytes <= serial.common.minimum_memory_bytes + prompt_bytes + workers);
                assert!(map.validate_corpus(&args).is_err());
                assert!(map.validate_document_job(&args, false).is_err());
                args.memory_mib = admitted.common.minimum_memory_bytes.saturating_sub(1) / MIB;
                assert!(map.validate(&args).is_err());
                args.memory_mib = admitted.common.minimum_memory_bytes.div_ceil(MIB);
                assert!(map.validate(&args).is_ok());
            }
        }
    }
}

#[test]
fn unsupported_prefill_routes_refuse_before_private_io_or_output() {
    for (kind, mode) in MODES {
        for extra in [vec!["--prefill-rows", "0"], vec!["--prefill-rows", "65"],
            vec!["--prefill-rows", "4", "--cohort-chunks", "1"],
            vec!["--prefill-rows", "4", "--compute-threads", "2", "--cohort-chunks", "2"]] {
            let mut flags = mode.to_vec(); flags.extend(extra);
            let (map, mut args) = arguments(kind, &flags); args.memory_mib = 262_144;
            let mut output = Vec::new();
            assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
        }
    }
    for (kind, mode) in SYNTHESIS_MODES {
        for threads in ["1", "2"] {
            let mut flags = mode.to_vec();
            flags.extend_from_slice(&["--prefill-rows", "4", "--compute-threads", threads]);
            let (map, mut args) = arguments(kind, &flags); args.memory_mib = 262_144;
            let mut output = Vec::new();
            assert_eq!(map.execute(args, &mut NoRead, &mut output), Err(CandidateError::Arguments));
            assert!(output.is_empty());
        }
    }
}

#[cfg(not(feature = "asupersync-runtime"))]
#[test]
fn admitted_prefill_maps_stop_before_io_when_runtime_is_unavailable() {
    for (kind, mode) in MODES {
        let mut flags = mode.to_vec();
        flags.extend_from_slice(&["--prefill-rows", "4", "--compute-threads", "2"]);
        let mut command = command(kind, &flags); command.args.memory_mib = 262_144;
        let mut output = Vec::new();
        assert_eq!(command.execute(&mut NoRead, &mut output), Err(CandidateError::Unavailable));
        assert!(output.is_empty());
    }
}
