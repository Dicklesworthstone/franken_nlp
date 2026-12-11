//! Scheduling and admission boundaries only; no native inference claims.
use super::*;
use crate::candidate_cli::map::tests::command;

fn selected(task: &str, extra: &[&str]) -> MapCommand {
    let mut flags = vec!["--cohort-chunks", "3"];
    if task == "extract" { flags.extend(["--schema", "schema.json"]); }
    if task == "answer" { flags.extend(["--question", "question.txt"]); }
    flags.extend_from_slice(extra);
    let mut command = command(task, &flags);
    command.host.memory_mib = 32768;
    command
}

#[test]
fn explicit_chunk_cohorts_preserve_task_and_complete_document_allowances() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        let ordinary = command(task, match task {
            "extract" => &["--schema", "s"], "answer" => &["--question", "q"], _ => &[],
        });
        let (_, ordinary_limits) = ordinary.validate().unwrap();
        assert!(ordinary.cohort_selection().unwrap().is_none());
        for workers in ["1", "2", "7", "64"] {
            let selected = selected(task, &["--compute-threads", workers]);
            let (args, limits) = selected.validate().unwrap();
            assert_eq!(args.compute.admit_cohort_rows(3).unwrap(), limits.compute);
            assert_eq!(limits.compute.threads, workers.parse::<usize>().unwrap());
            assert_eq!(selected.host.task_budget(limits), ordinary.host.task_budget(ordinary_limits));
            assert_eq!(selected.work_ceiling(), ordinary.work_ceiling());
            assert_eq!(selected.max_total_mask_node_visits, ordinary.max_total_mask_node_visits);
            assert_eq!(selected.cohort_selection().unwrap().unwrap().max_rows_per_step,
                NANBEIGE_VOCAB_SIZE);
        }
    }
}

#[test]
fn selected_projection_caps_do_not_discount_context_output_or_worker_storage() {
    let mut selected = selected("extract", &["--compute-threads", "4"]);
    let (args, limits) = selected.validate().unwrap();
    let native = selected.cohort_requirements(limits).unwrap();
    let peak = selected.extraction.schedule_peak_bytes(&selected, &args, limits).unwrap();
    selected.max_selected_rows = Some(1);
    let (narrow_args, narrow_limits) = selected.validate().unwrap();
    assert_eq!(selected.cohort_requirements(narrow_limits).unwrap(), native);
    assert_eq!(selected.extraction.schedule_peak_bytes(&selected, &narrow_args, narrow_limits).unwrap(), peak);
    assert_eq!(narrow_limits.compute, limits.compute);
    assert_eq!(native.unwrap().max_result_bytes, 3 * selected.host.max_result_bytes as u64
        + crate::batch::extract::quantized::long::cohort::COHORT_ENVELOPE_BYTES + 3);
}

#[test]
fn simultaneous_native_rows_and_workers_have_an_exact_peak_admission_boundary() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        for threads in ["1", "4"] {
            let selected = selected(task, &["--compute-threads", threads]);
            let (args, mut limits) = selected.validate().unwrap();
            let peak = selected.extraction.schedule_peak_bytes(&selected, &args, limits).unwrap();
            limits.memory_bytes = peak;
            selected.extraction.check_schedule_memory(&selected, &args, limits).unwrap();
            limits.memory_bytes -= 1;
            assert_eq!(selected.extraction.check_schedule_memory(&selected, &args, limits),
                Err(CandidateError::Arguments));
        }
    }
}

#[test]
fn invalid_geometry_and_incompatible_global_modes_refuse_before_io() {
    struct NoIo;
    impl Read for NoIo {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("private input read") }
    }
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("output written") }
        fn flush(&mut self) -> io::Result<()> { panic!("output flushed") }
    }
    for width in [0, 65] {
        let mut selected = selected("ner", &[]);
        selected.cohort_chunks = Some(width);
        assert_eq!(selected.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
    let mut too_many = selected("ner", &[]);
    too_many.max_chunks = 2;
    assert_eq!(too_many.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    for rows in [0, NANBEIGE_VOCAB_SIZE + 1] {
        let mut selected = selected("ner", &[]);
        selected.max_selected_rows = Some(rows);
        assert_eq!(selected.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }
    for (task, flags) in [
        ("summarize", vec!["--reduce-summary"]),
        ("summarize", vec!["--synthesize-summary"]),
        ("keyphrases", vec!["--reduce-keyphrases"]),
        ("answer", vec!["--synthesize-answer"]),
    ] {
        assert_eq!(selected(task, &flags).execute(&mut NoIo, &mut NoIo),
            Err(CandidateError::Arguments));
    }
}

#[test]
fn clap_rejects_ambiguous_schedules_and_selection_without_explicit_cohorts() {
    let root = super::super::super::definition;
    for extra in [vec!["--max-selected-rows", "128"],
        vec!["--cohort-chunks", "3", "--prefill-rows", "4"]] {
        let mut args = vec!["candidate", "map", "--task", "ner", "--model", "m",
            "--memory-mib", "32768"];
        args.extend(extra);
        assert!(root().try_get_matches_from(args).is_err());
    }
    let mut ambiguous = command("ner", &["--prefill-rows", "4"]);
    ambiguous.cohort_chunks = Some(3);
    assert_eq!(ambiguous.validate().err(), Some(CandidateError::Arguments));
    let mut orphaned = selected("ner", &[]);
    orphaned.cohort_chunks = None;
    orphaned.max_selected_rows = Some(128);
    assert_eq!(orphaned.validate().err(), Some(CandidateError::Arguments));
}

#[test]
fn compact_input_and_exact_entity_union_keep_the_explicit_cohort_schedule() {
    for task in ["extract", "ner", "keyphrases", "summarize", "answer"] {
        let selected = selected(task, &["--input-encoding", "safe-bpe-v1"]);
        selected.validate().unwrap();
        assert!(selected.encoding.limits(&selected).unwrap().is_some());
    }
    let selected = selected("ner", &["--reduce-entities"]);
    selected.validate().unwrap();
    assert!(selected.entities.limits("ner", selected.max_map_result_bytes).unwrap().is_some());
    let help = super::super::definition().render_long_help().to_string();
    assert!(help.contains("--cohort-chunks"));
    assert!(help.contains("never prunes candidates"));
}

#[test]
fn exact_object_reconciliation_keeps_two_workspace_owners_beside_native_cohorts() {
    let ordinary = selected("extract", &[]);
    let (plain_args, plain_limits) = ordinary.validate().unwrap();
    for workers in ["1", "4"] {
        let object = selected("extract", &["--reconcile-object", "--compute-threads", workers]);
        let (args, mut limits) = object.validate().unwrap();
        assert!(object.extraction.object_limits(&object).unwrap().is_some());
        let object_bytes = object.extraction.object_workspace_bytes(&object).unwrap();
        assert!(object_bytes > 0);
        let peak = object.extraction.schedule_peak_bytes(&object, &args, limits).unwrap();
        if workers == "1" {
            let ordinary_peak = ordinary.extraction.schedule_peak_bytes(&ordinary, &plain_args, plain_limits).unwrap();
            assert_eq!(peak - ordinary_peak, 2 * object_bytes);
        }
        limits.memory_bytes = peak - 1;
        assert_eq!(object.extraction.check_schedule_memory(&object, &args, limits), Err(CandidateError::Arguments));
        assert_eq!(object.work_ceiling(), ordinary.work_ceiling());
        assert_eq!(object.max_total_mask_node_visits, ordinary.max_total_mask_node_visits);
    }
    selected("extract", &["--reconcile-object", "--input-encoding", "safe-bpe-v1"])
        .validate().unwrap();
}

#[test]
fn question_peak_prices_the_actual_complete_citation_and_occurrence_allowances() {
    use crate::validation::grounded_fields::{SourceFieldEvidence, VerifiedSourceSpan};
    let small = selected("answer", &["--max-qa-citations", "3", "--max-qa-evidence-spans", "7"]);
    let large = selected("answer", &["--max-qa-citations", "30", "--max-qa-evidence-spans", "70"]);
    let (small_args, small_limits) = small.validate().unwrap();
    let (large_args, large_limits) = large.validate().unwrap();
    let a = small.extraction.schedule_peak_bytes(&small, &small_args, small_limits).unwrap();
    let b = large.extraction.schedule_peak_bytes(&large, &large_args, large_limits).unwrap();
    assert_eq!(b - a, 27 * std::mem::size_of::<SourceFieldEvidence>() as u64
        + 2 * 63 * std::mem::size_of::<VerifiedSourceSpan>() as u64);
    assert_eq!(small.cohort_requirements(small_limits).unwrap(), large.cohort_requirements(large_limits).unwrap());
    assert_eq!(small.work_ceiling(), large.work_ceiling());
    assert_eq!(small.max_total_mask_node_visits, large.max_total_mask_node_visits);
}
