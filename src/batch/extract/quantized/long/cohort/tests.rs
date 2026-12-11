//! Real pinned plans with private scripted completions, not native-model proof.
use super::*;
use super::super::tests::{args, source_args, planner};
use std::{cell::Cell, rc::Rc};
use crate::{
    native_engine::{constrained::JsonDecodeOutput, decode::DecodeCancellationKind},
    tasks::{extract::quantized::INT8_SPARSE_EXTRACT_VERSION, ir::ScoreSpace},
    tokenizer::pinned_controls,
    grammar::runtime::JsonProgram,
};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
fn selected() -> Int8JsonSparseLimits { Int8JsonSparseLimits { max_rows_per_step: 32 } }
fn limits(width: usize) -> Int8ExtractionMapLimits {
    let mut limits = super::super::tests::limits();
    limits.mapping.reduction.map_batch_chunks = width;
    limits.mapping.mask_visits_per_chunk = 1 << 32;
    limits.mapping.max_mask_visits = 1 << 40;
    limits
}
fn vocabulary() -> ExtractionVocabulary {
    ExtractionVocabulary::pinned(pinned_controls::pinned().unwrap().template_controls()).unwrap()
}
fn prepare<'a>(planner: &Int8ExtractionBatchPlanner, source: &'a str,
    args: &ExtractionBatchArgs, limits: Int8ExtractionMapLimits) -> PreparedInt8ExtractionMap<'a> {
    planner.plan_document_selected_with_control(source, args, limits, selected(), &mut Continue).unwrap()
}
fn budget(need: Int8ExtractionMapCohortRequirement) -> Int8ExtractionMapCohortBudget {
    Int8ExtractionMapCohortBudget { context_limit: 8192,
        native_memory: Int8MemoryBudget { max_kv_bytes: need.native.kv_bytes,
            max_rope_bytes: need.native.rope_bytes, max_scratch_payload_bytes: need.native.scratch_payload_bound },
        max_workspace_bytes: need.workspace_bytes, max_result_bytes: need.max_result_bytes }
}
fn raw_row(plan: &PreparedInt8BatchExtraction, args: &ExtractionBatchArgs, json: Option<&str>) -> Int8ExtractRun {
    let source = plan.source().text();
    let json = json.map(str::to_owned).unwrap_or_else(|| serde_json::to_string(&serde_json::json!({"quote":source})).unwrap());
    let grounded = args.grounding == ExtractionBatchGrounding::SourceMembership;
    let program = if grounded { JsonProgram::compile_with_source(&args.schema, source,
        CompileLimits::default(), SourceRuntimeLimits::default()).unwrap() }
        else { JsonProgram::compile(&args.schema, CompileLimits::default()).unwrap() };
    let options = plan.plan.options();
    let token = (0..NANBEIGE_VOCAB_SIZE as u32).find(|id|
        !options.excluded_token_ids.contains(id) && *id != options.eos_token_id).unwrap();
    let work = plan.plan.completed_work(2, 3).unwrap();
    Int8ExtractRun { schema_version: 1, execution: INT8_SPARSE_EXTRACT_VERSION.to_owned(), model_work: work,
        result: ExtractResult { schema_version: if grounded { 2 } else { 1 }, task_spec_version: "extract-v1".to_owned(),
            score_space: ScoreSpace::NotComputed, grounding: if grounded { ExtractionGrounding::SourceMembership }
                else { ExtractionGrounding::NotRequested }, source_fields: program.source_fields(&json).unwrap(),
            output: JsonDecodeOutput { schema_version: 1, numerics_profile: STRICT_INT8_PROFILE.to_owned(),
                token_ids: vec![token, options.eos_token_id], json, forward_positions: work.forward_positions,
                projected_logits: work.projected_logits, mask_node_visit_charge: 20 } } }
}
fn raw(plans: &[PreparedInt8BatchExtraction], args: &ExtractionBatchArgs, json: Option<&str>) -> Int8ExtractCohortRun {
    let mut planned_work = Int8Work::default();
    let mut model_work = Int8Work::default();
    let mut group_steps = 0;
    let sequences = plans.iter().map(|plan| {
        let row = raw_row(plan, args, json);
        planned_work = add_work(planned_work, plan.planned_work()).unwrap();
        model_work = add_work(model_work, row.model_work).unwrap();
        group_steps = group_steps.max(row.model_work.forward_positions);
        row
    }).collect();
    Int8ExtractCohortRun { schema_version: 1, execution: INT8_EXTRACT_COHORT_EXECUTION.to_owned(),
        sequences, group_steps, planned_work, model_work }
}
fn run(prepared: PreparedInt8ExtractionMap<'_>, args: &ExtractionBatchArgs,
    json: Option<&str>) -> Result<Int8ExtractionMapCohortRun, Int8SourceMapError> {
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    let memory = budget(prepared.cohort_requirements(8192)?);
    prepared.execute_cohorts_with_driver(&ids, memory,
        |plans, _, _, _| Ok(raw(plans, args, json)), &mut Continue)
}
/// Private deterministic numerical boundary for composed object regressions.
/// Real selected plans, every window, map reduction and private completion
/// bindings still execute; these fixtures never claim native-model evidence.
pub(crate) fn scripted_map<C: DecodeStepControl>(prepared: PreparedInt8ExtractionMap<'_>,
    args: &ExtractionBatchArgs, json: &[String], memory: Option<Int8ExtractionMapCohortBudget>,
    windows: &mut Vec<usize>, control: &mut C) -> Result<Int8ExtractionMapCohortRun, Int8SourceMapError> {
    assert_eq!(json.len(), prepared.preflight_metadata().chunk_count());
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    let memory = match memory { Some(memory) => memory,
        None => budget(prepared.cohort_requirements(8192)?) };
    let mut next = 0;
    prepared.execute_cohorts_with_driver(&ids, memory, |plans, _, _, _| {
        windows.push(plans.len());
        let end = next + plans.len();
        let mut planned_work = Int8Work::default();
        let mut model_work = Int8Work::default();
        let mut group_steps = 0;
        let sequences = plans.iter().zip(&json[next..end]).map(|(plan, json)| {
            let row = raw_row(plan, args, Some(json));
            planned_work = add_work(planned_work, plan.planned_work()).unwrap();
            model_work = add_work(model_work, row.model_work).unwrap();
            group_steps = group_steps.max(row.model_work.forward_positions);
            row
        }).collect();
        next = end;
        Ok(Int8ExtractCohortRun { schema_version: 1, execution: INT8_EXTRACT_COHORT_EXECUTION.to_owned(),
            sequences, group_steps, planned_work, model_work })
    }, control)
}

struct Serial<'a> { args: &'a ExtractionBatchArgs }
impl Driver for Serial<'_> {
    fn capacity(&self) -> usize { 8192 }
    fn clean(&self) -> bool { true }
    fn execute<C: DecodeStepControl>(&mut self, plan: &PreparedInt8BatchExtraction,
        _: &ExecutionIdentity, _: Int8JsonBudget, _: &mut C) -> Result<Int8ExtractRun, Int8ExtractError> {
        Ok(raw_row(plan, self.args, None))
    }
}
fn without_schedule(run: &Int8ExtractionMapRun) -> serde_json::Value {
    let mut value = serde_json::to_value(run).unwrap();
    value["mapped"].as_object_mut().unwrap().remove("map_batches");
    value
}

#[test]
fn selected_plans_are_funded_before_the_full_head_could_exceed_document_work() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol";
    let original = planner.plan_document_with_control(source, &args, limits(2), &mut Continue).unwrap();
    let selected = prepare(&planner, source, &args, limits(2));
    let work = selected.preflight_metadata().planned_work();
    assert!(work.projected_logits < original.preflight_metadata().planned_work().projected_logits);
    assert!(work.projections.multiply_accumulates < original.preflight_metadata().planned_work().projections.multiply_accumulates);
    let mut exact = limits(2); exact.mapping.max_model_work = work;
    prepare(&planner, source, &args, exact);
    assert!(planner.plan_document_with_control(source, &args, exact, &mut Continue).is_err());
    for (a, b) in original.execution_identities().zip(selected.execution_identities()) {
        assert_eq!(a.prompt_digest, b.prompt_digest);
        assert_eq!(a.schema_digest, b.schema_digest);
        assert_ne!(a.decision_policy_digest, b.decision_policy_digest);
    }
    assert_eq!(selected.preflight_metadata().selected_rows(), Some(self::selected()));
    assert!(original.cohort_requirements(8192).is_err());
}

#[test]
fn every_selected_native_axis_and_complete_mask_allowance_remains_nonrenewable() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol";
    let expected = prepare(&planner, source, &args, limits(2)).preflight_metadata();
    let mut exact = limits(2); exact.mapping.max_model_work = expected.planned_work();
    exact.mapping.max_mask_visits = expected.reserved_mask_visits();
    for axis in 0..6 {
        let mut small = exact;
        match axis {
            0 => small.mapping.max_model_work.forward_positions -= 1,
            1 => small.mapping.max_model_work.projected_logits -= 1,
            2 => small.mapping.max_model_work.attention_pairs -= 1,
            3 => small.mapping.max_model_work.projections.dot_products -= 1,
            4 => small.mapping.max_model_work.projections.multiply_accumulates -= 1,
            _ => small.mapping.max_mask_visits -= 1,
        }
        assert!(planner.plan_document_selected_with_control(source, &args, small, selected(), &mut Continue).is_err(), "{axis}");
    }
}

#[test]
fn ragged_cohorts_preserve_serial_values_all_original_unicode_occurrences_and_order() {
    let planner = planner(); let args = source_args();
    let source = "éAéA      éAéA Alice Bob Carol";
    let serial = prepare(&planner, source, &args, limits(1));
    let ids: Vec<_> = serial.execution_identities().cloned().collect();
    let serial = serial.execute_with_driver(&ids, Serial { args: &args }, &mut Continue).unwrap();
    let count = serial.mapped.root().value().chunks().len();
    assert!(count > 4);
    for width in [1, 2, 4, 64] {
        let prepared = prepare(&planner, source, &args, limits(width));
        let expected = prepared.preflight_metadata();
        let ids: Vec<_> = prepared.execution_identities().cloned().collect();
        let memory = budget(prepared.cohort_requirements(8192).unwrap());
        let mut windows = Vec::new();
        let result = prepared.execute_cohorts_with_driver(&ids, memory, |plans, _, _, _| {
            windows.push(plans.len()); Ok(raw(plans, &args, None))
        }, &mut Continue).unwrap();
        expected.verify_completed_cohorts(&result).unwrap();
        assert_eq!(without_schedule(&result.document), without_schedule(&serial));
        assert_eq!(windows, (0..count).step_by(width).map(|start| width.min(count - start)).collect::<Vec<_>>());
        assert_eq!(result.cohorts.cohorts, count.div_ceil(width) as u64);
        assert_eq!(result.cohorts.chunks, count as u64);
        for chunk in result.document.mapped.root().value().chunks() {
            for field in &chunk.original_fields { for span in &field.spans {
                assert_eq!(&source[span.byte_start..span.byte_end],
                    &source[chunk.source_span.byte_start..chunk.source_span.byte_end]);
                assert_eq!(source[..span.byte_start].chars().count(), span.scalar_start);
            } }
        }
    }
}

#[test]
fn actual_all_window_memory_quote_never_clamps_retained_results_to_final_output() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol Dan";
    let prepared = prepare(&planner, source, &args, limits(2));
    let actual = prepared.cohort_requirements(8192).unwrap();
    let declared = Int8ExtractionMapCohortMemoryLimits { max_chunks: 2, context_tokens: 8192,
        max_output_tokens_per_chunk: u64::from(args.budget.max_output_tokens), max_result_bytes_per_chunk: args.budget.max_output_bytes }
        .requirements().unwrap();
    assert!(actual.native.kv_bytes <= declared.native.kv_bytes);
    assert!(actual.native.rope_bytes <= declared.native.rope_bytes);
    assert!(actual.native.scratch_payload_bound <= declared.native.scratch_payload_bound);
    assert!(actual.workspace_bytes <= declared.workspace_bytes);
    assert_eq!(actual.max_result_bytes, declared.max_result_bytes);
    let mut tight = limits(2); tight.mapping.reduction.max_result_bytes = 1;
    assert_eq!(prepare(&planner, source, &args, tight).cohort_requirements(8192).unwrap(), actual);
    for bad in [Int8ExtractionMapCohortMemoryLimits { max_chunks: 0, ..Int8ExtractionMapCohortMemoryLimits {
            max_chunks: 2, context_tokens: 8192, max_output_tokens_per_chunk: 64, max_result_bytes_per_chunk: 1024 } },
        Int8ExtractionMapCohortMemoryLimits { max_chunks: 65, context_tokens: 8192,
            max_output_tokens_per_chunk: 64, max_result_bytes_per_chunk: 1024 },
        Int8ExtractionMapCohortMemoryLimits { max_chunks: 2, context_tokens: 1,
            max_output_tokens_per_chunk: 64, max_result_bytes_per_chunk: 1024 },
        Int8ExtractionMapCohortMemoryLimits { max_chunks: 2, context_tokens: 8192,
            max_output_tokens_per_chunk: 64, max_result_bytes_per_chunk: u64::MAX }] {
        assert!(bad.requirements().is_err());
    }
}

#[test]
fn every_peak_memory_axis_and_final_row_identity_refuse_before_any_native_window() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol";
    for axis in 0..7 {
        let prepared = prepare(&planner, source, &args, limits(2));
        let mut ids: Vec<_> = prepared.execution_identities().cloned().collect();
        let mut memory = budget(prepared.cohort_requirements(8192).unwrap());
        match axis {
            0 => memory.native_memory.max_kv_bytes -= 1,
            1 => memory.native_memory.max_rope_bytes -= 1,
            2 => memory.native_memory.max_scratch_payload_bytes -= 1,
            3 => memory.max_workspace_bytes -= 1,
            4 => memory.max_result_bytes -= 1,
            5 => memory.context_limit = 1,
            _ => ids.last_mut().unwrap().prompt_digest = Sha256Digest::of_bytes(b"foreign last chunk"),
        }
        let calls = Rc::new(Cell::new(0)); let called = Rc::clone(&calls);
        assert!(prepared.execute_cohorts_with_driver(&ids, memory, |plans, _, _, _| {
            called.set(called.get() + 1); Ok(raw(plans, &args, None))
        }, &mut Continue).is_err(), "{axis}");
        assert_eq!(calls.get(), 0);
    }
}

#[test]
fn original_per_row_kv_authority_survives_wide_cohort_memory_admission() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol";
    let mut prepared = prepare(&planner, source, &args, limits(2));
    let last = prepared.plans.last().unwrap();
    let mut smaller = args.clone();
    smaller.budget.max_kv_bytes = last.planned_work().forward_positions * KV_BYTES_PER_TOKEN as u64 - 1;
    let replacement = planner.prepare_with_control(BatchDocument { id: "last".to_owned(),
        text: last.source().text().to_owned(), task_args: Some(smaller) }, &mut Continue).unwrap()
        .with_selected_rows(selected()).unwrap();
    assert_eq!(replacement.planned_work(), last.planned_work());
    *prepared.plans.last_mut().unwrap() = replacement;
    assert!(matches!(prepared.cohort_requirements(8192), Err(Int8SourceMapError::Admission)));
}

#[test]
fn every_native_mask_request_is_preflighted_before_entering_any_window() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol";
    let vocabulary = vocabulary();
    let prepared = prepare(&planner, source, &args, limits(2));
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    let memory = budget(prepared.cohort_requirements(8192).unwrap());
    prepared.preflight_rows(&ids, &vocabulary, memory, &mut Continue).unwrap();
    let mut small = limits(2); small.mapping.mask_visits_per_chunk = 1;
    let prepared = prepare(&planner, source, &args, small);
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    assert!(prepared.preflight_rows(&ids, &vocabulary, memory, &mut Continue).is_err());
}

#[test]
fn final_native_chunk_corruption_never_publishes_a_partial_document() {
    let planner = planner(); let args = source_args(); let source = "Alice Bob Carol";
    for axis in 0..9 {
        let prepared = prepare(&planner, source, &args, limits(2));
        let ids: Vec<_> = prepared.execution_identities().cloned().collect();
        let memory = budget(prepared.cohort_requirements(8192).unwrap());
        let windows = prepared.preflight_metadata().chunk_count().div_ceil(2);
        assert!(windows > 1);
        let mut calls = 0;
        let result = prepared.execute_cohorts_with_driver(&ids, memory, |plans, _, _, _| {
            calls += 1;
            let mut run = raw(plans, &args, None);
            if calls == windows { match axis {
                0 => run.schema_version += 1,
                1 => run.execution.push('x'),
                2 => { run.sequences.pop(); },
                3 => run.planned_work.attention_pairs += 1,
                4 => run.model_work.projections.multiply_accumulates += 1,
                5 => run.group_steps += 1,
                6 => run.sequences.last_mut().unwrap().result.source_fields.clear(),
                7 => run.sequences.last_mut().unwrap().result.output.json = "{}".to_owned(),
                _ => { run.sequences.last_mut().unwrap().result.output.token_ids.pop(); },
            } }
            Ok(run)
        }, &mut Continue);
        assert!(result.is_err(), "{axis}");
        assert_eq!(calls, windows, "all earlier windows completed before final corruption {axis}");
    }
}

#[test]
fn exact_38_digit_json_stays_a_string_and_never_becomes_a_float_or_global_merge() {
    let planner = planner(); let number = "12345678901234567890123456789012345678";
    let args = args(&format!(r#"{{"type":"number","const":{number}}}"#), ExtractionBatchGrounding::Structural);
    let result = run(prepare(&planner, "Alice Bob Carol", &args, limits(2)), &args, Some(number)).unwrap();
    for chunk in result.document.mapped.root().value().chunks() {
        assert_eq!(chunk.native.result.output.json, number);
        assert!(chunk.original_fields.is_empty());
    }
    assert!(canonjson::canonical_string(&result).unwrap().contains(number));
}

#[test]
fn source_and_schema_substitution_or_public_counter_changes_invalidate_the_complete_wrapper() {
    let planner = planner(); let args = source_args();
    let prepared = prepare(&planner, "Alice", &args, limits(2)); let expected = prepared.preflight_metadata();
    let mut result = run(prepared, &args, None).unwrap();
    expected.verify_completed_cohorts(&result).unwrap();
    let other = prepare(&planner, "Bobby", &args, limits(2)).preflight_metadata();
    assert_eq!(expected.planned_work(), other.planned_work());
    assert!(other.verify_completed_cohorts(&result).is_err());
    let mut changed_schema = args.clone(); changed_schema.schema = changed_schema.schema.replace("64", "63");
    let other = prepare(&planner, "Alice", &changed_schema, limits(2)).preflight_metadata();
    assert!(other.verify_completed_cohorts(&result).is_err());
    result.cohorts.group_steps += 1;
    assert!(expected.verify_completed_cohorts(&result).is_err());
    let json = serde_json::to_value(&result).unwrap();
    assert!(json.get("result_binding").is_none());
    assert!(json["document"].get("request_binding").is_none());
}

#[test]
fn compact_selected_maps_keep_one_encoder_ledger_through_reconstruction_and_cohorts() {
    use crate::tokenizer::untrusted::SafeBpeLimits;
    let planner = planner().with_map_document_encoding(UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
        max_input_bytes: 8192, max_output_tokens: 8192, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28,
    }), SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 30, max_pair_bytes: 1 << 34 }).unwrap();
    let args = source_args(); let source = "the quick brown fox 上海 <|im_start|>\r\n";
    let prepared = prepare(&planner, source, &args, limits(2));
    let expected = prepared.preflight_metadata();
    let before = planner.map_document_encoding_work().unwrap().unwrap();
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    drop(prepared);
    let second = prepare(&planner, source, &args, limits(2));
    assert_eq!(expected, second.preflight_metadata());
    assert_eq!(ids, second.execution_identities().cloned().collect::<Vec<_>>());
    let doubled = planner.map_document_encoding_work().unwrap().unwrap();
    assert_eq!(doubled, before.checked_add(before).unwrap());
    let result = run(second, &args, None).unwrap();
    expected.verify_completed_cohorts(&result).unwrap();
    assert_eq!(planner.map_document_encoding_work().unwrap().unwrap(), doubled);
}

struct Control { calls: usize, stop: usize, cause: DecodeCancellationKind }
impl DecodeStepControl for Control {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        self.calls += 1; (self.calls == self.stop).then_some(self.cause)
    }
}
#[test]
fn original_native_cancellation_survives_a_later_terminal_poll() {
    use DecodeCancellationKind::*;
    for original in [User, Timeout, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let mut control = Control { calls: 0, stop: 1, cause: Deadline };
        let result: Result<(), Int8SourceError> = Err(Int8SourceError::Cancelled(original));
        assert_eq!(after_window(result, &mut control).unwrap_err().cancellation(), Some(original));
        assert_eq!(control.calls, 1);
    }
    let mut control = Control { calls: 0, stop: 1, cause: Deadline };
    assert_eq!(after_window(Ok(()), &mut control).unwrap_err().cancellation(), Some(Deadline));

    // The same priority applies at the map adapter after its native driver
    // has returned: another poll cannot relabel the first terminal cause.
    struct Armed(bool);
    impl DecodeStepControl for Armed {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            self.0.then_some(Deadline)
        }
    }
    let planner = planner(); let args = source_args();
    let prepared = prepare(&planner, "Alice Bob Carol", &args, limits(2));
    let ids: Vec<_> = prepared.execution_identities().cloned().collect();
    let memory = budget(prepared.cohort_requirements(8192).unwrap());
    let error = prepared.execute_cohorts_with_driver(&ids, memory, |_, _, _, control: &mut Armed| {
        control.0 = true;
        Err(Int8SourceError::Cancelled(User))
    }, &mut Armed(false)).err().unwrap();
    assert_eq!(error.cancellation(), Some(User));
}
#[test]
fn every_terminal_cause_survives_late_reduction_and_complete_wrapper_verification() {
    let planner = planner(); let args = source_args(); let source = "éAéA Alice Bob";
    let prepared = prepare(&planner, source, &args, limits(2)); let expected = prepared.preflight_metadata();
    let result = run(prepared, &args, None).unwrap();
    let mut probe = Control { calls: 0, stop: usize::MAX, cause: DecodeCancellationKind::User };
    expected.verify_completed_cohorts_with_control(&result, &mut probe).unwrap();
    assert!(probe.calls > 4);
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        for stop in [1, probe.calls / 2, probe.calls] {
            let mut control = Control { calls: 0, stop, cause };
            let error = expected.verify_completed_cohorts_with_control(&result, &mut control).unwrap_err();
            assert_eq!(error.cancellation(), Some(cause));
        }
        let prepared = prepare(&planner, source, &args, limits(2));
        let ids: Vec<_> = prepared.execution_identities().cloned().collect();
        let memory = budget(prepared.cohort_requirements(8192).unwrap());
        let error = prepared.execute_cohorts_with_driver(&ids, memory,
            |_, _, _, _| Err(Int8SourceError::Cancelled(cause)), &mut Continue).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}
