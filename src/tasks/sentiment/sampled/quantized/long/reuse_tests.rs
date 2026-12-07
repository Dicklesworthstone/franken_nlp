//! Model-free regressions for the complete-document physical reuse schedule.
//! Scripted native receipts pass through the real sample finalizer and sealed
//! map boundary. These fixtures do not establish neural or model equivalence.
use super::*;
use crate::{grammar::mask::MaskWorkLimits, native_engine::constrained::JsonDecodeOutput,
    tokenizer::untrusted::SafeBpeLimits};

const MASK_CHARGE: u64 = 7;
fn options() -> SampledSentimentOptions {
    SampledSentimentOptions { effective_seed: [37; 32], samples: 2, temperature_milli: 1000,
        top_k: None, top_p_ppm: 1_000_000, max_sample_tokens: 128, max_justification_chars: 64 }
}
fn task() -> TaskBudget {
    TaskBudget { max_input_tokens: 4096, max_output_tokens: 1024, max_output_bytes: MIB,
        max_grammar_states: 4096, max_kv_bytes: 1 << 30 }
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "nanbeige42-int8-v1".to_owned(), source_root_sha256: "ab".repeat(32),
        logical_model_sha256: "cd".repeat(32) }
}
fn limits() -> Int8SampledSentimentMapLimits {
    let mut work = Int8Work::default();
    work.forward_positions = u64::MAX; work.projected_logits = u64::MAX;
    work.attention_pairs = u64::MAX; work.projections.dot_products = u64::MAX;
    work.projections.multiply_accumulates = u64::MAX;
    Int8SampledSentimentMapLimits { chunks: ChunkLimits { max_input_bytes: 1024,
        max_chunk_bytes: 8, max_chunk_tokens: 4096, context_tokens: 4096,
        reserved_tokens: 127, max_chunks: 64, max_tokenizer_calls: 1024 },
        max_model_work: work, max_retained_result_bytes: 4 * MIB, max_result_bytes: 8 * MIB }
}
fn planner(selected: bool, compact: bool) -> Int8SampledSentimentPlanner {
    let encoding = if compact {
        UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096,
            max_output_tokens: 4096, max_pair_checks: 1_000_000, max_pair_bytes: 64 * MIB })
    } else { UntrustedEncoding::ByteFallback };
    let planner = Int8SampledSentimentPlanner::for_model_with_encoding(&facts(), options(), task(),
        SampledSentimentLimits::default(), encoding).unwrap();
    if selected {
        planner.with_selected_rows(Int8JsonSparseLimits { max_rows_per_step: 4 }).unwrap()
    } else { planner }
}
fn request(text: &str) -> SentimentRequest {
    SentimentRequest { document: text.to_owned(), axes: SentimentAxis::ALL.to_vec(), budget: task() }
}
fn prepare(planner: &Int8SampledSentimentPlanner, text: &str) -> PreparedInt8SampledSentimentMap {
    planner.plan_document_with_control(&request(text), limits(), &mut Continue).unwrap()
}
fn native_budget(map: &PreparedInt8SampledSentimentMap) -> Int8JsonBudget {
    let work = map.planned_work();
    Int8JsonBudget { native: Int8RunBudget::exact(work), json: JsonWorkBudget {
        max_forward_positions: work.forward_positions, max_projected_logits: work.projected_logits,
        max_kv_bytes: task().max_kv_bytes,
        max_total_mask_node_visits: map.max_output_tokens() * MASK_CHARGE,
        mask_limits: MaskWorkLimits { max_trie_node_visits: MASK_CHARGE as usize, checkpoint_interval_nodes: 1 } } }
}
fn synthetic(planner: &Int8SampledSentimentPlanner, plan: &PreparedInt8SampledSentiment,
    reuse_prefill: bool) -> Int8SampledSentimentRun {
    let mut dimensions = Vec::new(); let mut work = Int8Work::default();
    let (mut tokens, mut masks) = (0_u64, 0_u64);
    for axis in &plan.inner.axes {
        let mut samples = Vec::new();
        for (index, score) in [-20, 20].iter().enumerate() {
            let json = format!(r#"{{"score":{},"justification":"Fixture explanation."}}"#, score);
            let mut token_ids = planner.compiler.tokenizer.tokenizer()
                .encode_byte_fallback_only(json.as_bytes()).unwrap();
            token_ids.push(plan.inner.decode.eos_token_id);
            let generated = token_ids.len();
            let rows = if plan.selected_rows().is_some() { 2 } else { NANBEIGE_VOCAB_SIZE };
            let (start, positions) = if reuse_prefill && index > 0 {
                (axis.prompt.len() - 1, generated)
            } else { (0, axis.prompt.len() + generated - 1) };
            // Construct the physical receipt independently of the task's
            // scheduled sample-work verifier, using the native work oracle.
            let model_work = Int8Work::for_sequence(start, positions, generated * rows).unwrap();
            let native = Int8JsonRun { schema_version: 1,
                execution: projection::native_execution(plan.selected_rows(), reuse_prefill).to_owned(),
                model_work, output: JsonDecodeOutput { schema_version: 1,
                    numerics_profile: STRICT_INT8_PROFILE.to_owned(),
                    mask_node_visit_charge: generated as u64 * MASK_CHARGE,
                    token_ids, json, forward_positions: model_work.forward_positions,
                    projected_logits: model_work.projected_logits } };
            let sample = plan.finalize_sample_scheduled(axis, index, native, reuse_prefill).unwrap();
            work = work.checked_add(sample.model_work).unwrap();
            tokens += sample.generated_tokens as u64; masks += sample.mask_node_visit_charge;
            samples.push(sample);
        }
        dimensions.push(aggregate(axis.axis, samples).unwrap());
    }
    Int8SampledSentimentRun { schema_version: 1, execution: plan.execution_version(reuse_prefill).to_owned(),
        task_spec: "sentiment-v1".to_owned(), prompt_template_sha256: plan.inner.identity.template_digest,
        numerics_profile: STRICT_INT8_PROFILE.to_owned(), aggregation: SAMPLED_SENTIMENT_AGGREGATION_VERSION.to_owned(),
        interpretation: "generated_score_variation_not_calibrated_confidence".to_owned(),
        justification_status: "unverified_model_explanations_from_untrusted_document".to_owned(),
        sampler_version: JSON_SAMPLER_VERSION.to_owned(), samples_per_axis: plan.inner.options.samples,
        dimensions, model_work: work, generated_tokens: tokens, mask_node_visit_charge: masks }
}
fn execute(planner: &Int8SampledSentimentPlanner, map: &PreparedInt8SampledSentimentMap)
    -> Int8SampledSentimentMapRun {
    map.execute_chunks(MASK_CHARGE, native_budget(map), map.sampler_requirement_bytes().unwrap(),
        &mut Continue, |plan, child, _| {
            assert_eq!(child.native.max_forward_positions, plan.planned_work().forward_positions);
            assert_eq!(child.native.max_attention_pairs, plan.planned_work().attention_pairs);
            assert_eq!(child.native.max_projection_work, plan.planned_work().projections);
            assert_eq!(child.json.max_projected_logits, plan.planned_work().projected_logits);
            assert_eq!(child.json.max_total_mask_node_visits, plan.max_output_tokens() * MASK_CHARGE);
            Ok(synthetic(planner, plan, map.reuses_prefill()))
        }).unwrap()
}

#[test]
fn opt_in_keeps_cold_admission_and_original_sample_addresses_for_every_projection_and_encoder() {
    for selected in [false, true] {
        for compact in [false, true] {
            let planner = planner(selected, compact);
            let cold = prepare(&planner, "abcdefghabcdefgh");
            let reused = prepare(&planner, "abcdefghabcdefgh").with_reused_prefill();
            assert!(!cold.reuses_prefill()); assert!(!cold.preflight_metadata().reuses_prefill());
            assert!(reused.reuses_prefill()); assert!(reused.preflight_metadata().reuses_prefill());
            assert_eq!(cold.execution_identity(), reused.execution_identity());
            assert_eq!(cold.expected.request_binding, reused.expected.request_binding);
            assert_eq!(cold.expected.geometry, reused.expected.geometry);
            assert_eq!(cold.expected.encoding_work, reused.expected.encoding_work);
            assert_eq!(cold.planned_work(), reused.planned_work());
            assert_eq!(cold.required_context(), reused.required_context());
            assert_eq!(cold.max_output_tokens(), reused.max_output_tokens());
            assert_eq!(cold.preparation_requirement_bytes(), reused.preparation_requirement_bytes());
            assert_eq!(cold.sampler_requirement_bytes().unwrap(), json_sampling_workspace_bytes().unwrap());
            assert_eq!(reused.sampler_requirement_bytes().unwrap(),
                constrained_int8::json_sampling_reuse_workspace_bytes(options().samples).unwrap());
            assert!(reused.sampler_requirement_bytes().unwrap() > cold.sampler_requirement_bytes().unwrap());
            assert_eq!(reused.execution_version(), if selected {
                INT8_SAMPLED_SENTIMENT_MAP_SPARSE_REUSED_PREFILL_EXECUTION
            } else { INT8_SAMPLED_SENTIMENT_MAP_REUSED_PREFILL_EXECUTION });
            assert_eq!(cold.execution_version(), if selected {
                INT8_SAMPLED_SENTIMENT_MAP_SPARSE_EXECUTION
            } else { INT8_SAMPLED_SENTIMENT_MAP_EXECUTION });
            assert_eq!(cold.chunk_count(), 2);
            for (left, right) in cold.chunks.iter().zip(&reused.chunks) {
                assert_eq!(left.plan.execution_identity(), right.plan.execution_identity());
                assert_eq!(left.plan.inner.options.samples, right.plan.inner.options.samples);
                assert_eq!(left.plan.inner.options.effective_seed, right.plan.inner.options.effective_seed);
                for (a, b) in left.plan.inner.axes.iter().zip(&right.plan.inner.axes) {
                    assert_eq!(a.identity, b.identity); assert_eq!(a.prompt, b.prompt);
                }
            }
            assert_ne!(reused.chunks[0].plan.inner.axes[0].identity.decision_policy_digest,
                reused.chunks[1].plan.inner.axes[0].identity.decision_policy_digest);
        }
    }
}

#[test]
fn repeated_prefill_work_is_removed_once_per_axis_without_changing_samples_or_document_reduction() {
    for selected in [false, true] {
        let planner = planner(selected, false);
        let cold = prepare(&planner, "abcdefghé");
        let reused = prepare(&planner, "abcdefghé").with_reused_prefill();
        let cold_run = execute(&planner, &cold); let run = execute(&planner, &reused);
        assert_eq!(cold_run.aggregate, run.aggregate);
        assert_eq!(cold_run.generated_tokens, run.generated_tokens);
        assert_eq!(cold_run.mask_node_visit_charge, run.mask_node_visit_charge);
        assert_eq!(cold_run.planned_mask_node_visit_charge, run.planned_mask_node_visit_charge);
        assert_eq!(cold_run.planned_model_work, run.planned_model_work);
        assert_eq!(cold_run.model_work.projected_logits, run.model_work.projected_logits);
        let (mut forwards, mut attention) = (0_u64, 0_u64);
        for chunk in &reused.chunks {
            for axis in &chunk.plan.inner.axes {
                let prefix = axis.prompt.len() as u64 - 1;
                let later = options().samples as u64 - 1;
                forwards += prefix * later;
                attention += Int8Work::for_sequence(0, prefix as usize, 0).unwrap().attention_pairs * later;
            }
        }
        assert_eq!(cold_run.model_work.forward_positions - run.model_work.forward_positions, forwards);
        assert_eq!(cold_run.model_work.attention_pairs - run.model_work.attention_pairs, attention);
        assert!(cold_run.model_work.projections.dot_products > run.model_work.projections.dot_products);
        assert!(cold_run.model_work.projections.multiply_accumulates > run.model_work.projections.multiply_accumulates);
        for (a, b) in cold_run.chunks.iter().zip(&run.chunks) {
            assert_eq!(a.source_span, b.source_span); assert_eq!(a.source_tokens, b.source_tokens);
            for (x, y) in a.run.dimensions.iter().zip(&b.run.dimensions) {
                for (left, right) in x.samples.iter().zip(&y.samples) {
                    assert_eq!(left.sample_index, right.sample_index);
                    assert_eq!(left.score, right.score); assert_eq!(left.justification, right.justification);
                    assert_eq!(left.generated_tokens, right.generated_tokens);
                    assert_eq!(left.mask_node_visit_charge, right.mask_node_visit_charge);
                    if right.sample_index == 0 { assert_eq!(left.model_work, right.model_work); }
                    else { assert_eq!(right.model_work.forward_positions, right.generated_tokens as u64); }
                }
            }
        }
        reused.preflight_metadata().verify_completed_with_control(&run, &mut Continue).unwrap();
        assert_eq!(execute(&planner, &reused), run);
    }
}

#[test]
fn copied_cold_expectations_and_sealed_child_markers_cannot_accept_a_different_schedule() {
    for selected in [false, true] {
        let planner = planner(selected, false);
        let cold = prepare(&planner, "abcdefghabcdefgh");
        let cold_expected = cold.preflight_metadata();
        let cold_run = execute(&planner, &cold);
        let reused = cold.with_reused_prefill(); let run = execute(&planner, &reused);
        assert!(cold_expected.verify_completed_with_control(&run, &mut Continue).is_err());
        assert!(reused.expected.verify_completed_with_control(&cold_run, &mut Continue).is_err());
        for child in [false, true] {
            let mut changed = run.clone();
            if child {
                changed.chunks[0].run.execution = projection::execution(reused.selected_rows(), false).to_owned();
            } else { changed.execution = cold_expected.execution_version().to_owned(); }
            // Even an internal test re-sealing the modified payload cannot
            // replace the schedule held by the immutable expected metadata.
            changed.result_binding = binding::result(&changed, reused.max_result_bytes(), &mut Continue).unwrap();
            assert!(reused.expected.verify_completed_with_control(&changed, &mut Continue).is_err());
        }
        let other = prepare(&planner, "abcdefghabcdefgi").with_reused_prefill();
        assert!(other.expected.verify_completed_with_control(&run, &mut Continue).is_err());
    }
}

#[test]
fn a_reuse_marker_cannot_disguise_cold_work_or_self_consistent_work_mutation() {
    for selected in [false, true] {
        let planner = planner(selected, false);
        let map = prepare(&planner, "abcdefghabcdefgh").with_reused_prefill();
        for fault in 0..6 {
            let mut calls = 0;
            let error = map.execute_chunks(MASK_CHARGE, native_budget(&map), map.sampler_requirement_bytes().unwrap(),
                &mut Continue, |plan, _, _| {
                    calls += 1;
                    let mut run = synthetic(&planner, plan, fault != 0);
                    if fault == 0 { run.execution = plan.execution_version(true).to_owned(); }
                    else {
                        let sample = &mut run.dimensions[0].samples[1].model_work;
                        match fault {
                            1 => { sample.forward_positions += 1; run.model_work.forward_positions += 1; }
                            2 => { sample.attention_pairs += 1; run.model_work.attention_pairs += 1; }
                            3 => { sample.projected_logits += 1; run.model_work.projected_logits += 1; }
                            4 => { sample.projections.dot_products += 1; run.model_work.projections.dot_products += 1; }
                            _ => { sample.projections.multiply_accumulates += 1; run.model_work.projections.multiply_accumulates += 1; }
                        }
                    }
                    Ok(run)
                }).err().unwrap();
            assert!(error.cancellation().is_none()); assert_eq!(calls, 1, "fault {fault}");
        }
    }
}

#[test]
fn reuse_sampler_and_every_cold_work_ceiling_are_checked_before_the_first_chunk() {
    let vocabulary = SampledSentimentVocabulary::pinned().unwrap();
    for selected in [false, true] {
        let planner = planner(selected, false);
        let map = prepare(&planner, "abcdefghabcdefgh").with_reused_prefill();
        let sampler = map.sampler_requirement_bytes().unwrap(); let budget = native_budget(&map);
        for storage in [json_sampling_workspace_bytes().unwrap(), sampler - 1] {
            assert!(matches!(map.complete_mask_charge(&vocabulary, budget, storage), Err(Int8SampledSentimentMapError::Work)));
            let mut calls = 0;
            assert!(matches!(map.execute_chunks(MASK_CHARGE, budget, storage, &mut Continue, |_, _, _| {
                calls += 1; Err(Int8SampledSentimentMapError::Admission)
            }), Err(Int8SampledSentimentMapError::Work)));
            assert_eq!(calls, 0);
        }
        assert_eq!(map.complete_mask_charge(&vocabulary, budget, sampler).unwrap(),
            map.max_output_tokens() * MASK_CHARGE);
        for field in 0..7 {
            let mut short = budget;
            match field {
                0 => short.native.max_forward_positions -= 1,
                1 => short.native.max_attention_pairs -= 1,
                2 => short.native.max_projection_work.dot_products -= 1,
                3 => short.native.max_projection_work.multiply_accumulates -= 1,
                4 => short.json.max_forward_positions -= 1,
                5 => short.json.max_projected_logits -= 1,
                _ => short.json.max_total_mask_node_visits -= 1,
            }
            let mut calls = 0;
            assert!(map.execute_chunks(MASK_CHARGE, short, sampler, &mut Continue, |_, _, _| {
                calls += 1; Err(Int8SampledSentimentMapError::Admission)
            }).is_err(), "field {field}");
            assert_eq!(calls, 0, "field {field}");
        }
    }
}

#[test]
fn compact_encoding_and_complete_utf8_source_geometry_survive_reused_execution() {
    let planner = planner(true, true);
    let source = "é\r\n好 test é\r\n好 test";
    let map = prepare(&planner, source).with_reused_prefill();
    let run = execute(&planner, &map);
    assert!(run.input_encoding.is_some()); assert_eq!(run.source_span.byte_end, source.len());
    assert_eq!(run.source_span.scalar_end, source.chars().count());
    assert_eq!(run.aggregate.source_scalars as usize, source.chars().count());
    let (mut bytes, mut scalars) = (0, 0);
    for chunk in &run.chunks {
        assert_eq!(chunk.source_span.byte_start, bytes); assert_eq!(chunk.source_span.scalar_start, scalars);
        bytes = chunk.source_span.byte_end; scalars = chunk.source_span.scalar_end;
    }
    assert_eq!((bytes, scalars), (source.len(), source.chars().count()));
    map.expected.verify_completed_with_control(&run, &mut Continue).unwrap();
}

#[test]
fn reused_receipts_obey_exact_retained_and_document_output_caps() {
    let planner = planner(false, false); let source = "abcdefghabcdefgh";
    let run = execute(&planner, &prepare(&planner, source).with_reused_prefill());
    let mut exact = limits(); exact.max_retained_result_bytes = run.retained_result_bytes;
    exact.max_result_bytes = serde_json::to_vec(&run).unwrap().len() as u64;
    let map = planner.plan_document_with_control(&request(source), exact, &mut Continue).unwrap().with_reused_prefill();
    assert_eq!(execute(&planner, &map).retained_result_bytes, exact.max_retained_result_bytes);
    for retained in [false, true] {
        let mut short = exact;
        if retained { short.max_retained_result_bytes -= 1; } else { short.max_result_bytes -= 1; }
        let map = planner.plan_document_with_control(&request(source), short, &mut Continue).unwrap().with_reused_prefill();
        assert!(map.execute_chunks(MASK_CHARGE, native_budget(&map), map.sampler_requirement_bytes().unwrap(),
            &mut Continue, |plan, _, _| Ok(synthetic(&planner, plan, true))).is_err());
    }
}

struct Control { cause: Option<DecodeCancellationKind> }
impl DecodeStepControl for Control {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.cause }
}
#[test]
fn cancelled_reused_chunks_never_publish_partial_document_success() {
    use DecodeCancellationKind::*;
    let planner = planner(false, false);
    let map = prepare(&planner, "abcdefghabcdefghabcdefgh").with_reused_prefill();
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        let mut calls = 0; let mut control = Control { cause: None };
        let error = map.execute_chunks(MASK_CHARGE, native_budget(&map), map.sampler_requirement_bytes().unwrap(),
            &mut control, |plan, _, control| {
                calls += 1;
                let run = synthetic(&planner, plan, true);
                if calls == 2 { control.cause = Some(cause); }
                Ok(run)
            }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause)); assert_eq!(calls, 2);
        let mut control = Control { cause: None };
        let error = map.execute_chunks(MASK_CHARGE, native_budget(&map), map.sampler_requirement_bytes().unwrap(),
            &mut control, |_, _, control| {
                control.cause = Some(Shutdown);
                Err(Int8SampledSentimentMapError::Cancelled(cause))
            }).err().unwrap();
        assert_eq!(error.cancellation(), Some(cause));
    }
}
