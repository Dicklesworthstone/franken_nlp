use super::*;
use crate::{
    native_engine::{constrained_int8::planned_work, decode::DecodeCancellationKind},
    tasks::mapreduce::ChunkLimits,
};
use std::time::Duration;

const MIB: u64 = 1 << 20;

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}

fn fixture() -> (Int8SampledSentimentMapHostConfig, SentimentRequest) {
    let context = 2048;
    let task = TaskBudget {
        max_input_tokens: 1793, max_output_tokens: 256,
        max_output_bytes: 65_536, max_grammar_states: 4096,
        max_kv_bytes: Int8MemoryRequirement::for_context(context).unwrap().kv_bytes,
    };
    let one = planned_work(task.max_input_tokens as usize, 32).unwrap();
    let work = (0..64).try_fold(Int8Work::default(), |sum, _| sum.checked_add(one)).unwrap();
    let config = Int8SampledSentimentMapHostConfig {
        native: NativeLimits {
            context_tokens: context, allocator_reserve_bytes: MIB,
            run: RunLimits { max_elapsed: Duration::from_secs(60),
                max_checkpoints: 1_000_000, cleanup_reserve_bytes: 65_536 },
        },
        planning: SampledSentimentLimits {
            max_input_bytes: 4096, max_result_bytes: 65_536, ..Default::default()
        },
        mapping: Int8SampledSentimentMapLimits {
            chunks: ChunkLimits { max_input_bytes: 4096, max_chunk_bytes: 512,
                max_chunk_tokens: 512, context_tokens: context, reserved_tokens: 1536,
                max_chunks: 8, max_tokenizer_calls: 256 },
            max_model_work: work, max_retained_result_bytes: MIB, max_result_bytes: 2 * MIB,
        },
        options: SampledSentimentOptions {
            effective_seed: [17; 32], samples: 2, temperature_milli: 1000,
            top_k: None, top_p_ppm: 1_000_000,
            max_sample_tokens: 32, max_justification_chars: 64,
        },
        preparation_reserve_bytes: 600 * MIB,
        max_sampler_bytes: json_sampling_workspace_bytes().unwrap(),
        mask_limits: MaskWorkLimits {
            max_trie_node_visits: 2_000_000, checkpoint_interval_nodes: 256,
        },
        max_mask_node_visits: u64::MAX, prefill: None, selected_rows: None,
    };
    let request = SentimentRequest {
        document: "Helpful service. caf\u{e9} \u{4e0a}\u{6d77}".into(),
        axes: vec![SentimentAxis::Valence, SentimentAxis::Arousal], budget: task,
    };
    (config, request)
}

fn facts() -> ArtifactIdentity {
    ArtifactIdentity {
        model_id: "Nanbeige4.2-3B".into(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".into(),
        recipe_id: "nanbeige42-int8-v1".into(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32),
    }
}

fn assert_same_quote(left: Int8SampledSentimentMapMemoryRequirement,
    right: Int8SampledSentimentMapMemoryRequirement) {
    assert_eq!(left.native.kv_bytes, right.native.kv_bytes);
    assert_eq!(left.workspace_bytes, right.workspace_bytes);
    assert_eq!(left.input_bytes, right.input_bytes);
    assert_eq!(left.output_reservation_bytes, right.output_reservation_bytes);
    assert_eq!(left.max_output_bytes, right.max_output_bytes);
    assert_eq!(left.max_output_tokens, right.max_output_tokens);
}

#[test]
fn reused_prefill_requires_the_extra_addresses_before_source_planning() {
    let (mut config, request) = fixture();
    let cold = json_sampling_workspace_bytes().unwrap();
    let reused = json_sampling_reuse_workspace_bytes(config.options.samples).unwrap();
    assert!(reused > cold);
    config.requirements(request.budget, request.axes.len()).unwrap();
    assert!(config.requirements_reusing_prefill(request.budget, request.axes.len()).is_err());
    config.max_sampler_bytes = reused - 1;
    assert!(config.requirements_reusing_prefill(request.budget, request.axes.len()).is_err());
    config.max_sampler_bytes = reused;
    config.requirements_reusing_prefill(request.budget, request.axes.len()).unwrap();
}

#[test]
fn the_sampler_is_charged_once_for_each_projection_and_prefill_schedule() {
    let morsels = Int8PrefillLimits { max_batch_rows: 4,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(4).unwrap() };
    for prefill in [None, Some(morsels)] {
        for selected in [None, Some(Int8JsonSparseLimits { max_rows_per_step: 4 })] {
            let (mut config, request) = fixture();
            config.prefill = prefill;
            config.selected_rows = selected;
            let cold = config.requirements(request.budget, request.axes.len()).unwrap();
            let cold_sampler = config.max_sampler_bytes;
            config.max_sampler_bytes = json_sampling_reuse_workspace_bytes(config.options.samples).unwrap();
            let reused = config.requirements_reusing_prefill(request.budget, request.axes.len()).unwrap();
            let declared = config.requirements(request.budget, request.axes.len()).unwrap();
            assert_same_quote(reused, declared);
            assert_eq!(reused.workspace_bytes - cold.workspace_bytes,
                config.max_sampler_bytes - cold_sampler);
            assert_eq!(reused.native.kv_bytes, cold.native.kv_bytes);
            assert_eq!(reused.input_bytes, cold.input_bytes);
            assert_eq!(reused.output_reservation_bytes, cold.output_reservation_bytes);
        }
    }
}

#[test]
fn one_reusable_address_workspace_spans_all_chunks_and_axes() {
    let (mut config, request) = fixture();
    config.max_sampler_bytes = json_sampling_reuse_workspace_bytes(config.options.samples).unwrap();
    let all = config.requirements_reusing_prefill(request.budget, 4).unwrap();
    config.mapping.chunks.max_chunks = 4;
    config.mapping.chunks.max_input_bytes = 2048;
    config.planning.max_input_bytes = 2048;
    let one = config.requirements_reusing_prefill(request.budget, 1).unwrap();
    assert_eq!(all.workspace_bytes, one.workspace_bytes);
    assert_eq!(all.native.kv_bytes, one.native.kv_bytes);
    let previous_sampler = config.max_sampler_bytes;
    config.options.samples = 3;
    assert!(config.requirements_reusing_prefill(request.budget, 1).is_err());
    config.max_sampler_bytes = json_sampling_reuse_workspace_bytes(config.options.samples).unwrap();
    let more = config.requirements_reusing_prefill(request.budget, 1).unwrap();
    assert_eq!(more.workspace_bytes - one.workspace_bytes,
        config.max_sampler_bytes - previous_sampler);
}

#[test]
fn the_owned_plan_binds_reuse_and_sampler_capacity_before_native_admission() {
    for selected in [None, Some(Int8JsonSparseLimits { max_rows_per_step: 4 })] {
        let (mut config, request) = fixture();
        config.selected_rows = selected;
        config.max_sampler_bytes = json_sampling_reuse_workspace_bytes(config.options.samples).unwrap();
        let required = config.requirements_reusing_prefill(request.budget, request.axes.len()).unwrap();
        let model = facts();
        let planner = Int8SampledSentimentPlanner::for_model_with_encoding(&model,
            config.options.clone(), request.budget, config.planning, UntrustedEncoding::ByteFallback).unwrap();
        let planner = match selected {
            Some(limits) => planner.with_selected_rows(limits).unwrap(),
            None => planner,
        };
        let plan = planner.plan_document_with_control(&request, config.mapping, &mut Continue).unwrap();
        let mut input = MapInput { request, config, encoding: UntrustedEncoding::ByteFallback };
        validate_prepared_schedule(&plan, &input, required, &model, false).unwrap();
        assert!(validate_prepared_schedule(&plan, &input, required, &model, true).is_err());
        let plan = plan.with_reused_prefill();
        assert!(plan.preflight_metadata().reuses_prefill());
        validate_prepared_schedule(&plan, &input, required, &model, true).unwrap();
        assert!(validate_prepared_schedule(&plan, &input, required, &model, false).is_err());
        assert_eq!(plan.sampler_requirement_bytes().unwrap(), input.config.max_sampler_bytes);
        input.config.max_sampler_bytes = json_sampling_workspace_bytes().unwrap();
        let cold = input.config.requirements(input.request.budget, input.request.axes.len()).unwrap();
        assert!(validate_prepared_schedule(&plan, &input, cold, &model, true).is_err());
    }
}

#[test]
fn invalid_sample_counts_cannot_quote_reused_storage() {
    let (mut config, request) = fixture();
    config.max_sampler_bytes = u64::MAX;
    for samples in [0, usize::MAX] {
        config.options.samples = samples;
        assert!(config.requirements_reusing_prefill(request.budget, request.axes.len()).is_err());
    }
}
