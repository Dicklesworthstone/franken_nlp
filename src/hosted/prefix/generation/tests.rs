use super::*;
use crate::{
    execution_identity::{NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    native_engine::{
        generation::{GenerationLimits, GenerationOptions, GenerationSampling},
        strict_int8::STRICT_INT8_EXECUTION,
    },
};
use std::time::Duration;

fn identity() -> ExecutionIdentity {
    let digest = Sha256Digest::of_bytes(b"hosted-prefix-generation-fixture");
    ExecutionIdentity {
        schema_version: 1, source_revision: "fixture-revision".into(),
        logical_model_digest: digest, artifact_format: "synthetic-only".into(),
        quant_recipe: "fixture-int8".into(), packing_set_digest: digest,
        tokenizer_digest: digest, template_digest: digest, task_spec: "generate-v1".into(),
        taskir_digest: digest, prompt_digest: digest, grammar_compiler_version: "none".into(),
        schema_digest: digest, numerics_profile: NumericsProfile::StrictQuantized { version: 1 },
        kv_dtype: "bf16".into(), sampler_version: "fixture".into(),
        thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: digest, decision_policy_digest: digest,
        backend_semantic_version: STRICT_INT8_EXECUTION.into(),
        host_class: None, compiler_identity: None,
    }
}
fn plan(prompt: Vec<u32>, options: GenerationOptions) -> Int8GenerationPlan {
    Int8GenerationPlan::compile(prompt, options, identity(), "private-item", 3,
        GenerationLimits::default()).unwrap()
}
fn limits(plan: &Int8GenerationPlan, prefix: usize, capacity: usize) -> Int8PrefixGenerationLimits {
    let required = Int8MemoryRequirement::for_context(prefix + capacity).unwrap();
    Int8PrefixGenerationLimits {
        suffix_capacity: capacity,
        memory: Int8MemoryBudget {
            max_kv_bytes: capacity as u64 * KV_BYTES_PER_TOKEN as u64,
            max_rope_bytes: required.rope_bytes,
            max_scratch_payload_bytes: required.scratch_payload_bound,
        },
        native: Int8RunBudget::exact(plan.prefix_work(prefix).unwrap()),
        max_sampler_bytes: plan.sampler_bytes(),
        host: PrefixHostLimits {
            allocator_reserve_bytes: 65536,
            run: RunLimits { max_elapsed: Duration::from_secs(60),
                max_checkpoints: 1_000_000, cleanup_reserve_bytes: 65536 },
        },
    }
}

#[test]
fn complete_retained_prompt_admits_one_head_with_zero_private_kv() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(1, 100, 0));
    let quote = int8_prefix_generation_requirements(&plan, 3, limits(&plan, 3, 0)).unwrap();
    assert_eq!(quote.native.kv_bytes, 0);
    assert_eq!(quote.work.forward_positions, 0);
    assert_eq!(quote.work.attention_pairs, 0);
    assert_eq!(quote.work.projected_logits, NANBEIGE_VOCAB_SIZE as u64);
    assert!(quote.native.rope_bytes > 0);
    assert!(quote.native.scratch_payload_bound > 0);
    assert!(quote.workspace_bytes >= quote.retained_plan_payload_bytes + quote.sampler_bytes);
    assert!(quote.total_bytes().unwrap() > quote.workspace_bytes);
}

#[test]
fn every_private_memory_work_and_sampler_limit_refuses_before_any_runtime_is_needed() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(4, 100, 0));
    let exact = limits(&plan, 2, 4);
    int8_prefix_generation_requirements(&plan, 2, exact).unwrap();
    for axis in 0..9 {
        let mut short = exact;
        match axis {
            0 => short.suffix_capacity -= 1,
            1 => short.memory.max_kv_bytes -= 1,
            2 => short.memory.max_rope_bytes -= 1,
            3 => short.memory.max_scratch_payload_bytes -= 1,
            4 => short.native.max_forward_positions -= 1,
            5 => short.native.max_attention_pairs -= 1,
            6 => short.native.max_projection_work.dot_products -= 1,
            7 => short.native.max_projection_work.multiply_accumulates -= 1,
            _ => short.max_sampler_bytes -= 1,
        }
        assert!(int8_prefix_generation_requirements(&plan, 2, short).is_err(), "axis {axis}");
    }
}

#[test]
fn unused_private_capacity_is_priced_without_inventing_additional_model_work() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let small = int8_prefix_generation_requirements(&plan, 3, limits(&plan, 3, 1)).unwrap();
    let large = int8_prefix_generation_requirements(&plan, 3, limits(&plan, 3, 8)).unwrap();
    assert_eq!(small.work, large.work);
    assert_eq!(small.output_reservation_bytes, large.output_reservation_bytes);
    assert_eq!(large.native.kv_bytes - small.native.kv_bytes, 7 * KV_BYTES_PER_TOKEN as u64);
    assert!(large.total_bytes().unwrap() > small.total_bytes().unwrap());
}

#[test]
fn transferred_spare_capacity_and_sampling_workspace_remain_separate_live_owners() {
    let compact = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let mut prompt = Vec::with_capacity(1024); prompt.extend_from_slice(&[5, 6, 7]);
    let reserved = plan(prompt, GenerationOptions::greedy(2, 100, 0));
    let a = int8_prefix_generation_requirements(&compact, 3, limits(&compact, 3, 1)).unwrap();
    let b = int8_prefix_generation_requirements(&reserved, 3, limits(&reserved, 3, 1)).unwrap();
    assert!(b.retained_plan_payload_bytes > a.retained_plan_payload_bytes);
    assert!(b.workspace_bytes > a.workspace_bytes);
    assert_eq!(b.native, a.native);
    assert_eq!(b.work, a.work);
    let mut options = GenerationOptions::greedy(2, 100, 0);
    options.sampling = GenerationSampling::Seeded { effective_seed: [7; 32],
        temperature_milli: 1000, top_k: None, top_p_ppm: 900_000 };
    let sampled = plan(vec![5, 6, 7], options);
    let c = int8_prefix_generation_requirements(&sampled, 3, limits(&sampled, 3, 1)).unwrap();
    assert!(c.sampler_bytes > a.sampler_bytes);
    assert!(c.workspace_bytes > a.workspace_bytes);
    assert_eq!(c.output_reservation_bytes, a.output_reservation_bytes);
}

#[test]
fn malformed_prefix_capacity_and_overflow_never_become_small_successful_quotes() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let exact = limits(&plan, 2, 2);
    for prefix in [0, 4, usize::MAX] {
        assert!(int8_prefix_generation_requirements(&plan, prefix, exact).is_err());
    }
    let mut huge = exact; huge.suffix_capacity = usize::MAX;
    assert!(int8_prefix_generation_requirements(&plan, 2, huge).is_err());
    let mut overflow = exact; overflow.host.allocator_reserve_bytes = u64::MAX;
    assert!(int8_prefix_generation_requirements(&plan, 2, overflow).is_err());
    let mut zero = exact; zero.host.allocator_reserve_bytes = 0;
    assert!(int8_prefix_generation_requirements(&plan, 2, zero).is_err());
    let mut cleanup = exact; cleanup.host.run.cleanup_reserve_bytes = 0;
    assert!(int8_prefix_generation_requirements(&plan, 2, cleanup).is_err());
}

#[test]
fn raw_content_tokens_and_result_staging_remain_charged_after_native_work() {
    let short = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let long = plan(vec![5, 6, 7], GenerationOptions::greedy(4, 4096, 0));
    let a = int8_prefix_generation_requirements(&short, 3, limits(&short, 3, 1)).unwrap();
    let b = int8_prefix_generation_requirements(&long, 3, limits(&long, 3, 3)).unwrap();
    assert!(a.output_reservation_bytes >= 100 + 2 * (size_of::<u32>() + size_of::<f32>()) as u64);
    assert!(b.output_reservation_bytes > a.output_reservation_bytes);
    assert!(b.total_bytes().unwrap() >= b.output_reservation_bytes + b.cleanup_reserve_bytes);
    fn send<T: Send + 'static>() {}
    send::<HostedOutput<Int8GenerationRun>>();
}
