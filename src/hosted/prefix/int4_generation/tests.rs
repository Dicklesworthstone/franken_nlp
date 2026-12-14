//! Pure admission definitions; no runtime or model is constructed here.

use super::*;
use crate::{
    artifact::converter::PINNED_REVISION,
    execution_identity::{NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    native_engine::{
        generation::{GenerationLimits, GenerationOptions, GenerationSampling,
            grouped_int4::INT4_SOURCE_FORMAT},
        portable_int8::int4::convert::GROUPED_INT4_RECIPE,
        strict_int4::STRICT_INT4_EXECUTION,
    },
};
use std::time::Duration;

fn identity(width: usize) -> ExecutionIdentity {
    let digest = Sha256Digest::of_bytes(b"hosted-int4-prefix-generation-fixture");
    ExecutionIdentity {
        schema_version: 1, source_revision: PINNED_REVISION.into(),
        logical_model_digest: digest, artifact_format: INT4_SOURCE_FORMAT.into(),
        quant_recipe: format!("{GROUPED_INT4_RECIPE}:group={width}"),
        packing_set_digest: Sha256Digest::of_bytes(&crate::canonjson::canonical_bytes(&(
            INT4_SOURCE_FORMAT, "low-nibble-first-no-padding-f32le-scales-v1", digest, width,
        )).unwrap()),
        tokenizer_digest: PINNED_TOKENIZER_DIGESTS.model, template_digest: digest,
        task_spec: "generate-v1".into(), taskir_digest: digest, prompt_digest: digest,
        grammar_compiler_version: "none".into(), schema_digest: digest,
        numerics_profile: NumericsProfile::StrictQuantized { version: 2 },
        kv_dtype: "bf16".into(), sampler_version: "fixture".into(),
        thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: digest, decision_policy_digest: digest,
        backend_semantic_version: STRICT_INT4_EXECUTION.into(),
        host_class: None, compiler_identity: None,
    }
}
fn plan_with_width(prompt: Vec<u32>, options: GenerationOptions, width: usize) -> Int4GenerationPlan {
    Int4GenerationPlan::compile(prompt, options, identity(width), width, "private-item", 3,
        GenerationLimits::default()).unwrap()
}
fn plan(prompt: Vec<u32>, options: GenerationOptions) -> Int4GenerationPlan {
    plan_with_width(prompt, options, 127)
}
fn limits(plan: &Int4GenerationPlan, prefix: usize, capacity: usize) -> Int4PrefixGenerationLimits {
    let required = Int4MemoryRequirement::for_context(prefix + capacity, plan.group_width()).unwrap();
    Int4PrefixGenerationLimits {
        suffix_capacity: capacity,
        memory: Int4MemoryBudget {
            max_kv_bytes: capacity as u64 * KV_BYTES_PER_TOKEN as u64,
            max_rope_bytes: required.rope_bytes,
            max_scratch_payload_bytes: required.scratch_payload_bound,
        },
        native: Int4RunBudget::exact(plan.prefix_work(prefix).unwrap()),
        max_sampler_bytes: plan.sampler_bytes(),
        tokenizer_preparation_bytes: INT4_PREFIX_TOKENIZER_PREPARATION_BYTES,
        host: PrefixHostLimits {
            allocator_reserve_bytes: 65536,
            run: RunLimits { max_elapsed: Duration::from_secs(60),
                max_checkpoints: 1_000_000, cleanup_reserve_bytes: 65536 },
        },
    }
}

#[test]
fn complete_prompt_one_decision_admits_no_private_kv_but_pays_for_every_other_owner() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(1, 100, 0));
    let quote = int4_prefix_generation_requirements(&plan, 3, limits(&plan, 3, 0)).unwrap();
    assert_eq!(quote.native.kv_bytes, 0);
    assert_eq!(quote.work.forward_positions, 0);
    assert_eq!(quote.work.attention_pairs, 0);
    assert_eq!(quote.work.projected_logits, NANBEIGE_VOCAB_SIZE as u64);
    assert!(quote.work.projections.dot_products > NANBEIGE_VOCAB_SIZE as u64);
    assert!(quote.native.rope_bytes > 0);
    assert!(quote.native.scratch_payload_bound > 0);
    assert!(quote.workspace_bytes >= quote.retained_plan_payload_bytes + quote.sampler_bytes
        + quote.tokenizer_preparation_bytes);
    assert!(quote.total_bytes().unwrap() > quote.workspace_bytes);
}

#[test]
fn all_private_memory_native_work_sampler_and_tokenizer_limits_refuse_purely() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(4, 100, 0));
    let exact = limits(&plan, 2, 4);
    int4_prefix_generation_requirements(&plan, 2, exact).unwrap();
    for axis in 0..10 {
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
            8 => short.max_sampler_bytes -= 1,
            _ => short.tokenizer_preparation_bytes -= 1,
        }
        assert!(int4_prefix_generation_requirements(&plan, 2, short).is_err(), "axis {axis}");
    }
}

#[test]
fn unused_private_capacity_is_charged_without_inventing_additional_model_work() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let small = int4_prefix_generation_requirements(&plan, 3, limits(&plan, 3, 1)).unwrap();
    let large = int4_prefix_generation_requirements(&plan, 3, limits(&plan, 3, 8)).unwrap();
    assert_eq!(small.work, large.work);
    assert_eq!(small.output_reservation_bytes, large.output_reservation_bytes);
    assert_eq!(large.native.kv_bytes - small.native.kv_bytes, 7 * KV_BYTES_PER_TOKEN as u64);
    assert!(large.total_bytes().unwrap() > small.total_bytes().unwrap());
}

#[test]
fn spare_transferred_capacity_and_sampler_history_remain_separately_live() {
    let compact = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let mut prompt = Vec::with_capacity(1024); prompt.extend_from_slice(&[5, 6, 7]);
    let reserved = plan(prompt, GenerationOptions::greedy(2, 100, 0));
    let a = int4_prefix_generation_requirements(&compact, 3, limits(&compact, 3, 1)).unwrap();
    let b = int4_prefix_generation_requirements(&reserved, 3, limits(&reserved, 3, 1)).unwrap();
    assert!(b.retained_plan_payload_bytes > a.retained_plan_payload_bytes);
    assert!(b.workspace_bytes > a.workspace_bytes);
    assert_eq!(b.native, a.native);
    assert_eq!(b.work, a.work);
    let mut options = GenerationOptions::greedy(2, 100, 0);
    options.sampling = GenerationSampling::Seeded { effective_seed: [7; 32],
        temperature_milli: 1000, top_k: None, top_p_ppm: 900_000 };
    let sampled = plan(vec![5, 6, 7], options);
    let c = int4_prefix_generation_requirements(&sampled, 3, limits(&sampled, 3, 1)).unwrap();
    assert!(c.sampler_bytes > a.sampler_bytes);
    assert!(c.workspace_bytes > a.workspace_bytes);
    assert_eq!(c.output_reservation_bytes, a.output_reservation_bytes);
}

#[test]
fn actual_group_width_prices_both_unpack_workspace_and_group_dot_work() {
    let a = plan_with_width(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0), 127);
    let b = plan_with_width(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0), 128);
    let qa = int4_prefix_generation_requirements(&a, 2, limits(&a, 2, 2)).unwrap();
    let qb = int4_prefix_generation_requirements(&b, 2, limits(&b, 2, 2)).unwrap();
    assert_eq!(qa.native.kv_bytes, qb.native.kv_bytes);
    assert_eq!(qa.native.rope_bytes, qb.native.rope_bytes);
    assert_eq!(qa.native.scratch_payload_bound + 1, qb.native.scratch_payload_bound);
    assert_eq!(qa.work.attention_pairs, qb.work.attention_pairs);
    assert_eq!(qa.work.projections.multiply_accumulates, qb.work.projections.multiply_accumulates);
    assert!(qa.work.projections.dot_products > qb.work.projections.dot_products);
}

#[test]
fn pinned_tokenizer_identity_and_complete_preparation_reserve_are_mandatory() {
    let mut foreign = identity(127);
    foreign.tokenizer_digest = Sha256Digest::of_bytes(b"another-decoder");
    let foreign = Int4GenerationPlan::compile(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0),
        foreign, 127, "private-item", 3, GenerationLimits::default()).unwrap();
    assert!(matches!(int4_prefix_generation_requirements(&foreign, 3, limits(&foreign, 3, 1)),
        Err(HostedPrefixError::Hosted(HostedError::ModelIdentity))));
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let small = limits(&plan, 3, 1);
    let mut large = small; large.tokenizer_preparation_bytes += 1 << 20;
    let a = int4_prefix_generation_requirements(&plan, 3, small).unwrap();
    let b = int4_prefix_generation_requirements(&plan, 3, large).unwrap();
    assert_eq!(b.tokenizer_preparation_bytes - a.tokenizer_preparation_bytes, 1 << 20);
    assert_eq!(b.total_bytes().unwrap() - a.total_bytes().unwrap(), 1 << 20);
}

#[test]
fn malformed_prefix_and_overflow_never_become_small_successful_quotes() {
    let plan = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let exact = limits(&plan, 2, 2);
    for prefix in [0, 4, usize::MAX] {
        assert!(int4_prefix_generation_requirements(&plan, prefix, exact).is_err());
    }
    for axis in 0..6 {
        let mut invalid = exact;
        match axis {
            0 => invalid.suffix_capacity = usize::MAX,
            1 => invalid.host.allocator_reserve_bytes = u64::MAX,
            2 => invalid.host.allocator_reserve_bytes = 0,
            3 => invalid.host.run.cleanup_reserve_bytes = 0,
            4 => invalid.tokenizer_preparation_bytes = u64::MAX,
            _ => invalid.host.run.max_checkpoints = 0,
        }
        assert!(int4_prefix_generation_requirements(&plan, 2, invalid).is_err(), "axis {axis}");
    }
}

#[test]
fn raw_bytes_tokens_and_logprob_staging_are_retained_after_native_work() {
    let short = plan(vec![5, 6, 7], GenerationOptions::greedy(2, 100, 0));
    let long = plan(vec![5, 6, 7], GenerationOptions::greedy(4, 4096, 0));
    let a = int4_prefix_generation_requirements(&short, 3, limits(&short, 3, 1)).unwrap();
    let b = int4_prefix_generation_requirements(&long, 3, limits(&long, 3, 3)).unwrap();
    assert!(a.output_reservation_bytes >= 100 + 2 * (size_of::<u32>() + size_of::<f32>()) as u64);
    assert!(b.output_reservation_bytes > a.output_reservation_bytes);
    assert!(b.total_bytes().unwrap() >= b.output_reservation_bytes + b.cleanup_reserve_bytes);
    fn send<T: Send + 'static>() {}
    send::<HostedOutput<Int4GenerationRun>>();
}
