//! Model-free admission tests; these do not establish model/task quality.
use super::*;
use crate::tokenizer::untrusted::SafeBpeLimits;

fn fixture() -> (Int8SourceSemanticHostLimits, TaskBudget, TaskBudget,
    SourceSemanticLimits, JudgeLimits, SourceSemanticInputFacts) {
    let kv = Int8MemoryRequirement::for_context(256).unwrap().kv_bytes;
    let source = TaskBudget { max_input_tokens: 224, max_output_tokens: 32,
        max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: kv };
    let judge = TaskBudget { max_input_tokens: 240, max_output_tokens: 8,
        max_output_bytes: 16_384, max_grammar_states: 4096, max_kv_bytes: kv };
    let semantic = SourceSemanticLimits { max_statements: 3, max_source_bytes: 32_768,
        max_claim_bytes: 128, max_total_claim_bytes: 1024, max_total_prompt_tokens: 2048,
        max_total_projected_logits: 1_000_000, max_output_bytes: 131_072 };
    let planning = JudgeLimits { max_total_prompt_tokens: 2048, max_total_candidate_tokens: 256,
        max_total_projected_logits: 1_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() };
    let host = Int8SourceSemanticHostLimits {
        native: NativeLimits { context_tokens: 256, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(1), max_checkpoints: 1000,
                cleanup_reserve_bytes: 65_536 } },
        masks: MaskWorkLimits { max_trie_node_visits: 1000, checkpoint_interval_nodes: 16 },
        max_mask_node_visits: 32_000, preparation_reserve_bytes: 256 << 20,
    };
    let input = SourceSemanticInputFacts { source_bytes: 1024, question_bytes: 0, passage_count: 0 };
    (host, source, judge, semantic, planning, input)
}

#[test]
fn neither_stage_can_underprice_the_shared_physical_context() {
    let (host, source, judge, semantic, planning, input) = fixture();
    let quote = host.requirements(source, judge, semantic, planning, input).unwrap();
    assert_eq!(quote.native, Int8MemoryRequirement::for_context(256).unwrap());
    for stage in 0..2 {
        let (mut source, mut judge) = (source, judge);
        if stage == 0 { source.max_kv_bytes -= 1; } else { judge.max_kv_bytes -= 1; }
        assert!(host.requirements(source, judge, semantic, planning, input).is_err());
    }
    let mut larger = host; larger.native.context_tokens += 1;
    assert!(larger.requirements(source, judge, semantic, planning, input).is_err());
}

#[test]
fn retained_review_sources_and_plans_are_not_discounted_by_final_output_cap() {
    let (host, source, judge, mut semantic, planning, input) = fixture();
    semantic.max_statements = 1;
    let one = host.requirements(source, judge, semantic, planning, input).unwrap();
    semantic.max_statements = 4;
    let four = host.requirements(source, judge, semantic, planning, input).unwrap();
    assert_eq!(one.native, four.native);
    assert_eq!(one.output_bytes, four.output_bytes);
    assert_eq!(one.native_workspace_bytes, four.native_workspace_bytes);
    assert!(four.preparation_bytes - one.preparation_bytes >=
        3 * (input.source_bytes as u64 + 4 * judge.max_output_bytes));
    let answer = host.requirements(source, judge, semantic, planning,
        SourceSemanticInputFacts { question_bytes: 128, passage_count: 32, ..input }).unwrap();
    assert_eq!(answer.output_bytes, four.output_bytes);
    assert!(answer.preparation_bytes > four.preparation_bytes);
    let longer = host.requirements(source, judge, semantic, planning,
        SourceSemanticInputFacts { source_bytes: 32_768, ..input }).unwrap();
    assert_eq!(longer.output_bytes, four.output_bytes);
    assert!(longer.preparation_bytes > four.preparation_bytes);
}

#[test]
fn compact_encoding_and_prefill_each_add_one_reused_workspace() {
    let (host, source, judge, semantic, planning, input) = fixture();
    let byte = host.requirements(source, judge, semantic, planning, input).unwrap();
    let encoder = SafeBpeLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 };
    let prefill = Int8PrefillLimits { max_batch_rows: 4,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(4).unwrap() };
    let scheduled = host.requirements_with_schedule(source, judge, semantic, planning, input,
        &UntrustedEncoding::SafeBpeV1(encoder), Some(prefill)).unwrap();
    assert_eq!(scheduled.native, byte.native);
    assert_eq!(scheduled.output_bytes, byte.output_bytes);
    assert_eq!(scheduled.preparation_bytes - byte.preparation_bytes,
        encoder.requirements().unwrap().workspace_bytes);
    assert_eq!(scheduled.native_workspace_bytes - byte.native_workspace_bytes, prefill.validate().unwrap());
    let mut insufficient = prefill; insufficient.max_extra_scratch_bytes -= 1;
    assert!(host.requirements_with_schedule(source, judge, semantic, planning, input,
        &UntrustedEncoding::ByteFallback, Some(insufficient)).is_err());
}

#[test]
fn malformed_input_facts_and_unbounded_controls_fail_before_native_allocation() {
    for axis in 0..19 {
        let (mut host, source, judge, mut semantic, mut planning, mut input) = fixture();
        match axis {
            0 => host.preparation_reserve_bytes = 0,
            1 => host.native.allocator_reserve_bytes = 0,
            2 => host.max_mask_node_visits = 0,
            3 => host.masks.max_trie_node_visits = 0,
            4 => host.masks.checkpoint_interval_nodes = 0,
            5 => semantic.max_statements = 0,
            6 => planning.max_total_prompt_tokens = 0,
            7 => planning.max_total_candidate_tokens = 0,
            8 => planning.max_total_projected_logits = 0,
            9 => planning.max_output_bytes = 0,
            10 => planning.per_head.max_nodes = 0,
            11 => input.source_bytes = 0,
            12 => input.source_bytes = semantic.max_source_bytes + 1,
            13 => input.question_bytes = 1,
            14 => input.passage_count = 1,
            15 => { input.question_bytes = semantic.max_claim_bytes + 1; input.passage_count = 1; },
            16 => { input.question_bytes = 1; input.passage_count = 1025; },
            17 => host.preparation_reserve_bytes = u64::MAX,
            _ => host.native.allocator_reserve_bytes = u64::MAX,
        }
        assert!(host.requirements(source, judge, semantic, planning, input).is_err(), "axis {axis}");
    }
    let (host, source, judge, semantic, mut planning, input) = fixture();
    if usize::BITS >= 64 {
        planning.max_total_candidate_tokens = usize::MAX;
        assert!(host.requirements(source, judge, semantic, planning, input).is_err());
    }
}

#[test]
fn failure_keeps_typed_cancellation_without_printing_private_content() {
    use crate::native_engine::decode::DecodeCancellationKind;
    for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Deadline,
        DecodeCancellationKind::PollQuota, DecodeCancellationKind::CostBudget,
        DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown] {
        let error = Int8SourceSemanticError::Cancelled(cause);
        assert_eq!(error.cancellation(), Some(cause));
        let hosted = HostedError::SourceSemantic(error);
        assert_eq!(hosted.to_string(), format!("{hosted:?}"));
        assert_eq!(hosted.to_string(), "hosted native source semantic review failed");
        assert!(hosted.source().is_some());
    }
}
