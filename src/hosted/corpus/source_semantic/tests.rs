//! Model-free population admission regressions; native parity and quality
//! remain separate model-present gates.
use super::*;
use crate::{
    batch::{BatchWork, extract::ExtractionMaskBudget},
    grammar::mask::MaskWorkLimits,
    native_engine::portable_int8::ProjectionWork,
    tasks::{judge::FaithfulnessPolicy, source_planning::quantized::semantic::SourceSemanticLimits},
    tokenizer::untrusted::SafeBpeLimits,
};

struct Fixture {
    source: TaskBudget,
    options: Int8SourceSemanticOptions,
    judge: JudgeLimits,
    input: SourceSemanticInputFacts,
    encoding: UntrustedEncoding,
    encoding_work: Option<SafeBpeWorkLimits>,
    work: Int8SemanticSourceBatchLimits,
    limits: CorpusLimits,
}
fn work() -> Int8Work {
    Int8Work { forward_positions: 100_000, projected_logits: 1_000_000_000,
        attention_pairs: 10_000_000_000, projections: ProjectionWork {
            dot_products: 100_000_000_000, multiply_accumulates: 100_000_000_000_000 } }
}
fn fixture() -> Fixture {
    let kv = Int8MemoryRequirement::for_context(256).unwrap().kv_bytes;
    let source = TaskBudget { max_input_tokens: 224, max_output_tokens: 32,
        max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: kv };
    let judge_budget = TaskBudget { max_input_tokens: 240, max_output_tokens: 8,
        max_output_bytes: 16_384, max_grammar_states: 4096, max_kv_bytes: kv };
    let options = Int8SourceSemanticOptions { schema_version: 1, experimental_opt_in: true,
        judge_policy: FaithfulnessPolicy { minimum_candidate_weight_ppm: 0, minimum_margin_milli: 0,
            evidence_window_bytes: 4096, max_evidence_windows: 8, max_evidence_spans: 8 },
        judge_budget, limits: SourceSemanticLimits { max_statements: 3, max_source_bytes: 32_768,
            max_claim_bytes: 128, max_total_claim_bytes: 1024, max_total_prompt_tokens: 2048,
            max_total_projected_logits: 1_000_000, max_output_bytes: 131_072 },
        max_model_work: work() };
    let run = work().checked_add(work()).unwrap();
    Fixture { source, options,
        judge: JudgeLimits { max_total_prompt_tokens: 2048, max_total_candidate_tokens: 256,
            max_total_projected_logits: 1_000_000, max_output_bytes: 16_384, ..JudgeLimits::default() },
        input: SourceSemanticInputFacts { source_bytes: 1024, question_bytes: 0, passage_count: 0 },
        encoding: UntrustedEncoding::ByteFallback, encoding_work: None,
        work: Int8SemanticSourceBatchLimits { max_model_work: run,
            masks: ExtractionMaskBudget {
                per_mask: MaskWorkLimits { max_trie_node_visits: 1000, checkpoint_interval_nodes: 16 },
                max_visits_per_item: 32_000, max_visits_per_run: 128_000 } },
        limits: CorpusLimits {
            native: NativeLimits { context_tokens: 256, allocator_reserve_bytes: 1 << 20,
                run: RunLimits { max_elapsed: Duration::from_secs(120), max_checkpoints: 1_000_000,
                    cleanup_reserve_bytes: 65_536 } },
            transport: BatchLimits { max_line_bytes: 4096, max_document_bytes: 1024,
                max_output_line_bytes: 135_168, max_output_bytes: 8 << 20,
                max_work: BatchWork { forward_positions: run.forward_positions,
                    projected_logits: run.projected_logits }, ..BatchLimits::default() },
            preparation_reserve_bytes: 512 << 20, io_reserve_bytes: 65_536,
        },
    }
}
impl Fixture {
    fn quote(&self, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
        -> Result<Int8SourceSemanticCorpusRequirements, HostedError> {
        int8_source_semantic_corpus_requirements(self.source, &self.options, self.judge,
            self.input, &self.encoding, self.encoding_work, self.work, self.limits, prefill, threads)
    }
}
fn prefill(rows: usize) -> Int8PrefillLimits {
    Int8PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn complete_source_review_and_transport_have_separate_live_owners() {
    let f = fixture();
    let single = semantic_host(f.limits, f.work).requirements(f.source, f.options.judge_budget,
        f.options.limits, f.judge, f.input).unwrap();
    let quote = f.quote(None, None).unwrap();
    assert_eq!(quote.native, single.native);
    assert_eq!(quote.native_workspace_bytes, single.native_workspace_bytes);
    assert_eq!(quote.preparation_bytes, single.preparation_bytes);
    assert_eq!(quote.input_bytes, single.preparation_bytes + f.limits.reservation_bytes().unwrap()
        - f.limits.preparation_reserve_bytes);
    assert_eq!(quote.output_bytes, single.output_bytes);
    assert_eq!(quote.total_bytes().unwrap(), quote.native.kv_bytes + quote.native_workspace_bytes
        + quote.input_bytes + quote.output_bytes);
}

#[test]
fn question_and_every_passage_layout_add_to_complete_source_storage() {
    let mut f = fixture(); let summary = f.quote(None, None).unwrap();
    f.input.question_bytes = 128; f.input.passage_count = 32;
    let answer = f.quote(None, None).unwrap();
    assert_eq!(answer.native, summary.native);
    assert_eq!(answer.output_bytes, summary.output_bytes);
    assert_eq!(answer.preparation_bytes - summary.preparation_bytes, 128 * 8 + 32 * 2048);
    f.input.source_bytes *= 2; f.limits.transport.max_document_bytes *= 2;
    let longer = f.quote(None, None).unwrap();
    assert_eq!(longer.preparation_bytes - answer.preparation_bytes,
        (f.options.limits.max_statements as u64 + 4) * 1024);
}

#[test]
fn larger_populations_spend_more_work_without_replicating_model_or_review_storage() {
    let mut f = fixture(); let before = f.quote(None, None).unwrap();
    f.work.max_model_work = f.work.max_model_work.checked_add(f.work.max_model_work).unwrap();
    f.work.masks.max_visits_per_run *= 2;
    f.limits.transport.max_requests *= 2;
    f.limits.transport.max_input_bytes *= 2;
    assert_eq!(f.quote(None, None).unwrap(), before);
}

#[test]
fn compact_invocation_ledger_and_prompt_workers_never_discount_each_other() {
    let mut f = fixture(); let byte = f.quote(None, None).unwrap();
    let call = SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 4096,
        max_pair_checks: 1_000_000, max_pair_bytes: 4_000_000 };
    f.encoding = UntrustedEncoding::SafeBpeV1(call);
    assert!(f.quote(None, None).is_err());
    f.encoding_work = Some(SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 32_768,
        max_pair_checks: 8_000_000, max_pair_bytes: 32_000_000 });
    let compact = f.quote(None, None).unwrap();
    assert_eq!(compact.input_bytes - byte.input_bytes, call.requirements().unwrap().workspace_bytes + 1024);
    for rows in [1, 3, 64] { for threads in [2, 4, 64] {
        let prompt = prefill(rows); let scheduled = f.quote(Some(prompt), Some(threads)).unwrap();
        assert_eq!(scheduled.native, compact.native);
        assert_eq!(scheduled.input_bytes, compact.input_bytes);
        assert_eq!(scheduled.output_bytes, compact.output_bytes);
        assert_eq!(scheduled.native_workspace_bytes - compact.native_workspace_bytes, prompt.validate().unwrap());
        assert_eq!(scheduled.team_workspace_bytes,
            dispatch::int8_prefill_team_workspace_bytes(threads, rows).unwrap());
        assert_eq!(scheduled.total_bytes().unwrap() - compact.total_bytes().unwrap(),
            prompt.validate().unwrap() + scheduled.team_workspace_bytes);
    } }
}

#[test]
fn malformed_population_geometry_and_unbounded_review_fail_before_io() {
    for axis in 0..17 {
        let mut f = fixture();
        match axis {
            0 => f.input.source_bytes = 0,
            1 => f.input.source_bytes = f.limits.transport.max_document_bytes + 1,
            2 => f.input.question_bytes = 1,
            3 => f.input.passage_count = 1,
            4 => { f.input.question_bytes = 128; f.input.passage_count = 1025; },
            5 => f.options.experimental_opt_in = false,
            6 => f.options.limits.max_output_bytes = f.limits.transport.max_output_line_bytes as u64 + 1,
            7 => f.work.max_model_work.forward_positions = f.options.max_model_work.forward_positions - 1,
            8 => f.work.masks.max_visits_per_run = f.work.masks.max_visits_per_item - 1,
            9 => f.options.judge_budget.max_kv_bytes -= 1,
            10 => f.source.max_kv_bytes -= 1,
            11 => f.judge.per_head.max_projected_logits = 0,
            12 => f.limits.preparation_reserve_bytes = u64::MAX,
            13 => f.limits.io_reserve_bytes = 0,
            14 => f.limits.native.allocator_reserve_bytes = u64::MAX,
            15 => f.options.limits.max_source_bytes = f.input.source_bytes - 1,
            _ => f.encoding_work = Some(SafeBpeWorkLimits { max_input_bytes: 1,
                max_output_tokens: 1, max_pair_checks: 1, max_pair_bytes: 1 }),
        }
        assert!(f.quote(None, None).is_err(), "axis {axis}");
    }
}

#[test]
fn actual_factory_uses_one_complete_aggregate_ceiling_for_qa() {
    let f = fixture();
    let planning = SourcePlanningLimits { max_input_bytes: 1024, max_context_tokens: 256,
        max_passages: 32, ..SourcePlanningLimits::default() };
    let task = Int8SemanticSourceBatchTask::Answer { options: crate::tasks::answer::AnswerOptions::default(),
        budget: f.source };
    let facts = input_ceiling(task, planning, &f.options, f.limits).unwrap();
    assert_eq!(facts, SourceSemanticInputFacts { source_bytes: 1024, question_bytes: 128, passage_count: 32 });
    let mismatch = SourcePlanningLimits { max_input_bytes: 1025, ..planning };
    assert!(input_ceiling(task, mismatch, &f.options, f.limits).is_err());
    let context = SourcePlanningLimits { max_context_tokens: 257, ..planning };
    assert!(input_ceiling(task, context, &f.options, f.limits).is_err());
}
