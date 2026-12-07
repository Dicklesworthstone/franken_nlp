//! Whole-population admission and owner regressions; no synthetic native success.
use super::*;
use crate::native_engine::decode::DecodeCancellationKind;

fn fixture() -> (Facts, NativeLimits, Vec<usize>) {
    let contexts = vec![32, 64, 48];
    let work = contexts.iter().try_fold(Int8Work::default(), |sum, &n|
        sum.checked_add(Int8Work::for_sequence(0, n, 1000).unwrap())).unwrap();
    let kv = Int8MemoryRequirement::for_cohort(&contexts).unwrap().kv_bytes;
    (Facts { task: TaskBudget { max_input_tokens: 4096, max_output_tokens: 16,
        max_output_bytes: 65_536, max_grammar_states: 4096, max_kv_bytes: kv },
        work, heads: contexts.len(), output_bytes: 65_536 },
        NativeLimits { context_tokens: 64, allocator_reserve_bytes: 1 << 20,
            run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 1000,
                cleanup_reserve_bytes: 65_536 } }, contexts)
}
fn doubled(work: Int8Work) -> Int8Work { work.checked_add(work).unwrap() }

#[test]
fn each_native_work_axis_is_admitted_for_the_whole_document_population() {
    let (facts, native, _) = fixture();
    let total = doubled(facts.work);
    let admitted = population_facts([facts, facts], native, 1 << 20, total, 1 << 20).unwrap();
    assert_eq!(admitted.documents, 2);
    assert_eq!(admitted.heads, 6);
    assert_eq!(admitted.work, total);
    for axis in 0..5 {
        let mut cap = total;
        match axis {
            0 => cap.forward_positions -= 1,
            1 => cap.projected_logits -= 1,
            2 => cap.attention_pairs -= 1,
            3 => cap.projections.dot_products -= 1,
            _ => cap.projections.multiply_accumulates -= 1,
        }
        // Each individual document fits: only complete-population accounting
        // can catch this insufficient nonrenewable invocation allowance.
        validate_work(facts, native, 1 << 20, cap).unwrap();
        assert!(population_facts([facts, facts], native, 1 << 20, cap, 1 << 20).is_err(), "axis {axis}");
    }
}

#[test]
fn the_64_row_limit_counts_all_internal_heads_not_document_count() {
    let (mut facts, native, _) = fixture();
    facts.heads = 32;
    let admitted = population_facts([facts, facts], native, 1 << 20, doubled(facts.work), 1 << 20).unwrap();
    assert_eq!(admitted.documents, 2);
    assert_eq!(admitted.heads, 64);
    let three_work = doubled(facts.work).checked_add(facts.work).unwrap();
    assert!(population_facts([facts, facts, facts], native, 1 << 20, three_work, 1 << 20).is_err());
    assert!(population_facts([], native, 1 << 20, facts.work, 1 << 20).is_err());
    facts.heads = 0;
    assert!(population_facts([facts], native, 1 << 20, facts.work, 1 << 20).is_err());
}

#[test]
fn ragged_contexts_keep_document_and_head_order_and_sum_all_44_slot_owners() {
    let (first, native, first_rows) = fixture();
    let second_rows = [64, 16, 8];
    let mut second = first;
    second.task.max_kv_bytes = Int8MemoryRequirement::for_cohort(&second_rows).unwrap().kv_bytes;
    let mut contexts = Vec::with_capacity(6);
    append_contexts(&mut contexts, first, native, &first_rows, 6).unwrap();
    append_contexts(&mut contexts, second, native, &second_rows, 6).unwrap();
    assert_eq!(contexts, [32, 64, 48, 64, 16, 8]);
    let full = Int8MemoryRequirement::for_cohort(&contexts).unwrap();
    assert_eq!(full.kv_bytes, first.task.max_kv_bytes + second.task.max_kv_bytes);
    assert_eq!(full.rope_bytes, Int8MemoryRequirement::for_context(64).unwrap().rope_bytes);
    assert!(full.kv_bytes > Int8MemoryRequirement::for_context(native.context_tokens).unwrap().kv_bytes);
}

#[test]
fn a_later_document_cannot_borrow_another_documents_spare_kv_or_omit_a_head() {
    let (first, native, rows) = fixture();
    let mut contexts = Vec::with_capacity(6);
    append_contexts(&mut contexts, first, native, &rows, 6).unwrap();
    let mut second = first;
    second.task.max_kv_bytes = Int8MemoryRequirement::for_context(64).unwrap().kv_bytes;
    assert!(append_contexts(&mut contexts, second, native, &rows, 6).is_err());
    assert_eq!(contexts, rows);
    assert!(append_contexts(&mut contexts, first, native, &rows[..2], 6).is_err());
    assert_eq!(contexts, rows);
    assert!(append_contexts(&mut contexts, first, native, &rows, 5).is_err());
    for bad in [0, 65, usize::MAX] {
        let mut changed = rows.clone(); changed[2] = bad;
        assert!(append_contexts(&mut contexts, first, native, &changed, 6).is_err());
    }
    assert_eq!(contexts, rows);
}

#[test]
fn opaque_plan_grant_and_actual_outer_spare_capacity_add_to_transient_ownership() {
    let (facts, native, _) = fixture();
    let population = population_facts([facts, facts], native, 1 << 20,
        doubled(facts.work), 1 << 20).unwrap();
    let mut owner = Vec::<u64>::with_capacity(2048);
    owner.extend([11, 17]);
    let retained = input_bytes::<u64>(1 << 20, owner.capacity(), population).unwrap();
    let compact = input_bytes::<u64>(1 << 20, owner.len(), population).unwrap();
    assert_eq!(retained - compact, ((owner.capacity() - owner.len()) * std::mem::size_of::<u64>()) as u64);
    assert!(retained > (1 << 20) + owner.capacity() as u64 * 8);
    assert!(input_bytes::<u64>(1 << 20, 1, population).is_err());
    assert!(input_bytes::<u64>(u64::MAX, owner.capacity(), population).is_err());
    assert!(input_bytes::<u64>(1 << 20, usize::MAX, population).is_err());
}

#[test]
fn a_tight_outer_output_cap_cannot_discount_live_complete_document_results() {
    let (mut facts, native, _) = fixture();
    facts.output_bytes = 40 * 1024 * 1024;
    facts.task.max_output_bytes = facts.output_bytes;
    let population = population_facts([facts, facts], native, 1 << 20,
        doubled(facts.work), 1 << 20).unwrap();
    // Original per-document caps exceed the native 64-MiB aggregate output
    // ceiling in sum. Retention is still fully priced before final refusal.
    assert_eq!(population.retained_output_bytes, 80 * 1024 * 1024);
    let bytes = input_bytes::<u64>(1 << 20, 2, population).unwrap();
    assert!(bytes > 8 * population.retained_output_bytes + (1 << 20));
    let mut overflow = population; overflow.retained_output_bytes = u64::MAX;
    assert!(input_bytes::<u64>(1 << 20, 2, overflow).is_err());
    let mut invalid = facts; invalid.output_bytes += 1;
    assert!(population_facts([invalid], native, 1 << 20, invalid.work, 1 << 20).is_err());
}

#[test]
fn invalid_complete_caps_and_cursor_arithmetic_refuse_before_dispatch() {
    let (facts, native, _) = fixture();
    for output in [0, 64 * 1024 * 1024 + 1, u64::MAX] {
        assert!(population_facts([facts], native, 1 << 20, facts.work, output).is_err());
    }
    assert!(population_facts([facts], native, 0, facts.work, 1 << 20).is_err());
    let mut bad_native = native; bad_native.allocator_reserve_bytes = 0;
    assert!(population_facts([facts], bad_native, 1 << 20, facts.work, 1 << 20).is_err());
    let mut population = population_facts([facts], native, 1 << 20, facts.work, 1 << 20).unwrap();
    population.work.forward_positions = u64::MAX;
    assert!(input_bytes::<u64>(1 << 20, 1, population).is_err());
}

#[test]
fn persistent_worker_capacity_tracks_total_heads_independently_of_compute_width() {
    let (facts, native, _) = fixture();
    let population = population_facts([facts, facts], native, 1 << 20,
        doubled(facts.work), 1 << 20).unwrap();
    for width in [2, 4, 64] {
        let full = dispatch::int8_prefill_team_workspace_bytes(width, population.heads).unwrap();
        let one_document = dispatch::int8_prefill_team_workspace_bytes(width, facts.heads).unwrap();
        let scalar = dispatch::int8_prefill_team_workspace_bytes(width, 1).unwrap();
        assert!(full > one_document);
        assert!(one_document > scalar);
    }
    for width in [0, 1, 65, usize::MAX] {
        assert!(dispatch::int8_prefill_team_workspace_bytes(width, population.heads).is_err());
    }
}

#[test]
fn every_original_cancellation_cause_survives_document_cohort_checkpointing() {
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }
    use DecodeCancellationKind::*;
    for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
        assert!(matches!(checkpoint(&mut Stop(cause)),
            Err(HostedError::Native(StrictInt8Error::Cancelled(original))) if original == cause));
    }
}

#[test]
fn all_prepared_owners_and_guarded_population_results_cross_the_owned_boundary() {
    fn send<T: Send + 'static>() {}
    send::<DocumentAdmission<PreparedInt8Classification>>();
    send::<DocumentAdmission<PreparedInt8Sentiment>>();
    send::<DocumentAdmission<PreparedInt8Judge>>();
    send::<HostedOutput<Int8ScoredCohort<Vec<Int8ClassificationRun>>>>();
    send::<HostedOutput<Int8ScoredCohort<Vec<Int8SentimentRun>>>>();
    send::<HostedOutput<Int8ScoredCohort<Vec<Int8JudgeRun>>>>();
    send::<HostedInt8TeamResult<Int8ScoredCohort<Vec<Int8ClassificationRun>>>>();
    send::<HostedInt8TeamResult<Int8ScoredCohort<Vec<Int8SentimentRun>>>>();
    send::<HostedInt8TeamResult<Int8ScoredCohort<Vec<Int8JudgeRun>>>>();
    let _classify = NlpEngine::execute_int8_classify_document_cohort;
    let _sentiment = NlpEngine::execute_int8_sentiment_document_cohort;
    let _judge = NlpEngine::execute_int8_judge_document_cohort;
    let _classify_team = NlpEngine::execute_int8_classify_document_cohort_with_threads;
    let _sentiment_team = NlpEngine::execute_int8_sentiment_document_cohort_with_threads;
    let _judge_team = NlpEngine::execute_int8_judge_document_cohort_with_threads;
}
