//! Exact simultaneous coordinator/team payload and unsupported-mode checks.
use super::*;

fn limits(rows: usize) -> Int4PrefillLimits {
    Int4PrefillLimits { max_batch_rows: rows,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap() }
}

#[test]
fn every_map_and_reducer_admits_one_prompt_workspace_plus_fixed_worker_storage() {
    for task in [SourceMapTask::Ner(Default::default()), SourceMapTask::Keyphrases(Default::default()),
        SourceMapTask::Summarize(Default::default())] {
        let (_, mut config) = tests::fixture(task, 32);
        let native = Int4MemoryRequirement::for_context(config.native.context_tokens, 32).unwrap();
        let base = native.rope_bytes + native.scratch_payload_bound + config.native.allocator_reserve_bytes;
        let original_identity = config.identity.clone();
        for rows in [1, 4, 64] {
            let prefill = limits(rows);
            for chunks in [1, 16, 256] {
                config.mapping.chunks.max_chunks = chunks;
                assert_eq!(document_scratch_bytes(&config, native, Some(prefill)).unwrap(),
                    base + prefill.max_extra_scratch_bytes);
                for threads in [2, 3, 64] {
                    let workers = int4_chat_prefill_team_workspace_bytes(threads, 32, rows).unwrap();
                    assert_eq!(team::scheduled_team_requirements(&config, 32, threads, Some(prefill)).unwrap(), workers);
                    assert_eq!(config.identity, original_identity);
                }
            }
        }
    }
}

#[test]
fn invalid_prompt_capacity_cohort_mixtures_and_total_overflow_refuse_before_admission() {
    let (_, mut config) = tests::fixture(SourceMapTask::Ner(Default::default()), 32);
    let native = Int4MemoryRequirement::for_context(config.native.context_tokens, 32).unwrap();
    for prefill in [Int4PrefillLimits { max_batch_rows: 0, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_batch_rows: 65, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_extra_scratch_bytes: limits(4).max_extra_scratch_bytes - 1, ..limits(4) }] {
        assert!(document_scratch_bytes(&config, native, Some(prefill)).is_err());
        assert!(team::scheduled_team_requirements(&config, 32, 2, Some(prefill)).is_err());
    }
    for count in [0, 2, 64] {
        config.mapping.reduction.map_batch_chunks = count;
        assert!(document_scratch_bytes(&config, native, Some(limits(4))).is_err());
        assert!(team::scheduled_team_requirements(&config, 32, 2, Some(limits(4))).is_err());
    }
    config.mapping.reduction.map_batch_chunks = 1;
    let prefill = limits(4);
    let workers = int4_chat_prefill_team_workspace_bytes(2, 32, 4).unwrap();
    config.native.allocator_reserve_bytes = u64::MAX - native.rope_bytes
        - native.scratch_payload_bound - prefill.max_extra_scratch_bytes;
    assert_eq!(document_scratch_bytes(&config, native, Some(prefill)).unwrap(), u64::MAX);
    assert!(workers > 0);
    assert!(team::scheduled_team_requirements(&config, 32, 2, Some(prefill)).is_err());
    config.native.allocator_reserve_bytes += 1;
    assert!(document_scratch_bytes(&config, native, Some(prefill)).is_err());
}

#[test]
fn public_prefill_routes_keep_sendable_guarded_results() {
    fn send<T: Send + 'static>() {}
    send::<DocumentAdmission>();
    send::<HostedInt4TeamResult<crate::tasks::source_planning::grouped_int4::long::question::Int4QuestionRun>>();
    let _map = NlpEngine::map_int4_source_layer_major;
    let _map_team = NlpEngine::map_int4_source_layer_major_with_threads;
    let _summary = NlpEngine::summarize_int4_source_layer_major;
    let _summary_team = NlpEngine::summarize_int4_source_layer_major_with_threads;
    let _keyphrases = NlpEngine::reduce_int4_keyphrases_document_layer_major;
    let _keyphrases_team = NlpEngine::reduce_int4_keyphrases_document_layer_major_with_threads;
    let _question = NlpEngine::answer_int4_document_layer_major;
    let _question_team = NlpEngine::answer_int4_document_layer_major_with_threads;
}
