//! Fixed-team admission and physically drained ownership; no model parity claim.
use super::*;
use std::time::Duration;

fn config(width: usize) -> RedactConfig<Int4LongRedactionConfig> {
    let mut config = super::super::tests::config(width);
    config.detector.mapping.reduction.map_batch_chunks = 1;
    config
}

#[test]
fn one_worker_workspace_is_reused_across_chunks_and_fresh_verification() {
    for width in [32, 127, 128] {
        let mut config = config(width);
        for threads in [2, 3, 4, 64] {
            let expected = int4_task_team_workspace_bytes(threads, width).unwrap();
            assert!(expected > 0);
            for verify in [false, true] {
                config.request.verify = verify;
                for chunks in [1, 3, 256] {
                    config.detector.mapping.chunks.max_chunks = chunks;
                    assert_eq!(team_requirements(&config, width, threads, None).unwrap(), expected);
                }
            }
            // The final edited document has its own charged result envelope;
            // neither a larger output nor a second detector stage grows the team.
            config.detector.max_result_bytes += 1;
            assert_eq!(team_requirements(&config, width, threads, None).unwrap(), expected);
        }
    }
}

#[test]
fn invalid_team_widths_cohort_mixtures_and_combined_scratch_overflow_refuse() {
    let mut config = config(32);
    for threads in [0, 1, 65, usize::MAX] {
        assert!(team_requirements(&config, 32, threads, None).is_err());
    }
    for chunks in [0, 2, 64, usize::MAX] {
        config.detector.mapping.reduction.map_batch_chunks = chunks;
        assert!(matches!(team_requirements(&config, 32, 2, None), Err(HostedError::Limits(
            "INT4 document redaction teams require serial chunk scheduling"))));
    }
    config.detector.mapping.reduction.map_batch_chunks = 1;
    config.native.allocator_reserve_bytes = u64::MAX;
    assert!(team_requirements(&config, 32, 2, None).is_err());
    config.native.allocator_reserve_bytes = 65_536;
    for width in [0, crate::native_engine::quant_algebra::MAX_MODEL_K + 1, usize::MAX] {
        assert!(team_requirements(&config, width, 2, None).is_err());
    }
}

#[test]
fn prompt_cap_prices_fixed_workers_and_coordinator_storage_independently() {
    for width in [32, 127, 128] {
        let mut config = config(width);
        let native = Int4MemoryRequirement::for_context(config.native.context_tokens, width).unwrap();
        let serial = document_scratch_bytes(&config, native, None).unwrap();
        for threads in [2, 3, 4, 64] {
            for rows in [1, 3, 64] {
                let extra = Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
                let prefill = Int4PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: extra };
                let workers = int4_chat_prefill_team_workspace_bytes(threads, width, rows).unwrap();
                for verify in [false, true] {
                    config.request.verify = verify;
                    for chunks in [1, 3, 256] {
                        config.detector.mapping.chunks.max_chunks = chunks;
                        assert_eq!(team_requirements(&config, width, threads, Some(prefill)).unwrap(), workers);
                        assert_eq!(document_scratch_bytes(&config, native, Some(prefill)).unwrap(), serial + extra);
                    }
                }
            }
        }
    }
}

#[test]
fn combined_prefill_team_storage_must_fit_even_when_each_component_fits() {
    let mut config = config(32);
    let native = Int4MemoryRequirement::for_context(config.native.context_tokens, 32).unwrap();
    let extra = Int4PrefillLimits::required_extra_scratch_bytes(4).unwrap();
    for (rows, bytes) in [(0, u64::MAX), (65, u64::MAX), (4, extra - 1)] {
        assert!(team_requirements(&config, 32, 2, Some(Int4PrefillLimits {
            max_batch_rows: rows, max_extra_scratch_bytes: bytes,
        })).is_err());
    }
    let prefill = Int4PrefillLimits { max_batch_rows: 4, max_extra_scratch_bytes: extra };
    config.native.allocator_reserve_bytes = u64::MAX - native.rope_bytes - native.scratch_payload_bound - extra;
    assert_eq!(document_scratch_bytes(&config, native, Some(prefill)).unwrap(), u64::MAX);
    assert!(team_requirements(&config, 32, 2, Some(prefill)).is_err());
}

#[test]
fn complete_edits_and_their_physical_receipt_have_one_sendable_owner() {
    fn send<T: Send + 'static>() {}
    send::<RedactInput<Int4LongRedactionConfig>>();
    send::<HostedInt4TeamResult<Int4LongRedactionRun>>();
    let _entry = NlpEngine::redact_int4_document_with_threads;
    let _prefill = NlpEngine::redact_int4_document_layer_major_with_threads;
}

/// Exercise the real installed runtime and team dispatcher with tiny test
/// weights. The impossible source-plan budget refuses before any forward.
#[test]
#[ignore = "run alone with controller-admitted runtime; synthetic cancellation/ownership, not model parity"]
fn installed_envelope_cancellation_and_post_entry_planning_refusal_fully_drain() {
    use crate::{LeakResponsePolicy, ResourceHostConfig, RuntimePreset,
        native_engine::{decode::DecodeCancellationKind, strict_int4::weights::projection_fixture}};

    let host = NlpEngine::builder().resource_config(ResourceHostConfig {
        runtime_preset: RuntimePreset::CurrentThread, runtime_workers: 1,
        max_blocking_coordinators: 1, scoped_cpu_children_per_coordinator: 2,
        helper_threads: 0, thread_ceiling: 4, memory_ceiling_bytes: 768 << 20,
        leak_response_policy: LeakResponsePolicy::PanicInLabOrCi,
    }).build().unwrap();
    let (weights, _) = projection_fixture(32);
    let lease = host.resources().acquire_lease();
    let loaded = allocate(Pending::reserve(&lease, MemoryClass::Weights, 1 << 20).unwrap(),
        || Ok(weights)).unwrap();
    let model = ResidentInt4 { inner: Arc::new(ResidentModel { loaded, lease }) };
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    let eos = controls.template_controls().entries().iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END).unwrap().id;
    let vocabulary = Arc::new(ExtractionVocabulary::pinned(controls.template_controls()).unwrap());
    let baseline = host.resources().memory_snapshot();
    let make = || {
        let planner = Arc::new(SourceTaskPlanner::pinned(controls.template_controls(), eos).unwrap());
        let mut config = config(32);
        config.ner_identity.tokenizer_digest = planner.tokenizer_digest();
        config.ner_identity.template_digest = *planner.template_digest();
        config.ner_identity = bind_candidate_model(config.ner_identity, model.model_identity()).unwrap();
        config.native.run.max_elapsed = Duration::from_secs(120);
        config.native.run.max_checkpoints = 1_000_000;
        (planner, config)
    };
    let drained = || {
        assert_eq!(host.resources().memory_snapshot(), baseline);
        let closures = host.resources().outstanding_closure_snapshot();
        assert_eq!(closures.active_closures, 0);
        assert_eq!(closures.wrapper_cancelled_closures, 0);
        assert_eq!(Arc::strong_count(&vocabulary), 1);
    };
    let source = "Alice visits Paris. Bob visits Tokyo.";
    let invoke = |planner: Arc<SourceTaskPlanner>, config: RedactConfig<Int4LongRedactionConfig>,
        threads, prefill, cancellation| {
        match prefill {
            None => host.redact_int4_document_with_threads(&model, source.to_owned(), planner,
                Arc::clone(&vocabulary), config, None, PackedInt4Kernel::scalar(), threads, cancellation),
            Some(prefill) => host.redact_int4_document_layer_major_with_threads(&model, source.to_owned(), planner,
                Arc::clone(&vocabulary), config, None, PackedInt4Kernel::scalar(), threads, prefill, cancellation),
        }
    };
    let prefill = Int4PrefillLimits { max_batch_rows: 4,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(4).unwrap() };

    for prompt in [None, Some(prefill)] {
    let (planner, config) = make();
    let error = invoke(Arc::clone(&planner), config, 4, prompt, CancellationToken::default())
        .err().expect("unadmitted team must fail");
    assert!(matches!(error, HostedError::Limits("INT4 team exceeds installed child envelope")));
    assert_eq!(Arc::strong_count(&planner), 1);
    drained();

    let (planner, config) = make();
    let cancelled = CancellationToken::default();
    cancelled.cancel(DecodeCancellationKind::ParentCancelled);
    let error = invoke(Arc::clone(&planner), config, 3, prompt, cancelled)
        .err().expect("pre-cancelled document must fail");
    assert!(matches!(error, HostedError::Stopped { stop, .. }
        if stop.kind == DecodeCancellationKind::ParentCancelled));
    assert_eq!(Arc::strong_count(&planner), 1);
    drained();

    let (planner, mut config) = make();
    config.detector.mapping.reduction.map_batch_chunks = 2;
    let error = invoke(Arc::clone(&planner), config, 3, prompt, CancellationToken::default())
        .err().expect("independent-sequence scheduling cannot share this numerical team");
    assert!(matches!(error, HostedError::Limits(
        "INT4 document redaction teams require serial chunk scheduling")));
    assert_eq!(Arc::strong_count(&planner), 1);
    drained();

    let (planner, mut config) = make();
    // A positive cap passes host geometry admission, but cannot fit the
    // trusted NER scaffold. The owned engine and team must already be live
    // when exact source planning refuses, without using fixture projections.
    config.detector.per_chunk.max_input_tokens = 1;
    document_requirements(&config, source.len(), 32,
        planner.tokenizer_digest(), *planner.template_digest()).unwrap();
    let error = invoke(Arc::clone(&planner), config, 3, prompt, CancellationToken::default())
        .err().expect("impossible complete source plan must fail before forward");
    assert!(matches!(error, HostedError::Int4(Int4HostError::SourceMap(_))));
    assert_eq!(Arc::strong_count(&planner), 1);
    drained();
    }
}
