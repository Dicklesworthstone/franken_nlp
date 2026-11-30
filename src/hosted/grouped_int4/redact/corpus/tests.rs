//! Resident corpus admission/ownership fixtures; no model execution.
use super::*;
use crate::{
    artifact::converter::PINNED_REVISION,
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    native_engine::{generation::grouped_int4::INT4_SOURCE_FORMAT,
        portable_int8::int4::convert::GROUPED_INT4_RECIPE, strict_int4::STRICT_INT4_EXECUTION},
    tasks::{ir::TaskBudget, mapreduce::{ChunkLimits, ExecutionLimits},
        source_planning::{SourcePlanningLimits, grouped_int4::long::Int4SourceMapLimits},
        redact::{actions::RedactionAction, grouped_int4::long::Int4LongRedactionConfig,
            pseudonym::PseudonymKey}},
    validation::grounded_fields::{GroundingBudget, SourceFieldEvidence, VerifiedSourceSpan},
};

fn config(width: usize) -> RedactionCorpusConfig<Int4DocumentRedactionBatchConfig> {
    let d = Sha256Digest::of_bytes(b"int4-redaction-corpus-host-fixture");
    let identity = ExecutionIdentity {
        schema_version: 1, source_revision: PINNED_REVISION.to_owned(), logical_model_digest: d,
        artifact_format: INT4_SOURCE_FORMAT.to_owned(), quant_recipe: format!("{GROUPED_INT4_RECIPE}:group={width}"),
        packing_set_digest: Sha256Digest::of_bytes(&crate::canonjson::canonical_bytes(&(
            INT4_SOURCE_FORMAT, "low-nibble-first-no-padding-f32le-scales-v1", d, width,
        )).unwrap()), tokenizer_digest: d, template_digest: d, task_spec: NER_TASK_VERSION.to_owned(),
        taskir_digest: d, prompt_digest: d, grammar_compiler_version: "none".to_owned(),
        schema_digest: d, numerics_profile: NumericsProfile::StrictQuantized { version: 2 },
        kv_dtype: "bf16".to_owned(), sampler_version: "fixture".to_owned(),
        thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d, backend_semantic_version: STRICT_INT4_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None,
    };
    let per = constrained_int4::planned_work(width, 64, 64).unwrap();
    let mut item = per;
    for _ in 1..6 { item = item.checked_add(per).unwrap(); }
    let mut total = item;
    for _ in 1..4 { total = total.checked_add(item).unwrap(); }
    let mut request = RedactionRequest::default();
    request.actions.default_action = RedactionAction::Mask;
    request.edit_budget.max_output_bytes = 65_536;
    request.rule_budget.max_input_bytes = 65_536;
    RedactionCorpusConfig {
        batch: Int4DocumentRedactionBatchConfig {
            ner_identity: identity,
            detector: Int4LongRedactionConfig {
                ner: Default::default(),
                per_chunk: TaskBudget { max_input_tokens: 64, max_output_tokens: 64, max_output_bytes: 65_536,
                    max_grammar_states: 4096, max_kv_bytes: Int4MemoryRequirement::for_context(128, width).unwrap().kv_bytes },
                planning: SourcePlanningLimits { max_input_bytes: 128, max_context_tokens: 128, ..Default::default() },
                mapping: Int4SourceMapLimits {
                    chunks: ChunkLimits { max_input_bytes: 65_536, max_chunk_bytes: 128,
                        max_chunk_tokens: 64, context_tokens: 128, reserved_tokens: 64,
                        max_chunks: 3, ..Default::default() },
                    reduction: ExecutionLimits { max_value_bytes: 65_536, max_live_value_bytes: 131_072,
                        max_result_bytes: 65_536, ..Default::default() },
                    max_model_work: item, mask_limits: Default::default(), mask_visits_per_chunk: 1000,
                    max_mask_visits: 6000,
                    verification: GroundingBudget { max_fields: 32, max_matches: 128, max_scan_steps: 1_000_000 },
                },
                max_result_bytes: 65_536,
            },
            request, max_model_work: total, max_mask_visits: 24_000,
        },
        edit_reserve_bytes: 1 << 20,
    }
}
fn limits() -> CorpusLimits {
    CorpusLimits {
        native: NativeLimits { context_tokens: 128, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 100_000, cleanup_reserve_bytes: 65_536 } },
        transport: crate::batch::BatchLimits::default(),
        preparation_reserve_bytes: 1 << 20, io_reserve_bytes: 1 << 20,
    }
}
fn fixed(c: &RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>, width: usize) -> FixedItem {
    FixedItem::new(&c.batch, width, Int4MemoryRequirement::for_context(128, width).unwrap().kv_bytes, 131_072)
}
fn request(fixed: &FixedItem) -> Int4RedactionAdmission<'_> {
    Int4RedactionAdmission { identity: &fixed.identity, model_work: fixed.model_work,
        mask_node_visits: fixed.mask_visits, mask_limits: fixed.mask_limits,
        kv_reservation_bytes: fixed.kv_bytes, max_result_bytes: fixed.result_bytes }
}

#[test]
fn multiple_independent_contexts_admit_without_concatenated_attention_or_kv_geometry() {
    for width in [3, 127, 128, 10752] {
        let c = config(width); let f = fixed(&c, width);
        assert!(f.model_work.forward_positions > 128);
        let concatenated = Int4Work::for_sequence(width, 0, f.model_work.forward_positions as usize,
            f.model_work.projected_logits as usize).unwrap();
        assert_ne!(f.model_work.attention_pairs, concatenated.attention_pairs);
        check_admission(&f, &request(&f)).unwrap();
    }
}

#[test]
fn independently_loose_cap_axes_are_not_mistaken_for_an_executable_sequence() {
    let mut c = config(127);
    c.batch.detector.mapping.max_model_work.projected_logits =
        (c.batch.detector.mapping.max_model_work.forward_positions + 10) * NANBEIGE_VOCAB_SIZE as u64;
    let f = fixed(&c, 127);
    assert!(f.model_work.projected_logits / NANBEIGE_VOCAB_SIZE as u64 > f.model_work.forward_positions);
    // All actual execution still has to fit every independent cap.
    check_admission(&f, &request(&f)).unwrap();
}

#[test]
fn exact_task_model_profile_and_full_identity_remain_fixed_for_every_item() {
    let c = config(127); let f = fixed(&c, 127);
    for axis in 0..6 {
        let mut identity = f.identity.clone();
        match axis {
            0 => identity.task_spec = "extract-v1".to_owned(),
            1 => identity.numerics_profile = NumericsProfile::StrictQuantized { version: 1 },
            2 => identity.backend_semantic_version = "other".to_owned(),
            3 => identity.quant_recipe = format!("{GROUPED_INT4_RECIPE}:group=128"),
            4 => identity.logical_model_digest = Sha256Digest::of_bytes(b"foreign"),
            _ => identity.prompt_digest = Sha256Digest::of_bytes(b"foreign-template-contract"),
        }
        let mut req = request(&f); req.identity = &identity;
        let error = check_admission(&f, &req).unwrap_err();
        assert!(error.stop); assert_eq!(error.fault.code, BatchCode::Admission);
    }
    let mut req = request(&f); req.kv_reservation_bytes -= 1;
    assert_eq!(check_admission(&f, &req).unwrap_err().fault.code, BatchCode::Admission);
}

#[test]
fn all_five_item_work_and_mask_authorities_must_equal_the_frozen_configuration() {
    let c = config(127); let f = fixed(&c, 127);
    for axis in 0..8 {
        let mut req = request(&f);
        match axis {
            0 => req.model_work.forward_positions += 1,
            1 => req.model_work.projected_logits += NANBEIGE_VOCAB_SIZE as u64,
            2 => req.model_work.attention_pairs += 1,
            3 => req.model_work.projections.dot_products += 1,
            4 => req.model_work.projections.multiply_accumulates += 1,
            5 => req.mask_node_visits += 1,
            6 => req.mask_limits.max_trie_node_visits += 1,
            _ => req.mask_limits.checkpoint_interval_nodes += 1,
        }
        let error = check_admission(&f, &req).unwrap_err();
        assert!(error.stop); assert_eq!(error.fault.code, BatchCode::InvalidExecution);
    }
}

#[test]
fn whole_vocabulary_row_floor_drops_only_unusable_fractional_logits() {
    let mut c = config(127);
    c.batch.detector.mapping.max_model_work.projected_logits += NANBEIGE_VOCAB_SIZE as u64 - 1;
    let f = fixed(&c, 127);
    assert_eq!(f.model_work.projected_logits % NANBEIGE_VOCAB_SIZE as u64, 0);
    assert_eq!(c.batch.detector.mapping.max_model_work.projected_logits - f.model_work.projected_logits,
        NANBEIGE_VOCAB_SIZE as u64 - 1);
    check_admission(&f, &request(&f)).unwrap();
    let mut fractional = fixed(&c, 127); fractional.model_work.projected_logits += 1;
    assert!(check_admission(&fractional, &request(&fractional)).is_err());
}

#[test]
fn output_frame_refusals_and_mutated_result_caps_do_not_release_a_success_permit() {
    let c = config(127); let f = fixed(&c, 127);
    for bytes in [0, f.output_line_bytes + 1] {
        let mut req = request(&f); req.max_result_bytes = bytes;
        let error = check_admission(&f, &req).unwrap_err();
        assert!(!error.stop); assert_eq!(error.fault.code, BatchCode::OutputLineLimit);
    }
    let mut req = request(&f); req.max_result_bytes -= 1;
    let error = check_admission(&f, &req).unwrap_err();
    assert!(error.stop); assert_eq!(error.fault.code, BatchCode::InvalidExecution);
}

#[test]
fn complete_resident_kv_context_and_nonzero_reserves_are_required_once_for_the_stream() {
    let required = Int4MemoryRequirement::for_context(128, 127).unwrap();
    validate_limits(&config(127), limits(), required.kv_bytes).unwrap();
    for axis in 0..7 {
        let mut c = config(127); let mut l = limits();
        match axis {
            0 => c.edit_reserve_bytes = 0,
            1 => l.native.allocator_reserve_bytes = 0,
            2 => c.batch.detector.per_chunk.max_kv_bytes = required.kv_bytes - 1,
            3 => c.batch.detector.planning.max_context_tokens += 1,
            4 => c.batch.detector.mapping.chunks.context_tokens += 1,
            5 => c.batch.detector.max_result_bytes = 0,
            _ => l.transport.max_output_line_bytes = 65_535,
        }
        assert!(validate_limits(&c, l, required.kv_bytes).is_err(), "axis {axis}");
    }
    assert!(validate_limits(&config(127), limits(), 0).is_err());
}

#[test]
fn stream_buffers_and_one_complete_map_peak_remain_distinct_from_per_item_output() {
    let c = config(127); let l = limits();
    let t = l.transport;
    assert_eq!(l.reservation_bytes().unwrap(), 8 * t.max_line_bytes as u64
        + 4 * t.max_output_line_bytes as u64 + 128 * t.max_epoch_ids as u64
        + t.max_epoch_id_bytes as u64 + l.preparation_reserve_bytes + l.io_reserve_bytes);
    let expected = 4 * (3 * 65_536 + 131_072) + 8 * 64 * 3
        + 32 * std::mem::size_of::<SourceFieldEvidence>() as u64
        + 2 * 128 * std::mem::size_of::<VerifiedSourceSpan>() as u64 + c.edit_reserve_bytes;
    assert_eq!(long::document_workspace_bytes(&c.batch.detector, c.edit_reserve_bytes).unwrap(), expected);
    assert!(long::document_workspace_bytes(&c.batch.detector, 0).is_err());
    let mut oversized = config(127); oversized.batch.detector.per_chunk.max_output_bytes = u64::MAX;
    assert!(long::document_workspace_bytes(&oversized.batch.detector, oversized.edit_reserve_bytes).is_err());
    let mut l = limits(); l.preparation_reserve_bytes = u64::MAX;
    assert!(l.reservation_bytes().is_err());
}

#[test]
fn one_full256_scope_prices_retained_namespace_capacity_and_rejects_the_wrong_commitment() {
    let mut c = config(127); c.batch.request.actions.default_action = RedactionAction::Pseudonymize;
    let mut namespace = String::with_capacity(4096); namespace.push_str("corpus-scope");
    let secret = RedactionPseudonyms { key: Arc::new(PseudonymKey::from_bytes(&[7; 32], "key-id").unwrap()), namespace };
    assert_eq!(secret_bytes(Some(&secret)).unwrap(), secret.namespace.capacity() as u64 + 2048);
    c.batch.request.actions.expected_key_commitment = Some(secret.key.commitment());
    let context = pseudonym_context(Some(&secret), &c.batch.request).unwrap().unwrap();
    assert_eq!(context.identity().key_commitment, secret.key.commitment());
    c.batch.request.actions.expected_key_commitment = Some("wrong-key-commitment".to_owned());
    assert!(pseudonym_context(Some(&secret), &c.batch.request).is_err());
    assert!(pseudonym_context(None, &c.batch.request).is_err());
    assert_eq!(secret_bytes(None).unwrap(), 0);
    let empty = RedactionPseudonyms { key: secret.key.clone(), namespace: String::new() };
    assert!(secret_bytes(Some(&empty)).is_err());
}

#[test]
fn owned_stream_capture_keeps_reader_writer_key_and_configuration_in_one_send_package() {
    fn send<T: Send + 'static>() {}
    send::<CorpusInput<std::io::Cursor<Vec<u8>>, Vec<u8>>>();
    send::<DeferredRedactionStream<std::io::Cursor<Vec<u8>>, Vec<u8>>>();
    send::<Preparation>();
    send::<RedactionPseudonyms>();
    send::<RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>>();
    let _host = NlpEngine::batch_int4_redact_documents::<std::io::Cursor<Vec<u8>>, Vec<u8>>;
    let _team = NlpEngine::batch_int4_redact_documents_with_threads::<std::io::Cursor<Vec<u8>>, Vec<u8>>;
    let _cohorts = NlpEngine::batch_int4_redact_documents_cohorts::<std::io::Cursor<Vec<u8>>, Vec<u8>>;
}

#[test]
fn chunk_schedule_admits_the_whole_window_without_expanding_any_single_row_or_work_allowance() {
    for group in [3, 127, 128, 10752] {
        for chunks in [1, 2, 3] {
            let mut c = config(group); c.batch.detector.mapping.reduction.map_batch_chunks = chunks;
            let row = c.batch.detector.per_chunk;
            let serial = corpus_requirements(&c, limits(), group, None, false).unwrap();
            let grouped = corpus_requirements(&c, limits(), group, None, true).unwrap();
            assert!(serial.cohort.is_none());
            assert_eq!(grouped.native, Int4MemoryRequirement::for_cohort(&vec![128; chunks], group).unwrap());
            assert_eq!(grouped.cohort.unwrap().native, grouped.native);
            assert_eq!(c.batch.detector.per_chunk, row);
            assert_eq!(serial.native.kv_bytes, row.max_kv_bytes);
            let serial_item = FixedItem::new(&c.batch, group, serial.native.kv_bytes, 131_072);
            let grouped_item = FixedItem::new(&c.batch, group, grouped.native.kv_bytes, 131_072);
            assert_eq!(grouped_item.model_work, serial_item.model_work);
            assert_eq!(grouped_item.mask_visits, serial_item.mask_visits);
            assert_eq!(grouped_item.result_bytes, serial_item.result_bytes);
            check_admission(&grouped_item, &request(&grouped_item)).unwrap();
            if chunks > 1 {
                assert!(grouped.native.kv_bytes > row.max_kv_bytes);
                let mut undercharged = request(&grouped_item);
                undercharged.kv_reservation_bytes = row.max_kv_bytes;
                assert_eq!(check_admission(&grouped_item, &undercharged).unwrap_err().fault.code,
                    BatchCode::Admission);
            }
        }
    }
}

#[test]
fn original_and_fresh_verification_maps_reuse_one_admitted_peak_and_keep_semantic_output_caps() {
    let mut c = config(127); c.batch.detector.mapping.reduction.map_batch_chunks = 3;
    c.batch.request.verify = false;
    let original = corpus_requirements(&c, limits(), 127, None, true).unwrap();
    c.batch.request.verify = true;
    let verified = corpus_requirements(&c, limits(), 127, None, true).unwrap();
    let serial = corpus_requirements(&c, limits(), 127, None, false).unwrap();
    assert_eq!(original.native, verified.native);
    assert_eq!(original.workspace_bytes, verified.workspace_bytes);
    assert_eq!(original.input_bytes, verified.input_bytes);
    assert_eq!(original.cohort, verified.cohort);
    let quote = verified.cohort.unwrap();
    assert_eq!(verified.input_bytes - serial.input_bytes, quote.workspace_bytes
        + 4 * crate::tasks::redact::grouped_int4::long::INT4_LONG_REDACTION_COHORT_ENVELOPE_BYTES);
    let fixed = FixedItem::new(&c.batch, 127, verified.native.kv_bytes, 131_072);
    assert_eq!(fixed.result_bytes, c.batch.detector.max_result_bytes);
    let mut expanded_output = request(&fixed);
    expanded_output.max_result_bytes += crate::tasks::redact::grouped_int4::long::INT4_LONG_REDACTION_COHORT_ENVELOPE_BYTES;
    assert_eq!(check_admission(&fixed, &expanded_output).unwrap_err().fault.code,
        BatchCode::InvalidExecution);
}

#[test]
fn impossible_cohort_windows_contexts_and_reservations_fail_without_clamping() {
    for chunks in [0, 4, 65, usize::MAX] {
        let mut c = config(127); c.batch.detector.mapping.reduction.map_batch_chunks = chunks;
        assert!(corpus_requirements(&c, limits(), 127, None, true).is_err(), "chunks {chunks}");
    }
    for axis in 0..9 {
        let mut c = config(127); c.batch.detector.mapping.reduction.map_batch_chunks = 3;
        let mut l = limits();
        match axis {
            0 => c.batch.detector.per_chunk.max_kv_bytes -= 1,
            1 => l.native.context_tokens -= 1,
            2 => c.batch.detector.planning.max_context_tokens += 1,
            3 => c.batch.detector.mapping.chunks.context_tokens += 1,
            4 => c.edit_reserve_bytes = 0,
            5 => l.native.allocator_reserve_bytes = 0,
            6 => l.transport.max_output_line_bytes = 65_535,
            7 => l.preparation_reserve_bytes = u64::MAX,
            _ => c.batch.detector.per_chunk.max_output_bytes = u64::MAX,
        }
        assert!(corpus_requirements(&c, l, 127, None, true).is_err(), "axis {axis}");
    }
}


#[test]
fn one_population_team_workspace_is_independent_of_chunks_and_verification_stages() {
    for group in [3, 127, 128, 10752] {
        let mut c = config(group);
        c.batch.detector.mapping.reduction.map_batch_chunks = 1;
        let initial = corpus_requirements(&c, limits(), group, None, false).unwrap();
        let fixed = fixed(&c, group);
        for chunks in [1, 3, 256] {
            c.batch.detector.mapping.chunks.max_chunks = chunks;
            for verify in [false, true] {
                c.batch.request.verify = verify;
                let quote = corpus_requirements(&c, limits(), group, None, false).unwrap();
                assert_eq!(quote.native, initial.native);
                assert_eq!(quote.workspace_bytes, initial.workspace_bytes);
                assert!(quote.cohort.is_none());
                let item = FixedItem::new(&c.batch, group, quote.native.kv_bytes, 131_072);
                assert_eq!(item.identity, fixed.identity);
                assert_eq!(item.model_work, fixed.model_work);
                assert_eq!(item.mask_visits, fixed.mask_visits);
                assert_eq!(item.result_bytes, fixed.result_bytes);
                check_admission(&item, &request(&item)).unwrap();
                assert_eq!(check_team_workspace(None, group, None, quote.input_bytes,
                    quote.native.kv_bytes, quote.workspace_bytes).unwrap(), 0);
                for threads in [2, 3, 4, 64] {
                    check_team_schedule(Some(threads), false,
                        c.batch.detector.mapping.reduction.map_batch_chunks, None).unwrap();
                    let expected = int4_task_team_workspace_bytes(threads, group).unwrap();
                    assert_eq!(check_team_workspace(Some(threads), group, None, quote.input_bytes,
                        quote.native.kv_bytes, quote.workspace_bytes).unwrap(), expected);
                    // The dispatcher owns exactly this additional reservation.
                    // Full stream buffers, original/edited maps and per-item
                    // output retain their independent existing owners.
                    assert_eq!(sum(&[quote.input_bytes, quote.native.kv_bytes, quote.workspace_bytes, expected]).unwrap()
                        - sum(&[quote.input_bytes, quote.native.kv_bytes, quote.workspace_bytes]).unwrap(), expected);
                }
            }
        }
    }
}

#[test]
fn team_selection_refuses_every_cohort_mix_without_reinterpreting_legacy_schedules() {
    check_team_schedule(None, false, 8, None).unwrap();
    check_team_schedule(None, true, 3, None).unwrap();
    for threads in [2, 3, 4, 64] {
        check_team_schedule(Some(threads), false, 1, None).unwrap();
        for chunks in [0, 2, 3, 8, 64, usize::MAX] {
            assert!(check_team_schedule(Some(threads), false, chunks, None).is_err());
        }
        for chunks in [1, 3] {
            assert!(check_team_schedule(Some(threads), true, chunks, None).is_err(),
                "an explicit cohort, including width one, cannot silently become a row team");
        }
    }
}

#[test]
fn complete_team_reservation_checks_exact_total_overflow_and_invalid_geometry() {
    let extra = int4_task_team_workspace_bytes(4, 128).unwrap();
    let input = u64::MAX - extra - 3 - 5;
    assert_eq!(check_team_workspace(Some(4), 128, None, input, 3, 5).unwrap(), extra);
    assert!(check_team_workspace(Some(4), 128, None, input + 1, 3, 5).is_err());
    assert_eq!(check_team_workspace(None, 128, None, u64::MAX, 0, 0).unwrap(), 0);
    assert!(check_team_workspace(None, 128, None, u64::MAX, 1, 0).is_err());
    for threads in [0, 1, 65, usize::MAX] {
        assert!(check_team_workspace(Some(threads), 128, None, 1, 1, 1).is_err());
    }
    assert!(check_team_workspace(Some(2), 0, None, 1, 1, 1).is_err());
    for (input, kv, scratch) in [(u64::MAX, 1, 1), (1, u64::MAX, 1), (1, 1, u64::MAX)] {
        assert!(check_team_workspace(Some(2), 128, None, input, kv, scratch).is_err());
    }
}

#[test]
fn complete_corpus_prompt_and_worker_buffers_are_separate_single_invocation_reservations() {
    for group in [3, 127, 128] {
        let mut c = config(group); c.batch.detector.mapping.reduction.map_batch_chunks = 1;
        let baseline = corpus_requirements(&c, limits(), group, None, false).unwrap();
        for rows in [1, 7, 64] {
            let prompt_bytes = Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
            let prefill = Int4PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: prompt_bytes + 1 };
            for verify in [false, true] {
                c.batch.request.verify = verify;
                let scheduled = corpus_requirements(&c, limits(), group, None, false).unwrap()
                    .with_prefill(Some(prefill)).unwrap();
                assert_eq!(scheduled.native, baseline.native);
                assert_eq!(scheduled.input_bytes, baseline.input_bytes);
                assert_eq!(scheduled.workspace_bytes, baseline.workspace_bytes + prompt_bytes);
                for threads in [None, Some(2), Some(4), Some(64)] {
                    check_team_schedule(threads, false, 1, Some(prefill)).unwrap();
                    let workers = check_team_workspace(threads, group, Some(prefill), scheduled.input_bytes,
                        scheduled.native.kv_bytes, scheduled.workspace_bytes).unwrap();
                    let expected = threads.map(|width| int4_chat_prefill_team_workspace_bytes(width, group, rows)
                        .unwrap()).unwrap_or(0);
                    assert_eq!(workers, expected);
                    assert_eq!(sum(&[scheduled.input_bytes, scheduled.native.kv_bytes,
                        scheduled.workspace_bytes, workers]).unwrap(),
                        baseline.input_bytes + baseline.native.kv_bytes + baseline.workspace_bytes + prompt_bytes + expected);
                }
            }
        }
    }
    let _prefill = NlpEngine::batch_int4_redact_documents_layer_major::<std::io::Cursor<Vec<u8>>, Vec<u8>>;
    let _combined = NlpEngine::batch_int4_redact_documents_layer_major_with_threads::<std::io::Cursor<Vec<u8>>, Vec<u8>>;
}

#[test]
fn corpus_prefill_cannot_discount_a_cohort_or_overflow_a_complete_live_reservation() {
    let bytes = Int4PrefillLimits::required_extra_scratch_bytes(7).unwrap();
    let prefill = Int4PrefillLimits { max_batch_rows: 7, max_extra_scratch_bytes: bytes };
    for threads in [None, Some(2)] {
        for (cohorts, chunks) in [(true, 1), (true, 3), (false, 0), (false, 3)] {
            assert!(check_team_schedule(threads, cohorts, chunks, Some(prefill)).is_err());
        }
    }
    let mut c = config(127); c.batch.detector.mapping.reduction.map_batch_chunks = 1;
    assert!(corpus_requirements(&c, limits(), 127, None, true).unwrap().with_prefill(Some(prefill)).is_err());
    for invalid in [Int4PrefillLimits { max_batch_rows: 0, max_extra_scratch_bytes: bytes },
        Int4PrefillLimits { max_batch_rows: 65, max_extra_scratch_bytes: u64::MAX },
        Int4PrefillLimits { max_batch_rows: 7, max_extra_scratch_bytes: bytes - 1 }] {
        assert!(check_team_schedule(None, false, 1, Some(invalid)).is_err());
        assert!(corpus_requirements(&c, limits(), 127, None, false).unwrap().with_prefill(Some(invalid)).is_err());
    }
    assert_eq!(prompt_workspace(u64::MAX - bytes, false, Some(prefill)).unwrap(), u64::MAX);
    assert!(prompt_workspace(u64::MAX - bytes + 1, false, Some(prefill)).is_err());
    let mut overflowing = corpus_requirements(&c, limits(), 127, None, false).unwrap();
    overflowing.input_bytes = u64::MAX - overflowing.native.kv_bytes - overflowing.workspace_bytes;
    assert!(overflowing.with_prefill(Some(prefill)).is_err());
}

#[test]
fn compact_corpora_reserve_one_complete_encoder_workspace_before_stream_io() {
    use crate::tokenizer::{embedded::EmbeddedTokenizer, pinned_controls,
        untrusted::{SafeBpeLimits, SafeBpeWorkLimits, UntrustedEncoding}};
    let tokenizer = EmbeddedTokenizer::pinned().unwrap();
    let controls = pinned_controls::pinned().unwrap();
    let planner = SourceTaskPlanner::pinned(controls.template_controls(), tokenizer.eos_token_id().unwrap()).unwrap();
    let c = config(127);
    let original = corpus_requirements(&c, limits(), 127, None, false).unwrap();
    let byte = corpus_requirements(&c, limits(), 127, None, false).unwrap().with_document_encoding(&planner).unwrap();
    assert_eq!(byte.input_bytes, original.input_bytes);
    let call = SafeBpeLimits { max_input_bytes: 8192, max_output_tokens: 8192,
        max_pair_checks: 1_000_000, max_pair_bytes: 32_000_000 };
    let planner = planner.with_document_encoding(UntrustedEncoding::SafeBpeV1(call)).unwrap();
    assert!(corpus_requirements(&c, limits(), 127, None, false).unwrap().with_document_encoding(&planner).is_err());
    let planner = planner.with_map_document_encoding(UntrustedEncoding::SafeBpeV1(call), SafeBpeWorkLimits {
        max_input_bytes: 1_000_000, max_output_tokens: 1_000_000,
        max_pair_checks: 10_000_000, max_pair_bytes: 1 << 30 }).unwrap();
    let compact = corpus_requirements(&c, limits(), 127, None, false).unwrap().with_document_encoding(&planner).unwrap();
    assert_eq!(compact.input_bytes - original.input_bytes, planner.map_document_encoding_workspace_bytes().unwrap());
    assert_eq!(compact.native, original.native);
    assert_eq!(compact.workspace_bytes, original.workspace_bytes);
    let mut overflow = corpus_requirements(&c, limits(), 127, None, false).unwrap();
    overflow.input_bytes = u64::MAX;
    assert!(overflow.with_document_encoding(&planner).is_err());
}

/// Tiny weights are used only with malformed records and flush controls, so
/// the real transport/dispatcher is exercised without any native forward.
#[test]
#[ignore = "controller-only fresh runtime: transport, cancellation and ownership; not native model parity"]
fn every_population_prompt_schedule_retains_input_and_drains_before_terminal_return() {
    use std::{io::{self, Cursor}, sync::Mutex};
    use crate::{LeakResponsePolicy, ResourceHostConfig, RuntimePreset,
        native_engine::{decode::DecodeCancellationKind, generation::grouped_int4::bind_candidate_model,
            strict_int4::weights::projection_fixture}};
    #[derive(Clone, Copy)]
    enum Delivery { Complete, CancelAtTerminalFlush, PartialTerminal }
    #[derive(Default)]
    struct Observation { bytes: Vec<u8>, terminals: usize, drops: usize, input_at_drop: u64 }
    struct Writer { host: Arc<NlpEngine>, observed: Arc<Mutex<Observation>>,
        threads: usize, rows: usize, delivery: Delivery, stop: CancellationToken, terminal: bool }
    impl Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let event: serde_json::Value = serde_json::from_slice(bytes).unwrap();
            self.terminal = event["event"] == "run_complete";
            assert_eq!(self.host.resources().outstanding_closure_snapshot().active_closures, 1);
            let mut observed = self.observed.lock().unwrap();
            if self.terminal {
                observed.terminals += 1;
                let snapshot = self.host.resources().memory_snapshot();
                let kv = snapshot.by_class.get(&MemoryClass::KvPages).map_or(0, |v| v.committed_bytes);
                if self.threads > 1 {
                    assert_eq!(kv, 0, "post-join terminal publication outlives native state");
                    assert_eq!(snapshot.by_class[&MemoryClass::ActivationScratch].committed_bytes,
                        int4_chat_prefill_team_workspace_bytes(self.threads, 32, self.rows).unwrap());
                } else { assert!(kv > 0, "legacy serial terminal scheduling remains unchanged"); }
                if matches!(self.delivery, Delivery::PartialTerminal) {
                    observed.bytes.extend_from_slice(&bytes[..7]);
                    return Err(io::Error::other("injected redaction terminal partial write"));
                }
            }
            observed.bytes.extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            if self.terminal && matches!(self.delivery, Delivery::CancelAtTerminalFlush) {
                self.stop.cancel(DecodeCancellationKind::Shutdown);
            }
            Ok(())
        }
    }
    impl Drop for Writer {
        fn drop(&mut self) {
            let snapshot = self.host.resources().memory_snapshot();
            let mut observed = self.observed.lock().unwrap();
            observed.input_at_drop = snapshot.by_class.get(&MemoryClass::JobBuffers)
                .map_or(0, |v| v.committed_bytes + v.reserved_bytes);
            observed.drops += 1;
        }
    }
    assert!(crate::installed_process_resources().is_none());
    let host = Arc::new(NlpEngine::builder().resource_config(ResourceHostConfig {
        runtime_preset: RuntimePreset::CurrentThread, runtime_workers: 1,
        max_blocking_coordinators: 1, scoped_cpu_children_per_coordinator: 2,
        helper_threads: 0, thread_ceiling: 4, memory_ceiling_bytes: 1024 << 20,
        leak_response_policy: LeakResponsePolicy::PanicInLabOrCi,
    }).build().unwrap());
    let lease = host.resources().acquire_lease();
    let loaded = allocate(Pending::reserve(&lease, MemoryClass::Weights, 1 << 20).unwrap(),
        || Ok(projection_fixture(32).0)).unwrap();
    let model = ResidentInt4 { inner: Arc::new(ResidentModel { loaded, lease }) };
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    let eos = controls.template_controls().entries().iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END).unwrap().id;
    let planner = Arc::new(SourceTaskPlanner::pinned(controls.template_controls(), eos).unwrap());
    let vocabulary = Arc::new(ExtractionVocabulary::pinned(controls.template_controls()).unwrap());
    let baseline = host.resources().memory_snapshot();
    let prefill = Int4PrefillLimits { max_batch_rows: 7,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(7).unwrap() };
    let mut expected = None;
    for (threads, prompt) in [(1, None), (3, None), (1, Some(prefill)), (3, Some(prefill))] {
        for delivery in [Delivery::Complete, Delivery::CancelAtTerminalFlush, Delivery::PartialTerminal] {
            let mut config = config(32);
            config.batch.detector.mapping.reduction.map_batch_chunks = 1;
            config.batch.ner_identity.tokenizer_digest = planner.tokenizer_digest();
            config.batch.ner_identity.template_digest = *planner.template_digest();
            config.batch.ner_identity = bind_candidate_model(config.batch.ner_identity, model.model_identity()).unwrap();
            let mut limits = limits(); limits.native.run.max_elapsed = Duration::from_secs(120);
            let charge = corpus_requirements(&config, limits, 32, None, false).unwrap().input_bytes;
            let observed = Arc::new(Mutex::new(Observation::default()));
            let stop = CancellationToken::default();
            let writer = Writer { host: Arc::clone(&host), observed: Arc::clone(&observed), threads,
                rows: prompt.map_or(1, |p| p.max_batch_rows), delivery, stop: stop.clone(), terminal: false };
            let input = Cursor::new(b"invalid-json\n{\"flush\":true}\n".to_vec());
            let result = match (threads, prompt) {
                (1, None) => host.batch_int4_redact_documents(&model, Arc::clone(&planner), Arc::clone(&vocabulary),
                    config, None, limits, PackedInt4Kernel::scalar(), input, writer, stop),
                (1, Some(prefill)) => host.batch_int4_redact_documents_layer_major(&model, Arc::clone(&planner),
                    Arc::clone(&vocabulary), config, None, limits, PackedInt4Kernel::scalar(), prefill, input, writer, stop),
                (_, None) => host.batch_int4_redact_documents_with_threads(&model, Arc::clone(&planner),
                    Arc::clone(&vocabulary), config, None, limits, PackedInt4Kernel::scalar(), threads, input, writer, stop),
                (_, Some(prefill)) => host.batch_int4_redact_documents_layer_major_with_threads(&model, Arc::clone(&planner),
                    Arc::clone(&vocabulary), config, None, limits, PackedInt4Kernel::scalar(), threads, prefill, input, writer, stop),
            };
            match delivery {
                Delivery::Complete => {
                    let summary = result.unwrap();
                    assert_eq!(summary.failed, 1); assert_eq!(summary.succeeded, 0); assert_eq!(summary.flushes, 2);
                    assert_eq!(summary.reserved_work, crate::batch::BatchWork::default());
                }
                Delivery::CancelAtTerminalFlush => assert!(matches!(result, Err(HostedError::Stopped { stop, .. })
                    if stop.kind == DecodeCancellationKind::Shutdown)),
                Delivery::PartialTerminal => assert!(matches!(result, Err(HostedError::Batch(error))
                    if error.fault.code == BatchCode::OutputIo)),
            }
            let observed = observed.lock().unwrap();
            assert_eq!(observed.terminals, 1); assert_eq!(observed.drops, 1);
            assert!(observed.input_at_drop >= charge);
            if matches!(delivery, Delivery::Complete) {
                if let Some(expected) = &expected { assert_eq!(&observed.bytes, expected); }
                else { expected = Some(observed.bytes.clone()); }
            }
            assert_eq!(host.resources().memory_snapshot(), baseline);
            let closures = host.resources().outstanding_closure_snapshot();
            assert_eq!(closures.active_closures, 0); assert_eq!(closures.wrapper_cancelled_closures, 0);
            assert_eq!(Arc::strong_count(&planner), 1); assert_eq!(Arc::strong_count(&vocabulary), 1);
        }
    }
}
