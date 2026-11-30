//! Full-capacity admission, retained secrets and failure ownership; no model run.
use super::*;
use crate::{
    artifact::converter::PINNED_REVISION,
    execution_identity::{NumericsProfile, ThinkingMode, ToolMode},
    grammar::mask::MaskWorkLimits,
    native_engine::{decode::DecodeCancellationKind, generation::grouped_int4::INT4_SOURCE_FORMAT,
        portable_int8::int4::convert::GROUPED_INT4_RECIPE, strict_int4::STRICT_INT4_EXECUTION},
    tasks::{ir::TaskBudget, ner::NerOptions, source_planning::SourcePlanningLimits,
        redact::{actions::{RedactionAction, VerificationStatus}, pseudonym::{PseudonymKey, PseudonymEncoding}}},
};

fn config(width: usize) -> RedactConfig<Int4RedactionConfig> {
    let digest = Sha256Digest::of_bytes(b"int4-redaction-host-fixture");
    let context = 128;
    let mut request = RedactionRequest::default();
    request.edit_budget.max_output_bytes = 65_536;
    request.rule_budget.max_input_bytes = 65_536;
    RedactConfig {
        ner_identity: ExecutionIdentity {
            schema_version: 1, source_revision: PINNED_REVISION.to_owned(), logical_model_digest: digest,
            artifact_format: INT4_SOURCE_FORMAT.to_owned(), quant_recipe: format!("{GROUPED_INT4_RECIPE}:group={width}"),
            packing_set_digest: Sha256Digest::of_bytes(&crate::canonjson::canonical_bytes(&(
                INT4_SOURCE_FORMAT, "low-nibble-first-no-padding-f32le-scales-v1", digest, width,
            )).unwrap()),
            tokenizer_digest: digest, template_digest: digest, task_spec: NER_TASK_VERSION.to_owned(),
            taskir_digest: digest, prompt_digest: digest, grammar_compiler_version: "none".to_owned(),
            schema_digest: digest, numerics_profile: NumericsProfile::StrictQuantized { version: 2 },
            kv_dtype: "bf16".to_owned(), sampler_version: "fixture".to_owned(),
            thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
            calibration_digest: digest, decision_policy_digest: digest,
            backend_semantic_version: STRICT_INT4_EXECUTION.to_owned(), host_class: None, compiler_identity: None,
        },
        request,
        detector: Int4RedactionConfig {
            ner: NerOptions::default(),
            per_pass: TaskBudget { max_input_tokens: 64, max_output_tokens: 64, max_output_bytes: 65_536,
                max_grammar_states: 4096,
                max_kv_bytes: Int4MemoryRequirement::for_context(context, width).unwrap().kv_bytes },
            planning: SourcePlanningLimits { max_input_bytes: 65_536, max_context_tokens: context, ..Default::default() },
            max_model_work: constrained_int4::planned_work(width, 64, 64).unwrap()
                .checked_add(constrained_int4::planned_work(width, 64, 64).unwrap()).unwrap(),
            mask_limits: MaskWorkLimits::default(), mask_visits_per_pass: 1000,
            max_mask_visits: 2000, max_result_bytes: 65_536,
        },
        native: NativeLimits { context_tokens: context, allocator_reserve_bytes: 65_536,
            run: RunLimits { max_elapsed: Duration::from_secs(30), max_checkpoints: 100_000, cleanup_reserve_bytes: 65_536 } },
        preparation_reserve_bytes: 1 << 20, edit_reserve_bytes: 1 << 20,
    }
}
fn check(c: &RedactConfig<Int4RedactionConfig>, bytes: usize, width: usize)
    -> Result<Int4MemoryRequirement, HostedError> {
    requirements(c, bytes, width, c.ner_identity.tokenizer_digest, c.ner_identity.template_digest)
}

#[test]
fn actual_group_and_entire_resident_kv_are_admitted_for_both_passes() {
    for width in [3, 16, 128, 10752] {
        let mut c = config(width);
        let needed = check(&c, 5, width).unwrap();
        assert_eq!(needed, Int4MemoryRequirement::for_context(c.native.context_tokens, width).unwrap());
        assert!(check(&c, 5, if width == 16 { 32 } else { 16 }).is_err());
        c.detector.per_pass.max_kv_bytes = Int4MemoryRequirement::for_context(64, width).unwrap().kv_bytes;
        assert!(check(&c, 5, width).is_err());
    }
}

#[test]
fn prompt_rows_add_one_exact_workspace_independent_of_verification_pass_count() {
    for width in [32, 127, 128] {
        let mut c = config(width);
        let required = check(&c, 5, width).unwrap();
        let serial = sum(&[required.rope_bytes, required.scratch_payload_bound,
            c.native.allocator_reserve_bytes]).unwrap();
        assert_eq!(scheduled_scratch(&c, required, None).unwrap(), serial);
        for rows in [1, 4, 64] {
            let extra = Int4PrefillLimits::required_extra_scratch_bytes(rows).unwrap();
            // A caller's larger allowance does not become a larger allocation.
            let prefill = Int4PrefillLimits { max_batch_rows: rows, max_extra_scratch_bytes: extra + 1 };
            for verify in [false, true] {
                c.request.verify = verify;
                assert_eq!(scheduled_scratch(&c, required, Some(prefill)).unwrap(), serial + extra);
                for threads in [2, 3, 4, 64] {
                    let worker = int4_chat_prefill_team_workspace_bytes(threads, width, rows).unwrap();
                    assert!(worker > 0);
                    assert_eq!(sum(&[scheduled_scratch(&c, required, Some(prefill)).unwrap(), worker]).unwrap(),
                        serial + extra + worker);
                }
            }
        }
    }
}

#[test]
fn invalid_prompt_geometry_short_reservation_and_scratch_overflow_refuse() {
    let mut c = config(32);
    let required = check(&c, 5, 32).unwrap();
    for rows in [0, 65, usize::MAX] {
        assert!(scheduled_scratch(&c, required, Some(Int4PrefillLimits {
            max_batch_rows: rows, max_extra_scratch_bytes: u64::MAX,
        })).is_err());
    }
    let extra = Int4PrefillLimits::required_extra_scratch_bytes(4).unwrap();
    assert!(scheduled_scratch(&c, required, Some(Int4PrefillLimits {
        max_batch_rows: 4, max_extra_scratch_bytes: extra - 1,
    })).is_err());
    c.native.allocator_reserve_bytes = u64::MAX;
    assert!(scheduled_scratch(&c, required, None).is_err());
    c.native.allocator_reserve_bytes = u64::MAX - required.rope_bytes - required.scratch_payload_bound;
    assert!(scheduled_scratch(&c, required, Some(Int4PrefillLimits {
        max_batch_rows: 4, max_extra_scratch_bytes: extra,
    })).is_err());
    for threads in [0, 1, 65, usize::MAX] {
        assert!(int4_chat_prefill_team_workspace_bytes(threads, 32, 4).is_err());
    }
}

#[test]
fn task_profile_backend_and_pinned_assets_cannot_be_relabelled() {
    for axis in 0..5 {
        let mut c = config(128);
        match axis {
            0 => c.ner_identity.task_spec = "redact-v1".to_owned(),
            1 => c.ner_identity.numerics_profile = NumericsProfile::StrictQuantized { version: 1 },
            2 => c.ner_identity.backend_semantic_version = "other".to_owned(),
            3 => c.ner_identity.kv_dtype = "int8".to_owned(),
            _ => c.ner_identity.packing_set_digest = Sha256Digest::of_bytes(b"other-partition"),
        }
        assert!(matches!(check(&c, 5, 128), Err(HostedError::ModelIdentity)));
    }
    let c = config(128); let other = Sha256Digest::of_bytes(b"other-assets");
    assert!(requirements(&c, 5, 128, other, c.ner_identity.template_digest).is_err());
    assert!(requirements(&c, 5, 128, c.ner_identity.tokenizer_digest, other).is_err());
}

#[test]
fn source_workspace_and_complete_mask_reservations_refuse_before_native_execution() {
    for axis in 0..8 {
        let mut c = config(32);
        match axis {
            0 => c.preparation_reserve_bytes = 0,
            1 => c.edit_reserve_bytes = 0,
            2 => c.native.allocator_reserve_bytes = 0,
            3 => c.request.rule_budget.max_input_bytes = 4,
            4 => c.detector.planning.max_input_bytes = 4,
            5 => c.detector.planning.max_context_tokens += 1,
            6 => c.detector.mask_limits.max_trie_node_visits = 0,
            _ => c.detector.max_mask_visits = 1000,
        }
        assert!(check(&c, 5, 32).is_err(), "axis {axis}");
    }
    let mut c = config(32); c.detector.max_mask_visits = 1000;
    c.request.verify = false; check(&c, 5, 32).unwrap();
    c.request.verify = true; assert!(check(&c, 5, 32).is_err());
    c.detector.mask_visits_per_pass = u64::MAX; c.detector.max_mask_visits = u64::MAX;
    assert!(check(&c, 5, 32).is_err());
}

#[test]
fn retained_source_and_namespace_capacity_are_charged_through_physical_completion() {
    let c = config(32); let mut source = String::with_capacity(10_000); source.push_str("Alice");
    assert_eq!(input_bytes(&source, &c, None).unwrap(), source.capacity() as u64 + c.preparation_reserve_bytes);
    let mut namespace = String::with_capacity(4096); namespace.push_str("job");
    let secret = RedactionPseudonyms { key: Arc::new(PseudonymKey::from_bytes(&[7; 32], "key").unwrap()), namespace };
    assert_eq!(input_bytes(&source, &c, Some(&secret)).unwrap(), source.capacity() as u64
        + c.preparation_reserve_bytes + secret.namespace.capacity() as u64 + 2048);
    let mut overflow = config(32); overflow.preparation_reserve_bytes = u64::MAX;
    assert!(input_bytes(&source, &overflow, Some(&secret)).is_err());
}

#[test]
fn transformed_text_ner_results_and_tokens_have_separate_checked_workspace() {
    let mut c = config(32);
    assert_eq!(temporary_bytes(&c).unwrap(), 4 * c.detector.per_pass.max_output_bytes
        + 8 * u64::from(c.detector.per_pass.max_output_tokens) + c.edit_reserve_bytes);
    c.detector.per_pass.max_output_bytes = u64::MAX;
    assert!(temporary_bytes(&c).is_err());
    let mut c = config(32); c.edit_reserve_bytes = u64::MAX;
    assert!(temporary_bytes(&c).is_err());
}

#[test]
fn full256_pseudonym_scope_requires_the_declared_key_commitment() {
    let mut c = config(32); c.request.actions.default_action = RedactionAction::Pseudonymize;
    assert!(matches!(pseudonym_context(None, &c.request),
        Err(HostedError::Int4(Int4HostError::Redaction(Int4RedactionError::Redaction(RedactError::MissingKey))))));
    let secret = RedactionPseudonyms {
        key: Arc::new(PseudonymKey::from_bytes(&[7; 32], "key").unwrap()), namespace: "job".to_owned(),
    };
    c.request.actions.expected_key_commitment = Some(secret.key.commitment());
    let context = pseudonym_context(Some(&secret), &c.request).unwrap().unwrap();
    assert_eq!(context.identity().encoding, PseudonymEncoding::Full256);
    c.request.actions.expected_key_commitment = Some("wrong".to_owned());
    assert!(matches!(pseudonym_context(Some(&secret), &c.request),
        Err(HostedError::Int4(Int4HostError::Redaction(Int4RedactionError::Redaction(RedactError::KeyMismatch))))));
}

#[test]
fn whole_envelope_limit_remains_separate_from_the_edited_text_bound() {
    let mut c = config(32); c.detector.max_result_bytes = c.request.edit_budget.max_output_bytes as u64 - 1;
    assert!(check(&c, 5, 32).is_err());
    c.detector.max_result_bytes = 64 * 1024 * 1024 + 1;
    assert!(check(&c, 5, 32).is_err());
}

#[test]
fn residual_failure_keeps_only_a_typed_count_outside_the_output_reservation() {
    use crate::{tasks::redact::{pipeline::LeakReport, union::RedactionRegion, PiiKind, Detector},
        validation::grounded_fields::VerifiedSourceSpan};
    let report = LeakReport { schema_version: 1, rules: Default::default(), model_types: Default::default(),
        residuals: vec![RedactionRegion {
            span: VerifiedSourceSpan { byte_start: 0, byte_end: 5, scalar_start: 0, scalar_end: 5 },
            kinds: [PiiKind::Person].into_iter().collect(), detectors: [Detector::NerSourceV1].into_iter().collect(),
        }] };
    assert!(matches!(execution_error(Int4RedactionError::Residual(report)),
        HostedError::Int4(Int4HostError::Redaction(Int4RedactionError::Redaction(
            RedactError::VerificationResidual { count: 1 })))));
}

#[test]
fn typed_cancellation_and_secret_owners_cross_the_completion_boundary() {
    fn send<T: Send + 'static>() {}
    send::<RedactInput>(); send::<RedactionPseudonyms>(); send::<Int4RedactionRun>();
    send::<HostedOutput<Int4RedactionRun>>();
    send::<HostedInt4TeamResult<Int4RedactionRun>>();
    for cause in [DecodeCancellationKind::Deadline, DecodeCancellationKind::ParentCancelled, DecodeCancellationKind::CostBudget] {
        let error = redaction_error(Int4RedactionError::Cancelled(cause));
        let HostedError::Int4(Int4HostError::Redaction(ref inner)) = error else { panic!("wrong stage"); };
        assert_eq!(inner.cancellation(), Some(cause));
        assert_eq!(error.to_string(), format!("{error:?}"));
        assert!(error.source().is_some());
    }
    assert_ne!(VerificationStatus::CleanDeclaredUnion, VerificationStatus::NotRequested);
    let _host = NlpEngine::redact_int4;
    let _prefill = NlpEngine::redact_int4_layer_major;
    let _team = NlpEngine::redact_int4_with_threads;
    let _combined = NlpEngine::redact_int4_layer_major_with_threads;
}

#[test]
fn compact_redaction_requires_cumulative_authority_and_exact_workspace_admission() {
    use crate::tokenizer::{embedded::EmbeddedTokenizer, pinned_controls,
        untrusted::{SafeBpeLimits, SafeBpeWorkLimits, UntrustedEncoding}};
    let make = || SourceTaskPlanner::pinned(pinned_controls::pinned().unwrap().template_controls(),
        EmbeddedTokenizer::pinned().unwrap().eos_token_id().unwrap()).unwrap();
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 8192,
        max_output_tokens: 8192, max_pair_checks: 1 << 20, max_pair_bytes: 1 << 24 });
    let limits = SafeBpeWorkLimits { max_input_bytes: 1 << 20, max_output_tokens: 1 << 20,
        max_pair_checks: 1 << 28, max_pair_bytes: 1 << 32 };
    assert!(check_encoding_preparation(&make(), 0).is_ok());
    let unbounded = make().with_document_encoding(policy.clone()).unwrap();
    assert!(check_encoding_preparation(&unbounded, u64::MAX).is_err());
    let compact = make().with_map_document_encoding(policy, limits).unwrap();
    let needed = compact.map_document_encoding_workspace_bytes().unwrap();
    assert!(needed > 0);
    assert!(check_encoding_preparation(&compact, needed - 1).is_err());
    assert!(check_encoding_preparation(&compact, needed).is_ok());
    compact.source_encoder().encode_with_control("Alice", 8192, 8192, &mut || None).unwrap();
    let spent = compact.map_document_encoding_work().unwrap();
    assert!(check_encoding_preparation(&compact, needed).is_ok());
    assert_eq!(compact.map_document_encoding_work().unwrap(), spent,
        "admission cannot renew original preflight work");
}


/// Synthetic weights only reach admission, cancellation and source planning.
/// No fixture forwards a token or stands in for model redaction quality.
#[test]
#[ignore = "run alone with controller-admitted runtime; synthetic ownership/cancellation, not inference parity"]
fn scheduled_redaction_cancellation_and_post_entry_refusal_physically_drain() {
    use crate::{LeakResponsePolicy, ResourceHostConfig, RuntimePreset,
        native_engine::strict_int4::weights::projection_fixture};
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
    let prefill = Int4PrefillLimits { max_batch_rows: 4,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(4).unwrap() };
    let invoke = |planner: Arc<SourceTaskPlanner>, config: RedactConfig<Int4RedactionConfig>,
        threads: usize, prompt: Option<Int4PrefillLimits>, cancellation| {
        match prompt {
            None => host.redact_int4_with_threads(&model, "Alice visits Paris.".to_owned(), planner,
                Arc::clone(&vocabulary), config, None, PackedInt4Kernel::scalar(), threads, cancellation),
            Some(prefill) => host.redact_int4_layer_major_with_threads(&model, "Alice visits Paris.".to_owned(),
                planner, Arc::clone(&vocabulary), config, None, PackedInt4Kernel::scalar(),
                threads, prefill, cancellation),
        }
    };
    for prompt in [None, Some(prefill)] {
        let (planner, config) = make();
        let error = invoke(Arc::clone(&planner), config, 4, prompt, CancellationToken::default())
            .err().expect("unadmitted team must fail");
        assert!(matches!(error, HostedError::Limits("INT4 team exceeds installed child envelope")));
        assert_eq!(Arc::strong_count(&planner), 1);
        drained();
        for cause in [DecodeCancellationKind::ParentCancelled, DecodeCancellationKind::Deadline,
            DecodeCancellationKind::CostBudget] {
            let (planner, config) = make();
            let cancellation = CancellationToken::default(); cancellation.cancel(cause);
            let error = invoke(Arc::clone(&planner), config, 3, prompt, cancellation)
                .err().expect("pre-cancelled redaction must fail");
            assert!(matches!(error, HostedError::Stopped { stop, .. } if stop.kind == cause));
            assert_eq!(Arc::strong_count(&planner), 1);
            drained();
        }
        let (planner, mut config) = make();
        config.detector.per_pass.max_input_tokens = 1;
        check(&config, "Alice visits Paris.".len(), 32).unwrap();
        let error = invoke(Arc::clone(&planner), config, 3, prompt, CancellationToken::default())
            .err().expect("impossible trusted NER prompt must refuse before forward");
        assert!(matches!(error, HostedError::Int4(Int4HostError::Redaction(_))));
        assert_eq!(Arc::strong_count(&planner), 1);
        drained();
    }
}
