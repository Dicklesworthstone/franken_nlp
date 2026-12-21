//! FrankenOS UCR-18 qualification suite for `franken_nlp`:
//! Bind text generation to a caller-owned shared model store and admission policy.

use std::fs;
use std::sync::Arc;

use franken_nlp::native_engine::decode::DecodeSamplingMode;
use franken_nlp::shared_model_store::{
    AdmissionGrant, ArtifactDigest, BoundGenerationIdentity, BuildAuthorization, DecodeBudget,
    DecoderBinding, DeterministicTextArtifactSpec, DriverAvailability, GrammarBinding,
    InMemoryModelStore, ModelStoreId, OverlapChargingPolicy, PlacementPolicy,
    QUALIFIED_TEXT_DRIVER_PROFILE, ReadOnlyFileModelStore, ReadOnlyMappingPolicy,
    SharedDecodeCancelControl, SharedGenerationRequest, SharedModelStore, SharedStoreError,
    SharedTextGenerationDriver, TokenizerBinding, UNAVAILABLE_EXTERNAL_PROFILE,
    encode_deterministic_text_artifact,
};
use franken_nlp::tokenizer::embedded::EmbeddedTokenizer;

fn build_pinned_fixture(
    grammar_digest: Option<ArtifactDigest>,
) -> (Vec<u8>, ArtifactDigest, TokenizerBinding, Vec<u32>) {
    let tok = EmbeddedTokenizer::pinned().expect("pinned embedded tokenizer");
    let prompt_ids = tok
        .tokenizer()
        .encode_ids("FrankenOS shared store prompt")
        .expect("encode prompt");
    let mut vocab = tok
        .tokenizer()
        .encode_ids("alpha beta gamma delta epsilon zeta eta theta iota kappa")
        .expect("encode vocab");
    vocab.sort_unstable();
    vocab.dedup();
    assert!(vocab.len() >= 8, "vocab must contain at least 8 token ids");

    let tok_binding = TokenizerBinding::pinned_embedded().expect("tokenizer binding");
    let spec = DeterministicTextArtifactSpec {
        model_id: "fnlp-ucr18-qual-model".to_owned(),
        bound_tokenizer_digest: tok_binding.tokenizer_digest,
        bound_grammar_digest: grammar_digest,
        bound_decoder_profile: QUALIFIED_TEXT_DRIVER_PROFILE.to_owned(),
        bound_decoder_version: "1.0.0".to_owned(),
        output_vocab_token_ids: vocab,
        hidden_dim: 16,
        weight_seed: 0x5543_5231_3800_0001,
    };
    let (bytes, digest) = encode_deterministic_text_artifact(&spec).expect("encode fixture");
    (bytes, digest, tok_binding, prompt_ids)
}

#[test]
fn ucr18_tamper_and_admission_withdrawal_fail_closed_with_zero_stale_cache() {
    let (bytes, digest, tok_binding, prompt_ids) = build_pinned_fixture(None);
    let tmp = std::env::temp_dir().join(format!("fnlp-ucr18-tamper-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp);
    let artifact_path = tmp.join("pinned_model.fnlpsh");
    fs::write(&artifact_path, &bytes).expect("write read-only fixture file");

    let store_id = ModelStoreId::new("caller-ro-store-alpha").expect("store id");
    let file_store = ReadOnlyFileModelStore::new(store_id.clone());
    file_store.register_file(digest, artifact_path.clone());

    let driver = SharedTextGenerationDriver::new().expect("init driver");
    let (grant, revoker) = AdmissionGrant::issue(
        "grant-ro-1",
        store_id.clone(),
        digest,
        (bytes.len() as u64) * 2,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        16,
    )
    .expect("issue grant");
    let (build_auth, build_revoker) = BuildAuthorization::issue(
        "build-auth-1",
        "fnlp-ucr18-qual-model",
        digest,
        QUALIFIED_TEXT_DRIVER_PROFILE,
    )
    .expect("issue build auth");

    // 1. Valid read-only load succeeds and tracks resident bytes.
    let mapping = driver
        .map_pinned_artifact(&file_store, digest, &grant)
        .expect("map valid read-only artifact");
    let snap = driver.residency_snapshot();
    assert_eq!(snap.resident_bytes, bytes.len() as u64);
    assert_eq!(snap.charged_bytes, bytes.len() as u64);
    assert_eq!(snap.active_mappings, 1);
    assert_eq!(snap.active_cache_entries, 1);

    // 2. Separate build-authorization requirement: revoking build authorization
    // blocks generation even while admission grant is active!
    build_revoker.revoke();
    let req = SharedGenerationRequest {
        prompt_tokens: prompt_ids.clone(),
        identity: BoundGenerationIdentity {
            tokenizer: tok_binding.clone(),
            grammar: GrammarBinding::Unconstrained,
            decoder: DecoderBinding::qualified_greedy(),
        },
        budget: DecodeBudget {
            max_new_tokens: 6,
            max_output_bytes: 512,
        },
    };
    let mut ctrl = SharedDecodeCancelControl::never();
    let auth_err = driver
        .generate(&mapping, &build_auth, &req, &mut ctrl)
        .expect_err("revoked build authorization must fail closed");
    assert!(matches!(
        auth_err,
        SharedStoreError::BuildAuthorizationDenied { .. }
    ));

    // Re-issue valid build auth, then withdraw admission grant mid-flight!
    let (build_auth_2, _build_revoker_2) = BuildAuthorization::issue(
        "build-auth-2",
        "fnlp-ucr18-qual-model",
        digest,
        QUALIFIED_TEXT_DRIVER_PROFILE,
    )
    .expect("issue fresh build auth");
    revoker.withdraw();
    let withdrawn_gen_err = driver
        .generate(&mapping, &build_auth_2, &req, &mut ctrl)
        .expect_err("withdrawn admission must fail generation");
    assert!(matches!(
        withdrawn_gen_err,
        SharedStoreError::AdmissionWithdrawn { .. }
    ));
    let withdrawn_map_err = driver
        .map_pinned_artifact(&file_store, digest, &grant)
        .err()
        .expect("withdrawn admission must fail mapping");
    assert!(matches!(
        withdrawn_map_err,
        SharedStoreError::AdmissionWithdrawn { .. }
    ));

    // Drop the active handle -> residency and cache entries MUST return to 0!
    drop(mapping);
    let quiesced = driver.residency_snapshot();
    assert_eq!(quiesced.resident_bytes, 0);
    assert_eq!(quiesced.charged_bytes, 0);
    assert_eq!(quiesced.active_mappings, 0);
    assert_eq!(quiesced.active_cache_entries, 0);

    // 3. Tamper 1 byte in the backing file and attempt to map with a fresh active grant:
    // MUST fail with DigestTampered and retain ZERO stale cache entry!
    let mut tampered = bytes.clone();
    let flip_idx = tampered.len() - 1;
    tampered[flip_idx] ^= 0x01;
    fs::write(&artifact_path, &tampered).expect("write tampered artifact");

    let (fresh_grant, _) = AdmissionGrant::issue(
        "grant-ro-fresh",
        store_id,
        digest,
        (bytes.len() as u64) * 2,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        16,
    )
    .expect("fresh grant");
    let tamper_err = driver
        .map_pinned_artifact(&file_store, digest, &fresh_grant)
        .err()
        .expect("tampered artifact must fail digest check");
    assert!(
        matches!(tamper_err, SharedStoreError::DigestTampered { expected, observed } if expected == digest && observed != digest),
        "expected DigestTampered, got {tamper_err:?}"
    );
    let after_tamper = driver.residency_snapshot();
    assert_eq!(after_tamper.resident_bytes, 0);
    assert_eq!(after_tamper.charged_bytes, 0);
    assert_eq!(after_tamper.active_mappings, 0);
    assert_eq!(after_tamper.active_cache_entries, 0);

    // 4. Missing digest fails closed with zero cache/download fallback.
    let missing = ArtifactDigest::of_bytes(b"never-registered-digest");
    let (missing_grant, _) = AdmissionGrant::issue(
        "grant-missing",
        file_store.store_id().clone(),
        missing,
        1024 * 1024,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        16,
    )
    .expect("missing grant");
    let not_found = driver
        .map_pinned_artifact(&file_store, missing, &missing_grant)
        .err()
        .expect("unregistered digest must fail without cache/download fallback");
    assert!(matches!(
        not_found,
        SharedStoreError::ArtifactNotFound { .. }
    ));

    // 5. Unavailable external driver profile remains explicitly unrun.
    assert!(matches!(
        driver.probe_driver(UNAVAILABLE_EXTERNAL_PROFILE, &file_store, digest),
        DriverAvailability::Unavailable { .. }
    ));

    let _ = fs::remove_file(&artifact_path);
    let _ = fs::remove_dir(&tmp);
}

#[test]
fn ucr18_isolated_vs_shared_parity_identity_mismatch_cancel_and_overlap_charging() {
    let schema_src = r#"{"type":"object","properties":{"status":{"type":"string"}},"required":["status"],"additionalProperties":false}"#;
    let grammar_binding =
        GrammarBinding::json_schema("status-json-v1", schema_src).expect("compile JSON schema");
    let (bytes, digest, tok_binding, prompt_ids) =
        build_pinned_fixture(Some(grammar_binding.binding_digest()));
    let artifact_bytes = bytes.len() as u64;

    let store_id = ModelStoreId::new("caller-mem-store-beta").expect("store id");
    let store = Arc::new(InMemoryModelStore::new(store_id.clone()));
    let stored_digest = store.insert_pinned(bytes);
    assert_eq!(stored_digest, digest);

    let (build_auth, _) = BuildAuthorization::issue(
        "build-auth-beta",
        "fnlp-ucr18-qual-model",
        digest,
        QUALIFIED_TEXT_DRIVER_PROFILE,
    )
    .expect("build auth");

    let req = SharedGenerationRequest {
        prompt_tokens: prompt_ids.clone(),
        identity: BoundGenerationIdentity {
            tokenizer: tok_binding.clone(),
            grammar: grammar_binding.clone(),
            decoder: DecoderBinding::qualified_greedy(),
        },
        budget: DecodeBudget {
            max_new_tokens: 10,
            max_output_bytes: 1024,
        },
    };

    // 1. Isolated single-user driver run.
    let isolated_driver = SharedTextGenerationDriver::new().expect("isolated driver");
    let (iso_grant, _) = AdmissionGrant::issue(
        "grant-iso",
        store_id.clone(),
        digest,
        artifact_bytes,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuCoreLocal { core_id: 0 },
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        16,
    )
    .expect("iso grant");
    let iso_map = isolated_driver
        .map_pinned_artifact(store.as_ref(), digest, &iso_grant)
        .expect("iso map");
    let mut iso_ctrl = SharedDecodeCancelControl::never();
    let iso_out = isolated_driver
        .generate(&iso_map, &build_auth, &req, &mut iso_ctrl)
        .expect("isolated generation");
    assert_eq!(iso_out.token_ids.len(), 10);
    drop(iso_map);
    assert_eq!(isolated_driver.residency_snapshot().resident_bytes, 0);

    // 2. Shared multi-user driver with `SharedOncePerPinnedArtifact`:
    // Two overlapping mappings MUST share one physical allocation AND charge once!
    let shared_driver = SharedTextGenerationDriver::new().expect("shared driver");
    let (shared_grant, _) = AdmissionGrant::issue(
        "grant-shared-once",
        store_id.clone(),
        digest,
        artifact_bytes, // Tight budget: fits ONLY if overlapping mappings charge once!
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        16,
    )
    .expect("shared grant");
    let m1 = shared_driver
        .map_pinned_artifact(store.as_ref(), digest, &shared_grant)
        .expect("shared map 1");
    let m2 = shared_driver
        .map_pinned_artifact(store.as_ref(), digest, &shared_grant)
        .expect("shared map 2 must fit under SharedOncePerPinnedArtifact");
    assert_eq!(
        m1.shared_allocation_addr(),
        m2.shared_allocation_addr(),
        "overlapping users must share one immutable read-only allocation"
    );
    let snap_two = shared_driver.residency_snapshot();
    assert_eq!(snap_two.active_mappings, 2);
    assert_eq!(snap_two.resident_bytes, artifact_bytes);
    assert_eq!(snap_two.charged_bytes, artifact_bytes);

    let mut c1 = SharedDecodeCancelControl::never();
    let mut c2 = SharedDecodeCancelControl::never();
    let out1 = shared_driver
        .generate(&m1, &build_auth, &req, &mut c1)
        .expect("shared user 1");
    let out2 = shared_driver
        .generate(&m2, &build_auth, &req, &mut c2)
        .expect("shared user 2");
    assert_eq!(
        out1.token_ids, iso_out.token_ids,
        "shared user 1 must match isolated deterministic token sequence"
    );
    assert_eq!(
        out2.token_ids, iso_out.token_ids,
        "shared user 2 must match isolated deterministic token sequence"
    );
    assert_eq!(out1.text, iso_out.text);

    // 3. Changing tokenizer identity, grammar identity, or decoder identity MUST fail closed!
    let mut bad_tok_req = req.clone();
    bad_tok_req.identity.tokenizer.tokenizer_digest =
        ArtifactDigest::of_bytes(b"different-tokenizer-v99");
    let tok_err = shared_driver
        .generate(&m1, &build_auth, &bad_tok_req, &mut c1)
        .expect_err("changed tokenizer identity must be rejected");
    assert!(matches!(
        tok_err,
        SharedStoreError::TokenizerIdentityMismatch { .. }
    ));

    let mut bad_gram_req = req.clone();
    bad_gram_req.identity.grammar = GrammarBinding::Unconstrained;
    let gram_err = shared_driver
        .generate(&m1, &build_auth, &bad_gram_req, &mut c1)
        .expect_err("changed grammar identity must be rejected");
    assert!(matches!(
        gram_err,
        SharedStoreError::GrammarIdentityMismatch { .. }
    ));

    let mut bad_dec_req = req.clone();
    bad_dec_req.identity.decoder.sampling_mode = DecodeSamplingMode::Seeded { seed: [7u8; 32] };
    let dec_err = shared_driver
        .generate(&m1, &build_auth, &bad_dec_req, &mut c1)
        .expect_err("changed decoder identity must be rejected");
    assert!(matches!(
        dec_err,
        SharedStoreError::DecoderIdentityMismatch { .. }
    ));

    // 4. Cancel midway through decoding (after prefill + 3 generated tokens).
    let mut mid_cancel = SharedDecodeCancelControl::cancel_after(prompt_ids.len() + 3);
    let cancel_err = shared_driver
        .generate(&m1, &build_auth, &req, &mut mid_cancel)
        .expect_err("mid-decode cancellation must stop decoding");
    match cancel_err {
        SharedStoreError::DecodeCancelled { emitted_tokens, .. } => {
            assert_eq!(emitted_tokens.len(), 3);
            assert_eq!(emitted_tokens, iso_out.token_ids[..3]);
        }
        other => panic!("expected DecodeCancelled, got {other:?}"),
    }

    // Drop m1: m2 is still active so resident_bytes & charged_bytes MUST remain artifact_bytes!
    drop(m1);
    let snap_one = shared_driver.residency_snapshot();
    assert_eq!(snap_one.active_mappings, 1);
    assert_eq!(snap_one.resident_bytes, artifact_bytes);
    assert_eq!(snap_one.charged_bytes, artifact_bytes);
    // Drop m2: ALL users quiesced -> resident_bytes, charged_bytes, cache_entries all drop to 0!
    drop(m2);
    let snap_zero = shared_driver.residency_snapshot();
    assert_eq!(snap_zero.active_mappings, 0);
    assert_eq!(snap_zero.resident_bytes, 0);
    assert_eq!(snap_zero.charged_bytes, 0);
    assert_eq!(snap_zero.active_cache_entries, 0);

    // 5. Overlap policy `ChargePerMapping`: overlapping users share physical resident
    // bytes but are EACH charged `artifact_bytes` against budget (`2 * artifact_bytes`
    // admits 2 users and rejects the 3rd with MemoryBudgetExceeded!).
    let per_map_driver = SharedTextGenerationDriver::new().expect("per-map driver");
    let (per_map_grant, _) = AdmissionGrant::issue(
        "grant-charge-per-map",
        store_id,
        digest,
        artifact_bytes * 2,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::NumaNode { node_id: 0 },
        OverlapChargingPolicy::ChargePerMapping,
        16,
    )
    .expect("per-map grant");
    let pm1 = per_map_driver
        .map_pinned_artifact(store.as_ref(), digest, &per_map_grant)
        .expect("pm1");
    let pm2 = per_map_driver
        .map_pinned_artifact(store.as_ref(), digest, &per_map_grant)
        .expect("pm2");
    let snap_pm = per_map_driver.residency_snapshot();
    assert_eq!(snap_pm.resident_bytes, artifact_bytes);
    assert_eq!(snap_pm.charged_bytes, artifact_bytes * 2);
    assert_eq!(snap_pm.active_mappings, 2);

    let pm3_err = per_map_driver
        .map_pinned_artifact(store.as_ref(), digest, &per_map_grant)
        .err()
        .expect("3rd overlapping mapping must exceed ChargePerMapping budget");
    assert!(matches!(
        pm3_err,
        SharedStoreError::MemoryBudgetExceeded { .. }
    ));

    drop(pm1);
    assert_eq!(
        per_map_driver.residency_snapshot().charged_bytes,
        artifact_bytes
    );
    drop(pm2);
    let final_pm = per_map_driver.residency_snapshot();
    assert_eq!(final_pm.resident_bytes, 0);
    assert_eq!(final_pm.charged_bytes, 0);
    assert_eq!(final_pm.active_cache_entries, 0);
}
