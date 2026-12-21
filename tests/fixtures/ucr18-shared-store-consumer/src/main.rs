//! Standalone public-interface consumer for FrankenOS UCR-18 (`franken_nlp`).
//!
//! Exercises the default zero-runtime public `franken_nlp::shared_model_store`
//! interface end-to-end. Pass `--failing-control` to verify tampered artifact
//! bytes are caught and rejected with exit code 1.

use franken_nlp::shared_model_store::{
    AdmissionGrant, BoundGenerationIdentity, BuildAuthorization, DecodeBudget, DecoderBinding,
    DeterministicTextArtifactSpec, DriverAvailability, GrammarBinding, InMemoryModelStore,
    ModelStoreId, OverlapChargingPolicy, PlacementPolicy, QUALIFIED_TEXT_DRIVER_PROFILE,
    ReadOnlyMappingPolicy, SharedDecodeCancelControl, SharedGenerationRequest, SharedStoreError,
    SharedTextGenerationDriver, TokenizerBinding, UNAVAILABLE_EXTERNAL_PROFILE,
    encode_deterministic_text_artifact,
};
use franken_nlp::tokenizer::embedded::EmbeddedTokenizer;

fn main() {
    let failing_control = std::env::args().any(|arg| arg == "--failing-control");

    let tok = EmbeddedTokenizer::pinned().expect("pinned tokenizer");
    let prompt_tokens = tok
        .tokenizer()
        .encode_ids("UCR-18 consumer prompt")
        .expect("encode prompt");
    let mut vocab = tok
        .tokenizer()
        .encode_ids("one two three four five six seven eight nine ten")
        .expect("encode vocab");
    vocab.sort_unstable();
    vocab.dedup();

    let tok_binding = TokenizerBinding::pinned_embedded().expect("tokenizer binding");
    let (bytes, digest) = encode_deterministic_text_artifact(&DeterministicTextArtifactSpec {
        model_id: "fnlp-ucr18-consumer-model".to_owned(),
        bound_tokenizer_digest: tok_binding.tokenizer_digest,
        bound_grammar_digest: None,
        bound_decoder_profile: QUALIFIED_TEXT_DRIVER_PROFILE.to_owned(),
        bound_decoder_version: "1.0.0".to_owned(),
        output_vocab_token_ids: vocab,
        hidden_dim: 16,
        weight_seed: 0x1818_2026_0000_0001,
    })
    .expect("encode artifact");
    let artifact_bytes = bytes.len() as u64;

    let store_id = ModelStoreId::new("ucr18-consumer-store").expect("store id");
    let store = InMemoryModelStore::new(store_id.clone());
    store.insert_pinned(bytes.clone());

    let driver = SharedTextGenerationDriver::new().expect("driver");
    let (grant, revoker) = AdmissionGrant::issue(
        "consumer-grant",
        store_id.clone(),
        digest,
        artifact_bytes,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        12,
    )
    .expect("grant");
    let (build_auth, _) = BuildAuthorization::issue(
        "consumer-build-auth",
        "fnlp-ucr18-consumer-model",
        digest,
        QUALIFIED_TEXT_DRIVER_PROFILE,
    )
    .expect("build auth");

    if failing_control {
        let mut bad = bytes;
        bad[0] ^= 0xFF;
        store.overwrite_backing_bytes(digest, bad);
        match driver.map_pinned_artifact(&store, digest, &grant) {
            Err(SharedStoreError::DigestTampered { .. }) => {
                assert_eq!(driver.residency_snapshot().active_cache_entries, 0);
                eprintln!("UCR18_NEGATIVE_CONTROL_TAMPER_REJECTED=ok");
                std::process::exit(1);
            }
            other => {
                eprintln!("UNEXPECTED NEGATIVE CONTROL OUTCOME: {other:?}");
                std::process::exit(2);
            }
        }
    }

    assert!(matches!(
        driver.probe_driver(UNAVAILABLE_EXTERNAL_PROFILE, &store, digest),
        DriverAvailability::Unavailable { .. }
    ));

    let m1 = driver
        .map_pinned_artifact(&store, digest, &grant)
        .expect("map 1");
    let m2 = driver
        .map_pinned_artifact(&store, digest, &grant)
        .expect("map 2");
    assert_eq!(m1.shared_allocation_addr(), m2.shared_allocation_addr());
    assert_eq!(driver.residency_snapshot().charged_bytes, artifact_bytes);

    let req = SharedGenerationRequest {
        prompt_tokens,
        identity: BoundGenerationIdentity {
            tokenizer: tok_binding,
            grammar: GrammarBinding::Unconstrained,
            decoder: DecoderBinding::qualified_greedy(),
        },
        budget: DecodeBudget {
            max_new_tokens: 8,
            max_output_bytes: 512,
        },
    };
    let mut c1 = SharedDecodeCancelControl::never();
    let mut c2 = SharedDecodeCancelControl::never();
    let out1 = driver
        .generate(&m1, &build_auth, &req, &mut c1)
        .expect("gen 1");
    let out2 = driver
        .generate(&m2, &build_auth, &req, &mut c2)
        .expect("gen 2");
    assert_eq!(out1.token_ids, out2.token_ids);

    revoker.withdraw();
    assert!(matches!(
        driver.generate(&m1, &build_auth, &req, &mut c1),
        Err(SharedStoreError::AdmissionWithdrawn { .. })
    ));
    drop(m1);
    drop(m2);
    let final_snap = driver.residency_snapshot();
    assert_eq!(final_snap.resident_bytes, 0);
    assert_eq!(final_snap.charged_bytes, 0);
    assert_eq!(final_snap.active_cache_entries, 0);

    println!(
        "UCR18_STANDALONE_CONSUMER_PASS tokens={:?} artifact_bytes={artifact_bytes} \
         peak_resident={} peak_charged={}",
        out1.token_ids, final_snap.peak_resident_bytes, final_snap.peak_charged_bytes
    );
}
