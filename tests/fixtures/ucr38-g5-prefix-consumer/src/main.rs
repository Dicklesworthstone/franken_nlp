//! Standalone public-interface consumer for FrankenOS UCR-38 (`franken_nlp` G5).
//!
//! Pass `--failing-control` to verify that stale-generation continuation after
//! reset is rejected with exit code 1 and `FIRST_DIVERGENCE`.

use franken_nlp::shared_model_store::{
    AdmissionGrant, ArtifactDigest, BoundGenerationIdentity, BuildAuthorization, DecoderBinding,
    DeterministicTextArtifactSpec, GrammarBinding, InMemoryModelStore, ModelStoreId,
    OverlapChargingPolicy, PlacementPolicy, QUALIFIED_TEXT_DRIVER_PROFILE, ReadOnlyMappingPolicy,
    SharedDecodeCancelControl, SharedTextGenerationDriver, TokenizerBinding,
    encode_deterministic_text_artifact,
};
use franken_nlp::shared_prefix_decoder::{
    AttentionMaskKind, G5PrefixDecoderConfig, G5SharedPrefixDecoder, PrefixLifecycleEvent,
    PrefixNumericRoute, RoleTaggedToken, SharedPrefixError, SharingAuthority, TokenRole,
};
use franken_nlp::tokenizer::embedded::EmbeddedTokenizer;

fn main() {
    let failing_control = std::env::args().any(|arg| arg == "--failing-control");

    let tok = EmbeddedTokenizer::pinned().expect("pinned tokenizer");
    let mut vocab = tok
        .tokenizer()
        .encode_ids("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu")
        .expect("vocab");
    vocab.sort_unstable();
    vocab.dedup();

    let tok_binding = TokenizerBinding::pinned_embedded().expect("tok binding");
    let (bytes, digest) = encode_deterministic_text_artifact(&DeterministicTextArtifactSpec {
        model_id: "fnlp-ucr38-consumer".to_owned(),
        bound_tokenizer_digest: tok_binding.tokenizer_digest,
        bound_grammar_digest: None,
        bound_decoder_profile: QUALIFIED_TEXT_DRIVER_PROFILE.to_owned(),
        bound_decoder_version: "1.0.0".to_owned(),
        output_vocab_token_ids: vocab.clone(),
        hidden_dim: 16,
        weight_seed: 0x3838_0000_0000_0042,
    })
    .expect("encode");

    let store_id = ModelStoreId::new("ucr38-consumer-store").expect("store id");
    let store = InMemoryModelStore::new(store_id.clone());
    store.insert_pinned(bytes.clone());

    let driver = SharedTextGenerationDriver::new().expect("driver");
    let (grant, _) = AdmissionGrant::issue(
        "ucr38-consumer-grant",
        store_id,
        digest,
        (bytes.len() as u64) * 2,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        32,
    )
    .expect("grant");
    let (build_auth, _) = BuildAuthorization::issue(
        "ucr38-consumer-auth",
        "fnlp-ucr38-consumer",
        digest,
        QUALIFIED_TEXT_DRIVER_PROFILE,
    )
    .expect("auth");
    let mapping = driver
        .map_pinned_artifact(&store, digest, &grant)
        .expect("map");
    let identity = BoundGenerationIdentity {
        tokenizer: tok_binding,
        grammar: GrammarBinding::Unconstrained,
        decoder: DecoderBinding::qualified_greedy(),
    };
    let authority = SharingAuthority {
        tenant_scope: "consumer-tenant".to_owned(),
        policy_epoch: 1,
        authority_digest: ArtifactDigest::of_bytes(b"consumer-auth"),
    };
    let prefix: Vec<RoleTaggedToken> = (0..6_u32)
        .map(|pos| RoleTaggedToken {
            role: if pos < 3 {
                TokenRole::System
            } else {
                TokenRole::User
            },
            token_id: vocab[pos as usize],
            position: pos,
        })
        .collect();
    let suffix = [RoleTaggedToken {
        role: TokenRole::User,
        token_id: vocab[6],
        position: 6,
    }];

    let mut dec = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 4,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("dec");
    let h1 = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix.clone(),
        )
        .expect("prepare");
    assert!(h1.ends_on_partial_page());

    let mut iso = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 16,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab,
    )
    .expect("iso");
    let hi = iso
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix.clone(),
        )
        .expect("iso prepare");

    let mut c1 = SharedDecodeCancelControl::never();
    let mut ci = SharedDecodeCancelControl::never();
    let out_shared = dec
        .continue_private_suffix(&mapping, &build_auth, &identity, &h1, &suffix, 5, &mut c1)
        .expect("shared decode");
    let out_iso = iso
        .continue_private_suffix(&mapping, &build_auth, &identity, &hi, &suffix, 5, &mut ci)
        .expect("iso decode");
    assert_eq!(out_shared.suffix_tokens, out_iso.suffix_tokens);
    assert_eq!(out_shared.step_logit_bits, out_iso.step_logit_bits);

    let _ = dec.reset();
    if failing_control {
        match dec.continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &h1,
            &suffix,
            5,
            &mut c1,
        ) {
            Err(SharedPrefixError::StaleGeneration { .. }) => {
                eprintln!("FIRST_DIVERGENCE stale_generation_rejected=ok");
                std::process::exit(1);
            }
            other => {
                eprintln!("UNEXPECTED NEGATIVE CONTROL: {other:?}");
                std::process::exit(2);
            }
        }
    }

    let _reused = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority,
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix,
        )
        .expect("reuse prepare");
    let snap = dec.allocation_snapshot();
    assert!(
        dec.lifecycle_trace()
            .iter()
            .any(|e| matches!(e, PrefixLifecycleEvent::PhysicalReuse { .. }))
    );

    println!(
        "UCR38_G5_STANDALONE_CONSUMER_PASS tokens={:?} logit0_digest={} \
         slots_allocated={} slot_reuses={} reused_bytes={}",
        out_shared.suffix_tokens,
        out_shared.step_logit_digests[0],
        snap.physical_slots_allocated,
        snap.physical_slot_reuses,
        snap.total_reused_bytes,
    );
}
