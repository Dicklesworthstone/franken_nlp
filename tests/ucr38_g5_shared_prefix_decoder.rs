//! FrankenOS UCR-38 qualification suite for `franken_nlp`:
//! Exact shared-prefix decoding and private suffixes at G5.

use franken_nlp::shared_model_store::{
    AdmissionGrant, ArtifactDigest, BoundGenerationIdentity, BuildAuthorization, DecoderBinding,
    DeterministicTextArtifactSpec, GrammarBinding, InMemoryModelStore, ModelStoreId,
    OverlapChargingPolicy, PlacementPolicy, QUALIFIED_TEXT_DRIVER_PROFILE, ReadOnlyMappingPolicy,
    SharedDecodeCancelControl, SharedTextGenerationDriver, TokenizerBinding,
    encode_deterministic_text_artifact,
};
use franken_nlp::shared_prefix_decoder::{
    AttentionMaskKind, G5PrefixDecoderConfig, G5SharedPrefixDecoder, PrefixLifecycleEvent,
    PrefixNumericRoute, RoleTaggedToken, SHARED_PREFIX_PAGE_SCHEMA_VERSION, SharedPrefixError,
    SharingAuthority, TokenRole,
};
use franken_nlp::tokenizer::embedded::EmbeddedTokenizer;

fn make_fixture() -> (
    SharedTextGenerationDriver,
    franken_nlp::shared_model_store::SharedArtifactMapping,
    BuildAuthorization,
    BoundGenerationIdentity,
    Vec<u32>,
) {
    let tok = EmbeddedTokenizer::pinned().expect("pinned tokenizer");
    let mut vocab = tok
        .tokenizer()
        .encode_ids(
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi",
        )
        .expect("encode vocab");
    vocab.sort_unstable();
    vocab.dedup();
    assert!(vocab.len() >= 12);

    let tok_binding = TokenizerBinding::pinned_embedded().expect("tokenizer binding");
    let schema_src = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#;
    let grammar_binding =
        GrammarBinding::json_schema("g5-schema-v1", schema_src).expect("compile schema");

    let (bytes, digest) = encode_deterministic_text_artifact(&DeterministicTextArtifactSpec {
        model_id: "fnlp-ucr38-g5-model".to_owned(),
        bound_tokenizer_digest: tok_binding.tokenizer_digest,
        bound_grammar_digest: Some(grammar_binding.binding_digest()),
        bound_decoder_profile: QUALIFIED_TEXT_DRIVER_PROFILE.to_owned(),
        bound_decoder_version: "1.0.0".to_owned(),
        output_vocab_token_ids: vocab.clone(),
        hidden_dim: 16,
        weight_seed: 0x3838_2026_0000_0001,
    })
    .expect("encode artifact");

    let store_id = ModelStoreId::new("g5-shared-store").expect("store id");
    let store = InMemoryModelStore::new(store_id.clone());
    store.insert_pinned(bytes.clone());

    let driver = SharedTextGenerationDriver::new().expect("driver");
    let (grant, _revoker) = AdmissionGrant::issue(
        "g5-grant",
        store_id,
        digest,
        (bytes.len() as u64) * 2,
        ReadOnlyMappingPolicy::default(),
        PlacementPolicy::CpuSharedReadOnly,
        OverlapChargingPolicy::SharedOncePerPinnedArtifact,
        32,
    )
    .expect("grant");
    let (build_auth, _auth_revoker) = BuildAuthorization::issue(
        "g5-build-auth",
        "fnlp-ucr38-g5-model",
        digest,
        QUALIFIED_TEXT_DRIVER_PROFILE,
    )
    .expect("build auth");

    let mapping = driver
        .map_pinned_artifact(&store, digest, &grant)
        .expect("map artifact");
    let identity = BoundGenerationIdentity {
        tokenizer: tok_binding,
        grammar: grammar_binding,
        decoder: DecoderBinding::qualified_greedy(),
    };
    (driver, mapping, build_auth, identity, vocab)
}

fn prefix_tokens_across_page_boundary(vocab: &[u32]) -> Vec<RoleTaggedToken> {
    // 6 tokens with page_capacity_tokens = 4 spans 2 pages:
    // Page 0 = positions 0..4 (full), Page 1 = positions 4..6 (2/4 partially filled!).
    vec![
        RoleTaggedToken {
            role: TokenRole::System,
            token_id: vocab[0],
            position: 0,
        },
        RoleTaggedToken {
            role: TokenRole::System,
            token_id: vocab[1],
            position: 1,
        },
        RoleTaggedToken {
            role: TokenRole::System,
            token_id: vocab[2],
            position: 2,
        },
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[3],
            position: 3,
        },
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[4],
            position: 4,
        },
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[5],
            position: 5,
        },
    ]
}

#[test]
fn ucr38_isolated_vs_batched_page_boundary_parity_authority_miss_and_reuse_accounting() {
    let (_driver, mapping, build_auth, identity, vocab) = make_fixture();
    let prefix_tokens = prefix_tokens_across_page_boundary(&vocab);
    let authority_a = SharingAuthority {
        tenant_scope: "tenant-alpha".to_owned(),
        policy_epoch: 1,
        authority_digest: ArtifactDigest::of_bytes(b"authority-alpha-v1"),
    };
    let authority_b = SharingAuthority {
        tenant_scope: "tenant-beta".to_owned(),
        policy_epoch: 1,
        authority_digest: ArtifactDigest::of_bytes(b"authority-beta-v1"),
    };

    let suffix_1 = vec![
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[6],
            position: 6,
        },
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[7],
            position: 7,
        },
    ];
    let suffix_2 = vec![
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[8],
            position: 6,
        },
        RoleTaggedToken {
            role: TokenRole::User,
            token_id: vocab[9],
            position: 7,
        },
    ];

    // 1. Isolated single-page (page_capacity = 32, no page split) reference runs.
    let mut iso_dec_1 = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 32,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("iso decoder 1");
    let iso_pref_1 = iso_dec_1
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority_a.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .expect("iso prefix 1");
    assert_eq!(iso_pref_1.page_count(), 1);
    let mut c_iso_1 = SharedDecodeCancelControl::never();
    let iso_out_1 = iso_dec_1
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &iso_pref_1,
            &suffix_1,
            6,
            &mut c_iso_1,
        )
        .expect("iso out 1");

    let mut iso_dec_2 = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 32,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("iso decoder 2");
    let iso_pref_2 = iso_dec_2
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority_a.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .expect("iso prefix 2");
    let mut c_iso_2 = SharedDecodeCancelControl::never();
    let iso_out_2 = iso_dec_2
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &iso_pref_2,
            &suffix_2,
            6,
            &mut c_iso_2,
        )
        .expect("iso out 2");

    // 2. Shared paged (page_capacity = 4 -> 2 pages, crossing boundary + partial terminal page)
    //    batched execution MUST match isolated runs bit-for-bit!
    let mut shared_dec = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 4,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("shared decoder");
    let h1 = shared_dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority_a.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .expect("shared prefix 1");
    assert!(!h1.cache_hit, "first prepare must miss");
    assert_eq!(h1.page_count(), 2, "6 tokens at cap=4 must span 2 pages");
    assert!(h1.ends_on_partial_page(), "page 1 has 2/4 tokens filled");
    assert_eq!(
        h1.pages[0].schema_version,
        SHARED_PREFIX_PAGE_SCHEMA_VERSION
    );

    let h2 = shared_dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority_a.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .expect("shared prefix 2");
    assert!(h2.cache_hit, "identical typed prefix key must hit");
    assert_eq!(h1.pages[0].page_id, h2.pages[0].page_id);
    assert_eq!(h1.pages[1].page_id, h2.pages[1].page_id);

    let mut batch_ctrls = [
        SharedDecodeCancelControl::never(),
        SharedDecodeCancelControl::never(),
    ];
    let batch_res = shared_dec.continue_batch_private_suffixes(
        &mapping,
        &build_auth,
        &identity,
        &[(&h1, &suffix_1, 6), (&h2, &suffix_2, 6)],
        &mut batch_ctrls,
    );
    let b1 = batch_res[0].as_ref().expect("batch item 1");
    let b2 = batch_res[1].as_ref().expect("batch item 2");
    assert_eq!(b1.suffix_tokens, iso_out_1.suffix_tokens);
    assert_eq!(b1.step_logit_bits, iso_out_1.step_logit_bits);
    assert_eq!(b1.step_logit_digests, iso_out_1.step_logit_digests);
    assert_eq!(b2.suffix_tokens, iso_out_2.suffix_tokens);
    assert_eq!(b2.step_logit_bits, iso_out_2.step_logit_bits);
    assert_eq!(b2.step_logit_digests, iso_out_2.step_logit_digests);

    // 3. Changing ONE authority key MUST force a cache miss!
    let h_diff_auth = shared_dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority_b,
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .expect("different authority prepare");
    assert!(
        !h_diff_auth.cache_hit,
        "changing sharing authority must force a cache miss"
    );

    // 4. Retirement and allocation costs before next physical reuse.
    let before_reset = shared_dec.allocation_snapshot();
    assert_eq!(before_reset.physical_slots_allocated, 4); // 2 pages for tenant A + 2 for tenant B
    assert_eq!(before_reset.physical_slot_reuses, 0);
    assert_eq!(before_reset.private_continuation_bytes, 0);

    let _reset_fence = shared_dec.reset();
    let after_reset = shared_dec.allocation_snapshot();
    assert_eq!(after_reset.shared_page_bytes, 0);
    assert_eq!(
        after_reset.retired_reusable_bytes,
        before_reset.shared_page_bytes
    );

    // Next miss MUST physically reuse the fenced retired slots without allocating new slots!
    let _reused = shared_dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority_a,
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens,
        )
        .expect("post-reset prepare");
    let after_reuse = shared_dec.allocation_snapshot();
    assert_eq!(
        after_reuse.physical_slots_allocated, before_reset.physical_slots_allocated,
        "fenced retired slots must be physically reused without fresh allocation"
    );
    assert_eq!(after_reuse.physical_slot_reuses, 2);
    assert!(after_reuse.total_reused_bytes > 0);
}

#[test]
fn ucr38_fork_partial_page_cancel_role_mask_route_misses_and_stale_generation_rejection() {
    let (_driver, mapping, build_auth, identity, vocab) = make_fixture();
    let prefix_tokens = prefix_tokens_across_page_boundary(&vocab);
    let authority = SharingAuthority {
        tenant_scope: "tenant-fork".to_owned(),
        policy_epoch: 7,
        authority_digest: ArtifactDigest::of_bytes(b"authority-fork-v7"),
    };

    let mut dec = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 4,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("decoder");

    let shared_prefix = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .expect("shared prefix");
    assert!(shared_prefix.ends_on_partial_page());

    let suffix_a = vec![RoleTaggedToken {
        role: TokenRole::User,
        token_id: vocab[10],
        position: 6,
    }];
    let suffix_b = vec![RoleTaggedToken {
        role: TokenRole::User,
        token_id: vocab[11],
        position: 6,
    }];

    // Fork Request A on the partially filled page and cancel midway (after 1 prefill + 2 generated tokens).
    let mut cancel_a = SharedDecodeCancelControl::cancel_after(1 + 2);
    let err_a = dec
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &shared_prefix,
            &suffix_a,
            6,
            &mut cancel_a,
        )
        .expect_err("request A must cancel cleanly after 2 suffix tokens");
    let (partial_a_tokens, partial_a_digests) = match err_a {
        SharedPrefixError::Cancelled {
            emitted_suffix_tokens,
            emitted_logit_digests,
            ..
        } => (emitted_suffix_tokens, emitted_logit_digests),
        other => panic!("expected Cancelled, got {other:?}"),
    };
    assert_eq!(partial_a_tokens.len(), 2);

    // Fork Request B on the SAME partially filled page with a DIFFERENT suffix -> finishes intact!
    let mut ctrl_b = SharedDecodeCancelControl::never();
    let out_b = dec
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &shared_prefix,
            &suffix_b,
            6,
            &mut ctrl_b,
        )
        .expect("request B must complete cleanly after A cancelled");

    // Compare BOTH histories (A's 2-token cancelled prefix AND B's full 6-token continuation)
    // against completely private isolated runs!
    let mut priv_a = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 16,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("priv A");
    let pa = priv_a
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .unwrap();
    let mut cpa = SharedDecodeCancelControl::never();
    let out_pa = priv_a
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &pa,
            &suffix_a,
            6,
            &mut cpa,
        )
        .unwrap();
    assert_eq!(partial_a_tokens, out_pa.suffix_tokens[..2]);
    assert_eq!(partial_a_digests, out_pa.step_logit_digests[..2]);

    let mut priv_b = G5SharedPrefixDecoder::new(
        G5PrefixDecoderConfig {
            page_capacity_tokens: 16,
            hidden_dim: 16,
            vocab_size: vocab.len(),
        },
        vocab.clone(),
    )
    .expect("priv B");
    let pb = priv_b
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .unwrap();
    let mut cpb = SharedDecodeCancelControl::never();
    let out_pb = priv_b
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &pb,
            &suffix_b,
            6,
            &mut cpb,
        )
        .unwrap();
    assert_eq!(out_b.suffix_tokens, out_pb.suffix_tokens);
    assert_eq!(out_b.step_logit_bits, out_pb.step_logit_bits);
    assert_eq!(out_b.step_logit_digests, out_pb.step_logit_digests);

    // Require cache MISSES for:
    // (a) Role change on one token
    let mut role_changed = prefix_tokens.clone();
    role_changed[0].role = TokenRole::User;
    let role_miss = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            role_changed,
        )
        .unwrap();
    assert!(!role_miss.cache_hit, "role change must force a miss");

    // (b) Changed attention mask
    let mask_miss = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::SlidingWindow { window_size: 3 },
            prefix_tokens.clone(),
        )
        .unwrap();
    assert!(!mask_miss.cache_hit, "changed mask must force a miss");

    // (c) Changed numeric route
    let route_miss = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority.clone(),
            PrefixNumericRoute::F32ReferenceV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .unwrap();
    assert!(
        !route_miss.cache_hit,
        "changed numeric route must force a miss"
    );

    // (d) Changed grammar identity
    let mut grammar_changed_id = identity.clone();
    grammar_changed_id.grammar = GrammarBinding::Unconstrained;
    let grammar_miss = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &grammar_changed_id,
            authority.clone(),
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens.clone(),
        )
        .unwrap();
    assert!(
        !grammar_miss.cache_hit,
        "changed grammar identity must force a miss"
    );

    // Reset cache -> reject stale `shared_prefix` from older generation!
    let _fence = dec.reset();
    let stale_err = dec
        .continue_private_suffix(
            &mapping,
            &build_auth,
            &identity,
            &shared_prefix,
            &suffix_b,
            4,
            &mut ctrl_b,
        )
        .expect_err("stale generation handle must be rejected after reset");
    assert!(matches!(
        stale_err,
        SharedPrefixError::StaleGeneration { .. }
    ));

    // Trigger physical reuse after reset and verify trace distinguishes
    // LogicalRelease -> FenceCompleted -> PhysicalReuse in strict order!
    let _after_reset_handle = dec
        .prepare_shared_prefix(
            &mapping,
            &build_auth,
            &identity,
            authority,
            PrefixNumericRoute::Bf16DeterministicV1,
            AttentionMaskKind::Causal,
            prefix_tokens,
        )
        .unwrap();

    let trace = dec.lifecycle_trace();
    let first_cancelled_release = trace
        .iter()
        .position(|ev| {
            matches!(
                ev,
                PrefixLifecycleEvent::LogicalRelease {
                    cancelled: true,
                    ..
                }
            )
        })
        .expect("trace must record cancelled LogicalRelease");
    let reset_fence_pos = trace
        .iter()
        .position(|ev| matches!(ev, PrefixLifecycleEvent::FenceCompleted { .. }))
        .expect("trace must record FenceCompleted");
    let physical_reuse_pos = trace
        .iter()
        .position(|ev| matches!(ev, PrefixLifecycleEvent::PhysicalReuse { .. }))
        .expect("trace must record PhysicalReuse");
    assert!(
        first_cancelled_release < reset_fence_pos && reset_fence_pos < physical_reuse_pos,
        "trace must strictly separate LogicalRelease ({first_cancelled_release}) < FenceCompleted ({reset_fence_pos}) < PhysicalReuse ({physical_reuse_pos})"
    );
}
