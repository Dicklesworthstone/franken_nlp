//! Audit #3 acceptance tests for the named `production` feature graph,
//! local model package validation, deterministic local inference compared
//! against an independently computed scalar reference, cancellation, and
//! missing-model rejection without implicit downloads.
#![deny(unsafe_code)]

#[path = "support/pinned_artifact.rs"]
mod pinned_artifact;

use franken_nlp::artifact::converter::StorageStage;
use franken_nlp::native_engine::{
    artifact_bridge::{
        ArtifactBridgeError, ArtifactLoadBudget, ArtifactTensorContract,
        CurrentCandidateArtifactSource, load_synthetic_with_contract,
    },
    diagnostic_f32::{
        DiagnosticF32Config, DiagnosticF32Engine, DiagnosticF32LayerWeights, DiagnosticF32Matrix,
        DiagnosticF32Weights,
    },
    kv::{KV_SLOT_COUNT, LOOP_COUNT},
    tensor::Bf16,
};
use pinned_artifact::PinnedArtifact;

fn independent_rmsnorm(input: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = input.iter().map(|v| (*v) * (*v)).sum::<f32>() / (input.len() as f32);
    let inv = 1.0_f32 / (mean_sq + eps).sqrt();
    input.iter().map(|v| (*v) * inv).collect()
}

/// Independent scalar forward oracle for the zero-weight / identity miniature
/// 2-loop model at position 0 (single token, so attention over position 0 is
/// identically `v_proj(rmsnorm(h))` and SwiGLU is `silu(gate) * up`).
fn independent_position0_forward(
    embedding: &[f32],
    layers: usize,
    loops: usize,
    eps: f32,
) -> Vec<f32> {
    let mut h = embedding.to_vec();
    for _loop_idx in 0..loops {
        for _layer_idx in 0..layers {
            // Identity Q/K/V/O projections on single token at pos 0:
            // Attention output = concat over 2 q-heads of V(head 0) = [v0, v1, v0, v1].
            let normed = independent_rmsnorm(&h, eps);
            let attn_out = vec![normed[0], normed[1], normed[0], normed[1]];
            for i in 0..h.len() {
                h[i] += attn_out[i];
            }
            // Post-attention RMSNorm + identity SwiGLU (gate=x, up=x, down=silu(x)*x).
            let post = independent_rmsnorm(&h, eps);
            for i in 0..h.len() {
                let x = post[i];
                let silu = x / (1.0_f32 + (-x).exp());
                h[i] += silu * x;
            }
        }
        // Post-loop final RMSNorm after each of the 2 passes.
        h = independent_rmsnorm(&h, eps);
    }
    // LM head rows: [1,0,0,0], [0,1,0,0], [0,0,1,1].
    vec![h[0], h[1], h[2] + h[3]]
}

#[test]
fn local_model_package_validates_and_rejects_tampering_without_downloads() {
    let fixture = PinnedArtifact::new();
    let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(),
        fixture.sha256,
        || None,
    )
    .expect("valid pinned local package must open without network");
    assert_eq!(source.expected_file_sha256(), Some(fixture.sha256));
    assert_eq!(source.file_bytes(), fixture.file_bytes);

    let contracts = [
        ArtifactTensorContract {
            source_name: "model.embed_tokens.weight".to_owned(),
            internal_name: "embed_tokens".to_owned(),
            shape: vec![2, 2],
            stage: StorageStage::Bf16Verbatim,
        },
        ArtifactTensorContract {
            source_name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
            internal_name: "layers.0.q_proj".to_owned(),
            shape: vec![2, 2],
            stage: StorageStage::Int8Stage2B,
        },
    ];
    let loaded = load_synthetic_with_contract(
        &source,
        ArtifactLoadBudget::streaming_only(28, 64 * 1024),
        &contracts,
        |_| {},
    )
    .expect("valid local model package must pass tensor & digest verification");
    assert_eq!(loaded.weights.bf16().len(), 1);
    assert_eq!(loaded.weights.quantized().len(), 1);

    // 1. Supply a mismatched external SHA-256 pin on the untampered file: fails with FileDigest.
    let mut wrong_sha = fixture.sha256;
    wrong_sha[0] ^= 0xFF;
    let pin_err = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(),
        wrong_sha,
        || None,
    )
    .err()
    .expect("mismatched SHA-256 pin must fail digest verification");
    assert!(
        matches!(pin_err, ArtifactBridgeError::FileDigest { .. }),
        "expected FileDigest for wrong pin, got {pin_err:?}"
    );

    // 2. Mutate one payload byte without resizing: envelope verification must fail closed locally.
    fixture.change_payload_without_resizing();
    let tamper_err = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(),
        fixture.sha256,
        || None,
    )
    .err()
    .expect("tampered local model package must fail integrity verification");
    assert!(
        matches!(
            tamper_err,
            ArtifactBridgeError::FileDigest { .. } | ArtifactBridgeError::Source { .. }
        ),
        "expected digest/source integrity error for tampered payload, got {tamper_err:?}"
    );
}

#[test]
fn local_model_inference_matches_independent_scalar_oracle() {
    let config = DiagnosticF32Config {
        hidden_size: 4,
        query_heads: 2,
        kv_heads: 1,
        head_dim: 2,
        intermediate_size: 4,
        vocab_size: 3,
        rms_epsilon: 1.0e-5,
        rope_theta: 70_000_000.0,
    };
    let identity = |rows: usize, cols: usize| {
        let mut values = vec![0.0_f32; rows * cols];
        for r in 0..rows.min(cols) {
            values[r * cols + r] = 1.0;
        }
        DiagnosticF32Matrix::new(rows, cols, values).unwrap()
    };
    let layer = || DiagnosticF32LayerWeights {
        input_norm: vec![1.0; config.hidden_size],
        q_proj: identity(config.query_width(), config.hidden_size),
        k_proj: identity(config.kv_width(), config.hidden_size),
        v_proj: identity(config.kv_width(), config.hidden_size),
        o_proj: identity(config.hidden_size, config.query_width()),
        post_attention_norm: vec![1.0; config.hidden_size],
        gate_proj: identity(config.intermediate_size, config.hidden_size),
        up_proj: identity(config.intermediate_size, config.hidden_size),
        down_proj: identity(config.hidden_size, config.intermediate_size),
    };
    let token1_embed = [1.0_f32, 0.5, -0.25, 0.75];
    let weights = DiagnosticF32Weights {
        embeddings: DiagnosticF32Matrix::new(
            config.vocab_size,
            config.hidden_size,
            vec![
                0.0, 0.0, 0.0, 0.0, // token 0
                token1_embed[0], token1_embed[1], token1_embed[2], token1_embed[3], // token 1
                -0.5, 0.25, 1.0, 0.125, // token 2
            ],
        )
        .unwrap(),
        layers: std::array::from_fn(|_| layer()),
        final_norm: vec![1.0; config.hidden_size],
        lm_head: DiagnosticF32Matrix::new(
            config.vocab_size,
            config.hidden_size,
            vec![
                1.0, 0.0, 0.0, 0.0, // row 0
                0.0, 1.0, 0.0, 0.0, // row 1
                0.0, 0.0, 1.0, 1.0, // row 2
            ],
        )
        .unwrap(),
    };

    let mut engine = DiagnosticF32Engine::new(config, weights, 4).expect("engine validates");
    let step = engine.decode(1).expect("position-0 decode");
    assert_eq!(step.position, 0);
    assert_eq!(step.taps.layer_taps.len(), KV_SLOT_COUNT);
    assert_eq!(step.taps.post_loop_norms.len(), LOOP_COUNT);

    let expected_logits = independent_position0_forward(&token1_embed, 22, 2, 1.0e-5);
    assert_eq!(step.taps.logits.len(), expected_logits.len());
    for (idx, (obs, exp)) in step
        .taps
        .logits
        .iter()
        .zip(expected_logits.iter())
        .enumerate()
    {
        let diff = (obs - exp).abs();
        assert!(
            diff < 1.0e-4,
            "logit[{idx}] diverged from independent scalar oracle: observed={obs}, expected={exp}, diff={diff}"
        );
    }

    // Confirm BF16 conversion stays finite and well-defined on the same fixture.
    let widened = Bf16::from_f32(expected_logits[0]).to_f32();
    assert!(widened.is_finite());
}

#[cfg(feature = "production")]
#[test]
fn production_graph_missing_model_and_cancellation_drain_without_downloads() {
    use std::path::PathBuf;
    use std::time::Duration;
    use franken_nlp::{
        LeakResponsePolicy, NlpEngine, ResourceHostConfig, RuntimePreset,
        hosted::{CancellationToken, HostedError, Int4HostError, Int4LoadLimits, RunLimits},
        native_engine::{
            decode::DecodeCancellationKind,
            strict_int4::{Int4ModelLoadBudget, Int4ModelLoadRequirement},
        },
        storage::{schema_tables, validate_schema_policy},
    };

    // 1. Metadata store schema policy is active under `production`.
    let checked_cols = validate_schema_policy(schema_tables())
        .expect("production metadata-store schema allowlist must validate");
    assert!(checked_cols > 0);

    // 2. Hosted engine built under `production` rejects missing local models
    //    without implicit download and drains all claims.
    let engine = NlpEngine::builder()
        .resource_config(ResourceHostConfig {
            runtime_preset: RuntimePreset::CurrentThread,
            runtime_workers: 1,
            max_blocking_coordinators: 1,
            scoped_cpu_children_per_coordinator: 0,
            helper_threads: 0,
            thread_ceiling: 2,
            memory_ceiling_bytes: 6 * 1024 * 1024 * 1024,
            leak_response_policy: LeakResponsePolicy::PanicInLabOrCi,
        })
        .build()
        .expect("build production NlpEngine");

    let need = Int4ModelLoadRequirement::for_group_width(128).unwrap();
    let limits = Int4LoadLimits {
        model: Int4ModelLoadBudget {
            max_payload_bytes: need.peak_payload_bytes().unwrap(),
            max_source_values: need.source_values,
            max_groups: need.groups,
            max_shard_revalidation_bytes: need.shard_revalidation_bytes,
        },
        source_preparation_bytes: 128 * 1024 * 1024,
        allocator_reserve_bytes: 64 * 1024 * 1024,
        run: RunLimits {
            max_elapsed: Duration::from_secs(60),
            max_checkpoints: 100,
            cleanup_reserve_bytes: 65_536,
        },
    };

    let missing_root = PathBuf::from(format!(
        "/nonexistent/fnlp-audit03-missing-{}",
        std::process::id()
    ));
    let missing_manifest = missing_root.join("source_manifest.json");

    // Missing-model case (no implicit download).
    let missing_err = engine
        .load_source_candidate_int4(
            missing_root.clone(),
            missing_manifest.clone(),
            128,
            limits.clone(),
            CancellationToken::default(),
        )
        .err()
        .expect("missing local model must fail closed");
    assert!(
        matches!(missing_err, HostedError::Int4(Int4HostError::Source(_))),
        "unexpected error for missing model: {missing_err}"
    );
    assert_eq!(engine.resources().memory_snapshot().reserved_bytes, 0);
    assert_eq!(engine.resources().memory_snapshot().committed_bytes, 0);
    assert_eq!(
        engine
            .resources()
            .outstanding_closure_snapshot()
            .active_closures,
        0
    );

    // Explicit cancellation case (never opens missing manifest or leaks claims).
    let token = CancellationToken::default();
    token.cancel(DecodeCancellationKind::User);
    let cancel_err = engine
        .load_source_candidate_int4(missing_root, missing_manifest, 128, limits, token)
        .err()
        .expect("cancelled load must return typed Stopped error");
    assert!(
        matches!(
            cancel_err,
            HostedError::Stopped {
                ref stop,
                task_error: None
            } if stop.kind == DecodeCancellationKind::User
        ),
        "unexpected error for cancellation: {cancel_err}"
    );
    assert_eq!(engine.resources().memory_snapshot().reserved_bytes, 0);
    assert_eq!(
        engine
            .resources()
            .outstanding_closure_snapshot()
            .active_closures,
        0
    );
}
