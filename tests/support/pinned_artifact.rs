//! Small real writer envelope for descriptor/pin tests; no decoder/model claim.
#![allow(dead_code)] // Shared by targets exercising different fixture operations.

use std::{fs::{self, File, OpenOptions}, io::{Seek, SeekFrom, Write}, path::PathBuf,
    sync::atomic::{AtomicU64, Ordering}};
use franken_nlp::artifact::format::{ArchTarget, CanonicalDtype, FnlpqWriterInput,
    PackingSetInput, SectionKind, SectionPayload, SectionRange, TensorInput,
    framed_sha256_hex, logical_model_sha256, logical_tensor_sha256, write};

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub struct PinnedArtifact {
    pub path: PathBuf,
    pub sha256: [u8; 32],
    pub framed_sha256: [u8; 32],
    pub file_bytes: u64,
    payload_offset: u64,
}

impl PinnedArtifact {
    pub fn new() -> Self {
        let embed = vec![0x80, 0x3f, 0, 0xc0, 0, 0, 0x80, 0x3f];
        let quantized = vec![0xff, 2, 3, 0xfc];
        let scales = [0.25_f32.to_le_bytes(), 0.5_f32.to_le_bytes()].concat();
        let sums = [1_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat();
        let embed_name = "model.embed_tokens.weight";
        let quantized_name = "model.layers.0.self_attn.q_proj.weight";
        let embed_hash = logical_tensor_sha256(embed_name, "bf16", &[2, 2],
            "bf16-verbatim-v1", &embed, &[], &[]).unwrap();
        let quantized_hash = logical_tensor_sha256(quantized_name, "bf16", &[2, 2],
            "portable-quant-v1", &quantized, &scales, &sums).unwrap();
        let model_config = br#"{"hidden_size":2}"#.as_slice();
        let tokenizer = b"synthetic tokenizer".as_slice();
        let tokenizer_config = br#"{"bos_token":"<s>"}"#.as_slice();
        let template = b"{{ messages }}".as_slice();
        let model_id = "PinnedDescriptorFixture";
        let revision = "f56ec5a9650268aa098496734743c25ea778bd2d";
        let logical = logical_model_sha256(model_id, revision, &[embed_hash, quantized_hash], &[
            ("model_config", model_config), ("tokenizer_model", tokenizer),
            ("tokenizer_config", tokenizer_config), ("chat_template", template),
        ]).unwrap();
        let input = FnlpqWriterInput {
            model_id: model_id.to_owned(), revision: revision.to_owned(),
            recipe_id: "pinned-descriptor-fixture-v1".to_owned(),
            source_root_sha256: framed_sha256_hex("fnlpq-source-root-v1", &[b"fixture source"]).unwrap(),
            logical_model_sha256: hex(&logical),
            sections: vec![
                SectionPayload::new("generic-payload", SectionKind::GenericTensorPayload,
                    [embed, quantized].concat(), 64),
                SectionPayload::new("generic-scales", SectionKind::GenericTensorScales, scales, 8),
                SectionPayload::new("generic-row-sums", SectionKind::GenericTensorRowSums, sums, 8),
                SectionPayload::new("model-config", SectionKind::ModelConfig, model_config.to_vec(), 8),
                SectionPayload::new("tokenizer-model", SectionKind::TokenizerModel, tokenizer.to_vec(), 8),
                SectionPayload::new("tokenizer-config", SectionKind::TokenizerConfig, tokenizer_config.to_vec(), 8),
                SectionPayload::new("chat-template", SectionKind::ChatTemplate, template.to_vec(), 8),
                SectionPayload::new("license-bundle", SectionKind::LicenseBundle, b"Apache-2.0\n".to_vec(), 8),
            ],
            tensors: vec![
                TensorInput { name: embed_name.to_owned(), canonical_dtype: CanonicalDtype::Bf16,
                    shape: vec![2, 2], canonical_logical_sha256: hex(&embed_hash),
                    quantization: "bf16-verbatim-v1".to_owned(),
                    data: SectionRange::new("generic-payload", 0, 8),
                    scale: SectionRange::new("generic-scales", 0, 0),
                    row_sum: SectionRange::new("generic-row-sums", 0, 0) },
                TensorInput { name: quantized_name.to_owned(), canonical_dtype: CanonicalDtype::Bf16,
                    shape: vec![2, 2], canonical_logical_sha256: hex(&quantized_hash),
                    quantization: "portable-quant-v1".to_owned(),
                    data: SectionRange::new("generic-payload", 8, 4),
                    scale: SectionRange::new("generic-scales", 0, 8),
                    row_sum: SectionRange::new("generic-row-sums", 0, 8) },
            ],
            packing_sets: vec![PackingSetInput { id: "generic".to_owned(), target: ArchTarget::Generic,
                section_names: vec!["generic-payload".to_owned(), "generic-scales".to_owned(),
                    "generic-row-sums".to_owned()] }],
        };
        let written = write(&input).unwrap();
        let path = std::env::temp_dir().join(format!("fnlp-pinned-descriptor-{}-{}.fnlpq",
            std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed)));
        let mut file = OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        file.write_all(&written.bytes).unwrap();
        let payload_offset = written.sections.iter().find(|section| section.name == "generic-payload")
            .unwrap().file_offset;
        Self { path, sha256: written.fnlpq_file_sha256, framed_sha256: written.fnlpq_framed_sha256,
            file_bytes: written.bytes.len() as u64, payload_offset }
    }

    pub fn read_only(&self) -> File { File::open(&self.path).unwrap() }

    pub fn change_payload_without_resizing(&self) {
        let mut writer = OpenOptions::new().write(true).open(&self.path).unwrap();
        writer.seek(SeekFrom::Start(self.payload_offset)).unwrap();
        // Change the first BF16 value from 1.0 to 2.0 without altering lengths,
        // shape validity, row sums or the opened descriptor's identity facts.
        writer.write_all(&[0, 0x40]).unwrap();
        assert_eq!(writer.metadata().unwrap().len(), self.file_bytes);
    }
}

impl Drop for PinnedArtifact {
    fn drop(&mut self) { let _ = fs::remove_file(&self.path); }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
