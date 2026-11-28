//! Host admission only; no native-model or quality claims.
use super::*;
use crate::execution_identity::{NumericsProfile, ThinkingMode, ToolMode};
fn model() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(), revision: "fixture".to_owned(),
        recipe_id: "nanbeige42-int8-v1".to_owned(), source_root_sha256: "0".repeat(64), logical_model_sha256: "1".repeat(64) }
}
fn identity(task: &str) -> ExecutionIdentity {
    let m = model(); let d = Sha256Digest::of_bytes(b"source-document-host-fixture");
    ExecutionIdentity { schema_version: 1, source_revision: m.revision,
        logical_model_digest: Sha256Digest::from_hex(&m.logical_model_sha256).unwrap(), artifact_format: "fixture".to_owned(),
        quant_recipe: m.recipe_id, packing_set_digest: d, tokenizer_digest: d, template_digest: d,
        task_spec: task.to_owned(), taskir_digest: d, prompt_digest: d, grammar_compiler_version: "none".to_owned(),
        schema_digest: d, numerics_profile: NumericsProfile::StrictQuantized { version: 1 }, kv_dtype: "bf16".to_owned(),
        sampler_version: "fixture".to_owned(), thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: d, decision_policy_digest: d,
        backend_semantic_version: crate::native_engine::strict_int8::STRICT_INT8_EXECUTION.to_owned(),
        host_class: None, compiler_identity: None }
}
fn request(ids: &[ExecutionIdentity]) -> SourceDocumentAdmission<'_> {
    SourceDocumentAdmission { identities: ids,
        model_work: Int8Work::for_sequence(0, 16, 16 * NANBEIGE_VOCAB_SIZE).unwrap(),
        mask_node_visits: 4000, mask_limits: Default::default(), kv_reservation_bytes: 4096, max_result_bytes: 8192 }
}
#[test]
fn every_chunk_must_bind_the_same_selected_task_and_resident_model() {
    for task in ["ner-v1", "keyphrases-v1"] {
        let ids = vec![identity(task), identity(task)];
        check_document_request(&model(), 4096, 8192, task, 2, &request(&ids)).unwrap();
        for axis in 0..5 {
            let mut invalid = ids.clone();
            match axis { 0 => invalid[1].source_revision.push('x'), 1 => invalid[1].quant_recipe.push('x'),
                2 => invalid[1].logical_model_digest = Sha256Digest::of_bytes(b"foreign"),
                3 => invalid[1].task_spec = "extract-v1".to_owned(),
                _ => invalid[1].numerics_profile = NumericsProfile::HfBf16Eager }
            let error = check_document_request(&model(), 4096, 8192, task, 2, &request(&invalid)).unwrap_err();
            assert!(error.stop); assert_eq!(error.fault.code, BatchCode::Admission);
        }
    }
}
#[test]
fn bounded_partition_complete_output_and_full_kv_are_independent_admission_requirements() {
    let ids = vec![identity("ner-v1"); 2];
    assert!(check_document_request(&model(), 4096, 8192, "ner-v1", 1, &request(&ids)).is_err());
    for count in [0, 257] {
        assert!(check_document_request(&model(), 4096, 8192, "ner-v1", count,
            &request(&vec![identity("ner-v1"); count])).is_err());
    }
    let mut r = request(&ids); r.kv_reservation_bytes -= 1;
    assert_eq!(check_document_request(&model(), 4096, 8192, "ner-v1", 2, &r).unwrap_err().fault.code,
        BatchCode::Admission);
    r.kv_reservation_bytes += 1; r.max_result_bytes += 1;
    assert_eq!(check_document_request(&model(), 4096, 8192, "ner-v1", 2, &r).unwrap_err().fault.code,
        BatchCode::OutputLineLimit);
    r.max_result_bytes -= 1; r.mask_node_visits = 0;
    assert!(check_document_request(&model(), 4096, 8192, "ner-v1", 2, &r).is_err());
}
