//! Genuine fixed factories and authenticated document contracts; no model
//! inference, model quality, or passing native parity is implied by fixtures.
use super::*;
use crate::{
    canonjson,
    jobs::{FrozenManifest, JobContract, JobError, JobId, JobInput, JobSecret, MismatchField},
    native_engine::decode::DecodeCancellationKind,
    tokenizer::{pinned_controls, untrusted::SafeBpeLimits},
};

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
fn config() -> Int8SemanticObjectDocumentJobConfig {
    let (extraction, request, _, _, judge_planning, options, mapping, review) =
        crate::tasks::extract::semantic::int8::document::tests::population_fixture(UntrustedEncoding::ByteFallback);
    let mut model = options.max_model_work;
    model.forward_positions *= 2; model.projected_logits *= 2; model.attention_pairs *= 2;
    model.projections.dot_products *= 2; model.projections.multiply_accumulates *= 2;
    let per = mapping.mapping.verification;
    Int8SemanticObjectDocumentJobConfig {
        extraction: request, compiler_limits: extraction.compiler_limits(), source_limits: SourceRuntimeLimits::default(),
        options, judge_planning, encoding: UntrustedEncoding::ByteFallback,
        encoding_work_limits: None, extraction_limits: mapping, review_limits: review,
        work: Int8SemanticObjectDocumentBatchLimits { max_model_work: model,
            max_mask_node_visits: mapping.mapping.mapping.max_mask_visits * 2,
            max_verification: GroundingBudget { max_fields: per.max_fields * 2,
                max_matches: per.max_matches * 2, max_scan_steps: per.max_scan_steps * 2 } },
    }
}
fn limits(c: &Int8SemanticObjectDocumentJobConfig) -> JobLimits {
    JobLimits { max_items: 2, max_id_bytes: 128,
        max_input_bytes_per_item: c.extraction_limits.mapping.mapping.chunks.max_input_bytes,
        max_snapshot_bytes: 1 << 20, max_result_bytes: c.options.limits.max_output_bytes as usize,
        max_spool_bytes: 128 << 20, max_materialized_bytes: 128 << 20,
        max_journal_bytes: 4 << 20, max_attempts: 2,
        max_work: JobWork { model: c.work.max_model_work, mask_node_visits: c.work.max_mask_node_visits } }
}
fn factory(c: Int8SemanticObjectDocumentJobConfig) -> Result<Int8SemanticObjectDocumentJobPlanner, BatchFault> {
    let (extraction, _, _, _, _, _, _, _) =
        crate::tasks::extract::semantic::int8::document::tests::population_fixture(UntrustedEncoding::ByteFallback);
    let identity = extraction.base_execution_identity().clone();
    let registry = pinned_controls::pinned().unwrap(); let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END).unwrap().id;
    Int8SemanticObjectDocumentJobPlanner::pinned(controls, eos, identity, c)
}
fn freeze(p: &Int8SemanticObjectDocumentJobPlanner, limits: JobLimits) -> FrozenManifest {
    let original = "{\"id\":\"invoice\",\"text\":\"The amount is 7. Café 上海.\"}".as_bytes();
    FrozenManifest::freeze(&JobSecret::from_bytes([7; 32]),
        JobContract { job_id: JobId([9; 16]), execution: p.execution_identity(), recipe: p.job_recipe(), limits },
        [JobInput { id: "invoice", original, normalized: original }], &mut Continue).unwrap()
}

#[test]
fn original_document_factory_and_private_recipe_remain_owned_through_the_outer_handoff() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Int8SemanticObjectDocumentJobPlanner>();
    let p = factory(config()).unwrap();
    p.check_job_limits(limits(p.config())).unwrap();
    let compiler = p.retain_compiler(); let recipe = p.retain_recipe();
    assert!(Arc::ptr_eq(&compiler, &p.compiler)); assert!(Arc::ptr_eq(&recipe, &p.recipe));
    let value = serde_json::to_value(p.job_recipe()).unwrap();
    assert_eq!(value["execution"], INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION);
    assert_eq!(value["dependency_scope"], "item-local-complete-document");
    assert_eq!(value["schema_derivation"], ROOT_OBJECT_DERIVATION);
    assert_eq!(value["reconciliation"], ROOT_OBJECT_RECONCILIATION);
    assert_eq!(value["semantic_scope"], SEMANTIC_OBJECT_DOCUMENT_SCOPE);
    assert_eq!(value["settings"]["extraction"]["schema"], p.config().extraction.schema);
    assert_eq!(value["extraction_identity"], serde_json::to_value(p.execution_identity()).unwrap());
    assert_eq!(value["judge_identity"], serde_json::to_value(p.judge_identity()).unwrap());
    assert!(value.get("compute_threads").is_none()); assert!(value.get("prefill_rows").is_none());
    drop(p);
    assert_eq!(Arc::strong_count(&compiler), 1); assert_eq!(Arc::strong_count(&recipe), 1);
}

#[test]
fn every_native_axis_and_mask_visit_ceiling_is_exact_durable_authority() {
    let c = config(); let exact = limits(&c); check_job_limits(&c, exact).unwrap();
    for axis in 0..6 { for increase in [false, true] {
        let mut changed = exact;
        let field = match axis {
            0 => &mut changed.max_work.model.forward_positions,
            1 => &mut changed.max_work.model.projected_logits,
            2 => &mut changed.max_work.model.attention_pairs,
            3 => &mut changed.max_work.model.projections.dot_products,
            4 => &mut changed.max_work.model.projections.multiply_accumulates,
            _ => &mut changed.max_work.mask_node_visits,
        };
        if increase { *field += 1; } else { *field -= 1; }
        assert_eq!(check_job_limits(&c, changed), Err(BatchCode::InvalidLimits.into()));
    } }
    let mut incomplete = exact; incomplete.max_result_bytes = 1;
    assert!(check_job_limits(&c, incomplete).is_err());
    let mut oversized = exact; oversized.max_input_bytes_per_item += 1;
    assert!(check_job_limits(&c, oversized).is_err());
}

#[test]
fn retained_original_schema_capacity_cannot_escape_the_immutable_recipe_quote() {
    let mut c = config();
    c.extraction.schema.reserve_exact(c.compiler_limits.max_schema_bytes + 1);
    assert!(c.extraction.schema.capacity() > c.compiler_limits.max_schema_bytes + 1);
    assert!(factory(c).is_err());
    let mut c = config();
    let mut bounded_read = String::with_capacity(c.compiler_limits.max_schema_bytes + 1);
    bounded_read.push_str(&c.extraction.schema);
    c.extraction.schema = bounded_read;
    // Session::read keeps this sentinel byte even for a short schema.
    assert_eq!(c.extraction.schema.capacity(), c.compiler_limits.max_schema_bytes + 1);
    assert!(factory(c).is_ok());
}

#[test]
fn interrupted_and_retried_documents_cannot_renew_any_grounding_axis() {
    let original = config(); let exact = limits(&original);
    for axis in 0..3 {
        let mut changed = original.clone();
        match axis {
            0 => changed.work.max_verification.max_fields -= 1,
            1 => changed.work.max_verification.max_matches -= 1,
            _ => changed.work.max_verification.max_scan_steps -= 1,
        }
        assert!(check_job_limits(&changed, exact).is_err());
    }
    let mut more_attempts = exact; more_attempts.max_attempts += 1;
    assert!(check_job_limits(&original, more_attempts).is_err());
    let mut overflow = original;
    overflow.extraction_limits.mapping.verification.max_scan_steps = u64::MAX;
    overflow.work.max_verification.max_scan_steps = u64::MAX;
    assert!(check_job_limits(&overflow, exact).is_err());
}

#[test]
fn original_schema_chunk_reconciliation_review_and_work_settings_bind_authenticated_resume() {
    let mut p = factory(config()).unwrap(); let declared = limits(p.config());
    let baseline = freeze(&p, declared); let original = p.config().clone();
    // Mutating a private recipe isolates commitment coverage. Public callers
    // cannot mutate this owner or obtain executable authority from its bytes.
    for axis in 0..18 {
        let recipe = Arc::get_mut(&mut p.recipe).unwrap(); recipe.config = original.clone();
        let c = &mut recipe.config;
        match axis {
            0 => c.extraction.schema.push(' '),
            1 => c.compiler_limits.max_transitions -= 1,
            2 => c.source_limits.index.max_build_steps -= 1,
            3 => c.options.specification.claims[0].prefix.push('!'),
            4 => c.options.specification.judge_policy.minimum_candidate_weight_ppm += 1,
            5 => c.options.limits.max_output_bytes -= 1,
            6 => c.judge_planning.per_head.max_projected_logits -= 1,
            7 => c.extraction_limits.mapping.mapping.chunks.max_chunk_bytes += 1,
            8 => c.extraction_limits.mapping.mapping.reduction.max_task_calls -= 1,
            9 => c.extraction_limits.mapping.mapping.max_mask_visits -= 1,
            10 => c.extraction_limits.mapping.verification.max_scan_steps -= 1,
            11 => c.extraction_limits.reconciliation.max_properties -= 1,
            12 => c.extraction_limits.reconciliation.max_json_bytes -= 1,
            13 => c.review_limits.chunks.max_tokenizer_calls -= 1,
            14 => c.review_limits.aggregation.minimum_classified_coverage_ppm -= 1,
            15 => c.review_limits.max_model_work.projected_logits -= 1,
            16 => c.work.max_verification.max_scan_steps -= 1,
            _ => c.options.max_model_work.projections.multiply_accumulates -= 1,
        }
        assert_eq!(baseline.binding.compare(&freeze(&p, declared).binding),
            Err(JobError::Mismatch(MismatchField::Recipe)), "setting {axis}");
    }
}

#[test]
fn compact_invocation_policy_is_authenticated_but_is_not_a_new_native_lifetime_budget() {
    let mut compact = config();
    compact.encoding = UntrustedEncoding::SafeBpeV1(SafeBpeLimits {
        max_input_bytes: 65536, max_output_tokens: 65536,
        max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    compact.encoding_work_limits = Some(SafeBpeWorkLimits { max_input_bytes: 1 << 24,
        max_output_tokens: 1 << 24, max_pair_checks: 1 << 32, max_pair_bytes: 1 << 36 });
    let p = factory(compact.clone()).unwrap(); let declared = limits(p.config());
    let baseline = freeze(&p, declared);
    let reopened = factory(compact.clone()).unwrap();
    baseline.binding.compare(&freeze(&reopened, declared).binding).unwrap();
    assert_eq!(canonjson::canonical_bytes(p.job_recipe()).unwrap(),
        canonjson::canonical_bytes(reopened.job_recipe()).unwrap());
    for axis in 0..4 {
        let mut changed = compact.clone(); let total = changed.encoding_work_limits.as_mut().unwrap();
        match axis { 0 => total.max_input_bytes -= 1, 1 => total.max_output_tokens -= 1,
            2 => total.max_pair_checks -= 1, _ => total.max_pair_bytes -= 1 }
        let changed = factory(changed).unwrap();
        assert!(baseline.binding.compare(&freeze(&changed, declared).binding).is_err());
        assert_eq!(limits(changed.config()).max_work, declared.max_work);
    }
    let mut invalid = config(); invalid.encoding_work_limits = compact.encoding_work_limits;
    assert!(factory(invalid).is_err());
}

#[test]
fn original_document_envelopes_cannot_replace_fixed_task_policy() {
    let text = "Café 上海: exact original document".to_owned();
    let accepted = shared_document(BatchDocument { id: "doc".into(), text: text.clone(), task_args: None }).unwrap();
    assert_eq!(accepted.text, text); assert!(accepted.task_args.is_none());
    assert!(shared_document(BatchDocument { id: "doc".into(), text, task_args: Some(()) }).is_err());
}
