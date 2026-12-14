//! One-shot candidate CLI on the existing process resource host.
pub(super) mod source_tasks;
pub(super) mod batch_tasks;
pub(super) mod scored_tasks;
pub(super) mod scored_documents;
pub(super) mod sentiment_map;
pub(super) mod sampled_sentiment;
pub(super) mod question_corpus;
pub(super) mod summary_corpus;
pub(super) mod source_document_corpus;
pub(super) mod classify_map;
pub(super) mod extraction;
pub(super) mod semantic;
pub(super) mod source_semantic;
pub(super) mod map_tasks;
pub(super) mod judgment;
pub(super) mod faithfulness_map;
pub(super) mod redaction;
pub(super) mod resolution;
pub(super) mod streaming;
pub(super) mod text_batch;
pub(super) mod text_samples;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(super) mod owned_jobs;
use std::{fs::File, time::{Duration, Instant}};
use super::*;
use crate::{NlpEngine, MemoryClass,
    execution_identity::{ExecutionIdentity, NumericsProfile, Sha256Digest, ThinkingMode, ToolMode},
    hosted::{CancellationToken, LoadLimits, NativeLimits, RunLimits},
    native_engine::{artifact_bridge::{ArtifactIdentity, ArtifactLoadBudget,
        CheckedArtifactSource, CurrentCandidateArtifactSource},
        strict_int8::STRICT_INT8_EXECUTION},
    tasks::{chat::{ChatLimits, ChatRequest, GenerateRequest, quantized::Int8ChatPlanner}, ir::TaskBudget},
    tokenizer::pinned_controls};

pub(super) fn execute(task: Task, args: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let encoding = args.input_encoding_policy(limits)?;
    // The same owned startup path serves buffered text, streams and source
    // tasks. Its preparation charge outlives checked metadata and all staging.
    let session = source_tasks::Session::new(&args, limits)?;
    let text = session.read(&args.input, input, args.max_input_bytes)?;
    let messages = match task {
        Task::Chat => Some(parse_messages(&text, args.max_input_bytes)?),
        Task::Generate => None,
    };
    let facts = session.facts(&args)?;
    let prepared = streaming::prepare(&args, limits, text, messages, &facts, &mut session.control())?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(execute_chat(&session.engine, &model, prepared, 1,
            session.native(&args)?, &args, cancellation)?)
    } else {
        let native = session.native(&args)?;
        let kernel = crate::native_engine::simd::config::process_kernel();
        let result = match args.policy.prefill()? {
            None => session.engine.execute_int8_chat_with_threads(&model, prepared, 1,
                native, SAMPLER_BYTES, kernel, limits.compute.threads, cancellation),
            Some(prefill) => session.engine.execute_int8_chat_layer_major_with_threads(&model, prepared, 1,
                native, SAMPLER_BYTES, kernel, limits.compute.threads, prefill, cancellation),
        };
        compute::Completion::Team(result.map_err(CandidateError::from)?)
    };
    session.remaining()?;
    let response = CandidateResponse { schema_version: 1,
        scope: "real-artifact-current-candidate", evidence: "non_authoritative",
        model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256,
        logical_model_sha256: &facts.logical_model_sha256, quant_recipe: &facts.recipe_id,
        output: result.result() };
    // Keep both the hosted output charge and preparation/staging charge alive
    // until serialization, external delivery and flush have actually finished.
    let response = compute::Response { response: &response, compute: result.compute() };
    let response = input_encoding::Response { response: &response,
        input_encoding: input_encoding::reported_policy(&encoding) };
    publish_checked(&response, limits.result_bytes + 4096, output, &|| session.remaining().map(|_| ()))
}

/// Buffered and corpus requests use one explicit strategy choice. No retry or
/// fallback can hide a grouped execution failure or evade scratch admission.
pub(super) fn execute_chat(engine: &NlpEngine, model: &crate::hosted::ResidentInt8,
    prepared: crate::tasks::chat::quantized::PreparedInt8Chat, request_seq: u64,
    native: NativeLimits, args: &CandidateArgs, cancellation: CancellationToken)
    -> Result<crate::hosted::HostedOutput<crate::tasks::chat::quantized::Int8ChatResult>, CandidateError> {
    // Shared corpus helpers must never silently discard a selected team.
    if args.compute.threads() != 1 { return Err(CandidateError::Arguments); }
    match args.policy.prefill()? {
        Some(prefill) => engine.execute_int8_chat_layer_major(model, prepared, request_seq,
            native, SAMPLER_BYTES, prefill, cancellation),
        None => engine.execute_int8_chat(model, prepared, request_seq, native, SAMPLER_BYTES, cancellation),
    }.map_err(CandidateError::from)
}

#[derive(Serialize)]
struct CandidateResponse<'a, T: Serialize> {
    schema_version: u32,
    scope: &'static str,
    evidence: &'static str,
    model_id: &'a str,
    source_revision: &'a str,
    source_root_sha256: &'a str,
    logical_model_sha256: &'a str,
    quant_recipe: &'a str,
    output: &'a T,
}

/// Model facts come from the checked file, never from a fabricated fixture or
/// an arbitrary user identity. The planner replaces all uncompiled task,
/// prompt, schema, template and policy fields before the identity is admitted.
/// No candidate identity is offered as a release receipt or cache certificate.
fn candidate_identity(facts: &ArtifactIdentity) -> Result<ExecutionIdentity, CandidateError> {
    if facts.model_id != "Nanbeige4.2-3B"
        || facts.revision != "f56ec5a9650268aa098496734743c25ea778bd2d"
        || facts.recipe_id.is_empty() || facts.recipe_id.len() > 256
    { return Err(CandidateError::Identity); }
    let logical_model_digest = Sha256Digest::from_hex(&facts.logical_model_sha256)
        .map_err(|_| CandidateError::Identity)?;
    Sha256Digest::from_hex(&facts.source_root_sha256).map_err(|_| CandidateError::Identity)?;
    let absent = Sha256Digest::of_bytes(b"null");
    // This route has no native sidecars. Bind the actual portable layout and
    // empty sidecar set, NOT a made-up artifact or native-cache checksum.
    let packing = canonjson::canonical_bytes(&("current-candidate-portable-int8-v1", Vec::<String>::new()))
        .map_err(|_| CandidateError::Identity)?;
    ExecutionIdentity::new(ExecutionIdentity {
        schema_version: 1, source_revision: facts.revision.clone(), logical_model_digest,
        artifact_format: "fnlpq-current-candidate-v1".to_owned(), quant_recipe: facts.recipe_id.clone(),
        packing_set_digest: Sha256Digest::of_bytes(&packing), tokenizer_digest: absent,
        template_digest: absent, task_spec: "uncompiled-candidate-chat".to_owned(),
        taskir_digest: absent, prompt_digest: absent, grammar_compiler_version: "none".to_owned(),
        schema_digest: absent, numerics_profile: NumericsProfile::StrictQuantized { version: 1 },
        kv_dtype: "bf16".to_owned(), sampler_version: "uncompiled".to_owned(),
        thinking_mode: ThinkingMode::Disabled, tool_mode: ToolMode::None,
        calibration_digest: absent, decision_policy_digest: absent,
        backend_semantic_version: STRICT_INT8_EXECUTION.to_owned(), host_class: None, compiler_identity: None,
    }).map_err(|_| CandidateError::Identity)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configured_process_envelope_matches_the_admitted_team_width() {
        for width in ["1", "2", "7"] {
            let args = super::super::tests::args(&["--compute-threads", width]);
            let limits = args.validate().unwrap();
            let config = compute::resource_config(limits);
            assert_eq!(config.runtime_workers, 1); assert_eq!(config.max_blocking_coordinators, 1);
            assert_eq!(config.scoped_cpu_children_per_coordinator, limits.compute.threads - 1);
            assert_eq!(config.thread_ceiling, limits.compute.threads + 1);
        }
    }
    fn facts() -> ArtifactIdentity {
        ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
            revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
            recipe_id: "metadata-only-unit-fixture".to_owned(),
            source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
    }
    #[test]
    fn candidate_identity_keeps_actual_model_facts_and_explicit_nonrelease_format() {
        let facts = facts(); let identity = candidate_identity(&facts).unwrap();
        assert_eq!(identity.source_revision, facts.revision);
        assert_eq!(identity.quant_recipe, facts.recipe_id);
        assert_eq!(identity.logical_model_digest.to_hex(), facts.logical_model_sha256);
        assert_eq!(identity.numerics_profile, NumericsProfile::StrictQuantized { version: 1 });
        assert_eq!(identity.backend_semantic_version, STRICT_INT8_EXECUTION);
        assert!(identity.artifact_format.contains("current-candidate"));
        assert_eq!(identity.thinking_mode, ThinkingMode::Disabled);
        assert_eq!(identity.tool_mode, ToolMode::None);
    }
    #[test]
    fn malformed_or_different_model_facts_never_get_an_identity() {
        for axis in 0..5 {
            let mut changed = facts();
            match axis { 0 => changed.model_id = "other".to_owned(),
                1 => changed.revision = "other".to_owned(), 2 => changed.recipe_id.clear(),
                3 => changed.logical_model_sha256 = "invalid".to_owned(),
                _ => changed.source_root_sha256 = "invalid".to_owned() }
            assert!(candidate_identity(&changed).is_err());
        }
    }
    #[test]
    fn buffered_encoding_provenance_is_complete_and_byte_default_is_unchanged() {
        let facts = facts();
        // A framing-only value, deliberately not a fabricated native result.
        let output = serde_json::json!({"framing_fixture": true});
        let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
            evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
            source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
            quant_recipe: &facts.recipe_id, output: &output };
        let original = serde_json::to_vec(&response).unwrap();
        for extra in [vec![], vec!["--input-encoding", "byte-fallback"], vec!["--input-encoding", "safe-bpe-v1"]] {
            let args = super::super::tests::args(&extra); let limits = args.validate().unwrap();
            let policy = args.input_encoding_policy(limits).unwrap();
            let wrapped = input_encoding::Response { response: &response,
                input_encoding: input_encoding::reported_policy(&policy) };
            let bytes = serde_json::to_vec(&wrapped).unwrap();
            if wrapped.input_encoding.is_none() { assert_eq!(bytes, original); }
            else {
                let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["input_encoding"], serde_json::to_value(&policy).unwrap());
                assert_eq!(value["output"], output);
                assert!(bytes.len() < original.len() + 4096);
                assert!(value.get("prompt_digest").is_none());
            }
        }
    }
    #[test]
    fn real_pinned_planner_replaces_uncompiled_fields_before_admission() {
        let args = super::super::tests::args(&[]);
        let limits = args.validate().unwrap();
        let base = candidate_identity(&facts()).unwrap();
        let controls = pinned_controls::pinned().unwrap();
        let eos = 166_101;
        let budget = TaskBudget { max_input_tokens: limits.max_prompt_tokens as u32,
            max_output_tokens: args.max_new_tokens as u32, max_output_bytes: limits.result_bytes as u64,
            max_grammar_states: 1, max_kv_bytes: limits.kv_bytes };
        let planner = Int8ChatPlanner::pinned(controls.template_controls(), eos, base.clone(), budget,
            ChatLimits { generation: args.generation_limits(limits), ..ChatLimits::default() }).unwrap();
        let plan = planner.plan_generate(&GenerateRequest { item_id: "cli".to_owned(), sample_index: 0,
            prompt: "é <tool_call> <|im_start|> 上海".to_owned(), generation: args.options(eos).unwrap(), budget }).unwrap();
        let identity = plan.execution_identity();
        assert_ne!(identity.task_spec, base.task_spec);
        assert_ne!(identity.sampler_version, base.sampler_version);
        for (compiled, uncompiled) in [(identity.tokenizer_digest, base.tokenizer_digest),
            (identity.template_digest, base.template_digest), (identity.prompt_digest, base.prompt_digest),
            (identity.taskir_digest, base.taskir_digest), (identity.decision_policy_digest, base.decision_policy_digest)] {
            assert_ne!(compiled, uncompiled);
        }
        assert!(plan.planned_work().forward_positions <= args.context_tokens as u64);
    }
}
