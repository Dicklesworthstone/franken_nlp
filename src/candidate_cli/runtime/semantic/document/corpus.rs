//! Complete pre-IO admission and one resident long-document semantic stream.
use super::*;
use std::io::{BufRead, BufReader};
use crate::{
    batch::extract::{quantized::long::object::Int8ObjectExtractionPlanner,
        semantic::int8::document::Int8SemanticObjectDocumentBatchPlanner},
    candidate_cli::{batch::{CandidateWriter, IO_BUFFER_BYTES}, semantic::{self as semantic_cli,
        document::corpus::{self as command, BatchCommand, BatchEnvelope}}, stream::Failure},
    hosted::corpus::{CorpusLimits, semantic::document::{Int8SemanticObjectDocumentCorpusRequirements,
        int8_semantic_object_document_corpus_requirements}},
    tasks::extract::semantic::int8::document::INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION,
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};
use super::super::corpus::{batch_failure, cancelled};

pub(in crate::candidate_cli) fn execute<R: Read + Send + 'static, W: Write + Send + 'static>(
    command: BatchCommand, args: CandidateArgs, limits: Limits, mut input: R, output: W)
    -> Result<(), Failure> {
    let (_, actual_limits) = command.validate().map_err(semantic_cli::population_failure)?;
    let source = &command.document.source;
    let prefill = source.prefill().map_err(semantic_cli::population_failure)?;
    if actual_limits != limits || args.compute != source.compute
        || limits.compute != source.compute.admit_prefill(prefill).map_err(semantic_cli::population_failure)? {
        return Err(Failure::usage("semantic_object_batch_schedule_admission"));
    }
    let session = Session::new_with_prefill(&args, limits, prefill).map_err(semantic_cli::population_failure)?;
    let options = semantic_cli::parse_options(&session.read(&source.semantic_options,
        &mut input, semantic_cli::OPTIONS_BYTES).map_err(semantic_cli::population_failure)?)
        .map_err(semantic_cli::population_failure)?;
    let envelope = command.policy_limits(&args, limits, &options).map_err(semantic_cli::population_failure)?;
    let encoding = source.encoding_policy().map_err(semantic_cli::population_failure)?;
    let (host, transport) = host_limits(&session, &args, &command, limits, &options, envelope)
        .map_err(semantic_cli::population_failure)?;
    let quote = requirements(&command, limits, &options, envelope, host, transport, prefill)?;
    let caller_extra = RootObjectSchema::workspace_bytes(host.compiler).map_err(root_error)
        .and_then(|bytes| bytes.checked_add(envelope.io_bytes).ok_or(CandidateError::Memory))
        .map_err(semantic_cli::population_failure)?;
    admit_memory(&args, limits, quote, prefill, caller_extra).map_err(semantic_cli::population_failure)?;
    let lease = session.engine.resources().acquire_lease();
    let _caller_storage = lease.reserve(MemoryClass::JobBuffers, caller_extra)
        .map_err(|_| semantic_cli::population_failure(CandidateError::Memory))?
        .commit().map_err(|_| semantic_cli::population_failure(CandidateError::Memory))?;

    // Only the bounded fixed options were opened before the complete compiler,
    // review, transport, native and output peaks were admitted. No placeholder
    // source can stand in for actual per-record source-grounding authority.
    let schema = session.read(&source.schema, &mut input, extract::SCHEMA_BYTES)
        .map_err(semantic_cli::population_failure)?;
    let request = source_request(source, &options, schema, source.host.task_budget(limits),
        envelope.extraction, &mut session.control()).map_err(semantic_cli::population_failure)?;
    session.remaining().map_err(semantic_cli::population_failure)?;
    let facts = session.facts(&args).map_err(semantic_cli::population_failure)?;
    let planner = planner(&facts, source, limits, request, options.clone(), envelope)?;
    let actual = check_factory(&command, limits, &options, envelope, host, transport, prefill, &planner)?;
    if actual != quote { return Err(Failure::usage("semantic_object_batch_quote_mismatch")); }
    admit_memory(&args, limits, actual, prefill, caller_extra).map_err(semantic_cli::population_failure)?;
    let vocabulary = crate::candidate_cli::runtime::extraction::vocabulary()
        .map_err(semantic_cli::population_failure)?;
    session.remaining().map_err(semantic_cli::population_failure)?;
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone()).map_err(semantic_cli::population_failure)?;
    let provenance = Provenance {
        protocol: command::PROTOCOL, schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", task: "extract-semantic-map",
        execution: INT8_SEMANTIC_OBJECT_DOCUMENT_EXECUTION,
        same_model_correlated: true, calibration: "experimental_uncalibrated_diagnostic_only",
        model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, compute_threads: (limits.compute.threads > 1).then_some(limits.compute.threads),
        prefill_rows: prefill.map(|p| p.max_batch_rows),
        input_encoding: input_encoding::reported_policy(&encoding),
        invocation_encoding_work_limits: envelope.encoding_work_limits,
    };
    let writer = CandidateWriter::new(output, &provenance, envelope.transport.max_output_line_bytes,
        envelope.output_bytes).map_err(semantic_cli::population_failure)?;
    let reader: Box<dyn BufRead + Send> = if source.input.as_os_str() == "-" {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES, input))
    } else {
        Box::new(BufReader::with_capacity(IO_BUFFER_BYTES,
            crate::local_io::open_document(&source.input).map_err(|_| Failure {
                exit: ErrorCode::InputDecodeOrParse, code: "semantic_object_batch_input", cancellation: None })?))
    };
    let (host, transport) = host_limits(&session, &args, &command, limits, &options, envelope)
        .map_err(semantic_cli::population_failure)?;
    let team = (limits.compute.threads > 1).then(||
        (crate::native_engine::simd::config::process_kernel(), limits.compute.threads));
    let summary = session.engine.corpus_int8_semantic_object_documents_scheduled(&model, planner, vocabulary,
        host, transport, prefill, team, reader, writer, cancellation.clone()).map_err(host_failure)?;
    if let Some(cause) = cancellation.cause() { return Err(cancelled(cause)); }
    session.remaining().map_err(semantic_cli::population_failure)?;
    command::completed(summary)
}

fn host_limits(session: &Session, args: &CandidateArgs,
    command: &BatchCommand, limits: Limits, options: &Int8SemanticOptions, envelope: BatchEnvelope)
    -> Result<(Int8SemanticObjectDocumentHostLimits, CorpusLimits), CandidateError> {
    let source = &command.document.source;
    let native = session.native(args)?;
    Ok((Int8SemanticObjectDocumentHostLimits {
        native, compiler: extract::compiler(&source.host), source: source.host.planning().source,
        extraction: envelope.extraction, judge_planning: semantic_cli::judge_limits(options), review: envelope.review,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.document.reduction_reserve_bytes()?,
    }, CorpusLimits { native, transport: envelope.transport,
        preparation_reserve_bytes: limits.preparation_bytes, io_reserve_bytes: envelope.io_bytes }))
}

fn requirements(command: &BatchCommand, limits: Limits, options: &Int8SemanticOptions,
    envelope: BatchEnvelope, host: Int8SemanticObjectDocumentHostLimits, transport: CorpusLimits,
    prefill: Option<Int8PrefillLimits>) -> Result<Int8SemanticObjectDocumentCorpusRequirements, Failure> {
    int8_semantic_object_document_corpus_requirements(command.document.source.host.task_budget(limits),
        options, &command.document.source.encoding_policy().map_err(semantic_cli::population_failure)?,
        envelope.encoding_work_limits, host, envelope.native, transport, prefill,
        (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_failure)
}

pub(in crate::candidate_cli) fn planner(facts: &ArtifactIdentity, source: &SemanticCommand, limits: Limits,
    request: ExtractionBatchArgs, options: Int8SemanticOptions, envelope: BatchEnvelope)
    -> Result<Arc<Int8SemanticObjectDocumentBatchPlanner>, Failure> {
    let encoding = source.encoding_policy().map_err(semantic_cli::population_failure)?;
    let extraction = crate::candidate_cli::runtime::extraction::planner(facts, &source.host, limits, None)
        .map_err(semantic_cli::population_failure)?;
    let extraction = Int8ObjectExtractionPlanner::new(extraction)
        .map_err(|error| semantic_cli::population_failure(extraction_map_error(error)))?;
    let extraction = match (&encoding, envelope.encoding_work_limits) {
        (UntrustedEncoding::ByteFallback, None) => extraction,
        (UntrustedEncoding::SafeBpeV1(_), Some(total)) =>
            extraction.with_map_document_encoding(encoding.clone(), total).map_err(batch_failure)?,
        _ => return Err(Failure::usage("semantic_object_batch_encoding_binding")),
    };
    let registry = pinned_controls::pinned().map_err(|_| semantic_cli::population_failure(CandidateError::Identity))?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id).ok_or_else(|| semantic_cli::population_failure(CandidateError::Identity))?;
    let judge = Arc::new(JudgePlanner::pinned(controls, eos)
        .map_err(|_| semantic_cli::population_failure(CandidateError::Planning))?
        .with_document_encoding(encoding).map_err(|_| semantic_cli::population_failure(CandidateError::Planning))?);
    let mut identity = extraction.base_execution_identity().clone();
    identity.task_spec = "judge-v1".to_owned();
    identity.tokenizer_digest = judge.tokenizer_digest();
    identity.template_digest = *judge.template_digest();
    let planning = semantic_cli::judge_limits(&options);
    Int8SemanticObjectDocumentBatchPlanner::new(extraction, request, judge, identity, planning,
        options, envelope.extraction, envelope.review, envelope.native).map(Arc::new).map_err(batch_failure)
}

fn check_factory(command: &BatchCommand, limits: Limits, options: &Int8SemanticOptions,
    envelope: BatchEnvelope, host: Int8SemanticObjectDocumentHostLimits, transport: CorpusLimits,
    prefill: Option<Int8PrefillLimits>, planner: &Int8SemanticObjectDocumentBatchPlanner)
    -> Result<Int8SemanticObjectDocumentCorpusRequirements, Failure> {
    let selected = command.document.source.encoding_policy().map_err(semantic_cli::population_failure)?;
    let actual = planner.limits(); let expected = envelope.native;
    let expected_workspace = match &selected {
        UntrustedEncoding::ByteFallback => 0,
        UntrustedEncoding::SafeBpeV1(call) => call.requirements()
            .map_err(|_| Failure::usage("semantic_object_batch_encoding_quote"))?.workspace_bytes
            .checked_add(1024).ok_or_else(|| Failure::usage("semantic_object_batch_encoding_quote"))?,
    };
    if planner.document_encoding() != &selected || planner.encoding_work_limits() != envelope.encoding_work_limits
        || planner.encoding_workspace_bytes().map_err(batch_failure)? != expected_workspace
        || planner.extraction_budget() != command.document.source.host.task_budget(limits)
        || planner.judge_budget() != options.specification.judge_budget || planner.semantic_limits() != options.limits
        || planner.max_result_bytes() != options.limits.max_output_bytes
        || actual.max_model_work != expected.max_model_work || actual.max_mask_node_visits != expected.max_mask_node_visits
        || actual.max_verification != expected.max_verification
        || canonjson::canonical_bytes(planner.options()).map_err(|_| Failure::usage("semantic_object_batch_options_binding"))?
            != canonjson::canonical_bytes(options).map_err(|_| Failure::usage("semantic_object_batch_options_binding"))? {
        return Err(Failure::usage("semantic_object_batch_factory_mismatch"));
    }
    int8_semantic_object_document_corpus_requirements(planner.extraction_budget(), planner.options(),
        planner.document_encoding(), planner.encoding_work_limits(), host, planner.limits(), transport, prefill,
        (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_failure)
}

pub(in crate::candidate_cli) fn minimum_memory(args: &CandidateArgs, limits: Limits,
    quote: Int8SemanticObjectDocumentCorpusRequirements, prefill: Option<Int8PrefillLimits>, caller_extra: u64)
    -> Result<u64, CandidateError> {
    let native = Int8MemoryRequirement::for_context(args.context_tokens).map_err(|_| CandidateError::Arguments)?;
    let extra = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    let coordinator = native.rope_bytes.checked_add(native.scratch_payload_bound)
        .and_then(|n| n.checked_add(64 * MIB)).and_then(|n| n.checked_add(extra)).ok_or(CandidateError::Arguments)?;
    if quote.native != native || quote.native_workspace_bytes < coordinator
        || quote.team_workspace_bytes != limits.compute.workspace_bytes
        || limits.compute != args.compute.admit_prefill(prefill)?
        || quote.input_bytes < quote.preparation_bytes || quote.preparation_bytes < limits.preparation_bytes {
        return Err(CandidateError::Arguments);
    }
    let sum = |values: &[u64]| values.iter().try_fold(0_u64,
        |total, &bytes| total.checked_add(bytes).ok_or(CandidateError::Arguments));
    let loading = sum(&[limits.weight_bytes, 192 * MIB, 64 * 1024, 65_536])?;
    let execution = sum(&[limits.weight_bytes, 192 * MIB,
        quote.total_bytes().map_err(|_| CandidateError::Arguments)?, 65_536])?;
    sum(&[limits.preparation_bytes, caller_extra, loading.max(execution)])
}
fn admit_memory(args: &CandidateArgs, limits: Limits, quote: Int8SemanticObjectDocumentCorpusRequirements,
    prefill: Option<Int8PrefillLimits>, caller_extra: u64) -> Result<(), CandidateError> {
    if minimum_memory(args, limits, quote, prefill, caller_extra)? > limits.memory_bytes {
        return Err(CandidateError::Memory);
    }
    Ok(())
}

pub(in crate::candidate_cli) fn host_failure(error: HostedError) -> Failure {
    match error {
        HostedError::BatchSetup(fault) => batch_failure(fault),
        HostedError::Batch(error) => batch_failure(error.fault),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_failure(*error),
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    let mut failure = host_failure(*error); failure.cancellation = Some(stop.kind); return failure;
                }
            }
            cancelled(stop.kind)
        }
        error => semantic_cli::population_failure(super::host_error(error)),
    }
}

#[derive(Serialize)]
struct Provenance<'a> {
    protocol: &'static str, schema_version: u32, scope: &'static str, evidence: &'static str,
    task: &'static str, execution: &'static str, same_model_correlated: bool, calibration: &'static str,
    model_id: &'a str, source_revision: &'a str, source_root_sha256: &'a str,
    logical_model_sha256: &'a str, quant_recipe: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    compute_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invocation_encoding_work_limits: Option<SafeBpeWorkLimits>,
}

#[cfg(test)] mod tests;
