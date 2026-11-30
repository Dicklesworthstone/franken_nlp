//! Complete-document redaction streams on one charged resident INT4 model.
use super::*;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
mod jobs;
use std::io::{BufRead, Write};
use crate::{
    batch::{self as stream, BatchCode, BatchItemFailure, BatchSummary},
    grammar::mask::MaskWorkLimits,
    hosted::corpus::{CorpusLimits, RedactionCorpusConfig},
    native_engine::lmhead::NANBEIGE_VOCAB_SIZE,
    tasks::redact::grouped_int4::corpus::{self as document_batch,
        Int4DocumentRedactionBatchConfig, Int4RedactionAdmission, Int4RedactionBatchAdmission,
        NativeInt4DocumentRedactionBatch},
    tasks::{redact::grouped_int4::long::INT4_LONG_REDACTION_COHORT_ENVELOPE_BYTES,
        source_planning::grouped_int4::long::cohort::{Int4SourceMapCohortBudget,
            Int4SourceMapCohortRequirement}},
};

struct Preparation {
    planner: Arc<SourceTaskPlanner>,
    vocabulary: Arc<ExtractionVocabulary>,
    config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
    secret: Option<RedactionPseudonyms>,
}
struct CorpusInput<R, W> {
    preparation: Option<Preparation>,
    reader: R,
    writer: W,
}

/// Retain private preparation and the charged stream owner through physical
/// join and the final write. Field order releases owned buffers before charge.
struct DeferredRedactionStream<R, W> {
    completion: stream::deferred::DeferredCompletion,
    planner: Arc<SourceTaskPlanner>,
    vocabulary: Arc<ExtractionVocabulary>,
    secret: Option<RedactionPseudonyms>,
    input: Charged<CorpusInput<R, W>>,
    lease: EngineLease,
}

impl NlpEngine {
    /// Reuse one model, native allocation and immutable full256 key scope for
    /// the complete ordered stream. Every item may span multiple NER contexts
    /// and receives its own transactional edit and fresh transformed-text scan.
    /// Whole-stream work authority never renews at documents or flush epochs.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int4_redact_documents<R, W>(&self, model: &ResidentInt4,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
        pseudonyms: Option<RedactionPseudonyms>, limits: CorpusLimits, kernel: PackedInt4Kernel,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.batch_int4_redact_documents_for_schedule(model, planner, vocabulary, config,
            pseudonyms, limits, kernel, reader, writer, cancellation, false, None, None)
    }

    /// Bound the prompt workspace once for every original and freshly edited
    /// source chunk, without changing document commits or corpus allowances.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int4_redact_documents_layer_major<R, W>(&self, model: &ResidentInt4,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
        pseudonyms: Option<RedactionPseudonyms>, limits: CorpusLimits, kernel: PackedInt4Kernel,
        prefill: Int4PrefillLimits, reader: R, writer: W, cancellation: CancellationToken)
        -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.batch_int4_redact_documents_for_schedule(model, planner, vocabulary, config,
            pseudonyms, limits, kernel, reader, writer, cancellation, false, None, Some(prefill))
    }

    /// Reuse one fixed numerical row team across every document and both NER
    /// detection stages. The full256 key scope, original-source rules, edit
    /// transactions and all work allowances match the serial stream. Complete
    /// success is published only after physical join under the same deadline.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int4_redact_documents_with_threads<R, W>(&self, model: &ResidentInt4,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
        pseudonyms: Option<RedactionPseudonyms>, limits: CorpusLimits, kernel: PackedInt4Kernel,
        compute_threads: usize, reader: R, writer: W, cancellation: CancellationToken)
        -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.batch_int4_redact_documents_for_schedule(model, planner, vocabulary, config,
            pseudonyms, limits, kernel, reader, writer, cancellation, false, Some(compute_threads), None)
    }

    /// Keep one batch-capable row team across bounded original and edited
    /// prompts. The terminal frame remains deferred until every worker joins.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int4_redact_documents_layer_major_with_threads<R, W>(&self, model: &ResidentInt4,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
        pseudonyms: Option<RedactionPseudonyms>, limits: CorpusLimits, kernel: PackedInt4Kernel,
        compute_threads: usize, prefill: Int4PrefillLimits, reader: R, writer: W,
        cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.batch_int4_redact_documents_for_schedule(model, planner, vocabulary, config,
            pseudonyms, limits, kernel, reader, writer, cancellation, false, Some(compute_threads), Some(prefill))
    }

    /// Stream ordered documents with native chunk cohorts in both detection
    /// stages. The full declared window is admitted once and reused after each
    /// stage drains; the edited document is freshly partitioned and verified.
    /// Per-chunk KV, semantic output and whole-attempt work remain unchanged.
    /// An oversized window is refused, never reduced or switched to serial.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int4_redact_documents_cohorts<R, W>(&self, model: &ResidentInt4,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
        pseudonyms: Option<RedactionPseudonyms>, limits: CorpusLimits, kernel: PackedInt4Kernel,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.batch_int4_redact_documents_for_schedule(model, planner, vocabulary, config,
            pseudonyms, limits, kernel, reader, writer, cancellation, true, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_int4_redact_documents_for_schedule<R, W>(&self, model: &ResidentInt4,
        planner: Arc<SourceTaskPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        config: RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
        pseudonyms: Option<RedactionPseudonyms>, limits: CorpusLimits, kernel: PackedInt4Kernel,
        reader: R, writer: W, cancellation: CancellationToken, cohorts: bool,
        compute_threads: Option<usize>, prefill: Option<Int4PrefillLimits>) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        match compute_threads {
            Some(width) => dispatch::preflight_int4_team(self, limits.native.run, width)?,
            None => dispatch::preflight(self, limits.native.run)?,
        }
        if !Arc::ptr_eq(self.resources(), model.resources()) { return Err(HostedError::ResourceDomain); }
        redact_task::check_model(&config.batch.ner_identity, model.model_identity()).map_err(redaction_error)?;
        check_team_schedule(compute_threads, cohorts, config.batch.detector.mapping.reduction.map_batch_chunks, prefill)?;
        if let Some(prefill) = prefill {
            document_batch::check_prefill(&config.batch, prefill).map_err(HostedError::BatchSetup)?;
        }
        if cohorts {
            document_batch::check_cohort_configuration(&planner, &config.batch, model.model_identity(),
                limits.native.context_tokens).map_err(HostedError::BatchSetup)?;
        } else {
            document_batch::check_configuration(&planner, &config.batch, model.model_identity())
                .map_err(HostedError::BatchSetup)?;
        }
        let width = model.model_identity().group_width();
        let required = corpus_requirements(&config, limits, width, pseudonyms.as_ref(), cohorts)?
            .with_document_encoding(&planner)?.with_prefill(prefill)?;
        check_team_workspace(compute_threads, width, prefill, required.input_bytes,
            required.native.kv_bytes, required.workspace_bytes)?;
        let lease = self.resources().acquire_lease();
        let input = allocate(Pending::reserve(&lease, MemoryClass::JobBuffers, required.input_bytes)?,
            || Ok(CorpusInput { preparation: Some(Preparation { planner, vocabulary, config, secret: pseudonyms }),
                reader, writer }))?;
        let kv = Pending::reserve(&lease, MemoryClass::KvPages, required.native.kv_bytes)?;
        let workspace = Pending::reserve(&lease, MemoryClass::ActivationScratch,
            required.workspace_bytes)?;
        let model = model.clone();
        match compute_threads {
        None => dispatch::run(self, limits.native.run, cancellation, move |control| {
            let mut input = input;
            checkpoint(control)?;
            let Preparation { planner, vocabulary, config, secret } =
                input.value.preparation.take().ok_or(HostedError::CompletionMissing)?;
            // One scope, checked before native allocation or the first IO.
            // No secret reread, key generation or policy change at a flush.
            let context = pseudonym_context(secret.as_ref(), &config.batch.request)?;
            let admission = DocumentAdmission {
                lease: &lease, model: model.model_identity(),
                fixed: FixedItem::new(&config.batch, width, required.native.kv_bytes,
                    limits.transport.max_output_line_bytes as u64),
            };
            let result = if let Some(quote) = required.cohort {
                let result = {
                    let mut processor = NativeInt4DocumentRedactionBatch::new_cohorts(&planner, config.batch,
                        &model.inner.loaded.value, &vocabulary, context.as_ref(),
                        native_cohort_budget(quote, limits.native.context_tokens), kernel, admission)
                        .map_err(HostedError::BatchSetup)?;
                    stream::run_ndjson(&mut input.value.reader, &mut input.value.writer,
                        &mut processor, limits.transport, control).map_err(HostedError::Batch)
                };
                // The concrete backend owns and drains its exact-sized native
                // windows. Keep the full peak charged through stream delivery;
                // no unused scalar engine coexists with those windows.
                drop(workspace); drop(kv);
                result
            } else {
                let mut engine = allocate_native(kv, workspace, || {
                    StrictInt4Engine::new(&model.inner.loaded.value, limits.native.context_tokens, Int4MemoryBudget {
                        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
                        max_scratch_payload_bytes: required.native.scratch_payload_bound,
                    }).map(|engine| engine.with_kernel(kernel)).map_err(native_error)
                })?;
                let result = {
                    let mut processor = match prefill {
                        None => NativeInt4DocumentRedactionBatch::new(&planner, config.batch,
                            &mut engine.value, &vocabulary, context.as_ref(), admission),
                        Some(prefill) => NativeInt4DocumentRedactionBatch::new_layer_major(&planner, config.batch,
                            &mut engine.value, &vocabulary, context.as_ref(), admission, prefill),
                    }.map_err(HostedError::BatchSetup)?;
                    stream::run_ndjson(&mut input.value.reader, &mut input.value.writer,
                        &mut processor, limits.transport, control).map_err(HostedError::Batch)
                };
                drop(engine);
                result
            };
            drop(context);
            drop(secret);
            drop(vocabulary);
            drop(planner);
            drop(input); // Owned reader/writer and preparation before their charge.
            drop(lease);
            result
        }),
        Some(threads) => dispatch::run_int4_prefill_team_with_finalize(self, limits.native.run, cancellation,
            model, threads, kernel, prefill.map_or(1, |limits| limits.max_batch_rows), move |weights, control, team| {
                let mut input = input;
                checkpoint(control)?;
                let Preparation { planner, vocabulary, config, secret } =
                    input.value.preparation.take().ok_or(HostedError::CompletionMissing)?;
                let context = pseudonym_context(secret.as_ref(), &config.batch.request)?;
                let admission = DocumentAdmission {
                    lease: &lease, model: weights.identity(),
                    fixed: FixedItem::new(&config.batch, width, required.native.kv_bytes,
                        limits.transport.max_output_line_bytes as u64),
                };
                let mut engine = allocate_native(kv, workspace, || {
                    StrictInt4Engine::new(weights, limits.native.context_tokens, Int4MemoryBudget {
                        max_kv_bytes: required.native.kv_bytes, max_rope_bytes: required.native.rope_bytes,
                        max_scratch_payload_bytes: required.native.scratch_payload_bound,
                    }).map_err(native_error)?.with_kernel(kernel)
                        .with_projection_executor(team).map_err(native_error)
                })?;
                let completion = {
                    let mut processor = match prefill {
                        None => NativeInt4DocumentRedactionBatch::new(&planner, config.batch,
                            &mut engine.value, &vocabulary, context.as_ref(), admission),
                        Some(prefill) => NativeInt4DocumentRedactionBatch::new_layer_major(&planner, config.batch,
                            &mut engine.value, &vocabulary, context.as_ref(), admission, prefill),
                    }.map_err(HostedError::BatchSetup)?;
                    stream::deferred::run_ndjson_deferred(&mut input.value.reader, &mut input.value.writer,
                        &mut processor, limits.transport, control).map_err(HostedError::Batch)?
                };
                drop(engine);
                drop(context);
                Ok(DeferredRedactionStream { completion, planner, vocabulary, secret, input, lease })
            }, |pending, control| pending.publish(control)),
        }
    }
}

impl<R, W: Write> DeferredRedactionStream<R, W> {
    fn publish<C: crate::native_engine::decode::DecodeStepControl>(self, control: &mut C)
        -> Result<BatchSummary, HostedError> {
        let Self { completion, planner, vocabulary, secret, mut input, lease } = self;
        let result = completion.publish(&mut input.value.writer, control).map_err(HostedError::Batch);
        drop(secret); drop(vocabulary); drop(planner); drop(input); drop(lease);
        result
    }
}

fn check_team_schedule(threads: Option<usize>, cohorts: bool, map_batch_chunks: usize,
    prefill: Option<Int4PrefillLimits>)
    -> Result<(), HostedError> {
    if let Some(prefill) = prefill { prefill.validate().map_err(native_error)?; }
    if (threads.is_some() || prefill.is_some()) && (cohorts || map_batch_chunks != 1) {
        return Err(HostedError::Limits("INT4 redaction population teams and prefill require serial chunk scheduling"));
    }
    Ok(())
}

/// The dispatcher owns and charges this additional workspace once. Combining
/// it with the ordinary quote here rejects arithmetic overflow before any IO.
fn check_team_workspace(threads: Option<usize>, group_width: usize, prefill: Option<Int4PrefillLimits>, input_bytes: u64,
    kv_bytes: u64, workspace_bytes: u64) -> Result<u64, HostedError> {
    let rows = prefill.map_or(1, |limits| limits.max_batch_rows);
    let extra = threads.map(|width| int4_chat_prefill_team_workspace_bytes(width, group_width, rows))
        .transpose()?.unwrap_or(0);
    sum(&[input_bytes, kv_bytes, workspace_bytes, extra])?;
    Ok(extra)
}

struct CorpusRequirements {
    native: Int4MemoryRequirement,
    workspace_bytes: u64,
    input_bytes: u64,
    cohort: Option<Int4SourceMapCohortRequirement>,
}
impl CorpusRequirements {
    fn with_prefill(mut self, prefill: Option<Int4PrefillLimits>) -> Result<Self, HostedError> {
        self.workspace_bytes = prompt_workspace(self.workspace_bytes, self.cohort.is_some(), prefill)?;
        sum(&[self.input_bytes, self.native.kv_bytes, self.workspace_bytes])?;
        Ok(self)
    }
    fn with_document_encoding(mut self, planner: &SourceTaskPlanner) -> Result<Self, HostedError> {
        // Prepared records retain their exact operation through both scans.
        // Encoding is sequential, so one bounded workspace serves all probes
        // and documents without becoming a population-wide work allowance.
        let encoding = planner.map_document_encoding_workspace_bytes()
            .map_err(|_| HostedError::Limits("INT4 redaction document encoding admission"))?;
        self.input_bytes = sum(&[self.input_bytes, encoding])?;
        sum(&[self.input_bytes, self.native.kv_bytes, self.workspace_bytes])?;
        Ok(self)
    }
}
fn prompt_workspace(base: u64, cohorts: bool, prefill: Option<Int4PrefillLimits>) -> Result<u64, HostedError> {
    if cohorts && prefill.is_some() {
        return Err(HostedError::Limits("INT4 redaction chunk cohorts cannot use single-context prefill"));
    }
    prefill::with_extra_workspace(base, prefill)
}
fn corpus_requirements(config: &RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
    limits: CorpusLimits, width: usize, secret: Option<&RedactionPseudonyms>, cohorts: bool)
    -> Result<CorpusRequirements, HostedError> {
    limits.native.run.validate()?;
    // Each task still owns only one row. A full cohort reservation must never
    // be mistaken for permission to enlarge a single chunk's context.
    let row = Int4MemoryRequirement::for_context(limits.native.context_tokens, width).map_err(native_error)?;
    validate_limits(config, limits, row.kv_bytes)?;
    let cohort = cohorts.then(|| config.batch.detector.cohort_requirements(limits.native.context_tokens, width))
        .transpose().map_err(long::document_error)?;
    let native = cohort.map_or(row, |quote| quote.native);
    let input_bytes = sum(&[limits.reservation_bytes()?,
        long::document_workspace_bytes(&config.batch.detector, config.edit_reserve_bytes)?,
        secret_bytes(secret)?, cohort_temporary_bytes(cohort)?])?;
    let workspace_bytes = sum(&[native.rope_bytes, native.scratch_payload_bound,
        limits.native.allocator_reserve_bytes])?;
    sum(&[input_bytes, native.kv_bytes, workspace_bytes])?;
    Ok(CorpusRequirements { native, workspace_bytes, input_bytes, cohort })
}

fn cohort_temporary_bytes(cohort: Option<Int4SourceMapCohortRequirement>) -> Result<u64, HostedError> {
    // A cohort's decoder storage and the temporary redaction wrapper are
    // independent. check_size canonicalizes the wrapper before it is removed;
    // the final output guard continues to price only the semantic envelope.
    match cohort {
        Some(quote) => sum(&[quote.workspace_bytes, 4 * INT4_LONG_REDACTION_COHORT_ENVELOPE_BYTES]),
        None => Ok(0),
    }
}
fn native_cohort_budget(quote: Int4SourceMapCohortRequirement, context_limit: usize) -> Int4SourceMapCohortBudget {
    Int4SourceMapCohortBudget { context_limit,
        native_memory: Int4MemoryBudget { max_kv_bytes: quote.native.kv_bytes,
            max_rope_bytes: quote.native.rope_bytes,
            max_scratch_payload_bytes: quote.native.scratch_payload_bound },
        max_workspace_bytes: quote.workspace_bytes, max_result_bytes: quote.max_result_bytes }
}

fn validate_limits(config: &RedactionCorpusConfig<Int4DocumentRedactionBatchConfig>,
    limits: CorpusLimits, kv_bytes: u64) -> Result<(), HostedError> {
    let detector = &config.batch.detector;
    if config.edit_reserve_bytes == 0 || limits.native.allocator_reserve_bytes == 0
        || kv_bytes == 0 || kv_bytes > detector.per_chunk.max_kv_bytes
        || detector.planning.max_context_tokens > limits.native.context_tokens
        || detector.mapping.chunks.context_tokens > limits.native.context_tokens
        || detector.max_result_bytes == 0
        || detector.max_result_bytes > limits.transport.max_output_line_bytes as u64 {
        return Err(HostedError::Limits("INT4 redaction corpus context, output or editing reservation"));
    }
    Ok(())
}
fn secret_bytes(secret: Option<&RedactionPseudonyms>) -> Result<u64, HostedError> {
    match secret {
        None => Ok(0),
        Some(secret) => {
            if secret.namespace.is_empty() || secret.namespace.len() > 256 {
                return Err(detector_error(RedactError::InvalidOptions));
            }
            sum(&[secret.namespace.capacity() as u64, 2048])
        }
    }
}

/// A complete per-document allowance, comprising independent chunk contexts.
/// It is deliberately NOT interpreted as one concatenated native sequence.
struct FixedItem {
    identity: ExecutionIdentity,
    group_width: usize,
    model_work: Int4Work,
    mask_visits: u64,
    mask_limits: MaskWorkLimits,
    kv_bytes: u64,
    result_bytes: u64,
    output_line_bytes: u64,
}
impl FixedItem {
    fn new(config: &Int4DocumentRedactionBatchConfig, width: usize, kv_bytes: u64, output_line_bytes: u64) -> Self {
        Self { identity: config.ner_identity.clone(), group_width: width, model_work: config.item_model_work(),
            mask_visits: config.detector.mapping.max_mask_visits, mask_limits: config.detector.mapping.mask_limits,
            kv_bytes, result_bytes: config.detector.max_result_bytes, output_line_bytes }
    }
}
struct DocumentAdmission<'a> {
    lease: &'a EngineLease,
    model: &'a Int4ModelIdentity,
    fixed: FixedItem,
}
impl Int4RedactionBatchAdmission for DocumentAdmission<'_> {
    type Guard = Pending;
    fn admit(&mut self, request: Int4RedactionAdmission<'_>)
        -> Result<(ExecutionIdentity, Self::Guard), BatchItemFailure> {
        constrained_int4::check_model(request.identity, self.model)
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        check_admission(&self.fixed, &request)?;
        // Native chunk tokens/maps/evidence already have the complete workspace
        // reservation. This guard prices the completed redaction envelope and
        // stays with it through serialization, delivery, and writer flushing.
        let guard = output_claim(self.lease, request.max_result_bytes, 0).map_err(admission_failure)?;
        Ok((request.identity.clone(), guard))
    }
}
fn check_admission(fixed: &FixedItem, request: &Int4RedactionAdmission<'_>) -> Result<(), BatchItemFailure> {
    constrained_int4::check_profile(request.identity, fixed.group_width)
        .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
    let canonical = |identity: &ExecutionIdentity| crate::canonjson::canonical_bytes(identity)
        .map_err(|_| BatchItemFailure::fatal(BatchCode::Serialization));
    if request.identity.task_spec != NER_TASK_VERSION
        || canonical(request.identity)? != canonical(&fixed.identity)?
        || fixed.kv_bytes == 0 || request.kv_reservation_bytes != fixed.kv_bytes {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    let work = request.model_work;
    if work != fixed.model_work || work.forward_positions == 0 || work.projected_logits == 0
        || work.projected_logits % NANBEIGE_VOCAB_SIZE as u64 != 0 || work.attention_pairs == 0
        || work.projections.dot_products == 0 || work.projections.multiply_accumulates == 0
        || request.mask_node_visits == 0 || request.mask_node_visits != fixed.mask_visits
        || request.mask_limits.max_trie_node_visits != fixed.mask_limits.max_trie_node_visits
        || request.mask_limits.checkpoint_interval_nodes != fixed.mask_limits.checkpoint_interval_nodes
        || fixed.mask_limits.max_trie_node_visits == 0 || fixed.mask_limits.checkpoint_interval_nodes == 0 {
        return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
    }
    if request.max_result_bytes == 0 || request.max_result_bytes > fixed.output_line_bytes {
        return Err(BatchItemFailure::reject(BatchCode::OutputLineLimit));
    }
    if request.max_result_bytes != fixed.result_bytes {
        return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
    }
    Ok(())
}
fn admission_failure(error: HostedError) -> BatchItemFailure {
    match error {
        HostedError::Reservation(_) => BatchItemFailure::fatal(BatchCode::Admission),
        _ => BatchItemFailure::fatal(BatchCode::InvalidExecution),
    }
}

#[cfg(test)]
mod tests;
