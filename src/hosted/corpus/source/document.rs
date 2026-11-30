//! Complete original NER/keyphrase records in one process-owned INT8 stream.
use super::*;
use crate::{
    batch::source::quantized::document::{Int8SourceDocumentBatchPlanner,
        Int8SourceDocumentBatchConfig, NativeInt8SourceDocumentBatch,
        SourceDocumentAdmission, SourceDocumentBatchAdmission,
        memory::{Int8SourceDocumentMemoryLimits, Int8SourceDocumentMemoryRequirement}},
    native_engine::{simd::Int8Kernel, strict_int8::{StrictInt8Engine, prefill::Int8PrefillLimits}},
};

/// Complete source-document ownership apart from immutable weights and the
/// caller's separately retained preparation. Prompt/team buffers are additive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceDocumentCorpusRequirements {
    pub document: Int8SourceDocumentMemoryRequirement,
    pub team_workspace_bytes: u64,
}
impl Int8SourceDocumentCorpusRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.document.total_bytes().map_err(HostedError::BatchSetup)?, self.team_workspace_bytes])
    }
}

/// Pure admission quote usable before options, input records or model IO.
/// The encoder declaration must match the actual immutable source planner.
pub fn int8_source_document_corpus_requirements(config: &Int8SourceDocumentBatchConfig,
    limits: CorpusLimits, reduction_reserve_bytes: u64, encoding_workspace_bytes: u64,
    prefill: Option<Int8PrefillLimits>, compute_threads: Option<usize>)
    -> Result<Int8SourceDocumentCorpusRequirements, HostedError> {
    let transport_bytes = limits.reservation_bytes()?;
    let mut document = Int8SourceDocumentMemoryLimits {
        context_tokens: limits.native.context_tokens,
        allocator_reserve_bytes: limits.native.allocator_reserve_bytes,
        preparation_reserve_bytes: limits.preparation_reserve_bytes,
        io_reserve_bytes: limits.io_reserve_bytes, reduction_reserve_bytes, encoding_workspace_bytes,
    }.requirements(config, limits.transport).map_err(HostedError::BatchSetup)?;
    if document.input_bytes != transport_bytes {
        return Err(HostedError::Limits("source-document transport quote"));
    }
    document.workspace_bytes = crate::hosted::scored::scoring_scratch(document.workspace_bytes, prefill)?;
    let team_workspace_bytes = compute_threads.map(|width|
        dispatch::int8_prefill_team_workspace_bytes(width, prefill.map_or(1, |p| p.max_batch_rows)))
        .transpose()?.unwrap_or(0);
    let quote = Int8SourceDocumentCorpusRequirements { document, team_workspace_bytes };
    quote.total_bytes()?;
    Ok(quote)
}

impl NlpEngine {
    /// Cover every original UTF-8 byte, retaining all chunk-native output or
    /// the configured exact entity/keyphrase union. No per-record model reload.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int8_source_document<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        reduction_reserve_bytes: u64, limits: CorpusLimits, reader: R, writer: W,
        cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        scored::run(self, model, SourceDocumentStream { planner, vocabulary, reduction_reserve_bytes },
            limits, None, None, reader, writer, cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int8_source_document_layer_major<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        reduction_reserve_bytes: u64, limits: CorpusLimits, prefill: Int8PrefillLimits,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        scored::run(self, model, SourceDocumentStream { planner, vocabulary, reduction_reserve_bytes },
            limits, Some(prefill), None, reader, writer, cancellation)
    }
    /// One physical projection team spans every chunk and record. The owned
    /// input, output and compiler claims survive failure through worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int8_source_document_with_threads<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        reduction_reserve_bytes: u64, limits: CorpusLimits, kernel: Int8Kernel, compute_threads: usize,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        scored::run(self, model, SourceDocumentStream { planner, vocabulary, reduction_reserve_bytes },
            limits, None, Some((kernel, compute_threads)), reader, writer, cancellation)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn batch_int8_source_document_layer_major_with_threads<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        reduction_reserve_bytes: u64, limits: CorpusLimits, kernel: Int8Kernel, compute_threads: usize,
        prefill: Int8PrefillLimits, reader: R, writer: W, cancellation: CancellationToken)
        -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        scored::run(self, model, SourceDocumentStream { planner, vocabulary, reduction_reserve_bytes },
            limits, Some(prefill), Some((kernel, compute_threads)), reader, writer, cancellation)
    }
}

struct SourceDocumentStream {
    planner: Arc<Int8SourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
    reduction_reserve_bytes: u64,
}
impl scored::CorpusTask for SourceDocumentStream {
    fn identity(&self) -> &ExecutionIdentity { self.planner.base_execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> {
        Some(Box::new((Arc::clone(&self.planner), Arc::clone(&self.vocabulary))))
    }
    fn validate(&self, model: &ArtifactIdentity, limits: CorpusLimits,
        native: Int8MemoryRequirement) -> Result<u64, HostedError> {
        check_model_identity(model, self.identity())?;
        let config = self.planner.config();
        let quote = int8_source_document_corpus_requirements(config, limits, self.reduction_reserve_bytes,
            self.planner.encoding_workspace_bytes().map_err(HostedError::BatchSetup)?, None, None)?;
        if quote.document.native != native { return Err(HostedError::Limits("source-document native quote")); }
        sum(&[quote.document.document_workspace_bytes, quote.document.encoding_workspace_bytes])
    }
    #[allow(clippy::too_many_arguments)]
    fn execute<R: BufRead, W: Write>(self, engine: &mut StrictInt8Engine<'_>, admission: CorpusAdmission<'_>,
        prefill: Option<Int8PrefillLimits>, reader: &mut R, writer: &mut W, limits: BatchLimits,
        defer: bool, control: &mut RunControl) -> Result<scored::Completion, HostedError> {
        let config = self.planner.config();
        let admission = DocumentAdmission { common: admission, task_spec: config.task_spec(),
            max_chunks: config.mapping.chunks.max_chunks };
        let mut processor = match prefill {
            None => NativeInt8SourceDocumentBatch::new(&self.planner, engine, &self.vocabulary, admission),
            Some(prefill) => NativeInt8SourceDocumentBatch::new_layer_major(&self.planner, engine,
                &self.vocabulary, admission, prefill),
        }.map_err(HostedError::BatchSetup)?;
        scored::execute_stream(reader, writer, &mut processor, limits, defer, control)
    }
}

struct DocumentAdmission<'a> { common: CorpusAdmission<'a>, task_spec: &'static str, max_chunks: usize }
impl SourceDocumentBatchAdmission for DocumentAdmission<'_> {
    type Guard = Pending;
    fn admit(&mut self, request: SourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Pending), BatchItemFailure> {
        check_document_request(self.common.model, self.common.kv_bytes, self.common.output_bytes,
            self.task_spec, self.max_chunks, &request)?;
        let mut identities = Vec::new();
        identities.try_reserve_exact(request.identities.len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        identities.extend(request.identities.iter().cloned());
        let tokens = request.model_work.projected_logits / NANBEIGE_VOCAB_SIZE as u64;
        let guard = output_claim(self.common.lease, request.max_result_bytes, tokens).map_err(admission_failure)?;
        Ok((identities, guard))
    }
}
fn check_document_request(model: &ArtifactIdentity, kv: u64, output: u64, task: &str,
    max_chunks: usize, request: &SourceDocumentAdmission<'_>) -> Result<(), BatchItemFailure> {
    if !matches!(task, "ner-v1" | "keyphrases-v1") || !(1..=256).contains(&max_chunks)
        || !(1..=max_chunks).contains(&request.identities.len()) || request.mask_node_visits == 0
        || request.mask_limits.max_trie_node_visits == 0 || request.mask_limits.checkpoint_interval_nodes == 0 {
        return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
    }
    for identity in request.identities {
        identity.validate().map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        if identity.task_spec != task { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
        check_request(model, kv, 0, output, identity, request.model_work,
            request.kv_reservation_bytes, 0, request.max_result_bytes)?;
    }
    Ok(())
}

#[cfg(test)] mod tests;
