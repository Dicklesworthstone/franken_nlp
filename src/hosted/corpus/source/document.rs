//! Complete original NER/keyphrase records in one process-owned INT8 stream.
use super::*;
use crate::{
    batch::source::quantized::document::{Int8SourceDocumentBatchPlanner,
        NativeInt8SourceDocumentBatch, SourceDocumentAdmission, SourceDocumentBatchAdmission},
    native_engine::{simd::Int8Kernel, strict_int8::{StrictInt8Engine, prefill::Int8PrefillLimits}},
};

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
        config.validate().map_err(HostedError::BatchSetup)?;
        if native.kv_bytes != config.budget.max_kv_bytes
            || limits.native.context_tokens != config.planning.max_context_tokens
            || limits.transport.max_document_bytes > config.mapping.chunks.max_input_bytes
            || config.mapping.reduction.max_result_bytes > limits.transport.max_output_line_bytes {
            return Err(HostedError::Limits("complete source document context, source and output envelope"));
        }
        sum(&[config.workspace_bytes(self.reduction_reserve_bytes).map_err(HostedError::BatchSetup)?,
            self.planner.encoding_workspace_bytes().map_err(HostedError::BatchSetup)?])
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
