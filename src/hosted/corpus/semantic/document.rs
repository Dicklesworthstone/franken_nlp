//! Process-owned complete-document INT8 reconciliation and semantic review.
use super::*;
use crate::{
    batch::extract::semantic::int8::document::{Int8SemanticObjectDocumentBatchLimits,
        Int8SemanticObjectDocumentBatchPlanner, Int8SemanticObjectDocumentAdmission,
        Int8SemanticObjectDocumentBatchAdmission, NativeInt8SemanticObjectDocumentBatch},
    batch::extract::quantized::long::object::Int8ObjectExtractionMapLimits,
    hosted::semantic::document::{Int8SemanticObjectDocumentHostLimits,
        int8_semantic_object_document_requirements, options_storage_bytes},
    tasks::judge::quantized::faithfulness_map::Int8FaithfulnessMapLimits,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SemanticObjectDocumentCorpusRequirements {
    pub native: Int8MemoryRequirement,
    pub native_workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int8SemanticObjectDocumentCorpusRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.input_bytes,
            self.output_bytes, self.team_workspace_bytes])
    }
}

/// Complete retained frontier plus one original schema/options factory and
/// the shared tokenizer ledger. Native work authority never scales memory by
/// population length; bounded input/output staging is quoted separately.
#[allow(clippy::too_many_arguments)]
pub fn int8_semantic_object_document_corpus_requirements(extraction: TaskBudget,
    options: &Int8SemanticOptions, encoding: &UntrustedEncoding, total: Option<SafeBpeWorkLimits>,
    host: Int8SemanticObjectDocumentHostLimits, work: Int8SemanticObjectDocumentBatchLimits,
    limits: CorpusLimits, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SemanticObjectDocumentCorpusRequirements, HostedError> {
    work.validate_document(options.max_model_work, host.extraction).map_err(HostedError::BatchSetup)?;
    let ledger = encoding_ledger_bytes(encoding, total)?;
    if !same_native(host.native, limits.native) || host.preparation_reserve_bytes != limits.preparation_reserve_bytes
        || limits.transport.max_document_bytes != host.extraction.mapping.mapping.chunks.max_input_bytes
        || limits.transport.max_work.forward_positions != work.max_model_work.forward_positions
        || limits.transport.max_work.projected_logits != work.max_model_work.projected_logits
        || options.limits.max_output_bytes > limits.transport.max_output_line_bytes as u64 {
        return Err(HostedError::Limits("INT8 semantic object corpus invocation geometry"));
    }
    let document = int8_semantic_object_document_requirements(extraction, options, encoding, host, prefill, threads)?;
    let preparation_bytes = preparation_with_defaults(document.preparation_bytes, options, host, ledger)?;
    let staging = limits.reservation_bytes()?.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 semantic object corpus staging arithmetic"))?;
    let quote = Int8SemanticObjectDocumentCorpusRequirements {
        native: document.native, native_workspace_bytes: document.workspace_bytes,
        preparation_bytes, input_bytes: sum(&[preparation_bytes, staging])?,
        output_bytes: document.output_reservation_bytes, team_workspace_bytes: document.team_workspace_bytes,
    };
    quote.total_bytes()?; Ok(quote)
}
pub(in crate::hosted::corpus) fn preparation_with_defaults(document_bytes: u64,
    options: &Int8SemanticOptions, host: Int8SemanticObjectDocumentHostLimits, ledger: u64)
    -> Result<u64, HostedError> {
    sum(&[document_bytes, host.compiler.max_schema_bytes as u64, options_storage_bytes(options)?,
        std::mem::size_of::<crate::batch::extract::ExtractionBatchArgs>() as u64, ledger, 1])
}
pub(in crate::hosted::corpus) fn check_factory(planner: &Int8SemanticObjectDocumentBatchPlanner,
    host: Int8SemanticObjectDocumentHostLimits) -> Result<(), HostedError> {
    if planner.compiler_limits() != host.compiler || planner.source_limits() != host.source
        || !same_extraction_limits(planner.extraction_limits(), host.extraction)
        || !same_review_limits(planner.review_limits(), host.review)
        || !same_planning(planner.judge_planning_limits(), host.judge_planning)
        || planner.request().schema.is_empty()
        || planner.request().schema.len() > host.compiler.max_schema_bytes
        || planner.retained_defaults_bytes().map_err(HostedError::BatchSetup)? > sum(&[
            host.compiler.max_schema_bytes as u64,
            std::mem::size_of::<crate::batch::extract::ExtractionBatchArgs>() as u64, 1])? {
        return Err(HostedError::Limits("INT8 semantic object factory differs from admitted declarations"));
    }
    planner.encoding_workspace_bytes().map_err(HostedError::BatchSetup)?;
    Ok(())
}

pub(in crate::hosted::corpus) struct DocumentAssets {
    pub(in crate::hosted::corpus) planner: Arc<Int8SemanticObjectDocumentBatchPlanner>,
    pub(in crate::hosted::corpus) vocabulary: Arc<ExtractionVocabulary>,
    _output: Pending,
    _lease: EngineLease,
}
impl DocumentAssets {
    pub(in crate::hosted::corpus) fn admit(host: &NlpEngine,
        planner: Arc<Int8SemanticObjectDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        output_bytes: u64) -> Result<Arc<Self>, HostedError> {
        let lease = host.resources().acquire_lease();
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, output_bytes)?;
        Ok(Arc::new(Self { planner, vocabulary, _output: output, _lease: lease }))
    }
}
struct DocumentStream {
    assets: Arc<DocumentAssets>, host: Int8SemanticObjectDocumentHostLimits,
    limits: CorpusLimits, required: Int8SemanticObjectDocumentCorpusRequirements,
    prefill: Option<Int8PrefillLimits>,
}
impl NlpEngine {
    /// Fixed original-schema reconciliation and complete-source field review
    /// across ordered NDJSON. One native context and optional persistent team
    /// serve the entire invocation; the final frame follows physical join.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int8_semantic_object_documents_scheduled<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SemanticObjectDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        host: Int8SemanticObjectDocumentHostLimits, limits: CorpusLimits, prefill: Option<Int8PrefillLimits>,
        team: Option<(Int8Kernel, usize)>, reader: R, writer: W, cancellation: CancellationToken)
        -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        match team {
            None => dispatch::preflight(self, limits.native.run)?,
            Some((_, width)) => dispatch::preflight_int8_team(self, limits.native.run, width)?,
        }
        self.check_resident_domain(model)?;
        for identity in [planner.base_execution_identity(), planner.judge_identity()] {
            check_model_identity(model.artifact_identity(), identity)?;
        }
        let required = planner_requirements(&planner, host, limits, prefill, team.map(|(_, n)| n))?;
        let assets = DocumentAssets::admit(self, planner, vocabulary, required.output_bytes)?;
        scored::run(self, model, DocumentStream { assets, host, limits, required, prefill }, limits,
            prefill, team, reader, writer, cancellation)
    }
}
fn planner_requirements(planner: &Int8SemanticObjectDocumentBatchPlanner, host: Int8SemanticObjectDocumentHostLimits,
    limits: CorpusLimits, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SemanticObjectDocumentCorpusRequirements, HostedError> {
    check_factory(planner, host)?;
    int8_semantic_object_document_corpus_requirements(planner.extraction_budget(), planner.options(),
        planner.document_encoding(), planner.encoding_work_limits(), host, planner.limits(), limits, prefill, threads)
}
impl scored::CorpusTask for DocumentStream {
    fn identity(&self) -> &ExecutionIdentity { self.assets.planner.base_execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> { Some(Box::new(Arc::clone(&self.assets))) }
    fn validate(&self, model: &ArtifactIdentity, limits: CorpusLimits, native: Int8MemoryRequirement)
        -> Result<u64, HostedError> {
        check_model_identity(model, self.assets.planner.judge_identity())?;
        let actual = planner_requirements(&self.assets.planner, self.host, limits, self.prefill, None)?;
        if actual.native != native || actual.native != self.required.native
            || actual.input_bytes != self.required.input_bytes || actual.output_bytes != self.required.output_bytes
            || actual.native_workspace_bytes != self.required.native_workspace_bytes {
            return Err(HostedError::Limits("INT8 semantic object corpus admitted geometry"));
        }
        actual.preparation_bytes.checked_sub(limits.preparation_reserve_bytes)
            .ok_or(HostedError::Limits("INT8 semantic object corpus extra preparation"))
    }
    #[allow(clippy::too_many_arguments)]
    fn execute<R: BufRead, W: Write>(self, engine: &mut StrictInt8Engine<'_>, admission: CorpusAdmission<'_>,
        prefill: Option<Int8PrefillLimits>, reader: &mut R, writer: &mut W, limits: BatchLimits,
        defer: bool, control: &mut RunControl) -> Result<scored::Completion, HostedError> {
        if prefill.map(|p| (p.max_batch_rows, p.max_extra_scratch_bytes))
            != self.prefill.map(|p| (p.max_batch_rows, p.max_extra_scratch_bytes))
            || !same_native(self.host.native, self.limits.native) {
            return Err(HostedError::Limits("INT8 semantic object schedule changed"));
        }
        let assets = self.assets;
        let admission = DocumentAdmission { inner: admission, assets: Arc::clone(&assets), host: self.host,
            preparation_bytes: self.required.preparation_bytes, output_bytes: self.required.output_bytes, prefill };
        let mut processor = NativeInt8SemanticObjectDocumentBatch::new_shared_scheduled(Arc::clone(&assets.planner),
            engine, &assets.vocabulary, admission, prefill).map_err(HostedError::BatchSetup)?;
        scored::execute_stream(reader, writer, &mut processor, limits, defer, control)
    }
}

pub(in crate::hosted::corpus) struct DocumentAdmission<'a> {
    pub(in crate::hosted::corpus) inner: CorpusAdmission<'a>,
    pub(in crate::hosted::corpus) assets: Arc<DocumentAssets>,
    pub(in crate::hosted::corpus) host: Int8SemanticObjectDocumentHostLimits,
    pub(in crate::hosted::corpus) preparation_bytes: u64,
    pub(in crate::hosted::corpus) output_bytes: u64,
    pub(in crate::hosted::corpus) prefill: Option<Int8PrefillLimits>,
}
impl Int8SemanticObjectDocumentBatchAdmission for DocumentAdmission<'_> {
    type Guard = Arc<DocumentAssets>;
    fn admit(&mut self, request: Int8SemanticObjectDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure> {
        let fail = || BatchItemFailure::fatal(BatchCode::Admission);
        let planner = &self.assets.planner;
        check_factory(planner, self.host).map_err(|_| fail())?;
        for identity in request.identities.iter().chain(std::iter::once(request.judge_identity)) {
            check_model_identity(self.inner.model, identity).map_err(|_| fail())?;
            constrained_int8::check_profile(identity).map_err(|_| fail())?;
        }
        let tokens = (request.chunk_count as u64).checked_mul(u64::from(planner.extraction_budget().max_output_tokens)).ok_or_else(fail)?;
        if request.identities.len() != request.chunk_count || request.chunk_count == 0
            || request.chunk_count > self.host.extraction.mapping.mapping.chunks.max_chunks
            || request.identities.iter().any(|i| i.task_spec != "extract-v1"
                || i.tokenizer_digest != planner.base_execution_identity().tokenizer_digest
                || i.template_digest != planner.base_execution_identity().template_digest)
            || request.judge_identity != planner.judge_identity()
            || request.model_work != planner.options().max_model_work
            || !fits(request.model_work, planner.limits().max_model_work)
            || !nonzero(request.extraction_reserved_work) || !fits(request.extraction_reserved_work, request.model_work)
            || request.mask_node_visits != self.host.extraction.mapping.mapping.max_mask_visits
            || request.mask_limits != self.host.extraction.mapping.mapping.mask_limits
            || request.verification_budget != self.host.extraction.mapping.verification
            || !same_extraction_limits(request.extraction_limits, self.host.extraction)
            || !same_review_limits(request.review_limits, self.host.review)
            || !same_planning(request.judge_planning_limits, self.host.judge_planning)
            || request.kv_reservation_bytes != self.inner.kv_bytes || request.max_output_tokens != tokens
            || request.extraction_budget != planner.extraction_budget() || request.judge_budget != planner.judge_budget()
            || request.semantic_limits != planner.semantic_limits()
            || request.source_bytes == 0 || request.source_bytes > planner.source_bytes_limit()
            || request.input_encoding != planner.document_encoding() || request.encoding_work_limits != planner.encoding_work_limits() {
            return Err(fail());
        }
        if request.max_result_bytes != planner.max_result_bytes() || request.max_result_bytes > self.inner.output_bytes {
            return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
        }
        let actual = int8_semantic_object_document_requirements(request.extraction_budget, planner.options(),
            request.input_encoding, self.host, self.prefill, None).map_err(|_| fail())?;
        let ledger = encoding_ledger_bytes(request.input_encoding, request.encoding_work_limits).map_err(|_| fail())?;
        if actual.native.kv_bytes != self.inner.kv_bytes || actual.output_reservation_bytes > self.output_bytes
            || preparation_with_defaults(actual.preparation_bytes, planner.options(), self.host, ledger).map_err(|_| fail())?
                > self.preparation_bytes { return Err(fail()); }
        let mut identities = Vec::new();
        identities.try_reserve_exact(request.identities.len()).map_err(|_| fail())?;
        identities.extend(request.identities.iter().cloned());
        Ok((identities, Arc::clone(&self.assets)))
    }
}
pub(in crate::hosted::corpus) fn same_extraction_limits(a: Int8ObjectExtractionMapLimits, b: Int8ObjectExtractionMapLimits) -> bool {
    let x = a.mapping.mapping; let y = b.mapping.mapping;
    a.reconciliation == b.reconciliation && a.mapping.verification == b.mapping.verification
        && x.chunks == y.chunks && x.reduction == y.reduction && x.max_model_work == y.max_model_work
        && x.mask_limits == y.mask_limits && x.mask_visits_per_chunk == y.mask_visits_per_chunk && x.max_mask_visits == y.max_mask_visits
}
pub(in crate::hosted::corpus) fn same_review_limits(a: Int8FaithfulnessMapLimits, b: Int8FaithfulnessMapLimits) -> bool {
    a.chunks == b.chunks && a.max_model_work == b.max_model_work && a.max_retained_result_bytes == b.max_retained_result_bytes
        && a.max_result_bytes == b.max_result_bytes
        && a.aggregation.minimum_classified_coverage_ppm == b.aggregation.minimum_classified_coverage_ppm
}
fn same_native(a: NativeLimits, b: NativeLimits) -> bool {
    a.context_tokens == b.context_tokens && a.allocator_reserve_bytes == b.allocator_reserve_bytes
        && a.run.max_elapsed == b.run.max_elapsed && a.run.max_checkpoints == b.run.max_checkpoints
        && a.run.cleanup_reserve_bytes == b.run.cleanup_reserve_bytes
}

#[cfg(test)] mod tests;
