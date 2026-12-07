//! Resident complete-document semantic summaries and question answers.
//! One admitted source/review compiler pair, native context and optional team
//! serve the whole population. Only sealed combined results enter the common
//! spool, whose terminal frame follows the physical worker join.
use super::super::*;
use super::Int8SourceSemanticCorpusRequirements;
use crate::{
    batch::source::quantized::semantic::document::{
        Int8SemanticSourceDocumentConfig, Int8SemanticSourceDocumentBatchLimits,
        Int8SemanticSourceDocumentBatchPlanner, Int8SemanticSourceDocumentAdmission,
        Int8SemanticSourceDocumentBatchAdmission, NativeInt8SemanticSourceDocumentBatch,
        original_capacity_bound},
    hosted::source_semantic::{
        document::{Int8SemanticSummaryDocumentHostLimits, int8_semantic_summary_document_requirements},
        question::{Int8SemanticQuestionDocumentHostLimits, int8_semantic_question_document_requirements}},
    native_engine::{simd::Int8Kernel,
        strict_int8::{StrictInt8Engine, prefill::Int8PrefillLimits}},
    tasks::{judge::{JudgeLimits, quantized::faithfulness_map::Int8FaithfulnessMapLimits},
        source_planning::quantized::semantic::Int8SourceSemanticOptions},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

/// Pure admission before reading population records or model weights. Reuse
/// the complete one-document memory model, including every generation frontier
/// and simultaneously prepared original-source review. Population length
/// consumes work; it never multiplies the resident document frontier.
#[allow(clippy::too_many_arguments)]
pub fn int8_source_semantic_document_corpus_requirements(
    config: Int8SemanticSourceDocumentConfig, options: &Int8SourceSemanticOptions,
    judge_planning: JudgeLimits, review: Int8FaithfulnessMapLimits,
    encoding: &UntrustedEncoding, document_encoding: Option<SafeBpeWorkLimits>,
    work: Int8SemanticSourceDocumentBatchLimits, limits: CorpusLimits,
    reduction_reserve_bytes: u64, prefill: Option<Int8PrefillLimits>,
    compute_threads: Option<usize>) -> Result<Int8SourceSemanticCorpusRequirements, HostedError> {
    work.validate_document(config, options, encoding, document_encoding).map_err(HostedError::BatchSetup)?;
    if config.source_bytes() != limits.transport.max_document_bytes
        || config.question_bytes() > limits.transport.max_line_bytes
        || options.limits.max_output_bytes > limits.transport.max_output_line_bytes as u64
        || work.max_model_work.forward_positions > limits.transport.max_work.forward_positions
        || work.max_model_work.projected_logits > limits.transport.max_work.projected_logits {
        return Err(HostedError::Limits("INT8 semantic document population envelope"));
    }
    let transport = limits.reservation_bytes()?;
    let (native, native_workspace_bytes, document_bytes, output_bytes, team_workspace_bytes) = match config {
        Int8SemanticSourceDocumentConfig::Summary(config) => {
            let quote = int8_semantic_summary_document_requirements(config, options, encoding, document_encoding,
                Int8SemanticSummaryDocumentHostLimits { native: limits.native, judge_planning, review,
                    preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
                prefill, compute_threads)?;
            (quote.native, quote.workspace_bytes, quote.preparation_bytes,
                quote.output_reservation_bytes, quote.team_workspace_bytes)
        }
        Int8SemanticSourceDocumentConfig::Question(config) => {
            let quote = int8_semantic_question_document_requirements(config, options, encoding, document_encoding,
                Int8SemanticQuestionDocumentHostLimits { native: limits.native, judge_planning, review,
                    preparation_reserve_bytes: limits.preparation_reserve_bytes, reduction_reserve_bytes },
                prefill, compute_threads)?;
            (quote.native, quote.workspace_bytes, quote.preparation_bytes,
                quote.output_reservation_bytes, quote.team_workspace_bytes)
        }
    };
    // Original and copied prepared Strings coexist during construction. Both
    // capacity bounds include the minimum allocation for short text; the
    // one-document model already prices each declared byte of the active copy.
    let declared = sum(&[config.source_bytes() as u64, config.question_bytes() as u64])?;
    let backup = sum(&[
        original_capacity_bound(config.source_bytes()).map_err(HostedError::BatchSetup)? as u64,
        original_capacity_bound(config.question_bytes()).map_err(HostedError::BatchSetup)? as u64,
    ])?;
    let prepared_excess = backup.checked_sub(declared)
        .ok_or(HostedError::Limits("INT8 semantic document original input capacity"))?;
    let preparation_bytes = sum(&[document_bytes, backup, prepared_excess, 4096])?;
    let staging = transport.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 semantic document transport preparation arithmetic"))?;
    let required = Int8SourceSemanticCorpusRequirements { native, native_workspace_bytes,
        preparation_bytes, input_bytes: sum(&[preparation_bytes, staging])?,
        output_bytes, team_workspace_bytes };
    required.total_bytes()?;
    Ok(required)
}

struct Assets {
    planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
    vocabulary: Arc<ExtractionVocabulary>,
    _output: Pending,
    _lease: EngineLease,
}
impl Assets {
    fn admit(host: &NlpEngine, planner: Arc<Int8SemanticSourceDocumentBatchPlanner>,
        vocabulary: Arc<ExtractionVocabulary>, output_bytes: u64) -> Result<Arc<Self>, HostedError> {
        let lease = host.resources().acquire_lease();
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, output_bytes)?;
        Ok(Arc::new(Self { planner, vocabulary, _output: output, _lease: lease }))
    }
}
struct Stream {
    assets: Arc<Assets>,
    limits: CorpusLimits,
    reduction_reserve_bytes: u64,
    required: Int8SourceSemanticCorpusRequirements,
    prefill: Option<Int8PrefillLimits>,
}
impl NlpEngine {
    /// Complete cited summaries or synthesized answers followed by explicit,
    /// same-model uncalibrated review against the entire original document.
    /// QA reads its exact private question from each record's task_args.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int8_semantic_source_documents<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SemanticSourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.corpus_int8_semantic_source_documents_scheduled(model, planner, vocabulary, limits,
            reduction_reserve_bytes, None, None, reader, writer, cancellation)
    }

    /// Token-major or bounded layer-major prompts, optionally served by one
    /// persistent numerical team. Work/deadline/encoding allowances survive
    /// failed records and flush epochs; completion is published after join.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int8_semantic_source_documents_scheduled<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SemanticSourceDocumentBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reduction_reserve_bytes: u64,
        prefill: Option<Int8PrefillLimits>, team: Option<(Int8Kernel, usize)>,
        reader: R, writer: W, cancellation: CancellationToken) -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        match team {
            None => dispatch::preflight(self, limits.native.run)?,
            Some((_, width)) => dispatch::preflight_int8_team(self, limits.native.run, width)?,
        }
        self.check_resident_domain(model)?;
        for identity in [planner.base_execution_identity(), planner.judge_identity()] {
            check_model_identity(model.artifact_identity(), identity)?;
        }
        let required = planner_requirements(&planner, limits, reduction_reserve_bytes,
            prefill, team.map(|(_, width)| width))?;
        let assets = Assets::admit(self, planner, vocabulary, required.output_bytes)?;
        scored::run(self, model, Stream { assets, limits, reduction_reserve_bytes, required, prefill },
            limits, prefill, team, reader, writer, cancellation)
    }
}
fn planner_requirements(planner: &Int8SemanticSourceDocumentBatchPlanner, limits: CorpusLimits,
    reduction_reserve_bytes: u64, prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SourceSemanticCorpusRequirements, HostedError> {
    int8_source_semantic_document_corpus_requirements(planner.config(), planner.options(),
        planner.judge_planning_limits(), planner.review_limits(), planner.document_encoding(),
        planner.encoding_work_limits(), planner.limits(), limits, reduction_reserve_bytes, prefill, threads)
}
impl scored::CorpusTask for Stream {
    fn identity(&self) -> &ExecutionIdentity { self.assets.planner.base_execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> { Some(Box::new(Arc::clone(&self.assets))) }
    fn validate(&self, model: &ArtifactIdentity, limits: CorpusLimits,
        native: Int8MemoryRequirement) -> Result<u64, HostedError> {
        check_model_identity(model, self.assets.planner.judge_identity())?;
        let actual = planner_requirements(&self.assets.planner, limits,
            self.reduction_reserve_bytes, self.prefill, None)?;
        if actual.native != native || actual.native != self.required.native
            || actual.input_bytes != self.required.input_bytes
            || actual.output_bytes != self.required.output_bytes
            || actual.native_workspace_bytes != self.required.native_workspace_bytes
            || actual.preparation_bytes != self.required.preparation_bytes {
            return Err(HostedError::Limits("INT8 semantic document population admitted geometry"));
        }
        actual.preparation_bytes.checked_sub(limits.preparation_reserve_bytes)
            .ok_or(HostedError::Limits("INT8 semantic document population extra preparation"))
    }
    #[allow(clippy::too_many_arguments)]
    fn execute<R: BufRead, W: Write>(self, engine: &mut StrictInt8Engine<'_>,
        inner: CorpusAdmission<'_>, prefill: Option<Int8PrefillLimits>,
        reader: &mut R, writer: &mut W, limits: BatchLimits, defer: bool,
        control: &mut RunControl) -> Result<scored::Completion, HostedError> {
        let assets = self.assets;
        let admission = Admission { inner, assets: Arc::clone(&assets),
            required: self.required, limits: self.limits };
        let mut processor = NativeInt8SemanticSourceDocumentBatch::new_shared_scheduled(
            Arc::clone(&assets.planner), engine, &assets.vocabulary, admission, prefill)
            .map_err(HostedError::BatchSetup)?;
        scored::execute_stream(reader, writer, &mut processor, limits, defer, control)
    }
}
struct Admission<'a> {
    inner: CorpusAdmission<'a>,
    assets: Arc<Assets>,
    required: Int8SourceSemanticCorpusRequirements,
    limits: CorpusLimits,
}
impl Int8SemanticSourceDocumentBatchAdmission for Admission<'_> {
    type Guard = Arc<Assets>;
    fn admit(&mut self, request: Int8SemanticSourceDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure> {
        let planner = &self.assets.planner;
        planner.verify_prepared(request.prepared)?;
        let prepared = request.prepared;
        for identity in prepared.execution_identities().iter().chain(std::iter::once(prepared.judge_identity())) {
            check_model_identity(self.inner.model, identity)
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        }
        check_request(planner, self.required, self.limits, self.inner.kv_bytes,
            self.inner.output_bytes, &request)?;
        let mut identities = Vec::new();
        identities.try_reserve_exact(prepared.execution_identities().len())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
        identities.extend(prepared.execution_identities().iter().cloned());
        Ok((identities, Arc::clone(&self.assets)))
    }
}
fn check_request(planner: &Int8SemanticSourceDocumentBatchPlanner,
    required: Int8SourceSemanticCorpusRequirements, limits: CorpusLimits,
    kv_bytes: u64, envelope_bytes: u64, request: &Int8SemanticSourceDocumentAdmission<'_>)
    -> Result<(), BatchItemFailure> {
    planner.verify_prepared(request.prepared)?;
    let p = request.prepared;
    let config = planner.config();
    let source_capacity = original_capacity_bound(config.source_bytes()).map_err(BatchItemFailure::fatal)?;
    let question_capacity = original_capacity_bound(config.question_bytes()).map_err(BatchItemFailure::fatal)?;
    if request.kv_reservation_bytes != kv_bytes || kv_bytes != required.native.kv_bytes
        || kv_bytes != config.budget().max_kv_bytes
        || p.model_work() != planner.options().max_model_work
        || !super::fits(p.source_reserved_work(), p.model_work())
        || !super::nonzero(p.source_reserved_work())
        || p.source_bytes() == 0 || p.source_bytes() > config.source_bytes()
        || p.source_capacity_bytes() > source_capacity
        || p.question_bytes() > config.question_bytes()
        || p.question_capacity_bytes() > question_capacity
        || (p.question_bytes() == 0) != (config.question_bytes() == 0)
        || config.source_bytes() != limits.transport.max_document_bytes {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    if p.max_result_bytes() != planner.max_result_bytes() || p.max_result_bytes() > envelope_bytes {
        return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
    }
    // The actual private operation includes source reconstruction and every
    // review, and must still obey the unchanged per-document declaration.
    p.input_encoding_work()?;
    Ok(())
}

#[cfg(test)] mod tests;
