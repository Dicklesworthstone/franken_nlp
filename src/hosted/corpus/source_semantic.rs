//! Resident cited INT8 summaries and passage answers with complete-source review.
//! Generation and the correlated reader share one invocation, work ledger and
//! optional CPU team. A failed stage never publishes a successful combined item.
/// Complete-document summary/answer populations with original-source review.
pub mod document;

use super::*;
use crate::{
    batch::source::quantized::semantic::{Int8SemanticSourceAdmission,
        Int8SemanticSourceBatchAdmission, Int8SemanticSourceBatchLimits,
        Int8SemanticSourceBatchPlanner, Int8SemanticSourceBatchTask, NativeInt8SemanticSourceBatch},
    hosted::source_semantic::Int8SourceSemanticHostLimits,
    native_engine::{constrained_int8, simd::Int8Kernel,
        strict_int8::{StrictInt8Engine, prefill::Int8PrefillLimits}},
    tasks::{ir::TaskBudget, judge::JudgeLimits, source_planning::{SourcePlanningLimits,
        quantized::semantic::{Int8SourceSemanticOptions, SourceSemanticInputFacts}}},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

/// Simultaneous admitted payload, excluding resident weights, caller-owned
/// preparation and dispatch cleanup. Preparation is already included in input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SourceSemanticCorpusRequirements {
    pub native: Int8MemoryRequirement,
    pub native_workspace_bytes: u64,
    pub preparation_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub team_workspace_bytes: u64,
}
impl Int8SourceSemanticCorpusRequirements {
    pub fn total_bytes(self) -> Result<u64, HostedError> {
        sum(&[self.native.kv_bytes, self.native_workspace_bytes, self.input_bytes,
            self.output_bytes, self.team_workspace_bytes])
    }
}

/// Quote the complete source, question/passage layout and all review plans
/// before private population or model IO. Transport's text ceiling alone is
/// insufficient for QA: planning also bounds question plus all passages and
/// their canonical manifest. Population size changes work, not resident size.
#[allow(clippy::too_many_arguments)]
pub fn int8_source_semantic_corpus_requirements(source: TaskBudget,
    options: &Int8SourceSemanticOptions, judge_planning: JudgeLimits,
    input: SourceSemanticInputFacts, encoding: &UntrustedEncoding,
    encoding_work_limits: Option<SafeBpeWorkLimits>, work: Int8SemanticSourceBatchLimits,
    limits: CorpusLimits, prefill: Option<Int8PrefillLimits>, compute_threads: Option<usize>)
    -> Result<Int8SourceSemanticCorpusRequirements, HostedError> {
    options.validate().map_err(HostedError::SourceSemantic)?;
    work.validate_item(options.max_model_work).map_err(HostedError::BatchSetup)?;
    semantic::validate_judge_planning(judge_planning)?;
    let ledger = semantic::encoding_ledger_bytes(encoding, encoding_work_limits)?;
    if options.limits.max_output_bytes > limits.transport.max_output_line_bytes as u64
        || input.source_bytes > limits.transport.max_document_bytes
        || input.question_bytes > limits.transport.max_document_bytes {
        return Err(HostedError::Limits("INT8 source review complete result envelope"));
    }
    let transport = limits.reservation_bytes()?;
    let required = semantic_host(limits, work).requirements_with_schedule(source,
        options.judge_budget, options.limits, judge_planning, input, encoding, prefill)?;
    let staging = transport.checked_sub(limits.preparation_reserve_bytes)
        .ok_or(HostedError::Limits("INT8 source review population preparation arithmetic"))?;
    let preparation_bytes = sum(&[required.preparation_bytes, ledger])?;
    let quote = Int8SourceSemanticCorpusRequirements {
        native: required.native, native_workspace_bytes: required.native_workspace_bytes,
        preparation_bytes, input_bytes: sum(&[preparation_bytes, staging])?,
        output_bytes: required.output_bytes,
        team_workspace_bytes: semantic::team_bytes(prefill, compute_threads)?,
    };
    quote.total_bytes()?;
    Ok(quote)
}

fn input_ceiling(task: Int8SemanticSourceBatchTask, planning: SourcePlanningLimits,
    options: &Int8SourceSemanticOptions, limits: CorpusLimits)
    -> Result<SourceSemanticInputFacts, HostedError> {
    if planning.max_input_bytes != limits.transport.max_document_bytes
        || !(1..=64 * 1024 * 1024).contains(&planning.max_input_bytes)
        || !(1..=262_144).contains(&planning.max_context_tokens)
        || planning.max_context_tokens > limits.native.context_tokens
        || !(1..=1024).contains(&planning.max_passages) {
        return Err(HostedError::Limits("INT8 source review complete input planning"));
    }
    let answer = matches!(task, Int8SemanticSourceBatchTask::Answer { .. });
    Ok(SourceSemanticInputFacts {
        source_bytes: planning.max_input_bytes.min(options.limits.max_source_bytes),
        question_bytes: if answer { planning.max_input_bytes.min(options.limits.max_claim_bytes) } else { 0 },
        passage_count: if answer { planning.max_passages } else { 0 },
    })
}
fn semantic_host(limits: CorpusLimits, work: Int8SemanticSourceBatchLimits) -> Int8SourceSemanticHostLimits {
    Int8SourceSemanticHostLimits { native: limits.native, masks: work.masks.per_mask,
        max_mask_node_visits: work.masks.max_visits_per_item,
        preparation_reserve_bytes: limits.preparation_reserve_bytes }
}

/// The compiler, vocabulary and output charge stay owned through serialization,
/// flush and physical worker join, including formation failure and panic.
pub(super) struct SourceSemanticAssets {
    pub(super) planner: Arc<Int8SemanticSourceBatchPlanner>,
    pub(super) vocabulary: Arc<ExtractionVocabulary>,
    _output: Pending,
    _lease: EngineLease,
}
impl SourceSemanticAssets {
    pub(super) fn admit(host: &NlpEngine, planner: Arc<Int8SemanticSourceBatchPlanner>,
        vocabulary: Arc<ExtractionVocabulary>, output_bytes: u64) -> Result<Arc<Self>, HostedError> {
        let lease = host.resources().acquire_lease();
        let output = Pending::reserve(&lease, MemoryClass::JobBuffers, output_bytes)?;
        Ok(Arc::new(Self { planner, vocabulary, _output: output, _lease: lease }))
    }
}
struct SourceSemanticStream {
    assets: Arc<SourceSemanticAssets>,
    limits: CorpusLimits,
    required: Int8SourceSemanticCorpusRequirements,
    prefill: Option<Int8PrefillLimits>,
}
impl NlpEngine {
    /// Process cited summaries or passage answers using one resident INT8
    /// engine. Each explicit review checks the complete original evidence;
    /// it remains a same-model uncalibrated diagnostic, not an acceptance rule.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int8_semantic_source<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SemanticSourceBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, reader: R, writer: W, cancellation: CancellationToken)
        -> Result<BatchSummary, HostedError>
    where R: BufRead + Send + 'static, W: Write + Send + 'static {
        self.corpus_int8_semantic_source_scheduled(model, planner, vocabulary, limits,
            None, None, reader, writer, cancellation)
    }

    /// Optional bounded prompt morsels and one persistent team cover both
    /// stages and every record. Original deadline/cancellation/work ceilings
    /// survive flushes. The terminal frame follows physical worker join.
    #[allow(clippy::too_many_arguments)]
    pub fn corpus_int8_semantic_source_scheduled<R, W>(&self, model: &ResidentInt8,
        planner: Arc<Int8SemanticSourceBatchPlanner>, vocabulary: Arc<ExtractionVocabulary>,
        limits: CorpusLimits, prefill: Option<Int8PrefillLimits>, team: Option<(Int8Kernel, usize)>,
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
        let required = planner_requirements(&planner, limits, prefill, team.map(|(_, width)| width))?;
        let assets = SourceSemanticAssets::admit(self, planner, vocabulary, required.output_bytes)?;
        scored::run(self, model, SourceSemanticStream { assets, limits, required, prefill }, limits,
            prefill, team, reader, writer, cancellation)
    }
}
fn planner_requirements(planner: &Int8SemanticSourceBatchPlanner, limits: CorpusLimits,
    prefill: Option<Int8PrefillLimits>, threads: Option<usize>)
    -> Result<Int8SourceSemanticCorpusRequirements, HostedError> {
    planner.task().validate_semantic(planner.options()).map_err(HostedError::BatchSetup)?;
    let input = input_ceiling(*planner.task(), planner.planning_limits(), planner.options(), limits)?;
    int8_source_semantic_corpus_requirements(planner.source_budget(), planner.options(),
        planner.judge_planning_limits(), input, planner.document_encoding(), planner.encoding_work_limits(),
        planner.limits(), limits, prefill, threads)
}
impl scored::CorpusTask for SourceSemanticStream {
    fn identity(&self) -> &ExecutionIdentity { self.assets.planner.base_execution_identity() }
    fn retain_for_join(&self) -> Option<Box<dyn Send>> { Some(Box::new(Arc::clone(&self.assets))) }
    fn validate(&self, model: &ArtifactIdentity, limits: CorpusLimits,
        native: Int8MemoryRequirement) -> Result<u64, HostedError> {
        let planner = &self.assets.planner;
        check_model_identity(model, planner.judge_identity())?;
        let actual = planner_requirements(planner, limits, self.prefill, None)?;
        if actual.native != native || actual.native != self.required.native
            || actual.input_bytes != self.required.input_bytes
            || actual.output_bytes != self.required.output_bytes
            || actual.native_workspace_bytes != self.required.native_workspace_bytes {
            return Err(HostedError::Limits("INT8 source review population admitted geometry"));
        }
        actual.preparation_bytes.checked_sub(limits.preparation_reserve_bytes)
            .ok_or(HostedError::Limits("INT8 source review population extra preparation"))
    }
    #[allow(clippy::too_many_arguments)]
    fn execute<R: BufRead, W: Write>(self, engine: &mut StrictInt8Engine<'_>,
        admission: CorpusAdmission<'_>, prefill: Option<Int8PrefillLimits>,
        reader: &mut R, writer: &mut W, limits: BatchLimits, defer: bool,
        control: &mut RunControl) -> Result<scored::Completion, HostedError> {
        let assets = self.assets;
        let input_ceiling = input_ceiling(*assets.planner.task(), assets.planner.planning_limits(),
            assets.planner.options(), self.limits)?;
        let admission = SourceSemanticAdmission { inner: admission, assets: Arc::clone(&assets),
            host: semantic_host(self.limits, assets.planner.limits()), input_ceiling,
            preparation_bytes: self.required.preparation_bytes, output_bytes: self.required.output_bytes,
            prefill };
        let mut processor = match prefill {
            None => NativeInt8SemanticSourceBatch::new_shared(Arc::clone(&assets.planner),
                engine, &assets.vocabulary, admission),
            Some(prefill) => NativeInt8SemanticSourceBatch::new_shared_layer_major(
                Arc::clone(&assets.planner), engine, &assets.vocabulary, admission, prefill),
        }.map_err(HostedError::BatchSetup)?;
        scored::execute_stream(reader, writer, &mut processor, limits, defer, control)
    }
}

pub(super) struct SourceSemanticAdmission<'a> {
    pub(super) inner: CorpusAdmission<'a>,
    pub(super) assets: Arc<SourceSemanticAssets>,
    pub(super) host: Int8SourceSemanticHostLimits,
    pub(super) input_ceiling: SourceSemanticInputFacts,
    pub(super) preparation_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) prefill: Option<Int8PrefillLimits>,
}
impl Int8SemanticSourceBatchAdmission for SourceSemanticAdmission<'_> {
    type Guard = Arc<SourceSemanticAssets>;
    fn admit(&mut self, request: Int8SemanticSourceAdmission<'_>)
        -> Result<(ExecutionIdentity, Self::Guard), BatchItemFailure> {
        for identity in [request.identity, request.judge_identity] {
            check_model_identity(self.inner.model, identity)
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        }
        check_request(&self.assets.planner, self.host, self.prefill,
            self.inner.kv_bytes, self.inner.output_bytes, self.input_ceiling,
            self.preparation_bytes, self.output_bytes, &request)?;
        Ok((request.identity.clone(), Arc::clone(&self.assets)))
    }
}

#[allow(clippy::too_many_arguments)]
fn check_request(planner: &Int8SemanticSourceBatchPlanner, host: Int8SourceSemanticHostLimits,
    prefill: Option<Int8PrefillLimits>, kv_bytes: u64, envelope_bytes: u64,
    input_ceiling: SourceSemanticInputFacts, preparation_bytes: u64, output_bytes: u64,
    request: &Int8SemanticSourceAdmission<'_>) -> Result<(), BatchItemFailure> {
    let fail = || BatchItemFailure::fatal(BatchCode::Admission);
    for identity in [request.identity, request.judge_identity] {
        constrained_int8::check_profile(identity).map_err(|_| fail())?;
    }
    let work = planner.limits();
    let facts = request.input_facts;
    if request.identity.task_spec != planner.task().built_in().spec().identity()
        || request.judge_identity.task_spec != "judge-v1"
        || request.model_work != planner.options().max_model_work
        || !fits(request.model_work, work.max_model_work)
        || !nonzero(request.source_reserved_work)
        || !fits(request.source_reserved_work, request.model_work)
        || request.source_reserved_work.forward_positions > host.native.context_tokens as u64
        || request.mask_node_visits != work.masks.max_visits_per_item
        || request.mask_limits != work.masks.per_mask || request.kv_reservation_bytes != kv_bytes
        || request.source_budget != planner.source_budget() || request.judge_budget != planner.judge_budget()
        || request.semantic_limits != planner.semantic_limits()
        || !same_planning(request.judge_planning_limits, planner.judge_planning_limits())
        || facts.source_bytes == 0 || facts.source_bytes > input_ceiling.source_bytes
        || facts.question_bytes > input_ceiling.question_bytes || facts.passage_count > input_ceiling.passage_count
        || (facts.passage_count == 0) != (input_ceiling.passage_count == 0)
        || (facts.question_bytes == 0) != (input_ceiling.question_bytes == 0)
        || request.input_encoding != planner.document_encoding()
        || request.encoding_work_limits != planner.encoding_work_limits() {
        return Err(fail());
    }
    if request.max_result_bytes != planner.max_result_bytes() || request.max_result_bytes > envelope_bytes {
        return Err(BatchItemFailure::fatal(BatchCode::OutputLineLimit));
    }
    let actual = host.requirements_with_schedule(request.source_budget, request.judge_budget,
        request.semantic_limits, request.judge_planning_limits, facts,
        request.input_encoding, prefill).map_err(|_| fail())?;
    let ledger = semantic::encoding_ledger_bytes(request.input_encoding, request.encoding_work_limits)
        .map_err(|_| fail())?;
    if actual.native.kv_bytes != kv_bytes
        || sum(&[actual.preparation_bytes, ledger]).map_err(|_| fail())? > preparation_bytes
        || actual.output_bytes > output_bytes {
        return Err(fail());
    }
    Ok(())
}
fn fits(work: Int8Work, cap: Int8Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn nonzero(work: Int8Work) -> bool {
    work.forward_positions != 0 && work.projected_logits != 0 && work.attention_pairs != 0
        && work.projections.dot_products != 0 && work.projections.multiply_accumulates != 0
}
fn same_planning(a: JudgeLimits, b: JudgeLimits) -> bool {
    a.max_total_prompt_tokens == b.max_total_prompt_tokens
        && a.max_total_candidate_tokens == b.max_total_candidate_tokens
        && a.max_total_projected_logits == b.max_total_projected_logits
        && a.max_output_bytes == b.max_output_bytes
        && a.per_head.max_candidates == b.per_head.max_candidates
        && a.per_head.max_total_tokens == b.per_head.max_total_tokens
        && a.per_head.max_nodes == b.per_head.max_nodes && a.per_head.max_depth == b.per_head.max_depth
        && a.per_head.max_candidate_id_bytes == b.per_head.max_candidate_id_bytes
        && a.per_head.max_projected_logits == b.per_head.max_projected_logits
}

#[cfg(test)] mod tests;
