//! Complete original-document summaries on the storage-neutral NDJSON runner.
//! Exact aggregation keeps every candidate until the final root. Optional
//! synthesis uses independently verified quotations; bounded hierarchies retain
//! each evidence-selection pass. No continuation renews invocation allowances.
use std::{fmt, sync::Arc};
use serde::{Deserialize, Serialize};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchProcessor,
        BatchRequestContext, BatchWork, generation::GuardedOutput},
    execution_identity::{ExecutionIdentity, Sha256Digest},
    grammar::mask::MaskWorkLimits,
    native_engine::{artifact_bridge::ArtifactIdentity, constrained_int8, decode::DecodeStepControl,
        strict_int8::{Int8MemoryRequirement, Int8Work, StrictInt8Engine, STRICT_INT8_PROFILE,
            prefill::Int8PrefillLimits}},
    tasks::{extract::ExtractionVocabulary, ir::{PlanContext, TaskBudget}, mapreduce::{ExecutionError, MapReduceError},
        summarize::{SummaryOptions, SUMMARIZE_TASK_VERSION},
        source_planning::{SourcePlanningError, SourcePlanningLimits, SourceTaskPlanner,
            quantized::{Int8SourceError, long::{Int8SourceMapError, Int8SourceMapLimits,
                Int8SourceMapPreflight, PreparedInt8SourceMap, SourceMapTask,
                summary::{Int8CorpusSummaryError, Int8CorpusSummaryRun, Int8SummaryLimits, Int8SummaryPreflight,
                    synthesis::{Int8SummarySynthesisPreflight, Int8SummarySynthesisRun,
                        PreparedInt8SummarySynthesis, SummarySynthesisLimits, SourceSummarySynthesis,
                        hierarchy::{Int8SummaryHierarchyPreflight, Int8SummaryHierarchyRun,
                            PreparedInt8SummaryHierarchy, SummaryHierarchyLimits}}}}}}},
    tokenizer::untrusted::{SafeBpeWork, SafeBpeWorkLimits, UntrustedEncoding},
    validation::grounded_fields::{GroundingBudget, VerifiedSourceSpan},
};
pub(crate) mod encoding;
pub mod cohort;
pub mod memory;
pub mod semantic;

/// Frozen, reconstructed and admitted identities coexist before native work.
pub const SUMMARY_DOCUMENT_CHUNK_METADATA_BYTES: u64 = 32_768;
const MAX_SUMMARY_IDENTITY_BYTES: usize = 8192;

/// Records cannot replace the invocation's summary policy. Missing or null
/// arguments use this empty object; sequences and unknown keys are refused.
#[derive(Default)]
pub struct SummaryDocumentArgs {}
impl<'de> Deserialize<'de> for SummaryDocumentArgs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EmptyMap;
        impl<'de> serde::de::Visitor<'de> for EmptyMap {
            type Value = SummaryDocumentArgs;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an empty object of summary arguments")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                if map.next_key::<String>()?.is_some() {
                    return Err(serde::de::Error::custom("summary arguments cannot override the fixed policy"));
                }
                Ok(SummaryDocumentArgs {})
            }
        }
        deserializer.deserialize_map(EmptyMap)
    }
}

/// Fixed native map options and independent exact/evidence reduction policies.
/// Native source validation, evidence collection/lift and exact reducer scans
/// have separate invocation-wide ceilings; attempts and flushes renew none.
#[derive(Clone, Copy)]
pub struct Int8SummaryDocumentBatchConfig {
    pub options: SummaryOptions,
    pub synthesis_options: SummaryOptions,
    pub budget: TaskBudget,
    pub planning: SourcePlanningLimits,
    pub mapping: Int8SourceMapLimits,
    pub aggregation: Int8SummaryLimits,
    pub synthesis: Option<SummarySynthesisLimits>,
    /// Requires synthesis. Every permitted pass reserves maximum-context work.
    pub hierarchy: Option<SummaryHierarchyLimits>,
    pub max_model_work: Int8Work,
    pub max_mask_visits: u64,
    pub max_verification: GroundingBudget,
    pub max_synthesis_verification: GroundingBudget,
    pub max_summary_scan_steps: u64,
}
impl Int8SummaryDocumentBatchConfig {
    pub(crate) fn validate(&self) -> Result<(), BatchFault> {
        self.budget.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.planning.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.options.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.synthesis_options.validate().map_err(|_| BatchCode::InvalidLimits)?;
        self.mapping.validate(self.budget, self.planning).map_err(|_| BatchCode::InvalidLimits)?;
        self.aggregation.validate(self.mapping).map_err(|_| BatchCode::InvalidLimits)?;
        let map_schema = self.options.schema_source().map_err(|_| BatchCode::InvalidLimits)?;
        let synthesis_schema = self.synthesis_options.schema_source().map_err(|_| BatchCode::InvalidLimits)?;
        if map_schema.len() > self.planning.compiler.max_schema_bytes
            || synthesis_schema.len() > self.planning.compiler.max_schema_bytes
            || !self.mapping.reduction.validate()
            || self.mapping.chunks.context_tokens != self.planning.max_context_tokens
            || !(1..=64 * 1024 * 1024).contains(&self.mapping.chunks.max_input_bytes)
            || !positive(self.mapping.max_model_work) || !fits(self.mapping.max_model_work, self.max_model_work)
            || self.mapping.max_mask_visits > self.max_mask_visits
            || !valid_verification(self.planning.source.verification) {
            return Err(BatchCode::InvalidLimits.into());
        }
        if let Some(limits) = self.synthesis {
            limits.validate(self.planning).map_err(|_| BatchCode::InvalidLimits)?;
        }
        if let Some(limits) = self.hierarchy {
            if self.synthesis.is_none() { return Err(BatchCode::InvalidLimits.into()); }
            limits.validate().map_err(|_| BatchCode::InvalidLimits)?;
        }
        if !verification_fits(self.source_verification_reservation()?, self.max_verification)
            || !verification_fits(self.synthesis_verification_reservation(), self.max_synthesis_verification)
            || self.summary_scan_reservation() > self.max_summary_scan_steps {
            return Err(BatchCode::InvalidLimits.into());
        }
        let native = Int8MemoryRequirement::for_context(self.planning.max_context_tokens)
            .map_err(|_| BatchCode::InvalidLimits)?;
        if native.kv_bytes != self.budget.max_kv_bytes { return Err(BatchCode::Admission.into()); }
        self.retained_output_tokens()?;
        check_continuation_reserve(self)?;
        Ok(())
    }
    /// Includes the final synthesis call; exact aggregation has no continuation.
    pub fn continuation_passes(&self) -> usize {
        self.hierarchy.map_or(usize::from(self.synthesis.is_some()), |limits| limits.max_passes)
    }
    /// Full source verification authority for every possible native call.
    /// The maximum chunk count deliberately makes this stable before private IO.
    pub fn source_verification_reservation(&self) -> Result<GroundingBudget, BatchFault> {
        let calls = self.mapping.chunks.max_chunks.checked_add(self.continuation_passes())
            .ok_or(BatchCode::InvalidLimits)?;
        scale_verification(self.planning.source.verification, calls).ok_or_else(|| BatchCode::InvalidLimits.into())
    }
    /// Collection and lift share this one allowance across all neural passes.
    pub fn synthesis_verification_reservation(&self) -> GroundingBudget {
        self.synthesis.map_or_else(zero_verification, |limits| limits.verification)
    }
    pub fn summary_scan_reservation(&self) -> u64 {
        if self.synthesis.is_none() { self.aggregation.aggregation.max_scan_steps } else { 0 }
    }
    pub fn max_result_bytes(&self) -> u64 {
        if self.synthesis.is_none() { self.aggregation.max_result_bytes as u64 }
        else { self.mapping.reduction.max_result_bytes as u64 }
    }
    /// Composed results retain native discovery transcripts and every permitted
    /// continuation transcript. Exact aggregation retains semantic output only.
    pub(crate) fn retained_output_tokens(&self) -> Result<u64, BatchFault> {
        if self.synthesis.is_none() { return Ok(0); }
        (self.mapping.chunks.max_chunks as u64).checked_add(self.continuation_passes() as u64)
            .and_then(|calls| calls.checked_mul(u64::from(self.budget.max_output_tokens)))
            .ok_or_else(|| BatchCode::InvalidLimits.into())
    }
}

/// Actual-model-bound immutable factory. Each original document owns its
/// preparation/reconstruction tokenizer operation and opaque task commitments.
pub struct Int8SummaryDocumentBatchPlanner {
    planner: Arc<SourceTaskPlanner>, identity: ExecutionIdentity,
    config: Int8SummaryDocumentBatchConfig, owner: Arc<()>,
}
impl Int8SummaryDocumentBatchPlanner {
    pub fn for_model(model: &ArtifactIdentity, planner: Arc<SourceTaskPlanner>, identity: ExecutionIdentity,
        config: Int8SummaryDocumentBatchConfig) -> Result<Self, BatchFault> {
        check_model(&identity, model)?;
        Self::configured(planner, identity, config)
    }
    fn configured(planner: Arc<SourceTaskPlanner>, identity: ExecutionIdentity,
        config: Int8SummaryDocumentBatchConfig) -> Result<Self, BatchFault> {
        config.validate()?; check_identity_size(&identity)?;
        super::check_configuration(&planner, &identity, config.budget, config.planning, None)?;
        planner.map_document_encoding_workspace_bytes().map_err(|_| BatchCode::InvalidLimits)?;
        if identity.task_spec != SUMMARIZE_TASK_VERSION { return Err(BatchCode::Admission.into()); }
        Ok(Self { planner, identity, config, owner: Arc::new(()) })
    }
    pub fn with_map_document_encoding(mut self, policy: UntrustedEncoding, complete: SafeBpeWorkLimits)
        -> Result<Self, BatchFault> {
        let planner = encoding::configure(&self.planner, policy, complete)?;
        let mut identity = self.identity.clone(); identity.template_digest = *planner.template_digest();
        super::check_configuration(&planner, &identity, self.config.budget, self.config.planning, None)?;
        check_identity_size(&identity)?;
        self.planner = planner; self.identity = identity; self.reset_preparation_owner();
        Ok(self)
    }
    pub fn config(&self) -> &Int8SummaryDocumentBatchConfig { &self.config }
    pub fn execution_identity(&self) -> &ExecutionIdentity { &self.identity }
    pub fn base_execution_identity(&self) -> &ExecutionIdentity { &self.identity }
    pub fn retained_owners(&self) -> Arc<SourceTaskPlanner> { Arc::clone(&self.planner) }
    pub fn document_encoding(&self) -> &UntrustedEncoding { self.planner.document_encoding() }
    pub fn map_document_encoding_limits(&self) -> Option<SafeBpeWorkLimits> { self.planner.map_document_encoding_limits() }
    pub fn encoding_workspace_bytes(&self) -> Result<u64, BatchFault> {
        self.planner.map_document_encoding_workspace_bytes().map_err(|_| BatchCode::InvalidLimits.into())
    }
    pub(crate) fn encoding_recipe(&self) -> Result<Option<encoding::EncodingRecipe>, BatchFault> {
        encoding::recipe(&self.planner)
    }
    pub(crate) fn reset_preparation_owner(&mut self) { self.owner = Arc::new(()); }
    pub fn max_result_bytes(&self) -> u64 { self.config.max_result_bytes() }
    pub fn max_output_tokens(&self) -> u64 {
        // Construction checked the bounded chunks/passes/token arithmetic.
        if self.config.synthesis.is_none() { 0 } else {
            (self.config.mapping.chunks.max_chunks as u64 + self.config.continuation_passes() as u64)
                * u64::from(self.config.budget.max_output_tokens)
        }
    }
    pub(crate) fn owns(&self, prepared: &PreparedInt8SummaryDocument) -> Result<(), BatchItemFailure> {
        if !Arc::ptr_eq(&self.owner, &prepared.owner) { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
        encoding::verify_operation(&self.planner, &prepared.operation)
    }
    pub fn prepare_with_control<C: DecodeStepControl>(&self, source: String,
        _: SummaryDocumentArgs, control: &mut C) -> Result<PreparedInt8SummaryDocument, BatchItemFailure> {
        let operation = encoding::operation(&self.planner)?;
        let plan = self.plan(&source, &operation, control, false)?;
        let (expected, identities) = self.snapshot(&plan, control)?;
        drop(plan); poll(control)?;
        Ok(PreparedInt8SummaryDocument { source, expected, identities, owner: Arc::clone(&self.owner), operation })
    }
    fn plan<'s, C: DecodeStepControl>(&self, source: &'s str, operation: &SourceTaskPlanner,
        control: &mut C, fatal: bool) -> Result<NativePlan<'s>, BatchItemFailure> {
        self.plan_strategy(source, operation, control, fatal, None)
    }
    fn plan_strategy<'s, C: DecodeStepControl>(&self, source: &'s str, operation: &SourceTaskPlanner,
        control: &mut C, fatal: bool, selected: Option<constrained_int8::sparse::Int8JsonSparseLimits>)
        -> Result<NativePlan<'s>, BatchItemFailure> {
        encoding::verify_operation(&self.planner, operation)?; poll(control)?;
        let reject = |code| if fatal { BatchItemFailure::fatal(code) } else { BatchItemFailure::reject(code) };
        let c = &self.config;
        if source.is_empty() || source.len() > c.mapping.chunks.max_input_bytes {
            return Err(reject(BatchCode::DocumentLimit));
        }
        let context = PlanContext::new(&self.identity, c.budget)
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        let plan = match (c.synthesis, c.hierarchy) {
            (None, None) => {
                let task = SourceMapTask::Summarize(c.options);
                let capacity = operation.int8_map_capacity_with_control(&task, c.budget, &context,
                    c.planning, control).map_err(|e| map_failure(e.into(), fatal))?;
                let mut mapping = c.mapping;
                mapping.chunks = capacity.constrain_chunks(mapping.chunks).map_err(|e| map_failure(e.into(), fatal))?;
                let plan = match selected {
                    Some(selected) => operation.plan_int8_map_selected_with_control(source, &task, c.budget,
                        &context, c.planning, mapping, selected, control),
                    None => operation.plan_int8_map_with_control(source, &task, c.budget, &context,
                        c.planning, mapping, control),
                }.map_err(|e| map_failure(e, fatal))?;
                plan.check_summary(c.aggregation).map_err(|e| summary_failure(e, fatal))?;
                let proof = plan.preflight_metadata().summary_with_control(c.aggregation, control)
                    .map_err(|e| summary_failure(e, fatal))?;
                NativePlan::Aggregated { plan, proof, limits: c.aggregation }
            }
            (Some(limits), None) => {
                let request = SourceSummarySynthesis { map_options: c.options, synthesis_options: c.synthesis_options, limits };
                let plan = match selected {
                    Some(selected) => operation.plan_int8_summary_synthesis_selected_with_control(source, request,
                        c.budget, &context, c.planning, c.mapping, selected, control),
                    None => operation.plan_int8_summary_synthesis_with_control(source, request, c.budget,
                        &context, c.planning, c.mapping, control),
                }.map_err(|e| map_failure(e, fatal))?;
                NativePlan::Synthesized(plan)
            }
            (Some(limits), Some(hierarchy)) => {
                let request = SourceSummarySynthesis { map_options: c.options, synthesis_options: c.synthesis_options, limits };
                let plan = match selected {
                    Some(selected) => operation.plan_int8_summary_hierarchy_selected_with_control(source, request,
                        hierarchy, c.budget, &context, c.planning, c.mapping, selected, control),
                    None => operation.plan_int8_summary_hierarchy_with_control(source, request, hierarchy,
                        c.budget, &context, c.planning, c.mapping, control),
                }.map_err(|e| map_failure(e, fatal))?;
                NativePlan::Hierarchical(plan)
            }
            (None, Some(_)) => return Err(BatchItemFailure::fatal(BatchCode::InvalidLimits)),
        };
        let expected = plan.expected()?;
        if expected.chunk_count() == 0 || expected.chunk_count() > c.mapping.chunks.max_chunks
            || expected.source_span().byte_start != 0 || expected.source_span().byte_end != source.len()
            || plan.max_result_bytes() != self.max_result_bytes()
            || !positive(expected.work) || !fits(expected.work, c.mapping.max_model_work)
            || expected.masks == 0 || expected.masks > c.mapping.max_mask_visits {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        poll(control)?; Ok(plan)
    }
    fn snapshot<C: DecodeStepControl>(&self, plan: &NativePlan<'_>, control: &mut C)
        -> Result<(Expected, Vec<ExecutionIdentity>), BatchItemFailure> {
        let expected = plan.expected()?; let identities = plan.identities(control)?;
        if identities.len() != expected.chunk_count() || identities.is_empty() {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok((expected, identities))
    }
    fn compare<C: DecodeStepControl>(&self, plan: &NativePlan<'_>,
        prepared: &PreparedInt8SummaryDocument, control: &mut C) -> Result<(), BatchItemFailure> {
        self.owns(prepared)?;
        let (proof, identities) = self.snapshot(plan, control)?;
        if proof != prepared.expected || identities != prepared.identities {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        poll(control)
    }
}

/// Opaque native commitments seal the original source, task policies, all
/// continuation reservations and completed payload. No caller can fabricate one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Proof {
    Aggregated { map: Int8SourceMapPreflight, summary: Int8SummaryPreflight },
    Synthesized(Int8SummarySynthesisPreflight),
    Hierarchical(Int8SummaryHierarchyPreflight),
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Expected { proof: Proof, work: Int8Work, masks: u64 }
impl Expected {
    fn chunk_count(self) -> usize {
        match self.proof { Proof::Aggregated { map, .. } => map.chunk_count(),
            Proof::Synthesized(p) => p.chunk_count(), Proof::Hierarchical(p) => p.chunk_count() }
    }
    fn source_span(self) -> VerifiedSourceSpan {
        match self.proof { Proof::Aggregated { map, .. } => map.source_span(),
            Proof::Synthesized(p) => p.source_span(), Proof::Hierarchical(p) => p.source_span() }
    }
    fn verify_completed_with_control<C: DecodeStepControl>(&self, run: &Int8SummaryDocumentRun,
        control: &mut C) -> Result<(), BatchItemFailure> {
        poll(control)?;
        match (self.proof, run) {
            (Proof::Aggregated { summary, .. }, Int8SummaryDocumentRun::Aggregated(run)) =>
                summary.verify_completed_with_control(run, control).map_err(|e| summary_failure(e, true))?,
            (Proof::Synthesized(p), Int8SummaryDocumentRun::Synthesized(run)) =>
                p.verify_completed_with_control(run, control).map_err(|e| map_failure(e, true))?,
            (Proof::Hierarchical(p), Int8SummaryDocumentRun::Hierarchical(run)) =>
                p.verify_completed_with_control(run, control).map_err(|e| map_failure(e, true))?,
            _ => return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)),
        }
        poll(control)
    }
}
enum NativePlan<'s> {
    Aggregated { plan: PreparedInt8SourceMap<'s>, proof: Int8SummaryPreflight, limits: Int8SummaryLimits },
    Synthesized(PreparedInt8SummarySynthesis<'s>),
    Hierarchical(PreparedInt8SummaryHierarchy<'s>),
}
impl NativePlan<'_> {
    fn expected(&self) -> Result<Expected, BatchItemFailure> {
        let (proof, work, masks) = match self {
            Self::Aggregated { plan, proof, .. } => {
                let map = plan.preflight_metadata();
                (Proof::Aggregated { map, summary: *proof }, map.planned_work(), map.reserved_mask_visits())
            }
            Self::Synthesized(plan) => {
                let p = plan.preflight_metadata();
                (Proof::Synthesized(p), p.reserved_model_work().map_err(|e| map_failure(e, true))?,
                    p.reserved_mask_visits().map_err(|e| map_failure(e, true))?)
            }
            Self::Hierarchical(plan) => {
                let p = plan.preflight_metadata();
                (Proof::Hierarchical(p), p.reserved_model_work(), p.reserved_mask_visits())
            }
        };
        Ok(Expected { proof, work, masks })
    }
    fn max_result_bytes(&self) -> u64 {
        match self { Self::Aggregated { limits, .. } => limits.max_result_bytes as u64,
            Self::Synthesized(plan) => plan.max_result_bytes(), Self::Hierarchical(plan) => plan.max_result_bytes() }
    }
    fn identities<C: DecodeStepControl>(&self, control: &mut C) -> Result<Vec<ExecutionIdentity>, BatchItemFailure> {
        match self {
            Self::Aggregated { plan, .. } => copy_identities(plan.execution_identities(), control),
            Self::Synthesized(plan) => copy_identities(plan.execution_identities(), control),
            Self::Hierarchical(plan) => copy_identities(plan.execution_identities(), control),
        }
    }
    fn preflight<C: DecodeStepControl>(&self, identities: &[ExecutionIdentity],
        engine: &StrictInt8Engine<'_>, control: &mut C) -> Result<(), BatchItemFailure> {
        poll(control)?;
        if !clean(engine) || identities.is_empty() || identities.len() != self.expected()?.chunk_count()
            || self.identities(control)? != identities {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        for identity in identities {
            poll(control)?; check_model(identity, engine.artifact_identity()).map_err(BatchItemFailure::fatal)?;
        }
        // Composed executors retain the sealed discovery plan and perform its
        // full native preflight themselves before entering the first map.
        if let Self::Aggregated { plan, .. } = self {
            plan.preflight(identities, engine).map_err(|e| map_failure(e, true))?;
        }
        poll(control)
    }
    fn execute<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity], operation: &SourceTaskPlanner,
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Option<Int8PrefillLimits>, control: &mut C) -> Result<Int8SummaryDocumentRun, BatchItemFailure> {
        poll(control)?;
        match self {
            Self::Aggregated { plan, limits, .. } => match prefill {
                Some(prefill) => plan.execute_summary_layer_major_with_control(admitted, engine, vocabulary, limits, prefill, control),
                None => plan.execute_summary_with_control(admitted, engine, vocabulary, limits, control),
            }.map(Int8SummaryDocumentRun::Aggregated).map_err(|e| summary_failure(e, true)),
            Self::Synthesized(plan) => match prefill {
                Some(prefill) => plan.execute_layer_major_with_control(admitted, operation, engine, vocabulary, prefill, control),
                None => plan.execute_with_control(admitted, operation, engine, vocabulary, control),
            }.map(Int8SummaryDocumentRun::Synthesized).map_err(|e| map_failure(e, true)),
            Self::Hierarchical(plan) => match prefill {
                Some(prefill) => plan.execute_layer_major_with_control(admitted, operation, engine, vocabulary, prefill, control),
                None => plan.execute_with_control(admitted, operation, engine, vocabulary, control),
            }.map(Int8SummaryDocumentRun::Hierarchical).map_err(|e| map_failure(e, true)),
        }
    }
}
fn copy_identities<'a, C: DecodeStepControl>(rows: impl ExactSizeIterator<Item = &'a ExecutionIdentity>,
    control: &mut C) -> Result<Vec<ExecutionIdentity>, BatchItemFailure> {
    let mut identities = Vec::new();
    identities.try_reserve_exact(rows.len()).map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
    for identity in rows {
        poll(control)?; check_identity_size(identity).map_err(BatchItemFailure::fatal)?;
        identities.push(identity.clone());
    }
    poll(control)?; Ok(identities)
}

/// Original source and exact reconstruction evidence, never a caller-provided
/// native result. Compact tokenizer work remains consumed after preparation.
pub struct PreparedInt8SummaryDocument {
    source: String, expected: Expected, identities: Vec<ExecutionIdentity>,
    owner: Arc<()>, operation: Arc<SourceTaskPlanner>,
}
impl PreparedInt8SummaryDocument {
    pub fn chunk_count(&self) -> usize { self.expected.chunk_count() }
    pub fn native_chunks(&self) -> usize { self.expected.chunk_count() }
    pub fn planned_work(&self) -> Int8Work { self.expected.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.expected.masks }
    pub fn execution_identities(&self) -> &[ExecutionIdentity] { &self.identities }
    pub fn map_document_encoding_work(&self) -> Result<Option<SafeBpeWork>, BatchFault> {
        self.operation.map_document_encoding_work().map_err(|_| BatchCode::Admission.into())
    }
}
/// Preserve each existing native task's wire payload and semantic labels.
#[derive(Serialize)]
#[serde(untagged)]
pub enum Int8SummaryDocumentRun {
    Aggregated(Int8CorpusSummaryRun),
    Synthesized(Int8SummarySynthesisRun),
    Hierarchical(Int8SummaryHierarchyRun),
}
pub struct Int8SummaryDocumentAdmission<'a> {
    pub identities: &'a [ExecutionIdentity], pub model_work: Int8Work, pub mask_node_visits: u64,
    pub mask_limits: MaskWorkLimits, pub kv_reservation_bytes: u64, pub max_result_bytes: u64,
    pub max_output_tokens: u64, pub chunk_count: usize, pub native_chunks: usize,
}
pub trait Int8SummaryDocumentBatchAdmission {
    type Guard;
    fn admit(&mut self, request: Int8SummaryDocumentAdmission<'_>)
        -> Result<(Vec<ExecutionIdentity>, Self::Guard), BatchItemFailure>;
}

pub struct NativeInt8SummaryDocumentBatch<'p, 'e, 'w, 'v, A: Int8SummaryDocumentBatchAdmission> {
    planner: &'p Int8SummaryDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
    vocabulary: &'v ExtractionVocabulary, admission: A, ledger: Ledger, prefill: Option<Int8PrefillLimits>,
}
impl<'p, 'e, 'w, 'v, A: Int8SummaryDocumentBatchAdmission> NativeInt8SummaryDocumentBatch<'p, 'e, 'w, 'v, A> {
    pub fn new(planner: &'p Int8SummaryDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A) -> Result<Self, BatchFault> {
        capacity(planner, engine).map_err(|e| e.fault)?;
        Ok(Self { planner, engine, vocabulary, admission, ledger: Ledger::default(), prefill: None })
    }
    pub fn new_layer_major(planner: &'p Int8SummaryDocumentBatchPlanner, engine: &'e mut StrictInt8Engine<'w>,
        vocabulary: &'v ExtractionVocabulary, admission: A, prefill: Int8PrefillLimits) -> Result<Self, BatchFault> {
        prefill.validate().map_err(|_| BatchCode::InvalidLimits)?;
        let mut native = Self::new(planner, engine, vocabulary, admission)?;
        native.prefill = Some(prefill); Ok(native)
    }
    pub fn reserved_model_work(&self) -> Int8Work { self.ledger.work }
    pub fn reserved_mask_visits(&self) -> u64 { self.ledger.masks }
    pub fn reserved_verification(&self) -> GroundingBudget { self.ledger.verification }
    pub fn reserved_synthesis_verification(&self) -> GroundingBudget { self.ledger.synthesis_verification }
    pub fn reserved_summary_scan_steps(&self) -> u64 { self.ledger.summary_scan_steps }
    pub fn is_poisoned(&self) -> bool { self.ledger.failed || !clean(self.engine) }
}
impl<A: Int8SummaryDocumentBatchAdmission> BatchProcessor for NativeInt8SummaryDocumentBatch<'_, '_, '_, '_, A> {
    type Args = SummaryDocumentArgs;
    type Prepared = PreparedInt8SummaryDocument;
    type Output = GuardedOutput<Int8SummaryDocumentRun, A::Guard>;
    fn prepare(&mut self, _: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn prepare_with_control<C: DecodeStepControl>(&mut self, document: BatchDocument<Self::Args>, control: &mut C)
        -> Result<Self::Prepared, BatchItemFailure> {
        self.ledger.ready()?; self.ledger.failed = true;
        let result = (|| {
            poll(control)?; capacity(self.planner, self.engine)?;
            let operation = encoding::operation(&self.planner.planner)?;
            let plan = self.planner.plan(&document.text, &operation, control, false)?;
            let (expected, identities) = self.planner.snapshot(&plan, control)?;
            plan.preflight(&identities, self.engine, control)?;
            drop(plan); poll(control)?;
            Ok(PreparedInt8SummaryDocument { source: document.text, expected, identities,
                owner: Arc::clone(&self.planner.owner), operation })
        })();
        if !result.as_ref().is_err_and(|e: &BatchItemFailure| e.stop) && clean(self.engine) { self.ledger.failed = false; }
        result
    }
    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let work = prepared.planned_work(); BatchWork { forward_positions: work.forward_positions, projected_logits: work.projected_logits }
    }
    fn execute<C: DecodeStepControl>(&mut self, _: Self::Prepared, _: &mut C) -> Result<Self::Output, BatchItemFailure> {
        self.ledger.failed = true; Err(BatchItemFailure::fatal(BatchCode::InvalidExecution))
    }
    fn execute_with_context<C: DecodeStepControl>(&mut self, prepared: Self::Prepared,
        context: BatchRequestContext, control: &mut C) -> Result<Self::Output, BatchItemFailure> {
        if let Err(error) = self.planner.owns(&prepared) { self.ledger.failed = true; return Err(error); }
        self.ledger.begin(&self.planner.config, prepared.expected, context)?;
        let result = (|| {
            poll(control)?;
            let kv = capacity(self.planner, self.engine)?;
            let plan = self.planner.plan(&prepared.source, &prepared.operation, control, true)?;
            self.planner.compare(&plan, &prepared, control)?;
            plan.preflight(&prepared.identities, self.engine, control)?;
            let (admitted, guard) = self.admission.admit(Int8SummaryDocumentAdmission {
                identities: &prepared.identities, model_work: prepared.planned_work(),
                mask_node_visits: prepared.reserved_mask_visits(), mask_limits: self.planner.config.mapping.mask_limits,
                kv_reservation_bytes: kv, max_result_bytes: self.planner.max_result_bytes(),
                max_output_tokens: self.planner.max_output_tokens(),
                chunk_count: prepared.chunk_count(), native_chunks: prepared.native_chunks(),
            })?;
            poll(control)?;
            if admitted != prepared.identities { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
            let output = plan.execute(&admitted, &prepared.operation, self.engine, self.vocabulary, self.prefill, control)?;
            prepared.expected.verify_completed_with_control(&output, control)?;
            capacity(self.planner, self.engine)?; poll(control)?;
            Ok(GuardedOutput::new(output, guard))
        })();
        match result { Ok(output) => { self.ledger.failed = false; Ok(output) },
            Err(mut failure) => { failure.stop = true; Err(failure) } }
    }
}

fn clean(engine: &StrictInt8Engine<'_>) -> bool { !engine.is_poisoned() && engine.kv_cache().all_slots_have_len(0) }
fn capacity(planner: &Int8SummaryDocumentBatchPlanner, engine: &StrictInt8Engine<'_>) -> Result<u64, BatchItemFailure> {
    check_model(planner.execution_identity(), engine.artifact_identity()).map_err(BatchItemFailure::fatal)?;
    let c = planner.config;
    if !clean(engine) || engine.profile() != STRICT_INT8_PROFILE
        || engine.kv_cache().capacity_positions() != c.planning.max_context_tokens {
        return Err(BatchItemFailure::fatal(BatchCode::Admission));
    }
    Ok(c.budget.max_kv_bytes)
}
fn check_model(identity: &ExecutionIdentity, model: &ArtifactIdentity) -> Result<(), BatchFault> {
    constrained_int8::check_profile(identity).map_err(|_| BatchCode::Admission)?;
    if model.model_id != "Nanbeige4.2-3B" || model.revision != identity.source_revision
        || model.recipe_id != identity.quant_recipe
        || Sha256Digest::from_hex(&model.logical_model_sha256).ok() != Some(identity.logical_model_digest) {
        return Err(BatchCode::Admission.into());
    }
    Ok(())
}
fn positive(w: Int8Work) -> bool {
    w.forward_positions > 0 && w.projected_logits > 0 && w.attention_pairs > 0
        && w.projections.dot_products > 0 && w.projections.multiply_accumulates > 0
}
fn fits(a: Int8Work, b: Int8Work) -> bool {
    a.forward_positions <= b.forward_positions && a.projected_logits <= b.projected_logits
        && a.attention_pairs <= b.attention_pairs && a.projections.fits(b.projections)
}
fn check_identity_size(identity: &ExecutionIdentity) -> Result<(), BatchFault> {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.checked_sub(bytes.len()).ok_or_else(|| std::io::Error::other("summary identity bound"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    serde_json::to_writer(Counter(MAX_SUMMARY_IDENTITY_BYTES), identity).map_err(|_| BatchCode::InvalidLimits.into())
}
fn zero_verification() -> GroundingBudget { GroundingBudget { max_fields: 0, max_matches: 0, max_scan_steps: 0 } }
fn valid_verification(v: GroundingBudget) -> bool {
    (1..=1_000_000).contains(&v.max_fields) && (1..=1_000_000).contains(&v.max_matches) && v.max_scan_steps > 0
}
fn verification_fits(a: GroundingBudget, b: GroundingBudget) -> bool {
    a.max_fields <= b.max_fields && a.max_matches <= b.max_matches && a.max_scan_steps <= b.max_scan_steps
}
fn scale_verification(v: GroundingBudget, calls: usize) -> Option<GroundingBudget> {
    Some(GroundingBudget { max_fields: v.max_fields.checked_mul(calls)?,
        max_matches: v.max_matches.checked_mul(calls)?, max_scan_steps: v.max_scan_steps.checked_mul(calls as u64)? })
}
fn add_verification(a: GroundingBudget, b: GroundingBudget) -> Option<GroundingBudget> {
    Some(GroundingBudget { max_fields: a.max_fields.checked_add(b.max_fields)?,
        max_matches: a.max_matches.checked_add(b.max_matches)?, max_scan_steps: a.max_scan_steps.checked_add(b.max_scan_steps)? })
}
struct Ledger { work: Int8Work, masks: u64, verification: GroundingBudget,
    synthesis_verification: GroundingBudget, summary_scan_steps: u64,
    sequence: u64, epoch: u64, line: u64, failed: bool }
impl Default for Ledger {
    fn default() -> Self {
        Self { work: Int8Work::default(), masks: 0, verification: zero_verification(),
            synthesis_verification: zero_verification(), summary_scan_steps: 0,
            sequence: 0, epoch: 0, line: 0, failed: false }
    }
}
impl Ledger {
    fn ready(&self) -> Result<(), BatchItemFailure> {
        if self.failed { Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)) } else { Ok(()) }
    }
    fn begin(&mut self, c: &Int8SummaryDocumentBatchConfig, expected: Expected, context: BatchRequestContext)
        -> Result<(), BatchItemFailure> {
        self.ready()?; self.failed = true;
        if context.request_seq <= self.sequence || context.epoch == 0 || context.epoch < self.epoch || context.input_line <= self.line {
            return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
        }
        let exhausted = || BatchItemFailure::fatal(BatchCode::WorkLimit);
        let work = self.work.checked_add(expected.work).ok().filter(|&w| fits(w, c.max_model_work)).ok_or_else(exhausted)?;
        let masks = self.masks.checked_add(expected.masks).filter(|&n| n <= c.max_mask_visits).ok_or_else(exhausted)?;
        let verification = add_verification(self.verification,
            c.source_verification_reservation().map_err(BatchItemFailure::fatal)?)
            .filter(|&v| verification_fits(v, c.max_verification)).ok_or_else(exhausted)?;
        let synthesis_verification = add_verification(self.synthesis_verification, c.synthesis_verification_reservation())
            .filter(|&v| verification_fits(v, c.max_synthesis_verification)).ok_or_else(exhausted)?;
        let summary_scan_steps = self.summary_scan_steps.checked_add(c.summary_scan_reservation())
            .filter(|&n| n <= c.max_summary_scan_steps).ok_or_else(exhausted)?;
        // Commit only after every independent allowance fits.
        self.work = work; self.masks = masks; self.verification = verification;
        self.synthesis_verification = synthesis_verification; self.summary_scan_steps = summary_scan_steps;
        self.sequence = context.request_seq; self.epoch = context.epoch; self.line = context.input_line;
        Ok(())
    }
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), BatchItemFailure> {
    match control.prefill_checkpoint(0) { Some(cause) => Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))), None => Ok(()) }
}
fn map_failure(error: Int8SourceMapError, fatal: bool) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    let (code, stop) = match error {
        Int8SourceMapError::InvalidLimits => (BatchCode::InvalidLimits, true),
        Int8SourceMapError::EmptySource => (BatchCode::DocumentLimit, fatal),
        Int8SourceMapError::WorkLimit => (BatchCode::WorkLimit, fatal),
        Int8SourceMapError::Admission => (BatchCode::Admission, true),
        Int8SourceMapError::Allocation | Int8SourceMapError::Chunk(MapReduceError::AllocationRefused) => (BatchCode::Allocation, true),
        Int8SourceMapError::Chunk(MapReduceError::InvalidLimits) => (BatchCode::InvalidLimits, true),
        Int8SourceMapError::Chunk(MapReduceError::InputBudget) => (BatchCode::DocumentLimit, fatal),
        Int8SourceMapError::Chunk(MapReduceError::ChunkBudget | MapReduceError::TokenBudget
            | MapReduceError::TokenizerBudget) => (BatchCode::WorkLimit, fatal),
        Int8SourceMapError::Chunk(_) => (BatchCode::Planning, fatal),
        Int8SourceMapError::Source(error) => return source_failure(error, fatal),
        Int8SourceMapError::Reduction(ExecutionError::Task { source, .. }) => return source_failure(source, true),
        Int8SourceMapError::Reduction(ExecutionError::Checkpoint(error)) => return map_failure(Int8SourceMapError::Chunk(error), fatal),
        Int8SourceMapError::Reduction(error) => return reduction_failure(error, fatal),
    };
    if stop { BatchItemFailure::fatal(code) } else { BatchItemFailure::reject(code) }
}
fn summary_failure(error: Int8CorpusSummaryError, fatal: bool) -> BatchItemFailure {
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    match error {
        Int8CorpusSummaryError::Map(error) => map_failure(error, fatal),
        Int8CorpusSummaryError::Source(error) => source_failure(error, fatal),
        Int8CorpusSummaryError::Summary(error) => source_failure(Int8SourceError::Planning(SourcePlanningError::Summary(error)), fatal),
        Int8CorpusSummaryError::InvalidLimits => BatchItemFailure::fatal(BatchCode::InvalidLimits),
        Int8CorpusSummaryError::Execution(ExecutionError::Checkpoint(error)) => map_failure(Int8SourceMapError::Chunk(error), fatal),
        Int8CorpusSummaryError::Execution(ExecutionError::Task { source, .. }) => match source {
            crate::corpus::summarize::CorpusSummaryError::Pass(error) => source_failure(error, true),
            crate::corpus::summarize::CorpusSummaryError::Summary(error) =>
                source_failure(Int8SourceError::Planning(SourcePlanningError::Summary(error)), true),
            crate::corpus::summarize::CorpusSummaryError::Poisoned => BatchItemFailure::fatal(BatchCode::InvalidExecution),
        },
        Int8CorpusSummaryError::Execution(error) => reduction_failure(error, fatal),
        _ => BatchItemFailure::fatal(BatchCode::InvalidExecution),
    }
}

/// Preserve the finite resource authority through the storage-neutral summary
/// adapter. Native/source failures must not all become corrupt-completion errors.
fn source_failure(error: Int8SourceError, fatal: bool) -> BatchItemFailure {
    use crate::tasks::extract::{ExtractError, quantized::Int8ExtractError};
    use crate::native_engine::constrained_int8::Int8JsonError;
    if let Some(cause) = error.cancellation() { return BatchItemFailure::fatal(BatchFault::cancelled(cause)); }
    let mut failure = match error {
        Int8SourceError::Planning(SourcePlanningError::InputBudget) => BatchItemFailure::reject(BatchCode::DocumentLimit),
        Int8SourceError::Planning(SourcePlanningError::ContextBudget) => BatchItemFailure::reject(BatchCode::WorkLimit),
        Int8SourceError::Planning(SourcePlanningError::Extraction(error)
            | SourcePlanningError::Summary(crate::tasks::summarize::SummaryError::Extraction(error)))
        | Int8SourceError::Extraction(Int8ExtractError::Extraction(error)) => summary_extract_failure(error),
        Int8SourceError::Extraction(Int8ExtractError::Native(Int8JsonError::Decode(error))) =>
            summary_extract_failure(ExtractError::Decode(error)),
        error => super::execution_failure(error),
    };
    failure.stop |= fatal;
    failure
}
fn summary_extract_failure(error: crate::tasks::extract::ExtractError) -> BatchItemFailure {
    use crate::{tasks::extract::ExtractError, native_engine::constrained::JsonDecodeError,
        grammar::mask::MaskOracleError};
    match error {
        // The source encoder currently exposes these exact, static budget
        // categories through Contract. Unknown contracts keep their error.
        ExtractError::Contract("cumulative source encoding budget exceeded"
            | "source encoding work budget exceeded" | "source context token budget exceeded"
            | "source token budget exceeded" | "source encoding byte budget exceeded"
            | "source and context exceed aggregate byte or token budget")
        | ExtractError::Decode(JsonDecodeError::Mask(MaskOracleError::WorkBudgetExceeded { .. }
            | MaskOracleError::WorkCounterOverflow)) => BatchItemFailure::reject(BatchCode::WorkLimit),
        ExtractError::Decode(JsonDecodeError::Mask(MaskOracleError::AllocationRefused)) =>
            BatchItemFailure::fatal(BatchCode::Allocation),
        ExtractError::Decode(JsonDecodeError::Mask(MaskOracleError::InvalidWorkLimits)) =>
            BatchItemFailure::fatal(BatchCode::InvalidLimits),
        error => super::super::extraction_failure(error),
    }
}
fn reduction_failure<E>(error: ExecutionError<E>, fatal: bool) -> BatchItemFailure {
    let (code, stop) = match error {
        ExecutionError::InvalidLimits | ExecutionError::InvalidPolicy => (BatchCode::InvalidLimits, true),
        ExecutionError::EmptySource => (BatchCode::DocumentLimit, fatal),
        ExecutionError::WorkBudget => (BatchCode::WorkLimit, fatal),
        ExecutionError::ValueBudget | ExecutionError::LiveValueBudget | ExecutionError::TotalValueBudget
            | ExecutionError::ResultBudget => (BatchCode::OutputLineLimit, fatal),
        ExecutionError::AllocationRefused => (BatchCode::Allocation, true),
        ExecutionError::Serialization => (BatchCode::Serialization, true),
        _ => (BatchCode::InvalidExecution, true),
    };
    if stop { BatchItemFailure::fatal(code) } else { BatchItemFailure::reject(code) }
}

/// Reserve every permitted maximum-context continuation before source IO.
/// This quote is an upper bound, never an execution receipt.
fn check_continuation_reserve(c: &Int8SummaryDocumentBatchConfig) -> Result<(), BatchFault> {
    if c.synthesis.is_none() { return Ok(()); }
    let output = c.budget.max_output_tokens as usize;
    let prompt = c.planning.max_context_tokens.checked_sub(output)
        .map(|n| n.min(c.budget.max_input_tokens as usize)).filter(|&n| n > 0).ok_or(BatchCode::InvalidLimits)?;
    let pass = constrained_int8::planned_work(prompt, output).map_err(|_| BatchCode::InvalidLimits)?;
    let mut work = Int8Work::default();
    for _ in 0..c.continuation_passes() {
        work = work.checked_add(pass).map_err(|_| BatchCode::InvalidLimits)?;
    }
    let masks = c.mapping.mask_visits_per_chunk.checked_mul(c.continuation_passes() as u64)
        .ok_or(BatchCode::InvalidLimits)?;
    if !fits(work, c.mapping.max_model_work) || c.mapping.max_mask_visits <= masks {
        return Err(BatchCode::InvalidLimits.into());
    }
    Ok(())
}

#[cfg(test)] mod tests;
