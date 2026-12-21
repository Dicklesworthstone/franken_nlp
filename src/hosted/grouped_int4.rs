//! Charged resident INT4 models and execution on the existing blocking host.
//! No new runtime, active-catalog path, uncharged model constructor or fallback.

use super::*;
use crate::native_engine::strict_int4::weights::snapshot::Int4SnapshotError;
mod snapshot;
mod classify;
pub use classify::{Int4ClassificationMapHostConfig, int4_classification_document_corpus_requirements,
    int4_classification_document_corpus_cohort_requirements};
mod assay;
pub use assay::{Int4AssayHostLimits, Int4AssayHostRequirements, Int4AssayOperation};
mod assay_ner;
pub use assay_ner::{Int4NerAssayHostLimits, Int4NerAssayHostRequirements};
mod assay_extract;
pub use assay_extract::{Int4ExtractAssayHostLimits, Int4ExtractAssayHostRequirements};
mod assay_faithfulness;
pub use assay_faithfulness::{Int4FaithfulnessAssayHostLimits, Int4FaithfulnessAssayHostRequirements};
mod assay_sentiment;
pub use assay_sentiment::{Int4SentimentAssayHostLimits, Int4SentimentAssayHostRequirements};
mod sentiment;
pub use sentiment::{Int4SentimentHostLimits, Int4SentimentMapHostConfig,
    int4_sentiment_document_corpus_requirements};
mod sampled_sentiment;
pub use sampled_sentiment::{SampledSentimentDocumentBatchHostConfig,
    SampledSentimentHostLimits, SampledSentimentMapHostConfig};
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use sampled_sentiment::{SampledSentimentJobRequirements, int4_sampled_sentiment_job_requirements,
    SampledSentimentDocumentJobRequirements, int4_sampled_sentiment_document_job_requirements};
mod judge;
pub use judge::{Int4JudgeHostLimits, Int4FaithfulnessMapHostConfig, int4_faithfulness_document_corpus_requirements,
    int4_faithfulness_document_corpus_requirements_with_max_heads};
mod resolve;
pub use resolve::{Int4ResolveConfig, Int4ResolveCohortHostRequirements, Int4EntityCohortHostRequirements,
    HostedInt4EntityCorpus, Int4EntityCorpusError, Int4EntityCorpusHostConfig,
    Int4EntityCorpusHostRequirements, Int4EntityCorpusSummary, Int4EntityCorpusCohortSummary};
mod redact;
mod extract;
mod structured_cohort;
mod semantic;
pub use semantic::{Int4SemanticHostLimits, Int4SemanticHostRequirements,
    Int4SemanticCorpusConfig, Int4SemanticCorpusRequirements, int4_semantic_corpus_requirements,
    Int4SemanticObjectDocumentHostLimits, Int4SemanticObjectDocumentRequirements,
    int4_semantic_object_document_requirements, Int4SemanticObjectDocumentCorpusConfig,
    Int4SemanticObjectDocumentCorpusRequirements, int4_semantic_object_document_corpus_requirements};
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use semantic::{Int4SemanticJobRequirements, int4_semantic_job_requirements,
    Int4SemanticObjectDocumentJobHostLimits, Int4SemanticObjectDocumentJobRequirements,
    int4_semantic_object_job_requirements};
mod source_semantic;
pub use source_semantic::{Int4SourceSemanticHostLimits, Int4SourceSemanticHostRequirements,
    Int4SemanticSourceDocumentHostLimits, Int4SemanticSourceDocumentRequirements,
    int4_semantic_source_document_requirements,
    int4_source_semantic_document_corpus_requirements,
    int4_semantic_question_document_requirements, int4_semantic_question_document_corpus_requirements,
    Int4SourceSemanticCorpusConfig, Int4SourceSemanticCorpusRequirements,
    int4_source_semantic_corpus_requirements, int4_source_semantic_corpus_requirements_with_prefill};
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use source_semantic::{Int4SourceSemanticJobRequirements, int4_source_semantic_job_requirements,
    int4_source_semantic_job_requirements_with_prefill, Int4SemanticSourceDocumentJobRequirements,
    int4_semantic_source_document_job_requirements, int4_semantic_question_document_job_requirements};
mod extraction_map;
pub use extraction_map::{Int4ExtractionMapConfig, Int4ObjectExtractionMapConfig,
    int4_extraction_document_corpus_requirements, int4_extraction_document_object_corpus_requirements,
    int4_extraction_document_corpus_requirements_with_encoding,
    int4_extraction_document_object_corpus_requirements_with_encoding};
mod source;
mod source_map;
pub use source_map::{Int4SourceMapConfig, Int4SourceDocumentCorpusRequirement,
    int4_source_document_corpus_requirements, int4_question_document_corpus_requirements};
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use source_map::int4_question_document_job_requirements;
mod corpus;
pub use corpus::{Int4SourceCorpusConfig, Int4ExtractionCohortBatchResult, Int4SourceCohortBatchResult};
mod scored_batch;
pub use scored_batch::{Int4ScoredCohortHostLimits, Int4ScoredCohortBatchResult};
mod scored_cohort;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
mod scored_job;
mod prefill;
mod parallel;
pub use parallel::{HostedInt4ChatTeamResult, HostedInt4TeamResult, Int4ComputeReceipt,
    int4_chat_team_workspace_bytes, int4_chat_prefill_team_workspace_bytes, int4_task_team_workspace_bytes};
mod stream;
pub use stream::HostedInt4ChatStream;
pub mod batch;
use crate::tasks::classify::grouped_int4::Int4ClassificationError;
use crate::{
    artifact::converter::{ConversionSourceManifest, ConverterError, prepare_nanbeige42_input_with_checkpoint},
    native_engine::{
        decode::DecodeStepControl,
        generation::grouped_int4::{Int4GenerationBudget, bind_candidate_model},
        int4::PackedInt4Kernel,
        quant_algebra::MAX_MODEL_K,
        strict_int4::{Int4MemoryBudget, Int4MemoryRequirement, Int4ModelError, Int4ModelIdentity,
            Int4ModelLoadBudget, Int4ModelLoadRequirement, Int4ModelWeights, Int4RunBudget, StrictInt4Engine, StrictInt4Error},
    },
    tasks::chat::grouped_int4::{Int4ChatError, Int4ChatResult, PreparedInt4Chat},
    tokenizer::embedded::{PINNED_TOKENIZER_MODEL_BYTES, PINNED_TOKENIZER_CONFIG_BYTES},
};

/// Explicit source preparation, complete model conversion and allocator
/// allowances. The source must be the pinned ten-file closure, not a fnlpq.
/// Source/metadata and allocator allowances are modeled reserves, not RSS caps.
#[derive(Clone, Copy, Debug)]
pub struct Int4LoadLimits {
    pub model: Int4ModelLoadBudget,
    /// At least 128 MiB for prepared source metadata/snapshots, hash workspace
    /// and their construction. The host must raise this allowance when needed.
    pub source_preparation_bytes: u64,
    pub allocator_reserve_bytes: u64,
    pub run: RunLimits,
}
/// The exact ledger reservations made by this host, exclusive of its existing
/// runtime/preparation and RunLimits.cleanup_reserve_bytes. Not measured RSS.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int4LoadRequirements { pub resident_bytes: u64, pub staging_bytes: u64 }
impl Int4LoadLimits {
    /// Pure admission calculation shared with command-line preflight. No IO,
    /// allocation, runtime, source parse or hash is performed here.
    pub fn requirements(self, group_width: usize) -> Result<Int4LoadRequirements, HostedError> {
        self.run.validate()?;
        if self.source_preparation_bytes < 128 * 1024 * 1024 || self.allocator_reserve_bytes == 0 {
            return Err(HostedError::Limits("explicit source and allocator reserves required"));
        }
        let need = Int4ModelLoadRequirement::for_group_width(group_width).map_err(model_error)?;
        if need.peak_payload_bytes().map_err(model_error)? > self.model.max_payload_bytes
            || need.source_values > self.model.max_source_values || need.groups > self.model.max_groups
            || need.shard_revalidation_bytes > self.model.max_shard_revalidation_bytes {
            return Err(HostedError::Limits("whole INT4 model load budget"));
        }
        Ok(Int4LoadRequirements {
            resident_bytes: sum(&[need.weight_payload_bytes, self.allocator_reserve_bytes])?,
            staging_bytes: sum(&[self.source_preparation_bytes, need.scratch_payload_bytes])?,
        })
    }
}

/// Stage-specific causes remain available explicitly. Default diagnostics
/// intentionally exclude paths, prompts and nested arbitrary error messages.
pub enum Int4HostError {
    Source(ConverterError), Model(Int4ModelError), Native(StrictInt4Error), Chat(Int4ChatError),
    Snapshot(Int4SnapshotError), Classification(Int4ClassificationError),
    ClassificationMap(crate::tasks::classify::grouped_int4::long::Int4ClassificationMapError),
    Sentiment(crate::tasks::sentiment::grouped_int4::Int4SentimentError),
    SampledSentiment(crate::tasks::sentiment::sampled::SampledSentimentError),
    SampledSentimentMap(crate::tasks::sentiment::sampled::long::SampledSentimentMapError),
    SentimentMap(crate::tasks::sentiment::grouped_int4::long::Int4SentimentMapError),
    Judge(crate::tasks::judge::grouped_int4::Int4JudgeError),
    FaithfulnessMap(crate::tasks::judge::grouped_int4::faithfulness_map::Int4FaithfulnessMapError),
    Resolution(crate::corpus::native_resolve::grouped_int4::Int4ResolveError),
    Entities(crate::corpus::entities_int4::Int4EntityError),
    Redaction(crate::tasks::redact::grouped_int4::Int4RedactionError),
    Extraction(crate::tasks::extract::grouped_int4::Int4ExtractError),
    SemanticExtraction(crate::tasks::extract::semantic::grouped_int4::Int4SemanticError),
    SemanticObjectDocument(crate::tasks::extract::semantic::grouped_int4::document::Int4SemanticObjectDocumentError),
    SourceSemantic(crate::tasks::source_planning::grouped_int4::semantic::Int4SourceSemanticError),
    SemanticSourceDocument(crate::batch::source::grouped_int4::document::semantic::Int4SemanticSourceDocumentError),
    ExtractionMap(crate::batch::extract::grouped_int4::long::Int4ExtractionMapError),
    ObjectExtractionMap(crate::batch::extract::grouped_int4::long::object::Int4ObjectExtractionMapError),
    SourceTask(crate::tasks::source_planning::grouped_int4::Int4SourceError),
    SourceMap(crate::tasks::source_planning::grouped_int4::long::Int4SourceMapError),
    SourceSummary(crate::tasks::source_planning::grouped_int4::long::summary::Int4CorpusSummaryError),
    SourceKeyphrases(crate::tasks::source_planning::grouped_int4::long::keyphrases::Int4CorpusKeyphraseError),
}
impl fmt::Display for Int4HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Source(_) => "INT4 source preparation refused",
            Self::Model(_) => "INT4 complete model conversion refused",
            Self::Native(_) => "INT4 native engine construction refused",
            Self::Chat(_) => "INT4 chat execution or finalization refused",
            Self::Snapshot(_) => "INT4 local snapshot loading or persistence refused",
            Self::Classification(_) => "INT4 classification execution or finalization refused",
            Self::ClassificationMap(_) => "INT4 complete-document classification mapping or aggregation refused",
            Self::Sentiment(_) => "INT4 sentiment execution or finalization refused",
            Self::SampledSentiment(_) => "INT4 sampled sentiment execution or finalization refused",
            Self::SampledSentimentMap(_) => "INT4 complete-document sampled sentiment mapping or aggregation refused",
            Self::SentimentMap(_) => "INT4 complete-document sentiment mapping or aggregation refused",
            Self::Judge(_) => "INT4 complete judgment execution or finalization refused",
            Self::FaithfulnessMap(_) => "INT4 complete-source faithfulness mapping or evidence reduction refused",
            Self::Resolution(_) => "INT4 entity resolution scoring or clustering refused",
            Self::Entities(_) => "INT4 original-document entity discovery or resolution refused",
            Self::Redaction(_) => "INT4 redaction detection, editing or verification refused",
            Self::Extraction(_) => "INT4 schema extraction execution or finalization refused",
            Self::SemanticExtraction(_) => "INT4 extraction second-reader execution or finalization refused",
            Self::SemanticObjectDocument(_) => "INT4 complete-object extraction or full-source field review refused",
            Self::SourceSemantic(_) => "INT4 summary or answer second-reader execution or finalization refused",
            Self::SemanticSourceDocument(_) => "INT4 complete-document summary or answer generation and full-source review refused",
            Self::ExtractionMap(_) => "INT4 complete-document extraction or reduction refused",
            Self::ObjectExtractionMap(_) => "INT4 complete-document root-object reconciliation refused",
            Self::SourceTask(_) => "INT4 source task execution or finalization refused",
            Self::SourceMap(_) => "INT4 complete-document source mapping refused",
            Self::SourceSummary(_) => "INT4 complete-document cited-summary reduction refused",
            Self::SourceKeyphrases(_) => "INT4 complete-document keyphrase ranking refused",
        })
    }
}
impl fmt::Debug for Int4HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Display::fmt(self, f) }
}
impl Error for Int4HostError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Source(e) => Some(e), Self::Model(e) => Some(e), Self::Native(e) => Some(e),
            Self::Chat(e) => Some(e), Self::Snapshot(e) => Some(e), Self::Classification(e) => Some(e),
            Self::ClassificationMap(e) => Some(e),
            Self::Sentiment(e) => Some(e), Self::SentimentMap(e) => Some(e),
            Self::SampledSentiment(e) => Some(e),
            Self::SampledSentimentMap(e) => Some(e),
            Self::Judge(e) => Some(e), Self::FaithfulnessMap(e) => Some(e), Self::Resolution(e) => Some(e),
            Self::Entities(e) => Some(e), Self::Redaction(e) => Some(e),
            Self::Extraction(e) => Some(e), Self::ExtractionMap(e) => Some(e), Self::SourceTask(e) => Some(e),
            Self::ObjectExtractionMap(e) => Some(e),
            Self::SemanticExtraction(e) => Some(e),
            Self::SemanticObjectDocument(e) => Some(e),
            Self::SourceSemantic(e) => Some(e),
            Self::SemanticSourceDocument(e) => Some(e),
            Self::SourceMap(e) => Some(e), Self::SourceSummary(e) => Some(e), Self::SourceKeyphrases(e) => Some(e) }
    }
}
fn source_error(error: ConverterError) -> HostedError {
    match error.cancellation_kind() {
        Some(cause) => model_error(Int4ModelError::Cancelled(cause)),
        None => HostedError::Int4(Int4HostError::Source(error)),
    }
}
fn model_error(error: Int4ModelError) -> HostedError { HostedError::Int4(Int4HostError::Model(error)) }
fn native_error(error: StrictInt4Error) -> HostedError { HostedError::Int4(Int4HostError::Native(error)) }
fn chat_error(error: Int4ChatError) -> HostedError { HostedError::Int4(Int4HostError::Chat(error)) }

struct ResidentModel {
    // Storage drops before its weight charge, then the runtime-domain lease.
    loaded: Charged<Int4ModelWeights>, lease: EngineLease,
}
/// Clones share one immutable model and one process-ledger charge. Models
/// cannot be imported from uncharged weights or used across resource domains.
#[derive(Clone)]
pub struct ResidentInt4 { inner: Arc<ResidentModel> }
impl ResidentInt4 {
    pub fn model_identity(&self) -> &Int4ModelIdentity { self.inner.loaded.value.identity() }
    pub fn resources(&self) -> &Arc<EngineResources> { self.inner.lease.resources() }
    pub(super) fn weights(&self) -> &Int4ModelWeights { &self.inner.loaded.value }
}

impl NlpEngine {
    /// Verify the pinned source closure and convert it on the real blocking
    /// coordinator. All reservations precede source access. The strict source
    /// directory is never searched for alternate weights, and no output file
    /// or canonical artifact is created. All source hash passes poll the same
    /// control between bounded chunks; individual filesystem calls remain
    /// synchronous and ownership lasts through actual physical cleanup.
    pub fn load_source_candidate_int4(&self, source_dir: PathBuf, source_manifest: PathBuf,
        group_width: usize, limits: Int4LoadLimits, cancellation: CancellationToken)
        -> Result<ResidentInt4, HostedError> {
        dispatch::preflight(self, limits.run)?;
        let needed = limits.requirements(group_width)?;
        if source_dir.as_os_str().is_empty() || source_manifest.as_os_str().is_empty() {
            return Err(HostedError::Limits("explicit source directory and pinned manifest required"));
        }
        let lease = self.resources().acquire_lease();
        let resident = Pending::reserve(&lease, MemoryClass::Weights, needed.resident_bytes)?;
        let staging = Pending::reserve(&lease, MemoryClass::Staging, needed.staging_bytes)?;
        dispatch::run(self, limits.run, cancellation, move |control| {
            let source = allocate(staging, || {
                let manifest = ConversionSourceManifest::load_pinned_with_checkpoint(
                    &source_manifest, || control.prefill_checkpoint(0),
                ).map_err(source_error)?;
                checkpoint(control)?;
                prepare_nanbeige42_input_with_checkpoint(
                    &source_dir, manifest, true, (2 * MAX_MODEL_K) as u64,
                    || control.prefill_checkpoint(0),
                ).map_err(source_error)
            })?;
            checkpoint(control)?;
            let assets = source.value.materialized_sources();
            check_tokenizer(&assets.tokenizer_model, &assets.tokenizer_config)?;
            let loaded = allocate(resident, || Int4ModelWeights::from_prepared(&source.value,
                group_width, limits.model, control).map_err(model_error))?;
            drop(source);
            Ok(ResidentInt4 { inner: Arc::new(ResidentModel { loaded, lease }) })
        })
    }

    /// Execute a pinned chat/text request using an explicit hardware-checked
    /// kernel (pass PackedInt4Kernel::scalar() for the conservative default).
    /// The resident model, prepared transcript and all memory guards stay in
    /// the closure until its physical completion, even if its wrapper cancels.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_int4_chat(&self, model: &ResidentInt4, prepared: PreparedInt4Chat,
        request_seq: u64, native: NativeLimits, max_sampler_bytes: u64, kernel: PackedInt4Kernel,
        cancellation: CancellationToken) -> Result<HostedOutput<Int4ChatResult>, HostedError> {
        prefill::execute(self, model, prepared, request_seq, native, max_sampler_bytes,
            kernel, None, cancellation)
    }
}
fn native_requirements(prepared: &PreparedInt4Chat, sequence: u64, native: NativeLimits,
    sampler: u64) -> Result<Int4MemoryRequirement, HostedError> {
    native.run.validate()?;
    if sequence == 0 || sampler == 0 || native.allocator_reserve_bytes == 0 {
        return Err(HostedError::Limits("sequence, sampler and allocator reserves required"));
    }
    let required = Int4MemoryRequirement::for_context(native.context_tokens, prepared.native_plan().group_width())
        .map_err(native_error)?;
    if prepared.planned_work().forward_positions > native.context_tokens as u64
        || required.kv_bytes > prepared.task_plan().ir().budget().max_kv_bytes
        || prepared.native_plan().sampler_bytes() > sampler {
        return Err(HostedError::Limits("INT4 native task preflight"));
    }
    Ok(required)
}
fn check_tokenizer(model: &[u8], config: &[u8]) -> Result<(), HostedError> {
    if model != PINNED_TOKENIZER_MODEL_BYTES || config != PINNED_TOKENIZER_CONFIG_BYTES {
        return Err(HostedError::ModelIdentity);
    }
    Ok(())
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), HostedError> {
    match control.prefill_checkpoint(0) {
        Some(cause) => Err(model_error(Int4ModelError::Cancelled(cause))), None => Ok(()),
    }
}

#[cfg(test)] mod tests;
