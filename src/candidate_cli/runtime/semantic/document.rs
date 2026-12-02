//! One source owner, admission and deadline across extraction and every review.
use super::*;
use crate::{
    candidate_cli::semantic::document::SemanticObjectDocumentCommand,
    hosted::{Int8SemanticObjectDocumentHostLimits, Int8SemanticObjectDocumentRequirements,
        int8_semantic_object_document_requirements},
    tasks::extract::{object_reconcile::{RootObjectError, RootObjectSchema},
        semantic::{SemanticError, int8::document::Int8SemanticObjectDocumentError}},
    tasks::judge::quantized::faithfulness_map::Int8FaithfulnessMapError,
};

pub(in crate::candidate_cli) mod corpus;
#[cfg(all(feature = "metadata-store", target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(in crate::candidate_cli) mod jobs;

pub(in crate::candidate_cli) fn execute(command: SemanticObjectDocumentCommand,
    args: CandidateArgs, limits: Limits, input: &mut impl Read, output: &mut impl Write)
    -> Result<(), CandidateError> {
    let source = &command.source;
    let prefill = source.prefill()?;
    let encoding = source.encoding_policy()?;
    if limits.compute != source.compute.admit_prefill(prefill)? || args.compute != source.compute {
        return Err(CandidateError::Arguments);
    }
    // This owner precedes options, schema, source and serialization allocations.
    // The host independently owns their transferred copies through native drain.
    let session = Session::new_with_prefill(&args, limits, prefill)?;
    let options = command::parse_options(&session.read(&source.semantic_options, input, command::OPTIONS_BYTES)?)?;
    let envelope_bytes = source.admit_options(&args, limits, &options)?;
    let mapping = command.mapping_limits(limits, &options)?;
    let review = command.review_limits(&args, limits, &options)?;
    let task = source.host.task_budget(limits);
    let mut host = Int8SemanticObjectDocumentHostLimits {
        native: session.native(&args)?, compiler: extract::compiler(&source.host),
        source: source.host.planning().source, extraction: mapping,
        judge_planning: command::judge_limits(&options), review,
        preparation_reserve_bytes: limits.preparation_bytes,
        reduction_reserve_bytes: command.reduction_reserve_bytes()?,
    };
    let quote = int8_semantic_object_document_requirements(task, &options, &encoding, host,
        prefill, (limits.compute.threads > 1).then_some(limits.compute.threads)).map_err(host_error)?;
    let schemas = RootObjectSchema::workspace_bytes(host.compiler).map_err(root_error)?;
    let caller_extra = (envelope_bytes as u64).checked_mul(2)
        .and_then(|bytes| bytes.checked_add(schemas)).ok_or(CandidateError::Memory)?;
    if minimum_memory(&args, limits, quote, caller_extra)? > limits.memory_bytes {
        return Err(CandidateError::Memory);
    }
    let lease = session.engine.resources().acquire_lease();
    let _caller_storage = lease.reserve(MemoryClass::JobBuffers, caller_extra)
        .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
    // Fixed complete-frontier admission precedes private schema/source/model IO.
    // Check the original declaration without compiling a whole-document source
    // automaton: the native compiler will bind each actual lossless chunk.
    let schema = session.read(&source.schema, input, extract::SCHEMA_BYTES)?;
    let request = source_request(source, &options, schema, task, mapping, &mut session.control())?;
    let text = session.read(&source.input, input, args.max_input_bytes)?;
    if text.is_empty() { return Err(CandidateError::Input); }
    let facts = session.facts(&args)?;
    let mut identity = candidate_identity(&facts)?;
    identity.task_spec = "extract-v1".to_owned();
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    host.native.run.max_elapsed = session.remaining()?;
    let result = if limits.compute.threads == 1 {
        compute::Completion::Serial(match prefill {
            None => session.engine.extract_int8_semantic_object_document(&model, text, request, identity,
                options, encoding, host, cancellation.clone()),
            Some(prefill) => session.engine.extract_int8_semantic_object_document_layer_major(&model,
                text, request, identity, options, encoding, host, prefill, cancellation.clone()),
        }.map_err(host_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match prefill {
            None => session.engine.extract_int8_semantic_object_document_with_threads(&model,
                text, request, identity, options, encoding, host, kernel, limits.compute.threads, cancellation.clone()),
            Some(prefill) => session.engine.extract_int8_semantic_object_document_layer_major_with_threads(&model,
                text, request, identity, options, encoding, host, kernel, limits.compute.threads, prefill, cancellation.clone()),
        }.map_err(host_error)?)
    };
    let check = || {
        if let Some(cause) = cancellation.cause() { return Err(CandidateError::cancelled(cause)); }
        session.remaining().map(|_| ())
    };
    check()?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: result.result() };
    let response = compute::Response { response: &response, compute: result.compute() };
    // Original JSON stays an exact STRING. Guarded native output, caller
    // schemas and serialization storage survive every write and the flush.
    publish_checked(&response, envelope_bytes, output, &check)
}

fn source_request(command: &SemanticCommand, options: &Int8SemanticOptions, schema: String,
    task: TaskBudget, mapping: crate::batch::extract::quantized::long::object::Int8ObjectExtractionMapLimits,
    control: &mut impl crate::native_engine::decode::DecodeStepControl)
    -> Result<ExtractionBatchArgs, CandidateError> {
    let original = RootObjectSchema::derive(&schema, extract::compiler(&command.host),
        mapping.reconciliation, control).map_err(root_error)?;
    if original.requires_source() != command.source_membership {
        return Err(CandidateError::classified(ErrorCode::SchemaOrRecipeCompile));
    }
    options.validate_schema(original.original_schema()).map_err(|error| {
        error.cancellation().map(CandidateError::cancelled)
            .unwrap_or(CandidateError::classified(ErrorCode::SchemaOrRecipeCompile))
    })?;
    drop(original);
    extract::arguments(schema, command.source_membership, task)
}

fn minimum_memory(args: &CandidateArgs, limits: Limits,
    quote: Int8SemanticObjectDocumentRequirements, caller_extra: u64) -> Result<u64, CandidateError> {
    let native = Int8MemoryRequirement::for_context(args.context_tokens).map_err(|_| CandidateError::Arguments)?;
    if quote.native != native || native.kv_bytes != limits.kv_bytes
        || quote.team_workspace_bytes != limits.compute.workspace_bytes {
        return Err(CandidateError::Identity);
    }
    let execution = quote.total_bytes().map_err(host_error)?;
    // Loading and inference are disjoint; weights, loader metadata/allocator,
    // original caller storage and physical cleanup stay charged in both.
    [limits.preparation_bytes, caller_extra, limits.weight_bytes, 192 * MIB,
        execution.max(64 * 1024), 65_536]
        .into_iter().try_fold(0_u64, |sum, value| sum.checked_add(value))
        .ok_or(CandidateError::Memory)
}

fn root_error(error: RootObjectError) -> CandidateError {
    use RootObjectError::*;
    match error {
        Cancelled(cause) => CandidateError::cancelled(cause),
        Schema => CandidateError::classified(ErrorCode::SchemaOrRecipeCompile),
        InvalidLimits => CandidateError::Arguments,
        Allocation => CandidateError::Memory,
        Limit => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Conflict | MissingRequired | Input | Source => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        Serialization => CandidateError::Execution,
    }
}
fn document_error(error: Int8SemanticObjectDocumentError) -> CandidateError {
    if let Some(cause) = error.cancellation() { return CandidateError::cancelled(cause); }
    use Int8SemanticObjectDocumentError as Document;
    match error {
        Document::Contract => CandidateError::Arguments,
        Document::WorkBudget | Document::OutputBudget => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Document::Accounting | Document::Serialization => CandidateError::Execution,
        Document::Cancelled(cause) => CandidateError::cancelled(cause),
        Document::Extraction(error) => extraction_map_error(error),
        Document::Semantic(error) => semantic_error(error),
        Document::JudgeMap(error) => review_error(error),
    }
}
fn extraction_map_error(error: crate::batch::extract::quantized::long::object::Int8ObjectExtractionMapError)
    -> CandidateError {
    use crate::batch::extract::quantized::long::object::Int8ObjectExtractionMapError as Extraction;
    match error {
        Extraction::Admission => CandidateError::Memory,
        Extraction::Map(error) => source_map_error(error),
        Extraction::Reconciliation(error) => root_error(error),
    }
}
fn source_map_error(error: crate::tasks::source_planning::quantized::long::Int8SourceMapError)
    -> CandidateError {
    use crate::tasks::{mapreduce::ExecutionError as Reduction,
        source_planning::quantized::long::Int8SourceMapError as Map};
    match error {
        Map::InvalidLimits => CandidateError::Arguments,
        Map::EmptySource => CandidateError::Input,
        Map::WorkLimit => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Map::Admission | Map::Allocation => CandidateError::Memory,
        Map::Chunk(error) => chunk_error(error),
        Map::Source(error) | Map::Reduction(Reduction::Task { source: error, .. }) =>
            CandidateError::from(HostedError::Source(error)),
        Map::Reduction(error) => match error {
            Reduction::InvalidLimits | Reduction::InvalidPolicy => CandidateError::Arguments,
            Reduction::EmptySource => CandidateError::Input,
            Reduction::WorkBudget | Reduction::ValueBudget | Reduction::LiveValueBudget
                | Reduction::TotalValueBudget | Reduction::ResultBudget =>
                CandidateError::classified(ErrorCode::BudgetOrTimeout),
            Reduction::AllocationRefused => CandidateError::Memory,
            Reduction::Checkpoint(error) => chunk_error(error),
            Reduction::InvalidBatch | Reduction::Serialization | Reduction::Invariant
                | Reduction::Task { .. } => CandidateError::Execution,
        },
    }
}
fn chunk_error(error: crate::tasks::mapreduce::MapReduceError) -> CandidateError {
    use crate::tasks::mapreduce::MapReduceError as Chunk;
    match error {
        Chunk::InvalidLimits => CandidateError::Arguments,
        Chunk::InputBudget | Chunk::ChunkBudget | Chunk::TokenBudget | Chunk::TokenizerBudget =>
            CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Chunk::AllocationRefused => CandidateError::Memory,
        // This legacy sentinel carries no cause; never invent user intent.
        Chunk::Cancelled | Chunk::InvalidTokenCount | Chunk::Tokenizer | Chunk::InvalidSpan =>
            CandidateError::Execution,
    }
}
fn review_error(error: Int8FaithfulnessMapError) -> CandidateError {
    use crate::tasks::judge::FaithfulnessAggregationError as Aggregate;
    use Int8FaithfulnessMapError as Review;
    match error {
        Review::Limits => CandidateError::Arguments,
        Review::EmptySource => CandidateError::Input,
        Review::Work | Review::Output => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Review::Admission | Review::Allocation => CandidateError::Memory,
        Review::Serialization => CandidateError::Execution,
        Review::Chunk(error) => chunk_error(error),
        Review::Judge(error) => judge_error(error),
        Review::Aggregation(error) => match error {
            Aggregate::Policy => CandidateError::Arguments,
            Aggregate::Allocation => CandidateError::Memory,
            Aggregate::Cancelled(cause) => CandidateError::cancelled(cause),
            Aggregate::Coverage | Aggregate::Result | Aggregate::Evidence =>
                CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        },
    }
}
fn semantic_error(error: Int8SemanticError) -> CandidateError {
    match error {
        Int8SemanticError::Contract => CandidateError::Arguments,
        Int8SemanticError::WorkBudget => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Int8SemanticError::Accounting => CandidateError::Execution,
        Int8SemanticError::Cancelled(cause) => CandidateError::cancelled(cause),
        Int8SemanticError::Extraction(error) => CandidateError::from(HostedError::Extraction(error)),
        Int8SemanticError::Judge(error) => judge_error(error),
        Int8SemanticError::Semantic(error) => match error {
            SemanticError::Contract(_) => CandidateError::Arguments,
            SemanticError::Limit(_) => CandidateError::classified(ErrorCode::BudgetOrTimeout),
            SemanticError::AllocationRefused => CandidateError::Memory,
            SemanticError::Serialization => CandidateError::Execution,
            SemanticError::Extraction(error) => CandidateError::from(HostedError::Extraction(error.into())),
            SemanticError::Judge(error) => judge_error(error.into()),
        },
    }
}
fn judge_error(error: crate::tasks::judge::quantized::Int8JudgeError) -> CandidateError {
    use crate::{native_engine::strict_int8::scoring::Int8ScoringError as Scoring,
        tasks::judge::{JudgeError, quantized::Int8JudgeError as Judge}};
    match error {
        Judge::Cancelled(cause) => CandidateError::cancelled(cause),
        Judge::Identity => CandidateError::Identity,
        Judge::WorkBudget => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Judge::Accounting => CandidateError::Execution,
        Judge::Native(error) => CandidateError::from(HostedError::Native(error)),
        Judge::Task(error) => match error {
            JudgeError::Contract(_) => CandidateError::Arguments,
            JudgeError::Limit(_) => CandidateError::classified(ErrorCode::BudgetOrTimeout),
            JudgeError::Scoring(error) => scoring_error(error),
            JudgeError::InvalidScores => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
            JudgeError::AllocationRefused => CandidateError::Memory,
            JudgeError::Serialization => CandidateError::Execution,
            JudgeError::Cancelled(cause) => CandidateError::cancelled(cause),
        },
        Judge::Scoring(error) => match error {
            Scoring::Input => CandidateError::Arguments,
            Scoring::Identity => CandidateError::Identity,
            Scoring::Allocation => CandidateError::Memory,
            Scoring::OutputBudget => CandidateError::classified(ErrorCode::BudgetOrTimeout),
            Scoring::Scoring(error) => scoring_error(error),
            Scoring::Native(error) => CandidateError::from(HostedError::Native(error)),
            Scoring::Traversal | Scoring::Accounting | Scoring::Serialization => CandidateError::Execution,
        },
    }
}
fn scoring_error(error: crate::native_engine::lmhead::scoring::ScoringError) -> CandidateError {
    use crate::native_engine::lmhead::scoring::ScoringError as Scoring;
    match error {
        Scoring::LimitExceeded(_) => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Scoring::AllocationRefused => CandidateError::Memory,
        _ => CandidateError::Execution,
    }
}
fn batch_setup_error(error: crate::batch::BatchFault) -> CandidateError {
    if let Some(cause) = error.cancellation { return CandidateError::cancelled(cause); }
    use crate::batch::BatchCode as Batch;
    match error.code {
        Batch::InvalidLimits | Batch::Planning => CandidateError::Arguments,
        Batch::Admission | Batch::Allocation => CandidateError::Memory,
        Batch::LineLimit | Batch::DocumentLimit | Batch::EpochIdLimit | Batch::InputLimit
            | Batch::RequestLimit | Batch::OutputLineLimit | Batch::OutputLimit | Batch::WorkLimit =>
            CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Batch::InvalidUtf8 | Batch::InvalidJson | Batch::InvalidEnvelope
            | Batch::InvalidId | Batch::DuplicateId => CandidateError::Input,
        _ => CandidateError::Execution,
    }
}
fn host_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::SemanticObjectDocument(error) => document_error(error),
        // Setup and extraction planning can fail before the combined task
        // exists. Keep the same categories and exact causes in those paths.
        HostedError::Int8ObjectExtractionMap(error) => extraction_map_error(error),
        HostedError::FaithfulnessMap(error) => review_error(error),
        HostedError::SemanticExtraction(error) => semantic_error(error),
        HostedError::BatchSetup(error) => batch_setup_error(error),
        HostedError::Judge(error) => judge_error(error),
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_error(*error),
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    return CandidateError::Classified { code: host_error(*error).code(), cancellation: Some(stop.kind) };
                }
            }
            CandidateError::cancelled(stop.kind)
        }
        other => CandidateError::from(other),
    }
}

#[cfg(test)] mod tests;
