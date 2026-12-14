//! Shared immutable, actual fixed policy for resident and retained populations.
use super::*;
use std::{sync::Arc, time::Duration};
use crate::{
    batch::source::grouped_int4::document::{Int4SourceDocumentBatchLimits,
        Int4SourceDocumentBatchPlanner, Int4SourceDocumentTask,
        semantic::corpus::{Int4SemanticSourceDocumentBatchLimits,
            Int4SemanticSourceDocumentBatchPlanner}},
    hosted::ResidentInt4,
    tasks::{extract::ExtractionVocabulary, judge::grouped_int4::Int4JudgePlanner},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

pub(super) struct FixedPolicy {
    pub limits: source_map::MapLimits,
    pub options: Int4SourceSemanticOptions,
    pub review: Int4FaithfulnessMapLimits,
    pub task: Int4SourceDocumentTask,
    pub budget: TaskBudget,
    pub planning: SourcePlanningLimits,
    pub encoding: UntrustedEncoding,
    pub encoding_limits: Option<SafeBpeWorkLimits>,
}
impl FixedPolicy {
    /// Only bounded fixed options and the actual private question are read.
    /// The caller holds its preparation reservation before invoking this.
    pub fn read(args: &Int4Args, command: &DocumentArgs, mut limits: source_map::MapLimits,
        remaining: &impl Fn() -> Result<Duration, Failure>) -> Result<Self, Failure> {
        let options = parse_options(&runtime::read_local(&command.semantic_options, OPTIONS_BYTES, remaining)?)?;
        let review = command.review_limits(args, limits.common, &options)?;
        limits.mapping.max_model_work = runtime::meet(limits.mapping.max_model_work, options.max_model_work);
        let budget = command.document.source.budget(args, limits.common);
        let planning = command.document.planning(args);
        let raw = command.document.source.options_path().map(|path|
            runtime::read_local(path, crate::candidate_cli::source::OPTIONS_BYTES, remaining)).transpose()?;
        let question = command.document.question_path().map(|path| runtime::read_local(path,
            crate::candidate_cli::source::OPTIONS_BYTES.min(options.limits.max_claim_bytes), remaining)).transpose()?;
        let task = command.document.document_task(args, limits, raw.as_deref(), question, 0)?;
        let encoding = limits.encoding.map_or(UntrustedEncoding::ByteFallback,
            source_map::encoding::EncodingLimits::policy);
        let encoding_limits = limits.encoding.map(|settings| settings.complete);
        Ok(Self { limits, options, review, task, budget, planning, encoding, encoding_limits })
    }
    pub fn into_planner(self, model: &ResidentInt4, run: Int4SourceDocumentBatchLimits,
        work: Int4SemanticSourceDocumentBatchLimits)
        -> Result<(Arc<Int4SemanticSourceDocumentBatchPlanner>, Arc<ExtractionVocabulary>), Failure> {
        let (compiler, vocabulary) = source::planner()?;
        let factory = Int4SourceDocumentBatchPlanner::for_model(model.model_identity(), Arc::new(compiler),
            self.task, self.budget, self.planning, self.limits.mapping, run).map_err(runtime::source_error)?;
        let factory = if let Some(settings) = self.limits.encoding {
            factory.with_map_document_encoding(settings.policy(), settings.complete).map_err(runtime::source_error)?
        } else { factory };
        let judge = Int4JudgePlanner::for_model(model.model_identity(), self.options.judge_budget,
            judge_limits(&self.options)).and_then(|planner| planner.with_document_encoding(self.encoding))
            .map_err(|error| error.cancellation().map(runtime::cancelled)
                .unwrap_or_else(|| CandidateError::Planning.into()))?;
        let planner = Int4SemanticSourceDocumentBatchPlanner::new(Arc::new(factory), Arc::new(judge),
            self.options, self.review, work).map_err(runtime::source_error)?;
        Ok((Arc::new(planner), Arc::new(vocabulary)))
    }
}
