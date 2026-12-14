//! Immutable generation/review policies for resident and retained populations.
use super::*;
use std::{sync::Arc, time::Duration};
use crate::{
    batch::source::grouped_int4::{document::{Int4SourceDocumentBatchLimits,
        Int4SourceDocumentBatchPlanner,
        semantic::corpus::{Int4SemanticSourceDocumentBatchLimits, Int4SemanticSourceDocumentBatchPlanner}},
        question::{Int4QuestionDocumentBatchConfig, Int4QuestionDocumentBatchPlanner,
            semantic::Int4SemanticQuestionDocumentBatchPlanner}},
    hosted::{ResidentInt4, HostedError, Int4SourceSemanticCorpusRequirements,
        corpus::CorpusLimits as HostCorpusLimits,
        int4_source_semantic_document_corpus_requirements, int4_semantic_question_document_corpus_requirements},
    tasks::{BuiltInTask, extract::ExtractionVocabulary, judge::grouped_int4::Int4JudgePlanner},
    tokenizer::untrusted::{SafeBpeWorkLimits, UntrustedEncoding},
};

pub(super) struct PopulationPolicy {
    pub limits: source_map::MapLimits,
    pub options: Int4SourceSemanticOptions,
    pub review: Int4FaithfulnessMapLimits,
    pub task: PopulationTask,
    pub budget: TaskBudget,
    pub planning: SourcePlanningLimits,
    pub encoding: UntrustedEncoding,
    pub encoding_limits: Option<SafeBpeWorkLimits>,
}
impl PopulationPolicy {
    /// Only bounded fixed options and an explicitly shared private question are read.
    /// The caller holds its preparation reservation before invoking this.
    pub fn read(args: &Int4Args, command: &DocumentArgs, questions: PopulationQuestionArgs,
        mut limits: source_map::MapLimits,
        remaining: &impl Fn() -> Result<Duration, Failure>) -> Result<Self, Failure> {
        let options = parse_options(&runtime::read_local(&command.semantic_options, OPTIONS_BYTES, remaining)?)?;
        let review = command.review_limits(args, limits.common, &options)?;
        limits.mapping.max_model_work = runtime::meet(limits.mapping.max_model_work, options.max_model_work);
        let budget = command.document.source.budget(args, limits.common);
        let mut planning = command.document.planning(args);
        let raw = command.document.source.options_path().map(|path|
            runtime::read_local(path, crate::candidate_cli::source::OPTIONS_BYTES, remaining)).transpose()?;
        let question = command.document.question_path().map(|path| runtime::read_local(path,
            crate::candidate_cli::source::OPTIONS_BYTES.min(options.limits.max_claim_bytes), remaining)).transpose()?;
        let task = if command.document.kind == Kind::Answer && command.document.question_path().is_none() {
            let config = command.document.question_config(args, limits, raw.as_deref(), questions.capacity(&options)?)?;
            planning = config.planning;
            PopulationTask::PerRecord(config)
        } else {
            PopulationTask::Fixed(command.document.document_task(args, limits, raw.as_deref(), question, 0)?)
        };
        let encoding = limits.encoding.map_or(UntrustedEncoding::ByteFallback,
            source_map::encoding::EncodingLimits::policy);
        let encoding_limits = limits.encoding.map(|settings| settings.complete);
        Ok(Self { limits, options, review, task, budget, planning, encoding, encoding_limits })
    }
    pub fn into_planner(self, model: &ResidentInt4, run: Int4SourceDocumentBatchLimits,
        work: Int4SemanticSourceDocumentBatchLimits, question_run: Option<Int4QuestionDocumentBatchConfig>)
        -> Result<(PopulationPlanner, Arc<ExtractionVocabulary>), Failure> {
        let (compiler, vocabulary) = source::planner()?;
        let judge = Int4JudgePlanner::for_model(model.model_identity(), self.options.judge_budget,
            judge_limits(&self.options)).and_then(|planner| planner.with_document_encoding(self.encoding))
            .map_err(|error| error.cancellation().map(runtime::cancelled)
                .unwrap_or_else(|| CandidateError::Planning.into()))?;
        let judge = Arc::new(judge);
        let planner = match self.task {
            PopulationTask::Fixed(task) => {
                if question_run.is_some() { return Err(CandidateError::Identity.into()); }
                let factory = Int4SourceDocumentBatchPlanner::for_model(model.model_identity(), Arc::new(compiler),
                    task, self.budget, self.planning, self.limits.mapping, run).map_err(runtime::source_error)?;
                let factory = if let Some(settings) = self.limits.encoding {
                    factory.with_map_document_encoding(settings.policy(), settings.complete).map_err(runtime::source_error)?
                } else { factory };
                PopulationPlanner::Fixed(Arc::new(Int4SemanticSourceDocumentBatchPlanner::new(Arc::new(factory),
                    judge, self.options, self.review, work).map_err(runtime::source_error)?))
            }
            PopulationTask::PerRecord(_) => {
                let config = question_run.ok_or(CandidateError::Identity)?;
                let identity = source::identity(model.model_identity(), &compiler, BuiltInTask::Answer)?;
                let factory = Int4QuestionDocumentBatchPlanner::for_model(model.model_identity(), Arc::new(compiler),
                    identity, config).map_err(runtime::source_error)?;
                let factory = if let Some(settings) = self.limits.encoding {
                    factory.with_map_document_encoding(settings.policy(), settings.complete).map_err(runtime::source_error)?
                } else { factory };
                PopulationPlanner::PerRecord(Arc::new(Int4SemanticQuestionDocumentBatchPlanner::new(Arc::new(factory),
                    judge, self.options, self.review, work).map_err(runtime::source_error)?))
            }
        };
        Ok((planner, Arc::new(vocabulary)))
    }
    pub fn corpus_requirements(&self, width: usize, work: Int4SemanticSourceDocumentBatchLimits,
        question_run: Option<Int4QuestionDocumentBatchConfig>, host: HostCorpusLimits,
        reserve: u64, threads: Option<usize>) -> Result<Int4SourceSemanticCorpusRequirements, HostedError> {
        match &self.task {
            PopulationTask::Fixed(task) => int4_source_semantic_document_corpus_requirements(width, task,
                self.budget, self.planning, self.limits.mapping, &self.options, judge_limits(&self.options),
                self.review, &self.encoding, self.encoding_limits, work, host, reserve, threads),
            PopulationTask::PerRecord(_) => int4_semantic_question_document_corpus_requirements(width,
                question_run.ok_or(HostedError::ModelIdentity)?, &self.options, judge_limits(&self.options),
                self.review, &self.encoding, self.encoding_limits, work, host, reserve, threads),
        }
    }
}

pub(super) enum PopulationPlanner {
    Fixed(Arc<Int4SemanticSourceDocumentBatchPlanner>),
    PerRecord(Arc<Int4SemanticQuestionDocumentBatchPlanner>),
}
impl PopulationPlanner {
    pub fn document_encoding(&self) -> &UntrustedEncoding {
        match self { Self::Fixed(p) => p.document_encoding(), Self::PerRecord(p) => p.document_encoding() }
    }
    pub fn encoding_work_limits(&self) -> Option<SafeBpeWorkLimits> {
        match self { Self::Fixed(p) => p.encoding_work_limits(), Self::PerRecord(p) => p.encoding_work_limits() }
    }
    pub fn limits(&self) -> Int4SemanticSourceDocumentBatchLimits {
        match self { Self::Fixed(p) => p.limits(), Self::PerRecord(p) => p.limits() }
    }
    pub fn question_source(&self) -> &'static str {
        match self { Self::Fixed(_) => "fixed_policy", Self::PerRecord(_) => "per_record" }
    }
    pub fn corpus_requirements(&self, host: HostCorpusLimits, reserve: u64, threads: Option<usize>)
        -> Result<Int4SourceSemanticCorpusRequirements, HostedError> {
        match self {
            Self::Fixed(p) => {
                let f = p.factory();
                int4_source_semantic_document_corpus_requirements(f.group_width(), f.task(), f.task_budget(),
                    f.planning_limits(), f.document_limits(), p.options(), p.judge_planning_limits(),
                    p.review_limits(), p.document_encoding(), p.encoding_work_limits(), p.limits(), host, reserve, threads)
            }
            Self::PerRecord(p) => {
                let f = p.factory();
                int4_semantic_question_document_corpus_requirements(f.group_width(), *f.config(), p.options(),
                    p.judge_planning_limits(), p.review_limits(), p.document_encoding(), p.encoding_work_limits(),
                    p.limits(), host, reserve, threads)
            }
        }
    }
}
