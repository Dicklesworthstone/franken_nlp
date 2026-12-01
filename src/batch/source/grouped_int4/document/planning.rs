//! Reconstruct the actual complete native plans and compare their sealed receipts.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Expected {
    Map(Int4SourceMapPreflight),
    Keyphrases(Int4SourceMapPreflight),
    Summary(Int4SourceMapPreflight),
    Question(Int4QuestionPreflight),
    SummarySynthesis(Int4SummarySynthesisPreflight),
    SummaryHierarchy(Int4SummaryHierarchyPreflight),
    QuestionSynthesis(Int4QuestionSynthesisPreflight),
    QuestionHierarchy(Int4QuestionHierarchyPreflight),
}
impl Expected {
    pub(crate) fn chunk_count(self) -> usize {
        match self {
            Self::Map(p) | Self::Keyphrases(p) | Self::Summary(p) => p.chunk_count(),
            Self::Question(p) => p.chunk_count(),
            Self::SummarySynthesis(p) => p.chunk_count(),
            Self::SummaryHierarchy(p) => p.chunk_count(),
            Self::QuestionSynthesis(p) => p.discovery().chunk_count(),
            Self::QuestionHierarchy(p) => p.discovery().chunk_count(),
        }
    }
    pub(crate) fn native_chunks(self) -> usize {
        match self {
            Self::Question(p) => p.native_chunks(),
            Self::QuestionSynthesis(p) => p.discovery().native_chunks(),
            Self::QuestionHierarchy(p) => p.discovery().native_chunks(),
            _ => self.chunk_count(),
        }
    }
    fn group_width(self) -> usize {
        match self {
            Self::Map(p) | Self::Keyphrases(p) | Self::Summary(p) => p.group_width(),
            Self::Question(p) => p.group_width(),
            Self::SummarySynthesis(p) => p.group_width(),
            Self::SummaryHierarchy(p) => p.group_width(),
            Self::QuestionSynthesis(p) => p.discovery().group_width(),
            Self::QuestionHierarchy(p) => p.group_width(),
        }
    }
    pub(crate) fn work(self) -> Result<DocumentWork, BatchItemFailure> {
        let (model, masks) = match self {
            Self::Map(p) | Self::Keyphrases(p) | Self::Summary(p) => (p.planned_work(), p.reserved_mask_visits()),
            Self::Question(p) => (p.planned_work(), p.reserved_mask_visits()),
            Self::SummarySynthesis(p) => (p.reserved_model_work().map_err(map_failure)?,
                p.reserved_mask_visits().map_err(map_failure)?),
            Self::SummaryHierarchy(p) => (p.reserved_model_work(), p.reserved_mask_visits()),
            Self::QuestionSynthesis(p) => (p.reserved_model_work().map_err(map_failure)?,
                p.reserved_mask_visits().map_err(map_failure)?),
            Self::QuestionHierarchy(p) => (p.reserved_model_work(), p.reserved_mask_visits()),
        };
        Ok(DocumentWork { model, mask_node_visits: masks })
    }
    /// Authenticate the native result before the selected sink can deliver or
    /// commit it. A reduced NER document owns every contributing occurrence.
    pub(crate) fn finalize(self, output: Int4SourceDocumentRun, task: &Int4SourceDocumentTask,
        entities: Option<Int4EntityLimits>, control: &mut impl DecodeStepControl)
        -> Result<Int4SourceDocumentRun, BatchItemFailure> {
        if let Some(settings) = entities {
            let (Self::Map(expected), Int4SourceDocumentRun::Map(map), Int4SourceDocumentTask::Map(SourceMapTask::Ner(_))) =
                (self, output, task) else { return Err(BatchItemFailure::fatal(BatchCode::Admission)); };
            expected.reduce_entities_with_control(&map, settings, control).map(Int4SourceDocumentRun::Entities).map_err(map_failure)
        } else {
            self.verify(&output, task)?;
            Ok(output)
        }
    }

    pub(crate) fn verify(self, run: &Int4SourceDocumentRun, task: &Int4SourceDocumentTask)
        -> Result<(), BatchItemFailure> {
        match (self, run) {
            (Self::Map(p), Int4SourceDocumentRun::Map(run)) => p.verify_completed(run).map_err(map_failure),
            (Self::Keyphrases(p), Int4SourceDocumentRun::Keyphrases(run)) => {
                let Int4SourceDocumentTask::Keyphrases { limits, .. } = task else {
                    return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
                };
                p.verify_keyphrases_completed_with_limits(run, *limits).map_err(keyphrase_failure)?;
                verify_keyphrase_limits(run, *limits)
            }
            (Self::Summary(p), Int4SourceDocumentRun::Summary(run)) => {
                let Int4SourceDocumentTask::Summary { limits, .. } = task else {
                    return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
                };
                p.verify_summary_completed_with_limits(run, *limits).map_err(summary_failure)?;
                if run.summary.requested_max_bullets != limits.max_bullets
                    || run.verification_scan_steps > limits.aggregation.max_scan_steps {
                    return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
                }
                Ok(())
            }
            (Self::Question(p), Int4SourceDocumentRun::Question(run)) => p.verify_completed(run).map_err(map_failure),
            (Self::SummarySynthesis(p), Int4SourceDocumentRun::SummarySynthesis(run)) => p.verify_completed(run).map_err(map_failure),
            (Self::SummaryHierarchy(p), Int4SourceDocumentRun::SummaryHierarchy(run)) => p.verify_completed(run).map_err(map_failure),
            (Self::QuestionSynthesis(p), Int4SourceDocumentRun::QuestionSynthesis(run)) => p.verify_completed(run).map_err(map_failure),
            (Self::QuestionHierarchy(p), Int4SourceDocumentRun::QuestionHierarchy(run)) => p.verify_completed(run).map_err(map_failure),
            _ => Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)),
        }
    }
}

fn verify_keyphrase_limits(run: &Int4CorpusKeyphraseRun, limits: Int4KeyphraseLimits)
    -> Result<(), BatchItemFailure> {
    let phrases = &run.keyphrases;
    if run.requested_max_phrases != limits.max_phrases
        || phrases.phrases.len() > limits.max_phrases
        || run.verification_scan_work > limits.aggregation.max_scan_work
        || phrases.phrases.len().checked_add(phrases.omitted_candidates)
            .is_none_or(|count| count > limits.aggregation.max_unique_phrases) {
        return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
    }
    let spans = phrases.phrases.iter().flat_map(|phrase| &phrase.evidence)
        .try_fold(0_usize, |count, evidence| count.checked_add(evidence.spans.len()));
    if spans.is_none_or(|count| count > limits.aggregation.max_evidence_spans) {
        return Err(BatchItemFailure::fatal(BatchCode::InvalidExecution));
    }
    crate::tasks::corpus_keyphrases::check_bytes(run, limits.max_result_bytes)
        .map_err(|_| BatchItemFailure::fatal(BatchCode::OutputLineLimit))
}

pub(crate) enum NativePlan<'s> {
    Map(PreparedInt4SourceMap<'s>),
    Keyphrases(PreparedInt4SourceMap<'s>, Int4KeyphraseLimits),
    Summary(PreparedInt4SourceMap<'s>, Int4SummaryLimits),
    Question(PreparedInt4Question<'s>),
    SummarySynthesis(PreparedInt4SummarySynthesis<'s>),
    SummaryHierarchy(PreparedInt4SummaryHierarchy<'s>),
    QuestionSynthesis(PreparedInt4QuestionSynthesis<'s>),
    QuestionHierarchy(PreparedInt4QuestionHierarchy<'s>),
}
impl NativePlan<'_> {
    pub(crate) fn expected(&self) -> Expected {
        match self {
            Self::Map(p) => Expected::Map(p.preflight_metadata()),
            Self::Keyphrases(p, _) => Expected::Keyphrases(p.preflight_metadata()),
            Self::Summary(p, _) => Expected::Summary(p.preflight_metadata()),
            Self::Question(p) => Expected::Question(p.preflight_metadata()),
            Self::SummarySynthesis(p) => Expected::SummarySynthesis(p.preflight_metadata()),
            Self::SummaryHierarchy(p) => Expected::SummaryHierarchy(p.preflight_metadata()),
            Self::QuestionSynthesis(p) => Expected::QuestionSynthesis(p.preflight_metadata()),
            Self::QuestionHierarchy(p) => Expected::QuestionHierarchy(p.preflight_metadata()),
        }
    }
    fn max_kv_bytes(&self) -> u64 {
        match self {
            Self::Map(p) | Self::Keyphrases(p, _) | Self::Summary(p, _) => p.max_kv_bytes(),
            Self::Question(p) => p.max_kv_bytes(),
            Self::SummarySynthesis(p) => p.max_kv_bytes(),
            Self::SummaryHierarchy(p) => p.max_kv_bytes(),
            Self::QuestionSynthesis(p) => p.max_kv_bytes(),
            Self::QuestionHierarchy(p) => p.max_kv_bytes(),
        }
    }
    pub(crate) fn identities<C: DecodeStepControl>(&self, control: &mut C) -> Result<Vec<ExecutionIdentity>, BatchItemFailure> {
        match self {
            Self::Map(p) | Self::Keyphrases(p, _) | Self::Summary(p, _) => copy_identities(p.execution_identities(), control),
            Self::Question(p) => copy_identities(p.execution_identities(), control),
            Self::SummarySynthesis(p) => copy_identities(p.execution_identities(), control),
            Self::SummaryHierarchy(p) => copy_identities(p.execution_identities(), control),
            Self::QuestionSynthesis(p) => copy_identities(p.execution_identities(), control),
            Self::QuestionHierarchy(p) => copy_identities(p.execution_identities(), control),
        }
    }
    pub(crate) fn compare_receipt<C: DecodeStepControl>(&self, expected: Expected, work: DocumentWork,
        identities: &[ExecutionIdentity], control: &mut C) -> Result<(), BatchItemFailure> {
        if self.expected() != expected || self.expected().work()? != work || self.identities(control)? != identities {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        Ok(())
    }
    pub(crate) fn preflight<C: DecodeStepControl>(&self, identities: &[ExecutionIdentity],
        engine: &StrictInt4Engine<'_>, control: &mut C) -> Result<(), BatchItemFailure> {
        let expected = self.expected();
        if identities.is_empty() || identities.len() != expected.native_chunks()
            || engine.is_poisoned() || !engine.kv_cache().all_slots_have_len(0)
            || engine.model_identity().group_width() != expected.group_width() {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        let required = Int4MemoryRequirement::for_context(engine.kv_cache().capacity_positions(), expected.group_width())
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        if required.kv_bytes > self.max_kv_bytes() { return Err(BatchItemFailure::fatal(BatchCode::Admission)); }
        // Authenticate the complete ordered set before acquiring document output
        // storage. The native synthesis/hierarchy routes additionally preflight
        // every discovery plan and every dynamic level before its first forward.
        for identity in identities {
            poll(control)?;
            constrained_int4::check_model(identity, engine.model_identity())
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        }
        match self {
            Self::Map(p) | Self::Keyphrases(p, _) | Self::Summary(p, _) => p.preflight(identities, engine).map_err(map_failure),
            Self::Question(p) => p.preflight(identities, engine).map_err(map_failure),
            _ => Ok(()),
        }
    }
    pub(crate) fn cohort_requirements(&self, context: usize, hierarchy: Option<Int4HierarchyCohortSchedule>)
        -> Result<Int4SourceMapCohortRequirement, BatchItemFailure> {
        if let Some(schedule) = hierarchy {
            return match self {
                Self::SummaryHierarchy(p) => p.hierarchy_cohort_requirements(context, schedule).map_err(map_failure),
                Self::QuestionHierarchy(p) => p.hierarchy_cohort_requirements(context, schedule).map_err(map_failure),
                _ => Err(BatchItemFailure::fatal(BatchCode::Admission)),
            };
        }
        match self {
            Self::Map(p) | Self::Keyphrases(p, _) | Self::Summary(p, _) => p.cohort_requirements(context),
            Self::Question(p) => p.cohort_requirements(context),
            Self::SummarySynthesis(p) => p.cohort_requirements(context),
            Self::SummaryHierarchy(p) => p.cohort_requirements(context),
            Self::QuestionSynthesis(p) => p.cohort_requirements(context),
            Self::QuestionHierarchy(p) => p.cohort_requirements(context),
        }.map_err(map_failure)
    }
    pub(crate) fn preflight_cohorts<C: DecodeStepControl>(&self, identities: &[ExecutionIdentity],
        weights: &Int4ModelWeights, control: &mut C) -> Result<(), BatchItemFailure> {
        let expected = self.expected();
        if identities.is_empty() || identities.len() != expected.native_chunks()
            || weights.group_width() != expected.group_width() || self.identities(control)? != identities {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        for identity in identities {
            poll(control)?;
            constrained_int4::check_model(identity, weights.identity())
                .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        }
        poll(control)
    }
    pub(crate) fn execute<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        planner: &SourceTaskPlanner, engine: &mut StrictInt4Engine<'_>, vocabulary: &ExtractionVocabulary,
        control: &mut C) -> Result<Int4SourceDocumentRun, BatchItemFailure> {
        match self {
            Self::Map(p) => p.execute_with_control(admitted, engine, vocabulary, control)
                .map(Int4SourceDocumentRun::Map).map_err(map_failure),
            Self::Keyphrases(p, limits) => p.execute_keyphrases_with_control(admitted, engine, vocabulary, limits, control)
                .map(Int4SourceDocumentRun::Keyphrases).map_err(keyphrase_failure),
            Self::Summary(p, limits) => p.execute_summary_with_control(admitted, engine, vocabulary, limits, control)
                .map(Int4SourceDocumentRun::Summary).map_err(summary_failure),
            Self::Question(p) => p.execute_with_control(admitted, engine, vocabulary, control)
                .map(Int4SourceDocumentRun::Question).map_err(map_failure),
            Self::SummarySynthesis(p) => p.execute_with_control(admitted, planner, engine, vocabulary, control)
                .map(Int4SourceDocumentRun::SummarySynthesis).map_err(map_failure),
            Self::SummaryHierarchy(p) => p.execute_with_control(admitted, planner, engine, vocabulary, control)
                .map(Int4SourceDocumentRun::SummaryHierarchy).map_err(map_failure),
            Self::QuestionSynthesis(p) => p.execute_with_control(admitted, planner, engine, vocabulary, control)
                .map(Int4SourceDocumentRun::QuestionSynthesis).map_err(map_failure),
            Self::QuestionHierarchy(p) => p.execute_with_control(admitted, planner, engine, vocabulary, control)
                .map(Int4SourceDocumentRun::QuestionHierarchy).map_err(map_failure),
        }
    }
    /// The selected native path already verifies every physical cohort. Only
    /// its complete semantic document enters the output stream or durable spool;
    /// scheduling remains fixed by the owning factory, not a result envelope.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_cohorts<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        planner: &SourceTaskPlanner, weights: &Int4ModelWeights, vocabulary: &ExtractionVocabulary,
        budget: Int4SourceMapCohortBudget, kernel: PackedInt4Kernel,
        hierarchy: Option<Int4HierarchyCohortSchedule>, control: &mut C)
        -> Result<Int4SourceDocumentRun, BatchItemFailure> {
        if let Some(schedule) = hierarchy {
            return match self {
                Self::SummaryHierarchy(p) => p.execute_hierarchy_cohorts_with_control(
                    admitted, planner, weights, vocabulary, schedule, budget, kernel, control)
                    .map(|run| Int4SourceDocumentRun::SummaryHierarchy(run.document)).map_err(map_failure),
                Self::QuestionHierarchy(p) => p.execute_hierarchy_cohorts_with_control(
                    admitted, planner, weights, vocabulary, schedule, budget, kernel, control)
                    .map(|run| Int4SourceDocumentRun::QuestionHierarchy(run.document)).map_err(map_failure),
                _ => Err(BatchItemFailure::fatal(BatchCode::Admission)),
            };
        }
        match self {
            Self::Map(p) => p.execute_cohorts_with_control(admitted, weights, vocabulary, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::Map(run.document)).map_err(map_failure),
            Self::Keyphrases(p, limits) => p.execute_keyphrases_cohorts_with_control(
                admitted, weights, vocabulary, limits, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::Keyphrases(run.document)).map_err(keyphrase_failure),
            Self::Summary(p, limits) => p.execute_summary_cohorts_with_control(
                admitted, weights, vocabulary, limits, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::Summary(run.document)).map_err(summary_failure),
            Self::Question(p) => p.execute_cohorts_with_control(admitted, weights, vocabulary, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::Question(run.document)).map_err(map_failure),
            Self::SummarySynthesis(p) => p.execute_cohorts_with_control(
                admitted, planner, weights, vocabulary, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::SummarySynthesis(run.document)).map_err(map_failure),
            Self::SummaryHierarchy(p) => p.execute_cohorts_with_control(
                admitted, planner, weights, vocabulary, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::SummaryHierarchy(run.document)).map_err(map_failure),
            Self::QuestionSynthesis(p) => p.execute_cohorts_with_control(
                admitted, planner, weights, vocabulary, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::QuestionSynthesis(run.document)).map_err(map_failure),
            Self::QuestionHierarchy(p) => p.execute_cohorts_with_control(
                admitted, planner, weights, vocabulary, budget, kernel, control)
                .map(|run| Int4SourceDocumentRun::QuestionHierarchy(run.document)).map_err(map_failure),
        }
    }
}
fn copy_identities<'a, C: DecodeStepControl>(identities: impl ExactSizeIterator<Item = &'a ExecutionIdentity>,
    control: &mut C) -> Result<Vec<ExecutionIdentity>, BatchItemFailure> {
    let mut result = Vec::new();
    result.try_reserve_exact(identities.len()).map_err(|_| BatchItemFailure::fatal(BatchCode::Allocation))?;
    for identity in identities { poll(control)?; result.push(identity.clone()); }
    Ok(result)
}
impl Configuration<'_> {
    pub(crate) fn plan<'s, C: DecodeStepControl>(&self, source: &'s str, control: &mut C)
        -> Result<NativePlan<'s>, BatchItemFailure> {
        poll(control)?;
        if source.is_empty() || source.len() > self.mapping.chunks.max_input_bytes {
            return Err(BatchItemFailure::fatal(BatchCode::DocumentLimit));
        }
        let context = PlanContext::new(self.identity, self.budget)
            .map_err(|_| BatchItemFailure::fatal(BatchCode::Admission))?;
        let width = self.group_width;
        let plan = match self.task {
            Int4SourceDocumentTask::Map(task) => NativePlan::Map(self.planner.plan_int4_map_with_control(
                source, task, self.budget, &context, self.planning, self.mapping, width, control).map_err(map_failure)?),
            Int4SourceDocumentTask::Keyphrases { options, limits, .. } => {
                let plan = self.planner.plan_int4_map_with_control(source, &SourceMapTask::Keyphrases(*options),
                    self.budget, &context, self.planning, self.mapping, width, control).map_err(map_failure)?;
                plan.check_keyphrases(*limits).map_err(keyphrase_failure)?;
                NativePlan::Keyphrases(plan, *limits)
            }
            Int4SourceDocumentTask::Summary { options, limits } => {
                let plan = self.planner.plan_int4_map_with_control(source, &SourceMapTask::Summarize(*options),
                    self.budget, &context, self.planning, self.mapping, width, control).map_err(map_failure)?;
                plan.check_summary(*limits).map_err(summary_failure)?;
                NativePlan::Summary(plan, *limits)
            }
            Int4SourceDocumentTask::Question(question) => NativePlan::Question(self.planner.plan_int4_question_with_control(
                source, question, self.budget, &context, self.planning, self.mapping, width, control).map_err(map_failure)?),
            Int4SourceDocumentTask::SummarySynthesis(request) => NativePlan::SummarySynthesis(
                self.planner.plan_int4_summary_synthesis_with_control(source, *request, self.budget, &context,
                    self.planning, self.mapping, width, control).map_err(map_failure)?),
            Int4SourceDocumentTask::SummaryHierarchy { request, limits } => NativePlan::SummaryHierarchy(
                self.planner.plan_int4_summary_hierarchy_with_control(source, *request, *limits, self.budget,
                    &context, self.planning, self.mapping, width, control).map_err(map_failure)?),
            Int4SourceDocumentTask::QuestionSynthesis(request) => NativePlan::QuestionSynthesis(
                self.planner.plan_int4_question_synthesis_with_control(source, request, self.budget, &context,
                    self.planning, self.mapping, width, control).map_err(map_failure)?),
            Int4SourceDocumentTask::QuestionHierarchy { request, limits } => NativePlan::QuestionHierarchy(
                self.planner.plan_int4_question_hierarchy_with_control(source, request, *limits, self.budget,
                    &context, self.planning, self.mapping, width, control).map_err(map_failure)?),
        };
        let expected = plan.expected();
        let work = expected.work()?;
        if expected.group_width() != width || expected.chunk_count() == 0
            || expected.chunk_count() > self.mapping.chunks.max_chunks
            || expected.native_chunks() == 0 || expected.native_chunks() > expected.chunk_count()
            || plan.max_kv_bytes() != self.budget.max_kv_bytes
            || !fits(work.model, self.mapping.max_model_work) || work.mask_node_visits > self.mapping.max_mask_visits {
            return Err(BatchItemFailure::fatal(BatchCode::Admission));
        }
        poll(control)?;
        Ok(plan)
    }
}
