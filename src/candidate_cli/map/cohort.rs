//! Explicit native cohort scheduling for complete structured document maps.
use super::*;
use crate::{
    batch::extract::quantized::long::cohort::{Int8ExtractionMapCohortMemoryLimits,
        Int8ExtractionMapCohortRequirement},
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits,
        lmhead::NANBEIGE_VOCAB_SIZE, portable_int8::batch::MAX_BATCH_ROWS},
};

impl MapCommand {
    pub(in crate::candidate_cli) fn cohort_selection(&self)
        -> Result<Option<Int8JsonSparseLimits>, CandidateError> {
        let Some(width) = self.cohort_chunks else {
            return if self.max_selected_rows.is_some() { Err(CandidateError::Arguments) } else { Ok(None) };
        };
        // Recheck semantic selection before private IO, even when a caller
        // mutates an already parsed command. A cohort must not ignore another
        // task's options or silently turn a synthesis request into a map.
        self.kind()?;
        self.question.validate(&self.task)?;
        self.extraction.validate(&self.task)?;
        self.extraction.object_limits(self)?;
        self.entities.limits(&self.task, self.max_map_result_bytes)?;
        self.summary.validate(&self.task, self.max_map_result_bytes)?;
        self.keyphrases.validate(&self.task, self.max_map_result_bytes)?;
        if self.summary.synthesis.synthesize_summary {
            self.summary.synthesis.check_planning(self.host.planning())?;
        }
        if !(1..=MAX_BATCH_ROWS).contains(&width) || width > self.max_chunks
            || self.extraction.prefill()?.is_some()
            || self.summary.synthesis.hierarchy.limits(self.summary.synthesis.synthesize_summary)?.is_some()
            || self.question.synthesis.hierarchy.limits(self.question.synthesis.synthesize_answer)?.is_some()
            || (self.task == "extract" && self.options.is_some()) {
            return Err(CandidateError::Arguments);
        }
        let selected = Int8JsonSparseLimits {
            max_rows_per_step: self.max_selected_rows.unwrap_or(NANBEIGE_VOCAB_SIZE) };
        selected.validate().map_err(|_| CandidateError::Arguments)?;
        Ok(Some(selected))
    }

    /// Exact common native-window quote used by extraction and built-in
    /// source maps. Their public host declarations delegate to the same
    /// checked structured-cohort storage authority. Complete-document plans,
    /// original bytes and final reducers are charged separately.
    pub(in crate::candidate_cli) fn cohort_requirements(&self, limits: Limits)
        -> Result<Option<Int8ExtractionMapCohortRequirement>, CandidateError> {
        if self.cohort_selection()?.is_none() { return Ok(None); }
        let budget = self.host.task_budget(limits);
        let mut required = Int8ExtractionMapCohortMemoryLimits {
            max_chunks: self.cohort_chunks.ok_or(CandidateError::Arguments)?,
            context_tokens: self.host.context_tokens,
            max_output_tokens_per_chunk: u64::from(budget.max_output_tokens),
            max_result_bytes_per_chunk: budget.max_output_bytes,
        }.requirements().map_err(|_| CandidateError::Arguments)?;
        if self.summary.synthesis.synthesize_summary || self.question.synthesis.synthesize_answer {
            // Discovery and final synthesis never coexist as native engines.
            // The continuation still owns one full scalar context and the
            // original per-task KV allowance, independent of discovery size.
            let phases = crate::tasks::source_planning::quantized::long::cohort::Int8SourceMapCohortRequirement {
                native: required.native, workspace_bytes: required.workspace_bytes,
                max_result_bytes: required.max_result_bytes,
            }.with_synthesis_context(self.host.context_tokens, budget.max_kv_bytes)
                .map_err(|_| CandidateError::Arguments)?;
            required.native = phases.native;
            required.workspace_bytes = phases.workspace_bytes;
            required.max_result_bytes = phases.max_result_bytes;
        }
        Ok(Some(required))
    }
}

#[cfg(test)] mod tests;
