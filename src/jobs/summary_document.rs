//! Feature-independent memory and lifetime admission for INT8 summary jobs.
//! Original source envelopes remain the durable item. These checked
//! quotes perform no IO and grant no allocation or native execution permit.
use crate::{
    batch::{BatchCode, BatchFault, BatchLimits, BatchWork,
        source::quantized::summary::{Int8SummaryDocumentBatchConfig,
            memory::{Int8SummaryDocumentMemoryLimits, Int8SummaryDocumentMemoryRequirement}}},
    jobs::{JobInputMemory, JobLimits, JobWork, population::PopulationReadLimits},
    native_engine::constrained_int8::sparse::Int8JsonSparseLimits,
    tasks::source_planning::quantized::long::cohort::{Int8SourceMapCohortBudget,
        Int8SourceMapCohortRequirement, COHORT_ENVELOPE_BYTES},
    validation::grounded_fields::GroundingBudget,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentJobMemoryLimits {
    pub document: Int8SummaryDocumentMemoryLimits,
    pub transport: PopulationReadLimits,
    pub journal_reserve_bytes: u64,
    pub serialization_reserve_bytes: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentJobMemoryRequirement {
    pub document: Int8SummaryDocumentMemoryRequirement,
    /// Common population and job-buffer reservation. Preparation/IO appear
    /// exactly once in the complete input quote, not twice.
    pub population_buffer_bytes: u64,
}
/// Complete durable ownership with the sequential discovery/continuation peak.
/// `document.native` already includes `cohort.native`; the latter is retained
/// only to construct the native execution budget, not as another allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Int8SummaryDocumentCohortJobMemoryRequirement {
    pub document: Int8SummaryDocumentMemoryRequirement,
    pub cohort: Int8SourceMapCohortRequirement,
    pub population_buffer_bytes: u64,
}
impl Int8SummaryDocumentCohortJobMemoryRequirement {
    pub fn cohort_budget(self, context_limit: usize) -> Int8SourceMapCohortBudget {
        crate::batch::source::quantized::summary::cohort::budget_for(self.cohort, context_limit)
    }
}
impl Int8SummaryDocumentJobMemoryLimits {
    pub fn requirements(self, config: Int8SummaryDocumentBatchConfig, job: JobLimits, input: JobInputMemory)
        -> Result<Int8SummaryDocumentJobMemoryRequirement, BatchFault> {
        check_limits(config, job)?;
        let transport = self.transport_limits(config, job)?;
        let document = self.document.requirements(config, transport).map_err(|_| BatchCode::InvalidLimits)?;
        self.include_population(document, job, input)
    }
    pub fn cohort_requirements(self, config: Int8SummaryDocumentBatchConfig, job: JobLimits,
        input: JobInputMemory, selected: Int8JsonSparseLimits)
        -> Result<Int8SummaryDocumentCohortJobMemoryRequirement, BatchFault> {
        check_cohort_limits(config, job, selected)?;
        let transport = self.transport_limits(config, job)?;
        let required = self.document.cohort_requirements(config, transport, selected)
            .map_err(|_| BatchCode::InvalidLimits)?;
        let durable = self.include_population(required.document, job, input)?;
        Ok(Int8SummaryDocumentCohortJobMemoryRequirement { document: durable.document,
            cohort: required.cohort, population_buffer_bytes: durable.population_buffer_bytes })
    }
    fn transport_limits(self, config: Int8SummaryDocumentBatchConfig, job: JobLimits)
        -> Result<BatchLimits, BatchFault> {
        self.transport.validate().map_err(|_| BatchCode::InvalidLimits)?;
        if self.journal_reserve_bytes == 0 || self.serialization_reserve_bytes == 0 {
            return Err(BatchCode::InvalidLimits.into());
        }
        let output_line = job.max_result_bytes.max(4096);
        // One bounded record parser and every complete source owner.
        // The durable id index and chosen input lifetime are priced separately.
        Ok(BatchLimits { max_line_bytes: job.max_input_bytes_per_item,
            max_document_bytes: config.mapping.chunks.max_input_bytes,
            max_id_bytes: 1, max_epoch_ids: 1, max_epoch_id_bytes: 1, max_json_depth: 64,
            max_input_bytes: self.transport.max_stream_bytes, max_requests: job.max_items,
            max_output_line_bytes: output_line, max_output_bytes: product(output_line as u64, 2)?,
            max_work: BatchWork { forward_positions: job.max_work.model.forward_positions,
                projected_logits: job.max_work.model.projected_logits } })
    }
    fn include_population(self, mut document: Int8SummaryDocumentMemoryRequirement,
        job: JobLimits, input: JobInputMemory) -> Result<Int8SummaryDocumentJobMemoryRequirement, BatchFault> {
        let population_buffer_bytes = sum(&[input.buffer_bytes(job).map_err(|_| BatchCode::InvalidLimits)?,
            self.document.preparation_reserve_bytes, self.document.io_reserve_bytes,
            self.journal_reserve_bytes, self.serialization_reserve_bytes])?;
        let common = sum(&[self.document.preparation_reserve_bytes, self.document.io_reserve_bytes])?;
        let extra = population_buffer_bytes.checked_sub(common).ok_or(BatchCode::InvalidLimits)?;
        document.input_bytes = sum(&[document.input_bytes, extra])?;
        sum(&[document.input_bytes, document.native.kv_bytes, document.workspace_bytes,
            document.document_workspace_bytes, document.output_reservation_bytes])?;
        Ok(Int8SummaryDocumentJobMemoryRequirement { document, population_buffer_bytes })
    }
}

pub(crate) fn check_cohort_limits(config: Int8SummaryDocumentBatchConfig, limits: JobLimits,
    selected: Int8JsonSparseLimits) -> Result<(), BatchFault> {
    check_limits(config, limits)?;
    crate::batch::source::quantized::summary::cohort::native_requirements(config, selected)
        .map_err(|_| BatchCode::InvalidLimits)?;
    if config.max_result_bytes().checked_add(COHORT_ENVELOPE_BYTES)
        .is_none_or(|bytes| bytes > limits.max_result_bytes as u64) {
        return Err(BatchCode::InvalidLimits.into());
    }
    Ok(())
}

pub(crate) fn check_limits(config: Int8SummaryDocumentBatchConfig, limits: JobLimits) -> Result<(), BatchFault> {
    limits.validate().map_err(|_| BatchCode::InvalidLimits)?; config.validate()?;
    if limits.max_work != (JobWork { model: config.max_model_work, mask_node_visits: config.max_mask_visits })
        || config.mapping.chunks.max_input_bytes > limits.max_input_bytes_per_item
        || config.max_result_bytes() > limits.max_result_bytes as u64 {
        return Err(BatchCode::InvalidLimits.into());
    }
    // Native source checks, evidence collection/lifting and exact aggregation
    // have distinct nonrenewable allowances. They are not journal columns, so
    // immutable attempts must cover their maximum across failures and resumes.
    verification_lifetime(config.source_verification_reservation()?,
        config.max_verification, limits.max_attempts)?;
    verification_lifetime(config.synthesis_verification_reservation(),
        config.max_synthesis_verification, limits.max_attempts)?;
    if config.summary_scan_reservation().checked_mul(limits.max_attempts)
        .is_none_or(|work| work > config.max_summary_scan_steps) {
        return Err(BatchCode::InvalidLimits.into());
    }
    Ok(())
}

fn verification_lifetime(per: GroundingBudget, lifetime: GroundingBudget, attempts: u64) -> Result<(), BatchFault> {
    let count = usize::try_from(attempts).map_err(|_| BatchCode::InvalidLimits)?;
    if count == 0 || per.max_fields.checked_mul(count).is_none_or(|n| n > lifetime.max_fields)
        || per.max_matches.checked_mul(count).is_none_or(|n| n > lifetime.max_matches)
        || per.max_scan_steps.checked_mul(attempts).is_none_or(|n| n > lifetime.max_scan_steps) {
        return Err(BatchCode::InvalidLimits.into());
    }
    Ok(())
}
fn product(value: u64, factor: u64) -> Result<u64, BatchFault> {
    value.checked_mul(factor).ok_or_else(|| BatchCode::InvalidLimits.into())
}
fn sum(values: &[u64]) -> Result<u64, BatchFault> {
    values.iter().try_fold(0_u64, |total, value| total.checked_add(*value).ok_or_else(|| BatchCode::InvalidLimits.into()))
}

#[cfg(test)] pub(crate) mod tests;
