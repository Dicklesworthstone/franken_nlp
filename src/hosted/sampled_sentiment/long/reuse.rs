//! Opt-in reuse of each chunk/axis prompt on the admitted document owner.
//! Sample addresses, cold work ceilings and the complete-document result stay
//! unchanged. The declaration already reserves its entire sampler ceiling.
use super::*;
use crate::native_engine::constrained_int8::json_sampling_reuse_workspace_bytes;

impl Int8SampledSentimentMapHostConfig {
    /// Pure complete-document quote with same-axis prompt reuse enabled.
    /// The extra sample addresses must fit before any private input is read.
    pub fn requirements_reusing_prefill(&self, task: TaskBudget, max_axes: usize)
        -> Result<Int8SampledSentimentMapMemoryRequirement, HostedError> {
        self.requirements_reusing_prefill_with_encoding(
            task, max_axes, &UntrustedEncoding::ByteFallback)
    }

    /// Reserve the configured sampler ceiling once. Unlike the single-context
    /// quote, the document quote already includes that entire declared amount.
    pub fn requirements_reusing_prefill_with_encoding(&self, task: TaskBudget,
        max_axes: usize, encoding: &UntrustedEncoding)
        -> Result<Int8SampledSentimentMapMemoryRequirement, HostedError> {
        let required = self.requirements_with_encoding(task, max_axes, encoding)?;
        let sampler = json_sampling_reuse_workspace_bytes(self.options.samples)
            .map_err(Int8SampledSentimentError::from).map_err(HostedError::SampledSentiment)?;
        if self.max_sampler_bytes < sampler {
            return Err(HostedError::Limits("INT8 sampled document reused-prefill sampler allowance"));
        }
        Ok(required)
    }
}

impl NlpEngine {
    /// Reuse each independent chunk/axis prompt across its samples. Prefix KV
    /// stays within one native owner; no cache crosses chunks or source calls.
    pub fn map_int8_sampled_sentiment_reusing_prefill(&self, model: &ResidentInt8,
        request: SentimentRequest, config: Int8SampledSentimentMapHostConfig,
        cancellation: CancellationToken) -> Result<HostedOutput<Int8SampledSentimentMapRun>, HostedError> {
        self.map_int8_sampled_sentiment_reusing_prefill_with_encoding(model, request, config,
            UntrustedEncoding::ByteFallback, cancellation)
    }

    /// Explicit source encoding and prompt morsels retain one whole-document
    /// allowance and the same sample addresses as cold execution.
    pub fn map_int8_sampled_sentiment_reusing_prefill_with_encoding(&self, model: &ResidentInt8,
        request: SentimentRequest, config: Int8SampledSentimentMapHostConfig,
        encoding: UntrustedEncoding, cancellation: CancellationToken)
        -> Result<HostedOutput<Int8SampledSentimentMapRun>, HostedError> {
        self.map_int8_sampled_sentiment_scheduled(model, request, config, encoding, true, cancellation)
    }

    /// One physical team owns all chunks, axes and reused prompt prefixes.
    /// The guarded result is returned only after all workers have joined.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_sampled_sentiment_reusing_prefill_with_threads(&self, model: &ResidentInt8,
        request: SentimentRequest, config: Int8SampledSentimentMapHostConfig,
        kernel: Int8Kernel, compute_threads: usize, cancellation: CancellationToken)
        -> Result<HostedInt8TeamResult<Int8SampledSentimentMapRun>, HostedError> {
        self.map_int8_sampled_sentiment_reusing_prefill_with_encoding_and_threads(model,
            request, config, UntrustedEncoding::ByteFallback, kernel, compute_threads, cancellation)
    }

    /// Combine explicit encoding, same-axis prompt reuse and an optional
    /// layer-major prefill on the same admitted native/team lifetime.
    #[allow(clippy::too_many_arguments)]
    pub fn map_int8_sampled_sentiment_reusing_prefill_with_encoding_and_threads(&self,
        model: &ResidentInt8, request: SentimentRequest, config: Int8SampledSentimentMapHostConfig,
        encoding: UntrustedEncoding, kernel: Int8Kernel, compute_threads: usize,
        cancellation: CancellationToken) -> Result<HostedInt8TeamResult<Int8SampledSentimentMapRun>, HostedError> {
        self.map_int8_sampled_sentiment_scheduled_with_threads(model, request, config,
            encoding, kernel, compute_threads, true, cancellation)
    }
}

pub(super) fn requirements_for_schedule(config: &Int8SampledSentimentMapHostConfig,
    task: TaskBudget, max_axes: usize, encoding: &UntrustedEncoding, reuse_prefill: bool)
    -> Result<Int8SampledSentimentMapMemoryRequirement, HostedError> {
    if reuse_prefill {
        config.requirements_reusing_prefill_with_encoding(task, max_axes, encoding)
    } else {
        config.requirements_with_encoding(task, max_axes, encoding)
    }
}

pub(super) fn validate_prepared_schedule(prepared: &PreparedInt8SampledSentimentMap,
    input: &MapInput, required: Int8SampledSentimentMapMemoryRequirement,
    model: &ArtifactIdentity, reuse_prefill: bool) -> Result<(), HostedError> {
    validate_prepared(prepared, input, required, model)?;
    let sampler = prepared.sampler_requirement_bytes().map_err(HostedError::SampledSentimentMap)?;
    if prepared.reuses_prefill() != reuse_prefill || sampler > input.config.max_sampler_bytes {
        return Err(HostedError::Limits("INT8 sampled document prepared physical schedule"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
