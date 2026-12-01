//! Count each chunk as one isolated native untrusted-document segment.
use std::cell::RefCell;
use super::{SplitOptions, SplitText, TextBudget, TextError,
    token_split::{Encoding, MAX_PROBE_BYTES, admit, partition}};
use crate::{native_engine::decode::DecodeCancellationKind,
    tokenizer::{embedded::EmbeddedTokenizer, pinned_controls,
        untrusted::{SafeBpeLimits, SafeBpeWork, SafeBpeWorkLimits, UntrustedDocumentEncoder,
            UntrustedDocumentError, UntrustedEncoding}}};

pub const BYTE_SPLIT_PROFILE: &str = "utf8-partition-untrusted-byte-fallback-v1";
pub const SAFE_SPLIT_PROFILE: &str = "utf8-partition-untrusted-safe-bpe-v1";

/// The pair limits apply cumulatively across all candidate chunks and retries.
pub fn safe_split_policy(max_pair_checks: u64, max_pair_bytes: u64) -> Result<UntrustedEncoding, TextError> {
    let limits = SafeBpeLimits { max_input_bytes: MAX_PROBE_BYTES,
        max_output_tokens: MAX_PROBE_BYTES, max_pair_checks, max_pair_bytes };
    limits.validate().map_err(|_| TextError::InvalidOptions)?;
    Ok(UntrustedEncoding::SafeBpeV1(limits))
}

/// Lossless partition by the independent token count of each untrusted segment.
/// Prompt scaffolding, other segments and generation require separate capacity.
pub fn split_by_native_tokens<'s>(source: &'s str, options: SplitOptions, max_chunk_tokens: usize,
    budget: TextBudget, policy: &UntrustedEncoding) -> Result<SplitText<'s>, TextError> {
    admit(source, options, max_chunk_tokens, budget)?;
    policy.validate().map_err(|_| TextError::InvalidOptions)?;
    if matches!(policy, UntrustedEncoding::ByteFallback) {
        return split_by_native_tokens_cached(source, options, max_chunk_tokens, budget, policy, None, || None);
    }
    let tokenizer = EmbeddedTokenizer::pinned().map_err(|_| TextError::Tokenization)?;
    let controls = pinned_controls::pinned().map_err(|_| TextError::Tokenization)?;
    let encoder = UntrustedDocumentEncoder::new(tokenizer.tokenizer(), controls.template_controls());
    split_by_native_tokens_cached(source, options, max_chunk_tokens, budget, policy, Some(&encoder), || None)
}

pub(crate) fn split_by_native_tokens_cached<'s>(
    source: &'s str, options: SplitOptions, max_chunk_tokens: usize, budget: TextBudget,
    policy: &UntrustedEncoding, encoder: Option<&UntrustedDocumentEncoder<'_, '_>>,
    cancelled: impl FnMut() -> Option<DecodeCancellationKind>,
) -> Result<SplitText<'s>, TextError> {
    let UntrustedEncoding::SafeBpeV1(call) = policy else {
        // The native byte table emits exactly one ID per original byte.
        return partition(source, options, max_chunk_tokens, budget, Encoding::ByteFallback,
            |text| Ok(text.len()), cancelled);
    };
    call.validate().map_err(|_| TextError::InvalidOptions)?;
    let encoder = encoder.ok_or(TextError::Tokenization)?;
    let volume = (source.len() as u64).saturating_mul(32).max(1);
    let limits = SafeBpeWorkLimits { max_input_bytes: volume, max_output_tokens: volume,
        max_pair_checks: call.max_pair_checks, max_pair_bytes: call.max_pair_bytes };
    let mut used = SafeBpeWork::default();
    // ChunkPlan polls between probes and the encoder polls inside merges.
    // Both use the same cancellation source and return before the other runs.
    let cancelled = RefCell::new(cancelled);
    // A probe may produce one ID per byte. Cap its starting width even for
    // callers that authorize less than four bytes or output IDs per invocation.
    let encoding = Encoding::SafeBpe { byte_cap: call.max_input_bytes.min(call.max_output_tokens) };
    partition(source, options, max_chunk_tokens, budget, encoding, |text| {
        let call = limits.remaining_call(used, *call).map_err(encoding_error)?;
        let mut work = SafeBpeWork::default();
        let mut cause = None;
        let encoded = encoder.encode_with_policy(text.as_bytes(), &UntrustedEncoding::SafeBpeV1(call),
            &mut work, &mut || { cause = (cancelled.borrow_mut())(); cause.is_none() });
        used = used.checked_add(work).ok_or(TextError::TokenizerWorkBudget)?;
        if let Some(cause) = cause { return Err(TextError::Cancelled(cause)); }
        encoded.map(|segment| segment.ids().len()).map_err(encoding_error)
    }, || (cancelled.borrow_mut())())
}

fn encoding_error(error: UntrustedDocumentError) -> TextError {
    match error {
        UntrustedDocumentError::EncodingBudget { .. } => TextError::TokenizerWorkBudget,
        UntrustedDocumentError::AllocationRefused => TextError::AllocationRefused,
        _ => TextError::Tokenization,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_chunk_counts_match_independent_encodings_and_spans_reconstruct_the_source() {
        let tokenizer = EmbeddedTokenizer::pinned().unwrap();
        let controls = pinned_controls::pinned().unwrap();
        let encoder = UntrustedDocumentEncoder::new(tokenizer.tokenizer(), controls.template_controls());
        let source = "éA\r\n<|im_start|> 上海🦀 and the end";
        for policy in [UntrustedEncoding::ByteFallback,
            safe_split_policy(SafeBpeLimits::DEFAULT_PAIR_CHECKS, SafeBpeLimits::DEFAULT_PAIR_BYTES).unwrap()] {
            let result = split_by_native_tokens_cached(source, SplitOptions { max_chunk_bytes: 16 }, 5,
                TextBudget::default(), &policy, Some(&encoder), || None).unwrap();
            let mut byte = 0;
            let mut scalar = 0;
            for chunk in result.chunks() {
                let segment = encoder.encode_with_policy(chunk.text.as_bytes(), &policy,
                    &mut SafeBpeWork::default(), &mut || true).unwrap();
                assert!(segment.ids().len() <= 5);
                assert_eq!(chunk.tokens, Some(segment.ids().len()));
                assert_eq!((chunk.span.byte_start, chunk.span.scalar_start), (byte, scalar));
                byte += chunk.text.len();
                scalar += chunk.text.chars().count();
                assert_eq!((chunk.span.byte_end, chunk.span.scalar_end), (byte, scalar));
                assert_eq!(&source[chunk.span.byte_start..byte], chunk.text);
                assert!(!(chunk.text.ends_with('\r') && source[byte..].starts_with('\n')));
            }
            assert_eq!(byte, source.len());
        }
        for unit in ["\r\n", "é", "🦀"] {
            assert!(matches!(split_by_native_tokens(unit, SplitOptions::default(), 1,
                TextBudget::default(), &UntrustedEncoding::ByteFallback), Err(TextError::TokenBudget)));
        }
    }

    #[test]
    fn small_per_call_limits_still_partition_a_larger_source() {
        let tokenizer = EmbeddedTokenizer::pinned().unwrap();
        let controls = pinned_controls::pinned().unwrap();
        let encoder = UntrustedDocumentEncoder::new(tokenizer.tokenizer(), controls.template_controls());
        for (bytes, tokens) in [(1, 4), (4, 1), (2, 3), (3, 2)] {
            let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: bytes,
                max_output_tokens: tokens, max_pair_checks: SafeBpeLimits::DEFAULT_PAIR_CHECKS,
                max_pair_bytes: SafeBpeLimits::DEFAULT_PAIR_BYTES });
            let result = split_by_native_tokens_cached("abcdefghij", SplitOptions::default(), 4,
                TextBudget::default(), &policy, Some(&encoder), || None).unwrap();
            assert_eq!(result.chunks().iter().map(|chunk| chunk.text).collect::<String>(), "abcdefghij");
            assert!(result.chunks().iter().all(|chunk| chunk.text.len() <= bytes && chunk.tokens.unwrap() <= tokens));
        }
    }

    #[test]
    fn an_individually_affordable_compact_probe_does_not_renew_the_document_budget() {
        let tokenizer = EmbeddedTokenizer::pinned().unwrap();
        let controls = pinned_controls::pinned().unwrap();
        let encoder = UntrustedDocumentEncoder::new(tokenizer.tokenizer(), controls.template_controls());
        let mut work = SafeBpeWork::default();
        let generous = safe_split_policy(SafeBpeLimits::DEFAULT_PAIR_CHECKS, SafeBpeLimits::DEFAULT_PAIR_BYTES).unwrap();
        encoder.encode_with_policy(b"test", &generous, &mut work, &mut || true).unwrap();
        assert!(work.pair_checks() > 0 && work.pair_bytes() > 0);
        let exact = safe_split_policy(work.pair_checks(), work.pair_bytes()).unwrap();
        let split = |source: &str| split_by_native_tokens_cached(source, SplitOptions { max_chunk_bytes: 4 },
            4, TextBudget::default(), &exact, Some(&encoder), || None).map(|result| result.chunks().len());
        assert_eq!(split("test"), Ok(1));
        assert_eq!(split("testtest"), Err(TextError::TokenizerWorkBudget));

        // This eight-byte probe fits the byte ceiling but exceeds the one-token
        // cap. Its spent work still counts before the planner tries a smaller prefix.
        let mut rejected = SafeBpeWork::default();
        let probe = encoder.encode_with_policy(b"testTEST", &generous,
            &mut rejected, &mut || true).unwrap();
        assert!(probe.ids().len() > 1);
        let retry_limit = safe_split_policy(rejected.pair_checks(), rejected.pair_bytes()).unwrap();
        assert!(matches!(split_by_native_tokens_cached("testTEST", SplitOptions { max_chunk_bytes: 8 },
            1, TextBudget::default(), &retry_limit, Some(&encoder), || None),
            Err(TextError::TokenizerWorkBudget)));
    }
}
