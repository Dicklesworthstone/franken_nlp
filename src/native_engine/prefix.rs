//! Private authority for owner-retained immutable native prefixes.
//!
//! A key binds the existing execution-identity projection to exact token ids,
//! their prompt roles, the causal mask, the checked kernel route and an explicit
//! private namespace. This module does not register a cache, grant shared-cache
//! eligibility, or retain prompt tokens. Native preparation owns the only
//! key/state pairing: it hashes the input it actually prefills and publishes
//! the opaque snapshot only after that prefill completes.
//!
//! Keys and namespaces deliberately have no serde or public digest surface.
//! They must not enter receipts, telemetry, or a cross-tenant cache index.

use std::{error::Error, fmt};

use sha2::{Digest, Sha256};

use crate::{
    execution_identity::{ExecutionIdentity, NumericsProfile},
    tasks::ir::PromptSegmentKind,
};

use super::{
    decode::{DecodeCancellationKind, DecodeStepControl},
    int4::PackedInt4Kernel,
    lmhead::NANBEIGE_VOCAB_SIZE,
    quant_algebra::MAX_MODEL_K,
    rope::DEFAULT_ADMITTED_CONTEXT_CAP,
    simd::{Int8Kernel, Int8KernelKind},
    strict_int4::STRICT_INT4_EXECUTION,
    strict_int8::STRICT_INT8_EXECUTION,
};

const KEY_DOMAIN: &[u8] = b"franken_nlp/private-prefix-authority/v1\0";
const CHECKPOINT_TOKENS: usize = 128;
// ExecutionIdentity's canonical projection currently creates its field map
// before selecting fields. Bound all input text before calling that encoder,
// including fields intentionally excluded from prefix reuse.
const MAX_IDENTITY_TEXT_BYTES: usize = 65_536;

/// An explicit caller-owned isolation domain for private prefix handles.
///
/// Equal bytes intentionally select the same domain. This is not an identity
/// authenticator or a shared-cache eligibility claim; callers must preserve
/// their own owner/tenant boundary when choosing and retaining this value.
/// There is no ambient/default namespace.
#[derive(Clone, Eq, PartialEq)]
pub struct PrefixNamespace([u8; 32]);

impl PrefixNamespace {
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl fmt::Debug for PrefixNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixNamespace { [redacted] }")
    }
}

/// Per-token origin in the already-tokenized prompt ABI.
///
/// These labels preserve the caller's trusted segmentation. Labeling a token
/// does not authorize it as a control token or replace TaskIR/template checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixTokenRole {
    GlobalPolicy,
    TaskInstruction,
    Document,
    AnswerScaffold,
    Generated,
}

impl PrefixTokenRole {
    const fn tag(self) -> u8 {
        match self {
            Self::GlobalPolicy => 0,
            Self::TaskInstruction => 1,
            Self::Document => 2,
            Self::AnswerScaffold => 3,
            Self::Generated => 4,
        }
    }
}

impl From<PromptSegmentKind> for PrefixTokenRole {
    fn from(kind: PromptSegmentKind) -> Self {
        match kind {
            PromptSegmentKind::GlobalPolicy => Self::GlobalPolicy,
            PromptSegmentKind::TaskInstruction => Self::TaskInstruction,
            PromptSegmentKind::Document => Self::Document,
            PromptSegmentKind::AnswerScaffold => Self::AnswerScaffold,
        }
    }
}

/// Explicit attention-mask authority, with no implicit mask fallback.
///
/// This version admits only full causal attention from absolute position zero.
/// Sliding-window requests remain representable so a changed mask is rejected
/// before snapshot import; this module does not implement that attention mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixMask {
    Causal,
    SlidingWindow { window_tokens: usize },
}

/// Borrowed exact input to native prefix preparation or reuse.
///
/// The native entry point must prefill these same tokens, and only publishes
/// its opaque snapshot after successful completion. A caller cannot attach
/// this metadata to arbitrary pre-existing KV storage.
#[derive(Clone, Copy)]
pub struct PrefixInput<'a> {
    pub namespace: &'a PrefixNamespace,
    pub tokens: &'a [u32],
    pub roles: &'a [PrefixTokenRole],
    pub mask: PrefixMask,
}

impl fmt::Debug for PrefixInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixInput { [redacted] }")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RouteKind {
    Int8,
    Int4 { group_width: usize },
}

/// Exact strict numerics route, derived from a hardware-checked kernel handle.
///
/// Group width and actual leaf-kernel selection remain part of authority even
/// when two strict routes are expected to produce the same arithmetic result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefixRoute {
    kind: RouteKind,
    kernel: Int8KernelKind,
}

impl PrefixRoute {
    #[must_use]
    pub fn strict_int8(kernel: Int8Kernel) -> Self {
        Self { kind: RouteKind::Int8, kernel: kernel.kind() }
    }

    pub fn strict_int4(
        group_width: usize,
        kernel: PackedInt4Kernel,
    ) -> Result<Self, PrefixError> {
        if group_width == 0 || group_width > MAX_MODEL_K {
            return Err(PrefixError::Route);
        }
        Ok(Self { kind: RouteKind::Int4 { group_width }, kernel: kernel.kind() })
    }

    fn check_identity(self, identity: &ExecutionIdentity) -> Result<(), PrefixError> {
        let (version, backend) = match self.kind {
            RouteKind::Int8 => (1, STRICT_INT8_EXECUTION),
            RouteKind::Int4 { .. } => (2, STRICT_INT4_EXECUTION),
        };
        if identity.numerics_profile != (NumericsProfile::StrictQuantized { version })
            || identity.backend_semantic_version != backend
            || identity.kv_dtype != "bf16"
        {
            return Err(PrefixError::Route);
        }
        Ok(())
    }

    fn hash_into(self, hasher: &mut Sha256) {
        match self.kind {
            RouteKind::Int8 => hasher.update([0]),
            RouteKind::Int4 { group_width } => {
                hasher.update([1]);
                hasher.update((group_width as u64).to_le_bytes());
            }
        }
        let kernel = self.kernel.id().as_bytes();
        hasher.update((kernel.len() as u64).to_le_bytes());
        hasher.update(kernel);
    }
}

/// Refusals expose no tokens, namespaces, model digests or private key bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixError {
    Identity,
    Route,
    Input,
    Context,
    Mask,
    Mismatch,
    Cancelled(DecodeCancellationKind),
}

impl fmt::Display for PrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identity => f.write_str("invalid or oversized prefix execution identity"),
            Self::Route => f.write_str("prefix route does not match the strict execution contract"),
            Self::Input => f.write_str("invalid prefix token or role input"),
            Self::Context => f.write_str("prefix exceeds the admitted native context"),
            Self::Mask => f.write_str("unsupported prefix attention mask"),
            Self::Mismatch => f.write_str("immutable prefix authority mismatch"),
            Self::Cancelled(cause) => write!(f, "prefix authority cancelled: {cause:?}"),
        }
    }
}

impl Error for PrefixError {}

/// Only native preparation may pair this authority with successfully sealed
/// state. There is intentionally no public constructor, digest accessor,
/// serialization, or arbitrary-cache import surface.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct PrefixKey {
    digest: [u8; 32],
    token_count: usize,
}

impl fmt::Debug for PrefixKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixKey { [redacted] }")
    }
}

impl PrefixKey {
    pub(crate) fn for_prefill<C: DecodeStepControl + ?Sized>(
        identity: &ExecutionIdentity,
        route: PrefixRoute,
        input: PrefixInput<'_>,
        context_capacity: usize,
        control: &mut C,
    ) -> Result<Self, PrefixError> {
        checkpoint(control, 0)?;
        if context_capacity == 0
            || context_capacity > DEFAULT_ADMITTED_CONTEXT_CAP
            || input.tokens.len() > context_capacity
        {
            return Err(PrefixError::Context);
        }
        if input.tokens.is_empty() || input.tokens.len() != input.roles.len() {
            return Err(PrefixError::Input);
        }
        if input.mask != PrefixMask::Causal {
            return Err(PrefixError::Mask);
        }
        route.check_identity(identity)?;
        bounded_identity(identity)?;
        let execution = identity.prefix_cache_key().map_err(|_| PrefixError::Identity)?;
        checkpoint(control, 0)?;

        let mut hasher = Sha256::new();
        hasher.update(KEY_DOMAIN);
        hasher.update(execution.into_bytes());
        hasher.update(input.namespace.0);
        route.hash_into(&mut hasher);
        // The only admitted mask is full causal attention from position zero.
        hasher.update([0]);
        hasher.update((input.tokens.len() as u64).to_le_bytes());
        for (index, (&token, &role)) in input.tokens.iter().zip(input.roles).enumerate() {
            if index != 0 && index % CHECKPOINT_TOKENS == 0 {
                checkpoint(control, index)?;
            }
            if token as usize >= NANBEIGE_VOCAB_SIZE {
                return Err(PrefixError::Input);
            }
            hasher.update(role.tag().to_le_bytes());
            hasher.update(token.to_le_bytes());
        }
        checkpoint(control, input.tokens.len())?;
        Ok(Self { digest: hasher.finalize().into(), token_count: input.tokens.len() })
    }

    /// Authenticate before allocating a continuation or borrowing retained KV.
    /// Capacity is an admission bound, not cache identity: a larger private
    /// continuation can reuse the same prefix under the same strict route.
    pub(crate) fn check<C: DecodeStepControl + ?Sized>(
        &self,
        identity: &ExecutionIdentity,
        route: PrefixRoute,
        input: PrefixInput<'_>,
        context_capacity: usize,
        control: &mut C,
    ) -> Result<(), PrefixError> {
        let candidate = Self::for_prefill(identity, route, input, context_capacity, control)?;
        if self != &candidate {
            return Err(PrefixError::Mismatch);
        }
        Ok(())
    }

    pub(crate) const fn token_count(&self) -> usize {
        self.token_count
    }
}

fn checkpoint<C: DecodeStepControl + ?Sized>(
    control: &mut C,
    next_token: usize,
) -> Result<(), PrefixError> {
    match control.prefill_checkpoint(next_token) {
        Some(cause) => Err(PrefixError::Cancelled(cause)),
        None => Ok(()),
    }
}

fn bounded_identity(identity: &ExecutionIdentity) -> Result<(), PrefixError> {
    let fields = [
        identity.source_revision.as_str(),
        identity.artifact_format.as_str(),
        identity.quant_recipe.as_str(),
        identity.task_spec.as_str(),
        identity.grammar_compiler_version.as_str(),
        identity.kv_dtype.as_str(),
        identity.sampler_version.as_str(),
        identity.backend_semantic_version.as_str(),
        identity.host_class.as_deref().unwrap_or(""),
        identity.compiler_identity.as_deref().unwrap_or(""),
    ];
    let mut bytes = 0usize;
    for field in fields {
        bytes = bytes.checked_add(field.len()).ok_or(PrefixError::Identity)?;
        if bytes > MAX_IDENTITY_TEXT_BYTES {
            return Err(PrefixError::Identity);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_identity::{Sha256Digest, ThinkingMode, ToolMode};

    struct Live;
    impl DecodeStepControl for Live {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
            None
        }
    }

    fn identity() -> ExecutionIdentity {
        let digest = Sha256Digest::of_bytes(b"private-prefix-test-identity");
        ExecutionIdentity {
            schema_version: 1,
            source_revision: "test-revision".into(),
            logical_model_digest: digest,
            artifact_format: "test-int8-artifact".into(),
            quant_recipe: "test-int8-recipe".into(),
            packing_set_digest: digest,
            tokenizer_digest: digest,
            template_digest: digest,
            task_spec: "classify-v1".into(),
            taskir_digest: digest,
            prompt_digest: digest,
            grammar_compiler_version: "test-grammar-v1".into(),
            schema_digest: digest,
            numerics_profile: NumericsProfile::StrictQuantized { version: 1 },
            kv_dtype: "bf16".into(),
            sampler_version: "test-sampler-v1".into(),
            thinking_mode: ThinkingMode::Disabled,
            tool_mode: ToolMode::None,
            calibration_digest: digest,
            decision_policy_digest: digest,
            backend_semantic_version: STRICT_INT8_EXECUTION.into(),
            host_class: None,
            compiler_identity: None,
        }
    }

    fn input<'a>(
        namespace: &'a PrefixNamespace,
        tokens: &'a [u32],
        roles: &'a [PrefixTokenRole],
    ) -> PrefixInput<'a> {
        PrefixInput { namespace, tokens, roles, mask: PrefixMask::Causal }
    }

    fn int8_key(identity: &ExecutionIdentity, input: PrefixInput<'_>) -> PrefixKey {
        PrefixKey::for_prefill(
            identity,
            PrefixRoute::strict_int8(Int8Kernel::scalar()),
            input,
            512,
            &mut Live,
        ).unwrap()
    }

    #[test]
    fn exact_tokens_roles_and_namespace_are_required_for_reuse() {
        let identity = identity();
        let namespace = PrefixNamespace::new([9; 32]);
        let tokens = [7, 11, 13];
        let roles = [
            PrefixTokenRole::GlobalPolicy,
            PrefixTokenRole::Document,
            PrefixTokenRole::AnswerScaffold,
        ];
        let input = input(&namespace, &tokens, &roles);
        let key = int8_key(&identity, input);
        let route = PrefixRoute::strict_int8(Int8Kernel::scalar());
        assert_eq!(key.token_count(), 3);
        assert_eq!(key.check(&identity, route, input, 8192, &mut Live), Ok(()));

        for changed_tokens in [[7, 11, 17], [11, 7, 13], [7, 13, 11]] {
            assert_eq!(
                key.check(&identity, route, PrefixInput { tokens: &changed_tokens, ..input }, 512, &mut Live),
                Err(PrefixError::Mismatch),
            );
        }
        let changed_roles = [
            PrefixTokenRole::GlobalPolicy,
            PrefixTokenRole::TaskInstruction,
            PrefixTokenRole::AnswerScaffold,
        ];
        assert_eq!(
            key.check(&identity, route, PrefixInput { roles: &changed_roles, ..input }, 512, &mut Live),
            Err(PrefixError::Mismatch),
        );
        let other_namespace = PrefixNamespace::new([8; 32]);
        assert_eq!(
            key.check(&identity, route, PrefixInput { namespace: &other_namespace, ..input }, 512, &mut Live),
            Err(PrefixError::Mismatch),
        );
        assert_eq!(
            key.check(&identity, route, PrefixInput { tokens: &tokens[..2], roles: &roles[..2], ..input }, 512, &mut Live),
            Err(PrefixError::Mismatch),
        );
    }

    #[test]
    fn existing_identity_projection_is_preserved_without_broadening() {
        let namespace = PrefixNamespace::new([1; 32]);
        let input = input(&namespace, &[23], &[PrefixTokenRole::Document]);
        let original = identity();
        let key = int8_key(&original, input);
        let changed_digest = Sha256Digest::of_bytes(b"changed-authority");
        let mut changed = original.clone();
        changed.prompt_digest = changed_digest;
        assert_ne!(key, int8_key(&changed, input));
        changed = original.clone();
        changed.template_digest = changed_digest;
        assert_ne!(key, int8_key(&changed, input));
        changed = original.clone();
        changed.tokenizer_digest = changed_digest;
        assert_ne!(key, int8_key(&changed, input));
        changed = original.clone();
        changed.logical_model_digest = changed_digest;
        assert_ne!(key, int8_key(&changed, input));

        // The central PrefixCache projection intentionally excludes these
        // output-policy fields; this layer must not invent a second policy.
        changed = original;
        changed.task_spec = "different-finalizer".into();
        changed.taskir_digest = changed_digest;
        changed.sampler_version = "different-sampler".into();
        changed.calibration_digest = changed_digest;
        changed.decision_policy_digest = changed_digest;
        assert_eq!(key, int8_key(&changed, input));
    }

    #[test]
    fn mask_profile_backend_and_exact_kernel_route_fail_closed() {
        let namespace = PrefixNamespace::new([2; 32]);
        let input = input(&namespace, &[29], &[PrefixTokenRole::Document]);
        let identity = identity();
        let route = PrefixRoute::strict_int8(Int8Kernel::scalar());
        let key = int8_key(&identity, input);
        assert_eq!(
            key.check(&identity, route, PrefixInput { mask: PrefixMask::SlidingWindow { window_tokens: 512 }, ..input }, 512, &mut Live),
            Err(PrefixError::Mask),
        );
        let mut changed = identity.clone();
        changed.numerics_profile = NumericsProfile::StrictQuantized { version: 2 };
        assert_eq!(key.check(&changed, route, input, 512, &mut Live), Err(PrefixError::Route));
        changed = identity.clone();
        changed.backend_semantic_version = STRICT_INT4_EXECUTION.into();
        assert_eq!(key.check(&changed, route, input, 512, &mut Live), Err(PrefixError::Route));
        changed = identity.clone();
        changed.kv_dtype = "f32".into();
        assert_eq!(key.check(&changed, route, input, 512, &mut Live), Err(PrefixError::Route));
        changed = identity.clone();
        changed.thinking_mode = ThinkingMode::Enabled;
        assert_eq!(key.check(&changed, route, input, 512, &mut Live), Err(PrefixError::Mismatch));
        changed = identity.clone();
        changed.tool_mode = ToolMode::Json;
        assert_eq!(key.check(&changed, route, input, 512, &mut Live), Err(PrefixError::Mismatch));
        changed.tool_mode = ToolMode::Xml;
        assert_eq!(key.check(&changed, route, input, 512, &mut Live), Err(PrefixError::Mismatch));

        // Metadata-only negative control: no unsupported ISA is executed and
        // public callers can construct a route only from a checked handle.
        let other_kernel = PrefixRoute { kind: RouteKind::Int8, kernel: Int8KernelKind::Avx2WidenedI16 };
        assert_eq!(key.check(&identity, other_kernel, input, 512, &mut Live), Err(PrefixError::Mismatch));
    }

    #[test]
    fn int4_group_width_and_family_are_part_of_authority() {
        let namespace = PrefixNamespace::new([3; 32]);
        let input = input(&namespace, &[31], &[PrefixTokenRole::GlobalPolicy]);
        let mut identity = identity();
        identity.numerics_profile = NumericsProfile::StrictQuantized { version: 2 };
        identity.backend_semantic_version = STRICT_INT4_EXECUTION.into();
        let route = PrefixRoute::strict_int4(32, PackedInt4Kernel::scalar()).unwrap();
        let key = PrefixKey::for_prefill(&identity, route, input, 512, &mut Live).unwrap();
        let other = PrefixRoute::strict_int4(128, PackedInt4Kernel::scalar()).unwrap();
        assert_eq!(key.check(&identity, other, input, 512, &mut Live), Err(PrefixError::Mismatch));
        assert_eq!(
            key.check(&identity, PrefixRoute::strict_int8(Int8Kernel::scalar()), input, 512, &mut Live),
            Err(PrefixError::Route),
        );
        assert_eq!(PrefixRoute::strict_int4(0, PackedInt4Kernel::scalar()), Err(PrefixError::Route));
        assert_eq!(PrefixRoute::strict_int4(MAX_MODEL_K + 1, PackedInt4Kernel::scalar()), Err(PrefixError::Route));
    }

    #[test]
    fn malformed_input_and_unbounded_identity_are_rejected() {
        let namespace = PrefixNamespace::new([4; 32]);
        let identity = identity();
        let route = PrefixRoute::strict_int8(Int8Kernel::scalar());
        let check = |input, capacity| PrefixKey::for_prefill(&identity, route, input, capacity, &mut Live);
        assert_eq!(check(input(&namespace, &[], &[]), 512), Err(PrefixError::Input));
        assert_eq!(check(input(&namespace, &[1], &[]), 512), Err(PrefixError::Input));
        assert_eq!(
            check(input(&namespace, &[NANBEIGE_VOCAB_SIZE as u32], &[PrefixTokenRole::Document]), 512),
            Err(PrefixError::Input),
        );
        let input = input(&namespace, &[1, 2], &[PrefixTokenRole::Document; 2]);
        assert_eq!(check(input, 0), Err(PrefixError::Context));
        assert_eq!(check(input, 1), Err(PrefixError::Context));
        assert_eq!(check(input, DEFAULT_ADMITTED_CONTEXT_CAP + 1), Err(PrefixError::Context));
        let mut changed = identity.clone();
        changed.schema_version = 0;
        assert_eq!(PrefixKey::for_prefill(&changed, route, input, 512, &mut Live), Err(PrefixError::Identity));
        changed = identity;
        changed.task_spec = "x".repeat(MAX_IDENTITY_TEXT_BYTES + 1);
        assert_eq!(PrefixKey::for_prefill(&changed, route, input, 512, &mut Live), Err(PrefixError::Identity));
    }

    #[test]
    fn all_cancellation_causes_survive_without_retry_or_reclassification() {
        struct Cancel { cause: DecodeCancellationKind, calls: usize }
        impl DecodeStepControl for Cancel {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                self.calls += 1;
                Some(self.cause)
            }
        }
        let namespace = PrefixNamespace::new([5; 32]);
        let input = input(&namespace, &[37], &[PrefixTokenRole::Document]);
        for cause in [
            DecodeCancellationKind::User,
            DecodeCancellationKind::Timeout,
            DecodeCancellationKind::Deadline,
            DecodeCancellationKind::PollQuota,
            DecodeCancellationKind::CostBudget,
            DecodeCancellationKind::FailFast,
            DecodeCancellationKind::RaceLost,
            DecodeCancellationKind::ParentCancelled,
            DecodeCancellationKind::ResourceUnavailable,
            DecodeCancellationKind::Shutdown,
            DecodeCancellationKind::LinkedExit,
        ] {
            let mut control = Cancel { cause, calls: 0 };
            assert_eq!(
                PrefixKey::for_prefill(&identity(), PrefixRoute::strict_int8(Int8Kernel::scalar()), input, 512, &mut control),
                Err(PrefixError::Cancelled(cause)),
            );
            assert_eq!(control.calls, 1);
        }
    }

    #[test]
    fn hashing_checks_cancellation_between_chunks_and_before_publication() {
        struct AtPosition { stop: usize, seen: Vec<usize> }
        impl DecodeStepControl for AtPosition {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                panic!("prefix work must use prefill checkpoints");
            }
            fn prefill_checkpoint(&mut self, position: usize) -> Option<DecodeCancellationKind> {
                self.seen.push(position);
                (position == self.stop).then_some(DecodeCancellationKind::Deadline)
            }
        }
        let namespace = PrefixNamespace::new([6; 32]);
        let tokens = [41; 257];
        let roles = [PrefixTokenRole::Document; 257];
        let input = input(&namespace, &tokens, &roles);
        let route = PrefixRoute::strict_int8(Int8Kernel::scalar());
        for (stop, expected) in [
            (128, vec![0, 0, 128]),
            (257, vec![0, 0, 128, 256, 257]),
        ] {
            let mut control = AtPosition { stop, seen: Vec::new() };
            assert_eq!(
                PrefixKey::for_prefill(&identity(), route, input, 512, &mut control),
                Err(PrefixError::Cancelled(DecodeCancellationKind::Deadline)),
            );
            assert_eq!(control.seen, expected);
        }
    }

    #[test]
    fn private_material_has_no_debug_output() {
        let namespace = PrefixNamespace::new([0xab; 32]);
        let input = input(&namespace, &[91_337], &[PrefixTokenRole::Document]);
        let key = int8_key(&identity(), input);
        assert_eq!(format!("{namespace:?}"), "PrefixNamespace { [redacted] }");
        assert_eq!(format!("{input:?}"), "PrefixInput { [redacted] }");
        assert_eq!(format!("{key:?}"), "PrefixKey { [redacted] }");
        for error in [PrefixError::Identity, PrefixError::Route, PrefixError::Input,
            PrefixError::Context, PrefixError::Mask, PrefixError::Mismatch] {
            assert!(!error.to_string().contains("91337"));
        }
    }

    #[test]
    fn taskir_role_conversion_preserves_each_distinct_role() {
        for (segment, expected) in [
            (PromptSegmentKind::GlobalPolicy, PrefixTokenRole::GlobalPolicy),
            (PromptSegmentKind::TaskInstruction, PrefixTokenRole::TaskInstruction),
            (PromptSegmentKind::Document, PrefixTokenRole::Document),
            (PromptSegmentKind::AnswerScaffold, PrefixTokenRole::AnswerScaffold),
        ] {
            assert_eq!(PrefixTokenRole::from(segment), expected);
            assert_ne!(expected, PrefixTokenRole::Generated);
        }
    }
}
