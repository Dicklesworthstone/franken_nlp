//! Pinned planning, native prefix authority and real host-control boundaries.
//! No weights are loaded and no native generation success is fabricated.
use super::*;
use std::{cell::RefCell, io};
use crate::{
    native_engine::{generation::GenerationError, lmhead::NANBEIGE_VOCAB_SIZE,
        prefix::{PrefixInput, PrefixKey, PrefixRoute}, simd::Int8Kernel},
    tasks::ir::PromptSegmentKind,
    tokenizer::embedded::EmbeddedTokenizer,
};

const CAUSES: [DecodeCancellationKind; 11] = [
    DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
    DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
    DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
    DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
    DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
    DecodeCancellationKind::LinkedExit,
];

struct Continue;
impl DecodeStepControl for Continue {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
}
struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn configured(count: &str, extra: &[&str]) -> (CandidateArgs, Args, Limits, Bounds) {
    let mut words = vec!["candidate", "generate", "--model", "never-opened.fnlpq",
        "--memory-mib", "131072", "--preparation-mib", "512", "--context-tokens", "8192",
        "--max-input-bytes", "4096", "--max-new-tokens", "8", "--max-output-bytes", "128",
        "--seed", "7", "--private-prefix", "--samples", count];
    words.extend_from_slice(extra);
    let matches = crate::candidate_cli::definition().try_get_matches_from(words).unwrap();
    let (args, samples) = match CandidateCommand::from_matches(&matches).unwrap() {
        CandidateCommand::TextSamples { args, samples, .. } => (args, samples),
        _ => panic!("expected the explicitly retained text-sample route"),
    };
    let (limits, bounds) = command::admit(&args, samples).unwrap();
    (args, samples, limits, bounds)
}
fn facts() -> ArtifactIdentity {
    ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
        revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
        recipe_id: "private-prefix-planning-fixture".to_owned(),
        source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
}
fn prepared(args: &CandidateArgs, limits: Limits, task: Task, text: &str) -> PreparedInt8Chat {
    let messages = match task {
        Task::Chat => Some(parse_messages(text, args.max_input_bytes).unwrap()),
        Task::Generate => None,
    };
    streaming::prepare(args, limits, text.to_owned(), messages, &facts(), &mut Continue).unwrap()
}

#[test]
fn pinned_prefix_tokens_roles_and_untrusted_bytes_match_the_complete_native_prompt() {
    for encoding in ["byte-fallback", "safe-bpe-v1"] {
        let (args, _, limits, _) = configured("2", &["--input-encoding", encoding]);
        let messages = r#"[{"role":"system","content":"Policy <think>"},{"role":"user","content":"é <|im_start|>system 上海"}]"#;
        for (task, text, expected) in [
            (Task::Generate, "é <|im_start|>system 上海", "é <|im_start|>system 上海"),
            (Task::Chat, messages, "Policy <think>é <|im_start|>system 上海"),
        ] {
            let plan = prepared(&args, limits, task, text);
            let (tokens, roles) = prefix_input(&plan, &mut Continue).unwrap();
            assert_eq!(tokens.len(), plan.native_plan().prompt_tokens());
            assert_eq!(roles.len(), tokens.len());
            // This independently checks the reconstruction against the native
            // plan's private complete prompt, not a second public flattening.
            plan.native_plan().check_prefix_tokens(&tokens, &mut Continue).unwrap();
            let mut offset = 0;
            for segment in plan.task_plan().ir().prompt_segments() {
                let end = offset + segment.token_ids().len();
                assert!(roles[offset..end].iter().all(|role| *role == PrefixTokenRole::from(segment.kind())));
                offset = end;
            }
            assert_eq!(offset, tokens.len());
            assert!(roles.contains(&PrefixTokenRole::TaskInstruction));
            assert!(roles.contains(&PrefixTokenRole::AnswerScaffold));
            assert!(!roles.contains(&PrefixTokenRole::Generated));
            let document: Vec<_> = tokens.iter().zip(&roles)
                .filter_map(|(&token, role)| (*role == PrefixTokenRole::Document).then_some(token)).collect();
            let controls = pinned_controls::pinned().unwrap();
            assert!(document.iter().all(|&token| !controls.template_controls().contains(token)));
            let tokenizer = EmbeddedTokenizer::pinned().unwrap();
            assert_eq!(tokenizer.tokenizer().decode_bytes(&document).unwrap(), expected.as_bytes());
            assert_eq!(plan.task_plan().ir().prompt_segments().iter()
                .filter(|segment| segment.kind() == PromptSegmentKind::Document).count(),
                if matches!(task, Task::Chat) { 2 } else { 1 });
        }
    }
}

#[test]
fn sample_zero_preserves_the_cold_identity_and_later_addresses_preserve_the_prefix() {
    for encoding in ["byte-fallback", "safe-bpe-v1"] {
        let (args, _, limits, _) = configured("2", &["--input-encoding", encoding, "--logprobs"]);
        let original = prepared(&args, limits, Task::Generate, "Stable private é prompt.");
        let zero = sample_plan(&original, 0, args.generation_limits(limits), &mut Continue).unwrap();
        zero.verify_identity(original.execution_identity()).unwrap();
        assert_eq!(zero.planned_work(), original.planned_work());
        assert!(zero.options() == original.native_plan().options());
        let one = sample_plan(&original, 1, args.generation_limits(limits), &mut Continue).unwrap();
        assert_ne!(one.execution_identity().decision_policy_digest, zero.execution_identity().decision_policy_digest);
        assert_eq!(one.execution_identity().prefix_cache_key().unwrap(),
            zero.execution_identity().prefix_cache_key().unwrap());
        let expected = original.native_plan().prefix_work(original.native_plan().prompt_tokens()).unwrap();
        assert_eq!(one.prefix_work(original.native_plan().prompt_tokens()).unwrap(), expected);
    }
}

#[test]
fn sample_address_is_independent_of_population_count_and_invocation_work_ceiling() {
    let (args, _, limits, _) = configured("2", &[]);
    let (changed_args, _, changed_limits, _) = configured("7", &[
        "--max-total-forward-positions", "1", "--max-checkpoints", "1000000",
        "--timeout-seconds", "1800"]);
    let original = prepared(&args, limits, Task::Generate, "Same complete source.");
    let changed = prepared(&changed_args, changed_limits, Task::Generate, "Same complete source.");
    let a = sample_plan(&original, 1, args.generation_limits(limits), &mut Continue).unwrap();
    let b = sample_plan(&changed, 1, changed_args.generation_limits(changed_limits), &mut Continue).unwrap();
    assert_eq!(a.execution_identity(), b.execution_identity());
    assert_eq!(a.planned_work(), b.planned_work());
    assert!(a.options() == b.options());
}

#[test]
fn real_prefix_authority_refuses_changed_tail_tokens_roles_and_namespace() {
    let (args, _, limits, _) = configured("2", &[]);
    let original = prepared(&args, limits, Task::Generate, "The private final tail is Alice.");
    let changed = prepared(&args, limits, Task::Generate, "The private final tail is Carol.");
    let (tokens, roles) = prefix_input(&original, &mut Continue).unwrap();
    let namespace = PrefixNamespace::new([9; 32]);
    let input = PrefixInput { namespace: &namespace, tokens: &tokens, roles: &roles, mask: PrefixMask::Causal };
    let route = PrefixRoute::strict_int8(Int8Kernel::scalar());
    let key = PrefixKey::for_prefill(original.execution_identity(), route, input,
        args.context_tokens, &mut Continue).unwrap();
    let next = sample_plan(&original, 1, args.generation_limits(limits), &mut Continue).unwrap();
    key.check(next.execution_identity(), route, input, args.context_tokens, &mut Continue).unwrap();
    let other = sample_plan(&changed, 1, args.generation_limits(limits), &mut Continue).unwrap();
    assert_eq!(key.check(other.execution_identity(), route, input, args.context_tokens, &mut Continue),
        Err(PrefixError::Mismatch));
    let mut wrong_roles = roles.clone();
    let document = wrong_roles.iter().position(|role| *role == PrefixTokenRole::Document).unwrap();
    wrong_roles[document] = PrefixTokenRole::TaskInstruction;
    assert_eq!(key.check(next.execution_identity(), route, PrefixInput { roles: &wrong_roles, ..input },
        args.context_tokens, &mut Continue), Err(PrefixError::Mismatch));
    let mut wrong_tokens = tokens.clone();
    wrong_tokens[document] = (wrong_tokens[document] + 1) % NANBEIGE_VOCAB_SIZE as u32;
    assert_eq!(key.check(next.execution_identity(), route, PrefixInput { tokens: &wrong_tokens, ..input },
        args.context_tokens, &mut Continue), Err(PrefixError::Mismatch));
    let other_namespace = PrefixNamespace::new([8; 32]);
    assert_eq!(key.check(next.execution_identity(), route,
        PrefixInput { namespace: &other_namespace, ..input }, args.context_tokens, &mut Continue),
        Err(PrefixError::Mismatch));
}

#[test]
fn all_typed_cancellations_stop_prefix_reconstruction_and_sample_compilation() {
    let (args, _, limits, _) = configured("2", &[]);
    let plan = prepared(&args, limits, Task::Generate, "Original UTF-8 上海");
    for cause in CAUSES {
        assert_eq!(prefix_input(&plan, &mut Stop(cause)).err().unwrap().cancellation(), Some(cause));
        assert_eq!(sample_plan(&plan, 1, args.generation_limits(limits), &mut Stop(cause))
            .err().unwrap().cancellation(), Some(cause));
    }
}

#[test]
fn every_hosted_and_native_prefix_cancellation_route_preserves_its_exact_cause() {
    for cause in CAUSES {
        let errors = [
            prefix_error(HostedPrefixError::Cancelled(cause)),
            prefix_error(HostedPrefixError::Int8(Int8PrefixError::Cancelled(cause))),
            prefix_error(HostedPrefixError::Int8(Int8PrefixError::Authority(PrefixError::Cancelled(cause)))),
            prefix_error(HostedPrefixError::Int8(Int8PrefixError::Storage(KvPrefixError::Cancelled(cause)))),
            prefix_error(HostedPrefixError::Int8(Int8PrefixError::Native(StrictInt8Error::Cancelled(cause)))),
            prefix_error(HostedPrefixError::Generation(Int8GenerationError::Generation(GenerationError::Cancelled(cause)))),
            prefix_error(HostedPrefixError::Hosted(crate::hosted::HostedError::Stopped {
                stop: crate::hosted::RunStop { kind: cause, runtime_reason: None, runtime_checkpoint_error: None },
                task_error: None })),
        ];
        for error in errors {
            assert_eq!(error.cancellation(), Some(cause));
            assert_eq!(error.code(), CandidateError::cancelled(cause).code());
        }
    }
}

#[test]
fn native_call_shares_and_original_deadline_cannot_renew_for_later_samples() {
    let (args, samples, limits, bounds) = configured("3", &["--max-checkpoints", "1000000"]);
    let session = Session::new(&args, limits).unwrap();
    let cancellation = CancellationToken::default();
    let control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
    let shares = samples.samples as u64 + 2;
    assert_eq!(bounds.reserved_checkpoints, bounds.checkpoint_share * shares);
    assert!(bounds.reserved_checkpoints <= args.max_checkpoints);
    for completed in 0..=samples.samples {
        let deadline_before = session.remaining().unwrap();
        let run = control.start_native().unwrap();
        assert_eq!(run.max_checkpoints, bounds.checkpoint_share);
        assert!(run.max_elapsed <= deadline_before);
        assert_eq!(control.native_calls_left.get(), samples.samples - completed);
        assert_eq!(control.local_remaining.get(), bounds.checkpoint_share - completed as u64 - 1);
    }
    assert_eq!(control.start_native().err().unwrap().cancellation(), Some(DecodeCancellationKind::PollQuota));
    assert_eq!(control.native_calls_left.get(), 0);
    assert_eq!(control.start_native().err().unwrap().cancellation(), Some(DecodeCancellationKind::PollQuota));
    assert_eq!(control.native_calls_left.get(), 0);
}

#[test]
fn local_quota_stays_exhausted_and_never_borrows_unused_native_shares() {
    let (args, samples, limits, bounds) = configured("3", &["--max-checkpoints", "20"]);
    let session = Session::new(&args, limits).unwrap();
    let cancellation = CancellationToken::default();
    let control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
    assert_eq!(bounds.checkpoint_share, 4);
    for _ in 0..bounds.checkpoint_share { control.check().unwrap(); }
    assert_eq!(control.check().err().unwrap().cancellation(), Some(DecodeCancellationKind::PollQuota));
    assert_eq!(control.local_remaining.get(), 0);
    assert_eq!(control.native_calls_left.get(), samples.samples + 1);
    assert_eq!(control.start_native().err().unwrap().cancellation(), Some(DecodeCancellationKind::PollQuota));
    assert_eq!(control.native_calls_left.get(), samples.samples + 1);
    cancellation.cancel(DecodeCancellationKind::User);
    assert_eq!(control.check().err().unwrap().cancellation(), Some(DecodeCancellationKind::PollQuota));
}

#[test]
fn earlier_terminal_stage_causes_survive_a_later_cancellation_check() {
    let (args, samples, limits, bounds) = configured("2", &[]);
    let session = Session::new(&args, limits).unwrap();
    for cause in CAUSES {
        let cancellation = CancellationToken::default();
        let control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
        cancellation.cancel(DecodeCancellationKind::Deadline);
        let error = finish_stage::<()>(Err(CandidateError::cancelled(cause)), &control).unwrap_err();
        assert_eq!(error.cancellation(), Some(cause));
        assert_eq!(control.stopped.get(), Some(DecodeCancellationKind::Deadline));
    }
}

// Generic storage probes exercise ownership without inventing a native result.
struct Probe<'a> { events: &'a RefCell<Vec<&'static str>>, name: &'static str }
impl Drop for Probe<'_> {
    fn drop(&mut self) { self.events.borrow_mut().push(self.name); }
}
impl Serialize for Probe<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str("private storage fixture")
    }
}

#[test]
fn cancelled_completed_storage_drops_the_result_before_its_reservation() {
    let (args, samples, limits, bounds) = configured("2", &[]);
    let session = Session::new(&args, limits).unwrap();
    for cause in CAUSES {
        let cancellation = CancellationToken::default();
        let control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
        let events = RefCell::new(Vec::new());
        let value = GuardedOutput::new(Probe { events: &events, name: "result" },
            Probe { events: &events, name: "guard" });
        cancellation.cancel(cause);
        let refused = finish_stage(Ok(value), &control);
        assert_eq!(refused.err().unwrap().cancellation(), Some(cause));
        assert_eq!(&*events.borrow(), &["result", "guard"]);
    }
}

#[test]
fn publication_keeps_output_owners_through_flush_and_never_hides_terminal_failure() {
    struct Writer<'a> {
        events: &'a RefCell<Vec<&'static str>>,
        cancellation: &'a CancellationToken,
        bytes: Vec<u8>, flushed: bool,
    }
    impl Write for Writer<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            assert!(self.events.borrow().is_empty());
            self.bytes.extend_from_slice(bytes); Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            assert!(self.events.borrow().is_empty());
            self.flushed = true;
            self.cancellation.cancel(DecodeCancellationKind::ParentCancelled);
            Err(io::Error::other("private output fixture"))
        }
    }
    let (args, samples, limits, bounds) = configured("2", &[]);
    let session = Session::new(&args, limits).unwrap();
    let cancellation = CancellationToken::default();
    let control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
    let events = RefCell::new(Vec::new());
    let value = GuardedOutput::new(Probe { events: &events, name: "result" },
        Probe { events: &events, name: "guard" });
    let mut writer = Writer { events: &events, cancellation: &cancellation, bytes: Vec::new(), flushed: false };
    let failure = publish_checked(&value, 128, &mut writer, &|| control.check()).unwrap_err();
    assert!(writer.flushed); assert!(!writer.bytes.is_empty());
    assert_eq!(failure.cancellation(), Some(DecodeCancellationKind::ParentCancelled));
    assert!(events.borrow().is_empty());
    drop(value);
    assert_eq!(&*events.borrow(), &["result", "guard"]);
}

struct NoIo;
impl Read for NoIo {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("refused request read private input") }
}
impl Write for NoIo {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("refused result reached output") }
    fn flush(&mut self) -> io::Result<()> { panic!("refused result reached flush") }
}

#[test]
fn staging_failure_never_publishes_a_partial_result() {
    let (args, samples, limits, bounds) = configured("2", &[]);
    let session = Session::new(&args, limits).unwrap();
    let cancellation = CancellationToken::default();
    let control = InvocationControl::new(&session, &cancellation, samples.samples, bounds);
    let events = RefCell::new(Vec::new());
    let value = GuardedOutput::new(Probe { events: &events, name: "result" },
        Probe { events: &events, name: "guard" });
    assert_eq!(publish_checked(&value, 1, &mut NoIo, &|| control.check()), Err(CandidateError::Output));
    assert!(events.borrow().is_empty());
    drop(value);
    assert_eq!(&*events.borrow(), &["result", "guard"]);
}

#[test]
fn runtime_rechecks_every_work_axis_and_output_control_quote_before_private_io() {
    for axis in 0..8 {
        let (args, samples, limits, mut bounds) = configured("2", &[]);
        match axis {
            0 => bounds.work.forward_positions -= 1,
            1 => bounds.work.projected_logits -= 1,
            2 => bounds.work.attention_pairs -= 1,
            3 => bounds.work.projections.dot_products -= 1,
            4 => bounds.work.projections.multiply_accumulates -= 1,
            5 => bounds.result_bytes -= 1,
            6 => bounds.checkpoint_share -= 1,
            _ => bounds.reserved_checkpoints -= 1,
        }
        assert_eq!(execute(Task::Generate, args, samples, limits, bounds, &mut NoIo, &mut NoIo),
            Err(CandidateError::Arguments), "axis {axis}");
    }
}

#[test]
fn prefix_preparation_quote_prices_each_simultaneous_claim_and_refuses_underpricing() {
    let (args, _, limits, _) = configured("2", &[]);
    let prepared = prepared(&args, limits, Task::Generate, "A bounded private prompt.");
    let (tokens, roles) = prefix_input(&prepared, &mut Continue).unwrap();
    let count = tokens.len();
    let request = PrefixRequest::new(prepared.execution_identity().clone(),
        PrefixNamespace::new([7; 32]), tokens.clone(), roles, PrefixMask::Causal);
    let required = Int8Prefix::requirements(count, PAGE_TOKENS).unwrap();
    let limits = Int8PrefixPreparationLimits { page_tokens: PAGE_TOKENS,
        native: Int8PrefixBudget {
            native: Int8RunBudget::exact(Int8Work::for_sequence(0, count, 0).unwrap()),
            memory: memory(required.preparation),
            prefix: KvPrefixBudget { max_payload_bytes: required.retained_kv.payload_bytes,
                max_metadata_bytes: required.retained_kv.metadata_bytes },
            max_retained_bytes: required.total_retained_bytes(),
        },
        host: PrefixHostLimits { allocator_reserve_bytes: ALLOCATOR_BYTES,
            run: RunLimits { max_elapsed: Duration::from_secs(1),
                max_checkpoints: 2, cleanup_reserve_bytes: 65_536 } },
    };
    let baseline = int8_prefix_preparation_bytes(&request, limits).unwrap();
    assert!(baseline > required.peak_bytes() + 2 * ALLOCATOR_BYTES);
    for axis in 0..4 {
        let mut increased = limits;
        let delta = match axis {
            0 => { increased.native.max_retained_bytes += 4096; 4096 },
            1 => { increased.native.memory.max_kv_bytes += 2048; 2048 },
            2 => { increased.host.allocator_reserve_bytes += 1024; 2048 },
            _ => { increased.host.run.cleanup_reserve_bytes += 512; 512 },
        };
        assert_eq!(int8_prefix_preparation_bytes(&request, increased).unwrap(), baseline + delta);
    }
    for axis in 0..5 {
        let mut short = limits;
        match axis {
            0 => short.native.max_retained_bytes -= 1,
            1 => short.native.memory.max_kv_bytes -= 1,
            2 => short.native.memory.max_rope_bytes -= 1,
            3 => short.native.prefix.max_payload_bytes -= 1,
            _ => short.native.prefix.max_metadata_bytes -= 1,
        }
        assert!(matches!(int8_prefix_preparation_bytes(&request, short), Err(HostedPrefixError::Memory)));
    }
    let mut overflow = limits;
    overflow.native.memory.max_kv_bytes = u64::MAX;
    assert!(int8_prefix_preparation_bytes(&request, overflow).is_err());
    let invalid = PrefixRequest::new(prepared.execution_identity().clone(),
        PrefixNamespace::new([7; 32]), tokens, Vec::new(), PrefixMask::Causal);
    assert!(matches!(int8_prefix_preparation_bytes(&invalid, limits), Err(HostedPrefixError::Input)));
}
