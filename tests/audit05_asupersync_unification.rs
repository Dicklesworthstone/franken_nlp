#![deny(unsafe_code)]
#![cfg(feature = "asupersync-runtime")]

//! FrankenOS Audit #5 (`GOV.03`, `AGT.13`, `AGT.19`):
//! Unifies `asupersync` onto the single UCR-19 registry identity (`0.7.0`),
//! exercises real bounded NDJSON streaming/batching under a caller-owned
//! `asupersync` deadline and cancellation context (verifying worker state
//! release), and compares production vs test-only census graphs without
//! inferring production support from test-only features.

use std::{
    io::Cursor,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use asupersync::{CancelKind, Cx, runtime::RuntimeBuilder};
use franken_nlp::{
    LeakResponsePolicy, NlpEngine, ResourceHostConfig, RuntimePreset,
    batch::{
        BatchCode, BatchDocument, BatchItemFailure, BatchLimits, BatchProcessor, BatchWork,
        run_ndjson,
    },
    hosted::{CancellationToken, HostedError, LoadLimits, RunLimits},
    native_engine::{
        artifact_bridge::ArtifactLoadBudget,
        decode::{DecodeCancellationKind, DecodeStepControl},
    },
};

struct WorkerLeaseGuard {
    active_workers: Arc<AtomicUsize>,
    released_workers: Arc<AtomicUsize>,
}

impl WorkerLeaseGuard {
    fn acquire(active: &Arc<AtomicUsize>, released: &Arc<AtomicUsize>) -> Self {
        active.fetch_add(1, Ordering::SeqCst);
        Self {
            active_workers: Arc::clone(active),
            released_workers: Arc::clone(released),
        }
    }
}

impl Drop for WorkerLeaseGuard {
    fn drop(&mut self) {
        self.active_workers.fetch_sub(1, Ordering::SeqCst);
        self.released_workers.fetch_add(1, Ordering::SeqCst);
    }
}

struct StreamingBatchWorker {
    active_workers: Arc<AtomicUsize>,
    released_workers: Arc<AtomicUsize>,
    cancel_after_item: Option<(usize, Arc<Cx>, CancelKind)>,
    executed_items: usize,
    emitted_chunks: Vec<String>,
}

struct PreparedChunk {
    id: String,
    tokens: Vec<String>,
    _guard: WorkerLeaseGuard,
}

impl BatchProcessor for StreamingBatchWorker {
    type Args = ();
    type Prepared = PreparedChunk;
    type Output = String;

    fn prepare(
        &mut self,
        document: BatchDocument<Self::Args>,
    ) -> Result<Self::Prepared, BatchItemFailure> {
        let guard = WorkerLeaseGuard::acquire(&self.active_workers, &self.released_workers);
        let tokens: Vec<String> = document
            .text
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect();
        Ok(PreparedChunk {
            id: document.id,
            tokens,
            _guard: guard,
        })
    }

    fn planned_work(&self, prepared: &Self::Prepared) -> BatchWork {
        let count = prepared.tokens.len().max(1) as u64;
        BatchWork {
            forward_positions: count,
            projected_logits: count * 16,
        }
    }

    fn execute<C: DecodeStepControl>(
        &mut self,
        prepared: Self::Prepared,
        control: &mut C,
    ) -> Result<Self::Output, BatchItemFailure> {
        // Worker lease stays live across every token step and MUST drop on
        // return (both normal completion and mid-stream cancellation).
        assert_eq!(self.active_workers.load(Ordering::SeqCst), 1);
        let mut out = String::new();
        for (idx, token) in prepared.tokens.iter().enumerate() {
            if let Some(kind) = control.checkpoint(idx) {
                return Err(BatchItemFailure::fatal(
                    franken_nlp::batch::BatchFault::cancelled(kind),
                ));
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(token);
            self.emitted_chunks.push(format!("{}:{token}", prepared.id));
            if let Some((trigger_item, ref cx, cancel_kind)) = self.cancel_after_item
                && self.executed_items == trigger_item
                && idx == 0
            {
                cx.cancel_with(cancel_kind, Some("caller cancelled mid-batch"));
            }
        }
        self.executed_items += 1;
        Ok(out)
    }
}

struct CallerCxControl {
    cx: Cx,
    deadline: Option<Instant>,
}

impl DecodeStepControl for CallerCxControl {
    fn checkpoint(&mut self, _next_token_index: usize) -> Option<DecodeCancellationKind> {
        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            self.cx
                .cancel_with(CancelKind::Deadline, Some("caller deadline expired"));
        }
        if self.cx.checkpoint().is_err() {
            return Some(match self.cx.cancel_reason().map(|r| r.kind) {
                Some(CancelKind::Deadline) => DecodeCancellationKind::Deadline,
                Some(CancelKind::Timeout) => DecodeCancellationKind::Timeout,
                Some(CancelKind::PollQuota) => DecodeCancellationKind::PollQuota,
                Some(CancelKind::User) => DecodeCancellationKind::User,
                _ => DecodeCancellationKind::FailFast,
            });
        }
        None
    }
}

#[test]
fn streaming_batch_honors_caller_deadline_and_releases_worker_state() {
    let runtime = RuntimeBuilder::current_thread()
        .build()
        .expect("build caller-owned current-thread asupersync 0.7.0 runtime");

    runtime.block_on(async {
        let caller_cx = Cx::current().expect("block_on installs caller Cx");
        let active = Arc::new(AtomicUsize::new(0));
        let released = Arc::new(AtomicUsize::new(0));

        // 1. Mid-batch cancellation on item 1 triggered via caller's Cx
        let mut worker = StreamingBatchWorker {
            active_workers: Arc::clone(&active),
            released_workers: Arc::clone(&released),
            cancel_after_item: Some((1, Arc::new(caller_cx.clone()), CancelKind::User)),
            executed_items: 0,
            emitted_chunks: Vec::new(),
        };
        let input = concat!(
            "{\"id\":\"doc-1\",\"text\":\"alpha beta\"}\n",
            "{\"id\":\"doc-2\",\"text\":\"gamma delta epsilon\"}\n",
            "{\"id\":\"doc-3\",\"text\":\"zeta eta\"}\n"
        );
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let mut control = CallerCxControl {
            cx: caller_cx.clone(),
            deadline: None,
        };
        let err = run_ndjson(
            &mut reader,
            &mut writer,
            &mut worker,
            BatchLimits::default(),
            &mut control,
        )
        .expect_err("mid-batch caller cancellation must stop batch");

        assert_eq!(err.fault.code, BatchCode::Cancelled);
        assert_eq!(err.fault.cancellation, Some(DecodeCancellationKind::User));
        assert_eq!(err.summary.succeeded, 1, "doc-1 completed before cancel");
        assert_eq!(active.load(Ordering::SeqCst), 0, "worker state must drain to 0");
        assert_eq!(
            released.load(Ordering::SeqCst),
            2,
            "both doc-1 and cancelled doc-2 worker leases must be released"
        );
        assert!(
            !worker.emitted_chunks.iter().any(|c| c.starts_with("doc-3:")),
            "doc-3 must never start after cancellation"
        );
    });

    // 2. Expired caller deadline on a fresh Cx stops streaming generation immediately
    runtime.block_on(async {
        let caller_cx = Cx::current().expect("block_on installs caller Cx");
        let active = Arc::new(AtomicUsize::new(0));
        let released = Arc::new(AtomicUsize::new(0));
        let mut worker = StreamingBatchWorker {
            active_workers: Arc::clone(&active),
            released_workers: Arc::clone(&released),
            cancel_after_item: None,
            executed_items: 0,
            emitted_chunks: Vec::new(),
        };
        let input = "{\"id\":\"deadline-doc\",\"text\":\"one two three\"}\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let mut control = CallerCxControl {
            cx: caller_cx,
            deadline: Some(Instant::now().checked_sub(Duration::from_millis(1)).unwrap()),
        };
        let err = run_ndjson(
            &mut reader,
            &mut writer,
            &mut worker,
            BatchLimits::default(),
            &mut control,
        )
        .expect_err("expired caller deadline must stop batch immediately");
        assert_eq!(err.fault.code, BatchCode::Cancelled);
        assert_eq!(err.fault.cancellation, Some(DecodeCancellationKind::Deadline));
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(released.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn hosted_engine_enforces_deadline_and_drains_all_ledgers_on_single_runtime() {
    let engine = NlpEngine::builder()
        .resource_config(ResourceHostConfig {
            runtime_preset: RuntimePreset::CurrentThread,
            runtime_workers: 1,
            max_blocking_coordinators: 1,
            scoped_cpu_children_per_coordinator: 0,
            helper_threads: 0,
            thread_ceiling: 2,
            memory_ceiling_bytes: 512 * 1024 * 1024,
            leak_response_policy: LeakResponsePolicy::PanicInLabOrCi,
        })
        .build()
        .expect("build NlpEngine on unified asupersync 0.7.0");

    let stop = CancellationToken::default();
    stop.cancel(DecodeCancellationKind::Deadline);
    let limits = LoadLimits {
        artifact: ArtifactLoadBudget::streaming_only(1024 * 1024, 64 * 1024),
        tokenizer_and_metadata_bytes: 128 * 1024 * 1024,
        allocator_reserve_bytes: 32 * 1024 * 1024,
        run: RunLimits {
            max_elapsed: Duration::from_secs(30),
            max_checkpoints: 100,
            cleanup_reserve_bytes: 65_536,
        },
    };
    let absent = std::env::temp_dir().join(format!("fnlp-audit05-absent-{}", std::process::id()));
    let err = engine
        .load_current_candidate_int8(absent, limits, stop)
        .err()
        .expect("deadline-cancelled load must stop");
    assert!(
        matches!(
            err,
            HostedError::Stopped { ref stop, .. }
                if stop.kind == DecodeCancellationKind::Deadline
        ),
        "unexpected error: {err}"
    );
    let mem = engine.resources().memory_snapshot();
    assert_eq!(mem.reserved_bytes, 0);
    assert_eq!(mem.committed_bytes, 0);
    assert_eq!(mem.outstanding_obligations, 0);
    assert_eq!(mem.recorded_leaks, 0);
    assert_eq!(
        engine.resources().outstanding_closure_snapshot().active_closures,
        0
    );
}

#[test]
fn production_graph_and_test_only_census_boundary_are_explicit_in_manifest() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let cargo_lock = std::fs::read_to_string(root.join("Cargo.lock")).expect("read Cargo.lock");

    // 1. Production feature `asupersync-runtime` is separate from test-only `asupersync-census`
    assert!(
        cargo_toml.contains("asupersync-runtime = [\"dep:asupersync\"]"),
        "production runtime feature must exist"
    );
    assert!(
        cargo_toml.contains("asupersync-census = [\"asupersync-runtime\", \"asupersync/test-internals\"]"),
        "test-only census feature must remain explicitly separated"
    );
    assert!(
        cargo_toml.contains("required-features = [\"asupersync-census\"]"),
        "census test target must stay gated on asupersync-census"
    );

    // 2. Cargo.lock contains exactly ONE asupersync package identity from crates.io (0.7.0)
    let mut asupersync_blocks = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_ver: Option<String> = None;
    let mut cur_src: Option<String> = None;
    for line in cargo_lock.lines().chain(std::iter::once("[[package]]")) {
        if line == "[[package]]" {
            if cur_name.as_deref() == Some("asupersync") {
                asupersync_blocks.push((
                    cur_ver.clone().unwrap_or_default(),
                    cur_src.clone().unwrap_or_default(),
                ));
            }
            cur_name = None;
            cur_ver = None;
            cur_src = None;
        } else if let Some(v) = line.strip_prefix("name = \"") {
            cur_name = v.strip_suffix('"').map(ToOwned::to_owned);
        } else if let Some(v) = line.strip_prefix("version = \"") {
            cur_ver = v.strip_suffix('"').map(ToOwned::to_owned);
        } else if let Some(v) = line.strip_prefix("source = \"") {
            cur_src = v.strip_suffix('"').map(ToOwned::to_owned);
        }
    }
    assert_eq!(
        asupersync_blocks.len(),
        1,
        "Cargo.lock must contain exactly one asupersync package, found: {asupersync_blocks:?}"
    );
    assert_eq!(asupersync_blocks[0].0, "0.7.0");
    assert!(
        asupersync_blocks[0].1.starts_with("registry+"),
        "canonical asupersync identity must resolve from crates.io registry, found: {:?}",
        asupersync_blocks[0]
    );
}
