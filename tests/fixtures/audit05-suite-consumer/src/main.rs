#![forbid(unsafe_code)]

use std::io::Cursor;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use asupersync::{CancelKind, Cx, runtime::RuntimeBuilder};
use franken_nlp::{
    batch::{
        BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchLimits, BatchProcessor,
        BatchWork, run_ndjson,
    },
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
};
use fsqlite::Connection;

struct PreparedLease {
    text: String,
    active: Arc<AtomicUsize>,
}

impl Drop for PreparedLease {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

struct SuiteBatchProcessor {
    active: Arc<AtomicUsize>,
    seen: usize,
    cx: Cx,
}

impl BatchProcessor for SuiteBatchProcessor {
    type Args = ();
    type Prepared = PreparedLease;
    type Output = String;

    fn prepare(
        &mut self,
        doc: BatchDocument<Self::Args>,
    ) -> Result<Self::Prepared, BatchItemFailure> {
        self.seen += 1;
        if self.seen == 2 {
            self.cx
                .cancel_with(CancelKind::Deadline, Some("suite deadline before item 2"));
        }
        self.active.fetch_add(1, Ordering::SeqCst);
        Ok(PreparedLease {
            text: doc.text,
            active: Arc::clone(&self.active),
        })
    }

    fn planned_work(&self, _prepared: &Self::Prepared) -> BatchWork {
        BatchWork {
            forward_positions: 1,
            projected_logits: 1,
        }
    }

    fn execute<C: DecodeStepControl>(
        &mut self,
        prepared: Self::Prepared,
        control: &mut C,
    ) -> Result<Self::Output, BatchItemFailure> {
        if let Some(kind) = control.checkpoint(0) {
            Err(BatchItemFailure::fatal(BatchFault::cancelled(kind)))
        } else {
            Ok(prepared.text.clone())
        }
    }
}

struct CxControl(Cx);

impl DecodeStepControl for CxControl {
    fn checkpoint(&mut self, _next_token_index: usize) -> Option<DecodeCancellationKind> {
        if self.0.checkpoint().is_err() {
            Some(DecodeCancellationKind::Deadline)
        } else {
            None
        }
    }
}

fn main() {
    // Caller owns ONE asupersync 0.7.0 runtime and drives BOTH fsqlite 0.6.0
    // and franken_nlp batch execution without constructing a parallel executor.
    let runtime = RuntimeBuilder::current_thread()
        .build()
        .expect("build single caller-owned asupersync 0.7.0 runtime");

    runtime.block_on(async {
        let cx = Cx::current().expect("caller Cx installed");

        // 1. Exercise fsqlite 0.6.0 inside the SAME caller-owned runtime
        let conn = Connection::open(":memory:").await.expect("open fsqlite memory db");
        conn.execute("CREATE TABLE audit_runs (id INTEGER PRIMARY KEY, status TEXT)")
            .await
            .expect("create table");
        conn.execute("INSERT INTO audit_runs VALUES (1, 'unified-0.7.0')")
            .await
            .expect("insert row");
        let rows = conn
            .query("SELECT status FROM audit_runs WHERE id = 1")
            .await
            .expect("query row");
        assert_eq!(rows.len(), 1);

        // 2. Exercise franken_nlp batching with the SAME caller Cx & deadline cancellation
        let active = Arc::new(AtomicUsize::new(0));
        let mut proc = SuiteBatchProcessor {
            active: Arc::clone(&active),
            seen: 0,
            cx: cx.clone(),
        };
        let input = "{\"id\":\"a\",\"text\":\"first\"}\n{\"id\":\"b\",\"text\":\"second\"}\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let mut control = CxControl(cx);
        let err = run_ndjson(
            &mut reader,
            &mut writer,
            &mut proc,
            BatchLimits::default(),
            &mut control,
        )
        .expect_err("second item must observe caller Cx deadline cancellation");
        assert_eq!(err.fault.code, BatchCode::Cancelled);
        assert_eq!(err.fault.cancellation, Some(DecodeCancellationKind::Deadline));
        assert_eq!(err.summary.succeeded, 1);
        assert_eq!(active.load(Ordering::SeqCst), 0, "worker state released cleanly");
    });

    println!("AUDIT05_SUITE_CONSUMER_PASS");
}
