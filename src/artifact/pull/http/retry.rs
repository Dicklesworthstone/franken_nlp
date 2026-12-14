//! Bounded transient retries for authenticated artifact-part acquisition.
//!
//! Classification uses the selected asupersync revision's typed errors, never
//! error text. One allowance belongs to the entire part; good windows, mirror
//! changes and a repaired resume prefix cannot replenish it. The coordinator
//! rolls back and syncs the failed window before consulting this policy.

use std::{io::ErrorKind, time::Duration};
use asupersync::{CancelKind, http::{ClientError, h1::HttpError}};
use super::{NetworkPullError, PullCheckpoints, CANCELLATION_CHECK_INTERVAL,
    checkpoint, unique_header};

pub(super) const MAX_TRANSIENT_RETRIES: u32 = 16;
const MAX_RETRY_AFTER_SECONDS: u64 = 60;

pub(super) struct PartRetries {
    limit: u32,
    used: u32,
}

impl PartRetries {
    pub(super) fn new(limit: u32) -> Self { Self { limit, used: 0 } }

    /// Reserve one additional attempt after a typed transient failure. This
    /// reservation grants neither more transfer bytes nor a new parent deadline.
    pub(super) fn next_delay(&mut self, error: &NetworkPullError) -> Option<Duration> {
        if self.used >= self.limit { return None; }
        let server_delay = match error {
            NetworkPullError::RequestTimeout { .. } => Duration::ZERO,
            NetworkPullError::Transport { kind, .. } if transient_io(*kind) => Duration::ZERO,
            NetworkPullError::HttpStatus { status, retry_after: Some(delay), .. }
                if matches!(*status, 408 | 429 | 500 | 502 | 503 | 504)
                    && *delay <= Duration::from_secs(MAX_RETRY_AFTER_SECONDS) => *delay,
            _ => return None,
        };
        // No randomness or hidden transport retry. Exponential backoff is
        // bounded at eight seconds unless a usable Retry-After asks for more.
        let delay = Duration::from_secs(1_u64 << self.used.min(3)).max(server_delay);
        self.used += 1;
        Some(delay)
    }
}

fn transient_io(kind: ErrorKind) -> bool {
    matches!(kind, ErrorKind::ConnectionRefused | ErrorKind::ConnectionReset
        | ErrorKind::ConnectionAborted | ErrorKind::NotConnected | ErrorKind::TimedOut
        | ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::UnexpectedEof)
}

/// These variants are read from asupersync 362dc5b174427f66cfa76ab2bdd68cce1a95c6cc.
/// A protocol, certificate, proxy or unknown failure cannot masquerade as a
/// transient connection loss merely because its diagnostic contains a keyword.
pub(super) fn client_error(part: usize, mirror: usize, error: ClientError) -> NetworkPullError {
    match error {
        ClientError::DnsError(error) | ClientError::ConnectError(error) | ClientError::Io(error) =>
            NetworkPullError::Transport { part, mirror, kind: error.kind() },
        ClientError::HttpError(error) => http_head_error(part, mirror, error),
        ClientError::DeadlineExceeded => NetworkPullError::RequestTimeout { part, mirror },
        ClientError::Cancelled => NetworkPullError::Cancelled { cause: None, part: Some(part) },
        _ => NetworkPullError::Body { part, mirror,
            detail: "transport configuration, TLS or proxy negotiation refused".to_owned() },
    }
}

/// Only called after the exact response head was admitted. At the selected
/// pin, ClientIncomingBody reports premature EOF in a Content-Length body as
/// BadContentLength (h1/client.rs:1192-1194). In this phase it is a truncated
/// transfer, while that same error from header parsing remains a refusal.
pub(super) fn http_body_error(part: usize, mirror: usize, error: HttpError) -> NetworkPullError {
    if matches!(error, HttpError::BadContentLength) {
        return NetworkPullError::Transport { part, mirror, kind: ErrorKind::UnexpectedEof };
    }
    http_head_error(part, mirror, error)
}

fn http_head_error(part: usize, mirror: usize, error: HttpError) -> NetworkPullError {
    match error {
        HttpError::Io(error) => NetworkPullError::Transport { part, mirror, kind: error.kind() },
        HttpError::BodyCancelled => NetworkPullError::Cancelled { cause: None, part: Some(part) },
        _ => NetworkPullError::Response { part, mirror, detail: "transport rejected HTTP response framing" },
    }
}

pub(super) fn http_status_error(part: usize, mirror: usize, status: u16,
    headers: &[(String, String)]) -> NetworkPullError
{
    // Without a wall-clock/date authority, an HTTP-date Retry-After cannot be
    // safely shortened to the local backoff. Ambiguous, malformed or excessive
    // values therefore allow fallback to another mirror, never a local repeat.
    let retry_after = match unique_header(headers, "retry-after") {
        Ok(None) => Some(Duration::ZERO),
        Ok(Some(value)) if !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()) =>
            value.parse::<u64>().ok().filter(|seconds| *seconds <= MAX_RETRY_AFTER_SECONDS)
                .map(Duration::from_secs),
        _ => None,
    };
    NetworkPullError::HttpStatus { part, mirror, status, retry_after }
}

/// Wait on the existing runtime while polling the original caller control.
/// The target is fixed once; timer wakes never extend it, and an earlier parent
/// deadline remains terminal. No response or staging borrow is held here.
pub(super) async fn wait_for_retry(cx: &PullCheckpoints<'_>, part: usize,
    delay: Duration) -> Result<(), NetworkPullError>
{
    checkpoint(cx, Some(part))?;
    let parent = cx.runtime.budget().deadline;
    let target = cx.runtime.budget_for_timeout(delay).deadline
        .ok_or(NetworkPullError::InvalidOptions("retry delay requires a finite deadline"))?;
    loop {
        checkpoint(cx, Some(part))?;
        let now = cx.runtime.now();
        if parent.is_some_and(|deadline| now >= deadline) {
            return Err(NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(part) });
        }
        if now >= target { return Ok(()); }
        let interval = Duration::from_nanos(target.duration_since(now)).min(CANCELLATION_CHECK_INTERVAL);
        asupersync::time::sleep(now, interval).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{future::Future, sync::Arc, task::{Context, Poll, Waker}};
    use asupersync::cx::Cx;
    use crate::native_engine::decode::{DecodeCancellationKind, DecodeStepControl};
    use super::super::{runtime_cancellation_kind, tests::NeverStopped};

    fn transport(kind: ErrorKind) -> NetworkPullError {
        client_error(2, 3, ClientError::Io(std::io::Error::from(kind)))
    }

    #[test]
    fn only_typed_transient_failures_consume_the_part_allowance() {
        let mut retries = PartRetries::new(16);
        for kind in [ErrorKind::PermissionDenied, ErrorKind::InvalidData, ErrorKind::InvalidInput,
            ErrorKind::NotFound, ErrorKind::AlreadyExists, ErrorKind::Other]
        {
            assert_eq!(retries.next_delay(&transport(kind)), None);
        }
        let failures = [
            client_error(2, 3, ClientError::TlsError("connection reset; retry".to_owned())),
            client_error(2, 3, ClientError::InvalidUrl("timeout".to_owned())),
            client_error(2, 3, ClientError::HttpError(HttpError::BadContentLength)),
            http_body_error(2, 3, HttpError::BodyTooLarge),
            http_body_error(2, 3, HttpError::AmbiguousBodyLength),
            http_body_error(2, 3, HttpError::BodyCancelled),
            NetworkPullError::Body { part: 2, mirror: 3, detail: "connection reset".to_owned() },
            NetworkPullError::Digest { part: 2, expected: "aa".to_owned(), observed: "bb".to_owned() },
            NetworkPullError::Staging { part: 2, operation: "write", detail: "connection reset".to_owned() },
            NetworkPullError::Redirect { part: 2, mirror: 3, detail: "invalid target" },
            NetworkPullError::InvalidOptions("invalid limit"),
            NetworkPullError::DownloadBudgetExceeded { limit: 7, downloaded_bytes: 7,
                retained_bytes: 2, total_bytes: 12, part: 2 },
        ];
        for error in failures { assert_eq!(retries.next_delay(&error), None); }
        assert_eq!(retries.used, 0);
        for kind in [ErrorKind::ConnectionRefused, ErrorKind::ConnectionReset,
            ErrorKind::ConnectionAborted, ErrorKind::NotConnected, ErrorKind::TimedOut,
            ErrorKind::Interrupted, ErrorKind::WouldBlock, ErrorKind::UnexpectedEof]
        {
            assert!(retries.next_delay(&transport(kind)).is_some());
        }
        assert!(retries.next_delay(&client_error(2, 3, ClientError::DeadlineExceeded)).is_some());
        assert!(matches!(http_body_error(2, 3, HttpError::Io(std::io::Error::from(ErrorKind::ConnectionReset))),
            NetworkPullError::Transport { part: 2, mirror: 3, kind: ErrorKind::ConnectionReset }));
        assert!(matches!(client_error(2, 3, ClientError::Cancelled),
            NetworkPullError::Cancelled { cause: None, part: Some(2) }));
        assert!(matches!(http_body_error(2, 3, HttpError::BadContentLength),
            NetworkPullError::Transport { part: 2, mirror: 3, kind: ErrorKind::UnexpectedEof }));
    }

    #[test]
    fn status_and_retry_after_must_both_authorize_an_additional_attempt() {
        for status in [408, 429, 500, 502, 503, 504] {
            let mut retries = PartRetries::new(2);
            let error = http_status_error(0, 0, status, &[]);
            assert_eq!(retries.next_delay(&error), Some(Duration::from_secs(1)));
            let headers = [("Retry-After".to_owned(), "05".to_owned())];
            let error = http_status_error(0, 0, status, &headers);
            assert_eq!(retries.next_delay(&error), Some(Duration::from_secs(5)));
            assert_eq!(retries.next_delay(&error), None);
        }
        for status in [200, 206, 301, 400, 401, 403, 404, 416, 501, 505] {
            assert_eq!(PartRetries::new(2).next_delay(&http_status_error(0, 0, status, &[])), None);
        }
        for value in ["", "-1", "+1", "1.0", "61", "18446744073709551616",
            "Wed, 21 Oct 2015 07:28:00 GMT"]
        {
            let error = http_status_error(0, 0, 503, &[("Retry-After".to_owned(), value.to_owned())]);
            assert_eq!(PartRetries::new(2).next_delay(&error), None);
        }
        let duplicate = [("Retry-After".to_owned(), "1".to_owned()),
            ("retry-after".to_owned(), "2".to_owned())];
        assert_eq!(PartRetries::new(2).next_delay(&http_status_error(0, 0, 503, &duplicate)), None);
        let exact = [("Retry-After".to_owned(), "60".to_owned())];
        assert_eq!(PartRetries::new(2).next_delay(&http_status_error(0, 0, 503, &exact)),
            Some(Duration::from_secs(60)));
    }

    #[test]
    fn successful_windows_and_mirror_changes_cannot_replenish_retry_budget() {
        let mut retries = PartRetries::new(2);
        let first = transport(ErrorKind::ConnectionReset);
        assert_eq!(retries.next_delay(&first), Some(Duration::from_secs(1)));
        // A successful window has no reset hook. A failure on another mirror
        // spends the same finite part budget, even in a fresh-prefix pass.
        let second = NetworkPullError::RequestTimeout { part: 2, mirror: 4 };
        assert_eq!(retries.next_delay(&second), Some(Duration::from_secs(2)));
        assert_eq!(retries.next_delay(&first), None);
        assert_eq!(PartRetries::new(0).next_delay(&first), None);
        let mut maximum = PartRetries::new(MAX_TRANSIENT_RETRIES);
        for _ in 0..MAX_TRANSIENT_RETRIES {
            assert!(maximum.next_delay(&first).unwrap() <= Duration::from_secs(8));
        }
        assert_eq!(maximum.next_delay(&first), None);
        let mut options = super::super::NetworkPartsOptions::default();
        assert_eq!(options.max_transient_retries, 2);
        for value in [0, MAX_TRANSIENT_RETRIES] {
            options.max_transient_retries = value;
            assert!(super::super::validate_options(options).is_ok());
        }
        options.max_transient_retries = MAX_TRANSIENT_RETRIES + 1;
        assert!(matches!(super::super::validate_options(options),
            Err(NetworkPullError::InvalidOptions(_))));
    }

    fn retry_runtime() -> (asupersync::runtime::Runtime, Arc<asupersync::time::VirtualClock>) {
        let clock = Arc::new(asupersync::time::VirtualClock::starting_at(asupersync::types::Time::from_secs(17)));
        let timer = asupersync::time::TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
        (asupersync::runtime::RuntimeBuilder::current_thread().with_timer_driver(timer).build().unwrap(), clock)
    }

    #[test]
    fn backoff_target_is_fixed_and_waiting_preserves_every_cancellation_cause() {
        let (runtime, clock) = retry_runtime();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = NeverStopped;
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let mut task = Context::from_waker(Waker::noop());
            let mut wait = std::pin::pin!(wait_for_retry(&checks, 2, Duration::from_secs(5)));
            assert!(wait.as_mut().poll(&mut task).is_pending());
            clock.advance(5_000_000_000);
            assert!(matches!(wait.as_mut().poll(&mut task), Poll::Ready(Ok(()))));
        });
        struct Control(crate::hosted::CancellationToken);
        impl DecodeStepControl for Control {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { self.0.cause() }
        }
        for cause in [DecodeCancellationKind::User, DecodeCancellationKind::Timeout,
            DecodeCancellationKind::Deadline, DecodeCancellationKind::PollQuota,
            DecodeCancellationKind::CostBudget, DecodeCancellationKind::FailFast,
            DecodeCancellationKind::RaceLost, DecodeCancellationKind::ParentCancelled,
            DecodeCancellationKind::ResourceUnavailable, DecodeCancellationKind::Shutdown,
            DecodeCancellationKind::LinkedExit]
        {
            let (runtime, clock) = retry_runtime();
            runtime.block_on(async {
                let cx = Cx::current().unwrap();
                let token = crate::hosted::CancellationToken::default();
                let mut caller = Control(token.clone());
                let checks = PullCheckpoints::new(&cx, &mut caller);
                let mut task = Context::from_waker(Waker::noop());
                let mut wait = std::pin::pin!(wait_for_retry(&checks, 2, Duration::from_secs(60)));
                assert!(wait.as_mut().poll(&mut task).is_pending());
                token.cancel(cause);
                clock.advance(100_000_000);
                assert!(matches!(wait.as_mut().poll(&mut task), Poll::Ready(Err(
                    NetworkPullError::Cancelled { cause: Some(actual), part: Some(2) }
                )) if actual == runtime_cancellation_kind(cause)));
            });
        }
    }

    #[test]
    fn invocation_deadline_cannot_be_extended_by_a_long_retry_after() {
        struct Deadline<'a>(&'a Cx);
        impl DecodeStepControl for Deadline<'_> {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
                (self.0.now() >= asupersync::types::Time::from_secs(18))
                    .then_some(DecodeCancellationKind::Deadline)
            }
        }
        let (runtime, clock) = retry_runtime();
        runtime.block_on(async {
            let cx = Cx::current().unwrap();
            let mut caller = Deadline(&cx);
            let checks = PullCheckpoints::new(&cx, &mut caller);
            let mut task = Context::from_waker(Waker::noop());
            let mut wait = std::pin::pin!(wait_for_retry(&checks, 1, Duration::from_secs(60)));
            assert!(wait.as_mut().poll(&mut task).is_pending());
            clock.advance(1_000_000_000);
            assert!(matches!(wait.as_mut().poll(&mut task), Poll::Ready(Err(
                NetworkPullError::Cancelled { cause: Some(CancelKind::Deadline), part: Some(1) }
            ))));
        });
    }
}
