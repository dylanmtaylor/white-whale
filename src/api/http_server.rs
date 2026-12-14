//! The HTTP/1.1 connection layer under the router (code review 2026-12-13,
//! M4): a header deadline, an idle-connection deadline and a cap on open
//! connections, none of which can cut a request the server is working on.
//!
//! Rules (API.md "Limits"):
//! - **Header timeout** (`WW_HTTP_HEADER_TIMEOUT_S`, 30 s): a new connection
//!   must deliver its first request's headers within it, counted from the
//!   accept; a kept-alive connection, from the first byte of its next request.
//! - **Idle timeout** (`WW_HTTP_IDLE_TIMEOUT_S`, 600 s): a kept-alive
//!   connection with no request in flight is closed after it; a request body
//!   that stops arriving for that long closes its connection too.
//! - **In flight, no deadline:** from a request's complete headers until its
//!   response was written (or the client left), neither timeout applies. A
//!   prompt can prefill for minutes before the first byte, a stream can run for
//!   hours; the stream's own slow-reader limit still applies.
//! - **Connection cap** (`WW_HTTP_MAX_CONNECTIONS`, 1024): further
//!   connections wait in the kernel's accept queue until one closes. While
//!   every slot is taken, a kept-alive connection with no request in flight
//!   is shut down gracefully at its next deadline check (within a second), so
//!   idle clients cannot make monitoring or inference clients wait for the
//!   idle timeout.
//! - **Write timeout** (`WW_HTTP_WRITE_TIMEOUT_S`, 60 s; code review API pass 2, N1): a response
//!   write that makes no progress for that long closes the connection, in flight or not: the
//!   client stopped reading (a suspended process, a dead path) and the socket stays full. It is
//!   the connection-level backstop of the per-event stream limit (`WRITE_TIMEOUT` in `api.rs`,
//!   3 s), which cancels the generation but cannot free the connection.
//! - **Stop:** `shutdown` starts a graceful stop (no new connections; idle ones close, open
//!   requests finish); `force` then closes every remaining connection (the drain deadline,
//!   `WW_SHUTDOWN_DRAIN_S`, in `api::serve`).
//!
//! `0` turns a timeout off. axum 0.8's `serve` sets no hyper timer, so hyper's
//! own 30 s header timeout never applied (review M4); this layer replaces it.
use anyhow::{bail, Result};
use axum::Router;
use hyper::body::{Body as HttpBody, Frame, Incoming, SizeHint};
use hyper_util::{rt::TokioIo, service::TowerToHyperService};
use std::{
    convert::Infallible,
    future::Future,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{watch, OwnedSemaphorePermit, Semaphore},
};

pub(super) const HEADER_TIMEOUT_S: u64 = 30;
pub(super) const IDLE_TIMEOUT_S: u64 = 600;
pub(super) const MAX_CONNECTIONS: usize = 1024;
pub(super) const WRITE_TIMEOUT_S: u64 = 60;
const MAX_TIMEOUT_S: u64 = 86_400;
const MAX_CONNECTIONS_LIMIT: usize = 65_536;

/// The connection limits in effect (`None`: that timeout is off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HttpLimits {
    pub header_timeout: Option<Duration>,
    pub idle_timeout: Option<Duration>,
    pub max_connections: usize,
    /// A response write pending this long closes the connection (review pass 2, N1).
    pub write_timeout: Option<Duration>,
}

impl Default for HttpLimits {
    fn default() -> Self {
        Self {
            header_timeout: Some(Duration::from_secs(HEADER_TIMEOUT_S)),
            idle_timeout: Some(Duration::from_secs(IDLE_TIMEOUT_S)),
            max_connections: MAX_CONNECTIONS,
            write_timeout: Some(Duration::from_secs(WRITE_TIMEOUT_S)),
        }
    }
}

fn seconds(name: &str, value: Option<&str>, default: u64) -> Result<Option<Duration>> {
    let n = match value.map(str::trim) {
        None | Some("") => default,
        Some(v) => match v.parse::<u64>() {
            Ok(n) if n <= MAX_TIMEOUT_S => n,
            _ => bail!("{name} must be an integer number of seconds in 0..={MAX_TIMEOUT_S} (0 = off), got {v:?}"),
        },
    };
    Ok((n > 0).then(|| Duration::from_secs(n)))
}

impl HttpLimits {
    /// `WW_HTTP_HEADER_TIMEOUT_S`, `WW_HTTP_IDLE_TIMEOUT_S`,
    /// `WW_HTTP_MAX_CONNECTIONS`, `WW_HTTP_WRITE_TIMEOUT_S`; an invalid value fails the boot.
    pub(super) fn parse(header: Option<&str>, idle: Option<&str>, max: Option<&str>, write: Option<&str>) -> Result<Self> {
        let max_connections = match max.map(str::trim) {
            None | Some("") => MAX_CONNECTIONS,
            Some(v) => match v.parse::<usize>() {
                Ok(n) if (1..=MAX_CONNECTIONS_LIMIT).contains(&n) => n,
                _ => bail!("WW_HTTP_MAX_CONNECTIONS must be an integer in 1..={MAX_CONNECTIONS_LIMIT}, got {v:?}"),
            },
        };
        Ok(Self {
            header_timeout: seconds("WW_HTTP_HEADER_TIMEOUT_S", header, HEADER_TIMEOUT_S)?,
            idle_timeout: seconds("WW_HTTP_IDLE_TIMEOUT_S", idle, IDLE_TIMEOUT_S)?,
            max_connections,
            write_timeout: seconds("WW_HTTP_WRITE_TIMEOUT_S", write, WRITE_TIMEOUT_S)?,
        })
    }
    pub(super) fn configured() -> Result<Self> {
        Self::from_lookup(&|name| crate::env::var(name).ok())
    }
    /// [`Self::parse`] over a lookup (the process environment, or the boot check's variables).
    pub(super) fn from_lookup(var: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        Self::parse(
            var("WW_HTTP_HEADER_TIMEOUT_S").as_deref(),
            var("WW_HTTP_IDLE_TIMEOUT_S").as_deref(),
            var("WW_HTTP_MAX_CONNECTIONS").as_deref(),
            var("WW_HTTP_WRITE_TIMEOUT_S").as_deref(),
        )
    }
    /// The boot log line.
    pub(super) fn describe(&self) -> String {
        let s = |d: Option<Duration>| d.map_or("off".to_string(), |d| format!("{} s", d.as_secs()));
        format!(
            "http: header timeout {}, idle timeout {}, write timeout {}, max connections {} (no header or idle \
             timeout while a request is in flight)",
            s(self.header_timeout),
            s(self.idle_timeout),
            s(self.write_timeout),
            self.max_connections
        )
    }
    /// How often a connection checks its deadlines.
    fn tick(&self) -> Duration {
        [self.header_timeout, self.idle_timeout, self.write_timeout]
            .into_iter()
            .flatten()
            .map(|d| d / 4)
            .min()
            .unwrap_or(Duration::from_secs(1))
            .clamp(Duration::from_millis(10), Duration::from_secs(1))
    }
}

/// `/metrics` `http` (C = since boot, G = now).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(super) struct Stats {
    /// G: open connections; `max_connections`: the cap.
    pub connections_open: u64,
    pub max_connections: u64,
    /// C: connections accepted; closed by each deadline.
    pub connections_accepted: u64,
    pub closed_header_timeout: u64,
    pub closed_idle_timeout: u64,
    pub closed_body_stalled: u64,
    /// C: idle kept-alive connections shut down because every slot was taken.
    pub closed_idle_at_cap: u64,
    /// C: connections closed because a response write made no progress for
    /// `WW_HTTP_WRITE_TIMEOUT_S` (the client stopped reading).
    pub closed_write_stalled: u64,
    /// C: connections still open when a stop's drain deadline passed (`WW_SHUTDOWN_DRAIN_S`).
    pub closed_at_shutdown: u64,
}

static OPEN: AtomicU64 = AtomicU64::new(0);
static CAP: AtomicU64 = AtomicU64::new(0);
static ACCEPTED: AtomicU64 = AtomicU64::new(0);
static CLOSED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn stats() -> Stats {
    Stats {
        connections_open: OPEN.load(Relaxed),
        max_connections: CAP.load(Relaxed),
        connections_accepted: ACCEPTED.load(Relaxed),
        closed_header_timeout: CLOSED[Close::Header as usize].load(Relaxed),
        closed_idle_timeout: CLOSED[Close::Idle as usize].load(Relaxed),
        closed_body_stalled: CLOSED[Close::BodyStalled as usize].load(Relaxed),
        closed_idle_at_cap: CLOSED[Close::IdleAtCap as usize].load(Relaxed),
        closed_write_stalled: CLOSED[Close::WriteStalled as usize].load(Relaxed),
        closed_at_shutdown: CLOSED[Close::Shutdown as usize].load(Relaxed),
    }
}

/// Why a connection was closed by a deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Close {
    Header = 0,
    Idle = 1,
    BodyStalled = 2,
    /// Not a deadline: idle while every connection slot is taken (graceful).
    IdleAtCap = 3,
    /// A response write pending longer than the write timeout.
    WriteStalled = 4,
    /// Not a deadline: still open when the stop's drain deadline passed.
    Shutdown = 5,
}

const NONE: u64 = u64::MAX;

/// One connection's activity, in ms since its accept.
struct Conn {
    epoch: Instant,
    /// The last byte read.
    last_read: AtomicU64,
    /// The first byte of a request whose headers are not complete (`NONE`).
    head_since: AtomicU64,
    /// When the connection last became idle (the accept, or a response done).
    idle_since: AtomicU64,
    /// Requests between complete headers and response written or dropped.
    in_flight: AtomicUsize,
    /// Request bodies still arriving.
    bodies_open: AtomicUsize,
    /// Requests finished on this connection.
    served: AtomicU64,
    /// Since when the socket has refused a write (`NONE`: the last write progressed).
    write_pending_since: AtomicU64,
}

impl Conn {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            last_read: AtomicU64::new(0),
            head_since: AtomicU64::new(NONE),
            idle_since: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            bodies_open: AtomicUsize::new(0),
            served: AtomicU64::new(0),
            write_pending_since: AtomicU64::new(NONE),
        }
    }
    fn now(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }
    fn read(&self, n: usize) {
        if n == 0 {
            return;
        }
        let now = self.now();
        self.last_read.store(now, Relaxed);
        if self.in_flight.load(Relaxed) == 0 {
            let _ = self.head_since.compare_exchange(NONE, now, Relaxed, Relaxed);
        }
    }
    /// Records a write attempt: `Pending` starts the stall clock (once), progress or an error stops it.
    fn wrote<T>(&self, polled: &Poll<io::Result<T>>) {
        match polled {
            Poll::Pending => {
                let _ = self.write_pending_since.compare_exchange(NONE, self.now(), Relaxed, Relaxed);
            }
            Poll::Ready(_) => self.write_pending_since.store(NONE, Relaxed),
        }
    }
    /// The deadline this connection passed at `now`, if any; `full`: every
    /// connection slot is taken, so a kept-alive connection with nothing in
    /// flight yields its slot now.
    fn expired(&self, limits: &HttpLimits, now: u64, full: bool) -> Option<Close> {
        let past = |since: u64, limit: Option<Duration>| {
            limit.is_some_and(|d| now.saturating_sub(since) > d.as_millis() as u64)
        };
        // A response the client stopped reading (review pass 2, N1), in flight or not.
        let pending = self.write_pending_since.load(Relaxed);
        if pending != NONE && past(pending, limits.write_timeout) {
            return Some(Close::WriteStalled);
        }
        if self.in_flight.load(Relaxed) > 0 {
            // The server owns the request: only a body that stopped arriving counts.
            let stalled = self.bodies_open.load(Relaxed) > 0 && past(self.last_read.load(Relaxed), limits.idle_timeout);
            return stalled.then_some(Close::BodyStalled);
        }
        let head = self.head_since.load(Relaxed);
        if head != NONE {
            if past(head, limits.header_timeout) {
                return Some(Close::Header);
            }
            return past(self.last_read.load(Relaxed), limits.idle_timeout).then_some(Close::Idle);
        }
        if self.served.load(Relaxed) == 0 && limits.header_timeout.is_some() {
            // A new connection owes its first request's headers from the accept.
            return past(0, limits.header_timeout).then_some(Close::Header);
        }
        if full && self.served.load(Relaxed) > 0 {
            return Some(Close::IdleAtCap);
        }
        past(self.idle_since.load(Relaxed), limits.idle_timeout).then_some(Close::Idle)
    }
}

/// The socket, recording reads and write stalls on its connection.
struct TrackedIo {
    io: TcpStream,
    conn: Arc<Conn>,
}

impl AsyncRead for TrackedIo {
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let before = buf.filled().len();
        let polled = Pin::new(&mut this.io).poll_read(cx, buf);
        if let Poll::Ready(Ok(())) = polled {
            this.conn.read(buf.filled().len() - before);
        }
        polled
    }
}

impl AsyncWrite for TrackedIo {
    fn poll_write(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.io).poll_write(cx, buf);
        this.conn.wrote(&polled);
        polled
    }
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_flush(cx)
    }
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_shutdown(cx)
    }
    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.io).poll_write_vectored(cx, bufs);
        this.conn.wrote(&polled);
        polled
    }
    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }
}

/// One open connection in `/metrics` `http.connections_open`, until dropped
/// (also when the connection task unwinds from a panicking handler).
/// `active` counts this server's open connections (the cap check).
struct Open(Arc<AtomicUsize>);
impl Open {
    fn begin(active: &Arc<AtomicUsize>) -> Self {
        OPEN.fetch_add(1, Relaxed);
        active.fetch_add(1, Relaxed);
        Self(active.clone())
    }
}
impl Drop for Open {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
        OPEN.fetch_sub(1, Relaxed);
    }
}

/// A request in flight on its connection, until dropped (with the response body).
struct InFlight(Arc<Conn>);
impl InFlight {
    fn begin(conn: &Arc<Conn>) -> Self {
        conn.in_flight.fetch_add(1, Relaxed);
        conn.head_since.store(NONE, Relaxed);
        Self(conn.clone())
    }
}
impl Drop for InFlight {
    fn drop(&mut self) {
        let c = &self.0;
        c.idle_since.store(c.now(), Relaxed);
        c.head_since.store(NONE, Relaxed);
        c.served.fetch_add(1, Relaxed);
        c.in_flight.fetch_sub(1, Relaxed);
    }
}

/// A request body still arriving, until it ended or was dropped.
struct BodyOpen(Arc<Conn>);
impl BodyOpen {
    fn begin(conn: &Arc<Conn>) -> Self {
        conn.bodies_open.fetch_add(1, Relaxed);
        Self(conn.clone())
    }
}
impl Drop for BodyOpen {
    fn drop(&mut self) {
        self.0.bodies_open.fetch_sub(1, Relaxed);
    }
}

/// A body carrying a guard: released at the end of the stream when
/// `release_at_end` (request bodies), else when the body is dropped.
struct Tracked<B, G> {
    inner: B,
    guard: Option<G>,
    release_at_end: bool,
}

impl<B: HttpBody + Unpin, G: Unpin> HttpBody for Tracked<B, G> {
    type Data = B::Data;
    type Error = B::Error;
    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<B::Data>, B::Error>>> {
        let polled = Pin::new(&mut self.inner).poll_frame(cx);
        if self.release_at_end && matches!(polled, Poll::Ready(None | Some(Err(_)))) || self.release_at_end && self.inner.is_end_stream() {
            self.guard = None;
        }
        polled
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// What the open connections are asked to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    Serving,
    /// Finish the request in flight, then close (graceful).
    Drain,
    /// Close now (the drain deadline passed).
    Close,
}

/// Serves `router` on `listener` until `shutdown` resolves, then lets the open
/// connections finish (as axum's graceful shutdown does) until `force`
/// resolves, which closes the remaining ones at once.
pub(super) async fn serve(
    listener: TcpListener,
    router: Router,
    limits: HttpLimits,
    shutdown: impl Future<Output = ()>,
    force: impl Future<Output = ()>,
) -> io::Result<()> {
    CAP.store(limits.max_connections as u64, Relaxed);
    let slots = Arc::new(Semaphore::new(limits.max_connections));
    let (stop, stopping) = watch::channel(Stop::Serving);
    tokio::pin!(shutdown);
    let mut warned_full = None::<Instant>;
    // Open connections of this server. The slot semaphore cannot tell: the
    // accept loop holds one permit while it waits for the next client.
    let active = Arc::new(AtomicUsize::new(0));
    loop {
        let permit = tokio::select! {
            permit = slots.clone().acquire_owned() => permit.expect("the slot semaphore is never closed"),
            _ = &mut shutdown => break,
        };
        let stream = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => stream,
                Err(e) => {
                    // As axum: per-connection errors are skipped; others (EMFILE) back off.
                    if !matches!(e.kind(), io::ErrorKind::ConnectionRefused | io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset) {
                        eprintln!("http: accept error: {e}");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                    continue;
                }
            },
            _ = &mut shutdown => break,
        };
        ACCEPTED.fetch_add(1, Relaxed);
        // This connection holds the last slot: the cap is reached.
        if slots.available_permits() == 0 && warned_full.is_none_or(|t| t.elapsed() > Duration::from_secs(60)) {
            warned_full = Some(Instant::now());
            eprintln!(
                "warning: http: {} connections open (WW_HTTP_MAX_CONNECTIONS); idle kept-alive connections are shut \
                 down, further clients wait to be accepted",
                limits.max_connections
            );
        }
        let open = Open::begin(&active);
        tokio::spawn(connection(stream, router.clone(), limits, stopping.clone(), active.clone(), open, permit));
    }
    drop(listener);
    let _ = stop.send(Stop::Drain);
    let all = slots.clone().acquire_many_owned(limits.max_connections as u32);
    tokio::pin!(all, force);
    tokio::select! {
        _ = &mut all => return Ok(()),
        () = &mut force => {}
    }
    let open = active.load(Relaxed);
    if open > 0 {
        eprintln!("http: drain deadline passed: closing {open} open connection(s)");
    }
    let _ = stop.send(Stop::Close);
    let _ = all.await;
    Ok(())
}

async fn connection(
    stream: TcpStream,
    router: Router,
    limits: HttpLimits,
    mut stopping: watch::Receiver<Stop>,
    active: Arc<AtomicUsize>,
    _open: Open,
    _slot: OwnedSemaphorePermit,
) {
    let conn = Arc::new(Conn::new());
    let io = TokioIo::new(TrackedIo { io: stream, conn: conn.clone() });
    let service = {
        let conn = conn.clone();
        hyper::service::service_fn(move |req: hyper::Request<Incoming>| {
            let router = TowerToHyperService::new(router.clone());
            let conn = conn.clone();
            async move {
                let in_flight = InFlight::begin(&conn);
                let req = req.map(|body| {
                    let guard = (!body.is_end_stream()).then(|| BodyOpen::begin(&conn));
                    Tracked { inner: body, guard, release_at_end: true }
                });
                let response = hyper::service::Service::call(&router, req).await?;
                Ok::<_, Infallible>(response.map(|body| Tracked { inner: body, guard: Some(in_flight), release_at_end: false }))
            }
        })
    };
    let served = hyper::server::conn::http1::Builder::new().keep_alive(true).serve_connection(io, service);
    tokio::pin!(served);
    // `yield_at_cap`: false once the connection was asked to shut down
    // because every slot was taken (it then keeps only its deadlines).
    let deadline = |yield_at_cap: bool| {
        let (conn, active) = (conn.clone(), active.clone());
        async move {
            loop {
                tokio::time::sleep(limits.tick()).await;
                let full = yield_at_cap && active.load(Relaxed) >= limits.max_connections;
                if let Some(why) = conn.expired(&limits, conn.now(), full) {
                    return why;
                }
            }
        }
    };
    let deadline_at_cap = deadline(false);
    let deadline = deadline(true);
    tokio::pin!(deadline, deadline_at_cap);
    let mut yielded = false;
    let now = *stopping.borrow_and_update();
    if now == Stop::Close {
        return;
    }
    let mut draining = now == Stop::Drain;
    if draining {
        served.as_mut().graceful_shutdown();
    }
    loop {
        tokio::select! {
            _ = served.as_mut() => break,
            why = &mut deadline, if !yielded => {
                CLOSED[why as usize].fetch_add(1, Relaxed);
                if why != Close::IdleAtCap {
                    // Dropping the connection closes the socket.
                    break;
                }
                // Graceful: a request that arrives meanwhile is still served.
                yielded = true;
                served.as_mut().graceful_shutdown();
            }
            why = &mut deadline_at_cap, if yielded => {
                CLOSED[why as usize].fetch_add(1, Relaxed);
                break;
            }
            changed = stopping.changed() => {
                let now = if changed.is_ok() { *stopping.borrow_and_update() } else { Stop::Close };
                if now == Stop::Close {
                    // Dropping the connection closes the socket and drops its response body,
                    // which cancels the request (review pass 2, N1: the drain deadline).
                    CLOSED[Close::Shutdown as usize].fetch_add(1, Relaxed);
                    break;
                }
                if !draining {
                    draining = true;
                    if !yielded {
                        served.as_mut().graceful_shutdown();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, Bytes},
        http::StatusCode,
        routing::{get, post},
    };
    use std::io::{Read, Write};

    #[test]
    fn limits_parse_defaults_off_and_bad_values() {
        assert_eq!(HttpLimits::parse(None, None, None, None).unwrap(), HttpLimits::default());
        assert_eq!(HttpLimits::default().header_timeout, Some(Duration::from_secs(30)));
        assert_eq!(HttpLimits::default().idle_timeout, Some(Duration::from_secs(600)));
        assert_eq!(HttpLimits::default().max_connections, 1024);
        let l = HttpLimits::parse(Some("0"), Some(" 5 "), Some("2"), Some("7")).unwrap();
        assert_eq!((l.header_timeout, l.idle_timeout, l.max_connections), (None, Some(Duration::from_secs(5)), 2));
        assert_eq!(l.write_timeout, Some(Duration::from_secs(7)));
        assert_eq!(HttpLimits::default().write_timeout, Some(Duration::from_secs(60)));
        assert_eq!(HttpLimits::parse(None, None, None, Some("0")).unwrap().write_timeout, None);
        for w in ["60s", "-1", "86401"] {
            assert!(HttpLimits::parse(None, None, None, Some(w)).is_err(), "{w}");
        }
        for (h, i, m) in [(Some("x"), None, None), (None, Some("-1"), None), (None, Some("86401"), None),
            (None, None, Some("0")), (None, None, Some("65537")), (None, None, Some("1.5"))] {
            assert!(HttpLimits::parse(h, i, m, None).is_err(), "{h:?} {i:?} {m:?}");
        }
        assert!(HttpLimits::default().describe().contains("header timeout 30 s, idle timeout 600 s, write timeout 60 s, max connections 1024"));
        assert_eq!(HttpLimits::parse(Some("0"), Some("0"), None, Some("0")).unwrap().tick(), Duration::from_secs(1));
    }

    /// The deadline rules without a socket.
    #[test]
    fn deadlines_never_apply_while_a_request_is_in_flight() {
        let limits = HttpLimits { header_timeout: Some(Duration::from_millis(100)), idle_timeout: Some(Duration::from_millis(1000)), max_connections: 1, write_timeout: None };
        let c = Arc::new(Conn::new());
        // New connection: headers owed within the header timeout of the accept.
        assert_eq!(c.expired(&limits, 100, false), None);
        assert_eq!(c.expired(&limits, 101, false), Some(Close::Header));
        // In flight (headers done, no body): never, however long the prefill.
        let in_flight = InFlight::begin(&c);
        assert_eq!(c.expired(&limits, 1_000_000, false), None);
        // A body that stops arriving: closed after the idle timeout without a byte.
        let body = BodyOpen::begin(&c);
        c.last_read.store(5000, Relaxed);
        assert_eq!(c.expired(&limits, 6000, false), None);
        assert_eq!(c.expired(&limits, 6001, false), Some(Close::BodyStalled));
        drop(body);
        assert_eq!(c.expired(&limits, 1_000_000, false), None);
        drop(in_flight);
        // Kept alive: idle timeout from the response, header timeout from the next request's first byte.
        let done = c.idle_since.load(Relaxed);
        assert_eq!(c.expired(&limits, done + 1000, false), None);
        assert_eq!(c.expired(&limits, done + 1001, false), Some(Close::Idle));
        // Every slot taken: an idle kept-alive connection yields at once; a
        // new one (no request served yet) and one in flight do not.
        assert_eq!(c.expired(&limits, done, true), Some(Close::IdleAtCap));
        assert_eq!(Conn::new().expired(&limits, 50, true), None);
        let busy = InFlight::begin(&c);
        assert_eq!(c.expired(&limits, done + 1_000_000, true), None);
        drop(busy);
        c.head_since.store(done + 10, Relaxed);
        c.last_read.store(done + 10, Relaxed);
        assert_eq!(c.expired(&limits, done + 110, false), None);
        assert_eq!(c.expired(&limits, done + 111, false), Some(Close::Header));
        // Timeouts off: never.
        let off = HttpLimits { header_timeout: None, idle_timeout: None, max_connections: 1, write_timeout: None };
        assert_eq!(c.expired(&off, u64::MAX / 2, false), None);
    }

    /// Review pass 2, N1: a write pending longer than the write timeout closes the connection,
    /// in flight or not; progress resets the clock; `None` turns it off.
    #[test]
    fn a_stalled_write_expires_in_flight_too() {
        let limits = HttpLimits { write_timeout: Some(Duration::from_millis(500)), ..HttpLimits::default() };
        let c = Arc::new(Conn::new());
        let _in_flight = InFlight::begin(&c);
        c.wrote::<usize>(&Poll::Pending);
        let since = c.write_pending_since.load(Relaxed);
        assert_ne!(since, NONE);
        // A later Pending keeps the first stall time.
        c.wrote::<usize>(&Poll::Pending);
        assert_eq!(c.write_pending_since.load(Relaxed), since);
        assert_eq!(c.expired(&limits, since + 500, false), None);
        assert_eq!(c.expired(&limits, since + 501, false), Some(Close::WriteStalled));
        let off = HttpLimits { write_timeout: None, ..limits };
        assert_eq!(c.expired(&off, since + 1_000_000, false), None);
        c.wrote(&Poll::Ready(Ok(4096usize)));
        assert_eq!(c.write_pending_since.load(Relaxed), NONE);
        assert_eq!(c.expired(&limits, since + 1_000_000, false), None);
    }

    /// A body that yields `left` chunks, one per `every`.
    struct Slow {
        left: usize,
        every: Duration,
        sleep: Pin<Box<tokio::time::Sleep>>,
    }
    impl HttpBody for Slow {
        type Data = Bytes;
        type Error = Infallible;
        fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
            if self.left == 0 {
                return Poll::Ready(None);
            }
            if self.sleep.as_mut().poll(cx).is_pending() {
                return Poll::Pending;
            }
            self.left -= 1;
            let next = tokio::time::Instant::now() + self.every;
            self.sleep.as_mut().reset(next);
            Poll::Ready(Some(Ok(Frame::data(Bytes::from(format!("chunk{}\n", self.left))))))
        }
    }

    fn test_router() -> Router {
        Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route("/slow", get(|| async {
                tokio::time::sleep(Duration::from_millis(800)).await;
                "prefilled"
            }))
            .route("/stream", get(|| async {
                let every = Duration::from_millis(100);
                Body::new(Slow { left: 10, every, sleep: Box::pin(tokio::time::sleep(every)) })
            }))
            .route("/echo", post(|body: Bytes| async move { body }))
            .route("/flood", get(|| async { Body::new(Flood { left: 4096 }) }))
    }

    /// 64 KiB chunks as fast as the socket takes them (256 MiB): a client that does not read
    /// stalls the server's writes within a few MiB.
    struct Flood {
        left: usize,
    }
    static CHUNK: [u8; 64 << 10] = [b'x'; 64 << 10];
    impl HttpBody for Flood {
        type Data = Bytes;
        type Error = Infallible;
        fn poll_frame(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
            if self.left == 0 {
                return Poll::Ready(None);
            }
            self.left -= 1;
            Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(&CHUNK)))))
        }
    }

    /// Starts a server on 127.0.0.1:0; returns its address and the shutdown trigger.
    async fn start(limits: HttpLimits) -> (std::net::SocketAddr, tokio::sync::oneshot::Sender<()>, tokio::task::JoinHandle<io::Result<()>>) {
        // The close trigger is dropped unsent: these tests drain without a deadline.
        let (addr, stop, _, task) = start_forceable(limits).await;
        (addr, stop, task)
    }
    /// [`start`] with the drain deadline's close trigger too.
    async fn start_forceable(
        limits: HttpLimits,
    ) -> (std::net::SocketAddr, tokio::sync::oneshot::Sender<()>, tokio::sync::oneshot::Sender<()>, tokio::task::JoinHandle<io::Result<()>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let (force_tx, force_rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(serve(
            listener,
            test_router(),
            limits,
            async move {
                let _ = rx.await;
            },
            async move {
                // A dropped sender is no close request.
                if force_rx.await.is_err() {
                    std::future::pending::<()>().await;
                }
            },
        ));
        (addr, tx, force_tx, task)
    }

    /// A client with a 4 KiB receive buffer that sends `request` and then never reads.
    async fn non_reader(addr: std::net::SocketAddr, request: &[u8]) -> std::net::TcpStream {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4096).unwrap();
        let stream = socket.connect(addr).await.unwrap().into_std().unwrap();
        stream.set_nonblocking(false).unwrap();
        (&stream).write_all(request).unwrap();
        stream
    }

    /// Review pass 2, N1: a streaming client that stops reading stalls the server's writes; the
    /// write deadline closes the connection, the slot is freed, and a stop then ends at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_that_stops_reading_is_closed_by_the_write_deadline() {
        let limits = HttpLimits {
            header_timeout: Some(Duration::from_secs(20)),
            idle_timeout: Some(Duration::from_secs(20)),
            max_connections: 8,
            write_timeout: Some(Duration::from_millis(200)),
        };
        let (addr, stop, task) = start(limits).await;
        let before = stats().closed_write_stalled;
        let mut client = non_reader(addr, b"GET /flood HTTP/1.1\r\nhost: x\r\n\r\n").await;
        let started = Instant::now();
        while stats().closed_write_stalled == before && started.elapsed() < Duration::from_secs(10) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(stats().closed_write_stalled > before, "the stalled connection was not closed");
        assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
        // The client sees the close after the bytes already buffered (not the whole 256 MiB).
        let (got, closed, _) = blocking(move || read_until_close(&mut client, Duration::from_secs(10))).await;
        assert!(closed && got.starts_with("HTTP/1.1 200") && got.len() < 64 << 20, "{} bytes", got.len());
        // The slot is free: the stop needs no close.
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), task).await.expect("stop blocked").unwrap().unwrap();
    }

    /// Review pass 2, N1: with the write timeout off, a stalled response holds a graceful stop
    /// until the close trigger (the drain deadline), which closes it at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_close_trigger_ends_a_stop_that_a_stalled_client_holds() {
        let limits = HttpLimits { write_timeout: None, max_connections: 8, ..HttpLimits::default() };
        let (addr, stop, force, mut task) = start_forceable(limits).await;
        let before = stats().closed_at_shutdown;
        let client = non_reader(addr, b"GET /flood HTTP/1.1\r\nhost: x\r\n\r\n").await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        stop.send(()).unwrap();
        // Draining: the stalled response keeps the server task alive.
        assert!(tokio::time::timeout(Duration::from_millis(700), &mut task).await.is_err(), "the stop did not wait");
        let started = Instant::now();
        force.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(3), task).await.expect("close blocked").unwrap().unwrap();
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(stats().closed_at_shutdown > before);
        drop(client);
    }

    /// Blocking client: sends `request`, reads until EOF or `limit`; returns
    /// (bytes, whether the server closed, elapsed).
    fn exchange(addr: std::net::SocketAddr, request: &[u8], limit: Duration) -> (String, bool, Duration) {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.write_all(request).unwrap();
        read_until_close(&mut s, limit)
    }
    fn read_until_close(s: &mut std::net::TcpStream, limit: Duration) -> (String, bool, Duration) {
        let started = Instant::now();
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let left = limit.saturating_sub(started.elapsed());
            if left.is_zero() {
                return (String::from_utf8_lossy(&out).into(), false, started.elapsed());
            }
            s.set_read_timeout(Some(left)).unwrap();
            match s.read(&mut buf) {
                Ok(0) => return (String::from_utf8_lossy(&out).into(), true, started.elapsed()),
                Ok(n) => out.extend_from_slice(&buf[..n]),
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                    return (String::from_utf8_lossy(&out).into(), false, started.elapsed())
                }
                Err(_) => return (String::from_utf8_lossy(&out).into(), true, started.elapsed()),
            }
        }
    }
    async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        tokio::task::spawn_blocking(f).await.unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_header_client_is_dropped() {
        let limits = HttpLimits { header_timeout: Some(Duration::from_millis(300)), idle_timeout: Some(Duration::from_secs(30)), max_connections: 8, write_timeout: None };
        let (addr, stop, task) = start(limits).await;
        let before = stats().closed_header_timeout;
        // Part of a request line, then nothing.
        let (got, closed, took) = blocking(move || exchange(addr, b"GET /health HTTP/1.1\r\n", Duration::from_secs(5))).await;
        assert!(closed && got.is_empty(), "{got:?}");
        assert!(took >= Duration::from_millis(250) && took < Duration::from_secs(3), "{took:?}");
        // A connection that sends nothing at all.
        let (_, closed, _) = blocking(move || exchange(addr, b"", Duration::from_secs(5))).await;
        assert!(closed);
        assert!(stats().closed_header_timeout >= before + 2);
        // A complete request is answered.
        let (got, _, _) = blocking(move || exchange(addr, b"GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n", Duration::from_secs(5))).await;
        assert!(got.starts_with("HTTP/1.1 200"), "{got:?}");
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stream_and_a_long_first_byte_outlive_the_idle_timeout() {
        let short = Some(Duration::from_millis(200));
        let limits = HttpLimits { header_timeout: short, idle_timeout: short, max_connections: 8, write_timeout: None };
        let (addr, stop, task) = start(limits).await;
        // ~1 s of chunks, 100 ms apart: 5x the idle timeout.
        let (got, closed, _) = blocking(move || exchange(addr, b"GET /stream HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n", Duration::from_secs(10))).await;
        assert!(closed && got.starts_with("HTTP/1.1 200"), "{got:?}");
        assert!((0..10).all(|i| got.contains(&format!("chunk{i}\n"))), "{got:?}");
        // 800 ms before the first byte (a long prefill): 4x the idle and header timeouts.
        let (got, _, took) = blocking(move || exchange(addr, b"GET /slow HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n", Duration::from_secs(10))).await;
        assert!(got.starts_with("HTTP/1.1 200") && got.ends_with("prefilled"), "{got:?}");
        assert!(took >= Duration::from_millis(700));
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn idle_keep_alive_and_stalled_bodies_are_closed() {
        let limits = HttpLimits { header_timeout: Some(Duration::from_secs(20)), idle_timeout: Some(Duration::from_millis(300)), max_connections: 8, write_timeout: None };
        let (addr, stop, task) = start(limits).await;
        let (got, closed, took) = blocking(move || exchange(addr, b"GET /health HTTP/1.1\r\nhost: x\r\n\r\n", Duration::from_secs(5))).await;
        assert!(got.starts_with("HTTP/1.1 200") && closed, "{got:?}");
        assert!(took >= Duration::from_millis(250) && took < Duration::from_secs(3), "{took:?}");
        // Two of ten body bytes, then nothing.
        let (got, closed, took) = blocking(move || {
            exchange(addr, b"POST /echo HTTP/1.1\r\nhost: x\r\ncontent-length: 10\r\n\r\nab", Duration::from_secs(5))
        })
        .await;
        assert!(closed && !got.contains("ab"), "{got:?}");
        assert!(took < Duration::from_secs(3), "{took:?}");
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connections_over_the_cap_wait_to_be_accepted() {
        let limits = HttpLimits { header_timeout: Some(Duration::from_secs(20)), idle_timeout: Some(Duration::from_secs(20)), max_connections: 1, write_timeout: None };
        let (addr, stop, task) = start(limits).await;
        let before = stats().closed_idle_at_cap;
        let (a_got, a_closed, waiting, open, took) = blocking(move || {
            // A holds the only slot with a request in flight (800 ms): B is not served.
            let mut a = std::net::TcpStream::connect(addr).unwrap();
            a.write_all(b"GET /slow HTTP/1.1\r\nhost: x\r\n\r\n").unwrap();
            std::thread::sleep(Duration::from_millis(100));
            let mut b = std::net::TcpStream::connect(addr).unwrap();
            b.write_all(b"GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n").unwrap();
            let (waiting, _, _) = read_until_close(&mut b, Duration::from_millis(400));
            // Then A is idle and kept alive while B waits: A yields its slot
            // well before the 20 s idle timeout, after its response was sent.
            let started = Instant::now();
            let (a_got, a_closed, _) = read_until_close(&mut a, Duration::from_secs(5));
            let (open, _, _) = read_until_close(&mut b, Duration::from_secs(5));
            (a_got, a_closed, waiting, open, started.elapsed())
        })
        .await;
        assert!(waiting.is_empty(), "{waiting:?}");
        assert!(a_got.starts_with("HTTP/1.1 200") && a_got.ends_with("prefilled") && a_closed, "{a_got:?}");
        assert!(open.starts_with("HTTP/1.1 200"), "{open:?}");
        assert!(took < Duration::from_secs(4), "{took:?}");
        assert!(stats().closed_idle_at_cap > before);
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }

    /// Below the cap an idle kept-alive connection stays open (until the idle timeout).
    #[tokio::test(flavor = "multi_thread")]
    async fn idle_connections_below_the_cap_stay_open() {
        let limits = HttpLimits { header_timeout: Some(Duration::from_secs(20)), idle_timeout: Some(Duration::from_secs(20)), max_connections: 2, write_timeout: None };
        let (addr, stop, task) = start(limits).await;
        let (got, closed, _) = blocking(move || exchange(addr, b"GET /health HTTP/1.1\r\nhost: x\r\n\r\n", Duration::from_millis(2500))).await;
        assert!(got.starts_with("HTTP/1.1 200") && !closed, "{got:?}");
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }
}
