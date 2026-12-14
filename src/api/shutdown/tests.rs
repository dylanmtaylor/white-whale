//! Review pass 2: N1 (a stop ends within the drain deadline even when a client stopped reading,
//! and the worker is still joined) and N3 (a busy worker on the fault exit chooses `_exit`).
use super::*;
use crate::api::http_server::{serve, HttpLimits};
use axum::{body::Body, extract::State, routing::get, Router};
use bytes::Bytes;
use std::{
    convert::Infallible,
    sync::{mpsc as std_mpsc, Arc, Mutex},
};
use tokio::sync::{mpsc, Notify};
use tokio_stream::wrappers::ReceiverStream;

#[test]
fn drain_parses_default_zero_and_rejects_garbage() {
    assert_eq!(parse_drain(None).unwrap(), Some(Duration::from_secs(120)));
    assert_eq!(parse_drain(Some("")).unwrap(), Some(Duration::from_secs(120)));
    assert_eq!(parse_drain(Some("0")).unwrap(), None);
    assert_eq!(parse_drain(Some("45")).unwrap(), Some(Duration::from_secs(45)));
    for bad in ["-1", "2m", "1.5", "86401"] {
        assert!(parse_drain(Some(bad)).is_err(), "{bad}");
    }
}

static CHUNK: [u8; 64 << 10] = [b'x'; 64 << 10];

/// The job queue the "worker" thread reads; `None` once released (the gate dropping the router).
type Queue = Arc<Mutex<Option<std_mpsc::Sender<mpsc::Sender<Result<Bytes, Infallible>>>>>>;

/// A streaming route fed by the worker thread, as the engine's SSE responses are.
async fn flood(State(queue): State<Queue>) -> Body {
    let (send, recv) = mpsc::channel(4);
    let queued = queue.lock().unwrap().as_ref().map(|q| q.send(send).is_ok());
    assert_eq!(queued, Some(true), "the worker queue is open while serving");
    Body::from_stream(ReceiverStream::new(recv))
}

/// The engine's stop sequence over real sockets, without a model: a client requests a stream and
/// never reads it, so the server's writes stall. The stop drains for `limit`, closes the
/// connection, releases the queue and joins the worker thread, which leaves its loop because the
/// stream's receiver was dropped with the connection and the queue closed.
#[test]
fn a_client_that_stops_reading_cannot_hold_the_stop_and_the_worker_is_joined() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (jobs, queue_rx) = std_mpsc::channel::<mpsc::Sender<Result<Bytes, Infallible>>>();
    let (done, worker_done) = std_mpsc::channel();
    let worker = std::thread::spawn(move || {
        let mut streams = 0;
        for body in queue_rx {
            streams += 1;
            // Blocks while the client does not read; fails once the connection is gone.
            while body.blocking_send(Ok(Bytes::from_static(&CHUNK))).is_ok() {}
        }
        // The engine's worker drops the engine (the prefix flush) here.
        done.send(streams).unwrap();
    });
    let queue: Queue = Arc::new(Mutex::new(Some(jobs)));
    let router = Router::new().route("/flood", get(flood)).with_state(queue.clone());
    // No write timeout: only the drain deadline can end this connection.
    let limits = HttpLimits { write_timeout: None, ..HttpLimits::default() };
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, force) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (stopped, forced) = (stop.clone(), force.clone());
    let mut server = runtime.spawn(async move {
        serve(listener, router, limits, async move { stopped.notified().await }, async move { forced.notified().await }).await
    });
    let mut client = std::net::TcpStream::connect(addr).unwrap();
    client.write_all(b"GET /flood HTTP/1.1\r\nhost: x\r\n\r\n").unwrap();
    // Let the socket buffers fill: the server's writes are now pending.
    std::thread::sleep(Duration::from_millis(500));
    let before = crate::api::http_server::stats().closed_at_shutdown;
    let limit = Duration::from_millis(400);
    let started = Instant::now();
    stop.notify_one();
    let (out, how) = runtime.block_on(drain(&mut server, Some(limit), std::future::pending(), || force.notify_one()));
    let took = started.elapsed();
    assert_eq!(how, Drained::Closed);
    out.expect("the listener ended").expect("no panic").expect("no io error");
    assert!(took >= limit && took < limit + Duration::from_secs(3), "{took:?}");
    assert!(crate::api::http_server::stats().closed_at_shutdown > before);
    // `gate.release()`: the queue closes, the worker leaves its loop and is joined.
    queue.lock().unwrap().take();
    assert_eq!(worker_done.recv_timeout(Duration::from_secs(10)), Ok(1), "the worker was not joined");
    worker.join().unwrap();
    drop(client);
}

/// Without open connections the drain ends at once; a second signal shortens an unbounded drain
/// to `SECOND_SIGNAL_DRAIN`.
#[test]
fn the_drain_ends_early_when_idle_and_a_second_signal_shortens_it() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut finished = tokio::spawn(async { 7 });
        let (out, how) = drain(&mut finished, Some(Duration::from_secs(60)), std::future::pending(), || {
            panic!("nothing to close")
        })
        .await;
        assert_eq!((out.unwrap().unwrap(), how), (7, Drained::Clean));
        // A listener that never ends (a stuck connection), no deadline (WW_SHUTDOWN_DRAIN_S=0):
        // the second signal after 100 ms bounds the drain; `close` runs once; the stuck task is
        // then abandoned after CLOSE_WAIT.
        let mut stuck = tokio::spawn(std::future::pending::<()>());
        let closed = std::sync::atomic::AtomicUsize::new(0);
        let started = tokio::time::Instant::now();
        let (out, how) = drain(&mut stuck, None, tokio::time::sleep(Duration::from_millis(100)), || {
            closed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })
        .await;
        let took = started.elapsed();
        assert!(out.is_none() && how == Drained::Abandoned);
        assert_eq!(closed.load(std::sync::atomic::Ordering::Relaxed), 1);
        let expected = Duration::from_millis(100) + SECOND_SIGNAL_DRAIN + CLOSE_WAIT;
        assert!(took >= expected && took < expected + Duration::from_secs(2), "{took:?}");
        stuck.abort();
    });
}

/// N3: the fault exit's path. A worker that ends within the wait is joined (normal return from
/// `main`); a busy one chooses `_exit`, decided without exiting this process.
#[test]
fn a_busy_worker_after_the_fault_wait_chooses_the_hard_exit() {
    let wait = Duration::from_millis(300);
    let poll = Duration::from_millis(10);
    let started = Instant::now();
    assert_eq!(wait_for_worker(|| false, wait, poll), AfterFault::HardExit);
    assert!(started.elapsed() >= wait);
    let started = Instant::now();
    assert_eq!(wait_for_worker(|| true, wait, poll), AfterFault::Join);
    assert!(started.elapsed() < wait);
    // A real thread that ends after 50 ms, then one that stays busy past the wait.
    let quick = std::thread::spawn(|| std::thread::sleep(Duration::from_millis(50)));
    assert_eq!(wait_for_worker(|| quick.is_finished(), wait, poll), AfterFault::Join);
    quick.join().unwrap();
    let (release, busy_until) = std_mpsc::channel::<()>();
    let busy = std::thread::spawn(move || {
        let _ = busy_until.recv();
    });
    assert_eq!(wait_for_worker(|| busy.is_finished(), wait, poll), AfterFault::HardExit);
    release.send(()).unwrap();
    busy.join().unwrap();
}
