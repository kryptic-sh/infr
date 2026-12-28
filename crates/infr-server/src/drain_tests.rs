use std::{
    io::IoSlice,
    net::SocketAddr,
    pin::Pin,
    task::{Context, Poll},
    thread,
};

use axum::serve::Listener;
use infr_core::config::Config;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{oneshot, watch},
    task::JoinHandle,
    time::Instant,
};

use super::*;
use crate::{
    AppState, ChatGenerator, ChatMessage, ChatOutcome, Delta, GenParams, GeneratorStatus,
    PreparedRequest, ToolChoice, build_router,
    tests::{TEST_VOCAB, cpu_status},
};

/// The grace the tests serve with.
const GRACE: Duration = Duration::from_secs(1);
/// The stall limit the tests serve with where nothing is to reach it.
const STALL: Duration = Duration::from_secs(20);
/// How long a test's generator spends at each step: well over [`GRACE`].
const STEP: Duration = Duration::from_millis(2500);
/// The longest any wait of a test may take.
const WAIT_MAX: Duration = Duration::from_secs(60);

/// Takes `step` to prepare and `step` again to generate, silently, then replies `reply`.
struct SlowGen {
    step: Duration,
    reply: String,
    /// Told once preparation has begun.
    entered: std::sync::Mutex<Option<oneshot::Sender<()>>>,
}

impl ChatGenerator for SlowGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn prepare(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        if let Some(entered) = self.entered.lock().unwrap().take() {
            let _ = entered.send(());
        }
        thread::sleep(self.step);
        Ok(None)
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        thread::sleep(self.step);
        on_delta(Delta::Content(self.reply.clone()));
        Ok(ChatOutcome::default())
    }
}

/// A server on a loopback port, and what stops it.
struct Served {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    ended: JoinHandle<std::io::Result<()>>,
}

impl Served {
    async fn start(generator: Option<SlowGen>, grace: Duration) -> Self {
        Self::with(
            generator,
            Limits {
                grace,
                stall: STALL,
            },
        )
        .await
    }

    async fn with(generator: Option<SlowGen>, limits: Limits) -> Self {
        Self::on(bind().await, generator, limits).await
    }

    async fn on<L>(listener: L, generator: Option<SlowGen>, limits: Limits) -> Self
    where
        L: Listener<Addr = SocketAddr>,
    {
        let cfg = Arc::new(Config::default());
        let state = match generator {
            Some(g) => AppState::new(Arc::new(g), "m", 1, cfg),
            None => AppState::headless("m", cfg),
        };
        let models = state.models.clone();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        let stopped = async {
            let _ = stopped.await;
        };
        let ended = tokio::spawn(serve(
            listener,
            build_router(state),
            models,
            stopped,
            limits,
        ));
        Self {
            addr,
            stop: Some(stop),
            ended,
        }
    }

    fn stop(&mut self) {
        self.stop.take().unwrap().send(()).unwrap();
    }

    /// Wait for the server to end.
    async fn ended(self) {
        tokio::time::timeout(WAIT_MAX, self.ended)
            .await
            .expect("the server did not end")
            .unwrap()
            .unwrap();
    }
}

/// A listener on a loopback port.
async fn bind() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").await.unwrap()
}

/// The most one write to a [`Trickle`] connection takes.
const TRICKLE_MAX_BYTES: usize = 64 << 10;

/// A listener whose connections take only the start of a large write, so that a client that does
/// not read leaves a write waiting on every system: Windows takes a write of any size whole while
/// its send buffer has room.
struct Trickle {
    listener: TcpListener,
    /// Told once a write has found no room.
    full: watch::Sender<bool>,
}

impl Listener for Trickle {
    type Io = Trickled;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        let (stream, addr) = Listener::accept(&mut self.listener).await;
        let full = self.full.clone();
        (Trickled { stream, full }, addr)
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// A connection of a [`Trickle`].
struct Trickled {
    stream: TcpStream,
    full: watch::Sender<bool>,
}

impl AsyncRead for Trickled {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for Trickled {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let buf = &buf[..buf.len().min(TRICKLE_MAX_BYTES)];
        let write = Pin::new(&mut self.stream).poll_write(cx, buf);
        // Tokio also answers `Pending`, room or not, once the task's budget is spent.
        if write.is_pending() && tokio::task::coop::has_budget_remaining() {
            self.full.send_replace(true);
        }
        write
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let first = bufs.iter().find(|buf| !buf.is_empty());
        self.poll_write(cx, first.map_or(&[], |buf| buf))
    }

    /// As the socket's own, so that the server writes to it the same way.
    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

/// Send a request for `/health` that keeps the connection open, and read its response.
async fn health(conn: &mut TcpStream) {
    conn.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut got = Vec::new();
    let mut buf = [0; 1024];
    while !got.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = conn.read(&mut buf).await.unwrap();
        assert_ne!(n, 0, "closed before the response");
        got.extend_from_slice(&buf[..n]);
    }
}

#[tokio::test]
async fn a_stopped_server_ends_with_a_request_still_arriving() {
    for partial in [
        "GET /health HTTP/1.1\r\nHost: localh",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"model\"",
    ] {
        let mut server = Served::start(None, GRACE).await;
        let mut conn = TcpStream::connect(server.addr).await.unwrap();
        conn.write_all(partial.as_bytes()).await.unwrap();
        // A later connection that is answered shows the first was accepted; the pause lets
        // its bytes be read.
        health(&mut TcpStream::connect(server.addr).await.unwrap()).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        server.stop();
        server.ended().await;
        let mut rest = Vec::new();
        let closed = tokio::time::timeout(WAIT_MAX, conn.read_to_end(&mut rest)).await;
        assert!(closed.is_ok(), "the connection outlived the server");
    }
}

#[tokio::test]
async fn an_idle_connection_is_closed_without_waiting_out_the_grace() {
    let mut server = Served::start(None, WAIT_MAX * 2).await;
    let mut conn = TcpStream::connect(server.addr).await.unwrap();
    health(&mut conn).await;
    server.stop();
    server.ended().await;
}

/// Ask a [`SlowGen`] for a reply, stop the server during preparation, and return all of what
/// the client then receives.
async fn reply_across_a_stop(stream: bool) -> String {
    let (entered, preparing) = oneshot::channel();
    let generator = SlowGen {
        step: STEP,
        reply: "the whole reply".into(),
        entered: Some(entered).into(),
    };
    let mut server = Served::start(Some(generator), GRACE).await;
    let mut conn = TcpStream::connect(server.addr).await.unwrap();
    post_chat(&mut conn, stream).await;
    preparing.await.unwrap();
    server.stop();
    let mut got = String::new();
    tokio::time::timeout(WAIT_MAX, conn.read_to_string(&mut got))
        .await
        .expect("the reply did not end")
        .unwrap();
    server.ended().await;
    got
}

async fn post_chat(conn: &mut TcpStream, stream: bool) {
    conn.write_all(chat_request(stream).as_bytes())
        .await
        .unwrap();
}

/// A chat request that asks for the connection to be closed after its reply.
fn chat_request(stream: bool) -> String {
    let body = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
    );
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn a_streamed_reply_longer_than_the_grace_completes_after_a_stop() {
    let got = reply_across_a_stop(true).await;
    assert!(got.contains("the whole reply"), "{got}");
    assert!(got.contains("data: [DONE]"), "{got}");
}

#[tokio::test]
async fn a_unary_reply_longer_than_the_grace_completes_after_a_stop() {
    let got = reply_across_a_stop(false).await;
    assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    assert!(got.contains("the whole reply"), "{got}");
}

/// The size of a reply far larger than the buffers between server and client.
const LARGE_BYTES: usize = 32 << 20;

/// A server on `listener` replying [`LARGE_BYTES`] at once, and a client that has read the start
/// of it and stopped there.
async fn large_reply_on<L>(listener: L, limits: Limits) -> (Served, TcpStream, usize)
where
    L: Listener<Addr = SocketAddr>,
{
    let generator = SlowGen {
        step: Duration::ZERO,
        reply: "x".repeat(LARGE_BYTES),
        entered: None.into(),
    };
    let server = Served::on(listener, Some(generator), limits).await;
    let mut conn = TcpStream::connect(server.addr).await.unwrap();
    post_chat(&mut conn, false).await;
    let read = conn.read(&mut [0; 1024]).await.unwrap();
    (server, conn, read)
}

/// [`large_reply_on`] a [`Trickle`], once a write of the reply is waiting for the client.
async fn behind_on_a_large_reply(limits: Limits) -> (Served, TcpStream, usize) {
    let (full, mut filled) = watch::channel(false);
    let listener = Trickle {
        listener: bind().await,
        full,
    };
    let reply = large_reply_on(listener, limits).await;
    tokio::time::timeout(WAIT_MAX, filled.wait_for(|&full| full))
        .await
        .expect("no write was left waiting for the client")
        .expect("the server ended before a write was left waiting");
    reply
}

/// Read `conn` to its end, however it ends, and return the bytes read.
async fn drain_to_end(conn: &mut TcpStream) -> usize {
    let mut buf = vec![0; 64 << 10];
    let mut got = 0;
    loop {
        let read = tokio::time::timeout(WAIT_MAX, conn.read(&mut buf))
            .await
            .expect("the reply stalled");
        match read {
            Ok(n) if n > 0 => got += n,
            _ => return got,
        }
    }
}

#[tokio::test]
async fn a_reply_a_client_pauses_in_is_written_whole_and_then_ends_the_server() {
    let limits = Limits {
        grace: GRACE * 3 / 2,
        stall: STALL,
    };
    let (mut server, mut conn, mut got) = behind_on_a_large_reply(limits).await;
    // A second connection, with nothing to write, whose limit passes during the pause.
    let mut waiting = TcpStream::connect(server.addr).await.unwrap();
    waiting
        .write_all(b"GET /health HTTP/1.1\r\n")
        .await
        .unwrap();
    health(&mut TcpStream::connect(server.addr).await.unwrap()).await;
    server.stop();
    // Longer than the grace with no byte accepted.
    tokio::time::sleep(limits.grace * 3).await;
    got += drain_to_end(&mut conn).await;
    assert!(got > LARGE_BYTES, "cut off after {got} bytes");
    let read = Instant::now();
    server.ended().await;
    // Its own limit is long past: the other connection's writes give it no new one.
    assert!(read.elapsed() < limits.grace / 2, "{:?}", read.elapsed());
}

/// Over the socket alone, where the server may still be writing when the client comes back or,
/// as on Windows, have ended with the reply left to the system.
#[tokio::test]
async fn a_client_that_pauses_past_the_grace_gets_the_whole_reply_from_a_bare_socket() {
    let limits = Limits {
        grace: GRACE,
        stall: STALL,
    };
    let (mut server, mut conn, mut got) = large_reply_on(bind().await, limits).await;
    server.stop();
    tokio::time::sleep(limits.grace * 3).await;
    if cfg!(windows) {
        // The system has the reply, so the server ends with it unread, well before any stall.
        tokio::time::timeout(limits.stall / 2, async {
            while !server.ended.is_finished() {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the server waited for the client");
    }
    got += drain_to_end(&mut conn).await;
    assert!(got > LARGE_BYTES, "cut off after {got} bytes");
    server.ended().await;
}

#[tokio::test]
async fn a_reply_read_for_longer_than_the_stall_limit_is_written_whole() {
    let limits = Limits {
        grace: GRACE,
        stall: GRACE * 2,
    };
    let (mut server, mut conn, mut got) = behind_on_a_large_reply(limits).await;
    server.stop();
    let stopped = Instant::now();
    let mut buf = vec![0; 64 << 10];
    // At most 2 MiB each pause, so well over the stall limit for the whole reply.
    'reply: loop {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let paused = got;
        while got - paused < 2 << 20 {
            let read = tokio::time::timeout(WAIT_MAX, conn.read(&mut buf)).await;
            match read.expect("the reply stalled") {
                Ok(n) if n > 0 => got += n,
                _ => break 'reply,
            }
        }
    }
    assert!(got > LARGE_BYTES, "cut off after {got} bytes");
    assert!(stopped.elapsed() > limits.stall, "read too fast to tell");
    server.ended().await;
}

#[tokio::test]
async fn a_reply_nobody_reads_is_closed_at_the_stall_limit() {
    let limits = Limits {
        grace: GRACE / 4,
        stall: GRACE * 2,
    };
    let (mut server, mut conn, mut got) = behind_on_a_large_reply(limits).await;
    server.stop();
    let stopped = Instant::now();
    server.ended().await;
    assert!(stopped.elapsed() >= limits.stall, "{:?}", stopped.elapsed());
    got += drain_to_end(&mut conn).await;
    assert!(got < LARGE_BYTES, "still written to: {got} bytes");
}

#[test]
fn a_clock_runs_from_the_later_instant_to_the_limit_of_its_last_write() {
    let limits = Limits {
        grace: Duration::from_secs(10),
        stall: Duration::from_secs(100),
    };
    let now = Instant::now();
    // Past the grace and within the stall limit.
    let old = now - Duration::from_secs(20);
    let mut clock = Clock {
        written: old,
        blocked: false,
    };
    assert!(!clock.expired(limits, now), "a request ran just now");
    assert!(clock.expired(limits, old));

    clock.record(&Poll::Pending);
    assert!(!clock.expired(limits, old), "the stall limit is not up");
    clock.written = now - limits.stall;
    assert!(clock.expired(limits, clock.written));

    clock.record(&Poll::Ready(Ok(1)));
    clock.written = old;
    assert!(clock.expired(limits, old), "the grace applies again");
}

#[tokio::test]
async fn a_closed_connection_takes_no_write() {
    let (stream, _peer) = tokio::io::duplex(64);
    let (close, closed) = watch::channel(false);
    let mut stream = WatchedStream::new(stream, closed);
    stream.write_all(b"a").await.unwrap();
    close.send(true).unwrap();
    let plain = stream.write(b"b").await.unwrap_err();
    assert_eq!(plain.kind(), io::ErrorKind::ConnectionAborted);
    let vectored = stream.write_vectored(&[IoSlice::new(b"c")]).await;
    assert_eq!(
        vectored.unwrap_err().kind(),
        io::ErrorKind::ConnectionAborted
    );
}

#[tokio::test]
async fn an_unstopped_server_keeps_its_idle_connections() {
    let grace = GRACE / 4;
    let server = Served::start(None, grace).await;
    let mut conn = TcpStream::connect(server.addr).await.unwrap();
    health(&mut conn).await;
    tokio::time::sleep(grace * 4).await;
    assert!(!server.ended.is_finished());
    health(&mut conn).await;
}

#[tokio::test]
async fn dropping_the_server_leaves_its_connections_alone() {
    let server = Served::start(None, GRACE).await;
    let mut conn = TcpStream::connect(server.addr).await.unwrap();
    health(&mut conn).await;
    server.ended.abort();
    assert!(server.ended.await.unwrap_err().is_cancelled());
    health(&mut conn).await;
}

#[tokio::test]
async fn a_request_completed_within_the_grace_is_answered_whole() {
    let generator = SlowGen {
        step: Duration::ZERO,
        reply: "the whole reply".into(),
        entered: None.into(),
    };
    let mut server = Served::start(Some(generator), GRACE * 3).await;
    let mut conn = TcpStream::connect(server.addr).await.unwrap();
    let request = chat_request(false);
    let (start, rest) = request.split_at(20);
    conn.write_all(start.as_bytes()).await.unwrap();
    health(&mut TcpStream::connect(server.addr).await.unwrap()).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    server.stop();
    tokio::time::sleep(Duration::from_millis(500)).await;
    conn.write_all(rest.as_bytes()).await.unwrap();
    let mut got = String::new();
    conn.read_to_string(&mut got).await.unwrap();
    assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    assert!(got.contains("the whole reply"), "{got}");
    server.ended().await;
}
