//! How the server ends: after the stop signal the running requests finish, and the connections
//! then left are closed once every one of them has had its [`Limits`].

use std::{
    fmt::Debug,
    future::{Future, IntoFuture},
    io::{self, IoSlice},
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard, Weak},
    task::{Context, Poll},
    time::Duration,
};

use axum::{Router, serve::Listener};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::{oneshot, watch},
    time::Instant,
};

use crate::state::ModelEntry;

/// How long a stopped server gives a connection that it has nothing left to write to: one that is
/// idle, or whose request is still arriving. The time runs from the later of the connection's last
/// written byte and the last moment a request was being prepared or generated.
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);

/// [`SHUTDOWN_GRACE`]'s place for a connection whose last write found no room, a reply its client
/// is behind on: it is closed once no byte of it has been accepted for this long. A full send
/// buffer accepts nothing until the client has taken a good part of it, so a client can be reading
/// all along and still reach this.
///
/// Windows takes a write of any size whole while its send buffer has room, so a reply written at
/// once counts as written: the server does not wait for its client, and the system still
/// delivers it after the server has closed the connection.
pub const SHUTDOWN_STALL: Duration = Duration::from_secs(30);

/// How long a stopped server waits for its connections.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// [`SHUTDOWN_GRACE`].
    pub grace: Duration,
    /// [`SHUTDOWN_STALL`].
    pub stall: Duration,
}

/// The limits the server runs with.
pub const LIMITS: Limits = Limits {
    grace: SHUTDOWN_GRACE,
    stall: SHUTDOWN_STALL,
};

/// Serve `router` on `listener` until `stop` resolves, then until its connections have closed or
/// each has reached its limit, when they are closed.
///
/// A request counts as running while its model in `models` prepares it or a slot generates for
/// it.
pub async fn serve<L>(
    listener: L,
    router: Router,
    models: Arc<Vec<ModelEntry>>,
    stop: impl Future<Output = ()> + Send + 'static,
    limits: Limits,
) -> io::Result<()>
where
    L: Listener,
    L::Addr: Debug,
{
    let clocks = Clocks::default();
    let (close, closed) = watch::channel(false);
    let (stopping, stopped) = oneshot::channel();
    let listener = Watched {
        listener,
        clocks: clocks.clone(),
        closed,
    };
    let server = axum::serve(listener, router).with_graceful_shutdown(async move {
        stop.await;
        let _ = stopping.send(());
    });
    let left_idle = async {
        if stopped.await.is_err() {
            std::future::pending::<()>().await;
        }
        all_expired(limits, &models, &clocks).await;
    };
    tokio::select! {
        served = server.into_future() => served,
        () = left_idle => {
            tracing::info!("closing the connections that are left");
            let _ = close.send(true);
            Ok(())
        }
    }
}

/// Resolves once no model is working and every open connection has reached its limit.
async fn all_expired(limits: Limits, models: &[ModelEntry], clocks: &Clocks) {
    let mut worked = Instant::now();
    loop {
        if models.iter().any(ModelEntry::working) {
            worked = Instant::now();
        } else if lock(clocks)
            .iter()
            .filter_map(Weak::upgrade)
            .all(|clock| lock(&clock).expired(limits, worked))
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// What one connection's limit is measured by.
struct Clock {
    /// When a byte was last accepted, or else when the connection was.
    written: Instant,
    /// Whether the last write found no room.
    blocked: bool,
}

impl Clock {
    fn new() -> Self {
        Self {
            written: Instant::now(),
            blocked: false,
        }
    }

    fn record(&mut self, write: &Poll<io::Result<usize>>) {
        match write {
            Poll::Ready(Ok(n)) if *n > 0 => {
                self.written = Instant::now();
                self.blocked = false;
            }
            Poll::Ready(_) => {}
            Poll::Pending => self.blocked = true,
        }
    }

    /// Whether the connection has had its limit, the last request having run at `worked`.
    fn expired(&self, limits: Limits, worked: Instant) -> bool {
        let limit = if self.blocked {
            limits.stall
        } else {
            limits.grace
        };
        self.written.max(worked).elapsed() >= limit
    }
}

/// The clock of every open connection; a closed one's is gone.
type Clocks = Arc<Mutex<Vec<Weak<Mutex<Clock>>>>>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .expect("nothing panics while holding these locks")
}

/// A listener whose connections keep a [`Clock`] and can all be closed.
struct Watched<L> {
    listener: L,
    clocks: Clocks,
    closed: watch::Receiver<bool>,
}

impl<L: Listener> Listener for Watched<L> {
    type Io = WatchedStream<L::Io>;
    type Addr = L::Addr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        // The listener's own accept: axum's waits out the errors of a full table of open files.
        let (stream, addr) = self.listener.accept().await;
        let stream = WatchedStream::new(stream, self.closed.clone());
        let mut clocks = lock(&self.clocks);
        clocks.retain(|clock| clock.strong_count() > 0);
        clocks.push(Arc::downgrade(&stream.clock));
        (stream, addr)
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// One accepted connection.
struct WatchedStream<S> {
    stream: S,
    clock: Arc<Mutex<Clock>>,
    /// Resolves when the server closes its connections; `None` once it has.
    closed: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
}

impl<S> WatchedStream<S> {
    fn new(stream: S, mut closed: watch::Receiver<bool>) -> Self {
        let closed = Box::pin(async move {
            // A sender dropped without a word, as when `serve` is itself dropped, leaves the
            // connection alone.
            if closed.wait_for(|&closed| closed).await.is_err() {
                std::future::pending::<()>().await;
            }
        });
        Self {
            stream,
            clock: Arc::new(Mutex::new(Clock::new())),
            closed: Some(closed),
        }
    }

    /// The error of a connection the server has closed. Registers `cx` to be woken for it.
    fn check_open(&mut self, cx: &mut Context<'_>) -> io::Result<()> {
        if let Some(closed) = &mut self.closed
            && closed.as_mut().poll(cx).is_pending()
        {
            return Ok(());
        }
        self.closed = None;
        Err(io::ErrorKind::ConnectionAborted.into())
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for WatchedStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        self.check_open(cx)?;
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for WatchedStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.check_open(cx)?;
        let write = Pin::new(&mut self.stream).poll_write(cx, buf);
        lock(&self.clock).record(&write);
        write
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.check_open(cx)?;
        let write = Pin::new(&mut self.stream).poll_write_vectored(cx, bufs);
        lock(&self.clock).record(&write);
        write
    }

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

#[cfg(test)]
#[path = "drain_tests.rs"]
mod tests;
