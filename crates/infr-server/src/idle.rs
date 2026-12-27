//! In-flight request accounting for `serve.idle_exit_secs`.
//!
//! One lease per request, held until the response body is finished AND any generation that
//! request started has returned. A client hang-up drops the body; the generation's own clone of
//! the lease keeps the server from calling itself idle while that work is still running.

use std::{
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Duration,
};

use axum::{Extension, body::Body, extract::Request, middleware::Next, response::Response};
use http_body::{Body as HttpBody, Frame, SizeHint};
use tokio::{sync::Notify, time::Instant};

#[derive(Debug)]
pub struct Activity {
    state: Mutex<State>,
    changed: Notify,
}

#[derive(Debug)]
struct State {
    busy: usize,
    idle_since: Instant,
    stopping: bool,
}

impl Default for Activity {
    fn default() -> Self {
        Self {
            state: Mutex::new(State {
                busy: 0,
                idle_since: Instant::now(),
                stopping: false,
            }),
            changed: Notify::new(),
        }
    }
}

impl Activity {
    /// The listener is open. The idle clock starts here, not while the model was loading.
    pub fn start_serving(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.busy == 0 {
            state.idle_since = Instant::now();
        }
        self.changed.notify_one();
    }

    #[cfg(test)]
    pub fn busy(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .busy
    }

    /// Take a lease, or `None` once [`Self::wait_idle`] has decided to stop. A request that arrives
    /// after that is a `503`: the process is about to exit and a socket supervisor will start a new
    /// one.
    pub fn enter(self: &Arc<Self>) -> Option<Guard> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.stopping {
            return None;
        }
        state.busy += 1;
        self.changed.notify_one();
        Some(Guard {
            _lease: Arc::new(Lease(self.clone())),
        })
    }

    /// Resolve once `timeout` has passed with no lease held. Sets the stopping flag on the way out,
    /// so a request that arrives as the process exits is refused instead of being cut off.
    pub async fn wait_idle(&self, timeout: Duration) {
        loop {
            let changed = self.changed.notified();
            let deadline = {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if state.busy == 0 && state.idle_since.elapsed() >= timeout {
                    state.stopping = true;
                    return;
                }
                if state.busy == 0 {
                    state.idle_since.checked_add(timeout)
                } else {
                    None
                }
            };
            match deadline {
                Some(deadline) => {
                    tokio::select! {
                        _ = tokio::time::sleep_until(deadline) => {}
                        _ = changed => {}
                    }
                }
                None => changed.await,
            }
        }
    }
}

/// One request's lease. Cloning shares it; the busy count drops when the last clone does.
#[derive(Clone, Debug)]
pub struct Guard {
    _lease: Arc<Lease>,
}

#[derive(Debug)]
struct Lease(Arc<Activity>);

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.busy -= 1;
        if state.busy == 0 {
            state.idle_since = Instant::now();
        }
        self.0.changed.notify_one();
    }
}

/// Count this request until its body ends, and hand the handler a [`Guard`] to move into the
/// generation task. Every route is counted, including `/health` and a refused `Host`: a probe is
/// a reason to stay up, and so is a request waiting for a slot.
pub async fn track(
    Extension(activity): Extension<Arc<Activity>>,
    mut request: Request,
    next: Next,
) -> Response {
    let Some(guard) = activity.enter() else {
        return super::error::json_error(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "server shutting down; retry on a new connection".into(),
        );
    };
    request.extensions_mut().insert(guard.clone());
    let response = next.run(request).await;
    response.map(|body| {
        let guard = (!body.is_end_stream()).then_some(guard);
        Body::new(TrackedBody { body, guard })
    })
}

struct TrackedBody {
    body: Body,
    guard: Option<Guard>,
}

impl HttpBody for TrackedBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(cx);
        if matches!(frame, Poll::Ready(None) | Poll::Ready(Some(Err(_))))
            || self.body.is_end_stream()
        {
            self.guard.take();
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::get};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[tokio::test(start_paused = true)]
    async fn idle_exit_closes_admission() {
        let activity = Arc::new(Activity::default());
        let waiter = tokio::spawn({
            let activity = activity.clone();
            async move { activity.wait_idle(Duration::from_secs(5)).await }
        });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(4)).await;
        assert!(!waiter.is_finished());
        tokio::time::advance(Duration::from_secs(1)).await;
        waiter.await.unwrap();
        assert!(activity.enter().is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn last_guard_drop_starts_a_full_idle_interval() {
        let activity = Arc::new(Activity::default());
        let guard = activity.enter().unwrap();
        let clone = guard.clone();
        let waiter = tokio::spawn({
            let activity = activity.clone();
            async move { activity.wait_idle(Duration::from_secs(5)).await }
        });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(50)).await;
        drop(guard);
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        drop(clone);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(4)).await;
        assert!(!waiter.is_finished());
        tokio::time::advance(Duration::from_secs(1)).await;
        waiter.await.unwrap();
    }

    /// The generation task's clone of the lease, after the response body has been dropped.
    #[tokio::test(start_paused = true)]
    async fn a_lease_held_past_the_response_is_still_activity() {
        let activity = Arc::new(Activity::default());
        let response = activity.enter().unwrap();
        let generation = response.clone();
        drop(response);
        let waiter = tokio::spawn({
            let activity = activity.clone();
            async move { activity.wait_idle(Duration::from_secs(5)).await }
        });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(50)).await;
        assert!(!waiter.is_finished());
        drop(generation);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(5)).await;
        waiter.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn overlapping_requests_do_not_start_idle_early() {
        let activity = Arc::new(Activity::default());
        let first = activity.enter().unwrap();
        let second = activity.enter().unwrap();
        drop(first);
        tokio::time::advance(Duration::from_secs(50)).await;
        assert_eq!(activity.busy(), 1);
        drop(second);
        assert_eq!(
            activity
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .idle_since,
            Instant::now()
        );
    }

    #[tokio::test]
    async fn response_body_retains_activity_and_trailers() {
        let activity = Arc::new(Activity::default());
        let mut trailers = axum::http::HeaderMap::new();
        trailers.insert("x-finished", "yes".parse().unwrap());
        let router = Router::new()
            .route(
                "/",
                get(move || async move {
                    Body::new(http_body_util::StreamBody::new(futures_util::stream::iter(
                        [
                            Ok::<_, std::convert::Infallible>(Frame::data(
                                axum::body::Bytes::from_static(b"data"),
                            )),
                            Ok(Frame::trailers(trailers)),
                        ],
                    )))
                }),
            )
            .layer(axum::middleware::from_fn(track))
            .layer(Extension(activity.clone()));
        let response = router.oneshot(Request::new(Body::empty())).await.unwrap();
        assert_eq!(activity.busy(), 1);
        let collected = response.into_body().collect().await.unwrap();
        assert_eq!(collected.trailers().unwrap()["x-finished"], "yes");
        assert_eq!(activity.busy(), 0);
    }

    /// The server task returns once the idle interval passes, and a request during that interval
    /// postpones it. Headless: this is the listen/exit wiring, not a model's generation.
    #[tokio::test]
    async fn a_headless_server_exits_after_one_quiet_interval() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut cfg = infr_core::config::Config::default();
        cfg.serve.idle_exit_secs = 1;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(crate::serve_state_listener(
            crate::AppState::headless("m", Arc::new(cfg)),
            listener,
        ));
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        assert!(
            buf.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&buf)
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!server.is_finished(), "exited before the idle interval");
        let joined = tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("the server did not exit")
            .unwrap();
        assert!(joined.is_ok(), "{joined:?}");
    }

    #[tokio::test]
    async fn empty_or_dropped_response_releases_activity() {
        let activity = Arc::new(Activity::default());
        let router = Router::new()
            .route("/", get(|| async { "hello" }))
            .route("/empty", get(|| async { axum::http::StatusCode::OK }))
            .layer(axum::middleware::from_fn(track))
            .layer(Extension(activity.clone()));
        let response = router
            .clone()
            .oneshot(Request::new(Body::empty()))
            .await
            .unwrap();
        assert_eq!(activity.busy(), 1);
        drop(response);
        assert_eq!(activity.busy(), 0);
        let response = router
            .oneshot(
                Request::builder()
                    .uri("/empty")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(activity.busy(), 0);
        drop(response);
    }
}
