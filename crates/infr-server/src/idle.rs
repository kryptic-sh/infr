//! In-flight request accounting for `serve.idle_exit_secs`.
//!
//! One lease per request, held until the response body is finished AND any work that request
//! started has returned: a model load, a preparation, a generation. A client hang-up drops the
//! body; the work's own clone of the lease keeps the server from calling itself idle while it is
//! still running.

use std::{
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard},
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
    /// The idle clock starts here: the activity is built with the state the server listens on, so
    /// it never counts the time the model spent loading.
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
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[cfg(test)]
    pub fn busy(&self) -> usize {
        self.lock().busy
    }

    /// Take a lease, or `None` once [`Self::wait_idle`] has decided to stop. A request that arrives
    /// after that is a `503`: the process is about to exit and a socket supervisor will start a new
    /// one.
    pub fn enter(self: &Arc<Self>) -> Option<Guard> {
        let mut state = self.lock();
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
                let mut state = self.lock();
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
        let mut state = self.0.lock();
        state.busy -= 1;
        if state.busy == 0 {
            state.idle_since = Instant::now();
        }
        self.0.changed.notify_one();
    }
}

/// Count this request until its body ends. Every route is counted, including `/health` and a
/// refused `Host`: a probe is a reason to stay up, and so is a request waiting for a slot. The
/// lease the request's generation holds is taken where [`ReqCtx`](crate::runner::ReqCtx) is built.
pub async fn track(
    Extension(activity): Extension<Arc<Activity>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(guard) = activity.enter() else {
        let refused = super::FailureKind::ShuttingDown.into();
        return super::error::response_for(request.uri().path(), &refused);
    };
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
    use crate::tests::{HeldAt, HeldGen, held_model, wait_for};
    use axum::{Router, routing::get};
    use http_body_util::BodyExt;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
        task::JoinHandle,
    };
    use tower::ServiceExt;

    /// `future`'s output, or a panic naming `what` after ten seconds.
    async fn within<T>(what: &str, future: impl Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(10), future)
            .await
            .unwrap_or_else(|_| panic!("timed out: {what}"))
    }

    struct Served {
        port: u16,
        activity: Arc<Activity>,
        server: JoinHandle<anyhow::Result<()>>,
    }

    /// A real server on a loopback port, through the same listen path as `infr serve`.
    async fn serve(state: crate::AppState) -> Served {
        let activity = state.activity.clone().expect("idle exit is on");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(crate::serve_state_listener(
            state,
            listener,
            std::future::pending(),
        ));
        Served {
            port,
            activity,
            server,
        }
    }

    /// A lease of the test's own on `state`'s activity.
    fn lease(state: &crate::AppState) -> Guard {
        state.activity.as_ref().unwrap().enter().unwrap()
    }

    fn config(idle_exit_secs: u64) -> Arc<infr_core::config::Config> {
        let mut cfg = infr_core::config::Config::default();
        cfg.serve.idle_exit_secs = idle_exit_secs;
        Arc::new(cfg)
    }

    async fn send(port: u16, bytes: &[u8]) -> TcpStream {
        let mut stream = within("connect", TcpStream::connect(("127.0.0.1", port)))
            .await
            .unwrap();
        within("write", stream.write_all(bytes)).await.unwrap();
        stream
    }

    async fn reply(mut stream: TcpStream) -> String {
        let mut buf = Vec::new();
        within("the reply", stream.read_to_end(&mut buf))
            .await
            .unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    async fn assert_healthy(port: u16) {
        let stream = send(
            port,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        let reply = reply(stream).await;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    }

    fn chat_request(stream: bool) -> (String, String) {
        let body =
            format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#);
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        (head, body)
    }

    /// A slow upload and then a slow generation, each longer than the idle interval.
    #[tokio::test]
    async fn a_request_longer_than_the_idle_interval_keeps_the_server_up() {
        let held = HeldGen::new(HeldAt::Generation);
        let state = crate::AppState::new(held.clone(), "m", 1, config(1));
        // The interval runs from the state's creation: hold it off until the request is counted.
        let early = lease(&state);
        let served = serve(state).await;
        let past_the_interval = Duration::from_millis(1500);
        let (head, body) = chat_request(false);
        let mut stream = send(served.port, head.as_bytes()).await;
        wait_for("the request to be counted", || served.activity.busy() == 2).await;
        drop(early);
        assert_eq!(served.activity.busy(), 1, "the request's own lease");
        tokio::time::sleep(past_the_interval).await;
        assert_healthy(served.port).await;

        within("the body", stream.write_all(body.as_bytes()))
            .await
            .unwrap();
        held.entered().await;
        tokio::time::sleep(past_the_interval).await;
        assert_healthy(served.port).await;
        assert!(!served.server.is_finished(), "exited under a request");

        held.release();
        let reply = reply(stream).await;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        within("the idle exit", served.server)
            .await
            .unwrap()
            .unwrap();
    }

    /// Hang up on a chat request to `state` while `held` holds: the lease must last until that
    /// step returns, and no longer.
    async fn hang_up_while_held(held: Arc<HeldGen>, state: crate::AppState, stream: bool) {
        let served = serve(state).await;
        let (head, body) = chat_request(stream);
        let client = send(served.port, format!("{head}{body}").as_bytes()).await;
        held.entered().await;
        assert_eq!(served.activity.busy(), 2, "the request and its work");
        drop(client);
        wait_for("only the work's lease to be left", || {
            served.activity.busy() == 1
        })
        .await;
        held.release();
        wait_for("the lease to end with the work", || {
            served.activity.busy() == 0
        })
        .await;
        served.server.abort();
    }

    async fn hang_up_on_a_generator(at: HeldAt, stream: bool) {
        let held = HeldGen::new(at);
        let state = crate::AppState::new(held.clone(), "m", 1, config(3600));
        hang_up_while_held(held, state, stream).await;
    }

    async fn hang_up_on_a_load(fails: bool) {
        let held = HeldGen::new(HeldAt::Load);
        let manager = crate::ModelManager::new(vec![held_model(&held, fails)]);
        let state = crate::AppState::from_manager(manager, config(3600));
        hang_up_while_held(held, state, false).await;
    }

    #[tokio::test]
    async fn a_hang_up_on_a_unary_request_keeps_the_lease_until_generation_ends() {
        hang_up_on_a_generator(HeldAt::Generation, false).await;
    }

    #[tokio::test]
    async fn a_hang_up_on_a_stream_keeps_the_lease_until_generation_ends() {
        hang_up_on_a_generator(HeldAt::Generation, true).await;
    }

    #[tokio::test]
    async fn a_hang_up_during_preparation_keeps_the_lease_until_it_ends() {
        hang_up_on_a_generator(HeldAt::Preparation, false).await;
    }

    #[tokio::test]
    async fn a_hang_up_during_a_load_keeps_the_lease_until_the_model_is_loaded() {
        hang_up_on_a_load(false).await;
    }

    #[tokio::test]
    async fn a_load_that_fails_releases_its_lease() {
        hang_up_on_a_load(true).await;
    }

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
        within("the idle stop", waiter).await.unwrap();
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
        within("the idle stop", waiter).await.unwrap();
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
        within("the idle stop", waiter).await.unwrap();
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
        assert_eq!(activity.lock().idle_since, Instant::now());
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

    /// The server task returns once the idle interval passes, and not before. Headless: this is
    /// the listen/exit wiring, not a model's generation.
    #[tokio::test]
    async fn a_headless_server_exits_after_one_quiet_interval() {
        let state = crate::AppState::headless("m", config(1));
        // Held until the request is answered, so a slow start cannot end the server before it.
        let early = lease(&state);
        let served = serve(state).await;
        let asked = std::time::Instant::now();
        assert_healthy(served.port).await;
        drop(early);
        within("the idle exit", served.server)
            .await
            .unwrap()
            .unwrap();
        assert!(
            asked.elapsed() >= Duration::from_secs(1),
            "exited before the idle interval"
        );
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
